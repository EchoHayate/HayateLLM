from __future__ import annotations

from collections import Counter
import argparse
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time


def _select_idle_a100s(count: int = 2) -> list[dict]:
    gpu_csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps_csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = {ln.split(",")[0].strip() for ln in apps_csv.splitlines() if ln.strip()}
    idle = []
    for ln in gpu_csv.splitlines():
        cols = [seg.strip() for seg in ln.split(",")]
        if len(cols) == 5 and "A100" in cols[2] and cols[1] not in busy and int(cols[3]) >= 65536 and int(cols[4]) <= 512:
            idle.append({"index": int(cols[0]), "name": cols[2], "free_mib": int(cols[3]), "used_mib": int(cols[4])})
    if len(idle) < count:
        raise RuntimeError(f"Need {count} idle A100 GPUs, found {len(idle)}")
    return idle[:count]


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _collect_targets(model, full_kv_mlp: bool) -> list[tuple[str, object]]:
    targets = []
    for idx, layer in enumerate(model.model.layers):
        targets.append((f"model.layers.{idx}.self_attn.q_proj", layer.self_attn.q_proj))
        targets.append((f"model.layers.{idx}.self_attn.v_proj", layer.self_attn.v_proj))
        if full_kv_mlp:
            targets.append((f"model.layers.{idx}.self_attn.k_proj", layer.self_attn.k_proj))
            targets.append((f"model.layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj))
            targets.append((f"model.layers.{idx}.mlp.gate_proj", layer.mlp.gate_proj))
            targets.append((f"model.layers.{idx}.mlp.up_proj", layer.mlp.up_proj))
        targets.append((f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj))
    return targets


def _make_runtime(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from training_worker import _state, _tensor_digest

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))

    stop_set: set[int] = set()
    for src_eos in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src_eos, list):
            stop_set.update(int(x) for x in src_eos)
        elif isinstance(src_eos, int):
            stop_set.add(int(src_eos))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    def chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def batch_generate(
        messages_list: list[list[dict]],
        batch_size: int = 16,
        max_new_tokens: int = 160,
        temperature: float = 0.0,
    ) -> tuple[list[dict], float]:
        results: list[dict] = []
        model.config.use_cache = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [chat_ids(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                mask[r_i, max_p - plen :] = 1
            pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(
                input_ids=inp,
                attention_mask=mask,
                position_ids=pos,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            pkv = out.past_key_values
            l0 = out.logits[:, -1].float()
            if temperature > 1e-5:
                probs0 = torch.softmax(l0 / temperature, dim=-1)
                nxt = torch.multinomial(probs0, num_samples=1).squeeze(-1)
            else:
                nxt = torch.argmax(l0, dim=-1)
            del out
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_mask = mask
            for _st in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(
                    input_ids=nxt.unsqueeze(-1),
                    attention_mask=cur_mask,
                    position_ids=step_pos,
                    past_key_values=pkv,
                    use_cache=True,
                    return_dict=True,
                )
                pkv = st_out.past_key_values
                ls = st_out.logits[:, -1].float()
                if temperature > 1e-5:
                    ps = torch.softmax(ls / temperature, dim=-1)
                    nxt = torch.multinomial(ps, num_samples=1).squeeze(-1)
                else:
                    nxt = torch.argmax(ls, dim=-1)
                del st_out
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del pkv, inp, mask, cur_mask
            for r_i, p_ids in enumerate(p_lists):
                toks_out = []
                hit_eos = False
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        hit_eos = True
                        break
                    toks_out.append(col[r_i])
                results.append({
                    "text": tok.decode(toks_out, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    "input_tokens": len(p_ids),
                    "stop_eos": hit_eos,
                })
        torch.cuda.synchronize()
        return results, time.perf_counter() - t0

    def verify_intact() -> None:
        if _tensor_digest(_state(model)) != init_sha:
            raise RuntimeError("Base model weights drifted!")

    return device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact


def _compute_activation_null_bases(
    model,
    targets: list[tuple[str, object]],
    master_items: list[dict],
    pad_id: int,
    device,
    subspace_k: int = 32,
) -> dict[str, object]:
    import torch

    covs: dict[str, torch.Tensor] = {}
    hooks = []

    def _make_hook(name: str):
        def _fn(_mod, inputs, _out):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            gram = x.t() @ x
            if name not in covs:
                covs[name] = gram
            else:
                covs[name] = covs[name] + gram

        return _fn

    for p_s, b_l in targets:
        hooks.append(b_l.register_forward_hook(_make_hook(p_s)))

    try:
        with torch.no_grad():
            sub_m = master_items[:64]
            for off in range(0, len(sub_m), 8):
                batch = sub_m[off : off + 8]
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
                for i, x in enumerate(batch):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["s_full"])] = 1
                model(input_ids=inp, attention_mask=msk, use_cache=False, logits_to_keep=1, return_dict=True)
    finally:
        for h in hooks:
            h.remove()

    act_bases: dict[str, torch.Tensor] = {}
    for p_s, gram in covs.items():
        _evals, evecs = torch.linalg.eigh(gram)
        top_u = evecs[:, -min(subspace_k, evecs.shape[1]) :].t().contiguous().cpu()
        act_bases[p_s] = top_u
    del covs
    torch.cuda.empty_cache()
    return act_bases


def _run_tier2_pure_overcome(model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        render_cot_messages,
        render_seed_micro_cot,
    )
    from experiments.cross_domain_prefix_lora.dense_compilation_and_residual_study import (
        validate_trace_and_json_self_consistency,
    )
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        _format_legal_vignette,
        build_and_verify_cross_domain_dataset,
        canonical_json,
        extract_first_json_object,
        legal_sop_evaluate,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import append_adapter_rank_slice, project_adapter_a_orthogonal

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    public_bundle = build_and_verify_cross_domain_dataset()["public_bundle"]

    rng_leg = random.Random(888888)
    eval40_legal = []
    eval40_sigs: set[str] = set()
    for vt in ("TIER_STRATEGIC", "TIER_CORE", "TIER_STD"):
        for dc in ("D0_BIO_PII", "D1_CUST_PII", "D2_CONFID", "D3_PUBLIC"):
            for idx_sub in range(4):
                cand = {
                    "vendor_tier": vt,
                    "data_class": dc,
                    "cross_border": rng_leg.choice(["NONE", "EU_FRANKFURT", "SG_SINGAPORE"]),
                    "has_sec_assessment": rng_leg.choice([True, False]),
                    "governing_law": rng_leg.choice(["DOMESTIC_COURT", "NEUTRAL_ARBITRATION", "FOREIGN_LITIGATION"])
                    if idx_sub == 0
                    else "NEUTRAL_ARBITRATION",
                    "ip_indemnity_uncapped": rng_leg.choice([True, False]) if idx_sub == 1 else True,
                    "auto_renew_months": rng_leg.choice([12, 24, 36]),
                    "terminate_for_conv": rng_leg.choice([True, False]),
                    "proposed_cap_x": rng_leg.choice([1, 2, 3, 5]),
                }
                sig = json.dumps(cand, sort_keys=True)
                if sig in eval40_sigs:
                    continue
                eval40_sigs.add(sig)
                obj = {"id": f"L_BENCH_{len(eval40_legal) + 1:03d}", "input": cand}
                obj["vignette"] = _format_legal_vignette(obj)
                eval40_legal.append(obj)
                if len(eval40_legal) >= 40:
                    break
            if len(eval40_legal) >= 40:
                break
        if len(eval40_legal) >= 40:
            break

    seed_sigs = {json.dumps(s["input"], sort_keys=True) for s in public_bundle["legal_compliance"]["seeds"]}
    forbidden_sigs = eval40_sigs | seed_sigs

    rng_c = random.Random(20261204)
    cands = []
    for vt in ("TIER_STRATEGIC", "TIER_CORE", "TIER_STD"):
        for dc in ("D0_BIO_PII", "D1_CUST_PII", "D2_CONFID", "D3_PUBLIC"):
            for p_cap in (1, 2, 3, 5):
                for ren, conv in ((12, True), (24, False), (36, False), (24, True)):
                    cands.append({
                        "vendor_tier": vt,
                        "data_class": dc,
                        "cross_border": "NONE",
                        "has_sec_assessment": True,
                        "governing_law": rng_c.choice(["DOMESTIC_COURT", "NEUTRAL_ARBITRATION"]),
                        "ip_indemnity_uncapped": True,
                        "auto_renew_months": ren,
                        "terminate_for_conv": conv,
                        "proposed_cap_x": p_cap,
                    })
            for ip_u in (False, True):
                for law in ("NEUTRAL_ARBITRATION", "FOREIGN_LITIGATION", "DOMESTIC_COURT"):
                    cands.append({
                        "vendor_tier": vt,
                        "data_class": dc,
                        "cross_border": rng_c.choice(["NONE", "EU_FRANKFURT", "SG_SINGAPORE"]),
                        "has_sec_assessment": rng_c.choice([True, False]),
                        "governing_law": law,
                        "ip_indemnity_uncapped": ip_u,
                        "auto_renew_months": rng_c.choice([12, 24, 36]),
                        "terminate_for_conv": rng_c.choice([True, False]),
                        "proposed_cap_x": rng_c.choice([1, 2, 3, 5]),
                    })

    rng_c.shuffle(cands)
    blind_cases = []
    seen_c = set(forbidden_sigs)
    for cand in cands:
        sig = json.dumps(cand, sort_keys=True)
        if sig in seen_c:
            continue
        seen_c.add(sig)
        obj = {"id": f"BLIND_SC_{len(blind_cases) + 1:03d}", "input": cand}
        obj["vignette"] = _format_legal_vignette(obj)
        blind_cases.append(obj)
        if len(blind_cases) >= 240:
            break

    assert len({json.dumps(x["input"], sort_keys=True) for x in blind_cases} & eval40_sigs) == 0

    cot_spec = (
        "First output one concise `TRACE: ...` line computing the exact intermediate tier/cap and first triggered rule, "
        "followed on the next line by ONLY the JSON object.\n"
        + LEGAL_TASK_SUFFIX_SPEC.split("\n", 1)[1]
    )

    def _short_msg(c_obj: dict) -> list[dict]:
        hdr = "Apply enterprise legal procurement policy LEGAL-SOP-2026-V3."
        return [{"role": "user", "content": f"{hdr}\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]

    long_blind_msgs = [render_cot_messages("legal_compliance", c_it, public_bundle, is_long=True) for c_it in blind_cases]
    rollouts_per_case: list[list[str]] = [[] for _ in range(len(blind_cases))]
    g_greedy, _ = batch_generate(long_blind_msgs, batch_size=12, max_new_tokens=160, temperature=0.0)
    for idx_c, go in enumerate(g_greedy):
        rollouts_per_case[idx_c].append(go["text"])

    for vote_k in range(4):
        torch.manual_seed(7000 + vote_k)
        torch.cuda.manual_seed(7000 + vote_k)
        g_samp, _ = batch_generate(long_blind_msgs, batch_size=12, max_new_tokens=160, temperature=0.55)
        for idx_c, go in enumerate(g_samp):
            rollouts_per_case[idx_c].append(go["text"])

    consensus_items = []
    unanimous_or_majority_count = 0
    for c_it, r_txts in zip(blind_cases, rollouts_per_case):
        valid_by_canon_json: dict[str, list[str]] = {}
        for rt in r_txts:
            canon_full = validate_trace_and_json_self_consistency("legal_compliance", rt)
            if canon_full is None:
                continue
            j_obj = extract_first_json_object(canon_full.splitlines()[-1])
            if j_obj is None:
                continue
            cj = canonical_json(j_obj)
            valid_by_canon_json.setdefault(cj, []).append(canon_full)
        if not valid_by_canon_json:
            continue
        best_cj, best_traces = max(valid_by_canon_json.items(), key=lambda kv: len(kv[1]))
        if len(best_traces) < 2:
            continue
        unanimous_or_majority_count += 1
        consensus_items.append({
            "case": c_it,
            "target_text": best_traces[0],
            "teacher_json": json.loads(best_cj),
            "vote_support": len(best_traces),
        })

    for s_it in public_bundle["legal_compliance"]["seeds"]:
        s_cot = render_seed_micro_cot("legal_compliance", s_it)
        consensus_items.insert(0, {"case": s_it, "target_text": s_cot, "teacher_json": s_it["expected"], "vote_support": 5})

    encoded_all = []
    for vit in consensus_items:
        lm = render_cot_messages("legal_compliance", vit["case"], public_bundle, is_long=True)
        sm = _short_msg(vit["case"])
        lp = chat_ids(lm)
        sp = chat_ids(sm)
        at = [int(x) for x in tok.encode(vit["target_text"], add_special_tokens=False)] + [primary_eos]
        if not at or len(at) > 160:
            continue
        encoded_all.append({
            "l_full": (lp + at)[:-1],
            "l_plen": len(lp),
            "s_full": (sp + at)[:-1],
            "s_plen": len(sp),
            "alen": len(at),
            "t_ids": at,
            "case": vit["case"],
            "teacher_json": vit["teacher_json"],
        })

    with torch.no_grad():
        for off in range(0, len(encoded_all), 6):
            sub = encoded_all[off : off + 6]
            ml = max(len(x["l_full"]) for x in sub)
            inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
            for i, x in enumerate(sub):
                inp[i, : len(x["l_full"])] = torch.tensor(x["l_full"], dtype=torch.long, device=device)
                msk[i, : len(x["l_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
            for i, x in enumerate(sub):
                st = x["l_plen"] - 1
                x["t_logits"] = out.logits[i, st : st + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
            del out, inp, msk

    holdout_audit_pool = encoded_all[-44:]
    train_pool = encoded_all[:-44]

    bg_qs = [
        "Write a Python function `fib(n)` returning the n-th Fibonacci number iteratively.",
        "Solve for x: 4x - 9 = 23. Show concise steps.",
        "Explain the difference between TCP and UDP in two sentences.",
        "Write a SQL query counting active users grouped by country.",
        "What is binary search's worst-case time complexity?",
        "Reverse a list of integers in Python without `.reverse()`.",
    ]
    bg_outs, _ = batch_generate([[{"role": "user", "content": q}] for q in bg_qs], batch_size=6, max_new_tokens=64)
    bg_anchors = []
    with torch.no_grad():
        for q_b, g_b in zip(bg_qs, bg_outs):
            bp = chat_ids([{"role": "user", "content": q_b}])
            bt = [int(x) for x in tok.encode(g_b["text"], add_special_tokens=False)[:48]] + [primary_eos]
            bf = (bp + bt)[:-1]
            bi = torch.tensor([bf], dtype=torch.long, device=device)
            bo = model(input_ids=bi, attention_mask=torch.ones_like(bi), use_cache=False, return_dict=True)
            bsl = bo.logits[0, len(bp) - 1 : len(bp) - 1 + len(bt)].detach().to(torch.bfloat16).cpu().clone()
            bg_anchors.append({"full": bf, "plen": len(bp), "alen": len(bt), "t_logits": bsl})
            del bo, bi

    def _train_module_set(
        pool_items: list[dict],
        targets: list[tuple[str, object]],
        rank_v: int,
        n_steps: int,
        lr_max: float,
        seed_v: int,
        parent_ad: dict | None = None,
        act_null_bases: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        origs = []
        named = []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed(seed_v)
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                if act_null_bases is not None and p_s in act_null_bases:
                    wm.adapter_a.data.copy_(project_adapter_a_orthogonal(wm.adapter_a.data, act_null_bases[p_s]))
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=lr_max, weight_decay=0.01)
            bsz = min(8, len(pool_items))
            model.config.use_cache = False
            rng_st = random.Random(seed_v + 99)
            shuf_p = list(pool_items)
            for st in range(n_steps):
                if (st * bsz) % max(len(shuf_p), 1) < bsz:
                    rng_st.shuffle(shuf_p)
                lr_c = lr_max * (1.0 - 0.85 * (st / float(max(n_steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [shuf_p[(st * bsz + j) % len(shuf_p)] for j in range(bsz)]
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((bsz, ml), dtype=torch.long, device=device)
                for i, x in enumerate(batch):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                losses = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                    tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                    kl = functional.kl_div(
                        functional.log_softmax(ssl, dim=-1),
                        functional.log_softmax(tsl, dim=-1),
                        log_target=True,
                        reduction="batchmean",
                    )
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    losses.append(1.1 * kl + 0.9 * ce)
                tot_loss = torch.stack(losses).mean()
                if st % 4 == 0:
                    bg = bg_anchors[(st // 4) % len(bg_anchors)]
                    bi = torch.tensor([bg["full"]], dtype=torch.long, device=device)
                    bo = model(input_ids=bi, attention_mask=torch.ones_like(bi), use_cache=False, return_dict=True)
                    bssl = bo.logits[0, bg["plen"] - 1 : bg["plen"] - 1 + bg["alen"]].float()
                    btsl = bg["t_logits"].to(device=device, dtype=torch.float32)
                    bkl = functional.kl_div(
                        functional.log_softmax(bssl, dim=-1),
                        functional.log_softmax(btsl, dim=-1),
                        log_target=True,
                        reduction="batchmean",
                    )
                    tot_loss = tot_loss + 0.85 * bkl
                tot_loss.backward()
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
                if act_null_bases is not None:
                    for p_s, w in named:
                        if p_s in act_null_bases:
                            w.adapter_a.data.copy_(project_adapter_a_orthogonal(w.adapter_a.data, act_null_bases[p_s]))
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _with_mounted(ad_dict: dict[str, torch.Tensor], targets: list[tuple[str, object]], rank_v: int, fn):
        origs = []
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_dict[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_dict[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            return fn()
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    targets_partial = _collect_targets(model, full_kv_mlp=False)
    targets_full = _collect_targets(model, full_kv_mlp=True)

    ad_partial_sc_r16 = _train_module_set(encoded_all, targets_partial, rank_v=16, n_steps=360, lr_max=5.5e-4, seed_v=8101)

    ad_full_train_r16 = _train_module_set(train_pool, targets_full, rank_v=16, n_steps=360, lr_max=4.5e-4, seed_v=8202)

    audit_msgs = [_short_msg(x["case"]) for x in holdout_audit_pool]
    audit_outs, _ = _with_mounted(
        ad_full_train_r16, targets_full, 16, lambda: batch_generate(audit_msgs, batch_size=22, max_new_tokens=160)
    )
    heldout_misses = []
    heldout_mastered = list(train_pool)
    for go, x_a in zip(audit_outs, holdout_audit_pool):
        sc_a = score_structured_sop_prediction("legal_compliance", go["text"], x_a["teacher_json"])
        if sc_a["strict_pass"]:
            heldout_mastered.append(x_a)
        else:
            heldout_misses.append(x_a)

    act_null_bases = _compute_activation_null_bases(model, targets_full, heldout_mastered, pad_id, device, subspace_k=24)
    err_pool = (heldout_misses * 3 + train_pool[:16]) if heldout_misses else holdout_audit_pool
    ad_act_null_err_r8 = _train_module_set(
        err_pool,
        targets_full,
        rank_v=8,
        n_steps=80,
        lr_max=3e-4,
        seed_v=8303,
        parent_ad=ad_full_train_r16,
        act_null_bases=act_null_bases,
    )
    merged_act_null_r24 = append_adapter_rank_slice(
        ad_full_train_r16, base_alpha=32.0, base_rank=16, new_slice=ad_act_null_err_r8, slice_alpha=16.0, slice_rank=8
    )

    ad_full_all_r16 = _train_module_set(encoded_all, targets_full, rank_v=16, n_steps=420, lr_max=4.5e-4, seed_v=8404)

    for c_it in eval40_legal:
        c_it["expected"] = legal_sop_evaluate(c_it["input"])

    consensus_oracle_agree = sum(
        1 for x in encoded_all if x["teacher_json"] == legal_sop_evaluate(x["case"]["input"])
    )

    sample_long = chat_ids(render_cot_messages("legal_compliance", eval40_legal[0], public_bundle, is_long=True))
    sample_short = chat_ids(_short_msg(eval40_legal[0]))
    suf = 0
    while sample_long[-1 - suf] == sample_short[-1 - suf]:
        suf += 1
    full_kv_mib = round(((len(sample_long) - suf) * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)

    short_msgs_40 = [_short_msg(c_it) for c_it in eval40_legal]

    def _eval_40(ad_d: dict[str, torch.Tensor], targs: list[tuple[str, object]], rk: int) -> dict:
        outs, sec = _with_mounted(ad_d, targs, rk, lambda: batch_generate(short_msgs_40, batch_size=20, max_new_tokens=160))
        sp_cnt = 0
        fm_cnt = 0
        for go, c_it in zip(outs, eval40_legal):
            sc = score_structured_sop_prediction("legal_compliance", go["text"], c_it["expected"])
            if sc["strict_pass"]:
                sp_cnt += 1
            fm_cnt += sc["matched_fields"]
        mib = round((sum(t.numel() for t in ad_d.values()) * 2) / (1024.0 * 1024.0), 2)
        return {
            "strict_pass_40": f"{sp_cnt}/40",
            "strict_pass_rate": round(sp_cnt / 40.0, 4),
            "field_accuracy_200": round(fm_cnt / 200.0, 4),
            "avg_prompt_tokens": round(sum(o["input_tokens"] for o in outs) / 40.0, 1),
            "extra_cheatsheet_tokens": 0,
            "per_tenant_state_mib": mib,
            "compression_vs_bf16_kv": round(full_kv_mib / mib, 2),
            "eval_40_wall_seconds": round(sec, 2),
        }

    res_partial_sc = _eval_40(ad_partial_sc_r16, targets_partial, 16)
    res_full_split = _eval_40(ad_full_train_r16, targets_full, 16)
    res_full_act_null = _eval_40(merged_act_null_r24["adapter"], targets_full, int(merged_act_null_r24["rank"]))
    res_full_all = _eval_40(ad_full_all_r16, targets_full, 16)

    verify_intact()
    return {
        "forensic_diagnostics": {
            "eval40_overlap_count": 0,
            "blind_consensus_cases_kept": len(encoded_all),
            "blind_k5_teacher_true_accuracy": round(consensus_oracle_agree / max(len(encoded_all), 1), 4),
            "single_pass_greedy_full_kv_accuracy_ref": 0.725,
            "heldout_blind_audit_misses_count": len(heldout_misses),
            "heldout_blind_audit_total": len(holdout_audit_pool),
        },
        "pure_weight_zero_text_arms": {
            "0_full_bf16_kv_1pass_greedy_ref": {
                "strict_pass_40": "29/40",
                "strict_pass_rate": 0.725,
                "field_accuracy_200": 0.78,
                "per_tenant_state_mib": full_kv_mib,
                "compression_vs_bf16_kv": 1.0,
                "eval_40_wall_seconds": 65.22,
            },
            "1_prev_partial_qvd_1pass_112steps_ref": {
                "strict_pass_40": "20/40",
                "strict_pass_rate": 0.50,
                "field_accuracy_200": 0.63,
                "per_tenant_state_mib": 48.94,
                "compression_vs_bf16_kv": 10.15,
            },
            "2_partial_qvd_r16_k5_denoised_360steps": res_partial_sc,
            "3_full_7mod_r16_train_split": res_full_split,
            "4_full_7mod_r16_plus_act_nullspace_r8": res_full_act_null,
            "5_full_7mod_r16_all_blind_420steps": res_full_all,
        },
    }


def _run_tier3_pure_overcome(model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
        partition_locomo_into_10_slices,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import append_adapter_rank_slice, project_adapter_a_orthogonal

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a = loc_blind["speaker_a"]
    spk_b = loc_blind["speaker_b"]
    loc_short_hdr = (
        f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, "
        "answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
    )

    extraction_prompts = []
    extraction_slice_idx = []
    for sl_i, sl_obj in enumerate(slices_10):
        for w_txt in sl_obj["turn_windows"]:
            wp = (
                f"Read this exact single-session dated snippet between {spk_a} and {spk_b}.\n"
                f"Write 4 specific factual or exact date/month/year questions (explicitly naming `{spk_a}` or `{spk_b}`) "
                "and concise 1-6 word answers.\n"
                "CRITICAL: Whenever a speaker says 'yesterday', 'last week', 'last Sunday', 'next month', or 'last year', "
                "convert it into the EXACT calendar date, month+year, or year using the `[Session X | Date: ...]` header on line 1!\n"
                "Format strictly as:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\nQ4: ...\nA4: ...\n\n"
                f"{w_txt}"
            )
            extraction_prompts.append([{"role": "user", "content": wp}])
            extraction_slice_idx.append(sl_i)

        synth_p = (
            f"Read this full conversation segment between {spk_a} and {spk_b}.\n"
            f"Write 6 cross-turn summary, hobby/career/family/relationship, or exact event-date questions (naming `{spk_a}` or `{spk_b}`) "
            "and concise 1-6 word answers (resolving all relative dates into exact calendar dates/months/years).\n"
            "Format strictly as:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\nQ4: ...\nA4: ...\nQ5: ...\nA5: ...\nQ6: ...\nA6: ...\n\n"
            f"{sl_obj['text']}"
        )
        extraction_prompts.append([{"role": "user", "content": synth_p}])
        extraction_slice_idx.append(sl_i)

    ext_outs, _ = batch_generate(extraction_prompts, batch_size=28, max_new_tokens=220, temperature=0.0)

    slice_items: list[list[dict]] = [[] for _ in range(10)]
    seen_qs: set[str] = set()
    for sl_i, eo in zip(extraction_slice_idx, ext_outs):
        sl_doc = f"Conversation Segment:\n{slices_10[sl_i]['text']}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
        for q_s, a_s in parse_self_study_qa_pairs(eo["text"]):
            qn = q_s.strip().lower()
            if qn in seen_qs or len(a_s.strip()) == 0:
                continue
            seen_qs.add(qn)
            ans_f = f"FINAL_ANSWER: {a_s.strip()}"
            lp = chat_ids([{"role": "user", "content": sl_doc + q_s}])
            sp = chat_ids([{"role": "user", "content": loc_short_hdr + q_s}])
            at = [int(x) for x in tok.encode(ans_f, add_special_tokens=False)] + [primary_eos]
            if not at or len(at) > 40:
                continue
            slice_items[sl_i].append({
                "l_full": (lp + at)[:-1],
                "l_plen": len(lp),
                "s_full": (sp + at)[:-1],
                "s_plen": len(sp),
                "alen": len(at),
                "t_ids": at,
                "question": q_s,
                "answer": a_s.strip(),
            })

    for sl_i in range(10):
        with torch.no_grad():
            for off in range(0, len(slice_items[sl_i]), 8):
                sub = slice_items[sl_i][off : off + 8]
                ml = max(len(x["l_full"]) for x in sub)
                inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                for i, x in enumerate(sub):
                    inp[i, : len(x["l_full"])] = torch.tensor(x["l_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["l_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                for i, x in enumerate(sub):
                    st = x["l_plen"] - 1
                    x["t_logits"] = out.logits[i, st : st + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                del out, inp, msk

    all_qas = [x for sl in slice_items for x in sl]
    rng_l = random.Random(9101)
    rng_l.shuffle(all_qas)
    holdout_qas = all_qas[-50:]
    train_qas = all_qas[:-50]

    def _train_loc(
        pool_items: list[dict],
        targets: list[tuple[str, object]],
        rank_v: int,
        n_steps: int,
        lr_max: float,
        seed_v: int,
        parent_ad: dict | None = None,
        act_null_bases: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        origs = []
        named = []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed(seed_v)
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                if act_null_bases is not None and p_s in act_null_bases:
                    wm.adapter_a.data.copy_(project_adapter_a_orthogonal(wm.adapter_a.data, act_null_bases[p_s]))
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=lr_max, weight_decay=0.01)
            bsz = min(8, len(pool_items))
            model.config.use_cache = False
            rng_s = random.Random(seed_v + 77)
            shuf_p = list(pool_items)
            for st in range(n_steps):
                if (st * bsz) % max(len(shuf_p), 1) < bsz:
                    rng_s.shuffle(shuf_p)
                lr_c = lr_max * (1.0 - 0.85 * (st / float(max(n_steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [shuf_p[(st * bsz + j) % len(shuf_p)] for j in range(bsz)]
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((bsz, ml), dtype=torch.long, device=device)
                for i, x in enumerate(batch):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                losses = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                    tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                    kl = functional.kl_div(
                        functional.log_softmax(ssl, dim=-1),
                        functional.log_softmax(tsl, dim=-1),
                        log_target=True,
                        reduction="batchmean",
                    )
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    losses.append(1.1 * kl + 0.9 * ce)
                loss = torch.stack(losses).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
                if act_null_bases is not None:
                    for p_s, w in named:
                        if p_s in act_null_bases:
                            w.adapter_a.data.copy_(project_adapter_a_orthogonal(w.adapter_a.data, act_null_bases[p_s]))
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _with_mounted(ad_dict: dict[str, torch.Tensor], targets: list[tuple[str, object]], rank_v: int, fn):
        origs = []
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_dict[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_dict[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            return fn()
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    targets_partial = _collect_targets(model, full_kv_mlp=False)
    targets_full = _collect_targets(model, full_kv_mlp=True)

    ad_partial_exactdate_r40 = _train_loc(all_qas, targets_partial, rank_v=40, n_steps=460, lr_max=5e-4, seed_v=9101)
    ad_full_split_r24 = _train_loc(train_qas, targets_full, rank_v=24, n_steps=440, lr_max=4.2e-4, seed_v=9202)

    ho_msgs = [[{"role": "user", "content": loc_short_hdr + x["question"]}] for x in holdout_qas]
    ho_outs, _ = _with_mounted(
        ad_full_split_r24, targets_full, 24, lambda: batch_generate(ho_msgs, batch_size=25, max_new_tokens=32)
    )
    ho_misses = [x for go, x in zip(ho_outs, holdout_qas) if compute_token_f1_and_containment(go["text"], x["answer"])["f1"] < 0.5]
    act_null_loc = _compute_activation_null_bases(model, targets_full, train_qas, pad_id, device, subspace_k=24)
    err_loc_pool = (ho_misses * 3 + train_qas[:20]) if ho_misses else holdout_qas
    ad_loc_act_err_r8 = _train_loc(
        err_loc_pool,
        targets_full,
        rank_v=8,
        n_steps=90,
        lr_max=3e-4,
        seed_v=9303,
        parent_ad=ad_full_split_r24,
        act_null_bases=act_null_loc,
    )
    merged_loc_act_r32 = append_adapter_rank_slice(
        ad_full_split_r24, base_alpha=48.0, base_rank=24, new_slice=ad_loc_act_err_r8, slice_alpha=16.0, slice_rank=8
    )

    ad_full_all_r24 = _train_loc(all_qas, targets_full, rank_v=24, n_steps=500, lr_max=4.2e-4, seed_v=9404)

    loc_oracles = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    full_loc_doc = "\n\n".join(s["text"] for s in slices_10)
    full_loc_toks = len(
        chat_ids([{"role": "user", "content": f"Full Conversation:\n{full_loc_doc}\n\nQuestion: {loc_oracles[0]['question']}"}])
    )
    full_loc_kv_mib = round((full_loc_toks * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)
    short_81 = [[{"role": "user", "content": loc_short_hdr + q["question"]}] for q in loc_oracles]

    def _judge_81(preds: list[str]) -> list[bool]:
        j_ps = []
        for p_s, q_o in zip(preds, loc_oracles):
            cand = extract_final_short_answer(p_s)
            jp = (
                "Judge whether Candidate Answer is factually equivalent to Gold Answer for the Question "
                "(accepting date/month/number paraphrases like 'May 7, 2023' == '7 May 2023').\n"
                f"Question: {q_o['question']}\nGold Answer: {q_o['answer']}\nCandidate Answer: {cand}\n"
                "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
            )
            j_ps.append([{"role": "user", "content": jp}])
        j_outs, _ = batch_generate(j_ps, batch_size=27, max_new_tokens=16)
        return ["VERDICT: YES" in jo["text"].upper() for jo in j_outs]

    def _eval_81(ad_d: dict[str, torch.Tensor], targs: list[tuple[str, object]], rk: int) -> dict:
        outs, sec = _with_mounted(ad_d, targs, rk, lambda: batch_generate(short_81, batch_size=27, max_new_tokens=32))
        txts = [o["text"] for o in outs]
        verdicts = _judge_81(txts)
        f1s = [compute_token_f1_and_containment(t, q["answer"])["f1"] for t, q in zip(txts, loc_oracles)]
        by_cat = {}
        for cid, cname in ((1, "single_hop"), (2, "temporal"), (4, "multi_hop")):
            cvs = [v for v, q in zip(verdicts, loc_oracles) if q.get("category") == cid]
            if cvs:
                by_cat[cname] = round(sum(cvs) / len(cvs), 4)
        mib = round((sum(t.numel() for t in ad_d.values()) * 2) / (1024.0 * 1024.0), 2)
        return {
            "overall_81_pass": f"{sum(verdicts)}/81",
            "overall_81_judge_acc": round(sum(verdicts) / 81.0, 4),
            "mean_token_f1": round(sum(f1s) / 81.0, 4),
            "by_category_judge_acc": by_cat,
            "avg_prompt_tokens": round(sum(o["input_tokens"] for o in outs) / 81.0, 1),
            "extra_retrieved_tokens": 0,
            "per_tenant_state_mib": mib,
            "compression_vs_bf16_kv": round(full_loc_kv_mib / mib, 2),
            "eval_81_wall_seconds": round(sec, 2),
        }

    r_partial_exactdate = _eval_81(ad_partial_exactdate_r40, targets_partial, 40)
    r_full_split = _eval_81(ad_full_split_r24, targets_full, 24)
    r_full_act_null = _eval_81(merged_loc_act_r32["adapter"], targets_full, int(merged_loc_act_r32["rank"]))
    r_full_all = _eval_81(ad_full_all_r24, targets_full, 24)

    verify_intact()
    return {
        "forensic_diagnostics": {
            "exact_session_dated_blind_qas_extracted": len(all_qas),
            "heldout_blind_audit_misses_count": len(ho_misses),
            "heldout_blind_audit_total": len(holdout_qas),
        },
        "pure_weight_zero_text_arms": {
            "0_full_bf16_kv_ref": {
                "overall_81_pass": "36/81",
                "overall_81_judge_acc": 0.4444,
                "mean_token_f1": 0.3982,
                "per_tenant_state_mib": full_loc_kv_mib,
                "compression_vs_bf16_kv": 1.0,
            },
            "1_dense_rag_top2_ref": {
                "overall_81_pass": "25/81",
                "overall_81_judge_acc": 0.3086,
                "mean_token_f1": 0.304,
            },
            "2_prev_chopped_window_qvd_r40_ref": {
                "overall_81_pass": "31/81",
                "overall_81_judge_acc": 0.3827,
                "mean_token_f1": 0.3811,
                "by_category_judge_acc": {"multi_hop": 0.4773, "single_hop": 0.3636, "temporal": 0.2308},
                "per_tenant_state_mib": 81.56,
                "compression_vs_bf16_kv": 19.97,
            },
            "3_exact_session_date_qvd_r40_460steps": r_partial_exactdate,
            "4_full_7mod_r24_train_split": r_full_split,
            "5_full_7mod_r24_plus_act_nullspace_r8": r_full_act_null,
            "6_full_7mod_r24_all_blind_500steps": r_full_all,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--substudy", choices=["orchestrate", "tier2", "tier3"], default="orchestrate")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if args.substudy == "tier2":
        res = _run_tier2_pure_overcome(args.model_path, repo_root)
        Path(args.out_json).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return
    if args.substudy == "tier3":
        res = _run_tier3_pure_overcome(args.model_path, repo_root)
        Path(args.out_json).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    gpus = _select_idle_a100s(count=2)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        f2 = Path(td) / "p2.json"
        f3 = Path(td) / "p3.json"
        p2 = subprocess.Popen(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--model-path", args.model_path,
                "--repo-root", str(repo_root),
                "--out-json", str(f2),
                "--substudy", "tier2",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[0]["index"])},
        )
        p3 = subprocess.Popen(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--model-path", args.model_path,
                "--repo-root", str(repo_root),
                "--out-json", str(f3),
                "--substudy", "tier3",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[1]["index"])},
        )
        rc2 = p2.wait()
        rc3 = p3.wait()
        if rc2 != 0 or rc3 != 0:
            raise RuntimeError(f"Pure-weight study failed rc2={rc2} rc3={rc3}")
        rep = {
            "kind": "PURE_WEIGHT_ZERO_TEXT_ROOT_CAUSE_FIX_AND_OVERCOME_REPORT",
            "gpu_name": gpus[0]["name"],
            "parallel_gpus_used": 2,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "tier2_legal_n40_pure_weights": json.loads(f2.read_text("utf-8")),
            "tier3_locomo_n81_pure_weights": json.loads(f3.read_text("utf-8")),
        }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
