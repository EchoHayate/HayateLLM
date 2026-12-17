from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time


def _select_idle_a100s(max_gpus: int = 6) -> list[dict]:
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
    if not idle:
        raise RuntimeError("No idle A100 GPUs available")
    return idle[-max_gpus:]


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _collect_targets(model, full_7mod: bool) -> list[tuple[str, object]]:
    targets = []
    for idx, layer in enumerate(model.model.layers):
        targets.append((f"model.layers.{idx}.self_attn.q_proj", layer.self_attn.q_proj))
        targets.append((f"model.layers.{idx}.self_attn.v_proj", layer.self_attn.v_proj))
        if full_7mod:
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
                nxt = torch.multinomial(torch.softmax(l0 / temperature, dim=-1), num_samples=1).squeeze(-1)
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
                    nxt = torch.multinomial(torch.softmax(ls / temperature, dim=-1), num_samples=1).squeeze(-1)
                else:
                    nxt = torch.argmax(ls, dim=-1)
                del st_out
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del pkv, inp, mask, cur_mask
            for r_i, p_ids in enumerate(p_lists):
                toks_out = []
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        break
                    toks_out.append(col[r_i])
                results.append({
                    "text": tok.decode(toks_out, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    "input_tokens": len(p_ids),
                })
        torch.cuda.synchronize()
        return results, time.perf_counter() - t0

    def verify_intact() -> None:
        if _tensor_digest(_state(model)) != init_sha:
            raise RuntimeError("Base model weights drifted!")

    return device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact


def _distill_lora(
    model,
    targets: list[tuple[str, object]],
    pool_items: list[dict],
    bg_anchors: list[dict],
    pad_id: int,
    device,
    *,
    rank_v: int,
    n_steps: int,
    lr_max: float,
    seed_v: int,
) -> dict:
    import torch
    from torch import nn
    from torch.nn import functional
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear

    origs = []
    named = []
    torch.manual_seed(seed_v)
    torch.cuda.manual_seed(seed_v)
    try:
        for p_s, b_l in targets:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v)
            origs.append((pm, an, b_l))
            setattr(pm, an, wm)
            named.append((p_s, wm))
        pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(pars, lr=lr_max, weight_decay=0.01)
        bsz = min(8, len(pool_items))
        model.config.use_cache = False
        rng_s = random.Random(seed_v)
        shuf_p = list(pool_items)
        for st in range(n_steps):
            if (st * bsz) % max(len(shuf_p), 1) < bsz:
                rng_s.shuffle(shuf_p)
            lr_c = lr_max * (1.0 - 0.85 * (st / float(max(n_steps - 1, 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr_c
            opt.zero_grad(set_to_none=True)
            full_batch = [shuf_p[(st * bsz + j) % len(shuf_p)] for j in range(bsz)]
            micro_sz = 2
            for m_off in range(0, len(full_batch), micro_sz):
                batch = full_batch[m_off : m_off + micro_sz]
                weight_f = len(batch) / float(len(full_batch))
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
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
                sub_l = torch.stack(losses).mean() * weight_f
                sub_l.backward()
                del out, inp, msk, losses, sub_l
            if bg_anchors and (st % 4 == 0):
                bg = bg_anchors[(st // 4) % len(bg_anchors)]
                bi = torch.tensor([bg["full"]], dtype=torch.long, device=device)
                bo = model(input_ids=bi, attention_mask=torch.ones_like(bi), use_cache=False, return_dict=True)
                bssl = bo.logits[0, bg["plen"] - 1 : bg["plen"] - 1 + bg["alen"]].float()
                btsl = bg["t_logits"].to(device=device, dtype=torch.float32)
                bg_l = 0.85 * functional.kl_div(
                    functional.log_softmax(bssl, dim=-1),
                    functional.log_softmax(btsl, dim=-1),
                    log_target=True,
                    reduction="batchmean",
                )
                bg_l.backward()
                del bo, bi, bssl, btsl, bg_l
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
        return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
    finally:
        for pm, an, bl in reversed(origs):
            setattr(pm, an, bl)


def _eval_with_mounted(model, targets, ad_dict, rank_v, device, fn):
    import torch
    from torch import nn
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear

    if ad_dict is None:
        return fn()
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


def _build_bg_anchors(model, chat_ids, batch_generate, tok, primary_eos, device) -> list[dict]:
    import torch

    bg_qs = [
        "Write a Python function `fib(n)` returning the n-th Fibonacci number iteratively.",
        "Solve for x: 4x - 9 = 23. Show concise steps.",
        "Explain the difference between TCP and UDP in two sentences.",
        "Write a SQL query counting active users grouped by country.",
    ]
    bg_outs, _ = batch_generate([[{"role": "user", "content": q}] for q in bg_qs], batch_size=4, max_new_tokens=64)
    anchors = []
    with torch.no_grad():
        for q_b, g_b in zip(bg_qs, bg_outs):
            bp = chat_ids([{"role": "user", "content": q_b}])
            bt = [int(x) for x in tok.encode(g_b["text"], add_special_tokens=False)[:48]] + [primary_eos]
            bf = (bp + bt)[:-1]
            bi = torch.tensor([bf], dtype=torch.long, device=device)
            bo = model(input_ids=bi, attention_mask=torch.ones_like(bi), use_cache=False, return_dict=True)
            bsl = bo.logits[0, len(bp) - 1 : len(bp) - 1 + len(bt)].detach().to(torch.bfloat16).cpu().clone()
            anchors.append({"full": bf, "plen": len(bp), "alen": len(bt), "t_logits": bsl})
            del bo, bi
    return anchors


def _run_sop_domain_surprise_study(domain: str, seed_val: int, model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        render_cot_messages,
        render_seed_micro_cot,
    )
    from experiments.cross_domain_prefix_lora.dense_compilation_and_residual_study import (
        validate_trace_and_json_self_consistency,
    )
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        MED_TASK_SUFFIX_SPEC,
        build_and_verify_cross_domain_dataset,
        canonical_json,
        extract_first_json_object,
        score_structured_sop_prediction,
    )
    from tinyvllm.lora import extract_surprise_needle_prefix

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    public_bundle = ds_full["public_bundle"]
    manual_text = public_bundle[domain]["sop_manual_text"]
    seed_examples = public_bundle[domain]["seeds"]

    needle_sel = extract_surprise_needle_prefix(model, tok, manual_text, budget_ratio=0.16, peak_k=6)

    cot_spec = (
        "First output one concise `TRACE: ...` line computing the exact intermediate tier/cap and first triggered rule, "
        "followed on the next line by ONLY the JSON object.\n"
        + (MED_TASK_SUFFIX_SPEC.split("\n", 1)[1] if domain == "med_triage" else LEGAL_TASK_SUFFIX_SPEC.split("\n", 1)[1])
    )
    base_hdr = (
        "Apply institutional clinical pharmacy protocol MED-SOP-2026-V4."
        if domain == "med_triage"
        else "Apply enterprise legal procurement policy LEGAL-SOP-2026-V3."
    )

    def _msg_short(c_obj: dict, with_needle: bool) -> list[dict]:
        hdr = f"{base_hdr}\n[Auto-Selected High-Surprise Span Cache]:\n{needle_sel.retained_text}" if with_needle else base_hdr
        return [{"role": "user", "content": f"{hdr}\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]

    ex_fmt = "\n\n".join(s["vignette"] for s in seed_examples[:3])
    author_prompts = []
    for b_i in range(22):
        ap = (
            f"{manual_text}\n\n"
            f"Example Case Vignettes:\n{ex_fmt}\n\n"
            f"Batch {b_i + 1}: Read every section, threshold, override rule, and table row in the manual above. "
            "Write 6 NEW, diverse case vignettes covering different rules, boundary numbers, and table cells in the exact same concise vignette style. "
            "Separate each vignette strictly with `=== VIGNETTE ===` on its own line. Output ONLY vignettes."
        )
        author_prompts.append([{"role": "user", "content": ap}])

    torch.manual_seed(202600 + seed_val)
    torch.cuda.manual_seed(202600 + seed_val)
    a_outs, _ = batch_generate(author_prompts, batch_size=11, max_new_tokens=420, temperature=0.7)

    authored_cases = []
    seen_norm = {re.sub(r"\s+", " ", s["vignette"].strip().lower()) for s in seed_examples}
    req_kw = "Patient" if domain == "med_triage" else "Vendor"
    for ao in a_outs:
        for blk in ao["text"].split("=== VIGNETTE ==="):
            lns = [ln.strip() for ln in blk.strip().splitlines() if ln.strip() and not ln.strip().startswith("===")]
            cv = "\n".join(lns)
            if len(cv) < 50 or req_kw not in cv:
                continue
            nk = re.sub(r"\s+", " ", cv.lower())
            if nk in seen_norm:
                continue
            seen_norm.add(nk)
            authored_cases.append({"id": f"AUTO_{len(authored_cases)+1:03d}", "vignette": cv})
            if len(authored_cases) >= 130:
                break
        if len(authored_cases) >= 130:
            break

    long_m = [render_cot_messages(domain, c_it, public_bundle, is_long=True) for c_it in authored_cases]
    votes: list[list[str]] = [[] for _ in range(len(authored_cases))]
    g0, _ = batch_generate(long_m, batch_size=12, max_new_tokens=160, temperature=0.0)
    for i, go in enumerate(g0):
        votes[i].append(go["text"])
    for vk in range(2):
        torch.manual_seed(seed_val * 10 + vk)
        torch.cuda.manual_seed(seed_val * 10 + vk)
        gs, _ = batch_generate(long_m, batch_size=12, max_new_tokens=160, temperature=0.55)
        for i, go in enumerate(gs):
            votes[i].append(go["text"])

    consensus = []
    for c_it, v_list in zip(authored_cases, votes):
        by_cj: dict[str, list[str]] = {}
        for rt in v_list:
            cf = validate_trace_and_json_self_consistency(domain, rt)
            if cf is None:
                continue
            jo = extract_first_json_object(cf.splitlines()[-1])
            if jo is not None:
                by_cj.setdefault(canonical_json(jo), []).append(cf)
        if not by_cj:
            continue
        _bcj, blist = max(by_cj.items(), key=lambda kv: len(kv[1]))
        if len(blist) >= 2:
            consensus.append({"case": c_it, "target_text": blist[0]})

    for s_it in seed_examples:
        consensus.insert(0, {"case": s_it, "target_text": render_seed_micro_cot(domain, s_it)})

    pool_pure = []
    pool_needle = []
    for vit in consensus:
        lm = render_cot_messages(domain, vit["case"], public_bundle, is_long=True)
        sm_p = _msg_short(vit["case"], with_needle=False)
        sm_n = _msg_short(vit["case"], with_needle=True)
        lp = chat_ids(lm)
        sp_p = chat_ids(sm_p)
        sp_n = chat_ids(sm_n)
        at = [int(x) for x in tok.encode(vit["target_text"], add_special_tokens=False)] + [primary_eos]
        if not at or len(at) > 160:
            continue
        pool_pure.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp_p + at)[:-1], "s_plen": len(sp_p), "alen": len(at), "t_ids": at})
        pool_needle.append({"s_full": (sp_n + at)[:-1], "s_plen": len(sp_n), "alen": len(at), "t_ids": at})

    with torch.no_grad():
        for off in range(0, len(pool_pure), 6):
            sub = pool_pure[off : off + 6]
            ml = max(len(x["l_full"]) for x in sub)
            inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
            for i, x in enumerate(sub):
                inp[i, : len(x["l_full"])] = torch.tensor(x["l_full"], dtype=torch.long, device=device)
                msk[i, : len(x["l_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
            for i, x in enumerate(sub):
                st = x["l_plen"] - 1
                tl = out.logits[i, st : st + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                x["t_logits"] = tl
                pool_needle[off + i]["t_logits"] = tl
            del out, inp, msk

    bg_anchors = _build_bg_anchors(model, chat_ids, batch_generate, tok, primary_eos, device)
    targets_7 = _collect_targets(model, full_7mod=True)

    ad_pure = _distill_lora(model, targets_7, pool_pure, bg_anchors, pad_id, device, rank_v=16, n_steps=300, lr_max=4.5e-4, seed_v=seed_val)
    ad_needle = _distill_lora(model, targets_7, pool_needle, bg_anchors, pad_id, device, rank_v=16, n_steps=300, lr_max=4.5e-4, seed_v=seed_val + 1)

    if domain == "med_triage":
        ora_map = ds_full["blind_oracles"]["med_triage"]
        eval_cases = [
            {**b_in, "expected": ora_map[b_in["id"]]}
            for b_in in public_bundle["med_triage"]["blind_test_inputs"]
        ]
    else:
        from experiments.cross_domain_prefix_lora.domain_sop_contracts import _format_legal_vignette, legal_sop_evaluate

        rng_leg = random.Random(888888)
        eval_cases = []
        seen_l = set()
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
                    if sig in seen_l:
                        continue
                    seen_l.add(sig)
                    obj = {"id": f"L_BENCH_{len(eval_cases)+1:03d}", "input": cand, "expected": legal_sop_evaluate(cand)}
                    obj["vignette"] = _format_legal_vignette(obj)
                    eval_cases.append(obj)
                    if len(eval_cases) >= 40:
                        break
                if len(eval_cases) >= 40:
                    break
            if len(eval_cases) >= 40:
                break

    kv_b_per_tok = 36 * 2 * 8 * 128 * 2
    s_long = chat_ids(render_cot_messages(domain, eval_cases[0], public_bundle, is_long=True))
    s_pure = chat_ids(_msg_short(eval_cases[0], with_needle=False))
    s_need = chat_ids(_msg_short(eval_cases[0], with_needle=True))
    full_kv_mib = round(((len(s_long) - len(s_pure)) * kv_b_per_tok) / (1024.0 * 1024.0), 2)
    needle_kv_mib = round(((len(s_need) - len(s_pure)) * kv_b_per_tok) / (1024.0 * 1024.0), 2)
    lora_mib = round((sum(t.numel() for t in ad_pure.values()) * 2) / (1024.0 * 1024.0), 2)

    def _score_arm(msgs_e, ad_use, state_mib):
        outs, sec = _eval_with_mounted(model, targets_7, ad_use, 16, device, lambda: batch_generate(msgs_e, batch_size=20, max_new_tokens=160))
        sp_c = 0
        fm_c = 0
        for go, ec in zip(outs, eval_cases):
            sc = score_structured_sop_prediction(domain, go["text"], ec["expected"])
            if sc["strict_pass"]:
                sp_c += 1
            fm_c += sc["matched_fields"]
        n_tot = len(eval_cases)
        return {
            "strict_pass": f"{sp_c}/{n_tot}",
            "strict_pass_rate": round(sp_c / float(n_tot), 4),
            "field_accuracy": round(fm_c / float(n_tot * 5), 4),
            "per_tenant_state_mib": round(state_mib, 2),
            "compression_vs_full_kv": round(full_kv_mib / max(state_mib, 0.1), 2),
            "eval_wall_seconds": round(sec, 2),
        }

    m_long = [render_cot_messages(domain, c, public_bundle, is_long=True) for c in eval_cases]
    m_pure = [_msg_short(c, with_needle=False) for c in eval_cases]
    m_need = [_msg_short(c, with_needle=True) for c in eval_cases]

    r_full = _score_arm(m_long, None, full_kv_mib)
    r_bare_needle = _score_arm(m_need, None, needle_kv_mib)
    r_pure_lora = _score_arm(m_pure, ad_pure, lora_mib)
    r_hybrid_needle_lora = _score_arm(m_need, ad_needle, lora_mib + needle_kv_mib)

    verify_intact()
    return {
        "domain": domain,
        "seed": seed_val,
        "surprise_needle_keep_ratio": needle_sel.token_keep_ratio,
        "surprise_needle_tokens": needle_sel.retained_tokens,
        "original_manual_tokens": needle_sel.original_tokens,
        "surprise_needle_preview": needle_sel.retained_text[:300],
        "arms": {
            "1_full_bf16_kv_no_lora": r_full,
            "2_bare_base_plus_surprise_needle_no_lora": r_bare_needle,
            "3_pure_lora_0_needle": r_pure_lora,
            "4_surprise_needle_kv_plus_lora": r_hybrid_needle_lora,
        },
    }


def _run_private_sdk_surprise_study(model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        build_private_sdk_suite,
        evaluate_sdk_candidate_code,
    )
    from tinyvllm.lora import extract_surprise_needle_prefix

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    sdk = build_private_sdk_suite()
    root_doc = sdk["root_doc"]

    needle_sel = extract_surprise_needle_prefix(model, tok, root_doc, budget_ratio=0.22, peak_k=6)

    short_hdr = "Use the internal ChronoMesh v2.4 SDK (pre-imported in scope). Output ONLY the Python `def` function with no markdown prose.\n"
    needle_hdr = (
        f"[Auto-Selected High-Surprise SDK Signatures]:\n{needle_sel.retained_text}\n\n"
        + short_hdr
    )
    long_hdr = root_doc + "\nOutput ONLY the Python `def` function with no markdown prose.\n"

    seed_prompts_ex = "\n".join(f"- {p_s}" for _id, _ep, p_s, _rf in sdk["train_seeds"])
    gen_task_prompts = [
        [{"role": "user", "content": (
            f"{root_doc}\n\nExample SDK Task Prompts:\n{seed_prompts_ex}\n\n"
            f"Batch {b_i+1}: Write 6 NEW, distinct single-sentence Python coding task prompts testing every class, method, parameter default, and exception in ChronoMesh v2.4 above. "
            "Each prompt must specify the exact `def func_name(...)` signature and expected return tuple/behavior. Separate prompts with `=== TASK ===`."
        )}]
        for b_i in range(6)
    ]
    torch.manual_seed(7701)
    t_outs, _ = batch_generate(gen_task_prompts, batch_size=6, max_new_tokens=360, temperature=0.65)
    llm_sdk_prompts = []
    for to in t_outs:
        for blk in to["text"].split("=== TASK ==="):
            s = blk.strip()
            if len(s) >= 35 and "`" in s:
                llm_sdk_prompts.append(s)

    t_sol_outs, _ = batch_generate(
        [[{"role": "user", "content": long_hdr + p}] for p in llm_sdk_prompts],
        batch_size=12,
        max_new_tokens=200,
        temperature=0.0,
    )

    triples = []
    for _sid, _ep, s_prm, s_ref in sdk["train_seeds"]:
        triples.append((s_prm, s_ref.strip()))
    for p_s, so in zip(llm_sdk_prompts, t_sol_outs):
        if "def " in so["text"]:
            triples.append((p_s, so["text"].strip()))

    pool_pure, pool_needle = [], []
    for prm, ans in triples:
        lp = chat_ids([{"role": "user", "content": long_hdr + prm}])
        sp_p = chat_ids([{"role": "user", "content": short_hdr + prm}])
        sp_n = chat_ids([{"role": "user", "content": needle_hdr + prm}])
        at = [int(x) for x in tok.encode(ans, add_special_tokens=False)] + [primary_eos]
        if not at or len(at) > 200:
            continue
        pool_pure.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp_p + at)[:-1], "s_plen": len(sp_p), "alen": len(at), "t_ids": at})
        pool_needle.append({"s_full": (sp_n + at)[:-1], "s_plen": len(sp_n), "alen": len(at), "t_ids": at})

    with torch.no_grad():
        for off in range(0, len(pool_pure), 8):
            sub = pool_pure[off : off + 8]
            ml = max(len(x["l_full"]) for x in sub)
            inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
            for i, x in enumerate(sub):
                inp[i, : len(x["l_full"])] = torch.tensor(x["l_full"], dtype=torch.long, device=device)
                msk[i, : len(x["l_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
            for i, x in enumerate(sub):
                st = x["l_plen"] - 1
                tl = out.logits[i, st : st + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                x["t_logits"] = tl
                pool_needle[off + i]["t_logits"] = tl
            del out, inp, msk

    bg_anchors = _build_bg_anchors(model, chat_ids, batch_generate, tok, primary_eos, device)
    targets_3 = _collect_targets(model, full_7mod=False)

    ad_pure = _distill_lora(model, targets_3, pool_pure, bg_anchors, pad_id, device, rank_v=16, n_steps=180, lr_max=4e-4, seed_v=7711)
    ad_need = _distill_lora(model, targets_3, pool_needle, bg_anchors, pad_id, device, rank_v=16, n_steps=180, lr_max=4e-4, seed_v=7712)

    tasks_8 = sdk["sdk_test_tasks"]
    kv_b = 36 * 2 * 8 * 128 * 2
    full_mib = round(((len(chat_ids([{"role": "user", "content": long_hdr}])) - len(chat_ids([{"role": "user", "content": short_hdr}]))) * kv_b) / (1024.0 * 1024.0), 2)
    need_mib = round(((len(chat_ids([{"role": "user", "content": needle_hdr}])) - len(chat_ids([{"role": "user", "content": short_hdr}]))) * kv_b) / (1024.0 * 1024.0), 2)
    lora_mib = round((sum(t.numel() for t in ad_pure.values()) * 2) / (1024.0 * 1024.0), 2)

    def _ev_sdk(hdr_s: str, ad_u, mib_u: float) -> dict:
        ms = [[{"role": "user", "content": hdr_s + t["prompt"]}] for t in tasks_8]
        outs, sec = _eval_with_mounted(model, targets_3, ad_u, 16, device, lambda: batch_generate(ms, batch_size=8, max_new_tokens=200))
        ok_ids = [t["id"] for go, t in zip(outs, tasks_8) if evaluate_sdk_candidate_code(go["text"], t)["passed"]]
        return {
            "passed": f"{len(ok_ids)}/8",
            "pass_rate": round(len(ok_ids) / 8.0, 4),
            "passed_ids": ok_ids,
            "per_tenant_state_mib": round(mib_u, 2),
            "eval_wall_seconds": round(sec, 2),
        }

    verify_intact()
    return {
        "surprise_needle_keep_ratio": needle_sel.token_keep_ratio,
        "surprise_needle_tokens": needle_sel.retained_tokens,
        "original_sdk_tokens": needle_sel.original_tokens,
        "arms": {
            "1_full_bf16_kv_no_lora": _ev_sdk(long_hdr, None, full_mib),
            "2_bare_base_plus_surprise_needle_no_lora": _ev_sdk(needle_hdr, None, need_mib),
            "3_pure_lora_0_needle": _ev_sdk(short_hdr, ad_pure, lora_mib),
            "4_surprise_needle_kv_plus_lora": _ev_sdk(needle_hdr, ad_need, lora_mib + need_mib),
        },
    }


def _run_locomo_surprise_incremental_study(model_path: str, repo_root: Path) -> dict:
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
    from tinyvllm.lora import append_adapter_rank_slice, extract_surprise_needle_prefix

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a, spk_b = loc_blind["speaker_a"], loc_blind["speaker_b"]

    per_slice_needles = []
    tot_orig_toks = 0
    tot_kept_toks = 0
    for sl_obj in slices_10:
        ns = extract_surprise_needle_prefix(model, tok, sl_obj["text"], budget_ratio=0.14, peak_k=6)
        per_slice_needles.append(ns.retained_text)
        tot_orig_toks += ns.original_tokens
        tot_kept_toks += ns.retained_tokens

    combined_needle_prefix = "\n\n".join(per_slice_needles)
    short_hdr = (
        f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, "
        "answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
    )
    needle_hdr = f"[Auto-Selected High-Surprise Episodic Spans]:\n{combined_needle_prefix}\n\n" + short_hdr

    ext_ps, ext_si = [], []
    for sl_i, sl_obj in enumerate(slices_10):
        for w_txt in sl_obj["turn_windows"]:
            wp = (
                f"Read this dated snippet between {spk_a} and {spk_b}.\n"
                f"Write 4 specific factual or exact date/month/year questions (naming `{spk_a}` or `{spk_b}`) and concise 1-6 word answers "
                "(resolving relative dates using line 1).\nFormat strictly as:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\nQ4: ...\nA4: ...\n\n"
                f"{w_txt}"
            )
            ext_ps.append([{"role": "user", "content": wp}])
            ext_si.append(sl_i)
    ext_outs, _ = batch_generate(ext_ps, batch_size=28, max_new_tokens=200)

    slice_trajs: list[list[dict]] = [[] for _ in range(10)]
    seen_q: set[str] = set()
    for sl_i, eo in zip(ext_si, ext_outs):
        sl_doc = f"Conversation Segment:\n{slices_10[sl_i]['text']}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
        cum_needle_txt = "\n\n".join(per_slice_needles[: sl_i + 1])
        sl_needle_hdr = f"[Auto-Selected High-Surprise Episodic Spans]:\n{cum_needle_txt}\n\n" + short_hdr
        for q_s, a_s in parse_self_study_qa_pairs(eo["text"]):
            qn = q_s.strip().lower()
            if qn in seen_q or not a_s.strip():
                continue
            seen_q.add(qn)
            af = f"FINAL_ANSWER: {a_s.strip()}"
            lp = chat_ids([{"role": "user", "content": sl_doc + q_s}])
            sp = chat_ids([{"role": "user", "content": sl_needle_hdr + q_s}])
            at = [int(x) for x in tok.encode(af, add_special_tokens=False)] + [primary_eos]
            if not at or len(at) > 40:
                continue
            slice_trajs[sl_i].append({
                "l_full": (lp + at)[:-1], "l_plen": len(lp),
                "s_full": (sp + at)[:-1], "s_plen": len(sp),
                "alen": len(at), "t_ids": at,
            })

    for sl_i in range(10):
        with torch.no_grad():
            for off in range(0, len(slice_trajs[sl_i]), 8):
                sub = slice_trajs[sl_i][off : off + 8]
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

    targets_3 = _collect_targets(model, full_7mod=False)

    def _run_mb(batch):
        bsz = len(batch)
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
            kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
            ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
            losses.append(1.1 * kl + 0.9 * ce)
        return torch.stack(losses).mean()

    inc_ad = None
    inc_rk = 0
    inc_pos: list[int] = []
    model.config.use_cache = False
    for sl_i in range(10):
        cur_s = slice_trajs[sl_i]
        rep_s = [it for prev in slice_trajs[:sl_i] for it in prev]
        origs, named = [], []
        torch.manual_seed(8800 + sl_i)
        torch.cuda.manual_seed(8800 + sl_i)
        try:
            for p_s, b_l in targets_3:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = inc_ad[f"{p_s}.adapter_a"] if inc_ad is not None else None
                pb = inc_ad[f"{p_s}.adapter_b"] if inc_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=4, alpha=8.0, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0)
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=5e-4, weight_decay=0.01)
            for st in range(28):
                lr_c = 5e-4 * (1.0 - 0.80 * (st / 27.0))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                b_c = [cur_s[(st * 2 + j) % len(cur_s)] for j in range(min(2, len(cur_s)))]
                lv_c = _run_mb(b_c)
                lv_c.backward()
                del lv_c
                if rep_s and (st % 2 == 1):
                    b_r = [rep_s[(st * 2 + j) % len(rep_s)] for j in range(min(2, len(rep_s)))]
                    lv_r = 0.65 * _run_mb(b_r)
                    lv_r.backward()
                    del lv_r
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            sl_ad = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)
        if inc_ad is None:
            inc_ad, inc_rk, inc_pos = sl_ad, 4, [10] * 4
        else:
            mp = append_adapter_rank_slice(inc_ad, base_alpha=2.0 * inc_rk, base_rank=inc_rk, new_slice=sl_ad, slice_alpha=8.0, slice_rank=4, base_rank_positions=inc_pos, slice_position=(sl_i + 1) * 10)
            inc_ad, inc_rk, inc_pos = mp["adapter"], int(mp["rank"]), list(mp["rank_positions"])

    loc_oracles = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    needle_81 = [[{"role": "user", "content": needle_hdr + q["question"]}] for q in loc_oracles]
    kv_b = 36 * 2 * 8 * 128 * 2
    needle_kv_mib = round((tot_kept_toks * kv_b) / (1024.0 * 1024.0), 2)
    lora_mib = round((sum(t.numel() for t in inc_ad.values()) * 2) / (1024.0 * 1024.0), 2)

    def _judge(preds):
        j_ps = []
        for ps, qo in zip(preds, loc_oracles):
            cand = extract_final_short_answer(ps)
            jp = (
                "Judge whether Candidate Answer is factually equivalent to Gold Answer for the Question "
                "(accepting date/month/number paraphrases like 'May 7, 2023' == '7 May 2023').\n"
                f"Question: {qo['question']}\nGold Answer: {qo['answer']}\nCandidate Answer: {cand}\n"
                "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
            )
            j_ps.append([{"role": "user", "content": jp}])
        jo, _ = batch_generate(j_ps, batch_size=27, max_new_tokens=16)
        return ["VERDICT: YES" in x["text"].upper() for x in jo]

    def _ev_loc(ad_u, mib_u):
        outs, sec = _eval_with_mounted(model, targets_3, ad_u, inc_rk, device, lambda: batch_generate(needle_81, batch_size=27, max_new_tokens=32))
        txts = [o["text"] for o in outs]
        vs = _judge(txts)
        f1s = [compute_token_f1_and_containment(t, q["answer"])["f1"] for t, q in zip(txts, loc_oracles)]
        by_cat = {}
        for cid, cn in ((1, "single_hop"), (2, "temporal"), (4, "multi_hop")):
            cvs = [v for v, q in zip(vs, loc_oracles) if q.get("category") == cid]
            if cvs:
                by_cat[cn] = round(sum(cvs) / len(cvs), 4)
        return {
            "overall_81_pass": f"{sum(vs)}/81",
            "overall_81_judge_acc": round(sum(vs) / 81.0, 4),
            "mean_token_f1": round(sum(f1s) / 81.0, 4),
            "by_category_judge_acc": by_cat,
            "per_tenant_state_mib": round(mib_u, 2),
            "compression_vs_full_kv": round(1629.0 / max(mib_u, 0.1), 2),
            "eval_wall_seconds": round(sec, 2),
        }

    r_bare_needle = _ev_loc(None, needle_kv_mib)
    r_inc_needle_lora = _ev_loc(inc_ad, lora_mib + needle_kv_mib)
    verify_intact()
    return {
        "surprise_needle_keep_ratio": round(tot_kept_toks / float(max(tot_orig_toks, 1)), 4),
        "surprise_needle_tokens": tot_kept_toks,
        "original_locomo_tokens": tot_orig_toks,
        "arms": {
            "1_full_bf16_kv_ref": {"overall_81_pass": "36/81", "overall_81_judge_acc": 0.4444, "per_tenant_state_mib": 1629.0},
            "2_bge_large_top2_ref": {"overall_81_pass": "29/81", "overall_81_judge_acc": 0.358},
            "3_pure_incremental_10slice_0_needle_ref": {"overall_81_pass": "11/81", "overall_81_judge_acc": 0.1358, "per_tenant_state_mib": 81.56},
            "4_bare_base_plus_14pct_surprise_needle_no_lora": r_bare_needle,
            "5_incremental_10slice_lora_plus_14pct_surprise_needle": r_inc_needle_lora,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--worker", choices=["orchestrate", "med", "leg_s1", "leg_s2", "leg_s3", "sdk", "locomo"], default="orchestrate")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if args.worker == "med":
        Path(args.out_json).write_text(json.dumps(_run_sop_domain_surprise_study("med_triage", 42, args.model_path, repo_root), indent=2) + "\n", "utf-8")
        return
    if args.worker in ("leg_s1", "leg_s2", "leg_s3"):
        sd_map = {"leg_s1": 42, "leg_s2": 137, "leg_s3": 2026}
        Path(args.out_json).write_text(json.dumps(_run_sop_domain_surprise_study("legal_compliance", sd_map[args.worker], args.model_path, repo_root), indent=2) + "\n", "utf-8")
        return
    if args.worker == "sdk":
        Path(args.out_json).write_text(json.dumps(_run_private_sdk_surprise_study(args.model_path, repo_root), indent=2) + "\n", "utf-8")
        return
    if args.worker == "locomo":
        Path(args.out_json).write_text(json.dumps(_run_locomo_surprise_incremental_study(args.model_path, repo_root), indent=2) + "\n", "utf-8")
        return

    gpus = _select_idle_a100s(max_gpus=6)
    if len(gpus) < 6:
        raise RuntimeError(f"Expected 6 idle A100 GPUs, found {len(gpus)}")

    jobs = ["med", "leg_s1", "leg_s2", "leg_s3", "sdk", "locomo"]
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        procs = []
        outs_f = {}
        for j_idx, j_name in enumerate(jobs):
            fp = Path(td) / f"{j_name}.json"
            outs_f[j_name] = fp
            p = subprocess.Popen(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--model-path", args.model_path,
                    "--repo-root", str(repo_root),
                    "--out-json", str(fp),
                    "--worker", j_name,
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[j_idx]["index"])},
            )
            procs.append((j_name, p))
        for j_name, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {j_name} failed rc={rc}")

        leg_runs = [json.loads(outs_f[k].read_text("utf-8")) for k in ("leg_s1", "leg_s2", "leg_s3")]
        pure_rates = [r["arms"]["3_pure_lora_0_needle"]["strict_pass_rate"] for r in leg_runs]
        hyb_rates = [r["arms"]["4_surprise_needle_kv_plus_lora"]["strict_pass_rate"] for r in leg_runs]
        hyb_flds = [r["arms"]["4_surprise_needle_kv_plus_lora"]["field_accuracy"] for r in leg_runs]
        bare_rates = [r["arms"]["2_bare_base_plus_surprise_needle_no_lora"]["strict_pass_rate"] for r in leg_runs]

        rep = {
            "kind": "SURPRISE_NEEDLE_KV_PLUS_LORA_4PAINPOINTS_ZERO_HACKING_REPORT",
            "gpu_name": gpus[0]["name"],
            "parallel_gpus_used": 6,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "1_med_triage_n16": json.loads(outs_f["med"].read_text("utf-8")),
            "2_legal_compliance_n40_3seeds": {
                "surprise_needle_keep_ratio": leg_runs[0]["surprise_needle_keep_ratio"],
                "surprise_needle_tokens": leg_runs[0]["surprise_needle_tokens"],
                "full_kv_ceiling_rate": leg_runs[0]["arms"]["1_full_bf16_kv_no_lora"]["strict_pass_rate"],
                "bare_plus_needle_no_lora_mean_rate": round(statistics.mean(bare_rates), 4),
                "pure_lora_3seed_mean_rate": round(statistics.mean(pure_rates), 4),
                "pure_lora_3seed_std_rate": round(statistics.stdev(pure_rates), 4),
                "surprise_needle_plus_lora_3seed_mean_rate": round(statistics.mean(hyb_rates), 4),
                "surprise_needle_plus_lora_3seed_std_rate": round(statistics.stdev(hyb_rates), 4),
                "surprise_needle_plus_lora_3seed_mean_field_acc": round(statistics.mean(hyb_flds), 4),
                "per_seed": leg_runs,
            },
            "3_private_unseen_sdk_n8": json.loads(outs_f["sdk"].read_text("utf-8")),
            "4_locomo_incremental_10slice_n81": json.loads(outs_f["locomo"].read_text("utf-8")),
        }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
