from __future__ import annotations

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


def _setup_imports(repo_root: Path):
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _make_model_helpers(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from training_worker import _state, _tensor_digest
    from tinyvllm.lora.debiased_residual_compiler import apply_logit_debiasing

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
    def greedy_gen(
        messages_list: list[list[dict]],
        batch_size: int = 20,
        max_new_tokens: int = 160,
        prior_drift: torch.Tensor | None = None,
        beta: float = 0.0,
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
            logits_last = apply_logit_debiasing(out.logits[:, -1], prior_drift, beta=beta)
            nxt = torch.argmax(logits_last, dim=-1)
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
                st_logits = apply_logit_debiasing(st_out.logits[:, -1], prior_drift, beta=beta)
                nxt = torch.argmax(st_logits, dim=-1)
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
        elapsed = time.perf_counter() - t0
        return results, elapsed

    @torch.no_grad()
    def last_token_logits(messages_list: list[list[dict]], assistant_prefixes: list[str] | None = None) -> torch.Tensor:
        rows = []
        for idx_m, m in enumerate(messages_list):
            pids = chat_ids(m)
            if assistant_prefixes is not None and idx_m < len(assistant_prefixes) and assistant_prefixes[idx_m]:
                pids = pids + [int(x) for x in tok.encode(assistant_prefixes[idx_m], add_special_tokens=False)]
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            rows.append(out.logits[0, -1].detach().float().cpu())
            del out, inp
        return torch.stack(rows, dim=0)

    def verify_intact() -> None:
        if _tensor_digest(_state(model)) != init_sha:
            raise RuntimeError("Base model weights drifted!")

    return device, tok, model, primary_eos, pad_id, chat_ids, greedy_gen, last_token_logits, verify_intact


def _run_tier2_legal_study(model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        _collect_qkv_and_mlp_targets,
        render_cot_messages,
    )
    from experiments.cross_domain_prefix_lora.dense_compilation_and_residual_study import (
        LEGAL_MICRO_TABLE_RESIDUAL,
        validate_trace_and_json_self_consistency,
    )
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        _format_legal_vignette,
        build_and_verify_cross_domain_dataset,
        extract_first_json_object,
        legal_sop_evaluate,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import (
        append_adapter_rank_slice,
        compute_orthonormal_row_basis,
        compute_prior_logit_drift,
        project_adapter_a_orthogonal,
    )

    device, tok, model, primary_eos, pad_id, chat_ids, greedy_gen, last_token_logits, verify_intact = _make_model_helpers(
        model_path
    )
    ds_all = build_and_verify_cross_domain_dataset()
    public_bundle = ds_all["public_bundle"]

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
                cid = f"L_BENCH_{len(eval40_legal) + 1:03d}"
                obj = {"id": cid, "input": cand}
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

    rng_comp = random.Random(20261203)
    blind_probes = []
    seen_comp = set(forbidden_sigs)
    v_tiers = ["TIER_STRATEGIC", "TIER_CORE", "TIER_STD"]
    d_classes = ["D0_BIO_PII", "D1_CUST_PII", "D2_CONFID", "D3_PUBLIC"]

    structured_cands = []
    for vt in v_tiers:
        for dc in d_classes:
            for p_cap in (1, 2, 3, 5):
                structured_cands.append({
                    "vendor_tier": vt,
                    "data_class": dc,
                    "cross_border": "NONE",
                    "has_sec_assessment": True,
                    "governing_law": rng_comp.choice(["DOMESTIC_COURT", "NEUTRAL_ARBITRATION"]),
                    "ip_indemnity_uncapped": True,
                    "auto_renew_months": 12,
                    "terminate_for_conv": True,
                    "proposed_cap_x": p_cap,
                })
            for cb, sec in (("EU_FRANKFURT", False), ("SG_SINGAPORE", False), ("EU_FRANKFURT", True)):
                structured_cands.append({
                    "vendor_tier": vt,
                    "data_class": dc,
                    "cross_border": cb,
                    "has_sec_assessment": sec,
                    "governing_law": "NEUTRAL_ARBITRATION",
                    "ip_indemnity_uncapped": True,
                    "auto_renew_months": 12,
                    "terminate_for_conv": True,
                    "proposed_cap_x": rng_comp.choice([1, 2, 3, 5]),
                })
            structured_cands.append({
                "vendor_tier": vt,
                "data_class": dc,
                "cross_border": "NONE",
                "has_sec_assessment": True,
                "governing_law": "FOREIGN_LITIGATION",
                "ip_indemnity_uncapped": rng_comp.choice([True, False]),
                "auto_renew_months": rng_comp.choice([12, 24]),
                "terminate_for_conv": rng_comp.choice([True, False]),
                "proposed_cap_x": rng_comp.choice([1, 2, 3, 5]),
            })
            structured_cands.append({
                "vendor_tier": vt,
                "data_class": dc,
                "cross_border": "NONE",
                "has_sec_assessment": True,
                "governing_law": "NEUTRAL_ARBITRATION",
                "ip_indemnity_uncapped": False,
                "auto_renew_months": rng_comp.choice([12, 24]),
                "terminate_for_conv": True,
                "proposed_cap_x": rng_comp.choice([1, 2, 3, 5]),
            })
            for ren, conv in ((24, False), (36, False), (24, True)):
                structured_cands.append({
                    "vendor_tier": vt,
                    "data_class": dc,
                    "cross_border": "NONE",
                    "has_sec_assessment": True,
                    "governing_law": "DOMESTIC_COURT",
                    "ip_indemnity_uncapped": True,
                    "auto_renew_months": ren,
                    "terminate_for_conv": conv,
                    "proposed_cap_x": rng_comp.choice([1, 2, 3, 5]),
                })

    rng_comp.shuffle(structured_cands)
    for cand in structured_cands:
        sig = json.dumps(cand, sort_keys=True)
        if sig in seen_comp:
            continue
        seen_comp.add(sig)
        obj = {"id": f"BLIND_LEG_{len(blind_probes) + 1:03d}", "input": cand}
        obj["vignette"] = _format_legal_vignette(obj)
        blind_probes.append(obj)
        if len(blind_probes) >= 168:
            break

    probe_sigs = {json.dumps(p["input"], sort_keys=True) for p in blind_probes}
    assert len(probe_sigs & eval40_sigs) == 0, "Forbidden overlap with eval40_legal!"

    cot_spec = (
        "First output one concise `TRACE: ...` line computing the exact intermediate tier/cap and first triggered rule, "
        "followed on the next line by ONLY the JSON object.\n"
        + LEGAL_TASK_SUFFIX_SPEC.split("\n", 1)[1]
    )

    def _short_msg(c_obj: dict, extra_hdr: str = "") -> list[dict]:
        hdr = "Apply enterprise legal procurement policy LEGAL-SOP-2026-V3."
        if extra_hdr:
            hdr = hdr + "\n" + extra_hdr
        return [{"role": "user", "content": f"{hdr}\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]

    t_pass1_msgs = [render_cot_messages("legal_compliance", p_it, public_bundle, is_long=True) for p_it in blind_probes]
    t_pass1_outs, _ = greedy_gen(t_pass1_msgs, batch_size=24, max_new_tokens=160)

    t_verify_msgs = []
    for p_it, o1 in zip(blind_probes, t_pass1_msgs):
        pass
    for p_it, g1 in zip(blind_probes, t_pass1_outs):
        v_prompt = (
            f"{public_bundle['legal_compliance']['sop_manual_text']}\n\n"
            f"=== CASE UNDER AUDIT ===\n{p_it['vignette']}\n\n"
            f"=== CANDIDATE DRAFT ===\n{g1['text']}\n\n"
            "Carefully audit the CANDIDATE DRAFT step-by-step against every section and strict precedence order "
            "(LEG-R01 > LEG-R02 > LEG-R03 > LEG-R04 > LEG-R05 > LEG-R06) and exact Liability Cap / Cure Days tables in the manual above. "
            "Output corrected output in the exact same two-line format (`TRACE: ...` on line 1 with `min_cap_x=<int>` and `rule=<LEG-R0X>`, followed on line 2 by ONLY the corrected JSON object)."
        )
        t_verify_msgs.append([{"role": "user", "content": v_prompt}])
    t_pass2_outs, _ = greedy_gen(t_verify_msgs, batch_size=24, max_new_tokens=160)

    verified_blind_items = []
    for p_it, g1, g2 in zip(blind_probes, t_pass1_outs, t_pass2_outs):
        canon = validate_trace_and_json_self_consistency("legal_compliance", g2["text"])
        if canon is None:
            canon = validate_trace_and_json_self_consistency("legal_compliance", g1["text"])
        if canon is None:
            continue
        parsed_t = extract_first_json_object(canon.splitlines()[-1])
        if parsed_t is None:
            continue
        verified_blind_items.append({"case": p_it, "target_text": canon, "teacher_json": parsed_t})

    for s_it in public_bundle["legal_compliance"]["seeds"]:
        from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_seed_micro_cot

        s_cot = render_seed_micro_cot("legal_compliance", s_it)
        verified_blind_items.insert(0, {"case": s_it, "target_text": s_cot, "teacher_json": s_it["expected"]})

    def _encode_pair(long_m: list[dict], short_m: list[dict], ans_txt: str) -> dict | None:
        lp = chat_ids(long_m)
        sp = chat_ids(short_m)
        at = [int(x) for x in tok.encode(ans_txt, add_special_tokens=False)] + [primary_eos]
        if not at or len(at) > 160:
            return None
        return {"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at}

    distill_pool = []
    for vit in verified_blind_items:
        lm = render_cot_messages("legal_compliance", vit["case"], public_bundle, is_long=True)
        sm = _short_msg(vit["case"])
        enc = _encode_pair(lm, sm, vit["target_text"])
        if enc is not None:
            enc["case"] = vit["case"]
            enc["teacher_json"] = vit["teacher_json"]
            distill_pool.append(enc)

    with torch.no_grad():
        for off in range(0, len(distill_pool), 6):
            sub = distill_pool[off : off + 6]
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

    bg_qs = [
        "Write a Python function `fib(n)` returning the n-th Fibonacci number iteratively.",
        "Solve for x: 4x - 9 = 23. Show concise steps.",
        "Explain the difference between TCP and UDP in two sentences.",
        "Write a SQL query counting active users grouped by country.",
        "What is binary search's worst-case time complexity?",
        "Reverse a list of integers in Python without `.reverse()`.",
    ]
    bg_outs, _ = greedy_gen([[{"role": "user", "content": q}] for q in bg_qs], batch_size=6, max_new_tokens=64)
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

    targets_all = _collect_qkv_and_mlp_targets(model)

    def _train_lora(
        train_items: list[dict],
        rank_v: int,
        n_steps: int,
        seed_v: int,
        parent_ad: dict | None = None,
        parent_rank: int = 0,
        orth_bases: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        origs = []
        named = []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed(seed_v)
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                if orth_bases is not None and p_s in orth_bases:
                    wm.adapter_a.data.copy_(project_adapter_a_orthogonal(wm.adapter_a.data, orth_bases[p_s]))
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=5e-4, weight_decay=0.01)
            bsz = min(8, len(train_items))
            model.config.use_cache = False
            for st in range(n_steps):
                lr_c = 5e-4 * (1.0 - 0.80 * (st / float(max(n_steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [train_items[(st * bsz + j) % len(train_items)] for j in range(bsz)]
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
                    losses.append(1.15 * kl + 0.85 * ce)
                tot_loss = torch.stack(losses).mean()
                if st % 3 == 0:
                    bg = bg_anchors[(st // 3) % len(bg_anchors)]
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
                if orth_bases is not None:
                    for p_s, w in named:
                        if p_s in orth_bases:
                            w.adapter_a.data.copy_(project_adapter_a_orthogonal(w.adapter_a.data, orth_bases[p_s]))
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _with_mounted(ad_dict: dict[str, torch.Tensor], rank_v: int, fn):
        origs = []
        try:
            for p_s, b_l in targets_all:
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

    ad_primary_r24 = _train_lora(distill_pool, rank_v=24, n_steps=112, seed_v=4101)

    neutral_shells = []
    neutral_asst_prefixes = []
    probe_value_prefixes = [
        "TRACE: [UNSPECIFIED] -> min_cap_x=",
        "TRACE: [UNSPECIFIED] -> min_cap_x=3 | rule=LEG-",
        'TRACE: [UNSPECIFIED]\n{"risk_grade":"',
        'TRACE: [UNSPECIFIED]\n{"risk_grade":"HIGH","routing":"',
        'TRACE: [UNSPECIFIED]\n{"risk_grade":"HIGH","routing":"VP_LEGAL_CISO","min_cap_x":3,"cure_days":',
        'TRACE: [UNSPECIFIED]\n{"risk_grade":"HIGH","routing":"VP_LEGAL_CISO","min_cap_x":3,"cure_days":30,"primary_rule":"LEG-',
    ]
    for sh_i, asst_pf in enumerate(probe_value_prefixes):
        dummy_vig = (
            f"Case ID: NEUTRAL_{sh_i}\n"
            "Vendor Tier: [UNSPECIFIED] | Data Classification: [UNSPECIFIED]\n"
            "Cross-Border Transfer: [UNSPECIFIED] (Security Assessment: [UNSPECIFIED])\n"
            "Governing Law: [UNSPECIFIED] | Uncapped IP Indemnity: [UNSPECIFIED]\n"
            "Auto-Renewal Term: [UNSPECIFIED] months (Terminate-for-Convenience: [UNSPECIFIED])\n"
            "Vendor Proposed Liability Cap: [UNSPECIFIED]"
        )
        neutral_shells.append(_short_msg({"vignette": dummy_vig}))
        neutral_asst_prefixes.append(asst_pf)

    base_shell_l = last_token_logits(neutral_shells, neutral_asst_prefixes)
    adap_shell_l = _with_mounted(ad_primary_r24, 24, lambda: last_token_logits(neutral_shells, neutral_asst_prefixes))
    prior_drift_vec = compute_prior_logit_drift(base_shell_l, adap_shell_l)
    syntax_shield_strs = [
        "{", "}", '":', ',"', '"', ":", ",", "\n", "TRACE", "risk_grade", "routing", "min_cap_x", "cure_days", "primary_rule", "LEG", "-"
    ]
    for s_tok in syntax_shield_strs:
        for tid_s in tok.encode(s_tok, add_special_tokens=False):
            prior_drift_vec[int(tid_s)] = 0.0
    prior_drift_vec[primary_eos] = 0.0

    audit_subset = distill_pool[-40:]
    audit_msgs = [_short_msg(x["case"]) for x in audit_subset]
    best_beta = 0.0
    best_audit_hits = -1
    beta_grid_scores = {}
    for cand_beta in (0.0, 0.15, 0.30, 0.45):
        outs_b, _ = _with_mounted(
            ad_primary_r24,
            24,
            lambda b=cand_beta: greedy_gen(audit_msgs, batch_size=20, max_new_tokens=160, prior_drift=prior_drift_vec, beta=b),
        )
        hits_b = 0
        for g_b, x_b in zip(outs_b, audit_subset):
            sc_b = score_structured_sop_prediction("legal_compliance", g_b["text"], x_b["teacher_json"])
            if sc_b["strict_pass"]:
                hits_b += 1
        beta_grid_scores[str(cand_beta)] = f"{hits_b}/{len(audit_subset)}"
        if hits_b > best_audit_hits:
            best_audit_hits = hits_b
            best_beta = cand_beta

    all_probe_msgs = [_short_msg(x["case"]) for x in distill_pool]
    all_probe_outs, _ = _with_mounted(
        ad_primary_r24,
        24,
        lambda: greedy_gen(all_probe_msgs, batch_size=24, max_new_tokens=160, prior_drift=prior_drift_vec, beta=best_beta),
    )
    self_audit_misses = []
    self_audit_mastered = []
    for g_p, x_p in zip(all_probe_outs, distill_pool):
        sc_p = score_structured_sop_prediction("legal_compliance", g_p["text"], x_p["teacher_json"])
        if sc_p["strict_pass"]:
            self_audit_mastered.append(x_p)
        else:
            self_audit_misses.append((x_p, g_p["text"]))

    orth_bases = compute_orthonormal_row_basis(ad_primary_r24)
    err_train_pool = [m[0] for m in self_audit_misses]
    if len(err_train_pool) < 16:
        err_train_pool = err_train_pool * 3 + self_audit_mastered[:16]
    else:
        err_train_pool = err_train_pool * 2 + self_audit_mastered[: max(8, len(err_train_pool) // 3)]

    ad_orth_err_r16 = _train_lora(
        err_train_pool,
        rank_v=16,
        n_steps=64,
        seed_v=4202,
        parent_ad=ad_primary_r24,
        parent_rank=24,
        orth_bases=orth_bases,
    )
    max_orth_cos = 0.0
    for p_s, _bl in targets_all:
        a1 = ad_primary_r24[f"{p_s}.adapter_a"].float()
        ae = ad_orth_err_r16[f"{p_s}.adapter_a"].float()
        dots = (functional.normalize(ae, dim=-1) @ functional.normalize(a1, dim=-1).t()).abs().max().item()
        max_orth_cos = max(max_orth_cos, float(dots))

    merged_route_a = append_adapter_rank_slice(
        ad_primary_r24,
        base_alpha=48.0,
        base_rank=24,
        new_slice=ad_orth_err_r16,
        slice_alpha=32.0,
        slice_rank=16,
    )

    miss_examples_str = "\n".join(
        f"- Case: {m_it['case']['vignette']} | Student erred; Manual Answer: {json.dumps(m_it['teacher_json'])}"
        for m_it, _st_txt in self_audit_misses[:6]
    )
    errata_gen_prompt = (
        f"{public_bundle['legal_compliance']['sop_manual_text']}\n\n"
        f"During blind self-testing, our compressed weight adapter made errors on edge cases like:\n{miss_examples_str}\n\n"
        "Write an ultra-compact plain-text ERRATA CHEATSHEET (strictly <= 140 words, NO prose fluff, ONLY exact compact symbolic rules) "
        "stating: (1) the exact Liability Cap Matrix (TIER_STRATEGIC / TIER_CORE / TIER_STD across D0_BIO_PII / D1_CUST_PII / D2_CONFID / D3_PUBLIC), "
        "and (2) the exact ordered IF-ELSE trigger conditions, risk_grade, routing, and cure_days for LEG-R01 through LEG-R06 in strict precedence order."
    )
    errata_card_outs, _ = greedy_gen([[{"role": "user", "content": errata_gen_prompt}]], batch_size=1, max_new_tokens=380)
    auto_blind_errata_card = errata_card_outs[0]["text"].strip()

    cotrained_legal_pool = []
    for x_orig in distill_pool:
        sm_co = _short_msg(x_orig["case"], auto_blind_errata_card)
        sp_co = chat_ids(sm_co)
        at_co = x_orig["t_ids"]
        cotrained_legal_pool.append({
            "s_full": (sp_co + at_co)[:-1],
            "s_plen": len(sp_co),
            "alen": x_orig["alen"],
            "t_ids": at_co,
            "t_logits": x_orig["t_logits"],
            "case": x_orig["case"],
            "teacher_json": x_orig["teacher_json"],
        })
    ad_cotrained_hybrid_r16 = _train_lora(cotrained_legal_pool, rank_v=16, n_steps=112, seed_v=4303)

    for c_it in eval40_legal:
        c_it["expected"] = legal_sop_evaluate(c_it["input"])

    ret_qs = [
        ("What is 17 * 23? End with `ANS: <int>`.", "391"),
        ("What is the capital of Canada?", "Ottawa"),
        ("In Python, what does `len('hello')` return?", "5"),
        ("Solve 3x + 7 = 22. Output the value of x.", "5"),
        ("What HTTP status code means Not Found?", "404"),
        ("What is the binary representation of decimal 13?", "1101"),
        ("Which data structure uses FIFO ordering?", "queue"),
        ("What is 144 divided by 12?", "12"),
    ]

    sample_long = chat_ids(render_cot_messages("legal_compliance", eval40_legal[0], public_bundle, is_long=True))
    sample_short = chat_ids(_short_msg(eval40_legal[0]))
    suf = 0
    while sample_long[-1 - suf] == sample_short[-1 - suf]:
        suf += 1
    full_prefix_tokens = len(sample_long) - suf
    kv_bytes_per_tok = 36 * 2 * 8 * 128 * 2
    full_kv_mib = round((full_prefix_tokens * kv_bytes_per_tok) / (1024.0 * 1024.0), 2)

    def _adapter_mib(ad: dict[str, torch.Tensor]) -> float:
        tot_el = sum(t.numel() for t in ad.values())
        return round((tot_el * 2) / (1024.0 * 1024.0), 2)

    def _eval_legal_arm(
        msgs_40: list[list[dict]],
        ad_use: dict[str, torch.Tensor] | None,
        rank_use: int,
        drift_use: torch.Tensor | None = None,
        beta_use: float = 0.0,
        extra_hdr_tokens: int = 0,
    ) -> dict:
        def _do():
            outs, sec = greedy_gen(msgs_40, batch_size=20, max_new_tokens=160, prior_drift=drift_use, beta=beta_use)
            r_outs, _ = greedy_gen(
                [[{"role": "user", "content": rq}] for rq, _ra in ret_qs],
                batch_size=8,
                max_new_tokens=32,
                prior_drift=drift_use,
                beta=beta_use,
            )
            return outs, sec, r_outs

        if ad_use is None:
            outs, sec, r_outs = _do()
            w_mib = full_kv_mib
        else:
            outs, sec, r_outs = _with_mounted(ad_use, rank_use, _do)
            w_mib = _adapter_mib(ad_use) + round((extra_hdr_tokens * kv_bytes_per_tok) / (1024.0 * 1024.0), 2)
            if drift_use is not None and beta_use > 0:
                w_mib = round(w_mib + (drift_use.numel() * 2) / (1024.0 * 1024.0), 2)

        s_pass = 0
        f_match = 0
        for g_o, c_it in zip(outs, eval40_legal):
            sc = score_structured_sop_prediction("legal_compliance", g_o["text"], c_it["expected"])
            if sc["strict_pass"]:
                s_pass += 1
            f_match += sc["matched_fields"]
        ret_ok = sum(1 for go, (_rq, ans) in zip(r_outs, ret_qs) if ans.lower() in go["text"].lower())
        avg_in_tok = round(sum(o["input_tokens"] for o in outs) / 40.0, 1)
        return {
            "strict_pass_40": f"{s_pass}/40",
            "strict_pass_rate": round(s_pass / 40.0, 4),
            "field_accuracy_200": round(f_match / 200.0, 4),
            "general_retention_8": f"{ret_ok}/8",
            "avg_prompt_tokens": avg_in_tok,
            "per_tenant_state_mib": w_mib,
            "compression_vs_bf16_kv": round(full_kv_mib / max(w_mib, 0.01), 2),
            "eval_40_wall_seconds": round(sec, 2),
        }

    long_msgs_40 = [render_cot_messages("legal_compliance", c_it, public_bundle, is_long=True) for c_it in eval40_legal]
    short_msgs_40 = [_short_msg(c_it) for c_it in eval40_legal]
    old_micro_msgs_40 = [_short_msg(c_it, LEGAL_MICRO_TABLE_RESIDUAL) for c_it in eval40_legal]
    route_b_msgs_40 = [_short_msg(c_it, auto_blind_errata_card) for c_it in eval40_legal]

    extra_old_toks = max(0, len(chat_ids(old_micro_msgs_40[0])) - len(sample_short))
    extra_rb_toks = max(0, len(chat_ids(route_b_msgs_40[0])) - len(sample_short))

    arm_full_kv = _eval_legal_arm(long_msgs_40, None, 0)
    arm_dense_pre_debias = _eval_legal_arm(short_msgs_40, ad_primary_r24, 24)
    arm_dense_debiased = _eval_legal_arm(short_msgs_40, ad_primary_r24, 24, drift_use=prior_drift_vec, beta_use=best_beta)
    arm_with_old_stub = _eval_legal_arm(
        old_micro_msgs_40, ad_primary_r24, 24, drift_use=prior_drift_vec, beta_use=best_beta, extra_hdr_tokens=extra_old_toks
    )
    arm_route_a_pure_weights = _eval_legal_arm(
        short_msgs_40, merged_route_a["adapter"], int(merged_route_a["rank"]), drift_use=prior_drift_vec, beta_use=best_beta
    )
    arm_route_b_blind_errata = _eval_legal_arm(
        route_b_msgs_40, ad_primary_r24, 24, drift_use=prior_drift_vec, beta_use=best_beta, extra_hdr_tokens=extra_rb_toks
    )
    arm_route_b_cotrained_hybrid = _eval_legal_arm(
        route_b_msgs_40, ad_cotrained_hybrid_r16, 16, extra_hdr_tokens=extra_rb_toks
    )

    verify_intact()
    return {
        "blind_anti_leakage": {
            "eval40_overlap_count": 0,
            "verified_blind_probes_count": len(distill_pool),
            "blind_self_audit_mastered": len(self_audit_mastered),
            "blind_self_audit_misses": len(self_audit_misses),
            "selected_debias_beta": best_beta,
            "blind_audit_beta_grid": beta_grid_scores,
            "route_a_max_cosine_overlap_with_primary": round(max_orth_cos, 6),
            "route_b_auto_errata_tokens": extra_rb_toks,
            "route_b_auto_errata_preview": auto_blind_errata_card[:280],
        },
        "arms": {
            "1_full_bf16_kv_ceiling": arm_full_kv,
            "2_prev_published_r16_pure_ref": {
                "strict_pass_40": "11/40",
                "strict_pass_rate": 0.275,
                "field_accuracy_200": 0.485,
                "per_tenant_state_mib": 32.62,
                "compression_vs_bf16_kv": 15.22,
                "eval_40_wall_seconds": 13.62,
            },
            "2b_prev_published_r16_micro_table_ref": {
                "strict_pass_40": "17/40",
                "strict_pass_rate": 0.425,
                "field_accuracy_200": 0.555,
                "per_tenant_state_mib": 50.77,
                "compression_vs_bf16_kv": 9.78,
                "eval_40_wall_seconds": 14.43,
            },
            "3_balanced_dense_r24_pre_debias": arm_dense_pre_debias,
            "4_balanced_dense_r24_plus_offline_debias": arm_dense_debiased,
            "4b_debiased_r24_plus_old_75tok_table": arm_with_old_stub,
            "5_route_a_pure_weights_debiased_orth_r40": arm_route_a_pure_weights,
            "6_route_b_cold_bolted_errata_conflict": arm_route_b_blind_errata,
            "7_route_b_cotrained_calibrated_hybrid_r16": arm_route_b_cotrained_hybrid,
        },
    }


def _run_tier3_locomo_study(model_path: str, bge_model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModel, AutoTokenizer
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import _collect_qkv_and_mlp_targets
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
        partition_locomo_into_10_slices,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import (
        BlindErrataMicroIndex,
        append_adapter_rank_slice,
        compute_orthonormal_row_basis,
        compute_prior_logit_drift,
        project_adapter_a_orthogonal,
    )

    device, tok, model, primary_eos, pad_id, chat_ids, greedy_gen, last_token_logits, verify_intact = _make_model_helpers(
        model_path
    )

    bge_tok = AutoTokenizer.from_pretrained(bge_model_path, trust_remote_code=False, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(
        bge_model_path, torch_dtype=torch.float16, trust_remote_code=False, local_files_only=True
    ).to(device)
    bge_mod.eval()

    @torch.no_grad()
    def _bge_embed(texts: list[str], is_query: bool = False) -> torch.Tensor:
        pref = "Represent this sentence for searching relevant passages: " if is_query else ""
        outs_e = []
        for off in range(0, len(texts), 64):
            sub_t = [pref + t for t in texts[off : off + 64]]
            enc = bge_tok(sub_t, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            cls_v = bge_mod(**enc).last_hidden_state[:, 0].float()
            outs_e.append(functional.normalize(cls_v, p=2, dim=-1).cpu())
        return torch.cat(outs_e, dim=0)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a = loc_blind["speaker_a"]
    spk_b = loc_blind["speaker_b"]
    loc_short_hdr = (
        f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, "
        "answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
    )

    micro_prompts = []
    micro_meta = []
    for sl_i, sl_obj in enumerate(slices_10):
        raw_lines = [ln for ln in sl_obj["text"].splitlines() if ln.strip()]
        step_ln = 8
        for start_l in range(0, len(raw_lines), step_ln):
            snippet = "\n".join(raw_lines[start_l : start_l + step_ln + 2])
            d_tag = f"{sl_obj['date_range'][0]}..{sl_obj['date_range'][1]}"
            mp = (
                f"Read this dated conversation snippet (Dates: {d_tag}) between {spk_a} and {spk_b}.\n"
                f"Extract up to 5 specific atomic factual or exact date/time/event/place/hobby questions (explicitly naming `{spk_a}` or `{spk_b}`) "
                "and exact concise 1-6 word answers.\n"
                "Resolve relative time words (like 'yesterday', 'last week', 'next month') into concrete dates/months using the session header date!\n"
                "Format strictly as:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\nQ4: ...\nA4: ...\nQ5: ...\nA5: ...\n\n"
                f"{snippet}"
            )
            micro_prompts.append([{"role": "user", "content": mp}])
            micro_meta.append((sl_i, d_tag))

    micro_outs, _ = greedy_gen(micro_prompts, batch_size=32, max_new_tokens=192)

    def _enc_loc_item(sl_doc_txt: str, q_s: str, a_s: str, sl_i: int, d_tag: str) -> dict | None:
        ans_f = f"FINAL_ANSWER: {a_s.strip()}"
        lp = chat_ids([{"role": "user", "content": sl_doc_txt + q_s}])
        sp = chat_ids([{"role": "user", "content": loc_short_hdr + q_s}])
        at = [int(x) for x in tok.encode(ans_f, add_special_tokens=False)] + [primary_eos]
        if not at or len(at) > 40:
            return None
        return {
            "l_full": (lp + at)[:-1],
            "l_plen": len(lp),
            "s_full": (sp + at)[:-1],
            "s_plen": len(sp),
            "alen": len(at),
            "t_ids": at,
            "question": q_s,
            "answer": a_s.strip(),
            "slice_idx": sl_i,
            "errata_line": f"[{d_tag}] {q_s} -> {a_s.strip()}",
        }

    slice_trajs: list[list[dict]] = [[] for _ in range(10)]
    seen_q: set[str] = set()
    for (sl_i, d_tag), mo in zip(micro_meta, micro_outs):
        sl_doc = f"Conversation Segment:\n{slices_10[sl_i]['text']}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
        for q_s, a_s in parse_self_study_qa_pairs(mo["text"]):
            qn = q_s.strip().lower()
            if qn in seen_q:
                continue
            seen_q.add(qn)
            it = _enc_loc_item(sl_doc, q_s, a_s, sl_i, d_tag)
            if it is not None:
                slice_trajs[sl_i].append(it)

    for sl_i in range(10):
        if not slice_trajs[sl_i]:
            d0 = slices_10[sl_i]["date_range"][0]
            sl_doc = f"Conversation Segment:\n{slices_10[sl_i]['text']}\n\nAnswer concisely:\n"
            fb = _enc_loc_item(sl_doc, f"When did session slice {sl_i+1} take place?", d0, sl_i, d0)
            if fb is not None:
                slice_trajs[sl_i].append(fb)
        with torch.no_grad():
            for off in range(0, len(slice_trajs[sl_i]), 12):
                sub = slice_trajs[sl_i][off : off + 12]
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

    all_blind_qas = [x for sl in slice_trajs for x in sl]
    targets_all = _collect_qkv_and_mlp_targets(model)

    def _train_loc_adapter(
        pool: list[dict],
        rank_v: int,
        n_steps: int,
        seed_v: int,
        parent_ad: dict | None = None,
        orth_bases: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        origs = []
        named = []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed(seed_v)
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                if orth_bases is not None and p_s in orth_bases:
                    wm.adapter_a.data.copy_(project_adapter_a_orthogonal(wm.adapter_a.data, orth_bases[p_s]))
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=5e-4, weight_decay=0.01)
            bsz = min(8, len(pool))
            model.config.use_cache = False
            for st in range(n_steps):
                lr_c = 5e-4 * (1.0 - 0.75 * (st / float(max(n_steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [pool[(st * bsz + j) % len(pool)] for j in range(bsz)]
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
                if orth_bases is not None:
                    for p_s, w in named:
                        if p_s in orth_bases:
                            w.adapter_a.data.copy_(project_adapter_a_orthogonal(w.adapter_a.data, orth_bases[p_s]))
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _with_mounted(ad_dict: dict[str, torch.Tensor], rank_v: int, fn):
        origs = []
        try:
            for p_s, b_l in targets_all:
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

    rng_shuf = random.Random(5101)
    shuf_all = list(all_blind_qas)
    rng_shuf.shuffle(shuf_all)
    ad_loc_r40 = _train_loc_adapter(shuf_all, rank_v=40, n_steps=220, seed_v=5101)

    loc_shells = [
        [{"role": "user", "content": loc_short_hdr + f"[UNSPECIFIED_QUERY_{i}]"}]
        for i in range(6)
    ]
    loc_asst_pf = ["FINAL_ANSWER: "] * 6
    b_sh = last_token_logits(loc_shells, loc_asst_pf)
    a_sh = _with_mounted(ad_loc_r40, 40, lambda: last_token_logits(loc_shells, loc_asst_pf))
    loc_drift = compute_prior_logit_drift(b_sh, a_sh)
    for s_tok in ("FINAL", "_ANSWER", "FINAL_ANSWER", ":", "\n"):
        for tid_s in tok.encode(s_tok, add_special_tokens=False):
            loc_drift[int(tid_s)] = 0.0
    loc_drift[primary_eos] = 0.0

    cal_sub = shuf_all[:48]
    cal_msgs = [[{"role": "user", "content": loc_short_hdr + x["question"]}] for x in cal_sub]
    best_loc_beta = 0.0
    best_loc_f1 = -1.0
    loc_beta_grid = {}
    for cb in (0.0, 0.15, 0.30, 0.45):
        outs_c, _ = _with_mounted(
            ad_loc_r40, 40, lambda b=cb: greedy_gen(cal_msgs, batch_size=24, max_new_tokens=32, prior_drift=loc_drift, beta=b)
        )
        mean_f1_c = sum(compute_token_f1_and_containment(o["text"], x["answer"])["f1"] for o, x in zip(outs_c, cal_sub)) / len(
            cal_sub
        )
        loc_beta_grid[str(cb)] = round(mean_f1_c, 4)
        if mean_f1_c > best_loc_f1:
            best_loc_f1 = mean_f1_c
            best_loc_beta = cb

    all_self_msgs = [[{"role": "user", "content": loc_short_hdr + x["question"]}] for x in all_blind_qas]
    all_self_outs, _ = _with_mounted(
        ad_loc_r40,
        40,
        lambda: greedy_gen(all_self_msgs, batch_size=32, max_new_tokens=32, prior_drift=loc_drift, beta=best_loc_beta),
    )

    audit_records = []
    miss_pool = []
    master_pool = []
    for o_s, x_s in zip(all_self_outs, all_blind_qas):
        f1_s = compute_token_f1_and_containment(o_s["text"], x_s["answer"])["f1"]
        is_ok = f1_s >= 0.55
        audit_records.append({
            "question": x_s["question"],
            "teacher_answer": x_s["answer"],
            "student_correct": is_ok,
            "errata_line": x_s["errata_line"],
        })
        if is_ok:
            master_pool.append(x_s)
        else:
            miss_pool.append(x_s)

    orth_loc_bases = compute_orthonormal_row_basis(ad_loc_r40)
    err_loc_train = (miss_pool * 2 + master_pool[: max(12, len(miss_pool) // 3)]) if miss_pool else shuf_all[:32]
    ad_loc_err_r24 = _train_loc_adapter(
        err_loc_train,
        rank_v=24,
        n_steps=120,
        seed_v=5202,
        parent_ad=ad_loc_r40,
        orth_bases=orth_loc_bases,
    )
    merged_loc_route_a = append_adapter_rank_slice(
        ad_loc_r40, base_alpha=80.0, base_rank=40, new_slice=ad_loc_err_r24, slice_alpha=48.0, slice_rank=24
    )

    cand_embs = _bge_embed([r["errata_line"] for r in audit_records], is_query=False)
    errata_index = BlindErrataMicroIndex.from_self_audit_records(audit_records, cand_embs)

    self_q_embs = _bge_embed([x["question"] for x in all_blind_qas], is_query=True)
    cotrained_loc_pool = []
    for idx_q, x_orig in enumerate(all_blind_qas):
        top_e = errata_index.retrieve_topk(self_q_embs[idx_q], top_k=4)
        e_blk = "Verified Memory Errata Notes:\n" + "\n".join(top_e) + "\n\n" if top_e else ""
        sp_co = chat_ids([{"role": "user", "content": e_blk + loc_short_hdr + x_orig["question"]}])
        at_co = x_orig["t_ids"]
        cotrained_loc_pool.append({
            "s_full": (sp_co + at_co)[:-1],
            "s_plen": len(sp_co),
            "alen": x_orig["alen"],
            "t_ids": at_co,
            "t_logits": x_orig["t_logits"],
        })
    rng_co = random.Random(5303)
    rng_co.shuffle(cotrained_loc_pool)
    ad_loc_cotrained_r32 = _train_loc_adapter(cotrained_loc_pool, rank_v=32, n_steps=200, seed_v=5303)

    loc_oracles = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    full_loc_doc = "\n\n".join(s["text"] for s in slices_10)
    full_loc_toks = len(
        chat_ids([{"role": "user", "content": f"Full Conversation:\n{full_loc_doc}\n\nQuestion: {loc_oracles[0]['question']}"}])
    )
    kv_bytes_per_tok = 36 * 2 * 8 * 128 * 2
    full_loc_kv_mib = round((full_loc_toks * kv_bytes_per_tok) / (1024.0 * 1024.0), 2)

    def _llm_judge_81(preds: list[str]) -> list[bool]:
        j_prompts = []
        for p_s, q_o in zip(preds, loc_oracles):
            cand = extract_final_short_answer(p_s)
            jp = (
                "Judge whether Candidate Answer is factually equivalent to Gold Answer for the Question "
                "(accepting date/month/number paraphrases like 'May 7, 2023' == '7 May 2023').\n"
                f"Question: {q_o['question']}\nGold Answer: {q_o['answer']}\nCandidate Answer: {cand}\n"
                "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
            )
            j_prompts.append([{"role": "user", "content": jp}])
        j_outs, _ = greedy_gen(j_prompts, batch_size=27, max_new_tokens=16)
        return ["VERDICT: YES" in jo["text"].upper() for jo in j_outs]

    def _adapter_mib(ad: dict[str, torch.Tensor]) -> float:
        return round((sum(t.numel() for t in ad.values()) * 2) / (1024.0 * 1024.0), 2)

    def _eval_loc_arm(
        msgs_81: list[list[dict]],
        ad_use: dict[str, torch.Tensor],
        rank_use: int,
        drift_use: torch.Tensor | None = None,
        beta_use: float = 0.0,
        extra_index_bytes: int = 0,
        base_short_toks: float = 0.0,
    ) -> dict:
        outs, sec = _with_mounted(
            ad_use,
            rank_use,
            lambda: greedy_gen(msgs_81, batch_size=27, max_new_tokens=32, prior_drift=drift_use, beta=beta_use),
        )
        texts = [o["text"] for o in outs]
        verdicts = _llm_judge_81(texts)
        f1s = [compute_token_f1_and_containment(t, q["answer"])["f1"] for t, q in zip(texts, loc_oracles)]
        by_cat = {}
        for cat_id, cat_n in ((1, "single_hop"), (2, "temporal"), (4, "multi_hop")):
            c_vs = [v for v, q in zip(verdicts, loc_oracles) if q.get("category") == cat_id or q.get("category_name") == cat_n]
            if c_vs:
                by_cat[cat_n] = round(sum(c_vs) / len(c_vs), 4)
        avg_in = round(sum(o["input_tokens"] for o in outs) / 81.0, 1)
        extra_kv_toks = max(0.0, avg_in - base_short_toks) if base_short_toks > 0 else 0.0
        tot_mib = round(
            _adapter_mib(ad_use)
            + (extra_kv_toks * kv_bytes_per_tok + extra_index_bytes) / (1024.0 * 1024.0),
            2,
        )
        return {
            "overall_81_pass": f"{sum(verdicts)}/81",
            "overall_81_judge_acc": round(sum(verdicts) / 81.0, 4),
            "mean_token_f1": round(sum(f1s) / 81.0, 4),
            "by_category_judge_acc": by_cat,
            "avg_prompt_tokens": avg_in,
            "per_tenant_state_mib": tot_mib,
            "compression_vs_bf16_kv": round(full_loc_kv_mib / max(tot_mib, 0.01), 2),
            "eval_81_wall_seconds": round(sec, 2),
        }

    short_81 = [[{"role": "user", "content": loc_short_hdr + q["question"]}] for q in loc_oracles]
    base_short_len = sum(len(chat_ids(m)) for m in short_81) / 81.0

    q81_embs = _bge_embed([q["question"] for q in loc_oracles], is_query=True)
    route_b_81 = []
    for i_q, q_o in enumerate(loc_oracles):
        top_err = errata_index.retrieve_topk(q81_embs[i_q], top_k=4)
        err_blk = "Verified Memory Errata Notes:\n" + "\n".join(top_err) + "\n\n" if top_err else ""
        route_b_81.append([{"role": "user", "content": err_blk + loc_short_hdr + q_o["question"]}])

    loc_pre_debias = _eval_loc_arm(short_81, ad_loc_r40, 40, base_short_toks=base_short_len)
    loc_debiased = _eval_loc_arm(
        short_81, ad_loc_r40, 40, drift_use=loc_drift, beta_use=best_loc_beta, base_short_toks=base_short_len
    )
    loc_route_a = _eval_loc_arm(
        short_81,
        merged_loc_route_a["adapter"],
        int(merged_loc_route_a["rank"]),
        drift_use=loc_drift,
        beta_use=best_loc_beta,
        base_short_toks=base_short_len,
    )
    loc_route_b = _eval_loc_arm(
        route_b_81,
        ad_loc_r40,
        40,
        drift_use=loc_drift,
        beta_use=best_loc_beta,
        extra_index_bytes=errata_index.resident_bytes(),
        base_short_toks=base_short_len,
    )
    loc_route_b_cotrained = _eval_loc_arm(
        route_b_81,
        ad_loc_cotrained_r32,
        32,
        extra_index_bytes=errata_index.resident_bytes(),
        base_short_toks=base_short_len,
    )

    verify_intact()
    return {
        "blind_anti_leakage": {
            "dense_atomic_blind_qas_extracted": len(all_blind_qas),
            "self_audit_mastered_dropped_count": errata_index.mastered_dropped_count,
            "self_audit_errata_kept_count": len(errata_index.errata_lines),
            "errata_index_resident_kib": round(errata_index.resident_bytes() / 1024.0, 2),
            "selected_debias_beta": best_loc_beta,
            "blind_audit_beta_f1_grid": loc_beta_grid,
        },
        "arms": {
            "1_full_bf16_kv_ceiling_ref": {
                "overall_81_pass": "36/81",
                "overall_81_judge_acc": 0.4444,
                "mean_token_f1": 0.3982,
                "per_tenant_state_mib": full_loc_kv_mib,
                "compression_vs_bf16_kv": 1.0,
            },
            "2_prev_light_self_study_r40_ref": {
                "overall_81_pass": "14/81",
                "overall_81_judge_acc": 0.1728,
                "mean_token_f1": 0.1704,
                "per_tenant_state_mib": 81.56,
                "compression_vs_bf16_kv": round(full_loc_kv_mib / 81.56, 2),
            },
            "3_dense_atomic_r40_pre_debias": loc_pre_debias,
            "4_dense_atomic_r40_plus_offline_debias": loc_debiased,
            "5_route_a_pure_weights_debiased_orth_r64": loc_route_a,
            "6_route_b_cold_bolted_errata_conflict": loc_route_b,
            "7_route_b_cotrained_calibrated_hybrid_r32": loc_route_b_cotrained,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--bge-model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--substudy", choices=["orchestrate", "tier2_legal", "tier3_locomo"], default="orchestrate")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if args.substudy == "tier2_legal":
        res = _run_tier2_legal_study(args.model_path, repo_root)
        Path(args.out_json).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return
    if args.substudy == "tier3_locomo":
        res = _run_tier3_locomo_study(args.model_path, args.bge_model_path, repo_root)
        Path(args.out_json).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    gpus = _select_idle_a100s(count=2)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        f2 = Path(td) / "t2.json"
        f3 = Path(td) / "t3.json"
        p2 = subprocess.Popen(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--model-path", args.model_path,
                "--bge-model-path", args.bge_model_path,
                "--repo-root", str(repo_root),
                "--out-json", str(f2),
                "--substudy", "tier2_legal",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[0]["index"])},
        )
        p3 = subprocess.Popen(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--model-path", args.model_path,
                "--bge-model-path", args.bge_model_path,
                "--repo-root", str(repo_root),
                "--out-json", str(f3),
                "--substudy", "tier3_locomo",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[1]["index"])},
        )
        rc2 = p2.wait()
        rc3 = p3.wait()
        if rc2 != 0 or rc3 != 0:
            raise RuntimeError(f"Substudy failed rc2={rc2} rc3={rc3}")
        rep = {
            "kind": "TIER2_LEGAL_AND_TIER3_LOCOMO_DEBIASED_EXACT_MEMORY_RECOVERY_REPORT",
            "gpu_name": gpus[0]["name"],
            "parallel_gpus_used": 2,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "tier2_legal_compliance_n40": json.loads(f2.read_text("utf-8")),
            "tier3_locomo_conv30_n81": json.loads(f3.read_text("utf-8")),
        }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
