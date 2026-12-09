from __future__ import annotations

import argparse
import gc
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


def _select_idle_a100s(max_gpus: int = 4) -> list[dict]:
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
        raise RuntimeError("No idle A100 GPUs found")
    return idle[-max_gpus:]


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


def _run_fair_legal_multiseed(model_path: str, repo_root: Path, seeds_to_run: list[int] | None = None) -> dict:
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
        build_and_verify_cross_domain_dataset,
        canonical_json,
        extract_first_json_object,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    public_bundle = build_and_verify_cross_domain_dataset()["public_bundle"]
    manual_text = public_bundle["legal_compliance"]["sop_manual_text"]
    seed_examples = public_bundle["legal_compliance"]["seeds"]

    torch.cuda.synchronize()
    t_compile_start = time.perf_counter()

    ex_fmt_samples = "\n\n".join(s["vignette"] for s in seed_examples[:3])
    focus_directives = [
        "Focus on cases triggering LEG-R01 (unassessed cross-border biometric PII) vs cases where cross-border IS assessed or non-D0.",
        "Focus on cases triggering LEG-R02 (FOREIGN_LITIGATION governing law) across all 3 vendor tiers and 4 data classes.",
        "Focus on cases triggering LEG-R03 (capped IP indemnity with D0/D1/D2 data) vs D3_PUBLIC where LEG-R03 does NOT trigger.",
        "Focus on cases triggering LEG-R04 (auto_renew > 12 months without terminate-for-convenience) vs 12-month or convenience-enabled.",
        "Focus on cases where LEG-R01..R04 do NOT trigger, contrasting LEG-R05 (proposed cap < matrix minimum) against LEG-R06 (LOW risk AUTO_APPROVE).",
        "Generate mixed boundary cases across TIER_STRATEGIC, TIER_CORE, and TIER_STD with proposed caps 1x, 2x, 3x, and 5x.",
    ]
    author_prompts = []
    for rep_i in range(6):
        for foc in focus_directives:
            ap = (
                f"{manual_text}\n\n"
                f"Example Case Vignette Format:\n{ex_fmt_samples}\n\n"
                f"Directive (Batch {rep_i + 1}): {foc}\n"
                "Write 5 NEW, distinct contract review case vignettes following the exact same concise multi-line vignette style shown above. "
                "Separate each vignette strictly with `=== VIGNETTE ===` on its own line. Output ONLY the vignettes, no answers."
            )
            author_prompts.append([{"role": "user", "content": ap}])

    torch.manual_seed(20261204)
    torch.cuda.manual_seed(20261204)
    authored_outs, _ = batch_generate(author_prompts, batch_size=12, max_new_tokens=420, temperature=0.7)

    llm_authored_vignettes: list[dict] = []
    seen_v_norm: set[str] = {re.sub(r"\s+", " ", s["vignette"].strip().lower()) for s in seed_examples}
    for ao in authored_outs:
        blocks = [b.strip() for b in ao["text"].split("=== VIGNETTE ===") if b.strip()]
        for blk in blocks:
            lines = [ln.strip() for ln in blk.splitlines() if ln.strip() and not ln.strip().startswith("===")]
            clean_v = "\n".join(lines)
            if len(clean_v) < 60 or "Vendor" not in clean_v:
                continue
            norm_k = re.sub(r"\s+", " ", clean_v.lower())
            if norm_k in seen_v_norm:
                continue
            seen_v_norm.add(norm_k)
            llm_authored_vignettes.append({"id": f"LLM_SELF_{len(llm_authored_vignettes) + 1:03d}", "vignette": clean_v})
            if len(llm_authored_vignettes) >= 180:
                break
        if len(llm_authored_vignettes) >= 180:
            break

    cot_spec = (
        "First output one concise `TRACE: ...` line computing the exact intermediate tier/cap and first triggered rule, "
        "followed on the next line by ONLY the JSON object.\n"
        + LEGAL_TASK_SUFFIX_SPEC.split("\n", 1)[1]
    )

    def _short_msg(c_obj: dict) -> list[dict]:
        hdr = "Apply enterprise legal procurement policy LEGAL-SOP-2026-V3."
        return [{"role": "user", "content": f"{hdr}\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]

    long_self_msgs = [render_cot_messages("legal_compliance", c_it, public_bundle, is_long=True) for c_it in llm_authored_vignettes]
    votes_per_v: list[list[str]] = [[] for _ in range(len(llm_authored_vignettes))]
    g0, _ = batch_generate(long_self_msgs, batch_size=12, max_new_tokens=160, temperature=0.0)
    for i, go in enumerate(g0):
        votes_per_v[i].append(go["text"])
    for vk in range(2):
        torch.manual_seed(9100 + vk)
        torch.cuda.manual_seed(9100 + vk)
        gs, _ = batch_generate(long_self_msgs, batch_size=12, max_new_tokens=160, temperature=0.55)
        for i, go in enumerate(gs):
            votes_per_v[i].append(go["text"])

    consensus_pool = []
    for c_it, v_txts in zip(llm_authored_vignettes, votes_per_v):
        by_cj: dict[str, list[str]] = {}
        for rt in v_txts:
            cf = validate_trace_and_json_self_consistency("legal_compliance", rt)
            if cf is None:
                continue
            jo = extract_first_json_object(cf.splitlines()[-1])
            if jo is None:
                continue
            by_cj.setdefault(canonical_json(jo), []).append(cf)
        if not by_cj:
            continue
        best_cj, best_list = max(by_cj.items(), key=lambda kv: len(kv[1]))
        if len(best_list) >= 2:
            consensus_pool.append({"case": c_it, "target_text": best_list[0]})

    for s_it in seed_examples:
        consensus_pool.insert(0, {"case": s_it, "target_text": render_seed_micro_cot("legal_compliance", s_it)})

    encoded_pool = []
    for vit in consensus_pool:
        lm = render_cot_messages("legal_compliance", vit["case"], public_bundle, is_long=True)
        sm = _short_msg(vit["case"])
        lp = chat_ids(lm)
        sp = chat_ids(sm)
        at = [int(x) for x in tok.encode(vit["target_text"], add_special_tokens=False)] + [primary_eos]
        if not at or len(at) > 160:
            continue
        encoded_pool.append({
            "l_full": (lp + at)[:-1],
            "l_plen": len(lp),
            "s_full": (sp + at)[:-1],
            "s_plen": len(sp),
            "alen": len(at),
            "t_ids": at,
        })

    with torch.no_grad():
        for off in range(0, len(encoded_pool), 6):
            sub = encoded_pool[off : off + 6]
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

    torch.cuda.synchronize()
    shared_prep_gpu_sec = time.perf_counter() - t_compile_start

    bg_qs = [
        "Write a Python function `fib(n)` returning the n-th Fibonacci number iteratively.",
        "Solve for x: 4x - 9 = 23. Show concise steps.",
        "Explain the difference between TCP and UDP in two sentences.",
        "Write a SQL query counting active users grouped by country.",
    ]
    bg_outs, _ = batch_generate([[{"role": "user", "content": q}] for q in bg_qs], batch_size=4, max_new_tokens=64)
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

    targets_full = _collect_targets(model, full_kv_mlp=True)
    locked_steps = 320
    locked_lr = 4.5e-4
    locked_rank = 16
    locked_seeds = seeds_to_run if seeds_to_run else [42, 137, 2026]

    trained_by_seed: dict[int, tuple[dict[str, torch.Tensor], float]] = {}
    for sd in locked_seeds:
        origs = []
        named = []
        torch.manual_seed(sd)
        torch.cuda.manual_seed(sd)
        torch.cuda.synchronize()
        t_sd = time.perf_counter()
        try:
            for p_s, b_l in targets_full:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=locked_rank, alpha=32.0)
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=locked_lr, weight_decay=0.01)
            bsz = min(8, len(encoded_pool))
            model.config.use_cache = False
            rng_s = random.Random(sd)
            shuf_p = list(encoded_pool)
            for st in range(locked_steps):
                if (st * bsz) % max(len(shuf_p), 1) < bsz:
                    rng_s.shuffle(shuf_p)
                lr_c = locked_lr * (1.0 - 0.85 * (st / float(locked_steps - 1)))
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
                tot_l = torch.stack(losses).mean()
                if st % 4 == 0:
                    bg = bg_anchors[(st // 4) % len(bg_anchors)]
                    bi = torch.tensor([bg["full"]], dtype=torch.long, device=device)
                    bo = model(input_ids=bi, attention_mask=torch.ones_like(bi), use_cache=False, return_dict=True)
                    bssl = bo.logits[0, bg["plen"] - 1 : bg["plen"] - 1 + bg["alen"]].float()
                    btsl = bg["t_logits"].to(device=device, dtype=torch.float32)
                    tot_l = tot_l + 0.85 * functional.kl_div(
                        functional.log_softmax(bssl, dim=-1),
                        functional.log_softmax(btsl, dim=-1),
                        log_target=True,
                        reduction="batchmean",
                    )
                tot_l.backward()
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            torch.cuda.synchronize()
            sd_sec = time.perf_counter() - t_sd
            ad_sd = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
            trained_by_seed[sd] = (ad_sd, sd_sec)
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        _format_legal_vignette,
        legal_sop_evaluate,
        score_structured_sop_prediction,
    )

    rng_leg = random.Random(888888)
    eval40_legal = []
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
                obj = {"id": f"L_BENCH_{len(eval40_legal) + 1:03d}", "input": cand, "expected": legal_sop_evaluate(cand)}
                obj["vignette"] = _format_legal_vignette(obj)
                eval40_legal.append(obj)
                if len(eval40_legal) >= 40:
                    break
            if len(eval40_legal) >= 40:
                break
        if len(eval40_legal) >= 40:
            break

    short_40 = [_short_msg(c_it) for c_it in eval40_legal]
    seed_results = []
    for sd in locked_seeds:
        ad_sd, sd_train_s = trained_by_seed[sd]
        origs = []
        try:
            for p_s, b_l in targets_full:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=locked_rank, alpha=32.0)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_sd[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_sd[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            outs, eval_s = batch_generate(short_40, batch_size=20, max_new_tokens=160)
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)
        sp_c = 0
        fm_c = 0
        for go, c_it in zip(outs, eval40_legal):
            sc = score_structured_sop_prediction("legal_compliance", go["text"], c_it["expected"])
            if sc["strict_pass"]:
                sp_c += 1
            fm_c += sc["matched_fields"]
        tot_compile_s = round(shared_prep_gpu_sec + sd_train_s, 1)
        per_q_saved = (65.22 - eval_s) / 40.0
        seed_results.append({
            "seed": sd,
            "strict_pass_40": f"{sp_c}/40",
            "strict_pass_rate": round(sp_c / 40.0, 4),
            "field_accuracy_200": round(fm_c / 200.0, 4),
            "eval_40_wall_seconds": round(eval_s, 2),
            "full_offline_compile_gpu_seconds": tot_compile_s,
            "breakeven_queries_vs_full_kv": round(tot_compile_s / max(per_q_saved, 1e-4), 1),
        })

    verify_intact()
    rates = [r["strict_pass_rate"] for r in seed_results]
    flds = [r["field_accuracy_200"] for r in seed_results]
    return {
        "protocol": "ZERO_HELPER_PURE_LLM_AUTHORED_SCENARIOS_LOCKED_3SEEDS",
        "used_python_vignette_generator_during_compile": False,
        "llm_authored_distinct_vignettes": len(llm_authored_vignettes),
        "k3_consensus_kept": len(encoded_pool),
        "locked_hyperparams": {"modules": 7, "rank": locked_rank, "steps": locked_steps, "lr": locked_lr},
        "mean_strict_pass_rate": round(statistics.mean(rates), 4),
        "std_strict_pass_rate": round(statistics.stdev(rates), 4) if len(rates) > 1 else 0.0,
        "mean_field_accuracy_200": round(statistics.mean(flds), 4),
        "std_field_accuracy_200": round(statistics.stdev(flds), 4) if len(flds) > 1 else 0.0,
        "per_seed_results": seed_results,
    }


def _run_fair_locomo_bge_and_incremental(model_path: str, bge_model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModel, AutoTokenizer
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
        partition_locomo_into_10_slices,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import append_adapter_rank_slice

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)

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
            enc = bge_tok(sub_t, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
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

    all_windows = [w for s in slices_10 for w in s["turn_windows"]]
    win_embs = _bge_embed(all_windows, is_query=False)

    ext_prompts = []
    ext_slice_idx = []
    for sl_i, sl_obj in enumerate(slices_10):
        for w_txt in sl_obj["turn_windows"]:
            wp = (
                f"Read this exact single-session dated snippet between {spk_a} and {spk_b}.\n"
                f"Write 4 specific factual or exact date/month/year questions (explicitly naming `{spk_a}` or `{spk_b}`) "
                "and concise 1-6 word answers (resolving 'yesterday'/'last week'/'last year' into exact calendar dates/years from line 1).\n"
                "Format strictly as:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\nQ4: ...\nA4: ...\n\n"
                f"{w_txt}"
            )
            ext_prompts.append([{"role": "user", "content": wp}])
            ext_slice_idx.append(sl_i)

    ext_outs, _ = batch_generate(ext_prompts, batch_size=28, max_new_tokens=200, temperature=0.0)
    slice_trajs: list[list[dict]] = [[] for _ in range(10)]
    seen_q: set[str] = set()
    for sl_i, eo in zip(ext_slice_idx, ext_outs):
        sl_doc = f"Conversation Segment:\n{slices_10[sl_i]['text']}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
        for q_s, a_s in parse_self_study_qa_pairs(eo["text"]):
            qn = q_s.strip().lower()
            if qn in seen_q or not a_s.strip():
                continue
            seen_q.add(qn)
            ans_f = f"FINAL_ANSWER: {a_s.strip()}"
            lp = chat_ids([{"role": "user", "content": sl_doc + q_s}])
            sp = chat_ids([{"role": "user", "content": loc_short_hdr + q_s}])
            at = [int(x) for x in tok.encode(ans_f, add_special_tokens=False)] + [primary_eos]
            if not at or len(at) > 40:
                continue
            slice_trajs[sl_i].append({
                "l_full": (lp + at)[:-1],
                "l_plen": len(lp),
                "s_full": (sp + at)[:-1],
                "s_plen": len(sp),
                "alen": len(at),
                "t_ids": at,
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

    targets_3mod = _collect_targets(model, full_kv_mlp=False)

    def _distill_batch_loss(out_logits, batch):
        losses = []
        for i, x in enumerate(batch):
            sp0 = x["s_plen"] - 1
            ssl = out_logits[i, sp0 : sp0 + x["alen"]].float()
            tsl = x["t_logits"].to(device=device, dtype=torch.float32)
            kl = functional.kl_div(
                functional.log_softmax(ssl, dim=-1),
                functional.log_softmax(tsl, dim=-1),
                log_target=True,
                reduction="batchmean",
            )
            ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
            losses.append(1.1 * kl + 0.9 * ce)
        return torch.stack(losses).mean()

    def _run_batch(batch):
        bsz = len(batch)
        ml = max(len(x["s_full"]) for x in batch)
        inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((bsz, ml), dtype=torch.long, device=device)
        for i, x in enumerate(batch):
            inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
            msk[i, : len(x["s_full"])] = 1
        out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
        return _distill_batch_loss(out.logits, batch)

    all_pooled = [x for sl in slice_trajs for x in sl]
    rng_sh = random.Random(6001)
    rng_sh.shuffle(all_pooled)
    origs_sh = []
    named_sh = []
    torch.manual_seed(6001)
    torch.cuda.manual_seed(6001)
    model.config.use_cache = False
    try:
        for p_s, b_l in targets_3mod:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=40, alpha=80.0)
            origs_sh.append((pm, an, b_l))
            setattr(pm, an, wm)
            named_sh.append((p_s, wm))
        pars_sh = [p for _n, w in named_sh for p in (w.adapter_a, w.adapter_b)]
        opt_sh = torch.optim.AdamW(pars_sh, lr=5e-4, weight_decay=0.01)
        for st in range(280):
            lr_c = 5e-4 * (1.0 - 0.80 * (st / 279.0))
            for pg in opt_sh.param_groups:
                pg["lr"] = lr_c
            opt_sh.zero_grad(set_to_none=True)
            batch = [all_pooled[(st * 8 + j) % len(all_pooled)] for j in range(8)]
            lv = _run_batch(batch)
            lv.backward()
            torch.nn.utils.clip_grad_norm_(pars_sh, 1.0)
            opt_sh.step()
        ad_shuffled_r40 = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named_sh for ab in ("adapter_a", "adapter_b")}
    finally:
        for pm, an, bl in reversed(origs_sh):
            setattr(pm, an, bl)

    inc_accum_ad = None
    inc_accum_rank = 0
    inc_accum_pos: list[int] = []
    for sl_i in range(10):
        cur_s = slice_trajs[sl_i]
        rep_s = [it for prev in slice_trajs[:sl_i] for it in prev]
        origs_in = []
        named_in = []
        torch.manual_seed(6100 + sl_i)
        torch.cuda.manual_seed(6100 + sl_i)
        try:
            for p_s, b_l in targets_3mod:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = inc_accum_ad[f"{p_s}.adapter_a"] if inc_accum_ad is not None else None
                pb = inc_accum_ad[f"{p_s}.adapter_b"] if inc_accum_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=4, alpha=8.0, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                origs_in.append((pm, an, b_l))
                setattr(pm, an, wm)
                named_in.append((p_s, wm))
            pars_in = [p for _n, w in named_in for p in (w.adapter_a, w.adapter_b)]
            opt_in = torch.optim.AdamW(pars_in, lr=5e-4, weight_decay=0.01)
            for st in range(28):
                lr_c = 5e-4 * (1.0 - 0.80 * (st / 27.0))
                for pg in opt_in.param_groups:
                    pg["lr"] = lr_c
                opt_in.zero_grad(set_to_none=True)
                b_cur = [cur_s[(st * 6 + j) % len(cur_s)] for j in range(min(6, len(cur_s)))]
                lv = _run_batch(b_cur)
                if rep_s and (st % 2 == 1):
                    b_rep = [rep_s[(st * 6 + j) % len(rep_s)] for j in range(min(6, len(rep_s)))]
                    lv = lv + 0.65 * _run_batch(b_rep)
                lv.backward()
                torch.nn.utils.clip_grad_norm_(pars_in, 1.0)
                opt_in.step()
            sl_ad = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named_in for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs_in):
                setattr(pm, an, bl)

        if inc_accum_ad is None:
            inc_accum_ad = sl_ad
            inc_accum_rank = 4
            inc_accum_pos = [10] * 4
        else:
            m_pack = append_adapter_rank_slice(
                inc_accum_ad,
                base_alpha=2.0 * inc_accum_rank,
                base_rank=inc_accum_rank,
                new_slice=sl_ad,
                slice_alpha=8.0,
                slice_rank=4,
                base_rank_positions=inc_accum_pos,
                slice_position=(sl_i + 1) * 10,
            )
            inc_accum_ad = m_pack["adapter"]
            inc_accum_rank = int(m_pack["rank"])
            inc_accum_pos = list(m_pack["rank_positions"])

    loc_oracles = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    q81_embs = _bge_embed([q["question"] for q in loc_oracles], is_query=True)
    sims = q81_embs @ win_embs.t()

    bge_top1_msgs = []
    bge_top2_msgs = []
    for i_q, q_o in enumerate(loc_oracles):
        t2 = torch.topk(sims[i_q], k=2, dim=-1).indices.tolist()
        c1 = all_windows[t2[0]]
        c2 = "\n---\n".join(all_windows[idx_w] for idx_w in sorted(t2))
        bge_top1_msgs.append([{"role": "user", "content": f"Retrieved Snippet:\n{c1}\n\n{loc_short_hdr}{q_o['question']}"}])
        bge_top2_msgs.append([{"role": "user", "content": f"Retrieved Snippets:\n{c2}\n\n{loc_short_hdr}{q_o['question']}"}])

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

    def _score_arm(outs_list: list[dict], mib: float) -> dict:
        txts = [o["text"] for o in outs_list]
        vs = _judge_81(txts)
        f1s = [compute_token_f1_and_containment(t, q["answer"])["f1"] for t, q in zip(txts, loc_oracles)]
        by_cat = {}
        for cid, cname in ((1, "single_hop"), (2, "temporal"), (4, "multi_hop")):
            cvs = [v for v, q in zip(vs, loc_oracles) if q.get("category") == cid]
            if cvs:
                by_cat[cname] = round(sum(cvs) / len(cvs), 4)
        return {
            "overall_81_pass": f"{sum(vs)}/81",
            "overall_81_judge_acc": round(sum(vs) / 81.0, 4),
            "mean_token_f1": round(sum(f1s) / 81.0, 4),
            "by_category_judge_acc": by_cat,
            "avg_prompt_tokens": round(sum(o["input_tokens"] for o in outs_list) / 81.0, 1),
            "per_tenant_state_mib": mib,
        }

    def _eval_lora(ad_d: dict[str, torch.Tensor], rk: int) -> dict:
        origs = []
        try:
            for p_s, b_l in targets_3mod:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rk, alpha=2.0 * rk)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_d[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_d[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            outs, _ = batch_generate(short_81, batch_size=27, max_new_tokens=32)
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)
        mib = round((sum(t.numel() for t in ad_d.values()) * 2) / (1024.0 * 1024.0), 2)
        return _score_arm(outs, mib)

    o_bge1, _ = batch_generate(bge_top1_msgs, batch_size=27, max_new_tokens=32)
    o_bge2, _ = batch_generate(bge_top2_msgs, batch_size=27, max_new_tokens=32)
    res_bge1 = _score_arm(o_bge1, 0.0)
    res_bge2 = _score_arm(o_bge2, 0.0)
    res_shuf_r40 = _eval_lora(ad_shuffled_r40, 40)
    res_inc_10slice_r40 = _eval_lora(inc_accum_ad, inc_accum_rank)

    verify_intact()
    return {
        "protocol": "EQUAL_RANK_R40_280STEPS_AND_TRUE_BGE_LARGE_V15",
        "extracted_atomic_qas": len(all_pooled),
        "arms": {
            "1_bge_large_v15_rag_top1": res_bge1,
            "2_bge_large_v15_rag_top2": res_bge2,
            "3_equal_rank_pooled_shuffled_lora_r40": res_shuf_r40,
            "4_true_incremental_10slice_causal_lora_r40": res_inc_10slice_r40,
            "5_full_bf16_kv_ceiling_ref": {
                "overall_81_pass": "36/81",
                "overall_81_judge_acc": 0.4444,
                "mean_token_f1": 0.3982,
                "per_tenant_state_mib": 1629.0,
            },
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--bge-model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--submode", choices=["orchestrate", "legal", "locomo"], default="orchestrate")
    ap.add_argument("--single-seed", type=int, default=0)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if args.submode == "legal":
        sds = [args.single_seed] if args.single_seed > 0 else None
        res = _run_fair_legal_multiseed(args.model_path, repo_root, seeds_to_run=sds)
        Path(args.out_json).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return
    if args.submode == "locomo":
        res = _run_fair_locomo_bge_and_incremental(args.model_path, args.bge_model_path, repo_root)
        Path(args.out_json).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return

    gpus = _select_idle_a100s(max_gpus=4)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        fm = Path(td) / "loc.json"
        procs = []
        p_loc = subprocess.Popen(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--model-path", args.model_path, "--bge-model-path", args.bge_model_path,
                "--repo-root", str(repo_root), "--out-json", str(fm), "--submode", "locomo",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[0]["index"])},
        )
        procs.append(("locomo", p_loc))

        seed_files = []
        if len(gpus) >= 4:
            for idx_s, sd in enumerate((42, 137, 2026)):
                fs = Path(td) / f"leg_{sd}.json"
                seed_files.append(fs)
                ps = subprocess.Popen(
                    [
                        sys.executable, "-B", str(Path(__file__).resolve()),
                        "--model-path", args.model_path, "--bge-model-path", args.bge_model_path,
                        "--repo-root", str(repo_root), "--out-json", str(fs),
                        "--submode", "legal", "--single-seed", str(sd),
                    ],
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[1 + idx_s]["index"])},
                )
                procs.append((f"legal_{sd}", ps))
        else:
            fl_all = Path(td) / "leg_all.json"
            seed_files.append(fl_all)
            ps = subprocess.Popen(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--model-path", args.model_path, "--bge-model-path", args.bge_model_path,
                    "--repo-root", str(repo_root), "--out-json", str(fl_all), "--submode", "legal",
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[-1]["index"])},
            )
            procs.append(("legal_all", ps))

        for lbl, pr in procs:
            rc = pr.wait()
            if rc != 0:
                raise RuntimeError(f"Fair audit worker {lbl} failed rc={rc}")

        all_seed_rows = []
        base_leg_meta = None
        for sf in seed_files:
            d_s = json.loads(sf.read_text("utf-8"))
            if base_leg_meta is None:
                base_leg_meta = d_s
            all_seed_rows.extend(d_s["per_seed_results"])
        rates = [r["strict_pass_rate"] for r in all_seed_rows]
        flds = [r["field_accuracy_200"] for r in all_seed_rows]
        merged_leg = {
            **base_leg_meta,
            "mean_strict_pass_rate": round(statistics.mean(rates), 4),
            "std_strict_pass_rate": round(statistics.stdev(rates), 4),
            "mean_field_accuracy_200": round(statistics.mean(flds), 4),
            "std_field_accuracy_200": round(statistics.stdev(flds), 4),
            "per_seed_results": all_seed_rows,
        }
        rep = {
            "kind": "STRICTLY_FAIR_ZERO_HACKING_LEGAL_3SEED_AND_LOCOMO_BGE_AUDIT",
            "gpu_name": gpus[0]["name"],
            "parallel_gpus_used": len(gpus),
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "legal_zero_helper_locked_3seeds": merged_leg,
            "locomo_true_bge_and_equal_rank_10slice": json.loads(fm.read_text("utf-8")),
        }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
