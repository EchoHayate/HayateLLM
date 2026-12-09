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


def _select_idle_a100s(count: int = 7) -> list[dict]:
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


def _make_8b_runtime(model_path: str):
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
    for src_e in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src_e, list):
            stop_set.update(int(x) for x in src_e)
        elif isinstance(src_e, int):
            stop_set.add(int(src_e))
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
    def batch_generate(messages_list: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 160, temperature: float = 0.0) -> tuple[list[dict], float]:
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
            out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            l0 = out.logits[:, -1].float()
            nxt = torch.multinomial(torch.softmax(l0 / temperature, dim=-1), num_samples=1).squeeze(-1) if temperature > 1e-5 else torch.argmax(l0, dim=-1)
            del out
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_mask = mask
            for _st in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(input_ids=nxt.unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = st_out.past_key_values
                ls = st_out.logits[:, -1].float()
                nxt = torch.multinomial(torch.softmax(ls / temperature, dim=-1), num_samples=1).squeeze(-1) if temperature > 1e-5 else torch.argmax(ls, dim=-1)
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

    return device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_generate


def _run_atomic_block_sop_worker(domain: str, seed_val: int, model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from training_worker import _state, _tensor_digest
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
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import extract_atomic_block_surprise_prefix

    device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_generate = _make_8b_runtime(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    public_bundle = ds_full["public_bundle"]
    manual_text = public_bundle[domain]["sop_manual_text"]
    seed_examples = public_bundle[domain]["seeds"]

    atomic_sel = extract_atomic_block_surprise_prefix(model, tok, manual_text, budget_ratio=0.18, peak_k=10)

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

    def _msg_short(c_obj: dict, with_atomic: bool) -> list[dict]:
        hdr = f"{base_hdr}\n[Auto-Selected Atomic Reference Blocks]:\n{atomic_sel.retained_text}" if with_atomic else base_hdr
        return [{"role": "user", "content": f"{hdr}\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]

    ex_fmt = "\n\n".join(s["vignette"] for s in seed_examples[:3])
    author_prompts = [
        [{"role": "user", "content": (
            f"{manual_text}\n\nExample Case Vignettes:\n{ex_fmt}\n\n"
            f"Batch {b_i + 1}: Read every section, threshold, override rule, and table row in the manual above. "
            "Write 6 NEW, diverse case vignettes covering different rules, boundary numbers, and table cells in the exact same concise vignette style. "
            "Separate each vignette strictly with `=== VIGNETTE ===` on its own line. Output ONLY vignettes."
        )}]
        for b_i in range(22)
    ]
    torch.manual_seed(302600 + seed_val)
    torch.cuda.manual_seed(302600 + seed_val)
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

    pool_atomic = []
    for vit in consensus:
        lm = render_cot_messages(domain, vit["case"], public_bundle, is_long=True)
        sm_a = _msg_short(vit["case"], with_atomic=True)
        lp = chat_ids(lm)
        sp_a = chat_ids(sm_a)
        at = [int(x) for x in tok.encode(vit["target_text"], add_special_tokens=False)] + [primary_eos]
        if not at or len(at) > 160:
            continue
        pool_atomic.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp_a + at)[:-1], "s_plen": len(sp_a), "alen": len(at), "t_ids": at})

    with torch.no_grad():
        for off in range(0, len(pool_atomic), 6):
            sub = pool_atomic[off : off + 6]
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

    targets_7 = []
    for idx, layer in enumerate(model.model.layers):
        for nm, mod in [
            ("self_attn.q_proj", layer.self_attn.q_proj),
            ("self_attn.k_proj", layer.self_attn.k_proj),
            ("self_attn.v_proj", layer.self_attn.v_proj),
            ("self_attn.o_proj", layer.self_attn.o_proj),
            ("mlp.gate_proj", layer.mlp.gate_proj),
            ("mlp.up_proj", layer.mlp.up_proj),
            ("mlp.down_proj", layer.mlp.down_proj),
        ]:
            targets_7.append((f"model.layers.{idx}.{nm}", mod))

    origs, named = [], []
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed(seed_val)
    try:
        for p_s, b_l in targets_7:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=16, alpha=32.0)
            origs.append((pm, an, b_l))
            setattr(pm, an, wm)
            named.append((p_s, wm))
        pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(pars, lr=4.5e-4, weight_decay=0.01)
        bsz = min(8, len(pool_atomic))
        model.config.use_cache = False
        rng_s = random.Random(seed_val)
        shuf_p = list(pool_atomic)
        for st in range(300):
            if (st * bsz) % max(len(shuf_p), 1) < bsz:
                rng_s.shuffle(shuf_p)
            lr_c = 4.5e-4 * (1.0 - 0.85 * (st / 299.0))
            for pg in opt.param_groups:
                pg["lr"] = lr_c
            opt.zero_grad(set_to_none=True)
            full_b = [shuf_p[(st * bsz + j) % len(shuf_p)] for j in range(bsz)]
            for m_off in range(0, len(full_b), 2):
                mb = full_b[m_off : m_off + 2]
                wf = len(mb) / float(len(full_b))
                ml = max(len(x["s_full"]) for x in mb)
                inp = torch.full((len(mb), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(mb), ml), dtype=torch.long, device=device)
                for i, x in enumerate(mb):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                ls = []
                for i, x in enumerate(mb):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                    tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                    kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    ls.append(1.1 * kl + 0.9 * ce)
                (torch.stack(ls).mean() * wf).backward()
                del out, inp, msk, ls
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
        ad_atomic = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
    finally:
        for pm, an, bl in reversed(origs):
            setattr(pm, an, bl)

    if domain == "med_triage":
        ora_map = ds_full["blind_oracles"]["med_triage"]
        eval_cases = [{**b_in, "expected": ora_map[b_in["id"]]} for b_in in public_bundle["med_triage"]["blind_test_inputs"]]
    else:
        from experiments.cross_domain_prefix_lora.domain_sop_contracts import _format_legal_vignette, legal_sop_evaluate

        rng_leg = random.Random(888888)
        eval_cases, seen_l = [], set()
        for vt in ("TIER_STRATEGIC", "TIER_CORE", "TIER_STD"):
            for dc in ("D0_BIO_PII", "D1_CUST_PII", "D2_CONFID", "D3_PUBLIC"):
                for idx_sub in range(4):
                    cand = {
                        "vendor_tier": vt, "data_class": dc,
                        "cross_border": rng_leg.choice(["NONE", "EU_FRANKFURT", "SG_SINGAPORE"]),
                        "has_sec_assessment": rng_leg.choice([True, False]),
                        "governing_law": rng_leg.choice(["DOMESTIC_COURT", "NEUTRAL_ARBITRATION", "FOREIGN_LITIGATION"]) if idx_sub == 0 else "NEUTRAL_ARBITRATION",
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

    kv_b = 36 * 2 * 8 * 128 * 2
    s_long = chat_ids(render_cot_messages(domain, eval_cases[0], public_bundle, is_long=True))
    s_pure = chat_ids(_msg_short(eval_cases[0], with_atomic=False))
    s_atom = chat_ids(_msg_short(eval_cases[0], with_atomic=True))
    full_kv_mib = round(((len(s_long) - len(s_pure)) * kv_b) / (1024.0 * 1024.0), 2)
    atom_kv_mib = round(((len(s_atom) - len(s_pure)) * kv_b) / (1024.0 * 1024.0), 2)
    lora_mib = round((sum(t.numel() for t in ad_atomic.values()) * 2) / (1024.0 * 1024.0), 2)

    m_atom = [_msg_short(c, with_atomic=True) for c in eval_cases]
    outs_bare_atom, s_ba = batch_generate(m_atom, batch_size=20, max_new_tokens=160)

    origs = []
    try:
        for p_s, b_l in targets_7:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=16, alpha=32.0)
            with torch.no_grad():
                wm.adapter_a.copy_(ad_atomic[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                wm.adapter_b.copy_(ad_atomic[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
            wm.requires_grad_(False)
            wm.eval()
            origs.append((pm, an, b_l))
            setattr(pm, an, wm)
        outs_hyb_atom, s_ha = batch_generate(m_atom, batch_size=20, max_new_tokens=160)
    finally:
        for pm, an, bl in reversed(origs):
            setattr(pm, an, bl)

    def _sc(outs, sec, mib):
        sp_c, fm_c = 0, 0
        for go, ec in zip(outs, eval_cases):
            sc = score_structured_sop_prediction(domain, go["text"], ec["expected"])
            if sc["strict_pass"]:
                sp_c += 1
            fm_c += sc["matched_fields"]
        n = len(eval_cases)
        return {
            "strict_pass": f"{sp_c}/{n}",
            "strict_pass_rate": round(sp_c / float(n), 4),
            "field_accuracy": round(fm_c / float(n * 5), 4),
            "per_tenant_state_mib": round(mib, 2),
            "compression_vs_full_kv": round(full_kv_mib / max(mib, 0.1), 2),
            "eval_wall_seconds": round(sec, 2),
        }

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted")
    return {
        "domain": domain,
        "seed": seed_val,
        "atomic_keep_ratio": atomic_sel.token_keep_ratio,
        "atomic_retained_tokens": atomic_sel.retained_tokens,
        "atomic_retained_preview": atomic_sel.retained_text[:360],
        "bare_plus_atomic_blocks_no_lora": _sc(outs_bare_atom, s_ba, atom_kv_mib),
        "atomic_blocks_plus_7mod_lora": _sc(outs_hyb_atom, s_ha, atom_kv_mib + lora_mib),
    }


def _run_w8a16_quantized_base_worker(model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import _collect_qkv_and_mlp_targets
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        build_public_bbh_suite,
        score_bbh_prediction,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import (
        TemporalPositionalSliceRouter,
        append_adapter_rank_slice,
        quantize_linear_weight_w8a16_per_channel,
    )

    device, tok, model, _init_sha, primary_eos, pad_id, chat_ids, batch_generate = _make_8b_runtime(model_path)
    targets = _collect_qkv_and_mlp_targets(model)

    def _train_ad(pool, rk, steps, seed_v, parent_ad=None):
        origs, named = [], []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed(seed_v)
        model.config.use_cache = False
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rk, alpha=2.0 * rk, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0)
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=5e-4, weight_decay=0.01)
            bsz = min(8, len(pool))
            for st in range(steps):
                lr_c = 5e-4 * (1.0 - 0.80 * (st / float(max(steps - 1, 1))))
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
                ls = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                    tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                    kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    ls.append(1.1 * kl + 0.9 * ce)
                torch.stack(ls).mean().backward()
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _with_ad(ad_d, rk, fn):
        origs = []
        try:
            for p_s, b_l in targets:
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
            return fn()
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    bbh = build_public_bbh_suite(seed=2026)
    long_m = lambda q: [{"role": "user", "content": f"{bbh['long_prefix_text']}\n\n--- Current Task ---\nQ: {q}\nA:"}]
    short_m = lambda q: [{"role": "user", "content": f"Solve this symbolic reasoning task step-by-step with a `TRACE:` line first.\nQ: {q}\nA:"}]
    unl_o, _ = batch_generate([long_m(u["question"]) for u in bbh["train_unlabeled"]], batch_size=16, max_new_tokens=128)
    bbh_pool = []
    for ex in bbh["exemplars"]:
        others = [e for e in bbh["exemplars"] if e["id"] != ex["id"]]
        loo = "\n".join([bbh["long_prefix_text"].split("\n--- Exemplar")[0]] + [f"\n--- Exemplar {e['id']} ({e['subtask']}) ---\nQ: {e['question']}\nA:\n{e['cot_target']}" for e in others])
        lp = chat_ids([{"role": "user", "content": f"{loo}\n\n--- Current Task ---\nQ: {ex['question']}\nA:"}])
        sp = chat_ids(short_m(ex["question"]))
        at = [int(x) for x in tok.encode(ex["cot_target"], add_special_tokens=False)] + [primary_eos]
        bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
    for u_it, ut in zip(bbh["train_unlabeled"], unl_o):
        if "FINAL_ANSWER:" in ut["text"]:
            lp, sp = chat_ids(long_m(u_it["question"])), chat_ids(short_m(u_it["question"]))
            at = [int(x) for x in tok.encode(ut["text"].strip(), add_special_tokens=False)] + [primary_eos]
            if len(at) <= 140:
                bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
    with torch.no_grad():
        for x in bbh_pool:
            inp = torch.tensor([x["l_full"]], dtype=torch.long, device=device)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            x["t_logits"] = out.logits[0, x["l_plen"] - 1 : x["l_plen"] - 1 + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
            del out, inp
    ad_bbh_bf16 = _train_ad(bbh_pool, rk=8, steps=140, seed_v=42)
    short_120 = [short_m(it["question"]) for it in bbh["test_items"]]
    bf16_bbh_outs, _ = _with_ad(ad_bbh_bf16, 8, lambda: batch_generate(short_120, batch_size=30, max_new_tokens=128))
    bf16_bbh_ok = sum(1 for o, it in zip(bf16_bbh_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    blind_16 = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"][:16]
    ora_16 = bundle["sealed_oracles"]["longmemeval_ku78_oracles"][:16]
    lme_short = "Based on our personal chat history, answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    def _fmt_s(sess):
        return "\n".join([f"[Session {sess['session_index']} | Date: {sess['date']}]"] + [f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in sess["turns"]])

    ex_ps, ex_m = [], []
    for li, hit in enumerate(blind_16):
        for si, sess in enumerate(hit["sessions"]):
            ts = sess["turns"]
            for ti in range(0, len(ts), 2):
                ex_ps.append([{"role": "user", "content": f"Read this dated snippet (Date: {sess['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {ts[ti]['content']}\nAssistant: {ts[ti+1]['content'][:400] if ti+1<len(ts) else ''}"}])
                ex_m.append((li, si))
    ex_o, _ = batch_generate(ex_ps, batch_size=32, max_new_tokens=96)
    qmap: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, eo in zip(ex_m, ex_o):
        qmap.setdefault(mk, []).extend(parse_self_study_qa_pairs(eo["text"]))

    bf16_trained_lme = []
    for li, (hit, orc) in enumerate(zip(blind_16, ora_16)):
        s0_t, s1_t = _fmt_s(hit["sessions"][0]), _fmt_s(hit["sessions"][1])
        d0, d1 = hit["sessions"][0]["date"], hit["sessions"][1]["date"]
        q0 = qmap.get((li, 0), [])[:10] or [("What date was Session 1?", d0)]
        q1 = qmap.get((li, 1), [])[:10] or [("What date was Session 2?", d1)]
        doc0 = f"Chat Session 1 ({d0}):\n{s0_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc01 = f"Chronological Chat History (Session 1 on {d0}, Session 2 on {d1}; Session 2 overrides outdated states):\n{s0_t}\n\n{s1_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        re_o, _ = batch_generate([[{"role": "user", "content": doc01 + qt}] for qt, _ in q0], batch_size=10, max_new_tokens=48)
        s0_gold_o, _ = batch_generate([[{"role": "user", "content": f"Based ONLY on Session 1 ({d0}) below, answer concisely ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_t}\n\nQuestion: {orc['question']}"}]], batch_size=1, max_new_tokens=48)

        def _ep(ls, ss, ans):
            af = f"FINAL_ANSWER: {ans.strip()}"
            lp, sp = chat_ids([{"role": "user", "content": ls}]), chat_ids([{"role": "user", "content": ss}])
            at = [int(x) for x in tok.encode(af, add_special_tokens=False)] + [primary_eos]
            return {"l_full": (lp+at)[:-1], "l_plen": len(lp), "s_full": (sp+at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at} if (at and len(at)<=48) else None

        tr1 = [it for qm, am in q0 for it in [_ep(doc0+qm, lme_short+qm, am)] if it]
        tr2 = [it for qm, am in q1 for it in [_ep(doc01+qm, lme_short+qm, am)] if it]
        for (qm, _), ro in zip(q0, re_o):
            it = _ep(doc01+qm, lme_short+qm, extract_final_short_answer(ro["text"]))
            if it:
                tr2.append(it)
        with torch.no_grad():
            for x in tr1 + tr2:
                inp = torch.tensor([x["l_full"]], dtype=torch.long, device=device)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                x["t_logits"] = out.logits[0, x["l_plen"]-1 : x["l_plen"]-1+x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                del out, inp
        sl1 = _train_ad(tr1, 8, 24, 5100+li)
        sl2 = _train_ad(tr2, 8, 28, 5200+li, parent_ad=sl1)
        m12 = append_adapter_rank_slice(sl1, base_alpha=16.0, base_rank=8, new_slice=sl2, slice_alpha=16.0, slice_rank=8, base_rank_positions=[1]*8, slice_position=2)
        bf16_l_o, _ = _with_ad(m12["adapter"], 16, lambda q=orc["question"]: batch_generate([[{"role": "user", "content": lme_short + q}]], batch_size=1, max_new_tokens=48))
        bf16_i_o, _ = _with_ad(sl1, 8, lambda q=orc["question"]: batch_generate([[{"role": "user", "content": lme_short + f"Before my update, originally {q}"}]], batch_size=1, max_new_tokens=48))
        bf16_trained_lme.append({
            "sl1": sl1, "m12": m12["adapter"], "orc": orc,
            "gold_s1": extract_final_short_answer(s0_gold_o[0]["text"]),
            "bf16_lat": bf16_l_o[0]["text"], "bf16_init": bf16_i_o[0]["text"],
        })

    bf16_linear_bytes = 0
    w8a16_linear_bytes = 0
    with torch.no_grad():
        for layer in model.model.layers:
            for lin_mod in (
                layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj,
                layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj,
            ):
                bf16_linear_bytes += lin_mod.weight.numel() * 2
                w_deq, qb = quantize_linear_weight_w8a16_per_channel(lin_mod.weight.data)
                lin_mod.weight.data.copy_(w_deq)
                w8a16_linear_bytes += qb

    w8_bbh_outs, _ = _with_ad(ad_bbh_bf16, 8, lambda: batch_generate(short_120, batch_size=30, max_new_tokens=128))
    w8_bbh_ok = sum(1 for o, it in zip(w8_bbh_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))
    exact_agree_bbh = sum(
        1 for o1, o2, it in zip(bf16_bbh_outs, w8_bbh_outs, bbh["test_items"])
        if score_bbh_prediction(o1["text"], it["answer"]) == score_bbh_prediction(o2["text"], it["answer"])
    )

    for item in bf16_trained_lme:
        q = item["orc"]["question"]
        w8_lo, _ = _with_ad(item["m12"], 16, lambda q_c=q: batch_generate([[{"role": "user", "content": lme_short + q_c}]], batch_size=1, max_new_tokens=48))
        w8_io, _ = _with_ad(item["sl1"], 8, lambda q_c=q: batch_generate([[{"role": "user", "content": lme_short + f"Before my update, originally {q_c}"}]], batch_size=1, max_new_tokens=48))
        item["w8_lat"] = w8_lo[0]["text"]
        item["w8_init"] = w8_io[0]["text"]

    def _judge_pairs(qs, gs, ps):
        ms = [[{"role": "user", "content": f"Judge whether Candidate Answer is factually equivalent to Gold Answer.\nQuestion: {q}\nGold Answer: {g}\nCandidate Answer: {extract_final_short_answer(p)}\nOutput ONLY `VERDICT: YES` or `VERDICT: NO`."}] for q, g, p in zip(qs, gs, ps)]
        outs, _ = batch_generate(ms, batch_size=16, max_new_tokens=16)
        return ["VERDICT: YES" in o["text"].upper() for o in outs]

    s1_items = [x for x in bf16_trained_lme if bool(x["orc"]["has_session1_prior_belief"])]
    bf16_lat_v = _judge_pairs([x["orc"]["question"] for x in bf16_trained_lme], [x["orc"]["latest_answer"] for x in bf16_trained_lme], [x["bf16_lat"] for x in bf16_trained_lme])
    w8_lat_v = _judge_pairs([x["orc"]["question"] for x in bf16_trained_lme], [x["orc"]["latest_answer"] for x in bf16_trained_lme], [x["w8_lat"] for x in bf16_trained_lme])
    bf16_s1_v = _judge_pairs([x["orc"]["question"] for x in s1_items], [x["gold_s1"] for x in s1_items], [x["bf16_init"] for x in s1_items])
    w8_s1_v = _judge_pairs([x["orc"]["question"] for x in s1_items], [x["gold_s1"] for x in s1_items], [x["w8_init"] for x in s1_items])

    tot_p = len(bf16_trained_lme) + len(s1_items)
    return {
        "zero_retrain_protocol": "Adapters trained strictly on BF16 base, evaluated directly on per-channel W8A16 quantized base with ZERO retraining",
        "base_linear_weights_bf16_gib": round(bf16_linear_bytes / (1024**3), 2),
        "base_linear_weights_w8a16_gib": round(w8a16_linear_bytes / (1024**3), 2),
        "bbh_n120": {
            "bf16_base_plus_lora": f"{bf16_bbh_ok}/120 ({round(bf16_bbh_ok/120.0, 4)})",
            "w8a16_base_plus_zero_retrain_lora": f"{w8_bbh_ok}/120 ({round(w8_bbh_ok/120.0, 4)})",
            "decision_agreement_120": f"{exact_agree_bbh}/120 ({round(exact_agree_bbh/120.0, 4)})",
        },
        "longmemeval_dual_horizon": {
            "total_probes": tot_p,
            "bf16_base_combined_pass": f"{sum(bf16_lat_v)+sum(bf16_s1_v)}/{tot_p}",
            "bf16_base_combined_acc": round((sum(bf16_lat_v)+sum(bf16_s1_v)) / float(tot_p), 4),
            "w8a16_base_zero_retrain_combined_pass": f"{sum(w8_lat_v)+sum(w8_s1_v)}/{tot_p}",
            "w8a16_base_zero_retrain_combined_acc": round((sum(w8_lat_v)+sum(w8_s1_v)) / float(tot_p), 4),
        },
    }


def _run_moe_30b_shared_ffn_bypass_worker(moe_dir_str: str, judge_8b_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import (
        SharedSwiGLUMoEBypass,
        TemporalPositionalSliceRouter,
        append_adapter_rank_slice,
        concat_moe_swiglu_slices,
    )

    moe_dir = Path(moe_dir_str)
    tok = AutoTokenizer.from_pretrained(str(moe_dir), trust_remote_code=False, local_files_only=True)
    dev_map = {"model.embed_tokens": 0, "model.norm": 1, "lm_head": 1}
    for l_i in range(48):
        dev_map[f"model.layers.{l_i}"] = 0 if l_i < 24 else 1

    model = AutoModelForCausalLM.from_pretrained(
        str(moe_dir),
        torch_dtype=torch.bfloat16,
        device_map=dev_map,
        max_memory={0: "74GiB", 1: "74GiB"},
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)

    in_dev, out_dev = torch.device("cuda:0"), torch.device("cuda:1")
    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=out_dev)
    hidden_sz = int(model.config.hidden_size)

    def _chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False)
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def _moe_gen(messages_list: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 48) -> list[str]:
        results: list[str] = []
        model.config.use_cache = True
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [_chat_ids(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=in_dev)
            mask = torch.zeros((bsz, max_p), dtype=torch.long, device=in_dev)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=in_dev)
                mask[r_i, max_p - plen :] = 1
            pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1].to(out_dev), dim=-1)
            del out
            gen_cols = [nxt.cpu().tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_mask = mask
            for _st in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=in_dev)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(input_ids=nxt.to(in_dev).unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = st_out.past_key_values
                nxt = torch.argmax(st_out.logits[:, -1].to(out_dev), dim=-1)
                del st_out
                gen_cols.append(nxt.cpu().tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del pkv, inp, mask, cur_mask
            for r_i in range(bsz):
                toks_out = []
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        break
                    toks_out.append(col[r_i])
                results.append(tok.decode(toks_out, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        return results

    attn_targets = []
    for idx, layer in enumerate(model.model.layers):
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            attn_targets.append((f"model.layers.{idx}.self_attn.{nm}", getattr(layer.self_attn, nm)))

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    blind_20 = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"][:20]
    ora_20 = bundle["sealed_oracles"]["longmemeval_ku78_oracles"][:20]
    lme_short = "Based on our personal chat history, answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    emb_w = model.model.embed_tokens.weight
    router = TemporalPositionalSliceRouter(hidden_size=hidden_sz, slice_positions=[1, 2], proj_dim=64, pe_dim=32).to(in_dev)
    r_pairs = []
    for gn in ["my count", "my preference", "my schedule", "my target"]:
        for te in ["Originally before my update, what was {g}?", "Thinking back to our first chat, what was {g}?"]:
            r_pairs.append((te.format(g=gn), 0))
        for tc in ["What is {g}?", "How many or what is {g} right now?"]:
            r_pairs.append((tc.format(g=gn), 1))
    enc_r = [(functional.embedding(torch.tensor(_chat_ids([{"role": "user", "content": lme_short + qt}]), dtype=torch.long, device=in_dev), emb_w).float(), lb) for qt, lb in r_pairs]
    mrl = max(e.shape[0] for e, _ in enc_r)
    pe = torch.zeros(len(enc_r), mrl, hidden_sz, dtype=torch.float32, device=in_dev)
    pm = torch.zeros(len(enc_r), mrl, dtype=torch.bool, device=in_dev)
    yr = torch.tensor([l for _, l in enc_r], dtype=torch.long, device=in_dev)
    for ir, (e, _) in enumerate(enc_r):
        pe[ir, :e.shape[0]] = e
        pm[ir, :e.shape[0]] = True
    optr = torch.optim.AdamW(router.parameters(), lr=0.002)
    router.train()
    for _ in range(80):
        optr.zero_grad(set_to_none=True)
        functional.cross_entropy(router.forward_logits(pe, attention_mask=pm), yr).backward()
        optr.step()
    router.eval()

    def _fmt_s(sess):
        return "\n".join([f"[Session {sess['session_index']} | Date: {sess['date']}]"] + [f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in sess["turns"]])

    ex_ps, ex_m = [], []
    for li, hit in enumerate(blind_20):
        for si, sess in enumerate(hit["sessions"]):
            ts = sess["turns"]
            for ti in range(0, len(ts), 2):
                ex_ps.append([{"role": "user", "content": f"Read this dated snippet (Date: {sess['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {ts[ti]['content']}\nAssistant: {ts[ti+1]['content'][:400] if ti+1<len(ts) else ''}"}])
                ex_m.append((li, si))
    ex_outs = _moe_gen(ex_ps, batch_size=24, max_new_tokens=96)
    qmap: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, et in zip(ex_m, ex_outs):
        qmap.setdefault(mk, []).extend(parse_self_study_qa_pairs(et))

    def _train_moe_with_shared_ffn_bypass(pool, r_attn, r_ffn, steps, seed_v, parent_pack=None):
        origs_a, origs_m = [], []
        named_a, named_m = [], []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed_all(seed_v)
        model.config.use_cache = False
        try:
            for p_s, b_l in attn_targets:
                pp, an = p_s.rsplit(".", 1)
                pmod = model.get_submodule(pp)
                pa = parent_pack["attn"][f"{p_s}.adapter_a"] if parent_pack is not None else None
                pb = parent_pack["attn"][f"{p_s}.adapter_b"] if parent_pack is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=r_attn, alpha=2.0 * r_attn, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0)
                origs_a.append((pmod, an, b_l))
                setattr(pmod, an, wm)
                named_a.append((p_s, wm))

            for l_i, layer in enumerate(model.model.layers):
                orig_moe = layer.mlp
                p_ffn = parent_pack["ffn"][l_i] if parent_pack is not None else None
                bypass = SharedSwiGLUMoEBypass(orig_moe, hidden_size=hidden_sz, rank=r_ffn, frozen_parent_state=p_ffn)
                origs_m.append((layer, orig_moe))
                layer.mlp = bypass
                named_m.append((l_i, bypass))

            pars = [p for _, w in named_a for p in (w.adapter_a, w.adapter_b)] + [p for _, b in named_m for p in (b.w_gate, b.w_up, b.w_down)]
            opt = torch.optim.AdamW(pars, lr=6.5e-4, weight_decay=0.01)
            bsz = min(6, len(pool))
            for st in range(steps):
                lr_c = 6.5e-4 * (1.0 - 0.80 * (st / float(max(steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [pool[(st * bsz + j) % len(pool)] for j in range(bsz)]
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=in_dev)
                msk = torch.zeros((bsz, ml), dtype=torch.long, device=in_dev)
                for i, x in enumerate(batch):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=in_dev)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                ls = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].to(out_dev).float()
                    tsl = x["t_logits"].to(device=out_dev, dtype=torch.float32)
                    kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=out_dev))
                    ls.append(1.05 * kl + 0.95 * ce)
                torch.stack(ls).mean().backward()
                for p in pars:
                    if p.grad is not None:
                        torch.nn.utils.clip_grad_norm_([p], 1.0)
                opt.step()

            attn_sd = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named_a for ab in ("adapter_a", "adapter_b")}
            ffn_sd = {l_i: b.export_slice_state() for l_i, b in named_m}
            return {"attn": attn_sd, "ffn": ffn_sd}
        finally:
            for layer, orig_moe in reversed(origs_m):
                layer.mlp = orig_moe
            for pmod, an, bl in reversed(origs_a):
                setattr(pmod, an, bl)

    def _gen_with_merged_moe(merged_attn, attn_pos, merged_ffn_by_layer, max_pos: int, q_str: str) -> str:
        pos_t = torch.tensor(attn_pos, dtype=torch.long)
        cols = torch.nonzero(pos_t <= int(max_pos), as_tuple=False).view(-1)
        origs_a, origs_m = [], []
        try:
            for p_s, b_l in attn_targets:
                pp, an = p_s.rsplit(".", 1)
                pmod = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=int(cols.numel()), alpha=2.0 * int(cols.numel()))
                with torch.no_grad():
                    wm.adapter_a.copy_(merged_attn[f"{p_s}.adapter_a"][cols].to(device=b_l.weight.device, dtype=torch.float32))
                    wm.adapter_b.copy_(merged_attn[f"{p_s}.adapter_b"][:, cols].to(device=b_l.weight.device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs_a.append((pmod, an, b_l))
                setattr(pmod, an, wm)

            for l_i, layer in enumerate(model.model.layers):
                orig_moe = layer.mlp
                mf = merged_ffn_by_layer[l_i]
                bypass = SharedSwiGLUMoEBypass(
                    orig_moe, hidden_size=hidden_sz, rank=mf["rank"], alpha=mf["scale"] * mf["rank"],
                    active_max_pos=max_pos, rank_positions=mf["rank_positions"],
                )
                with torch.no_grad():
                    bypass.w_gate.copy_(mf["w_gate"].to(bypass.w_gate.device))
                    bypass.w_up.copy_(mf["w_up"].to(bypass.w_up.device))
                    bypass.w_down.copy_(mf["w_down"].to(bypass.w_down.device))
                bypass.requires_grad_(False)
                bypass.eval()
                origs_m.append((layer, orig_moe))
                layer.mlp = bypass

            return _moe_gen([[{"role": "user", "content": lme_short + q_str}]], batch_size=1, max_new_tokens=48)[0]
        finally:
            for layer, orig_moe in reversed(origs_m):
                layer.mlp = orig_moe
            for pmod, an, bl in reversed(origs_a):
                setattr(pmod, an, bl)

    rows_moe = []
    sample_total_bytes = 0
    for li, (hit, orc) in enumerate(zip(blind_20, ora_20)):
        s0_t, s1_t = _fmt_s(hit["sessions"][0]), _fmt_s(hit["sessions"][1])
        d0, d1 = hit["sessions"][0]["date"], hit["sessions"][1]["date"]
        q0 = qmap.get((li, 0), [])[:12] or [("What date was Session 1?", d0)]
        q1 = qmap.get((li, 1), [])[:12] or [("What date was Session 2?", d1)]
        doc0 = f"Chat Session 1 ({d0}):\n{s0_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc01 = f"Chronological Chat History (Session 1 on {d0}, Session 2 on {d1}; Session 2 overrides outdated counts/states):\n{s0_t}\n\n{s1_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        re_o = _moe_gen([[{"role": "user", "content": doc01 + qt}] for qt, _ in q0], batch_size=12, max_new_tokens=48)
        s0_gold_o = _moe_gen([[{"role": "user", "content": f"Based ONLY on Session 1 ({d0}) below, answer concisely ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_t}\n\nQuestion: {orc['question']}"}]], batch_size=1, max_new_tokens=48)[0]

        def _ep(ls, ss, ans):
            af = f"FINAL_ANSWER: {ans.strip()}"
            lp, sp = _chat_ids([{"role": "user", "content": ls}]), _chat_ids([{"role": "user", "content": ss}])
            at = [int(x) for x in tok.encode(af, add_special_tokens=False)] + [primary_eos]
            return {"l_full": (lp+at)[:-1], "l_plen": len(lp), "s_full": (sp+at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at} if (at and len(at)<=48) else None

        tr1 = [it for qm, am in q0 for it in [_ep(doc0+qm, lme_short+qm, am)] if it]
        tr2 = [it for qm, am in q1 for it in [_ep(doc01+qm, lme_short+qm, am)] if it]
        for (qm, _), ro in zip(q0, re_o):
            it = _ep(doc01+qm, lme_short+qm, extract_final_short_answer(ro))
            if it:
                tr2.append(it)
        with torch.no_grad():
            for x in tr1 + tr2:
                inp = torch.tensor([x["l_full"]], dtype=torch.long, device=in_dev)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                x["t_logits"] = out.logits[0, x["l_plen"]-1 : x["l_plen"]-1+x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                del out, inp

        pack1 = _train_moe_with_shared_ffn_bypass(tr1, r_attn=8, r_ffn=16, steps=38, seed_v=7100+li)
        pack2 = _train_moe_with_shared_ffn_bypass(tr2, r_attn=8, r_ffn=16, steps=44, seed_v=7200+li, parent_pack=pack1)

        m_attn = append_adapter_rank_slice(pack1["attn"], base_alpha=16.0, base_rank=8, new_slice=pack2["attn"], slice_alpha=16.0, slice_rank=8, base_rank_positions=[1]*8, slice_position=2)
        m_ffn = {l_i: concat_moe_swiglu_slices(pack1["ffn"][l_i], [1]*16, pack2["ffn"][l_i], [2]*16) for l_i in range(48)}

        if li == 0:
            a_el = sum(t.numel() for t in m_attn["adapter"].values())
            f_el = sum(mf["w_gate"].numel() + mf["w_up"].numel() + mf["w_down"].numel() for mf in m_ffn.values())
            sample_total_bytes = (a_el + f_el) * 2

        qlat = orc["question"]
        qinit = f"Before my later update, originally {qlat[0].lower() + qlat[1:]}"
        p_lat, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short + qlat}]), emb_w)
        p_ini, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short + qinit}]), emb_w)

        pred_lat = _gen_with_merged_moe(m_attn["adapter"], m_attn["rank_positions"], m_ffn, int(p_lat), qlat)
        pred_ini = _gen_with_merged_moe(m_attn["adapter"], m_attn["rank_positions"], m_ffn, int(p_ini), qinit)
        rows_moe.append({
            "has_s1": bool(orc["has_session1_prior_belief"]),
            "q_lat": qlat, "q_init": qinit,
            "gold_lat": orc["latest_answer"],
            "gold_s1": extract_final_short_answer(s0_gold_o),
            "pred_lat": pred_lat, "pred_ini": pred_ini,
        })
        del pack1, pack2, m_attn, m_ffn
        torch.cuda.empty_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()

    j_tok = AutoTokenizer.from_pretrained(judge_8b_path, trust_remote_code=False, local_files_only=True)
    j_mod = AutoModelForCausalLM.from_pretrained(judge_8b_path, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True).to(in_dev)
    j_mod.eval()
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import batched_cached_greedy_generate

    def _jb(qs, gs, ps):
        ms = [[{"role": "user", "content": f"Judge whether Candidate Answer is factually equivalent to Gold Answer.\nQuestion: {q}\nGold Answer: {g}\nCandidate Answer: {extract_final_short_answer(p)}\nOutput ONLY `VERDICT: YES` or `VERDICT: NO`."}] for q, g, p in zip(qs, gs, ps)]
        outs = batched_cached_greedy_generate(j_mod, j_tok, ms, batch_size=20, max_new_tokens=16, device=in_dev)
        return ["VERDICT: YES" in o["text"].upper() for o in outs]

    s1_sub = [r for r in rows_moe if r["has_s1"]]
    lat_v = _jb([r["q_lat"] for r in rows_moe], [r["gold_lat"] for r in rows_moe], [r["pred_lat"] for r in rows_moe])
    ini_v = _jb([r["q_init"] for r in s1_sub], [r["gold_s1"] for r in s1_sub], [r["pred_ini"] for r in s1_sub])

    return {
        "routed_experts_frozen": "6,144 / 6,144 (100% frozen)",
        "total_2slice_adapter_mib": round(sample_total_bytes / (1024.0 * 1024.0), 2),
        "prev_attn_only_moe_ref": {"latest_20_pass": "3/20", "latest_20_acc": 0.15, "init_s1_pass": "7/20", "init_s1_acc": 0.35, "combined_acc": 0.25},
        "prev_decay_lora_moe_ref": {"latest_20_pass": "5/20", "latest_20_acc": 0.25, "init_s1_pass": "7/20", "init_s1_acc": 0.35, "combined_acc": 0.30},
        "bge_large_top2_moe_ref": {"latest_20_pass": "9/20", "latest_20_acc": 0.45, "init_s1_pass": "13/20", "init_s1_acc": 0.65, "combined_acc": 0.55},
        "full_kv_moe_ref": {"latest_20_pass": "16/20", "latest_20_acc": 0.80, "init_s1_pass": "10/20", "init_s1_acc": 0.50, "combined_acc": 0.65},
        "hitep_shared_swiglu_ffn_bypass_moe": {
            "latest_20_pass": f"{sum(lat_v)}/20",
            "latest_20_acc": round(sum(lat_v) / 20.0, 4),
            "init_s1_pass": f"{sum(ini_v)}/{len(s1_sub)}",
            "init_s1_acc": round(sum(ini_v) / float(len(s1_sub)), 4),
            "combined_pass": f"{sum(lat_v)+sum(ini_v)}/{20+len(s1_sub)}",
            "combined_acc": round((sum(lat_v)+sum(ini_v)) / float(20 + len(s1_sub)), 4),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--moe30b-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--worker", choices=["orchestrate", "med", "leg_1", "leg_2", "leg_3", "w8a16", "moe_ffn"], default="orchestrate")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if args.worker == "med":
        Path(args.out_json).write_text(json.dumps(_run_atomic_block_sop_worker("med_triage", 42, args.qwen8b_path, repo_root), indent=2) + "\n", "utf-8")
        return
    if args.worker in ("leg_1", "leg_2", "leg_3"):
        s_map = {"leg_1": 42, "leg_2": 137, "leg_3": 2026}
        Path(args.out_json).write_text(json.dumps(_run_atomic_block_sop_worker("legal_compliance", s_map[args.worker], args.qwen8b_path, repo_root), indent=2) + "\n", "utf-8")
        return
    if args.worker == "w8a16":
        Path(args.out_json).write_text(json.dumps(_run_w8a16_quantized_base_worker(args.qwen8b_path, repo_root), indent=2) + "\n", "utf-8")
        return
    if args.worker == "moe_ffn":
        Path(args.out_json).write_text(json.dumps(_run_moe_30b_shared_ffn_bypass_worker(args.moe30b_path, args.qwen8b_path, repo_root), indent=2) + "\n", "utf-8")
        return

    gpus = _select_idle_a100s(count=7)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        specs = [
            ("med", str(gpus[0]["index"])),
            ("leg_1", str(gpus[1]["index"])),
            ("leg_2", str(gpus[2]["index"])),
            ("leg_3", str(gpus[3]["index"])),
            ("w8a16", str(gpus[4]["index"])),
            ("moe_ffn", f"{gpus[5]['index']},{gpus[6]['index']}"),
        ]
        procs, f_map = [], {}
        for w_name, cuda_str in specs:
            fp = Path(td) / f"{w_name}.json"
            f_map[w_name] = fp
            p = subprocess.Popen(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--qwen8b-path", args.qwen8b_path,
                    "--moe30b-path", args.moe30b_path,
                    "--repo-root", str(repo_root),
                    "--out-json", str(fp),
                    "--worker", w_name,
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": cuda_str},
            )
            procs.append((w_name, p))

        for w_name, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {w_name} failed rc={rc}")

        leg_list = [json.loads(f_map[k].read_text("utf-8")) for k in ("leg_1", "leg_2", "leg_3")]
        hyb_r = [x["atomic_blocks_plus_7mod_lora"]["strict_pass_rate"] for x in leg_list]
        hyb_f = [x["atomic_blocks_plus_7mod_lora"]["field_accuracy"] for x in leg_list]
        bare_r = [x["bare_plus_atomic_blocks_no_lora"]["strict_pass_rate"] for x in leg_list]

        rep = {
            "kind": "FINAL_THREE_STROKES_MOE_FFN_BYPASS_ATOMIC_TABLES_AND_W8A16_REPORT",
            "gpu_name": gpus[0]["name"],
            "parallel_gpus_used": 7,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "stroke1_qwen3_30b_a3b_moe_shared_swiglu_ffn_bypass": json.loads(f_map["moe_ffn"].read_text("utf-8")),
            "stroke2_atomic_block_table_keeper": {
                "med_triage_n16": json.loads(f_map["med"].read_text("utf-8")),
                "legal_compliance_n40_3seeds": {
                    "atomic_keep_ratio": leg_list[0]["atomic_keep_ratio"],
                    "atomic_retained_tokens": leg_list[0]["atomic_retained_tokens"],
                    "bare_plus_atomic_no_lora_mean_rate": round(statistics.mean(bare_r), 4),
                    "atomic_plus_lora_3seed_mean_rate": round(statistics.mean(hyb_r), 4),
                    "atomic_plus_lora_3seed_std_rate": round(statistics.stdev(hyb_r), 4),
                    "atomic_plus_lora_3seed_mean_field_acc": round(statistics.mean(hyb_f), 4),
                    "per_seed": leg_list,
                },
            },
            "stroke3_w8a16_quantized_base_zero_retrain": json.loads(f_map["w8a16"].read_text("utf-8")),
        }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", "utf-8")


if __name__ == "__main__":
    main()
