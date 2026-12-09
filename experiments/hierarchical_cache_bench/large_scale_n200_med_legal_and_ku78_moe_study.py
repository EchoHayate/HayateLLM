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


def _build_sealed_n200_eval_suite(domain: str, forbidden_sigs: set[str]) -> list[dict]:
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_CAP_MATRIX,
        _format_legal_vignette,
        _format_med_vignette,
        legal_sop_evaluate,
        med_sop_evaluate,
    )

    rng = random.Random(900200 if domain == "med_triage" else 900201)
    seen = set(forbidden_sigs)
    suite: list[dict] = []

    if domain == "med_triage":
        regimens = ["CEFEPIME_IV", "MEROPENEM_IV", "VANCO_IV", "APIXABAN_PO", "LINEZOLID_PO", "PIPTAZO_IV", "DAPTO_IV"]
        while len(suite) < 200:
            bucket = len(suite) % 5
            reg = rng.choice(regimens)
            age = rng.randint(40, 91)
            alb = round(rng.uniform(2.3, 4.4), 1)
            egfr = rng.randint(8, 95)
            aki = rng.choice([0, 0, 0, 1, 2, 3])
            qtc = rng.randint(415, 498)
            pot = round(rng.uniform(3.6, 5.5), 1)
            plt = rng.randint(60, 310)
            bleed = False
            maoi = False

            if bucket == 0:
                qtc = rng.randint(510, 565)
            elif bucket == 1:
                reg = "APIXABAN_PO"
                if rng.random() < 0.5:
                    bleed = True
                else:
                    plt = rng.randint(15, 44)
            elif bucket == 2:
                if rng.random() < 0.5:
                    reg = "LINEZOLID_PO"
                    maoi = True
                else:
                    reg = "PIPTAZO_IV"
                    pot = round(rng.uniform(5.7, 6.5), 1)
            elif bucket == 3:
                age = rng.randint(75, 92)
                alb = round(rng.uniform(2.2, 3.1), 1)
                egfr = rng.choice([70, 68, 66, 63, 41, 38, 33, 25, 22, 18])
                aki = rng.choice([0, 1])

            cand = {
                "age": age,
                "albumin_g_dl": alb,
                "egfr": egfr,
                "aki_stage": aki,
                "qtc_ms": qtc,
                "potassium_mmol": pot,
                "platelets_k": plt,
                "active_bleed": bleed,
                "on_maoi": maoi,
                "requested_regimen": reg,
            }
            sig = json.dumps(cand, sort_keys=True)
            if sig in seen:
                continue
            seen.add(sig)
            obj = {"id": f"MED200_{len(suite)+1:03d}", "input": cand, "expected": med_sop_evaluate(cand)}
            obj["vignette"] = _format_med_vignette(obj)
            suite.append(obj)
        return suite

    v_tiers = ["TIER_STRATEGIC", "TIER_CORE", "TIER_STD"]
    d_classes = ["D0_BIO_PII", "D1_CUST_PII", "D2_CONFID", "D3_PUBLIC"]
    cb_non_none = ["EU_FRANKFURT", "EU_DUBLIN", "SG_SINGAPORE", "JP_TOKYO", "US_VIRGINIA"]
    all_cbs = ["NONE"] + cb_non_none
    renew_all = [6, 12, 18, 24, 30, 36, 48, 60]
    while len(suite) < 200:
        bucket = len(suite) % 6
        vt = rng.choice(v_tiers)
        dc = rng.choice(d_classes)
        cb = rng.choice(all_cbs)
        sec = rng.choice([True, False])
        law = rng.choice(["DOMESTIC_COURT", "NEUTRAL_ARBITRATION"])
        ip_u = True
        ren = rng.choice(renew_all)
        conv = rng.choice([True, False])
        p_cap = rng.choice([1, 2, 3, 4, 5, 6, 8, 10])

        if bucket == 0:
            dc = "D0_BIO_PII"
            cb = rng.choice(cb_non_none)
            sec = False
            ip_u = rng.choice([True, False])
        elif bucket == 1:
            if dc == "D0_BIO_PII" and cb != "NONE":
                sec = True
            law = "FOREIGN_LITIGATION"
            ip_u = rng.choice([True, False])
        elif bucket == 2:
            dc = rng.choice(["D0_BIO_PII", "D1_CUST_PII", "D2_CONFID"])
            if dc == "D0_BIO_PII" and cb != "NONE":
                sec = True
            ip_u = False
        elif bucket == 3:
            if dc == "D0_BIO_PII" and cb != "NONE":
                sec = True
            ip_u = True if dc != "D3_PUBLIC" else rng.choice([True, False])
            ren = rng.choice([18, 24, 30, 36, 48, 60])
            conv = False
        elif bucket == 4:
            if vt in ("TIER_CORE", "TIER_STD") and dc == "D3_PUBLIC":
                dc = rng.choice(["D0_BIO_PII", "D1_CUST_PII", "D2_CONFID"])
            if dc == "D0_BIO_PII" and cb != "NONE":
                sec = True
            ip_u = True if dc != "D3_PUBLIC" else rng.choice([True, False])
            if ren > 12:
                conv = True
            floor_cap = LEGAL_CAP_MATRIX[vt][dc]
            p_cap = rng.choice(list(range(1, floor_cap)))
        else:
            if dc == "D0_BIO_PII" and cb != "NONE":
                sec = True
            ip_u = True if dc != "D3_PUBLIC" else rng.choice([True, False])
            if ren > 12:
                conv = True
            floor_cap = LEGAL_CAP_MATRIX[vt][dc]
            p_cap = rng.choice([c for c in (1, 2, 3, 4, 5, 6, 8, 10) if c >= floor_cap])

        cand = {
            "vendor_tier": vt,
            "data_class": dc,
            "cross_border": cb,
            "has_sec_assessment": sec,
            "governing_law": law,
            "ip_indemnity_uncapped": ip_u,
            "auto_renew_months": ren,
            "terminate_for_conv": conv,
            "proposed_cap_x": p_cap,
        }
        sig = json.dumps(cand, sort_keys=True)
        if sig in seen:
            continue
        seen.add(sig)
        obj = {"id": f"LEG200_{len(suite)+1:03d}", "input": cand, "expected": legal_sop_evaluate(cand)}
        obj["vignette"] = _format_legal_vignette(obj)
        suite.append(obj)
    return suite


def _run_n200_med_and_legal_seed_worker(
    seed_val: int,
    model_path: str,
    repo_root: Path,
    out_json: Path,
    domains_to_run: tuple[str, ...] = ("med_triage", "legal_compliance"),
) -> None:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModelForCausalLM, AutoTokenizer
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
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import (
        build_discrepancy_repair_prompt,
        build_initial_symbolic_compaction_prompt,
        select_best_verified_core,
    )

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    def chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False)
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def batch_gen(messages_list: list[list[dict]], batch_size: int = 25, max_new_tokens: int = 160, temperature: float = 0.0) -> tuple[list[str], float]:
        results: list[str] = []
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
            for r_i in range(bsz):
                toks_out = []
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        break
                    toks_out.append(col[r_i])
                results.append(tok.decode(toks_out, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        torch.cuda.synchronize()
        return results, time.perf_counter() - t0

    ds_full = build_and_verify_cross_domain_dataset()
    public_bundle = ds_full["public_bundle"]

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

    domain_outputs = {}
    for domain in domains_to_run:
        manual_text = public_bundle[domain]["sop_manual_text"]
        seed_examples = public_bundle[domain]["seeds"]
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

        def _msg_with_kernel(c_obj: dict, kernel_txt: str = "") -> list[dict]:
            hdr = f"{base_hdr}\n[Verified Symbolic Kernel]:\n{kernel_txt}" if kernel_txt else base_hdr
            return [{"role": "user", "content": f"{hdr}\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]

        ex_fmt = "\n\n".join(s["vignette"] for s in seed_examples[:3])
        author_ps = [
            [{"role": "user", "content": (
                f"{manual_text}\n\nExample Case Vignettes:\n{ex_fmt}\n\n"
                f"Batch {b_i + 1}: Read every section, threshold, arithmetic adjustment, override rule, and table row in the manual above. "
                "Write 6 NEW, diverse boundary case vignettes in the exact same concise vignette style. "
                "Separate each vignette strictly with `=== VIGNETTE ===` on its own line. Output ONLY vignettes."
            )}]
            for b_i in range(24)
        ]
        torch.manual_seed(400000 + seed_val + (1 if domain == "med_triage" else 2))
        torch.cuda.manual_seed(400000 + seed_val + (1 if domain == "med_triage" else 2))
        a_txts, _ = batch_gen(author_ps, batch_size=12, max_new_tokens=420, temperature=0.7)

        authored_cases = []
        seen_norm = {re.sub(r"\s+", " ", s["vignette"].strip().lower()) for s in seed_examples}
        req_kw = "Patient" if domain == "med_triage" else "Vendor"
        for at in a_txts:
            for blk in at.split("=== VIGNETTE ==="):
                lns = [ln.strip() for ln in blk.strip().splitlines() if ln.strip() and not ln.strip().startswith("===")]
                cv = "\n".join(lns)
                if len(cv) < 50 or req_kw not in cv:
                    continue
                nk = re.sub(r"\s+", " ", cv.lower())
                if nk in seen_norm:
                    continue
                seen_norm.add(nk)
                authored_cases.append({"id": f"BLIND_{len(authored_cases)+1:03d}", "vignette": cv})
                if len(authored_cases) >= 140:
                    break
            if len(authored_cases) >= 140:
                break

        long_m = [render_cot_messages(domain, c_it, public_bundle, is_long=True) for c_it in authored_cases]
        votes: list[list[str]] = [[] for _ in range(len(authored_cases))]
        g0, _ = batch_gen(long_m, batch_size=14, max_new_tokens=160, temperature=0.0)
        for i, gt in enumerate(g0):
            votes[i].append(gt)
        for vk in range(4):
            torch.manual_seed(seed_val * 20 + vk)
            torch.cuda.manual_seed(seed_val * 20 + vk)
            gs, _ = batch_gen(long_m, batch_size=14, max_new_tokens=160, temperature=0.55)
            for i, gt in enumerate(gs):
                votes[i].append(gt)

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
            bcj, blist = max(by_cj.items(), key=lambda kv: len(kv[1]))
            if len(blist) >= 2:
                consensus.append({"case": c_it, "target_text": blist[0], "canon_json": bcj})

        p_init_k = build_initial_symbolic_compaction_prompt(manual_text, max_words=300)
        draft_k, _ = batch_gen([[{"role": "user", "content": p_init_k}]], batch_size=1, max_new_tokens=720, temperature=0.0)
        cur_kernel = draft_k[0].strip()

        audit_slice = consensus[:40]
        orig_man_toks = len(tok.encode(manual_text, add_special_tokens=False))
        kernel_candidates: list[tuple[str, int, float]] = []

        for r_round in range(3):
            k_msgs = [_msg_with_kernel(x["case"], cur_kernel) for x in audit_slice]
            k_outs, _ = batch_gen(k_msgs, batch_size=20, max_new_tokens=160, temperature=0.0)
            discs = []
            agree_cnt = 0
            for x_a, ko in zip(audit_slice, k_outs):
                jo = extract_first_json_object(ko)
                if jo is not None and canonical_json(jo) == x_a["canon_json"]:
                    agree_cnt += 1
                else:
                    discs.append({"vignette": x_a["case"]["vignette"], "full_output": x_a["canon_json"], "compact_output": ko[-120:]})
            agr_rate = agree_cnt / float(max(len(audit_slice), 1))
            k_toks = len(tok.encode(cur_kernel, add_special_tokens=False))
            kernel_candidates.append((cur_kernel, k_toks, agr_rate))
            if agr_rate >= 0.95 or r_round == 2 or not discs:
                break
            p_rep = build_discrepancy_repair_prompt(manual_text, cur_kernel, discs, max_words=340)
            rep_o, _ = batch_gen([[{"role": "user", "content": p_rep}]], batch_size=1, max_new_tokens=760, temperature=0.0)
            cur_kernel = rep_o[0].strip()

        verified_core = select_best_verified_core(
            kernel_candidates,
            original_tokens=orig_man_toks,
            initial_agreement=kernel_candidates[0][2],
        )

        train_items = list(consensus)
        for s_it in seed_examples:
            train_items.insert(0, {"case": s_it, "target_text": render_seed_micro_cot(domain, s_it), "canon_json": canonical_json(s_it["expected"])})

        pool_pure, pool_ver = [], []
        for vit in train_items:
            lm = render_cot_messages(domain, vit["case"], public_bundle, is_long=True)
            sm_p = _msg_with_kernel(vit["case"], "")
            sm_v = _msg_with_kernel(vit["case"], verified_core.compact_text)
            lp, sp_p, sp_v = chat_ids(lm), chat_ids(sm_p), chat_ids(sm_v)
            at = [int(x) for x in tok.encode(vit["target_text"], add_special_tokens=False)] + [primary_eos]
            if not at or len(at) > 160:
                continue
            pool_pure.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp_p + at)[:-1], "s_plen": len(sp_p), "alen": len(at), "t_ids": at})
            pool_ver.append({"s_full": (sp_v + at)[:-1], "s_plen": len(sp_v), "alen": len(at), "t_ids": at})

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
                    pool_ver[off + i]["t_logits"] = tl
                del out, inp, msk

        def _train_7m(pool_u, sd_u):
            origs, named = [], []
            torch.manual_seed(sd_u)
            torch.cuda.manual_seed(sd_u)
            try:
                for p_s, b_l in targets_7:
                    pp, an = p_s.rsplit(".", 1)
                    pmod = model.get_submodule(pp)
                    wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=16, alpha=32.0)
                    origs.append((pmod, an, b_l))
                    setattr(pmod, an, wm)
                    named.append((p_s, wm))
                pars = [p for _, w in named for p in (w.adapter_a, w.adapter_b)]
                opt = torch.optim.AdamW(pars, lr=4.5e-4, weight_decay=0.01)
                bsz = min(8, len(pool_u))
                model.config.use_cache = False
                rng_s = random.Random(sd_u)
                shuf = list(pool_u)
                for st in range(300):
                    if (st * bsz) % max(len(shuf), 1) < bsz:
                        rng_s.shuffle(shuf)
                    lr_c = 4.5e-4 * (1.0 - 0.85 * (st / 299.0))
                    for pg in opt.param_groups:
                        pg["lr"] = lr_c
                    opt.zero_grad(set_to_none=True)
                    fb = [shuf[(st * bsz + j) % len(shuf)] for j in range(bsz)]
                    for m_off in range(0, len(fb), 2):
                        mb = fb[m_off : m_off + 2]
                        wf = len(mb) / float(len(fb))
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
                return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
            finally:
                for pmod, an, bl in reversed(origs):
                    setattr(pmod, an, bl)

        ad_pure = _train_7m(pool_pure, seed_val)
        ad_ver = _train_7m(pool_ver, seed_val + 7)

        forb = {json.dumps(s["input"], sort_keys=True) for s in seed_examples}
        for prior_grp in (
            public_bundle[domain]["unlabeled"],
            public_bundle[domain]["blind_test_inputs"],
        ):
            for p_item in prior_grp:
                forb.add(json.dumps(p_item["input"], sort_keys=True))
        eval200 = _build_sealed_n200_eval_suite(domain, forb)

        kv_b = 36 * 2 * 8 * 128 * 2
        sl_toks = len(chat_ids(render_cot_messages(domain, eval200[0], public_bundle, is_long=True)))
        sp_toks = len(chat_ids(_msg_with_kernel(eval200[0], "")))
        sv_toks = len(chat_ids(_msg_with_kernel(eval200[0], verified_core.compact_text)))
        full_mib = round(((sl_toks - sp_toks) * kv_b) / (1024.0 * 1024.0), 2)
        kern_mib = round(((sv_toks - sp_toks) * kv_b) / (1024.0 * 1024.0), 2)
        lora_mib = round((sum(t.numel() for t in ad_pure.values()) * 2) / (1024.0 * 1024.0), 2)

        def _ev200(msgs_u, ad_u, mib_u):
            origs = []
            try:
                if ad_u is not None:
                    for p_s, b_l in targets_7:
                        pp, an = p_s.rsplit(".", 1)
                        pmod = model.get_submodule(pp)
                        wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=16, alpha=32.0)
                        with torch.no_grad():
                            wm.adapter_a.copy_(ad_u[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                            wm.adapter_b.copy_(ad_u[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                        wm.requires_grad_(False)
                        wm.eval()
                        origs.append((pmod, an, b_l))
                        setattr(pmod, an, wm)
                txts, sec = batch_gen(msgs_u, batch_size=25, max_new_tokens=160, temperature=0.0)
            finally:
                for pmod, an, bl in reversed(origs):
                    setattr(pmod, an, bl)
            bools = []
            fm = 0
            for gt, ec in zip(txts, eval200):
                sc = score_structured_sop_prediction(domain, gt, ec["expected"])
                bools.append(bool(sc["strict_pass"]))
                fm += sc["matched_fields"]
            return {
                "strict_pass_200": f"{sum(bools)}/200",
                "strict_pass_rate": round(sum(bools) / 200.0, 4),
                "field_accuracy_1000": round(fm / 1000.0, 4),
                "per_tenant_state_mib": round(mib_u, 2),
                "compression_vs_full_kv": round(full_mib / max(mib_u, 0.1), 2),
                "eval_200_wall_seconds": round(sec, 2),
                "bools": bools,
            }

        m_long_200 = [render_cot_messages(domain, c, public_bundle, is_long=True) for c in eval200]
        m_pure_200 = [_msg_with_kernel(c, "") for c in eval200]
        m_ver_200 = [_msg_with_kernel(c, verified_core.compact_text) for c in eval200]

        r_full = _ev200(m_long_200, None, full_mib) if seed_val == 42 else None
        r_bare_k = _ev200(m_ver_200, None, kern_mib)
        r_pure_l = _ev200(m_pure_200, ad_pure, lora_mib)
        r_hyb_kl = _ev200(m_ver_200, ad_ver, lora_mib + kern_mib)

        domain_outputs[domain] = {
            "seed": seed_val,
            "verified_core_meta": {
                "original_manual_tokens": verified_core.original_tokens,
                "compact_kernel_tokens": verified_core.compact_tokens,
                "token_keep_ratio": verified_core.token_keep_ratio,
                "initial_self_audit_agreement": verified_core.initial_self_audit_agreement,
                "repaired_self_audit_agreement": verified_core.repaired_self_audit_agreement,
                "repair_rounds_used": verified_core.repair_rounds_used,
                "kernel_preview": verified_core.compact_text[:350],
            },
            "arms": {
                "full_bf16_kv_200": r_full,
                "bare_base_plus_verified_kernel_200": r_bare_k,
                "pure_7mod_lora_0_text_200": r_pure_l,
                "kl_verified_kernel_plus_7mod_lora_200": r_hyb_kl,
            },
        }

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base model weights drifted!")
    out_json.write_text(json.dumps(domain_outputs, indent=2) + "\n", "utf-8")


def _run_moe_ku78_shard_worker(moe_dir_str: str, bge_path: str, repo_root: Path, shard_idx: int, num_shards: int, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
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

    bge_tok = AutoTokenizer.from_pretrained(bge_path, trust_remote_code=False, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(bge_path, torch_dtype=torch.float16, trust_remote_code=False, local_files_only=True).to(in_dev)
    bge_mod.eval()

    @torch.no_grad()
    def _bge_enc(texts: list[str], is_q: bool = False) -> torch.Tensor:
        pf = "Represent this sentence for searching relevant passages: " if is_q else ""
        enc = bge_tok([pf + t for t in texts], padding=True, truncation=True, max_length=512, return_tensors="pt").to(in_dev)
        return functional.normalize(bge_mod(**enc).last_hidden_state[:, 0].float(), p=2, dim=-1)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    all_b = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    all_o = bundle["sealed_oracles"]["longmemeval_ku78_oracles"]
    my_items = [(i, all_b[i], all_o[i]) for i in range(len(all_b)) if (i % num_shards) == shard_idx]

    attn_targets = [(f"model.layers.{idx}.self_attn.{nm}", getattr(layer.self_attn, nm)) for idx, layer in enumerate(model.model.layers) for nm in ("q_proj", "k_proj", "v_proj", "o_proj")]
    lme_short = "Based on our personal chat history, answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
    emb_w = model.model.embed_tokens.weight

    router = TemporalPositionalSliceRouter(hidden_size=hidden_sz, slice_positions=[1, 2], proj_dim=64, pe_dim=32).to(in_dev)
    with torch.no_grad():
        d_anc = []
        for s_desc in ("Earlier first session initial past state before update", "Current latest active updated state now"):
            d_ids = tok.encode(s_desc, add_special_tokens=False) or [pad_id]
            d_anc.append(functional.embedding(torch.tensor(d_ids, dtype=torch.long, device=in_dev), emb_w).float().mean(dim=0))
        router.set_slice_descriptor_anchors(torch.stack(d_anc, dim=0))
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
    for li, (_gi, hit, _o) in enumerate(my_items):
        for si, sess in enumerate(hit["sessions"]):
            ts = sess["turns"]
            for ti in range(0, len(ts), 2):
                ex_ps.append([{"role": "user", "content": f"Read this dated snippet (Date: {sess['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {ts[ti]['content']}\nAssistant: {ts[ti+1]['content'][:400] if ti+1<len(ts) else ''}"}])
                ex_m.append((li, si))
    ex_outs = _moe_gen(ex_ps, batch_size=24, max_new_tokens=96)
    qmap: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, et in zip(ex_m, ex_outs):
        qmap.setdefault(mk, []).extend(parse_self_study_qa_pairs(et))

    def _train_bypass(pool, steps, seed_v, parent_pack=None):
        origs_a, origs_m, named_a, named_m = [], [], [], []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed_all(seed_v)
        model.config.use_cache = False
        try:
            for p_s, b_l in attn_targets:
                pp, an = p_s.rsplit(".", 1)
                pmod = model.get_submodule(pp)
                pa = parent_pack["attn"][f"{p_s}.adapter_a"] if parent_pack else None
                pb = parent_pack["attn"][f"{p_s}.adapter_b"] if parent_pack else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=8, alpha=16.0, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0)
                origs_a.append((pmod, an, b_l))
                setattr(pmod, an, wm)
                named_a.append((p_s, wm))
            for l_i, layer in enumerate(model.model.layers):
                om = layer.mlp
                pf = parent_pack["ffn"][l_i] if parent_pack else None
                bp = SharedSwiGLUMoEBypass(om, hidden_size=hidden_sz, rank=16, frozen_parent_state=pf)
                origs_m.append((layer, om))
                layer.mlp = bp
                named_m.append((l_i, bp))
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
            return {"attn": {f"{ps}.{ab}": getattr(w, ab).detach().cpu().clone() for ps, w in named_a for ab in ("adapter_a", "adapter_b")}, "ffn": {li: b.export_slice_state() for li, b in named_m}}
        finally:
            for layer, om in reversed(origs_m):
                layer.mlp = om
            for pmod, an, bl in reversed(origs_a):
                setattr(pmod, an, bl)

    def _gen_merged(m_attn, a_pos, m_ffn, max_pos, q_s):
        cols = torch.nonzero(torch.tensor(a_pos) <= int(max_pos), as_tuple=False).view(-1)
        origs_a, origs_m = [], []
        try:
            for p_s, b_l in attn_targets:
                pp, an = p_s.rsplit(".", 1)
                pmod = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=int(cols.numel()), alpha=2.0 * int(cols.numel()))
                with torch.no_grad():
                    wm.adapter_a.copy_(m_attn[f"{p_s}.adapter_a"][cols].to(b_l.weight.device, torch.float32))
                    wm.adapter_b.copy_(m_attn[f"{p_s}.adapter_b"][:, cols].to(b_l.weight.device, torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs_a.append((pmod, an, b_l))
                setattr(pmod, an, wm)
            for l_i, layer in enumerate(model.model.layers):
                om = layer.mlp
                mf = m_ffn[l_i]
                bp = SharedSwiGLUMoEBypass(om, hidden_size=hidden_sz, rank=mf["rank"], alpha=mf["scale"] * mf["rank"], active_max_pos=max_pos, rank_positions=mf["rank_positions"])
                with torch.no_grad():
                    bp.w_gate.copy_(mf["w_gate"].to(bp.w_gate.device))
                    bp.w_up.copy_(mf["w_up"].to(bp.w_up.device))
                    bp.w_down.copy_(mf["w_down"].to(bp.w_down.device))
                bp.requires_grad_(False)
                bp.eval()
                origs_m.append((layer, om))
                layer.mlp = bp
            return _moe_gen([[{"role": "user", "content": lme_short + q_s}]], batch_size=1, max_new_tokens=48)[0]
        finally:
            for layer, om in reversed(origs_m):
                layer.mlp = om
            for pmod, an, bl in reversed(origs_a):
                setattr(pmod, an, bl)

    rows = []
    for li, (g_idx, hit, orc) in enumerate(my_items):
        s0_t, s1_t = _fmt_s(hit["sessions"][0]), _fmt_s(hit["sessions"][1])
        d0, d1 = hit["sessions"][0]["date"], hit["sessions"][1]["date"]
        q0 = qmap.get((li, 0), [])[:12] or [("What date was Session 1?", d0)]
        q1 = qmap.get((li, 1), [])[:12] or [("What date was Session 2?", d1)]
        doc0 = f"Chat Session 1 ({d0}):\n{s0_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc01 = f"Chronological Chat History (Session 1 on {d0}, Session 2 on {d1}; Session 2 overrides outdated counts/states):\n{s0_t}\n\n{s1_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        re_o = _moe_gen([[{"role": "user", "content": doc01 + qt}] for qt, _ in q0], batch_size=12, max_new_tokens=48)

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

        p1 = _train_bypass(tr1, steps=36, seed_v=8100+g_idx)
        p2 = _train_bypass(tr2, steps=42, seed_v=8200+g_idx, parent_pack=p1)
        m_a = append_adapter_rank_slice(p1["attn"], base_alpha=16.0, base_rank=8, new_slice=p2["attn"], slice_alpha=16.0, slice_rank=8, base_rank_positions=[1]*8, slice_position=2)
        m_f = {l_i: concat_moe_swiglu_slices(p1["ffn"][l_i], [1]*16, p2["ffn"][l_i], [2]*16) for l_i in range(48)}

        qlat = orc["question"]
        qinit = f"Before my later update, originally {qlat[0].lower() + qlat[1:]}"
        chks = [f"[Date: {s['date']}]\nUser: {s['turns'][ti]['content']}\nAssistant: {s['turns'][ti+1]['content'] if ti+1<len(s['turns']) else ''}" for s in hit["sessions"] for ti in range(0, len(s["turns"]), 2)]
        ce = _bge_enc(chks, is_q=False)
        qe = _bge_enc([qlat, qinit], is_q=True)
        t2_l = sorted(torch.topk((qe[0:1] @ ce.t())[0], k=min(2, len(chks))).indices.tolist())
        t2_i = sorted(torch.topk((qe[1:2] @ ce.t())[0], k=min(2, len(chks))).indices.tolist())

        ctx_o = _moe_gen([
            [{"role": "user", "content": f"Based ONLY on Session 1 ({d0}) below, answer concisely ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_t}\n\nQuestion: {qlat}"}],
            [{"role": "user", "content": lme_short + qlat}],
            [{"role": "user", "content": "Retrieved Chronological Snippets:\n" + "\n---\n".join(chks[i] for i in t2_l) + f"\n\n{lme_short}{qlat}"}],
            [{"role": "user", "content": "Retrieved Chronological Snippets:\n" + "\n---\n".join(chks[i] for i in t2_i) + f"\n\n{lme_short}{qinit}"}],
            [{"role": "user", "content": doc01 + qlat}],
            [{"role": "user", "content": doc01 + qinit}],
        ], batch_size=2, max_new_tokens=48)

        pl, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short + qlat}]), emb_w)
        pi, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short + qinit}]), emb_w)
        pred_l = _gen_merged(m_a["adapter"], m_a["rank_positions"], m_f, int(pl), qlat)
        pred_i = _gen_merged(m_a["adapter"], m_a["rank_positions"], m_f, int(pi), qinit)

        rows.append({
            "global_idx": g_idx,
            "has_s1": bool(orc["has_session1_prior_belief"]),
            "q_lat": qlat, "q_init": qinit,
            "gold_lat": orc["latest_answer"],
            "gold_s1": extract_final_short_answer(ctx_o[0]),
            "preds": {
                "bare": {"lat": ctx_o[1], "init": ctx_o[1]},
                "bge_large_top2": {"lat": ctx_o[2], "init": ctx_o[3]},
                "hitep_swiglu_bypass_moe": {"lat": pred_l, "init": pred_i},
                "full_kv": {"lat": ctx_o[4], "init": ctx_o[5]},
            },
        })
        del p1, p2, m_a, m_f
        torch.cuda.empty_cache()

    out_json.write_text(json.dumps(rows, indent=2) + "\n", "utf-8")


def _score_moe_ku78(rows: list[dict], judge_8b_path: str, gpu_idx: int, repo_root: Path) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_idx)}
    with tempfile.TemporaryDirectory() as td:
        ip, op = Path(td) / "r.json", Path(td) / "s.json"
        ip.write_text(json.dumps(rows), "utf-8")
        code = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(repo_root)!r})
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import batched_cached_greedy_generate
from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p, extract_final_short_answer

rows = json.loads(Path({str(ip)!r}).read_text('utf-8'))
rows.sort(key=lambda x: x['global_idx'])
assert len(rows) == 78
s1 = [r for r in rows if r['has_s1']]
assert len(s1) == 70

dev = torch.device('cuda:0')
tok = AutoTokenizer.from_pretrained({judge_8b_path!r}, trust_remote_code=False, local_files_only=True)
mod = AutoModelForCausalLM.from_pretrained({judge_8b_path!r}, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True).to(dev)
mod.eval()

def _jb(qs, gs, ps):
    ms = [{{'role': 'user', 'content': f"Judge whether Candidate Answer is factually equivalent to Gold Answer.\\nQuestion: {{q}}\\nGold Answer: {{g}}\\nCandidate Answer: {{extract_final_short_answer(p)}}\\nOutput ONLY `VERDICT: YES` or `VERDICT: NO`."}} for q, g, p in zip(qs, gs, ps)]
    outs = batched_cached_greedy_generate(mod, tok, [[m] for m in ms], batch_size=40, max_new_tokens=16, device=dev)
    return ['VERDICT: YES' in o['text'].upper() for o in outs]

arms = {{}}
c_bools = {{}}
for a in ('bare', 'bge_large_top2', 'hitep_swiglu_bypass_moe', 'full_kv'):
    lj = _jb([r['q_lat'] for r in rows], [r['gold_lat'] for r in rows], [r['preds'][a]['lat'] for r in rows])
    ij = _jb([r['q_init'] for r in s1], [r['gold_s1'] for r in s1], [r['preds'][a]['init'] for r in s1])
    c_bools[a] = lj + ij
    arms[a] = {{
        'latest_78_pass': f'{{sum(lj)}}/78', 'latest_78_acc': round(sum(lj)/78.0, 4),
        'init_s1_70_pass': f'{{sum(ij)}}/70', 'init_s1_70_acc': round(sum(ij)/70.0, 4),
        'combined_148_pass': f'{{sum(lj)+sum(ij)}}/148', 'combined_148_acc': round((sum(lj)+sum(ij))/148.0, 4),
    }}
res = {{
    'arms': arms,
    'mcnemar_hitep_vs_bge_top2_latest78': exact_mcnemar_two_sided_p(c_bools['hitep_swiglu_bypass_moe'][:78], c_bools['bge_large_top2'][:78]),
    'mcnemar_hitep_vs_bare_148': exact_mcnemar_two_sided_p(c_bools['hitep_swiglu_bypass_moe'], c_bools['bare']),
}}
Path({str(op)!r}).write_text(json.dumps(res, indent=2), 'utf-8')
"""
        subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True)
        return json.loads(op.read_text("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--moe30b-path", required=True)
    ap.add_argument("--bge-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--worker", choices=["orchestrate", "sop_seed", "moe_shard"], default="orchestrate")
    ap.add_argument("--domain", choices=["both", "med_triage", "legal_compliance"], default="both")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-idx", type=int, default=0)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    _setup_imports(repo_root)
    if args.worker == "sop_seed":
        doms = ("med_triage", "legal_compliance") if args.domain == "both" else (args.domain,)
        _run_n200_med_and_legal_seed_worker(args.seed, args.qwen8b_path, repo_root, Path(args.out_json), domains_to_run=doms)
        return
    if args.worker == "moe_shard":
        _run_moe_ku78_shard_worker(args.moe30b_path, args.bge_path, repo_root, args.shard_idx, 2, Path(args.out_json))
        return

    gpus = _select_idle_a100s(count=7)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        sop_files = {}
        procs = []
        for idx_s, sd in enumerate((42, 137, 2026)):
            fp = Path(td) / f"sop_{sd}.json"
            sop_files[sd] = fp
            p = subprocess.Popen(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--qwen8b-path", args.qwen8b_path, "--moe30b-path", args.moe30b_path, "--bge-path", args.bge_path,
                    "--repo-root", str(repo_root), "--out-json", str(fp), "--worker", "sop_seed", "--seed", str(sd),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[idx_s]["index"])},
            )
            procs.append((f"sop_{sd}", p))

        moe_files = []
        for s_i, pair in enumerate(((gpus[3]["index"], gpus[4]["index"]), (gpus[5]["index"], gpus[6]["index"]))):
            fm = Path(td) / f"moe_{s_i}.json"
            moe_files.append(fm)
            pm = subprocess.Popen(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--qwen8b-path", args.qwen8b_path, "--moe30b-path", args.moe30b_path, "--bge-path", args.bge_path,
                    "--repo-root", str(repo_root), "--out-json", str(fm), "--worker", "moe_shard", "--shard-idx", str(s_i),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": f"{pair[0]},{pair[1]}"},
            )
            procs.append((f"moe_shard_{s_i}", pm))

        for lbl, pr in procs:
            rc = pr.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {lbl} failed rc={rc}")

        from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p

        sop_by_seed = {sd: json.loads(sop_files[sd].read_text("utf-8")) for sd in (42, 137, 2026)}
        sop_summary = {}
        for dom in ("med_triage", "legal_compliance"):
            full_ref = sop_by_seed[42][dom]["arms"]["full_bf16_kv_200"]
            full_bools = full_ref.pop("bools")
            bare_r, pure_r, hyb_r, hyb_f = [], [], [], []
            per_sd_clean = []
            mcnemar_seed42 = None
            for sd in (42, 137, 2026):
                d_s = sop_by_seed[sd][dom]
                b_arm = d_s["arms"]["bare_base_plus_verified_kernel_200"]
                p_arm = d_s["arms"]["pure_7mod_lora_0_text_200"]
                h_arm = d_s["arms"]["kl_verified_kernel_plus_7mod_lora_200"]
                b_bool = b_arm.pop("bools")
                p_arm.pop("bools")
                h_bool = h_arm.pop("bools")
                if sd == 42:
                    mcnemar_seed42 = {
                        "hybrid_vs_full_kv_200": exact_mcnemar_two_sided_p(h_bool, full_bools),
                        "hybrid_vs_bare_kernel_200": exact_mcnemar_two_sided_p(h_bool, b_bool),
                    }
                bare_r.append(b_arm["strict_pass_rate"])
                pure_r.append(p_arm["strict_pass_rate"])
                hyb_r.append(h_arm["strict_pass_rate"])
                hyb_f.append(h_arm["field_accuracy_1000"])
                per_sd_clean.append({
                    "seed": sd,
                    "verified_core_meta": d_s["verified_core_meta"],
                    "bare_kernel_no_lora": b_arm,
                    "pure_7mod_lora": p_arm,
                    "kl_verified_kernel_plus_lora": h_arm,
                })
            sop_summary[dom] = {
                "eval_cases_count": 200,
                "eval_fields_count": 1000,
                "full_bf16_kv_ceiling_200": full_ref,
                "bare_kernel_no_lora_3seed_mean_std": f"{round(statistics.mean(bare_r), 4)} +- {round(statistics.stdev(bare_r), 4)}",
                "pure_7mod_lora_3seed_mean_std": f"{round(statistics.mean(pure_r), 4)} +- {round(statistics.stdev(pure_r), 4)}",
                "kl_verified_kernel_plus_lora_3seed_mean_rate": round(statistics.mean(hyb_r), 4),
                "kl_verified_kernel_plus_lora_3seed_std_rate": round(statistics.stdev(hyb_r), 4),
                "kl_verified_kernel_plus_lora_3seed_mean_field_acc": round(statistics.mean(hyb_f), 4),
                "mcnemar_paired_200_seed42": mcnemar_seed42,
                "per_seed": per_sd_clean,
            }

        moe_rows = []
        for mf in moe_files:
            moe_rows.extend(json.loads(mf.read_text("utf-8")))
        moe_ku78_scored = _score_moe_ku78(moe_rows, args.qwen8b_path, gpus[0]["index"], repo_root)

        rep = {
            "kind": "LARGE_SCALE_N200_MED_LEGAL_3SEED_AND_FULL_KU78_MOE30B_REPORT",
            "gpu_name": gpus[0]["name"],
            "parallel_gpus_used": 7,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "n200_med_and_legal_kl_verified_compaction_3seeds": sop_summary,
            "qwen3_30b_a3b_moe_full_ku78_148probes": moe_ku78_scored,
        }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", "utf-8")


if __name__ == "__main__":
    main()
