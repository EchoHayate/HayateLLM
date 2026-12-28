from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import socket
import statistics
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F


LN2 = math.log(2.0)


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    for p in (repo_root, repo_root / "experiments/lora_necessity"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


class _SimpleLoRALinear(nn.Module):
    def __init__(self, base: nn.Module, rank: int, alpha: float | None = None) -> None:
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else 2.0 * rank)
        self.scale = self.alpha / float(self.rank)
        d_out, d_in = int(base.weight.shape[0]), int(base.weight.shape[1])
        dev = base.weight.device
        self.adapter_a = nn.Parameter(torch.empty(self.rank, d_in, device=dev, dtype=torch.float32))
        self.adapter_b = nn.Parameter(torch.zeros(d_out, self.rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.adapter_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        xf = x.float()
        delta = self.scale * F.linear(F.linear(xf, self.adapter_a), self.adapter_b)
        return y + delta.to(dtype=y.dtype)


def _load_hf_8b(model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(dev)
    model.eval()
    model.requires_grad_(False)

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=dev)

    def chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def batch_gen(messages_list: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 32) -> tuple[list[str], float]:
        outs: list[str] = []
        model.config.use_cache = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [chat_ids(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((bsz, max_p), dtype=torch.long, device=dev)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=dev)
                msk[r_i, max_p - plen :] = 1
            pos = (msk.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=msk, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1], dim=-1)
            del out
            cols = [nxt.tolist()]
            fin = torch.isin(nxt, stop_tensor)
            cur_m = msk
            for _ in range(max_new_tokens - 1):
                if bool(fin.all()):
                    break
                cur_m = torch.cat([cur_m, torch.ones((bsz, 1), dtype=torch.long, device=dev)], dim=-1)
                sp = (cur_m.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_o = model(input_ids=nxt.unsqueeze(-1), attention_mask=cur_m, position_ids=sp, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = st_o.past_key_values
                nxt = torch.argmax(st_o.logits[:, -1], dim=-1)
                del st_o
                cols.append(nxt.tolist())
                fin = fin | torch.isin(nxt, stop_tensor)
            del pkv, inp, msk, cur_m
            for r_i in range(bsz):
                t_out = []
                for c in cols:
                    if c[r_i] in stop_set:
                        break
                    t_out.append(c[r_i])
                outs.append(tok.decode(t_out, skip_special_tokens=True).strip())
        torch.cuda.synchronize()
        return outs, time.perf_counter() - t0

    return dev, tok, model, pad_id, chat_ids, batch_gen


# =============================================================================
# EXPERIMENT C: Frozen Model-Level Global RVQ Weight Codebook + Variable-Rate Thin Pointers
# =============================================================================


def run_exp_c_global_rvq(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.l1_eviction_archiver import compile_paged_l1_kv_zero_forward, compute_inverse_rope_cos_sin
    from tinyvllm.lora.minimal_falsification_primitives import (
        encode_decode_with_frozen_rvq_codebook,
        fit_global_rvq_codebook_on_generic_kv,
    )
    from tinyvllm.lora.paged_latent_index_pool import clear_paged_latent_slot
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=24576,
        max_num_batched_tokens=24576,
        max_kvcache_blocks=256,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=512,
        latent_dir_max_blocks_per_slot=128,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=12,
    )
    _ = eng.enable_l1_eviction_latent_archiver(min_archive_tokens=1024, keep_tail_tokens=0, segment_tokens=2048, async_background=False)

    def _per_pos_rope_rotate(k_htd: torch.Tensor, inv_sign: float) -> torch.Tensor:
        # k_htd: [H_kv, T, D]; exact RoPE(inv_sign * t) for t = 0..T-1
        _, t_len, d = [int(x) for x in k_htd.shape]
        half = d // 2
        rot_mod = eng.model_runner.model.model.layers[0].self_attn.rotary_emb
        cs = rot_mod.cos_sin_cache[:t_len].detach().float().to(k_htd.device)  # [T, D]
        c_h = cs[:, :half]
        s_h = cs[:, half:] * float(inv_sign)
        c_full = torch.cat([c_h, c_h], dim=-1).unsqueeze(0)  # [1, T, D]
        s_full = torch.cat([s_h, s_h], dim=-1).unsqueeze(0)
        kf = k_htd.float()
        k_rot = torch.cat([-kf[..., half:], kf[..., :half]], dim=-1)
        return (kf * c_full + k_rot * s_full).contiguous()

    # 1. Fit FROZEN Generic Model-Level Global RVQ Codebook on 100% unrelated historical/geographical/software prose!
    generic_paragraphs = []
    topics = [
        ("Maritime Navigation", "Celestial sextants measure angular altitude above the horizon to determine latitude across open ocean basins."),
        ("Compiler Optimization", "Static single assignment form simplifies constant propagation, dead-code elimination, and register coloring."),
        ("Alpine Glaciology", "Firn compaction transforms seasonal snowpack into dense crystalline glacier ice over multi-decadal cycles."),
        ("Renaissance Architecture", "Double-shell masonry domes distribute meridional hoop stresses through concentric stone compression rings."),
        ("Distributed Consensus", "Quorum intersection guarantees state-machine safety across asynchronous network partitions and leader elections."),
        ("Botanical Taxonomy", "Vascular cambium division produces secondary xylem inward and phloem outward in perennial woody stems."),
    ]
    for p_i in range(280):
        title, body = topics[p_i % len(topics)]
        generic_paragraphs.append(
            f"Chapter {p_i + 1} ({title} Survey Part {(p_i // 6) + 1}): {body} "
            f"Field observation #{100 + p_i * 3} recorded baseline variance {(p_i * 17) % 97}% across station {(p_i % 14) + 1}."
        )
    cal_ids = tok.encode("<|im_start|>user\n" + "\n\n".join(generic_paragraphs), add_special_tokens=False)[:14336]
    _ = eng.generate([cal_ids + [100, 101]], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True), use_tqdm=False)
    vics_cal = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    vic_c = max(vics_cal, key=lambda v: int(v["num_tokens"]))
    blk_cal = list(vic_c["block_ids"])
    n_cal = int(vic_c["num_tokens"])
    kv_live = eng.model_runner.kv_cache
    n_layers, _, bs, n_kv, h_dim = [int(x) for x in kv_live.shape[1:]]
    blk_t_cal = torch.tensor(blk_cal, dtype=torch.int64, device=kv_live.device)

    cal_k_pre, cal_v = [], []
    for l_i in range(n_layers):
        k_post = kv_live[0, l_i].index_select(0, blk_t_cal).reshape(-1, n_kv, h_dim)[:n_cal].permute(1, 0, 2)
        v_raw = kv_live[1, l_i].index_select(0, blk_t_cal).reshape(-1, n_kv, h_dim)[:n_cal].permute(1, 0, 2).float()
        cal_k_pre.append(_per_pos_rope_rotate(k_post, inv_sign=-1.0))
        cal_v.append(v_raw)
    eng.cpp_fast_engine.core.unpin_archived_blocks(blk_cal)

    t_fit0 = time.perf_counter()
    global_cb = fit_global_rvq_codebook_on_generic_kv(
        cal_k_pre, cal_v, layer_group_size=4, num_subspaces=16, num_stages=4, num_centroids=256, kmeans_iters=14
    )
    torch.cuda.synchronize()
    offline_cb_fit_s = time.perf_counter() - t_fit0
    del cal_k_pre, cal_v
    torch.cuda.empty_cache()

    # 2. Sealed Test Workloads (Exact 240-Row Random 12-Char Keys N=48 + 40-Drug Clinical Manual N=40)
    rng = random.Random(20261217)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    rows, qa_ledger = [], []
    for i in range(240):
        acct = f"ACCT-{1000 + i}"
        api_key = "".join(rng.choice(alphabet) for _ in range(12))
        rate = f"{rng.randint(100000, 999999) / 1000000:.6f}"
        chksum = "".join(rng.choice("0123456789abcdef") for _ in range(10))
        rows.append(
            f"Record {i:03d} | Account={acct} | SecretKey={api_key} | FeeRate={rate} | Checksum={chksum} | "
            f"AuditNote=Verified-Cluster-Node-{(i * 7) % 19}-Region-{(i * 3) % 5}"
        )
    ledger_text = "CRYPTOGRAPHIC LEDGER DUMP (STRICT EXACT MATCH REQUIRED):\n" + "\n".join(rows) + "\n\n"
    for idx in [i * 5 for i in range(48)]:
        acct = f"ACCT-{1000 + idx}"
        expected_key = rows[idx].split("SecretKey=")[1].split(" |")[0]
        qa_ledger.append((f"What is the exact 12-character SecretKey for {acct}? Output ONLY the 12-character SecretKey.", expected_key))

    drugs = [
        "Cefepime", "Meropenem", "Vancomycin", "Linezolid", "Piperacillin", "Amikacin", "Aztreonam", "Daptomycin",
        "Tigecycline", "Colistin", "Ceftazidime", "Ertapenem", "Fluconazole", "Voriconazole", "Caspofungin", "Acyclovir",
        "Ganciclovir", "Levofloxacin", "Ciprofloxacin", "Moxifloxacin", "Gentamicin", "Tobramycin", "Rifampin", "Clindamycin",
        "Metronidazole", "Doxycycline", "Minocycline", "Trimethoprim", "Fosfomycin", "Nitrofurantoin", "Cefazolin", "Ceftriaxone",
        "Ampicillin", "Nafcillin", "Oxacillin", "Cefotaxime", "Cefuroxime", "Cefixime", "Clarithromycin", "Azithromycin",
    ]
    sections, qa_manual = [], []
    for idx, drug in enumerate(drugs):
        dose_mg = (idx * 75 + 150) % 950 + 100
        interval_h = [6, 8, 12, 24][idx % 4]
        renal_cap = (idx * 35 + 50) % 300 + 50
        sections.append(
            f"=== CLINICAL PROTOCOL SECTION {idx + 1}: {drug.upper()} ADMINISTRATION STANDARD ===\n"
            f"1. Indication & Mechanism: `{drug}` is administered intravenously under hospital formulary tier {(idx % 3) + 1} "
            f"for documented systemic infections requiring targeted antimicrobial stewardship.\n"
            f"2. Standard Adult Dosing: Administer exactly `{dose_mg} mg` every `{interval_h} hours` via controlled infusion pump "
            f"over 60 minutes with continuous hemodynamic monitoring.\n"
            f"3. Renal Impairment Adjustment: When creatinine clearance falls below 30 mL/min, cap the maintenance dose strictly at "
            f"`{renal_cap} mg` and verify trough serum concentration prior to the fourth dose.\n"
            f"4. Compatibility & Storage: Reconstitute in sterile normal saline; maintain refrigerated stability between 2C and 8C "
            f"for up to 24 hours under laminar hood protocol SOP-PHARM-{200 + idx}.\n"
        )
        if idx % 2 == 0:
            qa_manual.append((f"According to the Clinical Protocol, what is the exact Standard Adult Dosing (in mg) for {drug}? Reply with ONLY the integer number followed by mg.", f"{dose_mg} mg"))
        else:
            qa_manual.append((f"According to the Clinical Protocol for {drug}, what is the strict maintenance dose cap (in mg) when creatinine clearance falls below 30 mL/min? Reply with ONLY the integer number followed by mg.", f"{renal_cap} mg"))
    for app_i in range(1, 35):
        sections.append(
            f"=== APPENDIX B.{app_i}: GENERAL INFUSION SAFETY & AUDIT TRAIL ===\n"
            + "\n".join(
                f"Guideline B.{app_i}.{k}: Pharmacy verification checkpoint {k} requires dual-pharmacist sign-off and barcode scan "
                f"reconciliation within {15 + (app_i + k) % 30} minutes of order entry."
                for k in range(1, 14)
            )
        )
    manual_text = "\n\n".join(sections) + "\n\n"

    def _eval_unseen_doc(hdr_txt: str, qa_list: list[tuple[str, str]], max_gen: int) -> dict:
        h_ids = tok.encode("<|im_start|>user\n" + hdr_txt, add_special_tokens=False)
        al_len = (len(h_ids) // 256) * 256
        pref = h_ids[:al_len]
        rem_h = h_ids[al_len:]
        prompts = [
            pref + rem_h + tok.encode(q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
            for q, _ in qa_list
        ]
        sp_gen = SamplingParams(temperature=0.0, max_tokens=max_gen, ignore_eos=False)
        sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

        def _cap_logits() -> torch.Tensor:
            cap = []
            orig_fn = eng.model_runner.model.compute_logits

            def _hk(hs):
                lg = orig_fn(hs)
                cap.append(lg.detach().float().cpu())
                return lg

            eng.model_runner.model.compute_logits = _hk
            try:
                for p in prompts:
                    _ = eng.generate([p], sp_1, use_tqdm=False)
            finally:
                eng.model_runner.model.compute_logits = orig_fn
            return torch.cat(cap, dim=0)

        clear_paged_latent_slot(eng.model_runner.model, 1)
        eng.latent_dir_registry.unregister_slot(1)
        outs_ora = eng.generate(prompts, sp_gen, use_tqdm=False)
        lg_ora = _cap_logits()
        lp_ora = F.log_softmax(lg_ora, dim=-1)
        p_ora = lp_ora.exp()

        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
        vic = max(vics, key=lambda v: int(v["num_tokens"]))
        blk_ids = list(vic["block_ids"])
        n_tok = int(vic["num_tokens"])
        blk_gpu = torch.tensor(blk_ids, dtype=torch.int64, device=kv_live.device)
        orig_blks = kv_live[:, :, blk_gpu].clone()
        orig_bytes = 2 * n_layers * n_kv * n_tok * h_dim * 2

        doc_k_pre, doc_v = [], []
        for l_i in range(n_layers):
            kp = orig_blks[0, l_i].reshape(-1, n_kv, h_dim)[:n_tok].permute(1, 0, 2)
            vr = orig_blks[1, l_i].reshape(-1, n_kv, h_dim)[:n_tok].permute(1, 0, 2).float()
            doc_k_pre.append(_per_pos_rope_rotate(kp, inv_sign=-1.0))
            doc_v.append(vr)

        def _score_arm(outs_c, lg_c: torch.Tensor, ptr_bytes: int, encode_ms: float) -> dict:
            lp_c = F.log_softmax(lg_c, dim=-1)
            kl_b = ((p_ora * (lp_ora - lp_c)).sum(dim=-1).clamp(min=0.0) / LN2).mean().item()
            id_m, tot_t, hits = 0, 0, 0
            for o_r, o_c, (_, gold) in zip(outs_ora, outs_c, qa_list):
                tr, tc = o_r["token_ids"], o_c["token_ids"]
                ml = max(len(tr), len(tc), 1)
                id_m += sum(1 for a, b in zip(tr, tc) if a == b)
                tot_t += ml
                if gold.lower() in o_c["text"].lower():
                    hits += 1
            return {
                "encode_wall_ms": round(encode_ms, 2),
                "user_pointer_mib": round(ptr_bytes / (1024**2), 2),
                "compression_vs_bf16": round(orig_bytes / max(1, ptr_bytes), 2),
                "kl_bits_per_token": round(kl_b, 4),
                "token_identity_pct": round(100.0 * id_m / max(1, tot_t), 2),
                "exact_hits": f"{hits}/{len(qa_list)}",
                "accuracy_pct": round(100.0 * hits / len(qa_list), 2),
            }

        arms = {"0_full_bf16_kv_oracle": _score_arm(outs_ora, lg_ora, orig_bytes, 0.0)}

        # FP8 E4M3 reference
        t0 = time.perf_counter()
        for kv_i in range(2):
            for l_i in range(n_layers):
                x = orig_blks[kv_i, l_i].float()
                sc = x.abs().amax().clamp(min=1e-8) / 448.0
                kv_live[kv_i, l_i, blk_gpu] = ((x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc).to(kv_live.dtype)
        torch.cuda.synchronize()
        ms_fp8 = (time.perf_counter() - t0) * 1000.0
        arms["1_fp8_e4m3_kv"] = _score_arm(eng.generate(prompts, sp_gen, use_tqdm=False), _cap_logits(), orig_bytes // 2, ms_fp8)

        # RVQ Arms: Fixed 1-Stage, Fixed 2-Stage, Variable-Rate 1->4 Stage (25%), Fixed 4-Stage
        for arm_key, b_st, m_st, hi_frac in (
            ("2_rvq_fixed_1stage_1bit_collision_test", 1, 1, 0.0),
            ("3_rvq_fixed_2stage_2bit", 2, 2, 0.0),
            ("4_rvq_variable_rate_1to4stage_25pct", 1, 4, 0.25),
            ("5_rvq_fixed_4stage_4bit", 4, 4, 0.0),
        ):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rk_pre, rv_rec, ptr_b = encode_decode_with_frozen_rvq_codebook(
                global_cb, doc_k_pre, doc_v, base_stages=b_st, max_stages=m_st, high_precision_token_fraction=hi_frac
            )
            torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - t0) * 1000.0

            kv_clone = orig_blks.clone()
            for l_i in range(n_layers):
                kp_rec = _per_pos_rope_rotate(rk_pre[l_i], inv_sign=+1.0).permute(1, 0, 2).to(kv_live.dtype)
                vp_rec = rv_rec[l_i].permute(1, 0, 2).to(kv_live.dtype)
                kv_clone[0, l_i].view(-1, n_kv, h_dim)[:n_tok] = kp_rec
                kv_clone[1, l_i].view(-1, n_kv, h_dim)[:n_tok] = vp_rec
            kv_live[:, :, blk_gpu] = kv_clone
            arms[arm_key] = _score_arm(eng.generate(prompts, sp_gen, use_tqdm=False), _cap_logits(), ptr_b, enc_ms)

        # Cross-Layer SVD Reference (G=4, seg=2048, r=384)
        kv_live[:, :, blk_gpu] = orig_blks
        cos_n, sin_n = compute_inverse_rope_cos_sin(n_tok, h_dim, model=eng.model_runner.model, device=kv_live.device)
        torch.cuda.synchronize()
        t_svd0 = time.perf_counter()
        rec_svd = compile_paged_l1_kv_zero_forward(
            kv_live, blk_ids, n_tok, num_q_heads=32, cos_neg_prefix_len=cos_n, sin_neg_prefix_len=sin_n,
            layer_group_size=4, rank_k=384, rank_v=384, segment_tokens=2048, absorb_sigma_in_weights=True,
        )
        torch.cuda.synchronize()
        svd_ms = (time.perf_counter() - t_svd0) * 1000.0
        eng.register_promoted_latent_index_weights(1, rec_svd, long_prefix_ids=list(vic["prefix_tokens"]), short_prefix_ids=[])
        arms["6_cross_layer_svd_g4_seg2048_r384_ref"] = _score_arm(
            eng.generate(prompts, sp_gen, use_tqdm=False), _cap_logits(), rec_svd.total_bytes, svd_ms
        )
        clear_paged_latent_slot(eng.model_runner.model, 1)
        eng.latent_dir_registry.unregister_slot(1)
        eng.cpp_fast_engine.core.unpin_archived_blocks(blk_ids)
        return {"prefix_tokens": n_tok, "num_queries": len(qa_list), "arms": arms}

    res_keys = _eval_unseen_doc(ledger_text, qa_ledger, max_gen=20)
    res_med = _eval_unseen_doc(manual_text, qa_manual, max_gen=16)
    eng.exit()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "experiment": "Problem C Minimal Falsification: Frozen Model-Level Global RVQ Codebook vs Fixed PQ Collision & Cross-Layer SVD",
                "shared_global_codebook_weight_mib": round(global_cb.codebook_weight_bytes_bf16 / (1024**2), 2),
                "offline_generic_prose_calibration_seconds": round(offline_cb_fit_s, 2),
                "unseen_16k_240row_random_12char_keys_n48": res_keys,
                "unseen_16k_40drug_clinical_manual_n40": res_med,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# EXPERIMENT B: Multi-Block O(1) LoRA Sum Interference vs Top-1 RAG vs Per-Layer Soft-Routed LoRA
# =============================================================================


def run_exp_b_multiblock(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from tinyvllm.lora.minimal_falsification_primitives import (
        PerLayerHiddenSoftRoutedLoRA,
        orthogonalize_lora_blocks_rowspace,
    )
    from tinyvllm.lora.parametric_kv_weights import polish_compact_kv_head_continuous

    dev, tok, model, pad_id, chat_ids, batch_gen = _load_hf_8b(model_path)

    # Construct 6 Strictly Disjoint Synthetic Modules (3 Two-Hop Chains: B0->B1, B2->B3, B4->B5)
    people = ["Elena Vance", "Marcus Thorne", "Sora Takahashi", "Liam OConnor", "Priya Nair", "Henrik Lind", "Nadia Kouri", "Tomas Vega"]
    roles = ["KESTREL-4", "ORION-9", "LYRA-2", "DRACO-7", "VELA-5", "CYGNUS-8", "CORVUS-3", "HYDRA-6"]
    pins = ["8392", "4716", "9205", "6184", "3529", "7461", "2843", "5917"]

    services = ["Chronos-Auth", "Aegis-Ledger", "Helios-Queue", "Zephyr-Cache", "Titan-Index", "Nyx-Gateway", "Boreas-Sync", "Atlas-Router"]
    shards = ["COBALT-7", "AMBER-3", "QUARTZ-9", "ONYX-5", "JADE-2", "TOPAZ-8", "BERYL-4", "OPAL-6"]
    ports = ["19440", "28310", "37520", "46190", "52840", "61370", "43920", "57260"]

    compounds = ["Nexavirin", "Talozepam", "Corvaline", "Zephromycin", "Lumivastin", "Brevitaxel", "Orixaban", "Pralidox"]
    classes = ["SIGMA-3", "DELTA-8", "KAPPA-5", "THETA-2", "OMEGA-7", "EPSILON-4", "ZETA-9", "LAMBDA-6"]
    antidotes = ["Thaloxime-B", "Folinic-V9", "Glucarpid-K", "Idaruciz-M", "Andexanet-Q", "Sugammad-R", "Protamine-Z", "Deferox-H"]

    modules = [
        ("B0_Personnel_Roles", "\n".join(f"- Engineer {p} holds primary security role `{r}`." for p, r in zip(people, roles)),
         [(f"What is the exact security role code assigned to Engineer {p}? Output ONLY the code.", r) for p, r in zip(people, roles)]),
        ("B1_Role_VaultPINs", "\n".join(f"- Security role `{r}` uses master vault PIN `{pin}`." for r, pin in zip(roles, pins)),
         [(f"What is the exact 4-digit master vault PIN for security role {r}? Output ONLY the 4 digits.", pin) for r, pin in zip(roles, pins)]),
        ("B2_Service_Shards", "\n".join(f"- Microservice {s} is hosted on mesh shard `{sh}`." for s, sh in zip(services, shards)),
         [(f"Which mesh shard hosts microservice {s}? Output ONLY the shard code.", sh) for s, sh in zip(services, shards)]),
        ("B3_Shard_Ports", "\n".join(f"- Mesh shard `{sh}` fails over to emergency TCP port `{pt}`." for sh, pt in zip(shards, ports)),
         [(f"What is the emergency failover TCP port for mesh shard {sh}? Output ONLY the 5-digit port.", pt) for sh, pt in zip(shards, ports)]),
        ("B4_Compound_Class", "\n".join(f"- Pharmaceutical compound {c} binds to receptor class `{cl}`." for c, cl in zip(compounds, classes)),
         [(f"Which receptor class does compound {c} bind to? Output ONLY the class code.", cl) for c, cl in zip(compounds, classes)]),
        ("B5_Class_Antidotes", "\n".join(f"- Receptor class `{cl}` toxicity is reversed exclusively by antidote `{an}`." for cl, an in zip(classes, antidotes)),
         [(f"Which specific antidote reverses receptor class {cl} toxicity? Output ONLY the antidote name.", an) for cl, an in zip(classes, antidotes)]),
    ]

    single_hop_eval = [(k, q, ans) for k, (_, _, qas) in enumerate(modules) for q, ans in qas]
    two_hop_eval = (
        [(0, 1, f"Think step by step in one short sentence (first state their security role code, then state that role's master vault PIN): What master vault PIN should Engineer {p} use?", r, pin) for p, r, pin in zip(people, roles, pins)]
        + [(2, 3, f"Think step by step in one short sentence (first state its mesh shard code, then state that shard's failover TCP port): What emergency failover TCP port handles microservice {s}?", sh, pt) for s, sh, pt in zip(services, shards, ports)]
        + [(4, 5, f"Think step by step in one short sentence (first state its receptor class code, then state that class's reversal antidote): Which antidote reverses an overdose of compound {c}?", cl, an) for c, cl, an in zip(compounds, classes, antidotes)]
    )

    target_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    def _iter_targets():
        for l_i, layer in enumerate(model.model.layers):
            for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                yield f"L{l_i}.{nm}", layer.self_attn, nm, getattr(layer.self_attn, nm)
            for nm in ("gate_proj", "up_proj", "down_proj"):
                yield f"L{l_i}.{nm}", layer.mlp, nm, getattr(layer.mlp, nm)

    # Distill each of the K=6 O(1) LoRA blocks (r=12) independently + capture per-module activation prototypes!
    rank_b = 12
    blocks_a: dict[str, list[torch.Tensor]] = {key: [] for key, _, _, _ in _iter_targets()}
    blocks_b: dict[str, list[torch.Tensor]] = {key: [] for key, _, _, _ in _iter_targets()}
    block_protos: dict[str, list[torch.Tensor]] = {key: [] for key, _, _, _ in _iter_targets()}
    prompt_emb_anchors: list[torch.Tensor] = []

    t_distill0 = time.perf_counter()
    for k_idx, (m_name, doc_txt, qas) in enumerate(modules):
        # Build rich self-study pairs for block k_idx
        train_pairs = []
        for q_s, a_s in qas:
            train_pairs.extend([
                (q_s, a_s),
                (f"State the exact mapping documented for: {q_s.split('for ')[-1] if 'for ' in q_s else q_s}", a_s),
            ])
        # Precompute teacher logits WITH doc_txt in prompt
        items = []
        for q_s, a_s in train_pairs:
            t_p = chat_ids([{"role": "user", "content": f"Reference Module:\n{doc_txt}\n\n{q_s}"}])
            s_p = chat_ids([{"role": "user", "content": q_s}])
            a_ids = tok.encode(a_s, add_special_tokens=False) + [int(tok.eos_token_id[0] if isinstance(tok.eos_token_id, list) else tok.eos_token_id)]
            t_full = torch.tensor([t_p + a_ids], dtype=torch.long, device=dev)
            with torch.no_grad():
                t_out = model(input_ids=t_full, use_cache=False, return_dict=True)
                t_lg = t_out.logits[0, len(t_p) - 1 : len(t_p) - 1 + len(a_ids)].detach().to(torch.bfloat16).clone()
            items.append({"s_full": s_p + a_ids, "s_plen": len(s_p), "alen": len(a_ids), "t_lg": t_lg, "a_ids": a_ids})

        # Capture prompt embedding anchor & per-layer input prototype on student prompts for this module!
        with torch.no_grad():
            all_q_ids = [chat_ids([{"role": "user", "content": q_s}]) for q_s, _ in qas]
            q_embs = [model.model.embed_tokens(torch.tensor(ids, device=dev)).float().mean(dim=0) for ids in all_q_ids]
            prompt_emb_anchors.append(F.normalize(torch.stack(q_embs, dim=0).mean(dim=0), p=2, dim=-1).cpu())

            cap_sums: dict[str, torch.Tensor] = {}
            cap_cnts: dict[str, int] = {}
            hooks = []
            for key, _, _, lin in _iter_targets():
                def _mk_hk(k_str):
                    def _fn(_m, args):
                        xf = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                        v = F.normalize(xf, p=2, dim=-1).mean(dim=0)
                        cap_sums[k_str] = cap_sums.get(k_str, torch.zeros_like(v)) + v
                        cap_cnts[k_str] = cap_cnts.get(k_str, 0) + 1
                    return _fn
                hooks.append(lin.register_forward_pre_hook(_mk_hk(key)))
            for ids in all_q_ids:
                _ = model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
            for h in hooks:
                h.remove()
            for key in block_protos:
                block_protos[key].append((cap_sums[key] / max(1, cap_cnts[key])).cpu())

        # Train strict O(1) LoRA for module k_idx (40 steps + off-topic KL anchor every 4th step!)
        torch.manual_seed(400 + k_idx)
        saved_mods = []
        wrapped = {}
        for key, parent, attr, lin in _iter_targets():
            w = _SimpleLoRALinear(lin, rank=rank_b)
            saved_mods.append((parent, attr, lin))
            setattr(parent, attr, w)
            wrapped[key] = w
        pars = [p for w in wrapped.values() for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(pars, lr=7e-4, weight_decay=0.01)

        anchor_ids = torch.tensor([chat_ids([{"role": "user", "content": "Explain how binary search works in two sentences."}])], device=dev)
        with torch.no_grad():
            # Base anchor logits (adapter_b == 0 at step 0!)
            anc_base_lp = F.log_softmax(model(input_ids=anchor_ids, use_cache=False).logits.float(), dim=-1).detach()

        for st in range(44):
            opt.zero_grad(set_to_none=True)
            batch = [items[(st * 4 + j) % len(items)] for j in range(4)]
            ml = max(len(x["s_full"]) for x in batch)
            inp = torch.full((4, ml), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((4, ml), dtype=torch.long, device=dev)
            for i, x in enumerate(batch):
                inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], device=dev)
                msk[i, : len(x["s_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False)
            losses = []
            for i, x in enumerate(batch):
                sl = out.logits[i, x["s_plen"] - 1 : x["s_plen"] - 1 + x["alen"]].float()
                tl = x["t_lg"].float()
                kl = F.kl_div(F.log_softmax(sl, dim=-1), F.log_softmax(tl, dim=-1), log_target=True, reduction="batchmean")
                ce = F.cross_entropy(sl, torch.tensor(x["a_ids"], device=dev))
                losses.append(kl + ce)
            loss = torch.stack(losses).mean()
            if st % 4 == 3:
                cur_lp = F.log_softmax(model(input_ids=anchor_ids, use_cache=False).logits.float(), dim=-1)
                loss = loss + 0.5 * F.kl_div(cur_lp, anc_base_lp, log_target=True, reduction="batchmean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()

        for key, w in wrapped.items():
            blocks_a[key].append(w.adapter_a.detach().cpu().clone())
            blocks_b[key].append(w.adapter_b.detach().cpu().clone())
        for parent, attr, lin in reversed(saved_mods):
            setattr(parent, attr, lin)

    torch.cuda.synchronize()
    lora_compile_s = time.perf_counter() - t_distill0
    one_block_bytes = sum((blocks_a[k][0].numel() + blocks_b[k][0].numel()) * 2 for k in blocks_a)
    six_blocks_bytes = one_block_bytes * 6

    def _eval_arm_fn(gen_1hop_fn, gen_2hop_fn) -> dict:
        t0 = time.perf_counter()
        o1 = gen_1hop_fn([[{"role": "user", "content": q}] for _, q, _ in single_hop_eval])
        o2 = gen_2hop_fn([[{"role": "user", "content": q}] for _, _, q, _, _ in two_hop_eval])
        dt = time.perf_counter() - t0
        h1 = sum(1 for pred, (_, _, gold) in zip(o1, single_hop_eval) if gold.lower() in pred.lower())
        h2 = sum(1 for pred, (_, _, _, _mid, gold) in zip(o2, two_hop_eval) if gold.lower() in pred.lower())
        h2_mid = sum(1 for pred, (_, _, _, mid, _) in zip(o2, two_hop_eval) if mid.lower() in pred.lower())
        return {
            "single_hop_hits": f"{h1}/{len(single_hop_eval)}",
            "single_hop_acc_pct": round(100.0 * h1 / len(single_hop_eval), 2),
            "two_hop_intermediate_hits": f"{h2_mid}/{len(two_hop_eval)}",
            "two_hop_final_hits": f"{h2}/{len(two_hop_eval)}",
            "two_hop_acc_pct": round(100.0 * h2 / len(two_hop_eval), 2),
            "eval_wall_seconds": round(dt, 2),
        }

    results_b = {}
    # 0) Bare Base
    results_b["0_bare_base"] = _eval_arm_fn(
        lambda ms: batch_gen(ms, 16, 24)[0], lambda ms: batch_gen(ms, 12, 64)[0]
    )

    # 1) Full KV (all 6 modules concatenated in prompt)
    all_docs = "\n\n".join(f"[{nm}]\n{txt}" for nm, txt, _ in modules)
    results_b["1_full_kv_all_6_modules"] = _eval_arm_fn(
        lambda ms: batch_gen([[{"role": "user", "content": all_docs + "\n\n" + m[0]["content"]}] for m in ms], 16, 24)[0],
        lambda ms: batch_gen([[{"role": "user", "content": all_docs + "\n\n" + m[0]["content"]}] for m in ms], 12, 64)[0],
    )

    def _with_mounted_custom(mount_fn, fn_body):
        saved = []
        try:
            for key, parent, attr, lin in _iter_targets():
                saved.append((parent, attr, lin))
                setattr(parent, attr, mount_fn(key, lin))
            return fn_body()
        finally:
            for parent, attr, lin in reversed(saved):
                setattr(parent, attr, lin)

    # 2) Naive Sum of all 6 O(1) LoRA blocks
    def _mk_sum(ortho: bool):
        def _m(key, lin):
            al, bl = blocks_a[key], blocks_b[key]
            if ortho:
                al, bl = orthogonalize_lora_blocks_rowspace(al, bl)
            a_cat = torch.cat(al, dim=0)
            b_cat = torch.cat(bl, dim=1)
            w = _SimpleLoRALinear(lin, rank=a_cat.shape[0], alpha=2.0 * a_cat.shape[0])
            with torch.no_grad():
                w.adapter_a.copy_(a_cat.to(lin.weight.device))
                w.adapter_b.copy_(b_cat.to(lin.weight.device))
            return w
        return _m

    results_b["2_naive_sum_6_loras"] = _with_mounted_custom(
        _mk_sum(False),
        lambda: _eval_arm_fn(lambda ms: batch_gen(ms, 16, 24)[0], lambda ms: batch_gen(ms, 12, 64)[0]),
    )
    results_b["3_orthogonal_rowspace_sum_6_loras"] = _with_mounted_custom(
        _mk_sum(True),
        lambda: _eval_arm_fn(lambda ms: batch_gen(ms, 16, 24)[0], lambda ms: batch_gen(ms, 12, 64)[0]),
    )

    # 4) Prompt-Level Top-1 Black-Box Router (selects 1 block from prompt embedding similarity)
    anc_mat = torch.stack(prompt_emb_anchors, dim=0).to(dev)  # [6, D]

    def _gen_top1_router(ms_list: list[list[dict]], max_new: int) -> list[str]:
        preds = [""] * len(ms_list)
        by_blk: dict[int, list[int]] = {}
        with torch.no_grad():
            for idx, m in enumerate(ms_list):
                ids = chat_ids(m)
                qe = F.normalize(model.model.embed_tokens(torch.tensor(ids, device=dev)).float().mean(dim=0), p=2, dim=-1)
                best_k = int(torch.argmax(anc_mat @ qe).item())
                by_blk.setdefault(best_k, []).append(idx)
        for k_sel, req_indices in by_blk.items():
            sub_ms = [ms_list[i] for i in req_indices]

            def _m1(key, lin, kk=k_sel):
                w = _SimpleLoRALinear(lin, rank=rank_b)
                with torch.no_grad():
                    w.adapter_a.copy_(blocks_a[key][kk].to(lin.weight.device))
                    w.adapter_b.copy_(blocks_b[key][kk].to(lin.weight.device))
                return w

            sub_o = _with_mounted_custom(_m1, lambda: batch_gen(sub_ms, 16, max_new)[0])
            for i, txt in zip(req_indices, sub_o):
                preds[i] = txt
        return preds

    results_b["4_prompt_top1_blackbox_router"] = _eval_arm_fn(
        lambda ms: _gen_top1_router(ms, 24), lambda ms: _gen_top1_router(ms, 64)
    )

    # 5) Per-Layer Token-Level Hidden-State Soft-Routed LoRA (top_m_blocks=2)
    routed_mods: dict[str, PerLayerHiddenSoftRoutedLoRA] = {}

    def _mk_soft_routed(key, lin):
        pr = torch.stack(block_protos[key], dim=0)
        rm = PerLayerHiddenSoftRoutedLoRA(
            lin, blocks_a[key], blocks_b[key], pr, scale=2.0, temperature=0.07, null_sink_cosine=0.18, top_m_blocks=2
        )
        routed_mods[key] = rm
        return rm

    res_soft = _with_mounted_custom(
        _mk_soft_routed,
        lambda: _eval_arm_fn(lambda ms: batch_gen(ms, 16, 24)[0], lambda ms: batch_gen(ms, 12, 64)[0]),
    )
    results_b["5_per_layer_hidden_soft_routed_lora"] = res_soft

    # 6) Honest Pareto Counterpart: Compressed KV Softmax on all 6 modules combined!
    del model
    gc.collect()
    torch.cuda.empty_cache()

    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.l1_eviction_archiver import compile_paged_l1_kv_zero_forward, compute_inverse_rope_cos_sin
    from tinyvllm.sampling_params import SamplingParams

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng_kv = LLMEngine(
        model_path,
        max_num_seqs=48,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        max_kvcache_blocks=128,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=64,
        latent_dir_max_blocks_per_slot=32,
        latent_dir_max_rank=128,
        latent_dir_max_segments_per_slot=2,
    )
    _ = eng_kv.enable_l1_eviction_latent_archiver(min_archive_tokens=256, keep_tail_tokens=0, segment_tokens=4096, async_background=False)
    hdr_b_ids = tok.encode("<|im_start|>user\n" + all_docs + "\n\n", add_special_tokens=False)
    # Pad header with neutral separator lines if < 512 tokens so 256-token blocks align cleanly
    while len(hdr_b_ids) < 512:
        hdr_b_ids.extend(tok.encode("# --- Module Registry Entry ---\n", add_special_tokens=False))
    al_b = (len(hdr_b_ids) // 256) * 256
    pref_b = hdr_b_ids[:al_b]
    rem_b = hdr_b_ids[al_b:]

    t_kvc0 = time.perf_counter()
    _ = eng_kv.generate([pref_b + [100, 101]], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True), use_tqdm=False)
    vics_b = eng_kv.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    vic_b = max(vics_b, key=lambda v: int(v["num_tokens"]))
    kv_b = eng_kv.model_runner.kv_cache
    cn_b, sn_b = compute_inverse_rope_cos_sin(int(vic_b["num_tokens"]), int(kv_b.shape[-1]), model=eng_kv.model_runner.model, device=kv_b.device)
    rec_b = compile_paged_l1_kv_zero_forward(
        kv_b, list(vic_b["block_ids"]), int(vic_b["num_tokens"]), num_q_heads=32,
        cos_neg_prefix_len=cn_b, sin_neg_prefix_len=sn_b, layer_group_size=4, rank_k=128, rank_v=128, segment_tokens=4096,
    )
    eng_kv.register_promoted_latent_index_weights(1, rec_b, long_prefix_ids=list(vic_b["prefix_tokens"]), short_prefix_ids=[])
    torch.cuda.synchronize()
    kv_comp_s = time.perf_counter() - t_kvc0

    def _kv_gen(ms_list, mx_tok):
        ps = [
            pref_b + rem_b + tok.encode(m[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
            for m in ms_list
        ]
        outs = eng_kv.generate(ps, SamplingParams(temperature=0.0, max_tokens=mx_tok, ignore_eos=False), use_tqdm=False)
        return [o["text"] for o in outs]

    kv_arm = _eval_arm_fn(lambda ms: _kv_gen(ms, 24), lambda ms: _kv_gen(ms, 64))
    kv_arm["compile_seconds"] = round(kv_comp_s, 3)
    kv_arm["compressed_state_mib"] = round(rec_b.total_bytes / (1024**2), 2)
    results_b["6_compressed_kv_softmax_pareto_ref"] = kv_arm
    eng_kv.cpp_fast_engine.core.unpin_archived_blocks(list(vic_b["block_ids"]))
    eng_kv.exit()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "experiment": "Problem B Minimal Falsification: Multi-Block O(1) LoRA Sum Interference vs Ortho-Sum vs Top-1 RAG vs Per-Layer Soft-Routed LoRA",
                "num_blocks_k": 6,
                "single_block_mib": round(one_block_bytes / (1024**2), 2),
                "all_6_blocks_total_mib": round(six_blocks_bytes / (1024**2), 2),
                "distill_6_blocks_seconds": round(lora_compile_s, 2),
                "arms": results_b,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# EXPERIMENT PILLAR 1: Sub-Second Zero-Backprop Closed-Form 1-Pass O(1) LoRA vs Multi-Step Backprop SGD
# =============================================================================


def run_exp_p1_fastcompile(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from tinyvllm.lora.fast_compile_routes import (
        compress_topk_teacher_logits,
        project_prefix_kv_spectral_lora,
        solve_reduced_rank_ridge_lora,
        sparse_topk_kl_loss,
    )

    dev, tok, model, pad_id, chat_ids, batch_gen = _load_hf_8b(model_path)

    # Novel Deterministic Algorithmic Rule Suite (36 unseen test items, 10 demonstration items):
    # Base model has 0% prior knowledge of custom "Vortex-3" symbolic code classification!
    rng = random.Random(20261221)
    demo_rules_doc = (
        "VORTEX-3 SYMBOLIC DISPATCH SPECIFICATION (STRICT RULEBOOK):\n"
        "Given a tuple `[Tag, Value, Mode]`:\n"
        "1. If Mode is `BURST` and Value >= 50 -> output `LANE-ALPHA`.\n"
        "2. If Mode is `BURST` and Value < 50  -> output `LANE-BETA`.\n"
        "3. If Mode is `STEADY` and Tag starts with vowel (`A,E,I,O,U`) -> output `LANE-GAMMA`.\n"
        "4. Otherwise -> output `LANE-DELTA`.\n"
    )

    def _eval_vortex(tag_s: str, val_i: int, mode_s: str) -> str:
        if mode_s == "BURST":
            return "LANE-ALPHA" if val_i >= 50 else "LANE-BETA"
        if tag_s[0].upper() in "AEIOU":
            return "LANE-GAMMA"
        return "LANE-DELTA"

    tags_pool = ["APEX", "ORBIT", "EMBER", "ULTRA", "IRIS", "KRONOS", "TITAN", "ZEPHYR", "NEXUS", "PULSAR"]
    demos, tests = [], []
    for i in range(16):
        tg = tags_pool[i % len(tags_pool)]
        vl = 20 + (i * 19) % 75
        md = "BURST" if i % 2 == 0 else "STEADY"
        ans = _eval_vortex(tg, vl, md)
        demos.append((f"Classify Vortex-3 packet `[{tg}, {vl}, {md}]`. Output ONLY the lane code.", ans))
    for i in range(36):
        tg = tags_pool[(i * 3 + 1) % len(tags_pool)]
        vl = 15 + (i * 23 + 7) % 80
        md = "BURST" if (i % 2 == 1) else "STEADY"
        ans = _eval_vortex(tg, vl, md)
        tests.append((f"Classify Vortex-3 packet `[{tg}, {vl}, {md}]`. Output ONLY the lane code.", ans))

    demo_block = demo_rules_doc + "\nExamples:\n" + "\n".join(f"Q: {q}\nA: {a}" for q, a in demos[:10])
    rank_r = 16

    def _score_vortex(ms_fn) -> tuple[str, float]:
        outs = ms_fn([[{"role": "user", "content": q}] for q, _ in tests])
        ok = sum(1 for o, (_, g) in zip(outs, tests) if g.lower() in o.lower())
        return f"{ok}/{len(tests)}", round(100.0 * ok / len(tests), 2)

    arms_p1 = {}
    h0, a0 = _score_vortex(lambda ms: batch_gen(ms, 18, 12)[0])
    arms_p1["0_bare_base_0s"] = {"compile_seconds": 0.0, "backprop_steps": 0, "hits": h0, "accuracy_pct": a0}

    hf, af = _score_vortex(
        lambda ms: batch_gen([[{"role": "user", "content": demo_block + "\n\n" + m[0]["content"]}] for m in ms], 18, 12)[0]
    )
    arms_p1["5_full_kv_prompt_ceiling"] = {"compile_seconds": 0.0, "backprop_steps": 0, "hits": hf, "accuracy_pct": af}

    # Route 1: Pure 0-Probe Spectral KV->LoRA Projection (`project_prefix_kv_spectral_lora`, 0 backprop!)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pref_ids = torch.tensor([chat_ids([{"role": "user", "content": demo_block}])], device=dev)
    layer_in_hs: dict[int, torch.Tensor] = {}
    hks = []
    for l_i, layer in enumerate(model.model.layers):
        def _mk(idx):
            return lambda _m, args: layer_in_hs.__setitem__(idx, args[0].detach()[0])
        hks.append(layer.input_layernorm.register_forward_hook(lambda _m, _inp, out, idx=l_i: layer_in_hs.__setitem__(idx, out.detach()[0])))
    with torch.no_grad():
        _ = model(input_ids=pref_ids, use_cache=False)
    for h in hks:
        h.remove()

    spec_sd = {}
    for l_i, layer in enumerate(model.model.layers):
        sa = layer.self_attn
        a_m, b_m = project_prefix_kv_spectral_lora(
            layer_in_hs[l_i], sa.q_proj.weight, sa.k_proj.weight, sa.v_proj.weight, sa.o_proj.weight,
            num_q_heads=int(model.config.num_attention_heads), num_kv_heads=int(model.config.num_key_value_heads),
            rank=rank_r, gain=0.25,
        )
        spec_sd[l_i] = (a_m, b_m)
    torch.cuda.synchronize()
    spec_s = time.perf_counter() - t0

    def _eval_with_layer_loras(o_dict: dict, down_dict: dict):
        saved = []
        try:
            for l_i, layer in enumerate(model.model.layers):
                if l_i in o_dict:
                    orig_o = layer.self_attn.o_proj
                    wo = _SimpleLoRALinear(orig_o, rank=rank_r)
                    with torch.no_grad():
                        wo.adapter_a.copy_(o_dict[l_i][0].to(dev))
                        wo.adapter_b.copy_(o_dict[l_i][1].to(dev))
                    saved.append((layer.self_attn, "o_proj", orig_o))
                    layer.self_attn.o_proj = wo
                if l_i in down_dict:
                    orig_d = layer.mlp.down_proj
                    wd = _SimpleLoRALinear(orig_d, rank=rank_r)
                    with torch.no_grad():
                        wd.adapter_a.copy_(down_dict[l_i][0].to(dev))
                        wd.adapter_b.copy_(down_dict[l_i][1].to(dev))
                    saved.append((layer.mlp, "down_proj", orig_d))
                    layer.mlp.down_proj = wd
            return _score_vortex(lambda ms: batch_gen(ms, 18, 12)[0])
        finally:
            for p, at, orig in reversed(saved):
                setattr(p, at, orig)

    hs, as_ = _eval_with_layer_loras(spec_sd, {})
    arms_p1["1_spectral_kv_to_lora_0probe_0backprop"] = {
        "compile_seconds": round(spec_s, 3),
        "backprop_steps": 0,
        "hits": hs,
        "accuracy_pct": as_,
    }

    # Route 2: Layer-Wise Closed-Form 1-Pass Reduced-Rank Ridge O(1) LoRA (`0` backward passes!)
    # Collect in 1 batched forward pass: Teacher (with demo_block) vs Base Student (without demo_block) layer deltas + background anchor!
    torch.cuda.synchronize()
    t_cf0 = time.perf_counter()
    t_seqs, s_seqs, s_ans_spans, t_ans_spans, topk_cache = [], [], [], [], []
    for q_s, a_s in demos:
        tp = chat_ids([{"role": "user", "content": demo_block + "\n\n" + q_s}])
        sp = chat_ids([{"role": "user", "content": q_s}])
        a_ids = tok.encode(a_s, add_special_tokens=False) + [int(tok.eos_token_id[0] if isinstance(tok.eos_token_id, list) else tok.eos_token_id)]
        t_seqs.append(tp + a_ids)
        s_seqs.append(sp + a_ids)
        t_ans_spans.append((len(tp) - 1, len(tp) - 1 + len(a_ids)))
        s_ans_spans.append((len(sp) - 1, len(sp) - 1 + len(a_ids), a_ids))

    bg_prompts = [
        chat_ids([{"role": "user", "content": txt}])
        for txt in [
            "Write a short Python function to reverse a linked list.",
            "What causes the northern lights in Earth's magnetosphere?",
            "Summarize the key differences between TCP and UDP.",
            "Give three tips for baking sourdough bread.",
        ]
    ]

    # Forward Teacher & Student & Background once (no_grad!) to solve closed-form Ridge on o_proj & mlp.down_proj!
    tea_attn_out, tea_mlp_out = {i: [] for i in range(len(model.model.layers))}, {i: [] for i in range(len(model.model.layers))}
    stu_o_in, stu_d_in = {i: [] for i in range(len(model.model.layers))}, {i: [] for i in range(len(model.model.layers))}
    stu_attn_out, stu_mlp_out = {i: [] for i in range(len(model.model.layers))}, {i: [] for i in range(len(model.model.layers))}
    bg_o_in, bg_d_in = {i: [] for i in range(len(model.model.layers))}, {i: [] for i in range(len(model.model.layers))}

    with torch.no_grad():
        for seq_t, (t0_i, t1_i) in zip(t_seqs, t_ans_spans):
            cur_a, cur_m = {}, {}
            hks = []
            for l_i, layer in enumerate(model.model.layers):
                hks.append(layer.self_attn.o_proj.register_forward_hook(lambda _m, _in, out, idx=l_i: cur_a.__setitem__(idx, out[0, t0_i:t1_i].detach())))
                hks.append(layer.mlp.down_proj.register_forward_hook(lambda _m, _in, out, idx=l_i: cur_m.__setitem__(idx, out[0, t0_i:t1_i].detach())))
            tout = model(input_ids=torch.tensor([seq_t], device=dev), use_cache=False)
            for h in hks:
                h.remove()
            idx_k, lp_k = compress_topk_teacher_logits(tout.logits[0, t0_i:t1_i], top_k=64)
            topk_cache.append((idx_k, lp_k))
            for l_i in range(len(model.model.layers)):
                tea_attn_out[l_i].append(cur_a[l_i])
                tea_mlp_out[l_i].append(cur_m[l_i])

        for seq_s, (s0_i, s1_i, _) in zip(s_seqs, s_ans_spans):
            ci_o, co_o, ci_d, co_d = {}, {}, {}, {}
            hks = []
            for l_i, layer in enumerate(model.model.layers):
                def _hk_o(_m, inp, out, idx=l_i):
                    ci_o[idx] = inp[0][0, s0_i:s1_i].detach()
                    co_o[idx] = out[0, s0_i:s1_i].detach()

                def _hk_d(_m, inp, out, idx=l_i):
                    ci_d[idx] = inp[0][0, s0_i:s1_i].detach()
                    co_d[idx] = out[0, s0_i:s1_i].detach()

                hks.append(layer.self_attn.o_proj.register_forward_hook(_hk_o))
                hks.append(layer.mlp.down_proj.register_forward_hook(_hk_d))
            _ = model(input_ids=torch.tensor([seq_s], device=dev), use_cache=False)
            for h in hks:
                h.remove()
            for l_i in range(len(model.model.layers)):
                stu_o_in[l_i].append(ci_o[l_i])
                stu_attn_out[l_i].append(co_o[l_i])
                stu_d_in[l_i].append(ci_d[l_i])
                stu_mlp_out[l_i].append(co_d[l_i])

        for bg_s in bg_prompts:
            bi_o, bi_d = {}, {}
            hks = []
            for l_i, layer in enumerate(model.model.layers):
                hks.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda _m, inp, idx=l_i: bi_o.__setitem__(idx, inp[0][0].detach())))
                hks.append(layer.mlp.down_proj.register_forward_pre_hook(lambda _m, inp, idx=l_i: bi_d.__setitem__(idx, inp[0][0].detach())))
            _ = model(input_ids=torch.tensor([bg_s], device=dev), use_cache=False)
            for h in hks:
                h.remove()
            for l_i in range(len(model.model.layers)):
                bg_o_in[l_i].append(bi_o[l_i])
                bg_d_in[l_i].append(bi_d[l_i])

        ridge_o, ridge_d = {}, {}
        n_lay = len(model.model.layers)
        for l_i in range(n_lay):
            # Damp per-layer residual step by 0.25 so 36-layer cascade doesn't overshoot!
            xo = torch.cat(stu_o_in[l_i], dim=0)
            dyo = torch.cat(tea_attn_out[l_i], dim=0) - torch.cat(stu_attn_out[l_i], dim=0)
            xbo = torch.cat(bg_o_in[l_i], dim=0)
            ridge_o[l_i] = solve_reduced_rank_ridge_lora(xo, dyo, rank=rank_r, ridge_lambda=2.0, x_bg=xbo, bg_weight=2.0, damping=0.22)

            xd = torch.cat(stu_d_in[l_i], dim=0)
            dyd = torch.cat(tea_mlp_out[l_i], dim=0) - torch.cat(stu_mlp_out[l_i], dim=0)
            xbd = torch.cat(bg_d_in[l_i], dim=0)
            ridge_d[l_i] = solve_reduced_rank_ridge_lora(xd, dyd, rank=rank_r, ridge_lambda=2.0, x_bg=xbd, bg_weight=2.0, damping=0.22)

    torch.cuda.synchronize()
    cf_s = time.perf_counter() - t_cf0
    hc, ac = _eval_with_layer_loras(ridge_o, ridge_d)
    arms_p1["2_closed_form_1pass_ridge_lora_0backprop"] = {
        "compile_seconds": round(cf_s, 3),
        "backprop_steps": 0,
        "hits": hc,
        "accuracy_pct": ac,
    }

    # Route 3 & 4: Closed-Form Init + 6 Micro-Steps SGD vs Full 56-Step SGD from Scratch
    def _run_sgd_lora(steps: int, init_from_ridge: bool) -> dict:
        torch.cuda.synchronize()
        ts0 = time.perf_counter()
        saved, pars = [], []
        for l_i, layer in enumerate(model.model.layers):
            for parent, attr in ((layer.self_attn, "q_proj"), (layer.self_attn, "v_proj"), (layer.self_attn, "o_proj"), (layer.mlp, "down_proj")):
                orig = getattr(parent, attr)
                w = _SimpleLoRALinear(orig, rank=rank_r)
                if init_from_ridge and attr == "o_proj":
                    with torch.no_grad():
                        w.adapter_a.copy_(ridge_o[l_i][0])
                        w.adapter_b.copy_(ridge_o[l_i][1])
                elif init_from_ridge and attr == "down_proj":
                    with torch.no_grad():
                        w.adapter_a.copy_(ridge_d[l_i][0])
                        w.adapter_b.copy_(ridge_d[l_i][1])
                saved.append((parent, attr, orig))
                setattr(parent, attr, w)
                pars.extend([w.adapter_a, w.adapter_b])
        try:
            opt = torch.optim.AdamW(pars, lr=(5e-4 if init_from_ridge else 8e-4), weight_decay=0.01)
            for st in range(steps):
                opt.zero_grad(set_to_none=True)
                idxs = [(st * 4 + j) % len(s_seqs) for j in range(4)]
                ml = max(len(s_seqs[i]) for i in idxs)
                inp = torch.full((4, ml), pad_id, dtype=torch.long, device=dev)
                msk = torch.zeros((4, ml), dtype=torch.long, device=dev)
                for r_i, idx in enumerate(idxs):
                    inp[r_i, : len(s_seqs[idx])] = torch.tensor(s_seqs[idx], device=dev)
                    msk[r_i, : len(s_seqs[idx])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False)
                ls = []
                for r_i, idx in enumerate(idxs):
                    s0_i, s1_i, a_ids = s_ans_spans[idx]
                    sl = out.logits[r_i, s0_i:s1_i].float()
                    tk_i, tk_lp = topk_cache[idx]
                    ls.append(sparse_topk_kl_loss(sl, tk_i, tk_lp) + F.cross_entropy(sl, torch.tensor(a_ids, device=dev)))
                torch.stack(ls).mean().backward()
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            torch.cuda.synchronize()
            tot_t = (cf_s if init_from_ridge else 0.35) + (time.perf_counter() - ts0)
            ht, at_ = _score_vortex(lambda ms: batch_gen(ms, 18, 12)[0])
            return {"compile_seconds": round(tot_t, 2), "backprop_steps": steps, "hits": ht, "accuracy_pct": at_}
        finally:
            for p, at, orig in reversed(saved):
                setattr(p, at, orig)

    arms_p1["3_closed_form_init_plus_6step_micro_sgd"] = _run_sgd_lora(6, True)
    arms_p1["4_full_56step_backprop_kl_from_scratch"] = _run_sgd_lora(56, False)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "experiment": "Pillar 1 Minimal Falsification: Zero-Backprop Closed-Form O(1) LoRA vs Micro-SGD vs Full Backprop Distillation",
                "task": "Vortex-3 Unseen Symbolic Dispatch Rules (N=36 test, 10 demos, rank=16 strict O(1) LoRA, 0 prefix KV)",
                "arms": arms_p1,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# EXPERIMENT A: Sparse MoE Qwen3-30B-A3B Strictly <= 30 MB O(1) LoRA + Routing-Drift Decomposition
# =============================================================================


def run_exp_a_moe_30b(
    moe_path: str,
    judge_8b_path: str,
    data_bundle_dir: Path,
    repo_root: Path,
    out_json: Path,
    *,
    shard_idx: int = 0,
    num_shards: int = 1,
    exp129_only_patch: bool = False,
) -> None:
    _setup_imports(repo_root)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from tinyvllm.lora.minimal_falsification_primitives import (
        Dedicated129thMemoryExpertMoE,
        PretrainedExpertSharedBasisTuckerMoE,
    )
    from tinyvllm.lora.moe_quant_and_atomic_blocks import SharedSwiGLUMoEBypass

    tok = AutoTokenizer.from_pretrained(moe_path, trust_remote_code=False, local_files_only=True)
    dev_map = {"model.embed_tokens": 0, "model.norm": 1, "lm_head": 1}
    for l_i in range(48):
        dev_map[f"model.layers.{l_i}"] = 0 if l_i < 24 else 1

    model = AutoModelForCausalLM.from_pretrained(
        moe_path,
        torch_dtype=torch.bfloat16,
        device_map=dev_map,
        max_memory={0: "75GiB", 1: "75GiB"},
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
    inter_sz = int(model.config.moe_intermediate_size)
    n_experts = int(model.config.num_experts)

    def _chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False)
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def _moe_gen(messages_list: list[list[dict]], batch_size: int = 8, max_new_tokens: int = 40) -> list[str]:
        if not messages_list:
            return []
        results: list[str] = []
        model.config.use_cache = True
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [_chat_ids(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=in_dev)
            msk = torch.zeros((bsz, max_p), dtype=torch.long, device=in_dev)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=in_dev)
                msk[r_i, max_p - plen :] = 1
            pos = (msk.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=msk, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1].to(out_dev), dim=-1)
            del out
            cols = [nxt.cpu().tolist()]
            fin = torch.isin(nxt, stop_tensor)
            cur_m = msk
            for _ in range(max_new_tokens - 1):
                if bool(fin.all()):
                    break
                cur_m = torch.cat([cur_m, torch.ones((bsz, 1), dtype=torch.long, device=in_dev)], dim=-1)
                sp = (cur_m.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_o = model(input_ids=nxt.to(in_dev).unsqueeze(-1), attention_mask=cur_m, position_ids=sp, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = st_o.past_key_values
                nxt = torch.argmax(st_o.logits[:, -1].to(out_dev), dim=-1)
                del st_o
                cols.append(nxt.cpu().tolist())
                fin = fin | torch.isin(nxt, stop_tensor)
            del pkv, inp, msk, cur_m
            for r_i in range(bsz):
                t_out = []
                for c in cols:
                    if c[r_i] in stop_set:
                        break
                    t_out.append(c[r_i])
                results.append(tok.decode(t_out, skip_special_tokens=True).strip())
        return results

    bundle = load_verified_public_mem_bundle(data_bundle_dir)
    n_eval = 16
    blind_n = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"][:n_eval]
    ora_n = bundle["sealed_oracles"]["longmemeval_ku78_oracles"][:n_eval]
    my_indices = [i for i in range(n_eval) if (i % num_shards) == shard_idx]
    lme_short = "Based on our personal chat history, answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    def _fmt_sess(sess):
        return "\n".join([f"[Session {sess['session_index']} | Date: {sess['date']}]"] + [f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in sess["turns"]])

    # Generate colloquial zero-overlap rephrasings of the questions in this shard (without seeing answers!) to test Router Gate Overfitting!
    rephrase_prompts = [
        [{"role": "user", "content": f"Rewrite the following personal question into casual everyday spoken slang using synonyms and different phrasing while keeping the exact meaning. Output ONLY the rewritten question:\n{ora_n[li]['question']}"}]
        for li in my_indices
    ]
    colloq_list = _moe_gen(rephrase_prompts, batch_size=4, max_new_tokens=36)
    colloq_map = dict(zip(my_indices, colloq_list))

    # Extract blind self-study questions separately per session (0 oracle access!), then let Full-History Teacher answer all of them consistently!
    ex_ps, ex_meta = [], []
    for li in my_indices:
        hit = blind_n[li]
        for si, sess in enumerate(hit["sessions"]):
            ts = sess["turns"]
            for ti in range(0, len(ts), 2):
                ex_ps.append([{"role": "user", "content": f"Read this dated snippet (Date: {sess['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {ts[ti]['content']}\nAssistant: {ts[ti+1]['content'][:400] if ti+1<len(ts) else ''}"}])
                ex_meta.append((li, si))
    ex_outs = _moe_gen(ex_ps, batch_size=16, max_new_tokens=96)
    qmap: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, et in zip(ex_meta, ex_outs):
        qmap.setdefault(mk, []).extend(parse_self_study_qa_pairs(et))

    anchor_ids = torch.tensor([_chat_ids([{"role": "user", "content": "Explain photosynthesis in one short sentence."}])], device=in_dev)
    with torch.no_grad():
        anc_base_lp = F.log_softmax(model(input_ids=anchor_ids, use_cache=False).logits.to(out_dev).float(), dim=-1).detach()

    preds = {
        "bare_std": [], "full_kv_std": [],
        "bypass_std": [], "bypass_colloq": [],
        "tucker_std": [], "tucker_oracle_route_std": [], "tucker_colloq": [],
        "exp129_std": [], "exp129_colloq": [],
    }
    routing_overlaps_pct: list[float] = []
    exp129_fire_std, exp129_fire_colloq, exp129_fire_offtopic = [], [], []
    bytes_by_arm: dict[str, int] = {}

    for li in my_indices:
        hit, orc, cq = blind_n[li], ora_n[li], colloq_map[li]
        s0_t, s1_t = _fmt_sess(hit["sessions"][0]), _fmt_sess(hit["sessions"][1])
        d0, d1 = hit["sessions"][0]["date"], hit["sessions"][1]["date"]
        doc01 = (
            f"Chronological Chat History (Session 1 on {d0}, Session 2 on {d1}; "
            f"Session 2 overrides outdated counts/states):\n{s0_t}\n\n{s1_t}\n\n"
            f"Answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
        )
        q_std = orc["question"]

        # Bare & Full KV
        if not exp129_only_patch:
            b_o = _moe_gen([[{"role": "user", "content": lme_short + q_std}]], batch_size=1, max_new_tokens=40)[0]
            f_o = _moe_gen([[{"role": "user", "content": doc01 + q_std}]], batch_size=1, max_new_tokens=40)[0]
            preds["bare_std"].append(b_o)
            preds["full_kv_std"].append(f_o)

            # Capture Teacher Top-8 Expert Routing on the final query token across all 48 layers!
            teacher_top8: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            t_hooks = []
            for l_i, layer in enumerate(model.model.layers):
                def _mk_th(idx):
                    def _hk(_m, _in, out):
                        teacher_top8[idx] = (out[2][-1].detach().cpu(), out[1][-1].detach().cpu())
                    return _hk
                t_hooks.append(layer.mlp.gate.register_forward_hook(_mk_th(l_i)))
            with torch.no_grad():
                full_q_ids = torch.tensor([_chat_ids([{"role": "user", "content": doc01 + q_std}])], device=in_dev)
                _ = model(input_ids=full_q_ids, use_cache=False)
            for h in t_hooks:
                h.remove()
        else:
            teacher_top8 = {}

        # Build blind self-study distillation pool: Session 0 + Session 1 blind questions answered consistently by Full-History Teacher!
        q0_list = [q for q, _ in qmap.get((li, 0), [])[:7]]
        q1_list = [q for q, _ in qmap.get((li, 1), [])[:9]]
        cand_qs = q1_list + q0_list
        if not cand_qs:
            cand_qs = [f"What happened in my latest update on {d1}?"]
        teacher_raw_outs = _moe_gen([[{"role": "user", "content": doc01 + pq}] for pq in cand_qs], batch_size=8, max_new_tokens=40)

        pool = []
        with torch.no_grad():
            for pq, tro in zip(cand_qs, teacher_raw_outs):
                clean_a = extract_final_short_answer(tro).strip()
                if not clean_a:
                    continue
                f_ans = f"FINAL_ANSWER: {clean_a}"
                t_p = _chat_ids([{"role": "user", "content": doc01 + pq}])
                s_p = _chat_ids([{"role": "user", "content": lme_short + pq}])
                a_ids = tok.encode(f_ans, add_special_tokens=False) + [primary_eos]
                if len(a_ids) > 48:
                    continue
                tf = torch.tensor([t_p + a_ids], device=in_dev)
                tout = model(input_ids=tf, use_cache=False)
                t_lg = tout.logits[0, len(t_p) - 1 : len(t_p) - 1 + len(a_ids)].detach().to(torch.bfloat16).cpu()
                pool.append({"s_full": s_p + a_ids, "s_plen": len(s_p), "alen": len(a_ids), "t_lg": t_lg, "a_ids": a_ids})
        if not pool:
            f_ans = f"FINAL_ANSWER: {d1}"
            a_ids = tok.encode(f_ans, add_special_tokens=False) + [primary_eos]
            t_p = _chat_ids([{"role": "user", "content": doc01 + "What date was Session 2?"}])
            s_p = _chat_ids([{"role": "user", "content": lme_short + "What date was Session 2?"}])
            with torch.no_grad():
                tout = model(input_ids=torch.tensor([t_p + a_ids], device=in_dev), use_cache=False)
                t_lg = tout.logits[0, len(t_p) - 1 : len(t_p) - 1 + len(a_ids)].detach().to(torch.bfloat16).cpu()
            pool.append({"s_full": s_p + a_ids, "s_plen": len(s_p), "alen": len(a_ids), "t_lg": t_lg, "a_ids": a_ids})

        def _train_and_eval_arm(arm_kind: str):
            torch.manual_seed(900 + li)
            torch.cuda.manual_seed_all(900 + li)
            orig_a, orig_m, pars = [], [], []
            r_attn = 8
            try:
                for l_i, layer in enumerate(model.model.layers):
                    for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                        orig_l = getattr(layer.self_attn, nm)
                        wl = _SimpleLoRALinear(orig_l, rank=r_attn)
                        orig_a.append((layer.self_attn, nm, orig_l))
                        setattr(layer.self_attn, nm, wl)
                        pars.extend([wl.adapter_a, wl.adapter_b])

                    om = layer.mlp
                    if arm_kind == "bypass":
                        bm = SharedSwiGLUMoEBypass(om, hidden_size=hidden_sz, rank=24)
                        pars.extend([bm.w_gate, bm.w_up, bm.w_down])
                    elif arm_kind == "tucker":
                        bm = PretrainedExpertSharedBasisTuckerMoE(om, hidden_size=hidden_sz, intermediate_size=inter_sz, num_experts=n_experts, rank=24)
                        pars.extend([bm.basis_v, bm.expert_cores, bm.basis_u])
                    else:
                        bm = Dedicated129thMemoryExpertMoE(om, hidden_size=hidden_sz, mem_inter_size=28, init_gate_bias=0.50)
                        pars.extend(bm.trainable_adapter_parameters())
                    orig_m.append((layer, om, bm))
                    layer.mlp = bm

                if arm_kind not in bytes_by_arm:
                    bytes_by_arm[arm_kind] = sum(p.numel() * 2 for p in pars)

                model.config.use_cache = False
                base_lr = 1.4e-3 if arm_kind == "tucker" else 8.5e-4
                n_steps = 56
                opt = torch.optim.AdamW(pars, lr=base_lr, weight_decay=0.01)
                bsz = min(4, len(pool))
                for st in range(n_steps):
                    cur_lr = base_lr * (1.0 - 0.80 * (st / float(max(n_steps - 1, 1))))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    opt.zero_grad(set_to_none=True)
                    batch = [pool[(st * bsz + j) % len(pool)] for j in range(bsz)]
                    ml = max(len(x["s_full"]) for x in batch)
                    inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=in_dev)
                    msk = torch.zeros((bsz, ml), dtype=torch.long, device=in_dev)
                    for i, x in enumerate(batch):
                        inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], device=in_dev)
                        msk[i, : len(x["s_full"])] = 1
                    out = model(input_ids=inp, attention_mask=msk, use_cache=False)
                    ls = []
                    for i, x in enumerate(batch):
                        sl = out.logits[i, x["s_plen"] - 1 : x["s_plen"] - 1 + x["alen"]].to(out_dev).float()
                        tl = x["t_lg"].to(out_dev).float()
                        kl = F.kl_div(F.log_softmax(sl, dim=-1), F.log_softmax(tl, dim=-1), log_target=True, reduction="batchmean")
                        ce = F.cross_entropy(sl, torch.tensor(x["a_ids"], device=out_dev))
                        ls.append(kl + ce)
                    loss = torch.stack(ls).mean()
                    if arm_kind == "exp129" and st % 2 == 1:
                        cur_lp = F.log_softmax(model(input_ids=anchor_ids, use_cache=False).logits.to(out_dev).float(), dim=-1)
                        loss = loss + 0.8 * F.kl_div(cur_lp, anc_base_lp, log_target=True, reduction="batchmean")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(pars, 1.0)
                    opt.step()

                # Evaluate Standard & Colloquial Zero-Overlap Probes!
                if arm_kind == "tucker":
                    for _, _, bm in orig_m:
                        bm.record_last_token_routing = True
                    with torch.no_grad():
                        s_q_ids = torch.tensor([_chat_ids([{"role": "user", "content": lme_short + q_std}])], device=in_dev)
                        _ = model(input_ids=s_q_ids, use_cache=False)
                    ov_list = []
                    for l_i, (_, _, bm) in enumerate(orig_m):
                        s_set = set(bm.last_selected_experts.tolist())
                        t_set = set(teacher_top8[l_i][0].tolist())
                        ov_list.append(100.0 * len(s_set & t_set) / 8.0)
                        bm.record_last_token_routing = False
                    routing_overlaps_pct.append(statistics.mean(ov_list))

                o_std = _moe_gen([[{"role": "user", "content": lme_short + q_std}]], batch_size=1, max_new_tokens=40)[0]
                if arm_kind == "exp129":
                    with torch.no_grad():
                        _ = model(input_ids=torch.tensor([_chat_ids([{"role": "user", "content": lme_short + q_std}])], device=in_dev), use_cache=False)
                        exp129_fire_std.append(statistics.mean(bm.last_mem_fire_rate for _, _, bm in orig_m))
                        _ = model(input_ids=torch.tensor([_chat_ids([{"role": "user", "content": lme_short + cq}])], device=in_dev), use_cache=False)
                        exp129_fire_colloq.append(statistics.mean(bm.last_mem_fire_rate for _, _, bm in orig_m))
                        _ = model(input_ids=anchor_ids, use_cache=False)
                        exp129_fire_offtopic.append(statistics.mean(bm.last_mem_fire_rate for _, _, bm in orig_m))

                o_col = _moe_gen([[{"role": "user", "content": lme_short + cq}]], batch_size=1, max_new_tokens=40)[0]
                preds[f"{arm_kind}_std"].append(o_std)
                preds[f"{arm_kind}_colloq"].append(o_col)

                if arm_kind == "tucker":
                    # Diagnostic Oracle-Router Control on prefill query token!
                    for l_i, (_, _, bm) in enumerate(orig_m):
                        bm.forced_last_token_experts, bm.forced_last_token_weights = teacher_top8[l_i]
                    p_ids = _chat_ids([{"role": "user", "content": lme_short + q_std}])
                    inp_o = torch.tensor([p_ids], device=in_dev)
                    with torch.no_grad():
                        out_o = model(input_ids=inp_o, use_cache=True, logits_to_keep=1, return_dict=True)
                        for _, _, bm in orig_m:
                            bm.forced_last_token_experts = None
                            bm.forced_last_token_weights = None
                        pkv_o = out_o.past_key_values
                        nxt_o = torch.argmax(out_o.logits[:, -1].to(out_dev), dim=-1)
                        toks_orc = []
                        for _ in range(39):
                            tid = int(nxt_o.item())
                            if tid in stop_set:
                                break
                            toks_orc.append(tid)
                            st_o = model(input_ids=nxt_o.to(in_dev).unsqueeze(-1), past_key_values=pkv_o, use_cache=True, return_dict=True)
                            pkv_o = st_o.past_key_values
                            nxt_o = torch.argmax(st_o.logits[:, -1].to(out_dev), dim=-1)
                        preds["tucker_oracle_route_std"].append(tok.decode(toks_orc, skip_special_tokens=True).strip())
            finally:
                for layer, om, _ in reversed(orig_m):
                    layer.mlp = om
                for p, nm, ol in reversed(orig_a):
                    setattr(p, nm, ol)

        if not exp129_only_patch:
            _train_and_eval_arm("bypass")
            _train_and_eval_arm("tucker")
        _train_and_eval_arm("exp129")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    if num_shards > 1:
        if exp129_only_patch and out_json.exists():
            shard_payload = json.loads(out_json.read_text("utf-8"))
            shard_payload["bytes_by_arm"]["exp129"] = bytes_by_arm["exp129"]
            shard_payload["exp129_fire_std"] = exp129_fire_std
            shard_payload["exp129_fire_colloq"] = exp129_fire_colloq
            shard_payload["exp129_fire_offtopic"] = exp129_fire_offtopic
            shard_payload["preds"]["exp129_std"] = preds["exp129_std"]
            shard_payload["preds"]["exp129_colloq"] = preds["exp129_colloq"]
        else:
            shard_payload = {
                "shard_idx": shard_idx,
                "num_shards": num_shards,
                "indices": my_indices,
                "bytes_by_arm": bytes_by_arm,
                "routing_overlaps_pct": routing_overlaps_pct,
                "exp129_fire_std": exp129_fire_std,
                "exp129_fire_colloq": exp129_fire_colloq,
                "exp129_fire_offtopic": exp129_fire_offtopic,
                "preds": preds,
            }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(shard_payload, indent=2) + "\n", "utf-8")
        return

    _judge_and_save_moe_summary(judge_8b_path, ora_n, n_eval, bytes_by_arm, routing_overlaps_pct, exp129_fire_std, exp129_fire_colloq, exp129_fire_offtopic, preds, out_json)


def _judge_and_save_moe_summary(
    judge_8b_path: str,
    ora_n: list[dict],
    n_eval: int,
    bytes_by_arm: dict[str, int],
    routing_overlaps_pct: list[float],
    exp129_fire_std: list[float],
    exp129_fire_colloq: list[float],
    exp129_fire_offtopic: list[float],
    preds: dict[str, list[str]],
    out_json: Path,
) -> None:
    from experiments.hierarchical_cache_bench.public_mem_contracts import extract_final_short_answer

    _, _, j_mod, _, _, j_gen = _load_hf_8b(judge_8b_path)

    def _judge(cands: list[str]) -> dict:
        ms = [
            [{"role": "user", "content": f"Judge whether Candidate Answer is factually equivalent to Gold Answer.\nQuestion: {o['question']}\nGold Answer: {o['latest_answer']}\nCandidate Answer: {extract_final_short_answer(c)}\nOutput ONLY `VERDICT: YES` or `VERDICT: NO`."}]
            for o, c in zip(ora_n, cands)
        ]
        outs, _ = j_gen(ms, 16, 16)
        ok = sum(1 for x in outs if "VERDICT: YES" in x.upper())
        return {"hits": f"{ok}/{n_eval}", "accuracy_pct": round(100.0 * ok / n_eval, 2)}

    del_j_ref = j_mod
    summary_a = {
        "experiment": "Problem A Minimal Falsification: Qwen3-30B-A3B (6,144 Frozen Experts) Strict <= 30 MB O(1) LoRA & Routing-Drift Audit",
        "num_histories_evaluated": n_eval,
        "per_user_adapter_mib": {k: round(v / (1024**2), 2) for k, v in bytes_by_arm.items()},
        "routing_drift_diagnostics": {
            "mean_top8_expert_overlap_teacher_vs_zero_kv_student_pct": round(statistics.mean(routing_overlaps_pct), 2),
            "mean_top8_expert_drift_pct": round(100.0 - statistics.mean(routing_overlaps_pct), 2),
            "exp129_fire_rate_standard_query_pct": round(100.0 * statistics.mean(exp129_fire_std), 2),
            "exp129_fire_rate_colloquial_paraphrase_pct": round(100.0 * statistics.mean(exp129_fire_colloq), 2),
            "exp129_fire_rate_offtopic_anchor_pct": round(100.0 * statistics.mean(exp129_fire_offtopic), 2),
        },
        "arms": {
            "0_bare_moe_30b": _judge(preds["bare_std"]),
            "1_full_kv_ceiling_moe_30b": _judge(preds["full_kv_std"]),
            "2_cold_shared_swiglu_bypass_std": _judge(preds["bypass_std"]),
            "2b_cold_shared_swiglu_bypass_colloquial": _judge(preds["bypass_colloq"]),
            "3_route_a1_pretrained_expert_tucker_std": _judge(preds["tucker_std"]),
            "3b_route_a1_tucker_oracle_teacher_routing_std": _judge(preds["tucker_oracle_route_std"]),
            "3c_route_a1_pretrained_expert_tucker_colloquial": _judge(preds["tucker_colloq"]),
            "4_route_a2_129th_memory_expert_kl_gated_std": _judge(preds["exp129_std"]),
            "4b_route_a2_129th_memory_expert_colloquial": _judge(preds["exp129_colloq"]),
        },
    }
    del del_j_ref
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary_a, indent=2) + "\n", "utf-8")


def merge_exp_a_moe_shards(
    judge_8b_path: str,
    data_bundle_dir: Path,
    repo_root: Path,
    shard_glob: str,
    out_json: Path,
) -> None:
    _setup_imports(repo_root)
    from experiments.hierarchical_cache_bench.public_mem_contracts import load_verified_public_mem_bundle

    shard_files = sorted(Path(p) for p in glob.glob(shard_glob))
    if not shard_files:
        raise FileNotFoundError(f"No shard files matched {shard_glob}")
    shards = [json.loads(p.read_text("utf-8")) for p in shard_files]
    n_eval = sum(len(s["indices"]) for s in shards)
    bundle = load_verified_public_mem_bundle(data_bundle_dir)
    ora_n = bundle["sealed_oracles"]["longmemeval_ku78_oracles"][:n_eval]

    keys_pred = list(shards[0]["preds"].keys())
    merged_preds: dict[str, list[str]] = {k: [""] * n_eval for k in keys_pred}
    routing_overlaps_pct = [0.0] * n_eval
    exp129_fire_std = [0.0] * n_eval
    exp129_fire_colloq = [0.0] * n_eval
    exp129_fire_offtopic = [0.0] * n_eval
    bytes_by_arm = shards[0]["bytes_by_arm"]

    for s in shards:
        for pos, gi in enumerate(s["indices"]):
            for k in keys_pred:
                merged_preds[k][gi] = s["preds"][k][pos]
            routing_overlaps_pct[gi] = s["routing_overlaps_pct"][pos]
            exp129_fire_std[gi] = s["exp129_fire_std"][pos]
            exp129_fire_colloq[gi] = s["exp129_fire_colloq"][pos]
            exp129_fire_offtopic[gi] = s["exp129_fire_offtopic"][pos]

    _judge_and_save_moe_summary(
        judge_8b_path,
        ora_n,
        n_eval,
        bytes_by_arm,
        routing_overlaps_pct,
        exp129_fire_std,
        exp129_fire_colloq,
        exp129_fire_offtopic,
        merged_preds,
        out_json,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-Pillar Minimal Falsification Study (A: 30B-MoE, B: Multi-Block Soft-Routed LoRA, C: Global RVQ Codebook, P1: Closed-Form Fast-Compile)")
    parser.add_argument("--experiment", required=True, choices=["exp_a_moe", "exp_a_moe_merge", "exp_b_multiblock", "exp_c_rvq", "exp_p1_fastcompile"])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--moe-path", default="")
    parser.add_argument("--data-bundle-dir", default="")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--exp129-only-patch", action="store_true")
    parser.add_argument("--shard-glob", default="")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_p = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)

    if args.experiment == "exp_c_rvq":
        run_exp_c_global_rvq(args.model_path, repo_p, out_p)
    elif args.experiment == "exp_b_multiblock":
        run_exp_b_multiblock(args.model_path, repo_p, out_p)
    elif args.experiment == "exp_p1_fastcompile":
        run_exp_p1_fastcompile(args.model_path, repo_p, out_p)
    elif args.experiment == "exp_a_moe":
        run_exp_a_moe_30b(
            args.moe_path,
            args.model_path,
            Path(args.data_bundle_dir),
            repo_p,
            out_p,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            exp129_only_patch=args.exp129_only_patch,
        )
    elif args.experiment == "exp_a_moe_merge":
        merge_exp_a_moe_shards(args.model_path, Path(args.data_bundle_dir), repo_p, args.shard_glob, out_p)


if __name__ == "__main__":
    main()
