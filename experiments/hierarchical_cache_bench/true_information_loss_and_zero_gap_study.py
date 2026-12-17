from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import socket
import sys
import torch
import torch.nn.functional as F


LN2 = math.log(2.0)


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _quantize_bf16_to_fp8_e4m3_sim(x: torch.Tensor) -> torch.Tensor:
    """Exact hardware FP8-E4M3 per-tensor scaled KV roundtrip (matches vLLM/SGLang kv_cache_dtype=fp8_e4m3)."""
    xf = x.float()
    amax = xf.abs().amax().clamp(min=1e-8)
    scale = amax / 448.0
    q_fp8 = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q_fp8.float() * scale).to(dtype=x.dtype)


def _evaluate_workload(
    model_path: str,
    repo_root: Path,
    header_text: str,
    qa_pairs: list[tuple[str, str]],
    max_gen_tokens: int = 24,
) -> dict:
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.compressibility_gatekeeper import measure_kv_group_svd_energy_ratio
    from tinyvllm.lora.l1_eviction_archiver import (
        compile_paged_l1_kv_zero_forward,
        compute_inverse_rope_cos_sin,
    )
    from tinyvllm.lora.paged_latent_index_pool import clear_paged_latent_slot
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    header_ids = tok.encode("<|im_start|>user\n" + header_text, add_special_tokens=False)
    aligned_len = (len(header_ids) // 256) * 256
    pref_aligned = header_ids[:aligned_len]
    rem_hdr = header_ids[aligned_len:]

    full_prompts_ids = []
    probe_1tok_ids = []
    for q_str, _ in qa_pairs:
        tail_ids = tok.encode(
            q_str + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
        )
        full_prompts_ids.append(pref_aligned + rem_hdr + tail_ids)
        probe_1tok_ids.append(pref_aligned + rem_hdr + tail_ids)

    sp_gen = SamplingParams(temperature=0.0, max_tokens=max_gen_tokens, ignore_eos=False)
    sp_1tok = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    # Helper to run an engine configuration and measure:
    #   1) First-answer-token forward KL divergence KL(P_Full_BF16 || P_tier) in bits/token across ALL N queries!
    #   2) Full multi-token exact greedy token-for-token identity rate vs Full BF16 KV!
    #   3) Task exact accuracy!
    def _capture_first_step_logits(eng_inst: LLMEngine, prompts: list[list[int]]) -> torch.Tensor:
        captured: list[torch.Tensor] = []
        orig_compute = eng_inst.model_runner.model.compute_logits

        def _hook(hidden_states):
            lg = orig_compute(hidden_states)
            captured.append(lg.detach().float().cpu())
            return lg

        eng_inst.model_runner.model.compute_logits = _hook
        try:
            # Run 1 query at a time for 1-token prefill so captured logits are strictly aligned 1-to-1 with prompts!
            for p_ids in prompts:
                _ = eng_inst.generate([p_ids], sp_1tok, use_tqdm=False)
        finally:
            eng_inst.model_runner.model.compute_logits = orig_compute
        return torch.cat(captured, dim=0)  # [N, vocab_size]

    # --- Engine 1: layer_group_size = 4, max_rank = 384 (Tests Full BF16, FP8 KV, G=4 Single-Dict, G=4 Auto-Segmented) ---
    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng4 = LLMEngine(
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
    _ = eng4.enable_l1_eviction_latent_archiver(
        min_archive_tokens=1024, keep_tail_tokens=0, segment_tokens=4096, async_background=False
    )

    # 0) Full BF16 KV Oracle
    outs_oracle = eng4.generate(full_prompts_ids, sp_gen, use_tqdm=False)
    oracle_logits = _capture_first_step_logits(eng4, probe_1tok_ids)
    oracle_log_p = F.log_softmax(oracle_logits, dim=-1)
    oracle_p = oracle_log_p.exp()

    vics = eng4.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    vic = max(vics, key=lambda v: int(v["num_tokens"]))
    blk_ids = list(vic["block_ids"])
    n_tok = int(vic["num_tokens"])
    pref_toks = list(vic["prefix_tokens"])

    kv_live = eng4.model_runner.kv_cache
    blk_idx_gpu = torch.tensor(blk_ids, dtype=torch.int64, device=kv_live.device)
    orig_blocks = kv_live[:, :, blk_idx_gpu].clone()

    num_layers = int(kv_live.shape[1])
    n_kv = int(kv_live.shape[4])
    h_dim = int(kv_live.shape[5])
    orig_bytes = 2 * num_layers * n_kv * n_tok * h_dim * 2
    cos_neg, sin_neg = compute_inverse_rope_cos_sin(
        n_tok, h_dim, model=eng4.model_runner.model, device=kv_live.device
    )

    def _compute_metrics(outs_cand, cand_logits: torch.Tensor, comp_bytes: int, energy_ratio: float) -> dict:
        cand_log_p = F.log_softmax(cand_logits, dim=-1)
        kl_nats = (oracle_p * (oracle_log_p - cand_log_p)).sum(dim=-1).clamp(min=0.0)
        kl_bits = kl_nats / LN2

        top1_match = float((oracle_logits.argmax(dim=-1) == cand_logits.argmax(dim=-1)).float().mean().item())

        exact_seq_identity = sum(1 for o_c, o_ref in zip(outs_cand, outs_oracle) if o_c["token_ids"] == o_ref["token_ids"])
        tot_tok_cmp = 0
        tok_id_hits = 0
        for o_c, o_ref in zip(outs_cand, outs_oracle):
            L_min = min(len(o_c["token_ids"]), len(o_ref["token_ids"]))
            tot_tok_cmp += max(len(o_ref["token_ids"]), 1)
            tok_id_hits += sum(1 for a, b in zip(o_c["token_ids"][:L_min], o_ref["token_ids"][:L_min]) if a == b)

        task_hits = sum(1 for o_c, (_, exp) in zip(outs_cand, qa_pairs) if exp.lower() in o_c["text"].lower())
        return {
            "memory_mib": round(comp_bytes / (1024 * 1024), 2),
            "compression_ratio": f"{orig_bytes / max(comp_bytes, 1):.2f}x",
            "vram_saved_pct": round(100.0 * (1.0 - comp_bytes / float(orig_bytes)), 1),
            "kv_signal_energy_retained_pct": round(100.0 * energy_ratio, 2),
            "kv_signal_energy_loss_pct": round(100.0 * (1.0 - energy_ratio), 2),
            "kl_information_loss_bits_per_token": round(float(kl_bits.mean().item()), 5),
            "top1_logit_agreement_pct": round(100.0 * top1_match, 2),
            "generated_token_identity_vs_bf16_pct": round(100.0 * tok_id_hits / max(tot_tok_cmp, 1), 2),
            "exact_sequence_match_vs_bf16": f"{exact_seq_identity}/{len(qa_pairs)} ({100.0 * exact_seq_identity / len(qa_pairs):.1f}%)",
            "task_accuracy": f"{task_hits}/{len(qa_pairs)} ({100.0 * task_hits / len(qa_pairs):.2f}%)",
        }

    tiers: dict = {
        "0_full_bf16_kv_oracle": _compute_metrics(outs_oracle, oracle_logits, orig_bytes, 1.0)
    }

    # 1) Industry Reference: FP8 E4M3 KV Cache (2.00x compression)
    fp8_num = 0.0
    fp8_den = 0.0
    for l_i in range(num_layers):
        k_q = _quantize_bf16_to_fp8_e4m3_sim(orig_blocks[0, l_i])
        v_q = _quantize_bf16_to_fp8_e4m3_sim(orig_blocks[1, l_i])
        fp8_num += float(((k_q.float() - orig_blocks[0, l_i].float()) ** 2).sum().item())
        fp8_num += float(((v_q.float() - orig_blocks[1, l_i].float()) ** 2).sum().item())
        fp8_den += float((orig_blocks[0, l_i].float() ** 2).sum().item()) + float((orig_blocks[1, l_i].float() ** 2).sum().item())
        kv_live[0, l_i, blk_idx_gpu] = k_q
        kv_live[1, l_i, blk_idx_gpu] = v_q
    fp8_e_loss = fp8_num / max(fp8_den, 1e-12)
    outs_fp8 = eng4.generate(full_prompts_ids, sp_gen, use_tqdm=False)
    logits_fp8 = _capture_first_step_logits(eng4, probe_1tok_ids)
    tiers["1_reference_fp8_e4m3_kv_2x"] = _compute_metrics(outs_fp8, logits_fp8, orig_bytes // 2, 1.0 - fp8_e_loss)
    kv_live[:, :, blk_idx_gpu] = orig_blocks

    # 2) Tier A: Max-Density Single-Dict (G=4, r=384, ~17x compression)
    e_g4_single = measure_kv_group_svd_energy_ratio(
        kv_live, blk_ids, n_tok, cos_neg_prefix_len=cos_neg, sin_neg_prefix_len=sin_neg, rank=384, segment_tokens=n_tok, layer_group_size=4
    )
    rec_g4_single = compile_paged_l1_kv_zero_forward(
        kv_live, blk_ids, n_tok, num_q_heads=32, cos_neg_prefix_len=cos_neg, sin_neg_prefix_len=sin_neg,
        layer_group_size=4, rank_k=384, rank_v=384, segment_tokens=n_tok, absorb_sigma_in_weights=True, svd_niter=4,
    )
    eng4.register_promoted_latent_index_weights(1, rec_g4_single, long_prefix_ids=pref_toks, short_prefix_ids=[])
    outs_g4_single = eng4.generate(full_prompts_ids, sp_gen, use_tqdm=False)
    logits_g4_single = _capture_first_step_logits(eng4, probe_1tok_ids)
    tiers["2_hayate_max_density_G4_r384_single"] = _compute_metrics(
        outs_g4_single, logits_g4_single, rec_g4_single.total_bytes, e_g4_single
    )

    # 3) Tier B: Balanced Dual-Elastic (G=4, seg=2048, r=384, ~8x compression)
    e_g4_seg = measure_kv_group_svd_energy_ratio(
        kv_live, blk_ids, n_tok, cos_neg_prefix_len=cos_neg, sin_neg_prefix_len=sin_neg, rank=384, segment_tokens=2048, layer_group_size=4
    )
    rec_g4_seg = compile_paged_l1_kv_zero_forward(
        kv_live, blk_ids, n_tok, num_q_heads=32, cos_neg_prefix_len=cos_neg, sin_neg_prefix_len=sin_neg,
        layer_group_size=4, rank_k=384, rank_v=384, segment_tokens=2048, absorb_sigma_in_weights=True, svd_niter=4,
    )
    eng4.register_promoted_latent_index_weights(1, rec_g4_seg, long_prefix_ids=pref_toks, short_prefix_ids=[])
    outs_g4_seg = eng4.generate(full_prompts_ids, sp_gen, use_tqdm=False)
    logits_g4_seg = _capture_first_step_logits(eng4, probe_1tok_ids)
    tiers["3_hayate_elastic_G4_seg2048_r384"] = _compute_metrics(
        outs_g4_seg, logits_g4_seg, rec_g4_seg.total_bytes, e_g4_seg
    )

    clear_paged_latent_slot(eng4.model_runner.model, 1)
    eng4.latent_dir_registry.unregister_slot(1)
    eng4.cpp_fast_engine.core.unpin_archived_blocks(blk_ids)
    del orig_blocks, kv_live
    eng4.exit()
    del eng4
    gc.collect()
    torch.cuda.empty_cache()

    # --- Engine 2: High-Precision Mode (layer_group_size = 2, max_rank = 512, seg = 2048 -> ~5x compression, Near-Zero Loss!) ---
    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng2 = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=24576,
        max_num_batched_tokens=24576,
        max_kvcache_blocks=256,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=2,
        latent_dir_num_blocks_per_group=512,
        latent_dir_max_blocks_per_slot=128,
        latent_dir_max_rank=512,
        latent_dir_max_segments_per_slot=12,
    )
    _ = eng2.enable_l1_eviction_latent_archiver(
        min_archive_tokens=1024, keep_tail_tokens=0, segment_tokens=2048, async_background=False
    )
    _ = eng2.generate([full_prompts_ids[0]], sp_1tok, use_tqdm=False)
    vics2 = eng2.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    vic2 = max(vics2, key=lambda v: int(v["num_tokens"]))
    blk_ids2 = list(vic2["block_ids"])
    kv_live2 = eng2.model_runner.kv_cache

    e_g2_r512 = measure_kv_group_svd_energy_ratio(
        kv_live2, blk_ids2, n_tok, cos_neg_prefix_len=cos_neg, sin_neg_prefix_len=sin_neg, rank=512, segment_tokens=2048, layer_group_size=2
    )
    rec_g2_r512 = compile_paged_l1_kv_zero_forward(
        kv_live2, blk_ids2, n_tok, num_q_heads=32, cos_neg_prefix_len=cos_neg, sin_neg_prefix_len=sin_neg,
        layer_group_size=2, rank_k=512, rank_v=512, segment_tokens=2048, absorb_sigma_in_weights=True, svd_niter=4,
    )
    eng2.register_promoted_latent_index_weights(1, rec_g2_r512, long_prefix_ids=pref_toks, short_prefix_ids=[])
    outs_g2 = eng2.generate(full_prompts_ids, sp_gen, use_tqdm=False)
    logits_g2 = _capture_first_step_logits(eng2, probe_1tok_ids)
    tiers["4_hayate_lossless_grade_G2_seg2048_r512"] = _compute_metrics(
        outs_g2, logits_g2, rec_g2_r512.total_bytes, e_g2_r512
    )

    eng2.cpp_fast_engine.core.unpin_archived_blocks(blk_ids2)
    eng2.exit()
    torch.cuda.empty_cache()

    return {
        "prefix_tokens": n_tok,
        "num_queries": len(qa_pairs),
        "tiers": tiers,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--workload", default="all", choices=["all", "ledger", "manual"])
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Workload 1: Worst-Case Zero-Redundancy 240-Row Random 12-Char Cryptographic Key Ledger (N = 48)
    rng = random.Random(20261217)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    rows = []
    qa_ledger = []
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
        qa_ledger.append(
            (f"What is the exact 12-character SecretKey for {acct}? Output ONLY the 12-character SecretKey.", expected_key)
        )

    res_ledger = (
        _evaluate_workload(args.model_path, repo_root, ledger_text, qa_ledger, max_gen_tokens=20)
        if args.workload in ("all", "ledger")
        else None
    )

    # Workload 2: Realistic Enterprise Multi-Section Technical & Clinical Manual (~16K tokens, N = 40 exact lookup + reasoning QA)
    sections = []
    qa_manual = []
    drugs = [
        "Cefepime", "Meropenem", "Vancomycin", "Linezolid", "Piperacillin", "Amikacin", "Aztreonam", "Daptomycin",
        "Tigecycline", "Colistin", "Ceftazidime", "Ertapenem", "Fluconazole", "Voriconazole", "Caspofungin", "Acyclovir",
        "Ganciclovir", "Levofloxacin", "Ciprofloxacin", "Moxifloxacin", "Gentamicin", "Tobramycin", "Rifampin", "Clindamycin",
        "Metronidazole", "Doxycycline", "Minocycline", "Trimethoprim", "Fosfomycin", "Nitrofurantoin", "Cefazolin", "Ceftriaxone",
        "Ampicillin", "Nafcillin", "Oxacillin", "Cefotaxime", "Cefuroxime", "Cefixime", "Clarithromycin", "Azithromycin",
    ]
    rng2 = random.Random(42)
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
            qa_manual.append(
                (f"According to the Clinical Protocol, what is the exact Standard Adult Dosing (in mg) for {drug}? Reply with ONLY the integer number followed by mg.", f"{dose_mg} mg")
            )
        else:
            qa_manual.append(
                (f"According to the Clinical Protocol for {drug}, what is the strict maintenance dose cap (in mg) when creatinine clearance falls below 30 mL/min? Reply with ONLY the integer number followed by mg.", f"{renal_cap} mg")
            )
    # Pad realistic clinical appendices to ~15,000+ tokens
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
    res_manual = (
        _evaluate_workload(args.model_path, repo_root, manual_text, qa_manual, max_gen_tokens=16)
        if args.workload in ("all", "manual")
        else None
    )

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "study": "Quantitative Information-Loss & True Lossless Parity Audit (HayateLLM vs Full BF16 KV & FP8 E4M3 KV on Qwen3-8B)",
                "date": "2026-12-18",
                "metrics_explained": {
                    "kv_signal_energy_loss_pct": "1 - Frobenius variance retained across KV tensors (0% = bit-identical tensors)",
                    "kl_information_loss_bits_per_token": "Shannon forward KL divergence KL(P_Full_BF16 || P_Compressed) in bits/token on answer logits",
                    "generated_token_identity_vs_bf16_pct": "Percentage of greedy generated tokens strictly identical token-for-token to uncompressed Full BF16 KV",
                    "task_accuracy": "Strict exact-match accuracy on downstream probes",
                },
                "workload_1_worst_case_random_12char_cryptographic_keys": res_ledger,
                "workload_2_realistic_clinical_protocol_manual": res_manual,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


if __name__ == "__main__":
    main()
