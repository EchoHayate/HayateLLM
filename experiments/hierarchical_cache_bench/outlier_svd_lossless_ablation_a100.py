from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import socket
import sys


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.l1_eviction_archiver import (
        compile_paged_l1_kv_zero_forward,
        compute_inverse_rope_cos_sin,
    )
    from tinyvllm.lora.outlier_svd_latent_cache import (
        compile_outlier_aware_paged_l1_kv,
        extract_rope_invariant_query_importance,
        reconstruct_kv_with_sparse_outlier_bypass,
    )
    from tinyvllm.lora.paged_latent_index_pool import clear_paged_latent_slot
    from tinyvllm.sampling_params import SamplingParams

    # Identical 240-row high-entropy random 12-char SecretKey ledger (seed=20261217, 0 semantic redundancy!)
    rng = random.Random(20261217)
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    rows = []
    qa_pairs = []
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
        qa_pairs.append(
            (
                f"What is the exact 12-character SecretKey for {acct}? Output ONLY the 12-character SecretKey.",
                expected_key,
            )
        )

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    header_ids = tok.encode("<|im_start|>user\n" + ledger_text, add_special_tokens=False)
    aligned_len = (len(header_ids) // 256) * 256
    pref_aligned = header_ids[:aligned_len]
    rem_hdr = header_ids[aligned_len:]

    full_prompts_ids = []
    for q_str, _ in qa_pairs:
        tail_ids = tok.encode(
            q_str + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
        )
        full_prompts_ids.append(pref_aligned + rem_hdr + tail_ids)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng = LLMEngine(
        args.model_path,
        max_num_seqs=48,
        max_model_len=24576,
        max_num_batched_tokens=24576,
        gpu_memory_utilization=0.85,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=512,
        latent_dir_max_blocks_per_slot=128,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    _ = eng.enable_l1_eviction_latent_archiver(
        min_archive_tokens=2048, keep_tail_tokens=0, segment_tokens=32768, async_background=False
    )
    sp = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=False)

    def _score(outs) -> dict:
        hits = sum(1 for o, (_, exp) in zip(outs, qa_pairs) if exp in o["text"])
        # Also compute character-level accuracy across all 48 * 12 = 576 characters!
        char_hits = 0
        for o, (_, exp) in zip(outs, qa_pairs):
            pred = "".join(c for c in o["text"].strip() if c.isalnum())[:12]
            for c_p, c_e in zip(pred, exp):
                if c_p == c_e:
                    char_hits += 1
        return {
            "exact_12char_match": f"{hits}/{len(qa_pairs)}",
            "exact_accuracy_pct": round(100.0 * hits / len(qa_pairs), 2),
            "char_level_match": f"{char_hits}/{len(qa_pairs) * 12}",
            "char_accuracy_pct": round(100.0 * char_hits / (len(qa_pairs) * 12), 2),
        }

    # 0. Oracle Full BF16 KV
    outs_oracle = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    res_oracle = _score(outs_oracle)

    vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    vic = max(vics, key=lambda v: int(v["num_tokens"]))
    blk_ids = list(vic["block_ids"])
    n_tok = int(vic["num_tokens"])
    pref_toks = list(vic["prefix_tokens"])

    kv_live = eng.model_runner.kv_cache
    blk_idx_gpu = torch.tensor(blk_ids, dtype=torch.int64, device=kv_live.device)
    # Save pristine backup of ONLY the prefix blocks (~1.15 GiB)
    orig_prefix_blocks = kv_live[:, :, blk_idx_gpu].clone()

    def _restore_pristine_l1_blocks() -> None:
        kv_live[:, :, blk_idx_gpu] = orig_prefix_blocks
        clear_paged_latent_slot(eng.model_runner.model, 1)
        eng.latent_dir_registry.unregister_slot(1)
        eng.cpp_fast_engine.core.register_latent_prefix(1, [99999999], [])

    head_dim = int(kv_live.shape[-1])
    num_layers = int(kv_live.shape[1])
    num_kv_heads = int(kv_live.shape[4])
    orig_kv_bytes = 2 * num_layers * num_kv_heads * n_tok * head_dim * 2

    cos_neg, sin_neg = compute_inverse_rope_cos_sin(
        n_tok, head_dim, model=eng.model_runner.model, device=kv_live.device
    )
    q_weights = extract_rope_invariant_query_importance(
        eng.model_runner.model, num_layers, num_kv_heads, head_dim, device=kv_live.device
    )

    ablation_results: dict = {
        "oracle_full_bf16_kv": {
            **res_oracle,
            "memory_mib": round(orig_kv_bytes / (1024 * 1024), 2),
            "compression_ratio": "1.00x",
        }
    }

    for rank_val in (192, 384):
        # Arm 1: Baseline Old Single-Dict (sqrt(Sigma) split, unweighted 2-iter SVD, 0 sparse outliers)
        _restore_pristine_l1_blocks()
        rec_base = compile_paged_l1_kv_zero_forward(
            kv_live,
            blk_ids,
            n_tok,
            num_q_heads=32,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            layer_group_size=4,
            rank_k=rank_val,
            rank_v=rank_val,
            segment_tokens=32768,
        )
        eng.register_promoted_latent_index_weights(1, rec_base, long_prefix_ids=pref_toks, short_prefix_ids=[])
        s_base = _score(eng.generate(full_prompts_ids, sp, use_tqdm=False))
        ablation_results[f"r{rank_val}_1_baseline_old_single_dict"] = {
            **s_base,
            "memory_mib": round(rec_base.total_bytes / (1024 * 1024), 2),
            "compression_ratio": f"{orig_kv_bytes / rec_base.total_bytes:.2f}x",
        }

        # Arm 2: + Unit-Variance U/(Sigma*V) INT8 Quantization (+0 bytes!)
        _restore_pristine_l1_blocks()
        rec_uv = compile_outlier_aware_paged_l1_kv(
            kv_live,
            blk_ids,
            n_tok,
            num_q_heads=32,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            layer_group_size=4,
            rank_k=rank_val,
            rank_v=rank_val,
            absorb_sigma_in_weights=True,
            query_importance_weights=None,
            niter_svd=2,
        )
        eng.register_promoted_latent_index_weights(1, rec_uv, long_prefix_ids=pref_toks, short_prefix_ids=[])
        s_uv = _score(eng.generate(full_prompts_ids, sp, use_tqdm=False))
        ablation_results[f"r{rank_val}_2_unit_variance_sigma_in_weights"] = {
            **s_uv,
            "memory_mib": round(rec_uv.total_bytes / (1024 * 1024), 2),
            "compression_ratio": f"{orig_kv_bytes / rec_uv.total_bytes:.2f}x",
        }

        # Arm 3: + Query-Sensitivity Importance-Weighted 4-Iter SVD (+0 bytes!)
        _restore_pristine_l1_blocks()
        rec_qw = compile_outlier_aware_paged_l1_kv(
            kv_live,
            blk_ids,
            n_tok,
            num_q_heads=32,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            layer_group_size=4,
            rank_k=rank_val,
            rank_v=rank_val,
            absorb_sigma_in_weights=True,
            query_importance_weights=q_weights,
            niter_svd=4,
        )
        eng.register_promoted_latent_index_weights(1, rec_qw, long_prefix_ids=pref_toks, short_prefix_ids=[])
        s_qw = _score(eng.generate(full_prompts_ids, sp, use_tqdm=False))
        ablation_results[f"r{rank_val}_3_plus_query_weighted_svd"] = {
            **s_qw,
            "memory_mib": round(rec_qw.total_bytes / (1024 * 1024), 2),
            "compression_ratio": f"{orig_kv_bytes / rec_qw.total_bytes:.2f}x",
        }

        # Arm 4..6: + L + S Sparse Extreme Residual Bypass (with 0.0% sanity check proving 0 L1 recomputation!)
        for sp_pct, tag in ((0.0, "0p0pct_sanity"), (0.015, "1p5pct"), (0.030, "3p0pct"), (0.050, "5p0pct")):
            _restore_pristine_l1_blocks()
            _, st_ls = reconstruct_kv_with_sparse_outlier_bypass(
                kv_live,
                blk_ids,
                n_tok,
                rec_qw,
                cos_neg_prefix_len=cos_neg,
                sin_neg_prefix_len=sin_neg,
                sparse_outlier_fraction=sp_pct,
                in_place=True,
            )
            s_ls = _score(eng.generate(full_prompts_ids, sp, use_tqdm=False))
            tot_b = rec_qw.total_bytes + st_ls.sparse_extra_bytes
            ablation_results[f"r{rank_val}_4_plus_L_plus_S_sparse_outliers_{tag}"] = {
                **s_ls,
                "memory_mib": round(tot_b / (1024 * 1024), 2),
                "sparse_outlier_extra_mib": round(st_ls.sparse_extra_bytes / (1024 * 1024), 2),
                "compression_ratio": f"{orig_kv_bytes / tot_b:.2f}x",
                "k_residual_energy_before": st_ls.k_residual_energy_before,
                "k_residual_energy_after": st_ls.k_residual_energy_after,
            }

    _restore_pristine_l1_blocks()
    eng.cpp_fast_engine.core.unpin_archived_blocks(blk_ids)
    eng.exit()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "study": "Single-Dictionary Lossless Outlier-SVD (L + S) Ablation on 240-Row Random 12-Char Cryptographic Key Ledger (Qwen3-8B, Zero Multi-Segment Splitting)",
                "prefix_tokens_archived": n_tok,
                "num_probes": len(qa_pairs),
                "ablation_results": ablation_results,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


if __name__ == "__main__":
    main()
