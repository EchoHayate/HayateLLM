from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import socket
import sys


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _legacy_014_regex_route(prefix_text: str) -> dict:
    """Exact reproduction of the old 0.14 regex heuristic to demonstrate its two failure modes."""
    words = prefix_text.split()
    n_words = max(len(words), 1)
    num_tokens = len(re.findall(r"\b\d+(?:\.\d+)?(?:%|mg|g|kg|ml|h|hr|hrs|x|usd|eur|ms|s|gb|mb)?\b", prefix_text.lower()))
    table_markers = sum(prefix_text.count(ch) for ch in ("|", ":", "=", ">=", "<=", "->", ";"))
    score = (num_tokens / float(n_words)) + 0.35 * (table_markers / float(n_words))
    return {
        "old_regex_score": round(score, 4),
        "old_regex_route": "latent_index_weight" if score >= 0.14 else "temporal_lora",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.compressibility_gatekeeper import (
        diagnose_stage1_self_information_route,
        diagnose_stage2_svd_energy_and_compile,
        select_high_surprise_probe_spans,
        verify_stage3_micro_probe_kl_circuit_breaker,
    )
    from tinyvllm.lora.l1_eviction_archiver import compute_inverse_rope_cos_sin
    from tinyvllm.lora.surprise_needle_hybrid import compute_token_self_information_nats
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    # -------------------------------------------------------------------------
    # Part A: Stage 1 Self-Information Entropy Gate on 4 Archetypal Contexts
    # -------------------------------------------------------------------------
    locomo_data = json.loads(
        (repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1/blind_contexts_only.json").read_text("utf-8")
    )
    sessions = locomo_data["locomo_conv30_19sessions_blind_context"]["sessions"]
    locomo_raw = "\n".join(
        f"{turn['speaker']}: {turn['text']}" for sess in sessions for turn in sess["turns"]
    )
    locomo_clean_chat = re.sub(r"\b\d+\b", "one", locomo_raw[:28000])
    assert len(locomo_clean_chat) > 16000

    # Counterexample 2: Repetitive server log packed with digits/timestamps (>0.40 numeric density, ~0 novel entropy!)
    repetitive_numeric_log = "\n".join(
        "2026-12-18 09:00:00.000 | worker=104 | status=200 | latency=12.5ms | retries=0 | cpu=45% | mem=1024mb"
        for _ in range(260)
    )

    # Archetype 3: Procedural Chain-of-Thought Reasoning Exemplars (low novel fact entropy -> fits O(1) LoRA!)
    procedural_cot = "\n\n".join(
        f"Reasoning Template Example:\nStep A: Parse boolean expression from innermost parentheses.\n"
        f"Step B: Apply De Morgan negation rule carefully (`not (True and False)` evaluates to `not False` which is `True`).\n"
        f"Step C: Combine left-to-right conjunctions and state final verdict clearly as Valid or Invalid."
        for _ in range(95)
    )

    # Archetype 4: 240-Row High-Entropy Cryptographic Random Key Ledger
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
        latent_dir_max_segments_per_slot=8,
    )
    _ = eng.enable_l1_eviction_latent_archiver(
        min_archive_tokens=2048, keep_tail_tokens=0, segment_tokens=4096, async_background=False
    )
    sp = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=False)

    def _compute_real_stage1(text: str):
        ids = tok.encode(text, add_special_tokens=False)[:6144]
        captured_h: list[torch.Tensor] = []
        orig_fwd = eng.model_runner.model.forward

        def _hook_fwd(input_ids, positions, input_embeds=None):
            h = orig_fwd(input_ids, positions, input_embeds=input_embeds)
            if int(h.shape[0]) == len(ids):
                captured_h.append(h.detach())
            return h

        eng.model_runner.model.forward = _hook_fwd
        try:
            _ = eng.generate([ids], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True), use_tqdm=False)
        finally:
            eng.model_runner.model.forward = orig_fwd

        assert captured_h, "Expected prefill hidden states captured inside HayateLLM"
        h_pref = captured_h[-1]
        lm_w = eng.model_runner.model.lm_head.weight
        target_ids = torch.tensor(ids[1:], dtype=torch.long, device=h_pref.device)
        # Chunked lm_head projection (512 tokens/chunk -> <150 MiB scratch!)
        surp_parts = [torch.zeros(1, dtype=torch.float32)]
        with torch.no_grad():
            for c0 in range(0, len(ids) - 1, 512):
                c1 = min(len(ids) - 1, c0 + 512)
                lg = F.linear(h_pref[c0:c1], lm_w).float()
                nll = F.cross_entropy(lg, target_ids[c0:c1], reduction="none").cpu()
                surp_parts.append(nll)
        surp = torch.cat(surp_parts, dim=0)

        dec = diagnose_stage1_self_information_route(surp, min_compress_tokens=4096)
        old = _legacy_014_regex_route(text)
        return {
            **old,
            "stage1_route": dec.recommended_route,
            "num_tokens_measured": dec.num_tokens,
            "mean_bits_per_token": dec.mean_bits_per_token,
            "high_surprise_token_fraction": dec.high_surprise_token_fraction,
            "high_surprise_spike_bits": dec.high_surprise_spike_bits,
            "lora_capacity_budget_bits": dec.lora_capacity_budget_bits,
            "reason": dec.reason,
        }, ids, surp

    s1_locomo, _, _ = _compute_real_stage1(locomo_clean_chat)
    s1_replog, _, _ = _compute_real_stage1(repetitive_numeric_log)
    s1_cot, _, _ = _compute_real_stage1(procedural_cot)
    s1_ledger, ledger_sample_ids, ledger_surp = _compute_real_stage1(ledger_text)

    probe_spans = select_high_surprise_probe_spans(ledger_sample_ids, ledger_surp, num_probes=4, span_len=24)

    # -------------------------------------------------------------------------
    # Part B: Stage 2 (SVD Spectrum Auto-Segmentation) + Stage 3 (KL Circuit Breaker) in HayateLLM
    # -------------------------------------------------------------------------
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

    outs_full = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    acc_full = sum(1 for o, (_, exp) in zip(outs_full, qa_pairs) if exp in o["text"])

    vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    vic = max(vics, key=lambda v: int(v["num_tokens"]))
    blk_ids = list(vic["block_ids"])
    n_tok = int(vic["num_tokens"])
    pref_toks = list(vic["prefix_tokens"])

    kv_cache = eng.model_runner.kv_cache
    head_dim = int(kv_cache.shape[-1])
    cos_neg, sin_neg = compute_inverse_rope_cos_sin(
        n_tok, head_dim, model=eng.model_runner.model, device=kv_cache.device
    )

    # Stage 2 Auto-Gatekeeper at rank=384 (single_dict_energy_threshold=0.95 -> auto-splits into segments!)
    s2_auto = diagnose_stage2_svd_energy_and_compile(
        kv_cache,
        blk_ids,
        n_tok,
        num_q_heads=32,
        cos_neg_prefix_len=cos_neg,
        sin_neg_prefix_len=sin_neg,
        rank=384,
        layer_group_size=4,
        single_dict_energy_threshold=0.95,
        min_accept_energy_threshold=0.80,
        candidate_segment_sizes=(4096, 2048),
    )

    # Helper to extract exact next-token logits on 4 micro-probe queries inside LLMEngine
    probe_queries_ids = [pref_toks + rem_hdr + sp_ids for sp_ids in probe_spans]

    def _capture_probe_logits() -> torch.Tensor:
        captured: list[torch.Tensor] = []
        orig_compute = eng.model_runner.model.compute_logits

        def _hook_logits(hidden_states):
            lg = orig_compute(hidden_states)
            captured.append(lg.detach().float().cpu())
            return lg

        eng.model_runner.model.compute_logits = _hook_logits
        try:
            _ = eng.generate(
                probe_queries_ids,
                SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True),
                use_tqdm=False,
            )
        finally:
            eng.model_runner.model.compute_logits = orig_compute
        return torch.cat(captured, dim=0)

    # Full-KV reference logits on the 4 high-surprise micro-probes
    full_probe_logits = _capture_probe_logits()

    # Evaluate Stage 2 auto-compiled receipt through Stage 3 KL Circuit Breaker!
    eng.register_promoted_latent_index_weights(1, s2_auto.receipt, long_prefix_ids=pref_toks, short_prefix_ids=[])
    auto_probe_logits = _capture_probe_logits()
    s3_auto_good = verify_stage3_micro_probe_kl_circuit_breaker(full_probe_logits, auto_probe_logits)
    outs_auto = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    acc_auto = sum(1 for o, (_, exp) in zip(outs_auto, qa_pairs) if exp in o["text"])

    # Deliberately test an under-ranked / corrupted r=64 compression to prove Stage 3 Circuit Breaker TRIPS & saves accuracy!
    from tinyvllm.lora.l1_eviction_archiver import compile_paged_l1_kv_zero_forward

    rec_bad_r64 = compile_paged_l1_kv_zero_forward(
        kv_cache,
        blk_ids,
        n_tok,
        num_q_heads=32,
        cos_neg_prefix_len=cos_neg,
        sin_neg_prefix_len=sin_neg,
        layer_group_size=4,
        rank_k=64,
        rank_v=64,
        segment_tokens=32768,
    )
    eng.register_promoted_latent_index_weights(1, rec_bad_r64, long_prefix_ids=pref_toks, short_prefix_ids=[])
    bad_probe_logits = _capture_probe_logits()
    s3_bad_r64 = verify_stage3_micro_probe_kl_circuit_breaker(full_probe_logits, bad_probe_logits)
    outs_bad_if_not_tripped = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    acc_bad_without_breaker = sum(1 for o, (_, exp) in zip(outs_bad_if_not_tripped, qa_pairs) if exp in o["text"])

    # Apply Stage 3 Circuit Breaker action: when tripped, clear slot 1 & unregister prefix -> falls back to lossless L1 KV!
    if s3_bad_r64.circuit_tripped:
        from tinyvllm.lora.paged_latent_index_pool import clear_paged_latent_slot

        clear_paged_latent_slot(eng.model_runner.model, 1)
        eng.latent_dir_registry.unregister_slot(1)
        eng.cpp_fast_engine.core.register_latent_prefix(1, [99999999], [])
    outs_after_breaker = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    acc_with_breaker = sum(1 for o, (_, exp) in zip(outs_after_breaker, qa_pairs) if exp in o["text"])

    eng.cpp_fast_engine.core.unpin_archived_blocks(blk_ids)
    eng.exit()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "study": "Three-Stage Automatic Compressibility Gatekeeper Live A100 Verification (Qwen3-8B)",
                "stage1_self_information_vs_old_014_regex": {
                    "counterexample_1_locomo_digit_free_chat": s1_locomo,
                    "counterexample_2_repetitive_timestamp_server_log": s1_replog,
                    "archetype_3_procedural_cot_exemplars": s1_cot,
                    "archetype_4_cryptographic_random_key_ledger": s1_ledger,
                },
                "stage2_svd_energy_auto_segmentation_on_16k_ledger": {
                    "accepted": s2_auto.accepted,
                    "single_dict_energy_ratio": s2_auto.single_dict_energy_ratio,
                    "final_segmented_energy_ratio": s2_auto.final_energy_ratio,
                    "chosen_segment_tokens": s2_auto.chosen_segment_tokens,
                    "num_segments": s2_auto.num_segments,
                    "reason": s2_auto.reason,
                    "downstream_exact_12char_accuracy": f"{acc_auto}/48 ({100.0 * acc_auto / 48:.1f}%)",
                    "oracle_full_kv_accuracy": f"{acc_full}/48 ({100.0 * acc_full / 48:.1f}%)",
                },
                "stage3_micro_probe_kl_circuit_breaker": {
                    "valid_elastic_r384": {
                        "passed": s3_auto_good.passed,
                        "circuit_tripped": s3_auto_good.circuit_tripped,
                        "mean_kl_nats": s3_auto_good.mean_kl_nats,
                        "top1_agreement_ratio": s3_auto_good.top1_agreement_ratio,
                        "action": s3_auto_good.fallback_action,
                    },
                    "overcompressed_r64_corruption_test": {
                        "passed": s3_bad_r64.passed,
                        "circuit_tripped": s3_bad_r64.circuit_tripped,
                        "mean_kl_nats": s3_bad_r64.mean_kl_nats,
                        "top1_agreement_ratio": s3_bad_r64.top1_agreement_ratio,
                        "action": s3_bad_r64.fallback_action,
                        "accuracy_without_circuit_breaker": f"{acc_bad_without_breaker}/48 ({100.0 * acc_bad_without_breaker / 48:.1f}%)",
                        "accuracy_with_circuit_breaker_l1_fallback": f"{acc_with_breaker}/48 ({100.0 * acc_with_breaker / 48:.1f}%)",
                    },
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


if __name__ == "__main__":
    main()
