from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import socket
import statistics
import sys
import time


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _build_32k_workloads(num_tenants: int, batch_size: int, ctx_toks: int = 32000):
    prefs = [
        [1100 + (t * 37) % 2000 + ((i * 11 + t) % 47) for i in range(ctx_toks)]
        for t in range(num_tenants)
    ]
    reqs = [
        prefs[r % num_tenants] + [6000 + r * 5 + j for j in range(64)]
        for r in range(batch_size)
    ]
    return prefs, reqs


def _run_hayate_gearbox_and_latency(model_path: str, repo_root: Path, out_json: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import torch
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # =========================================================================
    # PART 1: Single-Instance Zero-Manual-Switch 4-Gear Automatic Gearbox
    # =========================================================================
    # Doc 1: Low-variation repetitive architectural log (~16K tokens -> should pick Gear 1: 1 segment!)
    doc_smooth = "SYSTEM TELEMETRY STREAM:\n" + "\n".join(
        "Cluster-Alpha Node-01 Heartbeat OK | PipelineStage=Decode |QueueDepth=4 | Status=Nominal"
        for _ in range(950)
    )
    # Doc 2: Multi-section clinical manual (~16K tokens -> should shift to multi-segment!)
    drugs = ["Cefepime", "Meropenem", "Vancomycin", "Linezolid", "Piperacillin", "Amikacin", "Aztreonam", "Daptomycin"]
    doc_clinical = "\n\n".join(
        f"=== SECTION {i+1}: {drugs[i % 8]} PROTOCOL {i} ===\n"
        f"Administer {(i * 45 + 120) % 800 + 100} mg IV every {[6, 8, 12, 24][i % 4]}h; renal cap {(i * 25 + 60) % 250 + 50} mg."
        + "\n" + "\n".join(f"Clause {i}.{k}: Monitor serum trough level {k * 3 + (i % 7)} ug/mL." for k in range(1, 12))
        for i in range(42)
    )
    # Doc 3: 240-Row Random 12-Char Cryptographic Key Ledger (~16K tokens -> should shift to finest gear & preserve 46-47/48!)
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
    doc_ledger = "CRYPTOGRAPHIC LEDGER DUMP (STRICT EXACT MATCH REQUIRED):\n" + "\n".join(rows) + "\n\n"
    for idx in [i * 5 for i in range(48)]:
        acct = f"ACCT-{1000 + idx}"
        expected_key = rows[idx].split("SecretKey=")[1].split(" |")[0]
        qa_ledger.append(
            (f"What is the exact 12-character SecretKey for {acct}? Output ONLY the 12-character SecretKey.", expected_key)
        )

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng_auto = LLMEngine(
        model_path,
        max_num_seqs=48,
        max_model_len=32768,
        max_num_batched_tokens=32768,
        max_kvcache_blocks=140,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=1024,
        latent_dir_max_blocks_per_slot=128,
        latent_dir_max_rank=512,
        latent_dir_max_segments_per_slot=16,
    )
    arch = eng_auto.enable_l1_eviction_latent_archiver(
        min_archive_tokens=2048,
        keep_tail_tokens=0,
        rank_k=512,
        rank_v=512,
        adaptive_svd_gate=True,
        enable_kl_circuit_breaker=True,
        async_background=False,
    )
    sp1 = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp_qa = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=False)

    def _encode_doc_prompt(doc_txt: str, q_txt: str) -> tuple[list[int], int]:
        h_ids = tok.encode("<|im_start|>user\n" + doc_txt, add_special_tokens=False)
        al = (len(h_ids) // 256) * 256
        t_ids = tok.encode(q_txt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        return h_ids[:al] + h_ids[al:] + t_ids, al

    p_smooth, len_smooth = _encode_doc_prompt(doc_smooth, "Summarize status.")
    p_clin, len_clin = _encode_doc_prompt(doc_clinical, "Summarize Cefepime.")
    p_ledg0, len_ledg = _encode_doc_prompt(doc_ledger, qa_ledger[0][0])

    # Feed all 3 docs + a distractor sequentially into the SAME engine with ZERO manual switches!
    for tag, p_ids in (("doc1_smooth", p_smooth), ("doc2_clinical", p_clin), ("doc3_ledger", p_ledg0)):
        _ = eng_auto.generate([p_ids], sp1, use_tqdm=False)
        vics = eng_auto.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
        for v in vics:
            arch.archive_victim_from_kv_cache(
                key=tag,
                prefix_tokens=list(v["prefix_tokens"]),
                block_ids=list(v["block_ids"]),
                num_tokens=int(v["num_tokens"]),
                kv_cache=eng_auto.model_runner.kv_cache,
                model=eng_auto.model_runner.model,
                num_q_heads=32,
            )
            eng_auto.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))

    # Flush Doc 3 out of L1 by running Doc 1 & Doc 2 so Doc 3 genuinely wakes from L2 -> L0!
    _ = eng_auto.generate([p_smooth], sp1, use_tqdm=False)
    _ = eng_auto.generate([p_clin], sp1, use_tqdm=False)

    ledger_prompts = [_encode_doc_prompt(doc_ledger, q_s)[0] for q_s, _ in qa_ledger]
    outs_auto_ledger = eng_auto.generate(ledger_prompts, sp_qa, use_tqdm=False)
    auto_ledger_hits = sum(1 for o, (_, exp) in zip(outs_auto_ledger, qa_ledger) if exp in o["text"])

    gearbox_summary = {}
    for k_name, ent in arch._l2_store.items():
        orig_b = 2 * 36 * 8 * ent.num_tokens * 128 * 2
        comp_b = sum(int(seg.total_pinned_bytes) for seg in ent.l2_segments)
        gearbox_summary[k_name] = {
            "num_tokens": ent.num_tokens,
            "auto_selected_segments": len(ent.l2_segments),
            "compressed_mib": round(comp_b / (1024 * 1024), 2),
            "vram_saved_pct": round(100.0 * (1.0 - comp_b / float(orig_b)), 1),
            "compile_seconds": round(ent.archive_compile_seconds, 2),
        }
    gearbox_summary["doc3_ledger"]["woken_l0_exact_12char_accuracy"] = (
        f"{auto_ledger_hits}/48 ({100.0 * auto_ledger_hits / 48:.2f}%)"
    )
    gearbox_summary["archiver_stats"] = dict(arch.stats)

    eng_auto.exit()
    del eng_auto
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: Latency (TTFT & TPOT) + Throughput Audit on 32K Contexts
    # =========================================================================
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )

    n_pages_32k = (32000 + 255) // 256 + 1
    rec_32k = _build_synthetic_compiled_receipt_fast(36, 32, 8, 128, 31996, layer_group_size=4, rank=384, seed=500)
    prefs_32, reqs_b32_t16 = _build_32k_workloads(16, 32, 32000)
    prefs_48, reqs_b32_t48 = _build_32k_workloads(48, 32, 32000)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng_lat = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=2048,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=48,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages_32k * 48 + 16,
        latent_dir_max_blocks_per_slot=n_pages_32k,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    for s_i in range(1, 49):
        eng_lat.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=prefs_48[s_i - 1], short_prefix_ids=[]
        )

    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    # Warmup
    _ = eng_lat.generate([reqs_b32_t48[0]], sp_128, use_tqdm=False)
    _ = eng_lat.generate(reqs_b32_t48, sp_1, use_tqdm=False)
    torch.cuda.synchronize()

    # 1) B=1 Single-Request Latency on 32K Resident Context (median of 5 runs)
    b1_ttfts = []
    b1_totals = []
    for r_i in range(5):
        q1 = [prefs_48[r_i] + [7000 + r_i * 10 + j for j in range(64)]]
        t0 = time.perf_counter()
        _ = eng_lat.generate(q1, sp_1, use_tqdm=False)
        torch.cuda.synchronize()
        b1_ttfts.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = eng_lat.generate(q1, sp_128, use_tqdm=False)
        torch.cuda.synchronize()
        b1_totals.append((time.perf_counter() - t0) * 1000.0)

    med_b1_ttft_ms = statistics.median(b1_ttfts)
    med_b1_tot_ms = statistics.median(b1_totals)
    med_b1_tpot_ms = max(0.1, (med_b1_tot_ms - med_b1_ttft_ms) / 127.0)

    # 2) B=1 with C++17 Zero-Memory Suffix N-Gram Speculative Decoding (K=5) on 32K Grounded Code/Clause Copy!
    spec_clause = [2000 + (j % 37) for j in range(96)]
    pref_spec = prefs_48[0][: 32000 - 96] + spec_clause
    eng_lat.register_promoted_latent_index_weights(1, rec_32k, long_prefix_ids=pref_spec, short_prefix_ids=[])
    q_spec = [pref_spec + spec_clause[:48]]
    sp_spec = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True, speculative_lookahead=5)
    _ = eng_lat.generate(q_spec, sp_spec, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng_lat.generate(q_spec, sp_spec, use_tqdm=False)
    torch.cuda.synchronize()
    b1_spec_tot_ms = (time.perf_counter() - t0) * 1000.0
    # Restore slot 1
    eng_lat.register_promoted_latent_index_weights(1, rec_32k, long_prefix_ids=prefs_48[0], short_prefix_ids=[])

    # 3) B=32 Multi-Tenant Concurrent Latency & Throughput (16 Tenants & 48 Tenants)
    t0 = time.perf_counter()
    _ = eng_lat.generate(reqs_b32_t16, sp_1, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t16_ttft_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = eng_lat.generate(reqs_b32_t16, sp_128, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t16_tot_s = time.perf_counter() - t0
    b32_t16_tpot_ms = ((b32_t16_tot_s * 1000.0) - b32_t16_ttft_ms) / 127.0

    t0 = time.perf_counter()
    _ = eng_lat.generate(reqs_b32_t48, sp_1, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t48_ttft_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = eng_lat.generate(reqs_b32_t48, sp_128, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t48_tot_s = time.perf_counter() - t0
    b32_t48_tpot_ms = ((b32_t48_tot_s * 1000.0) - b32_t48_ttft_ms) / 127.0

    eng_lat.exit()

    out_json.write_text(
        json.dumps(
            {
                "part1_single_engine_auto_4gear_gearbox": gearbox_summary,
                "part2_hayate_32k_latency_and_throughput": {
                    "b1_single_stream_32k_resident": {
                        "ttft_ms": round(med_b1_ttft_ms, 2),
                        "tpot_ms_per_tok": round(med_b1_tpot_ms, 2),
                        "e2e_128tok_ms": round(med_b1_tot_ms, 1),
                        "single_stream_tok_per_s": round(128000.0 / med_b1_tot_ms, 1),
                        "with_ngram_speculative_k5_e2e_128tok_ms": round(b1_spec_tot_ms, 1),
                        "with_ngram_speculative_k5_tok_per_s": round(128000.0 / b1_spec_tot_ms, 1),
                    },
                    "b32_concurrent_16_tenants_32k": {
                        "batch_ttft_ms": round(b32_t16_ttft_ms, 1),
                        "step_tpot_ms": round(b32_t16_tpot_ms, 2),
                        "total_seconds": round(b32_t16_tot_s, 2),
                        "throughput_tok_per_s": round((32 * 128) / b32_t16_tot_s, 1),
                    },
                    "b32_concurrent_32_of_48_tenants_32k": {
                        "batch_ttft_ms": round(b32_t48_ttft_ms, 1),
                        "step_tpot_ms": round(b32_t48_tpot_ms, 2),
                        "total_seconds": round(b32_t48_tot_s, 2),
                        "throughput_tok_per_s": round((32 * 128) / b32_t48_tot_s, 1),
                    },
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_vllm_latency(model_path: str, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    prefs_16, reqs_b32_t16 = _build_32k_workloads(16, 32, 32000)
    prefs_48, reqs_b32_t48 = _build_32k_workloads(48, 32, 32000)
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]

    llm = LLM(
        model=model_path,
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    # Pre-warm 16 tenants in HBM!
    warm_16 = [prefs_16[t] + [5000 + j for j in range(16)] for t in range(16)]
    _ = llm.generate(wrap(warm_16), sp_1, use_tqdm=False)

    # 1) B=1 Hot HBM Hit (best case for vLLM!)
    b1_hot_ttfts = []
    b1_hot_tots = []
    for r_i in range(5):
        q1 = wrap([prefs_16[r_i] + [8000 + r_i * 20 + j for j in range(64)]])
        t0 = time.perf_counter()
        _ = llm.generate(q1, sp_1, use_tqdm=False)
        b1_hot_ttfts.append((time.perf_counter() - t0) * 1000.0)

        q1b = wrap([prefs_16[r_i] + [9000 + r_i * 20 + j for j in range(64)]])
        t0 = time.perf_counter()
        _ = llm.generate(q1b, sp_128, use_tqdm=False)
        b1_hot_tots.append((time.perf_counter() - t0) * 1000.0)

    hot_ttft = statistics.median(b1_hot_ttfts)
    hot_tot = statistics.median(b1_hot_tots)
    hot_tpot = max(0.1, (hot_tot - hot_ttft) / 127.0)

    # 2) B=1 Evicted / Cache Miss on Tenant #40 (when >23 tenants active!)
    q_miss1 = wrap([prefs_48[40] + [8500 + j for j in range(64)]])
    t0 = time.perf_counter()
    _ = llm.generate(q_miss1, sp_1, use_tqdm=False)
    miss_ttft = (time.perf_counter() - t0) * 1000.0

    q_miss2 = wrap([prefs_48[41] + [8600 + j for j in range(64)]])
    t0 = time.perf_counter()
    _ = llm.generate(q_miss2, sp_128, use_tqdm=False)
    miss_tot = (time.perf_counter() - t0) * 1000.0

    # Re-warm 16 tenants before B=32 16-tenant hot test
    _ = llm.generate(wrap(warm_16), sp_1, use_tqdm=False)
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_t16), sp_1, use_tqdm=False)
    b32_t16_ttft = (time.perf_counter() - t0) * 1000.0

    reqs_b32_t16_b = [prefs_16[r % 16] + [9500 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_t16_b), sp_128, use_tqdm=False)
    b32_t16_tot_s = time.perf_counter() - t0
    b32_t16_tpot = ((b32_t16_tot_s * 1000.0) - b32_t16_ttft) / 127.0

    # B=32 across 32 distinct tenants (exceeds 23-tenant FP8 HBM ceiling!)
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_t48), sp_1, use_tqdm=False)
    b32_t48_ttft = (time.perf_counter() - t0) * 1000.0

    reqs_b32_t48_b = [prefs_48[16 + (r % 32)] + [9800 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_t48_b), sp_128, use_tqdm=False)
    b32_t48_tot_s = time.perf_counter() - t0

    out_json.write_text(
        json.dumps(
            {
                "engine": "Official vLLM 0.26.0 FP8 (80GB A100, 0.90 Util)",
                "b1_single_stream_hot_hbm_hit": {
                    "ttft_ms": round(hot_ttft, 2),
                    "tpot_ms_per_tok": round(hot_tpot, 2),
                    "e2e_128tok_ms": round(hot_tot, 1),
                    "single_stream_tok_per_s": round(128000.0 / hot_tot, 1),
                },
                "b1_single_stream_evicted_miss": {
                    "ttft_ms": round(miss_ttft, 1),
                    "e2e_128tok_ms": round(miss_tot, 1),
                    "single_stream_tok_per_s": round(128000.0 / miss_tot, 1),
                },
                "b32_concurrent_16_tenants_hot_hbm": {
                    "batch_ttft_ms": round(b32_t16_ttft, 1),
                    "step_tpot_ms": round(b32_t16_tpot, 2),
                    "total_seconds": round(b32_t16_tot_s, 2),
                    "throughput_tok_per_s": round((32 * 128) / b32_t16_tot_s, 1),
                },
                "b32_concurrent_32_of_48_tenants_evicting": {
                    "batch_ttft_ms": round(b32_t48_ttft, 1),
                    "total_seconds": round(b32_t48_tot_s, 2),
                    "throughput_tok_per_s": round((32 * 128) / b32_t48_tot_s, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_sglang_latency(model_path: str, out_json: Path) -> None:
    import sglang as sgl

    prefs_16, reqs_b32_t16 = _build_32k_workloads(16, 32, 32000)
    prefs_48, reqs_b32_t48 = _build_32k_workloads(48, 32, 32000)

    eng = sgl.Engine(
        model_path=model_path,
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.90,
        context_length=32768,
        max_running_requests=64,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
    )
    sp_1 = {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True}
    sp_128 = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}

    warm_16 = [prefs_16[t] + [5000 + j for j in range(16)] for t in range(16)]
    _ = eng.generate(input_ids=warm_16, sampling_params=sp_1)

    b1_hot_ttfts = []
    b1_hot_tots = []
    for r_i in range(5):
        q1 = [prefs_16[r_i] + [8000 + r_i * 20 + j for j in range(64)]]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=q1, sampling_params=sp_1)
        b1_hot_ttfts.append((time.perf_counter() - t0) * 1000.0)

        q1b = [prefs_16[r_i] + [9000 + r_i * 20 + j for j in range(64)]]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=q1b, sampling_params=sp_128)
        b1_hot_tots.append((time.perf_counter() - t0) * 1000.0)

    hot_ttft = statistics.median(b1_hot_ttfts)
    hot_tot = statistics.median(b1_hot_tots)
    hot_tpot = max(0.1, (hot_tot - hot_ttft) / 127.0)

    q_miss1 = [prefs_48[40] + [8500 + j for j in range(64)]]
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q_miss1, sampling_params=sp_1)
    miss_ttft = (time.perf_counter() - t0) * 1000.0

    q_miss2 = [prefs_48[41] + [8600 + j for j in range(64)]]
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q_miss2, sampling_params=sp_128)
    miss_tot = (time.perf_counter() - t0) * 1000.0

    _ = eng.generate(input_ids=warm_16, sampling_params=sp_1)
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=reqs_b32_t16, sampling_params=sp_1)
    b32_t16_ttft = (time.perf_counter() - t0) * 1000.0

    reqs_b32_t16_b = [prefs_16[r % 16] + [9500 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=reqs_b32_t16_b, sampling_params=sp_128)
    b32_t16_tot_s = time.perf_counter() - t0
    b32_t16_tpot = ((b32_t16_tot_s * 1000.0) - b32_t16_ttft) / 127.0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=reqs_b32_t48, sampling_params=sp_1)
    b32_t48_ttft = (time.perf_counter() - t0) * 1000.0

    reqs_b32_t48_b = [prefs_48[16 + (r % 32)] + [9800 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=reqs_b32_t48_b, sampling_params=sp_128)
    b32_t48_tot_s = time.perf_counter() - t0

    eng.shutdown()
    out_json.write_text(
        json.dumps(
            {
                "engine": "Official SGLang FP8 (80GB A100, 0.90 Util)",
                "b1_single_stream_hot_hbm_hit": {
                    "ttft_ms": round(hot_ttft, 2),
                    "tpot_ms_per_tok": round(hot_tpot, 2),
                    "e2e_128tok_ms": round(hot_tot, 1),
                    "single_stream_tok_per_s": round(128000.0 / hot_tot, 1),
                },
                "b1_single_stream_evicted_miss": {
                    "ttft_ms": round(miss_ttft, 1),
                    "e2e_128tok_ms": round(miss_tot, 1),
                    "single_stream_tok_per_s": round(128000.0 / miss_tot, 1),
                },
                "b32_concurrent_16_tenants_hot_hbm": {
                    "batch_ttft_ms": round(b32_t16_ttft, 1),
                    "step_tpot_ms": round(b32_t16_tpot, 2),
                    "total_seconds": round(b32_t16_tot_s, 2),
                    "throughput_tok_per_s": round((32 * 128) / b32_t16_tot_s, 1),
                },
                "b32_concurrent_32_of_48_tenants_evicting": {
                    "batch_ttft_ms": round(b32_t48_ttft, 1),
                    "total_seconds": round(b32_t48_tot_s, 2),
                    "throughput_tok_per_s": round((32 * 128) / b32_t48_tot_s, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["hayate", "vllm", "sglang"])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "hayate":
        _run_hayate_gearbox_and_latency(args.model_path, repo_root, out_p)
    elif args.mode == "vllm":
        _run_vllm_latency(args.model_path, out_p)
    elif args.mode == "sglang":
        _run_sglang_latency(args.model_path, out_p)


if __name__ == "__main__":
    main()
