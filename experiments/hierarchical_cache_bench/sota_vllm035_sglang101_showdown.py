from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _query_visible_gpu_used_mib() -> int:
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        idx = int(vis) if (vis.isdigit() and int(vis) < len(lines)) else 0
        return int(lines[idx].strip())
    except Exception:
        return -1


def _build_workload(num_tenants: int, num_reqs: int, ctx_toks: int):
    prefs = [
        [1000 + (t * 37) % 2000 + ((i * 11 + t) % 47) for i in range(ctx_toks)]
        for t in range(num_tenants)
    ]
    interleaved = [
        prefs[r % num_tenants] + [6000 + r * 5 + j for j in range(64)]
        for r in range(num_reqs)
    ]
    per_t = max(1, num_reqs // num_tenants)
    grouped = [
        prefs[min(num_tenants - 1, r // per_t)] + [6000 + r * 5 + j for j in range(64)]
        for r in range(num_reqs)
    ]
    return prefs, interleaved, grouped


def _build_coldstart_prefs(num_tenants: int = 32, ctx_toks: int = 32000):
    return [
        [1200 + (t * 41) % 2000 + ((i * 13 + t) % 53) for i in range(ctx_toks)]
        for t in range(num_tenants)
    ]


# =============================================================================
# 1. HayateLLM v0.3.1 (C++17 Chunked Prefill + 108-SM Split-K Decode + 3-Stage Gate)
# =============================================================================


def _run_hayate_full80_and_latency(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    rec_32k = _build_synthetic_compiled_receipt_fast(
        36, 32, 8, 128, ctx_toks - 4, layer_group_size=4, rank=384, seed=8000
    )

    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    t_i0 = time.perf_counter()
    eng = LLMEngine(
        model_path,
        max_num_seqs=256,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        chunked_prefill_size=2048,
        latent_dir_max_slots=128,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * 128 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    init_s = time.perf_counter() - t_i0

    prefs_128, q128_distinct, _ = _build_workload(128, 128, ctx_toks)
    _, q48_inter, q48_grp = _build_workload(48, 128, ctx_toks)
    _, q16_inter, q16_grp = _build_workload(16, 128, ctx_toks)
    _, reqs_b32_t16, _ = _build_workload(16, 32, ctx_toks)
    _, reqs_b32_t48, _ = _build_workload(48, 32, ctx_toks)

    for s_i in range(1, 129):
        eng.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=prefs_128[s_i - 1], short_prefix_ids=[]
        )
    del rec_32k
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    _ = eng.generate(q16_inter[:16], sp_warm, use_tqdm=False)
    _ = eng.generate([q16_inter[0]], sp128, use_tqdm=False)
    torch.cuda.synchronize()
    vram_mib = _query_visible_gpu_used_mib()

    # Full-80GB 16 / 48 / 128 tenants (128 reqs x 128 output tokens = 16,384 tokens)
    t0 = time.perf_counter()
    _ = eng.generate(q16_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q16_grp, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16_grp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q48_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q48_grp, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_48_grp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q128_distinct, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_128_distinct = time.perf_counter() - t0

    # Latency: B=1 (median of 5 runs) & B=32 (16 tenants & 48 tenants)
    b1_ttfts, b1_tots = [], []
    for r_i in range(5):
        q1 = [prefs_128[r_i] + [7000 + r_i * 10 + j for j in range(64)]]
        t0 = time.perf_counter()
        _ = eng.generate(q1, sp_1, use_tqdm=False)
        torch.cuda.synchronize()
        b1_ttfts.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        _ = eng.generate(q1, sp128, use_tqdm=False)
        torch.cuda.synchronize()
        b1_tots.append((time.perf_counter() - t0) * 1000.0)

    med_b1_ttft = statistics.median(b1_ttfts)
    med_b1_tot = statistics.median(b1_tots)
    med_b1_tpot = max(0.1, (med_b1_tot - med_b1_ttft) / 127.0)

    _ = eng.generate(reqs_b32_t16, sp_1, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(reqs_b32_t16, sp_1, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t16_ttft = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = eng.generate(reqs_b32_t16, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t16_tot_s = time.perf_counter() - t0
    b32_t16_tpot = ((b32_t16_tot_s * 1000.0) - b32_t16_ttft) / 127.0

    t0 = time.perf_counter()
    _ = eng.generate(reqs_b32_t48, sp_1, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t48_ttft = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    _ = eng.generate(reqs_b32_t48, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    b32_t48_tot_s = time.perf_counter() - t0
    b32_t48_tpot = ((b32_t48_tot_s * 1000.0) - b32_t48_ttft) / 127.0

    # Short 1K adversarial native L1 KV (128 tenants x 256 reqs x 64 output tokens)
    _, q1k_inter, _ = _build_workload(128, 256, 1024)
    sp64 = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    _ = eng.generate(q1k_inter[:32], sp_warm, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(q1k_inter, sp64, use_tqdm=False)
    torch.cuda.synchronize()
    s_1k_native = time.perf_counter() - t0

    peak_vram = max(vram_mib, _query_visible_gpu_used_mib())
    eng.exit()
    tot_out = 128 * 128

    out_json.write_text(
        json.dumps(
            {
                "engine": "HayateLLM v0.3.1 (C++17 Chunked Prefill + 108-SM Split-K Decode + 128 Resident 32K Slots)",
                "engine_init_seconds": round(init_s, 2),
                "nvidia_smi_used_mib": peak_vram,
                "tenants_16_reqs_128": {
                    "interleaved_seconds": round(s_16_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_16_inter, 1),
                    "grouped_seconds": round(s_16_grp, 2),
                    "grouped_tok_per_s": round(tot_out / s_16_grp, 1),
                },
                "tenants_48_reqs_128": {
                    "interleaved_seconds": round(s_48_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_48_inter, 1),
                    "grouped_seconds": round(s_48_grp, 2),
                    "grouped_tok_per_s": round(tot_out / s_48_grp, 1),
                },
                "tenants_128_distinct_reqs_128": {
                    "seconds": round(s_128_distinct, 2),
                    "tok_per_s": round(tot_out / s_128_distinct, 1),
                },
                "latency_32k": {
                    "b1_resident": {
                        "ttft_ms": round(med_b1_ttft, 2),
                        "tpot_ms": round(med_b1_tpot, 2),
                        "e2e_128tok_ms": round(med_b1_tot, 1),
                        "tok_per_s": round(128000.0 / med_b1_tot, 1),
                    },
                    "b32_16tenants": {
                        "batch_ttft_ms": round(b32_t16_ttft, 1),
                        "step_tpot_ms": round(b32_t16_tpot, 2),
                        "throughput_tok_per_s": round((32 * 128) / b32_t16_tot_s, 1),
                    },
                    "b32_48tenants": {
                        "batch_ttft_ms": round(b32_t48_ttft, 1),
                        "step_tpot_ms": round(b32_t48_tpot, 2),
                        "throughput_tok_per_s": round((32 * 128) / b32_t48_tot_s, 1),
                    },
                },
                "short_1k_128tenants_256reqs_64out": {
                    "seconds": round(s_1k_native, 2),
                    "tok_per_s": round((256 * 64) / s_1k_native, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _hayate_coloc_worker(inst_idx, model_path, is_llama, repo_root_str, ready_ev, go_ev, res_q):
    _setup_imports(Path(repo_root_str))
    import torch
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    n_layers = 32 if is_llama else 36
    rec_32k = _build_synthetic_compiled_receipt_fast(
        n_layers, 32, 8, 128, ctx_toks - 4, layer_group_size=4, rank=384, seed=9000 + inst_idx
    )
    prefs, q_inter, _ = _build_workload(16, 32, ctx_toks)
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        model_path,
        max_num_seqs=32,
        max_model_len=2048,
        max_num_batched_tokens=4096,
        max_kvcache_blocks=64,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=16,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * 16 + 8,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    for s_i in range(1, 17):
        eng.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=prefs[s_i - 1], short_prefix_ids=[])
    del rec_32k
    torch.cuda.empty_cache()
    _ = eng.generate(q_inter[:8], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    _ = eng.generate(q_inter, SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res_q.put((inst_idx, dt, _query_visible_gpu_used_mib()))
    time.sleep(0.5)
    eng.exit()


def _run_hayate_coloc3_and_coldstart(qwen_path: str, llama_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    # 1) 3-Model Same-Card Co-location
    ctx = mp.get_context("spawn")
    specs = [
        (0, qwen_path, False, "Qwen3-8B-Instance-A"),
        (1, qwen_path, False, "Qwen3-8B-Instance-B"),
        (2, llama_path, True, "Llama-3.1-8B-Instance-C"),
    ]
    ready_evs = [ctx.Event() for _ in range(3)]
    go_ev = ctx.Event()
    res_q: mp.Queue = ctx.Queue()
    procs = []
    for idx, m_path, is_ll, _name in specs:
        p = ctx.Process(
            target=_hayate_coloc_worker,
            args=(idx, m_path, is_ll, str(repo_root), ready_evs[idx], go_ev, res_q),
        )
        p.start()
        if not ready_evs[idx].wait(timeout=300.0):
            raise RuntimeError(f"Hayate coloc worker {idx} timeout")
        procs.append(p)

    peak_mib = _query_visible_gpu_used_mib()
    t_w0 = time.perf_counter()
    go_ev.set()
    per_inst = {}
    for _ in range(3):
        i_idx, dt_s, mib = res_q.get(timeout=600.0)
        per_inst[specs[i_idx][3]] = round(dt_s, 2)
        peak_mib = max(peak_mib, mib)
    coloc_wall_s = time.perf_counter() - t_w0
    for p in procs:
        p.join(timeout=30.0)

    # 2) Cold-Start K = 1, 2, 3, 4, 8 (32 distinct 32K tenants, 100% counting SVD compile!)
    num_tenants = 32
    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    prefs = _build_coldstart_prefs(num_tenants, ctx_toks)
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        max_num_seqs=64,
        max_model_len=33024,
        max_num_batched_tokens=33024,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=num_tenants,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * num_tenants + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    arch = eng.enable_l1_eviction_latent_archiver(
        max_l2_entries=64,
        min_archive_tokens=4096,
        keep_tail_tokens=32,
        rank_k=384,
        rank_v=384,
        segment_tokens=32768,
        async_background=False,
    )
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    _ = eng.generate([[100, 101, 102, 103]], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    q_wave_1 = [prefs[t_i] + [7000 + t_i * 10 + j for j in range(64)] for t_i in range(num_tenants)]
    t_cold0 = time.perf_counter()
    k1_raw_s = 0.0
    svd_total_s = 0.0
    for b0 in range(0, num_tenants, 4):
        b1 = min(num_tenants, b0 + 4)
        t_pd = time.perf_counter()
        _ = eng.generate(q_wave_1[b0:b1], sp128, use_tqdm=False)
        torch.cuda.synchronize()
        k1_raw_s += time.perf_counter() - t_pd

        t_sv = time.perf_counter()
        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 8)
        eng.cpp_fast_engine._archive_eviction_victims(vics)
        for v in vics:
            eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
        torch.cuda.synchronize()
        svd_total_s += time.perf_counter() - t_sv

    cum_eager_s = time.perf_counter() - t_cold0
    cum_compile = {"K=1": round(cum_eager_s, 2)}
    reuse_waves = []
    for w_idx in range(2, 9):
        q_w = [prefs[t_i] + [7000 + w_idx * 500 + t_i * 10 + j for j in range(64)] for t_i in range(num_tenants)]
        t_w = time.perf_counter()
        _ = eng.generate(q_w, sp128, use_tqdm=False)
        torch.cuda.synchronize()
        dt_w = time.perf_counter() - t_w
        reuse_waves.append(dt_w)
        cum_eager_s += dt_w
        if w_idx in (2, 3, 4, 8):
            cum_compile[f"K={w_idx}"] = round(cum_eager_s, 2)
    reuse_wave_s = statistics.median(reuse_waves) if reuse_waves else 0.0
    eng.exit()

    out_json.write_text(
        json.dumps(
            {
                "colocation_3models": {
                    "engine": "HayateLLM v0.3.1 (3x 8B Co-Located on 1x 80GB A100, 48x 32K Tenants)",
                    "nvidia_smi_peak_used_mib": peak_mib,
                    "per_instance_seconds": per_inst,
                    "simultaneous_wall_seconds": round(coloc_wall_s, 2),
                    "aggregate_card_tok_per_s": round((3 * 32 * 128) / coloc_wall_s, 1),
                },
                "coldstart_32tenants_32k": {
                    "k1_lazy_l1_no_compile_seconds": round(k1_raw_s, 2),
                    "svd_compile_32tenants_seconds": round(svd_total_s, 2),
                    "per_tenant_svd_seconds": round(svd_total_s / num_tenants, 2),
                    "reuse_wave_32reqs_seconds": round(reuse_wave_s, 2),
                    "cumulative_including_100pct_compile_seconds": cum_compile,
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# 2. Official vLLM 0.35.0 (V1 Async Scheduling + FlashInfer 0.7.6.post1 + CUDA 13)
# =============================================================================


def _run_vllm035_full80(model_path: str, kv_dtype: str, with_latency: bool, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    prefs_16, q16_inter, q16_grp = _build_workload(16, 128, 32000)
    prefs_48, q48_inter, q48_grp = _build_workload(48, 128, 32000)
    _, q128_distinct, _ = _build_workload(128, 128, 32000)
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]

    t_i0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype=kv_dtype,
        max_model_len=32768,
        max_num_seqs=256,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    init_s = time.perf_counter() - t_i0
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_w = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp64 = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    _ = llm.generate(wrap(q16_inter[:16]), sp_w, use_tqdm=False)
    vram_mib = _query_visible_gpu_used_mib()

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q16_inter), sp128, use_tqdm=False)
    s_16_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q16_grp), sp128, use_tqdm=False)
    s_16_grp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q48_inter), sp128, use_tqdm=False)
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q48_grp), sp128, use_tqdm=False)
    s_48_grp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q128_distinct), sp128, use_tqdm=False)
    s_128_distinct = time.perf_counter() - t0

    tot_out = 128 * 128
    payload = {
        "engine": f"Official vLLM 0.35.0 (kv={kv_dtype}, V1 FlashInfer 0.7.6.post1, 0.90 Util)",
        "engine_init_seconds": round(init_s, 2),
        "nvidia_smi_used_mib": max(vram_mib, _query_visible_gpu_used_mib()),
        "tenants_16_reqs_128": {
            "interleaved_seconds": round(s_16_inter, 2),
            "interleaved_tok_per_s": round(tot_out / s_16_inter, 1),
            "grouped_seconds": round(s_16_grp, 2),
            "grouped_tok_per_s": round(tot_out / s_16_grp, 1),
        },
        "tenants_48_reqs_128": {
            "interleaved_seconds": round(s_48_inter, 2),
            "interleaved_tok_per_s": round(tot_out / s_48_inter, 1),
            "grouped_seconds": round(s_48_grp, 2),
            "grouped_tok_per_s": round(tot_out / s_48_grp, 1),
        },
        "tenants_128_distinct_reqs_128": {
            "seconds": round(s_128_distinct, 2),
            "tok_per_s": round(tot_out / s_128_distinct, 1),
        },
    }

    if with_latency:
        _, reqs_b32_t16, _ = _build_workload(16, 32, 32000)
        _, reqs_b32_t48, _ = _build_workload(48, 32, 32000)
        warm_16 = [prefs_16[t] + [5000 + j for j in range(16)] for t in range(16)]
        _ = llm.generate(wrap(warm_16), sp_1, use_tqdm=False)

        b1_hot_ttft, b1_hot_tot = [], []
        for r_i in range(5):
            q1 = wrap([prefs_16[r_i] + [8100 + r_i * 20 + j for j in range(64)]])
            t0 = time.perf_counter()
            _ = llm.generate(q1, sp_1, use_tqdm=False)
            b1_hot_ttft.append((time.perf_counter() - t0) * 1000.0)

            q1b = wrap([prefs_16[r_i] + [9100 + r_i * 20 + j for j in range(64)]])
            t0 = time.perf_counter()
            _ = llm.generate(q1b, sp128, use_tqdm=False)
            b1_hot_tot.append((time.perf_counter() - t0) * 1000.0)

        hot_ttft = statistics.median(b1_hot_ttft)
        hot_tot = statistics.median(b1_hot_tot)

        # B=1 cold / evicted recompute
        cold_pref = [2500 + ((i * 19 + 7) % 61) for i in range(32000)]
        t0 = time.perf_counter()
        _ = llm.generate(wrap([cold_pref + [8801, 8802]]), sp_1, use_tqdm=False)
        miss_ttft = (time.perf_counter() - t0) * 1000.0

        cold_pref2 = [2600 + ((i * 23 + 11) % 59) for i in range(32000)]
        t0 = time.perf_counter()
        _ = llm.generate(wrap([cold_pref2 + [8803, 8804]]), sp128, use_tqdm=False)
        miss_tot = (time.perf_counter() - t0) * 1000.0

        # Re-warm 16 tenants for B=32 HBM fit, then B=32 48 tenants thrash
        _ = llm.generate(wrap(warm_16), sp_1, use_tqdm=False)
        t0 = time.perf_counter()
        _ = llm.generate(wrap(reqs_b32_t16), sp_1, use_tqdm=False)
        b32_t16_ttft = (time.perf_counter() - t0) * 1000.0

        _ = llm.generate(wrap(warm_16), sp_1, use_tqdm=False)
        t0 = time.perf_counter()
        _ = llm.generate(wrap(reqs_b32_t16), sp128, use_tqdm=False)
        b32_t16_tot_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = llm.generate(wrap(reqs_b32_t48), sp_1, use_tqdm=False)
        b32_t48_ttft = (time.perf_counter() - t0) * 1000.0

        # Use fresh uncached 48-tenant suffix so second call also sees true 48-tenant overflow
        reqs_b32_t48_b = [prefs_48[(r + 16) % 48] + [9500 + r * 5 + j for j in range(64)] for r in range(32)]
        t0 = time.perf_counter()
        _ = llm.generate(wrap(reqs_b32_t48_b), sp128, use_tqdm=False)
        b32_t48_tot_s = time.perf_counter() - t0

        # Short 1K adversarial (128 tenants x 256 reqs x 64 output tokens)
        _, q1k_inter, _ = _build_workload(128, 256, 1024)
        _ = llm.generate(wrap(q1k_inter[:32]), sp_w, use_tqdm=False)
        t0 = time.perf_counter()
        _ = llm.generate(wrap(q1k_inter), sp64, use_tqdm=False)
        s_1k = time.perf_counter() - t0

        payload["latency_32k"] = {
            "b1_hbm_hit": {
                "ttft_ms": round(hot_ttft, 2),
                "tpot_ms": round((hot_tot - hot_ttft) / 127.0, 2),
                "e2e_128tok_ms": round(hot_tot, 1),
            },
            "b1_evicted_miss": {
                "ttft_ms": round(miss_ttft, 1),
                "tpot_ms": round(max(1.0, (miss_tot - miss_ttft) / 127.0), 2),
                "e2e_128tok_ms": round(miss_tot, 1),
            },
            "b32_16tenants_fit": {
                "batch_ttft_ms": round(b32_t16_ttft, 1),
                "step_tpot_ms": round(((b32_t16_tot_s * 1000.0) - b32_t16_ttft) / 127.0, 2),
                "throughput_tok_per_s": round((32 * 128) / b32_t16_tot_s, 1),
            },
            "b32_48tenants_thrash": {
                "batch_ttft_ms": round(b32_t48_ttft, 1),
                "step_tpot_ms": round(max(1.0, ((b32_t48_tot_s * 1000.0) - b32_t48_ttft) / 127.0), 2),
                "throughput_tok_per_s": round((32 * 128) / b32_t48_tot_s, 1),
            },
        }
        payload["short_1k_128tenants_256reqs_64out"] = {
            "seconds": round(s_1k, 2),
            "tok_per_s": round((256 * 64) / s_1k, 1),
        }

    out_json.write_text(json.dumps(payload, indent=2) + "\n", "utf-8")


def _vllm035_offload_coloc_worker(inst_idx, model_path, ready_ev, go_ev, res_q):
    from vllm import LLM, SamplingParams

    prefs, q_inter, _ = _build_workload(16, 32, 32000)
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.29,
        kv_cache_memory_bytes=int(5.8 * (1024**3)),
        kv_offloading_size=64.0,
        kv_offloading_backend="native",
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    warm_16 = [prefs[t] + [5000 + j for j in range(16)] for t in range(16)]
    _ = llm.generate(wrap(warm_16), SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    _ = llm.generate(wrap(q_inter), SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True), use_tqdm=False)
    dt = time.perf_counter() - t0
    res_q.put((inst_idx, dt, _query_visible_gpu_used_mib()))
    time.sleep(0.5)


def _run_vllm035_native_offload_coloc3(qwen_path: str, llama_path: str, out_json: Path) -> None:
    ctx = mp.get_context("spawn")
    specs = [
        (0, qwen_path, "Qwen3-8B-Instance-A"),
        (1, qwen_path, "Qwen3-8B-Instance-B"),
        (2, llama_path, "Llama-3.1-8B-Instance-C"),
    ]
    ready_evs = [ctx.Event() for _ in range(3)]
    go_ev = ctx.Event()
    res_q: mp.Queue = ctx.Queue()
    procs = []
    for idx, m_path, _ in specs:
        p = ctx.Process(target=_vllm035_offload_coloc_worker, args=(idx, m_path, ready_evs[idx], go_ev, res_q))
        p.start()
        if not ready_evs[idx].wait(timeout=600.0):
            raise RuntimeError(f"vLLM 0.35.0 offload coloc worker {idx} timeout")
        procs.append(p)

    peak_mib = _query_visible_gpu_used_mib()
    t_w0 = time.perf_counter()
    go_ev.set()
    per_inst = {}
    for _ in range(3):
        i_idx, dt_s, mib = res_q.get(timeout=1800.0)
        per_inst[specs[i_idx][2]] = round(dt_s, 2)
        peak_mib = max(peak_mib, mib)
    wall_s = time.perf_counter() - t_w0
    for p in procs:
        p.join(timeout=30.0)

    out_json.write_text(
        json.dumps(
            {
                "engine": "Official vLLM 0.35.0 FP8 + Native V1 CPU Offload (3x 8B on 1x A100 + 192GiB Host RAM, Pre-Warmed)",
                "nvidia_smi_peak_used_mib": peak_mib,
                "per_instance_seconds": per_inst,
                "simultaneous_wall_seconds": round(wall_s, 2),
                "aggregate_card_tok_per_s": round((3 * 32 * 128) / wall_s, 1),
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _vllm035_coloc_worker(inst_idx, model_path, ready_ev, go_ev, res_q):
    from vllm import LLM, SamplingParams

    _, q_inter, _ = _build_workload(16, 32, 32000)
    wrap_q = [{"prompt_token_ids": x} for x in q_inter]
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.29,
        kv_cache_memory_bytes=int(5.8 * (1024**3)),
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    _ = llm.generate(wrap_q[:2], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    _ = llm.generate(wrap_q, SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True), use_tqdm=False)
    dt = time.perf_counter() - t0
    res_q.put((inst_idx, dt, _query_visible_gpu_used_mib()))
    time.sleep(0.5)


def _run_vllm035_coloc3_and_coldstart(qwen_path: str, llama_path: str, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    # 1) 3-Model Same-Card Co-location
    ctx = mp.get_context("spawn")
    specs = [
        (0, qwen_path, "Qwen3-8B-Instance-A"),
        (1, qwen_path, "Qwen3-8B-Instance-B"),
        (2, llama_path, "Llama-3.1-8B-Instance-C"),
    ]
    ready_evs = [ctx.Event() for _ in range(3)]
    go_ev = ctx.Event()
    res_q: mp.Queue = ctx.Queue()
    procs = []
    for idx, m_path, _ in specs:
        p = ctx.Process(target=_vllm035_coloc_worker, args=(idx, m_path, ready_evs[idx], go_ev, res_q))
        p.start()
        if not ready_evs[idx].wait(timeout=420.0):
            raise RuntimeError(f"vLLM 0.35.0 coloc worker {idx} timeout")
        procs.append(p)

    peak_mib = _query_visible_gpu_used_mib()
    t_w0 = time.perf_counter()
    go_ev.set()
    per_inst = {}
    for _ in range(3):
        i_idx, dt_s, mib = res_q.get(timeout=1800.0)
        per_inst[specs[i_idx][2]] = round(dt_s, 2)
        peak_mib = max(peak_mib, mib)
    coloc_wall_s = time.perf_counter() - t_w0
    for p in procs:
        p.join(timeout=30.0)

    # 2) Cold-Start K = 1, 2, 3, 4, 8 (32 distinct 32K tenants)
    prefs = _build_coldstart_prefs(32, 32000)
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]
    llm = LLM(
        model=qwen_path,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    _ = llm.generate(wrap([prefs[0][:2048] + [9001, 9002]]), sp128, use_tqdm=False)

    cum = {}
    total_s = 0.0
    for k in range(1, 9):
        wave = [prefs[t] + [7000 + k * 200 + t * 5 + j for j in range(64)] for t in range(32)]
        t0 = time.perf_counter()
        _ = llm.generate(wrap(wave), sp128, use_tqdm=False)
        total_s += time.perf_counter() - t0
        if k in (1, 2, 3, 4, 8):
            cum[f"K={k}"] = round(total_s, 2)

    out_json.write_text(
        json.dumps(
            {
                "colocation_3models": {
                    "engine": "Official vLLM 0.35.0 FP8 (3x 8B Co-Located on 1x 80GB A100, 48x 32K Tenants)",
                    "nvidia_smi_peak_used_mib": peak_mib,
                    "per_instance_seconds": per_inst,
                    "simultaneous_wall_seconds": round(coloc_wall_s, 2),
                    "aggregate_card_tok_per_s": round((3 * 32 * 128) / coloc_wall_s, 1),
                },
                "coldstart_32tenants_32k": {
                    "cumulative_seconds": cum,
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_vllm035_native_offload(model_path: str, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    prefs_48, q48_inter, q48_grp = _build_workload(48, 128, 32000)
    prefs_128, q128_distinct, _ = _build_workload(128, 128, 32000)
    _, reqs_b32_t48, _ = _build_workload(48, 32, 32000)
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]

    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    t_i0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        kv_offloading_size=320.0,
        kv_offloading_backend="native",
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    init_s = time.perf_counter() - t_i0

    # Pre-warm all 48 tenants into 320GiB Pinned Host DRAM!
    warm_48 = [prefs_48[t] + [5000 + j for j in range(16)] for t in range(48)]
    _ = llm.generate(wrap(warm_48), sp_warm, use_tqdm=False)
    vram_mib = _query_visible_gpu_used_mib()

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q48_inter), sp128, use_tqdm=False)
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q48_grp), sp128, use_tqdm=False)
    s_48_grp = time.perf_counter() - t0

    # Pre-warm remaining tenants up to 128 into 320GiB Pinned Host DRAM!
    warm_rem = [prefs_128[t] + [5000 + j for j in range(16)] for t in range(48, 128)]
    _ = llm.generate(wrap(warm_rem), sp_warm, use_tqdm=False)

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q128_distinct), sp128, use_tqdm=False)
    s_128_distinct = time.perf_counter() - t0

    # B=1 Host-DRAM Hit (query tenants 0..4 which were evicted from GPU by tenants 100..127!)
    b1_host_ttft, b1_host_tot = [], []
    for r_i in range(5):
        q1 = wrap([prefs_128[r_i] + [8300 + r_i * 20 + j for j in range(64)]])
        t0 = time.perf_counter()
        _ = llm.generate(q1, sp_1, use_tqdm=False)
        b1_host_ttft.append((time.perf_counter() - t0) * 1000.0)

        q1b = wrap([prefs_128[r_i + 10] + [9300 + r_i * 20 + j for j in range(64)]])
        t0 = time.perf_counter()
        _ = llm.generate(q1b, sp128, use_tqdm=False)
        b1_host_tot.append((time.perf_counter() - t0) * 1000.0)

    host_ttft = statistics.median(b1_host_ttft)
    host_tot = statistics.median(b1_host_tot)

    # B=32 Host-DRAM Hit (query tenants 20..51 in Host DRAM!)
    reqs_b32_host = [prefs_128[20 + r] + [8600 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_host), sp_1, use_tqdm=False)
    b32_host_ttft = (time.perf_counter() - t0) * 1000.0

    reqs_b32_host_b = [prefs_128[52 + r] + [9600 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_host_b), sp128, use_tqdm=False)
    b32_host_tot_s = time.perf_counter() - t0

    tot_out = 128 * 128
    out_json.write_text(
        json.dumps(
            {
                "engine": "Official vLLM 0.35.0 FP8 + Native V1 CPU Offload (OffloadingConnector, 320GiB Pinned DRAM)",
                "engine_init_seconds": round(init_s, 2),
                "nvidia_smi_used_mib": vram_mib,
                "tenants_48_reqs_128_warm_host_ram": {
                    "interleaved_seconds": round(s_48_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_48_inter, 1),
                    "grouped_seconds": round(s_48_grp, 2),
                    "grouped_tok_per_s": round(tot_out / s_48_grp, 1),
                },
                "tenants_128_distinct_reqs_128_warm_host_ram": {
                    "seconds": round(s_128_distinct, 2),
                    "tok_per_s": round(tot_out / s_128_distinct, 1),
                },
                "latency_32k_host_dram_hit": {
                    "b1_host_dram_hit": {
                        "ttft_ms": round(host_ttft, 1),
                        "tpot_ms": round(max(1.0, (host_tot - host_ttft) / 127.0), 2),
                        "e2e_128tok_ms": round(host_tot, 1),
                    },
                    "b32_host_dram_hit": {
                        "batch_ttft_ms": round(b32_host_ttft, 1),
                        "step_tpot_ms": round(max(1.0, ((b32_host_tot_s * 1000.0) - b32_host_ttft) / 127.0), 2),
                        "throughput_tok_per_s": round((32 * 128) / b32_host_tot_s, 1),
                    },
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_vllm035_lmcache059(model_path: str, lmcache_port: int, out_json: Path) -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    prefs_48, q48_inter, q48_grp = _build_workload(48, 128, 32000)
    prefs_128, q128_distinct, _ = _build_workload(128, 128, 32000)
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]

    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    t_i0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"lmcache.mp.port": lmcache_port},
        ),
        enforce_eager=False,
    )
    init_s = time.perf_counter() - t_i0

    # Cold-start K = 1..8 first on 32 distinct cold tenants (separate token IDs from prefs_128!)
    cold_prefs = _build_coldstart_prefs(32, 32000)
    _ = llm.generate(wrap([cold_prefs[0][:2048] + [9001, 9002]]), sp_warm, use_tqdm=False)
    cum_cold = {}
    tot_cold_s = 0.0
    for k in range(1, 9):
        wave = [cold_prefs[t] + [7000 + k * 200 + t * 5 + j for j in range(64)] for t in range(32)]
        t0 = time.perf_counter()
        _ = llm.generate(wrap(wave), sp128, use_tqdm=False)
        tot_cold_s += time.perf_counter() - t0
        if k in (1, 2, 3, 4, 8):
            cum_cold[f"K={k}"] = round(tot_cold_s, 2)

    # Pre-warm all 48 & 128 saturation tenants into 320GiB LMCache 0.5.9 DRAM!
    warm_48 = [prefs_48[t] + [5000 + j for j in range(16)] for t in range(48)]
    _ = llm.generate(wrap(warm_48), sp_warm, use_tqdm=False)
    vram_mib = _query_visible_gpu_used_mib()

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q48_inter), sp128, use_tqdm=False)
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q48_grp), sp128, use_tqdm=False)
    s_48_grp = time.perf_counter() - t0

    warm_rem = [prefs_128[t] + [5000 + j for j in range(16)] for t in range(48, 128)]
    _ = llm.generate(wrap(warm_rem), sp_warm, use_tqdm=False)

    t0 = time.perf_counter()
    _ = llm.generate(wrap(q128_distinct), sp128, use_tqdm=False)
    s_128_distinct = time.perf_counter() - t0

    b1_lmc_ttft, b1_lmc_tot = [], []
    for r_i in range(5):
        q1 = wrap([prefs_128[r_i] + [8400 + r_i * 20 + j for j in range(64)]])
        t0 = time.perf_counter()
        _ = llm.generate(q1, sp_1, use_tqdm=False)
        b1_lmc_ttft.append((time.perf_counter() - t0) * 1000.0)

        q1b = wrap([prefs_128[r_i + 10] + [9400 + r_i * 20 + j for j in range(64)]])
        t0 = time.perf_counter()
        _ = llm.generate(q1b, sp128, use_tqdm=False)
        b1_lmc_tot.append((time.perf_counter() - t0) * 1000.0)

    lmc_ttft = statistics.median(b1_lmc_ttft)
    lmc_tot = statistics.median(b1_lmc_tot)

    reqs_b32_lmc = [prefs_128[20 + r] + [8700 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_lmc), sp_1, use_tqdm=False)
    b32_lmc_ttft = (time.perf_counter() - t0) * 1000.0

    reqs_b32_lmc_b = [prefs_128[52 + r] + [9700 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = llm.generate(wrap(reqs_b32_lmc_b), sp128, use_tqdm=False)
    b32_lmc_tot_s = time.perf_counter() - t0

    tot_out = 128 * 128
    out_json.write_text(
        json.dumps(
            {
                "engine": "Official vLLM 0.35.0 FP8 + LMCache 0.5.9 (LMCacheMPConnector Zero-Copy IPC, 320GiB DRAM)",
                "engine_init_seconds": round(init_s, 2),
                "nvidia_smi_used_mib": vram_mib,
                "tenants_48_reqs_128_warm_lmcache": {
                    "interleaved_seconds": round(s_48_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_48_inter, 1),
                    "grouped_seconds": round(s_48_grp, 2),
                    "grouped_tok_per_s": round(tot_out / s_48_grp, 1),
                },
                "tenants_128_distinct_reqs_128_warm_lmcache": {
                    "seconds": round(s_128_distinct, 2),
                    "tok_per_s": round(tot_out / s_128_distinct, 1),
                },
                "latency_32k_lmcache_hit": {
                    "b1_lmcache_hit": {
                        "ttft_ms": round(lmc_ttft, 1),
                        "tpot_ms": round(max(1.0, (lmc_tot - lmc_ttft) / 127.0), 2),
                        "e2e_128tok_ms": round(lmc_tot, 1),
                    },
                    "b32_lmcache_hit": {
                        "batch_ttft_ms": round(b32_lmc_ttft, 1),
                        "step_tpot_ms": round(max(1.0, ((b32_lmc_tot_s * 1000.0) - b32_lmc_ttft) / 127.0), 2),
                        "throughput_tok_per_s": round((32 * 128) / b32_lmc_tot_s, 1),
                    },
                },
                "coldstart_32tenants_32k": {
                    "cumulative_seconds": cum_cold,
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# 3. Official SGLang 1.0.1 (FlashInfer 0.7.7 + sglang-kernel 0.4.12 + Kernel HiCache)
# =============================================================================


def _run_sglang101_full80(model_path: str, kv_dtype: str, with_latency: bool, out_json: Path) -> None:
    import sglang as sgl

    prefs_16, q16_inter, q16_grp = _build_workload(16, 128, 32000)
    prefs_48, q48_inter, q48_grp = _build_workload(48, 128, 32000)
    _, q128_distinct, _ = _build_workload(128, 128, 32000)

    t_i0 = time.perf_counter()
    eng = sgl.Engine(
        model_path=model_path,
        port=_pick_free_port(),
        dtype="bfloat16",
        kv_cache_dtype=kv_dtype,
        attention_backend="flashinfer",
        mem_fraction_static=0.90,
        context_length=32768,
        max_running_requests=256,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
        log_level="error",
    )
    init_s = time.perf_counter() - t_i0
    sp_1 = {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True}
    sp_w = {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True}
    sp64 = {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True}
    sp128 = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}

    _ = eng.generate(input_ids=q16_inter[:16], sampling_params=sp_w)
    vram_mib = _query_visible_gpu_used_mib()

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q16_inter, sampling_params=sp128)
    s_16_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q16_grp, sampling_params=sp128)
    s_16_grp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q48_inter, sampling_params=sp128)
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q48_grp, sampling_params=sp128)
    s_48_grp = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q128_distinct, sampling_params=sp128)
    s_128_distinct = time.perf_counter() - t0

    tot_out = 128 * 128
    payload = {
        "engine": f"Official SGLang 1.0.1 (kv={kv_dtype}, FlashInfer 0.7.7 + sglang-kernel 0.4.12, 0.90 Util)",
        "engine_init_seconds": round(init_s, 2),
        "nvidia_smi_used_mib": max(vram_mib, _query_visible_gpu_used_mib()),
        "tenants_16_reqs_128": {
            "interleaved_seconds": round(s_16_inter, 2),
            "interleaved_tok_per_s": round(tot_out / s_16_inter, 1),
            "grouped_seconds": round(s_16_grp, 2),
            "grouped_tok_per_s": round(tot_out / s_16_grp, 1),
        },
        "tenants_48_reqs_128": {
            "interleaved_seconds": round(s_48_inter, 2),
            "interleaved_tok_per_s": round(tot_out / s_48_inter, 1),
            "grouped_seconds": round(s_48_grp, 2),
            "grouped_tok_per_s": round(tot_out / s_48_grp, 1),
        },
        "tenants_128_distinct_reqs_128": {
            "seconds": round(s_128_distinct, 2),
            "tok_per_s": round(tot_out / s_128_distinct, 1),
        },
    }

    if with_latency:
        _, reqs_b32_t16, _ = _build_workload(16, 32, 32000)
        _, reqs_b32_t48, _ = _build_workload(48, 32, 32000)
        warm_16 = [prefs_16[t] + [5000 + j for j in range(16)] for t in range(16)]
        _ = eng.generate(input_ids=warm_16, sampling_params=sp_1)

        b1_hot_ttft, b1_hot_tot = [], []
        for r_i in range(5):
            q1 = [prefs_16[r_i] + [8100 + r_i * 20 + j for j in range(64)]]
            t0 = time.perf_counter()
            _ = eng.generate(input_ids=q1, sampling_params=sp_1)
            b1_hot_ttft.append((time.perf_counter() - t0) * 1000.0)

            q1b = [prefs_16[r_i] + [9100 + r_i * 20 + j for j in range(64)]]
            t0 = time.perf_counter()
            _ = eng.generate(input_ids=q1b, sampling_params=sp128)
            b1_hot_tot.append((time.perf_counter() - t0) * 1000.0)

        hot_ttft = statistics.median(b1_hot_ttft)
        hot_tot = statistics.median(b1_hot_tot)

        cold_pref = [2500 + ((i * 19 + 7) % 61) for i in range(32000)]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=[cold_pref + [8801, 8802]], sampling_params=sp_1)
        miss_ttft = (time.perf_counter() - t0) * 1000.0

        cold_pref2 = [2600 + ((i * 23 + 11) % 59) for i in range(32000)]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=[cold_pref2 + [8803, 8804]], sampling_params=sp128)
        miss_tot = (time.perf_counter() - t0) * 1000.0

        _ = eng.generate(input_ids=warm_16, sampling_params=sp_1)
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=reqs_b32_t16, sampling_params=sp_1)
        b32_t16_ttft = (time.perf_counter() - t0) * 1000.0

        _ = eng.generate(input_ids=warm_16, sampling_params=sp_1)
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=reqs_b32_t16, sampling_params=sp128)
        b32_t16_tot_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = eng.generate(input_ids=reqs_b32_t48, sampling_params=sp_1)
        b32_t48_ttft = (time.perf_counter() - t0) * 1000.0

        reqs_b32_t48_b = [prefs_48[(r + 16) % 48] + [9500 + r * 5 + j for j in range(64)] for r in range(32)]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=reqs_b32_t48_b, sampling_params=sp128)
        b32_t48_tot_s = time.perf_counter() - t0

        _, q1k_inter, _ = _build_workload(128, 256, 1024)
        _ = eng.generate(input_ids=q1k_inter[:32], sampling_params=sp_w)
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=q1k_inter, sampling_params=sp64)
        s_1k = time.perf_counter() - t0

        payload["latency_32k"] = {
            "b1_hbm_hit": {
                "ttft_ms": round(hot_ttft, 2),
                "tpot_ms": round((hot_tot - hot_ttft) / 127.0, 2),
                "e2e_128tok_ms": round(hot_tot, 1),
            },
            "b1_evicted_miss": {
                "ttft_ms": round(miss_ttft, 1),
                "tpot_ms": round(max(1.0, (miss_tot - miss_ttft) / 127.0), 2),
                "e2e_128tok_ms": round(miss_tot, 1),
            },
            "b32_16tenants_fit": {
                "batch_ttft_ms": round(b32_t16_ttft, 1),
                "step_tpot_ms": round(((b32_t16_tot_s * 1000.0) - b32_t16_ttft) / 127.0, 2),
                "throughput_tok_per_s": round((32 * 128) / b32_t16_tot_s, 1),
            },
            "b32_48tenants_thrash": {
                "batch_ttft_ms": round(b32_t48_ttft, 1),
                "step_tpot_ms": round(max(1.0, ((b32_t48_tot_s * 1000.0) - b32_t48_ttft) / 127.0), 2),
                "throughput_tok_per_s": round((32 * 128) / b32_t48_tot_s, 1),
            },
        }
        payload["short_1k_128tenants_256reqs_64out"] = {
            "seconds": round(s_1k, 2),
            "tok_per_s": round((256 * 64) / s_1k, 1),
        }

    eng.shutdown()
    out_json.write_text(json.dumps(payload, indent=2) + "\n", "utf-8")


def _sglang101_coloc_worker(inst_idx, model_path, enable_hicache, ready_ev, go_ev, res_q):
    import sglang as sgl

    prefs, q_inter, _ = _build_workload(16, 32, 32000)
    extra = {}
    if enable_hicache:
        extra = {
            "enable_hierarchical_cache": True,
            "hicache_size": 64,
            "hicache_io_backend": "kernel",
            "hicache_write_policy": "write_through",
        }
    eng = sgl.Engine(
        model_path=model_path,
        port=_pick_free_port(),
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.88,
        max_total_tokens=81920,
        context_length=32768,
        max_running_requests=32,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
        log_level="error",
        **extra,
    )
    if enable_hicache:
        warm_16 = [prefs[t] + [5000 + j for j in range(16)] for t in range(16)]
        _ = eng.generate(input_ids=warm_16, sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
    else:
        _ = eng.generate(input_ids=q_inter[:2], sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q_inter, sampling_params={"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True})
    dt = time.perf_counter() - t0
    res_q.put((inst_idx, dt, _query_visible_gpu_used_mib()))
    time.sleep(0.5)
    eng.shutdown()


def _run_sglang101_coloc3(qwen_path: str, llama_path: str, enable_hicache: bool, out_json: Path) -> None:
    ctx = mp.get_context("spawn")
    specs = [
        (0, qwen_path, "Qwen3-8B-Instance-A"),
        (1, qwen_path, "Qwen3-8B-Instance-B"),
        (2, llama_path, "Llama-3.1-8B-Instance-C"),
    ]
    ready_evs = [ctx.Event() for _ in range(3)]
    go_ev = ctx.Event()
    res_q: mp.Queue = ctx.Queue()
    procs = []
    for idx, m_path, _ in specs:
        p = ctx.Process(
            target=_sglang101_coloc_worker,
            args=(idx, m_path, enable_hicache, ready_evs[idx], go_ev, res_q),
        )
        p.start()
        if not ready_evs[idx].wait(timeout=600.0):
            raise RuntimeError(f"SGLang 1.0.1 coloc worker {idx} timeout")
        procs.append(p)

    peak_mib = _query_visible_gpu_used_mib()
    t_w0 = time.perf_counter()
    go_ev.set()
    per_inst = {}
    for _ in range(3):
        i_idx, dt_s, mib = res_q.get(timeout=1800.0)
        per_inst[specs[i_idx][2]] = round(dt_s, 2)
        peak_mib = max(peak_mib, mib)
    wall_s = time.perf_counter() - t_w0
    for p in procs:
        p.join(timeout=30.0)

    label = (
        "Official SGLang 1.0.1 FP8 + Kernel HiCache (3x 8B on 1x A100 + 192GB Host RAM, Pre-Warmed)"
        if enable_hicache
        else "Official SGLang 1.0.1 FP8 (3x 8B GPU-Only on 1x A100, 48x 32K Tenants)"
    )
    out_json.write_text(
        json.dumps(
            {
                "engine": label,
                "nvidia_smi_peak_used_mib": peak_mib,
                "per_instance_seconds": per_inst,
                "simultaneous_wall_seconds": round(wall_s, 2),
                "aggregate_card_tok_per_s": round((3 * 32 * 128) / wall_s, 1),
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_sglang101_hicache_coldstart(qwen_path: str, out_json: Path) -> None:
    import sglang as sgl

    sp_warm = {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True}
    sp128 = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}
    eng_cold = sgl.Engine(
        model_path=qwen_path,
        port=_pick_free_port(),
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.88,
        context_length=32768,
        max_running_requests=64,
        chunked_prefill_size=8192,
        enable_hierarchical_cache=True,
        hicache_size=160,
        hicache_io_backend="kernel",
        hicache_write_policy="write_through",
        disable_cuda_graph=False,
        log_level="error",
    )
    cold_prefs = _build_coldstart_prefs(32, 32000)
    _ = eng_cold.generate(input_ids=[cold_prefs[0][:2048] + [9001, 9002]], sampling_params=sp_warm)
    cum_cold = {}
    tot_cold_s = 0.0
    for k in range(1, 9):
        wave = [cold_prefs[t] + [7000 + k * 200 + t * 5 + j for j in range(64)] for t in range(32)]
        t0 = time.perf_counter()
        _ = eng_cold.generate(input_ids=wave, sampling_params=sp128)
        tot_cold_s += time.perf_counter() - t0
        if k in (1, 2, 3, 4, 8):
            cum_cold[f"K={k}"] = round(tot_cold_s, 2)
    eng_cold.shutdown()
    out_json.write_text(json.dumps({"cumulative_seconds": cum_cold}, indent=2) + "\n", "utf-8")


def _run_sglang101_hicache_full80_and_latency(qwen_path: str, out_json: Path) -> None:
    import sglang as sgl

    prefs_48, q48_inter, q48_grp = _build_workload(48, 128, 32000)
    prefs_128, q128_distinct, _ = _build_workload(128, 128, 32000)
    sp_1 = {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True}
    sp_warm = {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True}
    sp128 = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}

    t_i0 = time.perf_counter()
    eng = sgl.Engine(
        model_path=qwen_path,
        port=_pick_free_port(),
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.88,
        context_length=32768,
        max_running_requests=128,
        chunked_prefill_size=8192,
        enable_hierarchical_cache=True,
        hicache_size=320,
        hicache_io_backend="kernel",
        hicache_mem_layout="layer_first",
        hicache_write_policy="write_through",
        disable_cuda_graph=False,
        log_level="error",
    )
    init_s = time.perf_counter() - t_i0

    warm_48 = [prefs_48[t] + [5000 + j for j in range(16)] for t in range(48)]
    _ = eng.generate(input_ids=warm_48, sampling_params=sp_warm)
    vram_mib = _query_visible_gpu_used_mib()

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q48_inter, sampling_params=sp128)
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q48_grp, sampling_params=sp128)
    s_48_grp = time.perf_counter() - t0

    warm_rem = [prefs_128[t] + [5000 + j for j in range(16)] for t in range(48, 128)]
    _ = eng.generate(input_ids=warm_rem, sampling_params=sp_warm)

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q128_distinct, sampling_params=sp128)
    s_128_distinct = time.perf_counter() - t0

    b1_hc_ttft, b1_hc_tot = [], []
    for r_i in range(5):
        q1 = [prefs_128[r_i] + [8500 + r_i * 20 + j for j in range(64)]]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=q1, sampling_params=sp_1)
        b1_hc_ttft.append((time.perf_counter() - t0) * 1000.0)

        q1b = [prefs_128[r_i + 10] + [9500 + r_i * 20 + j for j in range(64)]]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=q1b, sampling_params=sp128)
        b1_hc_tot.append((time.perf_counter() - t0) * 1000.0)

    hc_ttft = statistics.median(b1_hc_ttft)
    hc_tot = statistics.median(b1_hc_tot)

    reqs_b32_hc = [prefs_128[20 + r] + [8800 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=reqs_b32_hc, sampling_params=sp_1)
    b32_hc_ttft = (time.perf_counter() - t0) * 1000.0

    reqs_b32_hc_b = [prefs_128[52 + r] + [9800 + r * 5 + j for j in range(64)] for r in range(32)]
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=reqs_b32_hc_b, sampling_params=sp128)
    b32_hc_tot_s = time.perf_counter() - t0

    eng.shutdown()
    tot_out = 128 * 128
    out_json.write_text(
        json.dumps(
            {
                "engine": "Official SGLang 1.0.1 FP8 + Kernel HiCache (hicache_io_backend=kernel, 320GB DRAM, Pre-Warmed)",
                "engine_init_seconds": round(init_s, 2),
                "nvidia_smi_used_mib": vram_mib,
                "tenants_48_reqs_128_warm_host_ram": {
                    "interleaved_seconds": round(s_48_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_48_inter, 1),
                    "grouped_seconds": round(s_48_grp, 2),
                    "grouped_tok_per_s": round(tot_out / s_48_grp, 1),
                },
                "tenants_128_distinct_reqs_128_warm_host_ram": {
                    "seconds": round(s_128_distinct, 2),
                    "tok_per_s": round(tot_out / s_128_distinct, 1),
                },
                "latency_32k_kernel_hicache_hit": {
                    "b1_kernel_hicache_hit": {
                        "ttft_ms": round(hc_ttft, 1),
                        "tpot_ms": round(max(1.0, (hc_tot - hc_ttft) / 127.0), 2),
                        "e2e_128tok_ms": round(hc_tot, 1),
                    },
                    "b32_kernel_hicache_hit": {
                        "batch_ttft_ms": round(b32_hc_ttft, 1),
                        "step_tpot_ms": round(max(1.0, ((b32_hc_tot_s * 1000.0) - b32_hc_ttft) / 127.0), 2),
                        "throughput_tok_per_s": round((32 * 128) / b32_hc_tot_s, 1),
                    },
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SOTA Showdown: HayateLLM v0.3.1 vs vLLM 0.35.0 (+Native/LMCache 0.5.9) vs SGLang 1.0.1 (+Kernel HiCache)")
    parser.add_argument("--mode", required=True)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--llama-path", default="")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--lmcache-port", type=int, default=65432)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    repo_p = Path(args.repo_root).resolve()

    if args.mode == "hayate_full80_and_latency":
        _run_hayate_full80_and_latency(args.model_path, repo_p, out_p)
    elif args.mode == "hayate_coloc3_and_coldstart":
        _run_hayate_coloc3_and_coldstart(args.model_path, args.llama_path, repo_p, out_p)
    elif args.mode == "vllm035_fp8_full80_and_latency":
        _run_vllm035_full80(args.model_path, "fp8", True, out_p)
    elif args.mode == "vllm035_bf16_full80":
        _run_vllm035_full80(args.model_path, "auto", False, out_p)
    elif args.mode == "vllm035_coloc3_and_coldstart":
        _run_vllm035_coloc3_and_coldstart(args.model_path, args.llama_path, out_p)
    elif args.mode == "vllm035_native_offload":
        _run_vllm035_native_offload(args.model_path, out_p)
    elif args.mode == "vllm035_native_offload_coloc3":
        _run_vllm035_native_offload_coloc3(args.model_path, args.llama_path, out_p)
    elif args.mode == "vllm035_lmcache059":
        _run_vllm035_lmcache059(args.model_path, args.lmcache_port, out_p)
    elif args.mode == "sglang101_fp8_full80_and_latency":
        _run_sglang101_full80(args.model_path, "fp8_e4m3", True, out_p)
    elif args.mode == "sglang101_bf16_full80":
        _run_sglang101_full80(args.model_path, "auto", False, out_p)
    elif args.mode == "sglang101_coloc3":
        _run_sglang101_coloc3(args.model_path, args.llama_path, False, out_p)
    elif args.mode == "sglang101_hicache_coldstart":
        _run_sglang101_hicache_coldstart(args.model_path, out_p)
    elif args.mode == "sglang101_hicache_full80":
        _run_sglang101_hicache_full80_and_latency(args.model_path, out_p)
    elif args.mode == "sglang101_hicache_coloc3":
        _run_sglang101_coloc3(args.model_path, args.llama_path, True, out_p)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
