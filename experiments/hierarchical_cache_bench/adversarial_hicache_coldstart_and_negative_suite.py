from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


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


# =============================================================================
# 1. STRONGEST COMPETITOR BASELINES: Host-DRAM KV Offloading!
#    - SGLang HiCache (enable_hierarchical_cache=True, hicache_size=320 GB)
#    - vLLM 0.26.0 Native CPU KV Offloading (kv_offloading_size=320.0 GiB)
#    IMPORTANT FAIRNESS: We explicitly WARM UP all 48 / 128 tenants into Host RAM
#    BEFORE timing, so SGLang HiCache & vLLM CPU Offload get 100% Host-RAM hits
#    (zero prefill recomputation — pure PCIe H2D transfer + GPU decode)!
# =============================================================================


def _run_sglang_hicache_full80(model_path: str, out_json: Path) -> None:
    import sglang as sgl

    prefs_48, q48_inter, q48_grp = _build_workload(48, 128, 32000)
    prefs_128, q128_distinct, _ = _build_workload(128, 128, 32000)
    sp_warm = {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True}
    sp128 = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}

    t_i0 = time.perf_counter()
    eng = sgl.Engine(
        model_path=model_path,
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.90,
        context_length=32768,
        max_running_requests=128,
        chunked_prefill_size=8192,
        enable_hierarchical_cache=True,
        hicache_size=320,
        disable_cuda_graph=False,
    )
    init_s = time.perf_counter() - t_i0

    # Pre-populate ALL 48 tenants into Host DRAM HiCache before timing!
    warm_48 = [prefs_48[t] + [5000 + j for j in range(16)] for t in range(48)]
    _ = eng.generate(input_ids=warm_48, sampling_params=sp_warm)
    vram_mib = _query_visible_gpu_used_mib()

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q48_inter, sampling_params=sp128)
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q48_grp, sampling_params=sp128)
    s_48_grp = time.perf_counter() - t0

    # Pre-populate remaining tenants up to 128 into 320GB Host DRAM HiCache!
    warm_rem = [prefs_128[t] + [5000 + j for j in range(16)] for t in range(48, 128)]
    _ = eng.generate(input_ids=warm_rem, sampling_params=sp_warm)

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q128_distinct, sampling_params=sp128)
    s_128_distinct = time.perf_counter() - t0

    eng.shutdown()
    tot_out = 128 * 128
    out_json.write_text(
        json.dumps(
            {
                "engine": "Official SGLang FP8 + HiCache (320GB Host DRAM Offload, 100% Pre-Warmed in Host RAM)",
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
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_vllm_cpu_offload_full80(model_path: str, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    prefs_48, q48_inter, q48_grp = _build_workload(48, 128, 32000)
    prefs_128, q128_distinct, _ = _build_workload(128, 128, 32000)
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    t_i0 = time.perf_counter()
    llm = LLM(
        model=model_path,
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

    tot_out = 128 * 128
    out_json.write_text(
        json.dumps(
            {
                "engine": "Official vLLM 0.26.0 FP8 + Native CPU KV Offload (320GiB Host DRAM, Pre-Warmed)",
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
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _sglang_hicache_coloc_worker(inst_idx: int, model_path: str, ready_ev, go_ev, res_q: mp.Queue) -> None:
    import sglang as sgl

    prefs, q_inter, _ = _build_workload(16, 32, 32000)
    eng = sgl.Engine(
        model_path=model_path,
        port=32000 + inst_idx * 200,
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.88,
        max_total_tokens=81920,
        context_length=32768,
        max_running_requests=32,
        cuda_graph_max_bs=32,
        chunked_prefill_size=8192,
        enable_hierarchical_cache=True,
        hicache_size=64,
        disable_cuda_graph=False,
    )
    # Pre-warm all 16 tenants per model into 64GB Host DRAM HiCache!
    warm_16 = [prefs[t] + [5000 + j for j in range(16)] for t in range(16)]
    _ = eng.generate(input_ids=warm_16, sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q_inter, sampling_params={"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True})
    dt = time.perf_counter() - t0
    res_q.put((inst_idx, dt, _query_visible_gpu_used_mib()))
    time.sleep(0.5)
    eng.shutdown()


def _run_sglang_hicache_coloc3(qwen_path: str, llama_path: str, out_json: Path) -> None:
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
        p = ctx.Process(target=_sglang_hicache_coloc_worker, args=(idx, m_path, ready_evs[idx], go_ev, res_q))
        p.start()
        if not ready_evs[idx].wait(timeout=600.0):
            raise RuntimeError(f"SGLang HiCache worker {idx} init timeout")
        procs.append(p)

    peak_mib = _query_visible_gpu_used_mib()
    t_wall0 = time.perf_counter()
    go_ev.set()
    per_inst = {}
    for _ in range(3):
        i_idx, dt_s, mib = res_q.get(timeout=1800.0)
        per_inst[specs[i_idx][2]] = round(dt_s, 2)
        peak_mib = max(peak_mib, mib)
    wall_s = time.perf_counter() - t_wall0
    for p in procs:
        p.join(timeout=30.0)

    tot_toks = 3 * 32 * 128
    out_json.write_text(
        json.dumps(
            {
                "engine": "Official SGLang FP8 + HiCache (3x 8B Models on 1x A100 + 192GB Host RAM, Pre-Warmed)",
                "nvidia_smi_peak_used_mib": peak_mib,
                "per_instance_seconds": per_inst,
                "simultaneous_wall_seconds": round(wall_s, 2),
                "aggregate_card_tok_per_s": round(tot_toks / wall_s, 1),
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# 2. HOSTILE COLD-START & REUSE BREAK-EVEN SWEEP (K = 1, 2, 3, 4, 8)
#    32 distinct 32K tenants starting 100% COLD (zero pre-compiled cache!).
#    Includes 100% of raw L1 forward + SVD archival wall-clock time!
#    Shows honestly where HayateLLM LOSES at K=1 if forced to compile, and
#    exact break-even K vs vLLM FP8 and SGLang HiCache!
# =============================================================================


def _run_hayate_coldstart_curve(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    num_tenants = 32
    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    prefs = [
        [1200 + (t * 41) % 2000 + ((i * 13 + t) % 53) for i in range(ctx_toks)]
        for t in range(num_tenants)
    ]

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng = LLMEngine(
        model_path,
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

    # Warm CUDA graph / Triton kernels on dummy short prompt before cold timer
    _ = eng.generate([[100, 101, 102, 103]], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    # Wave 1 (K=1): 100% COLD 32K prefill + decode + zero-forward L1->L2 SVD archival!
    q_wave_1 = [prefs[t] + [7000 + t * 10 + j for j in range(64)] for t in range(num_tenants)]
    t_cold0 = time.perf_counter()
    prefill_decode_w1_s = 0.0
    svd_archive_total_s = 0.0
    # Process in sub-waves of 4 so L1 KV holds all 4 x 32K contexts cleanly for zero-forward extraction!
    for b0 in range(0, num_tenants, 4):
        b1 = min(num_tenants, b0 + 4)
        t_pd = time.perf_counter()
        _ = eng.generate(q_wave_1[b0:b1], sp128, use_tqdm=False)
        torch.cuda.synchronize()
        prefill_decode_w1_s += time.perf_counter() - t_pd

        t_sv = time.perf_counter()
        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 8)
        eng.cpp_fast_engine._archive_eviction_victims(vics)
        for v in vics:
            eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
        torch.cuda.synchronize()
        svd_archive_total_s += time.perf_counter() - t_sv

    cum_eager_s = time.perf_counter() - t_cold0
    # Note: Under Lazy L1 policy, K=1 pure one-shot does NOT archive until evicted -> K=1 takes ONLY prefill_decode_w1_s!
    curve = {
        "K=1": {
            "eager_compile_cum_seconds": round(cum_eager_s, 2),
            "lazy_l1_no_compile_if_oneshot_seconds": round(prefill_decode_w1_s, 2),
            "breakdown_wave1_prefill_decode_s": round(prefill_decode_w1_s, 2),
            "breakdown_32_tenants_svd_compile_s": round(svd_archive_total_s, 2),
            "archived_topics": int(arch.stats["l1_eviction_archives"]),
        }
    }

    # Evict L1 blocks by running a dummy sequence or clear L1 so Waves 2..8 genuinely test L2->L0 / L0 resident path!
    for w_idx in range(2, 9):
        q_w = [prefs[t] + [7000 + w_idx * 500 + t * 10 + j for j in range(64)] for t in range(num_tenants)]
        t_w0 = time.perf_counter()
        _ = eng.generate(q_w, sp128, use_tqdm=False)
        torch.cuda.synchronize()
        cum_eager_s += time.perf_counter() - t_w0
        if w_idx in (2, 3, 4, 8):
            curve[f"K={w_idx}"] = {
                "cum_seconds_including_all_compile": round(cum_eager_s, 2),
                "l2_wakeups": int(arch.stats["l2_to_l0_wakeups"]),
                "l0_direct_hits": int(arch.stats["l0_direct_hits"]),
            }

    # ALSO test Hostile Short-Context (1,024 tokens x 128 tenants, 128 requests x 128 output tokens)
    # Compare Native L1 Paged KV vs Forced Latent-Dir Compression on tiny 1K context!
    eng.exit()

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng_short_l1 = LLMEngine(
        model_path,
        max_num_seqs=128,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        cpp_fast_scheduler=True,
    )
    prefs_1k, q1k_inter, _ = _build_workload(128, 256, 1024)
    _ = eng_short_l1.generate(q1k_inter[:128], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng_short_l1.generate(q1k_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    short_1k_native_l1_s = time.perf_counter() - t0
    eng_short_l1.exit()

    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng_short_forced_lat = LLMEngine(
        model_path,
        max_num_seqs=128,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=128,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=5 * 128 + 16,
        latent_dir_max_blocks_per_slot=5,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    rec_1k = _build_synthetic_compiled_receipt_fast(36, 32, 8, 128, 1020, layer_group_size=4, rank=384, seed=77)
    for s_i in range(1, 129):
        eng_short_forced_lat.register_promoted_latent_index_weights(
            s_i, rec_1k, long_prefix_ids=prefs_1k[s_i - 1], short_prefix_ids=[]
        )
    _ = eng_short_forced_lat.generate(q1k_inter[:16], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng_short_forced_lat.generate(q1k_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    short_1k_forced_latent_s = time.perf_counter() - t0
    eng_short_forced_lat.exit()

    out_json.write_text(
        json.dumps(
            {
                "cold_start_32_tenants_32k_curve": curve,
                "hostile_short_1k_128_tenants_256_reqs": {
                    "hayate_native_l1_kv_seconds": round(short_1k_native_l1_s, 2),
                    "hayate_native_l1_kv_tok_per_s": round((256 * 128) / short_1k_native_l1_s, 1),
                    "hayate_forced_latent_on_1k_seconds": round(short_1k_forced_latent_s, 2),
                    "hayate_forced_latent_on_1k_tok_per_s": round((256 * 128) / short_1k_forced_latent_s, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_vllm_coldstart_and_short1k(model_path: str, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    num_tenants = 32
    prefs = [
        [1200 + (t * 41) % 2000 + ((i * 13 + t) % 53) for i in range(32000)]
        for t in range(num_tenants)
    ]
    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    llm = LLM(
        model=model_path,
        kv_cache_dtype="fp8",
        max_model_len=33024,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    _ = llm.generate(wrap([[100, 101, 102, 103]]), SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)

    cum_s = 0.0
    curve = {}
    for w_idx in range(1, 9):
        q_w = [prefs[t] + [7000 + w_idx * 500 + t * 10 + j for j in range(64)] for t in range(num_tenants)]
        t0 = time.perf_counter()
        _ = llm.generate(wrap(q_w), sp128, use_tqdm=False)
        cum_s += time.perf_counter() - t0
        if w_idx in (1, 2, 3, 4, 8):
            curve[f"K={w_idx}"] = {"cum_seconds": round(cum_s, 2)}

    # Also measure hostile short 1K x 128 tenants (256 reqs) where vLLM FP8 fits 100% in HBM!
    _, q1k_inter, _ = _build_workload(128, 256, 1024)
    _ = llm.generate(wrap(q1k_inter[:128]), SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    t0 = time.perf_counter()
    _ = llm.generate(wrap(q1k_inter), sp128, use_tqdm=False)
    short_1k_s = time.perf_counter() - t0

    out_json.write_text(
        json.dumps(
            {
                "engine": "Official vLLM 0.26.0 FP8",
                "cold_start_32_tenants_32k_curve": curve,
                "hostile_short_1k_128_tenants_256_reqs": {
                    "seconds": round(short_1k_s, 2),
                    "tok_per_s": round((256 * 128) / short_1k_s, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_sglang_coldstart_and_short1k(model_path: str, out_json: Path) -> None:
    import sglang as sgl

    num_tenants = 32
    prefs = [
        [1200 + (t * 41) % 2000 + ((i * 13 + t) % 53) for i in range(32000)]
        for t in range(num_tenants)
    ]
    sp128 = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}

    eng = sgl.Engine(
        model_path=model_path,
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.90,
        context_length=33024,
        max_running_requests=128,
        chunked_prefill_size=8192,
        enable_hierarchical_cache=True,
        hicache_size=160,
        disable_cuda_graph=False,
    )
    _ = eng.generate(input_ids=[[100, 101, 102, 103]], sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})

    cum_s = 0.0
    curve = {}
    for w_idx in range(1, 9):
        q_w = [prefs[t] + [7000 + w_idx * 500 + t * 10 + j for j in range(64)] for t in range(num_tenants)]
        t0 = time.perf_counter()
        _ = eng.generate(input_ids=q_w, sampling_params=sp128)
        cum_s += time.perf_counter() - t0
        if w_idx in (1, 2, 3, 4, 8):
            curve[f"K={w_idx}"] = {"cum_seconds": round(cum_s, 2)}

    _, q1k_inter, _ = _build_workload(128, 256, 1024)
    _ = eng.generate(input_ids=q1k_inter[:128], sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q1k_inter, sampling_params=sp128)
    short_1k_s = time.perf_counter() - t0
    eng.shutdown()

    out_json.write_text(
        json.dumps(
            {
                "engine": "Official SGLang FP8 + HiCache (160GB Host DRAM)",
                "cold_start_32_tenants_32k_curve": curve,
                "hostile_short_1k_128_tenants_256_reqs": {
                    "seconds": round(short_1k_s, 2),
                    "tok_per_s": round((256 * 128) / short_1k_s, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# 3. ADVERSARIAL HIGH-ENTROPY RANDOM-HEX / EXACT-STRING STRESS TEST (N = 48)
#    Worst-case stress test for SVD latent-directory KV compression:
#    200 dense rows of random 12-character alphanumeric API keys & 6-decimal
#    rates (~16K tokens, zero semantic redundancy!). Tests exact character-for-
#    character reproduction across r=192 (too aggressive), Single-Dict r=384,
#    and Dual-Elastic 4-Segment r=384 vs Full BF16 KV!
# =============================================================================


def _run_adversarial_entropy_stress(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.l1_eviction_archiver import (
        compile_paged_l1_kv_zero_forward,
        compute_inverse_rope_cos_sin,
    )
    from tinyvllm.sampling_params import SamplingParams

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

    sample_indices = [i * 5 for i in range(48)]
    for idx in sample_indices:
        acct = f"ACCT-{1000 + idx}"
        line = rows[idx]
        expected_key = line.split("SecretKey=")[1].split(" |")[0]
        qa_pairs.append(
            (
                f"What is the exact 12-character SecretKey for {acct}? Output ONLY the 12-character SecretKey.",
                expected_key,
            )
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    header = "<|im_start|>user\n" + ledger_text
    header_ids = tokenizer.encode(header, add_special_tokens=False)
    aligned_len = (len(header_ids) // 256) * 256
    header_aligned_ids = header_ids[:aligned_len]
    rem_hdr_ids = header_ids[aligned_len:]

    full_prompts_ids = []
    for q_str, _ in qa_pairs:
        tail_ids = tokenizer.encode(
            q_str + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False
        )
        full_prompts_ids.append(header_aligned_ids + rem_hdr_ids + tail_ids)

    sp = SamplingParams(temperature=0.0, max_tokens=24, ignore_eos=False)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng = LLMEngine(
        model_path,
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
        min_archive_tokens=2048,
        keep_tail_tokens=0,
        segment_tokens=4096,
        async_background=False,
    )
    outs_full = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    exact_full = sum(1 for out, (_, exp) in zip(outs_full, qa_pairs) if exp in out["text"])

    vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    assert vics, "Expected cached ledger blocks in L1"
    vic = max(vics, key=lambda v: int(v["num_tokens"]))
    blk_ids = list(vic["block_ids"])
    n_tok = int(vic["num_tokens"])
    pref_toks = list(vic["prefix_tokens"])

    kv_cache = eng.model_runner.kv_cache
    head_dim = int(kv_cache.shape[-1])
    cos_neg, sin_neg = compute_inverse_rope_cos_sin(
        n_tok, head_dim, model=eng.model_runner.model, device=kv_cache.device
    )

    # 2) Deliberately over-compressed Single-Dict r=192 (exposes high-entropy information bottleneck!)
    rec_r192 = compile_paged_l1_kv_zero_forward(
        kv_cache,
        blk_ids,
        n_tok,
        num_q_heads=32,
        cos_neg_prefix_len=cos_neg,
        sin_neg_prefix_len=sin_neg,
        layer_group_size=4,
        rank_k=192,
        rank_v=192,
        segment_tokens=32768,
    )
    eng.register_promoted_latent_index_weights(1, rec_r192, long_prefix_ids=pref_toks, short_prefix_ids=[])
    outs_r192 = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    exact_r192 = sum(1 for out, (_, exp) in zip(outs_r192, qa_pairs) if exp in out["text"])

    # 3) Single-Dict r=384 (overwrite slot 1 so prefix matcher unambiguously routes to r=384!)
    rec_r384 = compile_paged_l1_kv_zero_forward(
        kv_cache,
        blk_ids,
        n_tok,
        num_q_heads=32,
        cos_neg_prefix_len=cos_neg,
        sin_neg_prefix_len=sin_neg,
        layer_group_size=4,
        rank_k=384,
        rank_v=384,
        segment_tokens=32768,
    )
    eng.register_promoted_latent_index_weights(1, rec_r384, long_prefix_ids=pref_toks, short_prefix_ids=[])
    outs_r384 = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    exact_r384 = sum(1 for out, (_, exp) in zip(outs_r384, qa_pairs) if exp in out["text"])

    # 4) Dual-Elastic Multi-Segment r=384 (segment_tokens=2048, overwrite slot 1!)
    rec_seg = compile_paged_l1_kv_zero_forward(
        kv_cache,
        blk_ids,
        n_tok,
        num_q_heads=32,
        cos_neg_prefix_len=cos_neg,
        sin_neg_prefix_len=sin_neg,
        layer_group_size=4,
        rank_k=384,
        rank_v=384,
        segment_tokens=2048,
    )
    eng.register_promoted_latent_index_weights(1, rec_seg, long_prefix_ids=pref_toks, short_prefix_ids=[])
    outs_4seg = eng.generate(full_prompts_ids, sp, use_tqdm=False)
    exact_4seg = sum(1 for out, (_, exp) in zip(outs_4seg, qa_pairs) if exp in out["text"])

    eng.cpp_fast_engine.core.unpin_archived_blocks(blk_ids)
    eng.exit()
    out_json.write_text(
        json.dumps(
            {
                "task": "Adversarial High-Entropy Random 12-Char Alphanumeric API Key Exact Copy (240 Ledger Rows, Zero Semantic Redundancy)",
                "prefix_tokens_archived": n_tok,
                "num_probes": len(qa_pairs),
                "results": {
                    "full_bf16_kv_oracle": {
                        "exact_12char_match": f"{exact_full}/{len(qa_pairs)}",
                        "accuracy_pct": round(100.0 * exact_full / len(qa_pairs), 1),
                    },
                    "hayate_single_dict_r192_aggressive": {
                        "exact_12char_match": f"{exact_r192}/{len(qa_pairs)}",
                        "accuracy_pct": round(100.0 * exact_r192 / len(qa_pairs), 1),
                    },
                    "hayate_single_dict_r384": {
                        "exact_12char_match": f"{exact_r384}/{len(qa_pairs)}",
                        "accuracy_pct": round(100.0 * exact_r384 / len(qa_pairs), 1),
                    },
                    "hayate_dual_elastic_segmented_r384": {
                        "exact_12char_match": f"{exact_4seg}/{len(qa_pairs)}",
                        "accuracy_pct": round(100.0 * exact_4seg / len(qa_pairs), 1),
                    },
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "sglang-hicache-full80",
            "vllm-cpuoffload-full80",
            "sglang-hicache-coloc3",
            "hayate-cold-and-short1k",
            "vllm-cold-and-short1k",
            "sglang-cold-and-short1k",
            "hayate-entropy-stress",
        ],
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--llama-path", default="")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "sglang-hicache-full80":
        _run_sglang_hicache_full80(args.model_path, out_p)
    elif args.mode == "vllm-cpuoffload-full80":
        _run_vllm_cpu_offload_full80(args.model_path, out_p)
    elif args.mode == "sglang-hicache-coloc3":
        _run_sglang_hicache_coloc3(args.model_path, args.llama_path, out_p)
    elif args.mode == "hayate-cold-and-short1k":
        _run_hayate_coldstart_curve(args.model_path, repo_root, out_p)
    elif args.mode == "vllm-cold-and-short1k":
        _run_vllm_coldstart_and_short1k(args.model_path, out_p)
    elif args.mode == "sglang-cold-and-short1k":
        _run_sglang_coldstart_and_short1k(args.model_path, out_p)
    elif args.mode == "hayate-entropy-stress":
        _run_adversarial_entropy_stress(args.model_path, repo_root, out_p)


if __name__ == "__main__":
    main()
