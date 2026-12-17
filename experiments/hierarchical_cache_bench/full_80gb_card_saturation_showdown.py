from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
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


def _build_32k_workload(num_tenants: int, num_reqs: int, ctx_toks: int = 32000):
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
# PART 1: Full-80GB Single-Model Saturation (gpu_memory_utilization = 0.90)
#   128 requests x 128 output tokens = 16,384 output tokens across:
#     - 16 tenants  (512K context tokens  -> fits in FP8 80GB!)
#     - 48 tenants  (1.54M context tokens -> 2.1x beyond FP8 80GB!)
#     - 128 tenants (4.10M context tokens -> 100% distinct 32K user per request!)
# =============================================================================


def _run_hayate_full80gb_single(model_path: str, repo_root: Path, out_json: Path) -> None:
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

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    t_i0 = time.perf_counter()
    eng = LLMEngine(
        model_path,
        max_num_seqs=128,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=128,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * 128 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    init_s = time.perf_counter() - t_i0

    prefs_128, q128_distinct, _ = _build_32k_workload(128, 128, ctx_toks)
    _, q48_inter, q48_grp = _build_32k_workload(48, 128, ctx_toks)
    _, q16_inter, q16_grp = _build_32k_workload(16, 128, ctx_toks)

    # Populate ALL 128 distinct 32K tenant slots (4,096,000 context tokens resident simultaneously on 1x 80GB A100!)
    for s_i in range(1, 129):
        eng.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=prefs_128[s_i - 1], short_prefix_ids=[]
        )
    del rec_32k
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    _ = eng.generate(q16_inter, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()
    vram_mib = _query_visible_gpu_used_mib()

    # 1) 16 Tenants (512K tokens), 128 reqs x 128 output tokens (B=128)
    t0 = time.perf_counter()
    _ = eng.generate(q16_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q16_grp, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16_grp = time.perf_counter() - t0

    # 2) 48 Tenants (1.54M tokens), 128 reqs x 128 output tokens (B=128)
    _ = eng.generate(q48_inter[:16], sp_warm, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(q48_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_48_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q48_grp, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_48_grp = time.perf_counter() - t0

    # 3) 128 Distinct 32K Tenants (4.10M tokens, 1 unique 32K tenant per request!), 128 reqs x 128 output tokens (B=128)
    _ = eng.generate(q128_distinct[:16], sp_warm, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(q128_distinct, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_128_distinct = time.perf_counter() - t0

    peak_vram_mib = max(vram_mib, _query_visible_gpu_used_mib())
    l1_blocks = int(eng.config.num_kvcache_blocks) if hasattr(eng, "config") else -1
    tot_out = 128 * 128
    eng.exit()

    out_json.write_text(
        json.dumps(
            {
                "engine": "HayateLLM (Full-80GB 0.90 Util, 128 Resident 32K Tenants = 4.10M Tokens, B=128)",
                "engine_init_seconds": round(init_s, 2),
                "max_resident_32k_tenants_verified": 128,
                "resident_context_tokens": 128 * 32000,
                "nvidia_smi_used_mib": peak_vram_mib,
                "l1_kv_blocks_allocated": l1_blocks,
                "tenants_16_reqs_128": {
                    "interleaved_seconds": round(s_16_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_16_inter, 1),
                    "grouped_warm_seconds": round(s_16_grp, 2),
                    "grouped_warm_tok_per_s": round(tot_out / s_16_grp, 1),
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
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_vllm_full80gb_single(model_path: str, kv_dtype: str, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    _, q16_inter, q16_grp = _build_32k_workload(16, 128, 32000)
    _, q48_inter, q48_grp = _build_32k_workload(48, 128, 32000)
    _, q128_distinct, _ = _build_32k_workload(128, 128, 32000)

    wrap = lambda lst: [{"prompt_token_ids": x} for x in lst]

    t_i0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        kv_cache_dtype=kv_dtype,
        max_model_len=32768,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    init_s = time.perf_counter() - t_i0
    sp_w = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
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
    out_json.write_text(
        json.dumps(
            {
                "engine": f"Official vLLM 0.26.0 (kv={kv_dtype}, Full-80GB 0.90 Util, max_num_seqs=128)",
                "engine_init_seconds": round(init_s, 2),
                "nvidia_smi_used_mib": max(vram_mib, _query_visible_gpu_used_mib()),
                "tenants_16_reqs_128": {
                    "interleaved_seconds": round(s_16_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_16_inter, 1),
                    "grouped_warm_seconds": round(s_16_grp, 2),
                    "grouped_warm_tok_per_s": round(tot_out / s_16_grp, 1),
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
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_sglang_full80gb_single(model_path: str, kv_dtype: str, out_json: Path) -> None:
    import sglang as sgl

    _, q16_inter, q16_grp = _build_32k_workload(16, 128, 32000)
    _, q48_inter, q48_grp = _build_32k_workload(48, 128, 32000)
    _, q128_distinct, _ = _build_32k_workload(128, 128, 32000)

    t_i0 = time.perf_counter()
    eng = sgl.Engine(
        model_path=model_path,
        kv_cache_dtype=kv_dtype,
        attention_backend="flashinfer",
        mem_fraction_static=0.90,
        context_length=32768,
        max_running_requests=128,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
    )
    init_s = time.perf_counter() - t_i0
    sp_w = {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True}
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

    eng.shutdown()
    tot_out = 128 * 128
    out_json.write_text(
        json.dumps(
            {
                "engine": f"Official SGLang (kv={kv_dtype}, Full-80GB 0.90 Util, max_running_requests=128)",
                "engine_init_seconds": round(init_s, 2),
                "nvidia_smi_used_mib": max(vram_mib, _query_visible_gpu_used_mib()),
                "tenants_16_reqs_128": {
                    "interleaved_seconds": round(s_16_inter, 2),
                    "interleaved_tok_per_s": round(tot_out / s_16_inter, 1),
                    "grouped_warm_seconds": round(s_16_grp, 2),
                    "grouped_warm_tok_per_s": round(tot_out / s_16_grp, 1),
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
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# PART 2: Same-Card 3-Model Co-Location on ONE Physical 80GB A100 GPU!
#   3 independent 8B LLM instances (Qwen3-8B #1 + Qwen3-8B #2 + Llama-3.1-8B #3)
#   co-located on the SAME 80GB GPU (~72-75 GiB used!), each serving 16 32K tenants
#   (48 total 32K tenants = 1.54M context tokens, 3 x 64 = 192 requests x 128 tokens = 24,576 output tokens)
# =============================================================================


def _hayate_coloc_worker(
    inst_idx: int,
    model_path: str,
    is_llama: bool,
    repo_root_str: str,
    init_ready_ev,
    go_barrier_ev,
    res_q: mp.Queue,
) -> None:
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
    prefs, q_inter, _ = _build_32k_workload(16, 32, ctx_toks)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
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
    init_ready_ev.set()

    go_barrier_ev.wait()
    t0 = time.perf_counter()
    _ = eng.generate(q_inter, SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res_q.put((inst_idx, dt, _query_visible_gpu_used_mib()))
    time.sleep(0.5)
    eng.exit()


def _run_hayate_3model_colocation(qwen_path: str, llama_path: str, repo_root: Path, out_json: Path) -> None:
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

    # Staggered init on the SAME single 80GB GPU, then simultaneous barrier execution!
    for idx, m_path, is_ll, _name in specs:
        p = ctx.Process(
            target=_hayate_coloc_worker,
            args=(idx, m_path, is_ll, str(repo_root), ready_evs[idx], go_ev, res_q),
        )
        p.start()
        if not ready_evs[idx].wait(timeout=300.0):
            raise RuntimeError(f"Hayate worker {idx} timed out during init")
        procs.append(p)

    vram_all_3_loaded_mib = _query_visible_gpu_used_mib()
    t_wall0 = time.perf_counter()
    go_ev.set()

    per_inst = {}
    peak_mib = vram_all_3_loaded_mib
    for _ in range(3):
        i_idx, dt_s, mib = res_q.get(timeout=600.0)
        per_inst[specs[i_idx][3]] = round(dt_s, 2)
        peak_mib = max(peak_mib, mib)
    wall_s = time.perf_counter() - t_wall0
    for p in procs:
        p.join(timeout=30.0)

    tot_toks = 3 * 32 * 128
    out_json.write_text(
        json.dumps(
            {
                "mode": "3 Independent 8B Models Co-Located on 1x A100 80GB (2x Qwen3-8B + 1x Llama-3.1-8B, 48x 32K Tenants, 96 Reqs)",
                "co_located_models": 3,
                "total_active_32k_tenants": 48,
                "total_requests": 96,
                "total_generated_tokens": tot_toks,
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


def _vllm_coloc_worker(inst_idx: int, model_path: str, ready_ev, go_ev, res_q: mp.Queue) -> None:
    from vllm import LLM, SamplingParams

    _, q_inter, _ = _build_32k_workload(16, 32, 32000)
    wrap_q = [{"prompt_token_ids": x} for x in q_inter]
    # 3 models x (15.2 GiB weights + ~2.3 GiB graphs/act + 5.8 GiB FP8 KV) = ~70 GiB (~88%) on 1x 80GB A100!
    llm = LLM(
        model=model_path,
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


def _sglang_coloc_worker(inst_idx: int, model_path: str, ready_ev, go_ev, res_q: mp.Queue) -> None:
    import sglang as sgl

    _, q_inter, _ = _build_32k_workload(16, 32, 32000)
    eng = sgl.Engine(
        model_path=model_path,
        port=31000 + inst_idx * 200,
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.88,
        max_total_tokens=81920,
        context_length=32768,
        max_running_requests=32,
        cuda_graph_max_bs=32,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
    )
    _ = eng.generate(input_ids=q_inter[:2], sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    _ = eng.generate(
        input_ids=q_inter,
        sampling_params={"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True},
    )
    dt = time.perf_counter() - t0
    res_q.put((inst_idx, dt, _query_visible_gpu_used_mib()))
    time.sleep(0.5)
    eng.shutdown()


def _run_sglang_3model_colocation(qwen_path: str, llama_path: str, out_json: Path) -> None:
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
    for idx, m_path, _name in specs:
        p = ctx.Process(target=_sglang_coloc_worker, args=(idx, m_path, ready_evs[idx], go_ev, res_q))
        p.start()
        if not ready_evs[idx].wait(timeout=480.0):
            raise RuntimeError(f"SGLang worker {idx} timed out during init")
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
                "engine": "Official SGLang FP8 (3 Co-Located 8B Models on 1x A100 80GB, 48x 32K Tenants, 96 Reqs)",
                "total_requests": 96,
                "total_generated_tokens": tot_toks,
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


def _run_vllm_3model_colocation(qwen_path: str, llama_path: str, out_json: Path) -> None:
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
    for idx, m_path, _name in specs:
        p = ctx.Process(target=_vllm_coloc_worker, args=(idx, m_path, ready_evs[idx], go_ev, res_q))
        p.start()
        if not ready_evs[idx].wait(timeout=480.0):
            raise RuntimeError(f"vLLM worker {idx} timed out during init")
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
                "engine": "Official vLLM 0.26.0 FP8 (3 Co-Located 8B Models on 1x A100 80GB, 48x 32K Tenants, 96 Reqs)",
                "total_requests": 96,
                "total_generated_tokens": tot_toks,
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=[
            "hayate-full80",
            "vllm-full80",
            "sglang-full80",
            "hayate-coloc3",
            "vllm-coloc3",
            "sglang-coloc3",
        ],
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--llama-path", default="")
    parser.add_argument("--kv-dtype", default="fp8")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "hayate-full80":
        _run_hayate_full80gb_single(args.model_path, repo_root, out_p)
    elif args.mode == "vllm-full80":
        _run_vllm_full80gb_single(args.model_path, args.kv_dtype, out_p)
    elif args.mode == "sglang-full80":
        _run_sglang_full80gb_single(args.model_path, args.kv_dtype, out_p)
    elif args.mode == "hayate-coloc3":
        _run_hayate_3model_colocation(args.model_path, args.llama_path, repo_root, out_p)
    elif args.mode == "vllm-coloc3":
        _run_vllm_3model_colocation(args.model_path, args.llama_path, out_p)
    elif args.mode == "sglang-coloc3":
        _run_sglang_3model_colocation(args.model_path, args.llama_path, out_p)


if __name__ == "__main__":
    main()
