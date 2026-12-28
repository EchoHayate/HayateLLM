from __future__ import annotations

import argparse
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
    # Byte-for-byte identical workload generator to `sota_vllm035_sglang101_showdown.py`!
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


def _run_hayate_pure_weight_full80_and_latency(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import build_windowed_exp_field_template_fast
    from tinyvllm.sampling_params import SamplingParams

    ctx_toks = 32000
    num_win = 8
    neurons_per_win = 512  # 8 * 512 = 4,096 pure-weight neurons/head across 32,000 tokens (0 SVD, 0 directory!)
    rec_32k = build_windowed_exp_field_template_fast(
        36, 32, 8, 128, ctx_toks,
        sink_tokens=4, num_windows=num_win, neurons_per_window_head=neurons_per_win, seed=8000,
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
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=num_win,
        windowed_exp_field_neurons_per_slot_head=num_win * neurons_per_win,
    )
    init_s = time.perf_counter() - t_i0

    # Verify zero SVD paged directory was installed!
    assert not hasattr(eng.model_runner.model, "_paged_latent_dir_pools")
    assert hasattr(eng.model_runner.model, "_windowed_exp_field_pools")

    prefs_128, q128_distinct, _ = _build_workload(128, 128, ctx_toks)
    _, q48_inter, q48_grp = _build_workload(48, 128, ctx_toks)
    _, q16_inter, q16_grp = _build_workload(16, 128, ctx_toks)
    _, reqs_b32_t16, _ = _build_workload(16, 32, ctx_toks)
    _, reqs_b32_t48, _ = _build_workload(48, 32, ctx_toks)

    per_slot_mib = round(rec_32k.total_weight_bytes() / (1024**2), 2)
    for s_i in range(1, 129):
        eng.register_promoted_windowed_exp_field(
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
                "engine": "HayateLLM Pure-Weight Windowed v0.4 (Zero SVD, Zero Token Directory, 4-Req Cohort BF16 TensorCore Split-K, 128 Resident 32K Slots, 0GB Host DRAM)",
                "zero_svd": True,
                "zero_per_token_kv_directory": True,
                "per_32k_slot_pure_weight_mib": per_slot_mib,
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


def _pure_weight_coloc_worker(inst_idx, model_path, is_llama, repo_root_str, ready_ev, go_ev, res_q):
    _setup_imports(Path(repo_root_str))
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import build_windowed_exp_field_template_fast
    from tinyvllm.sampling_params import SamplingParams

    ctx_toks = 32000
    num_win = 8
    neurons_per_win = 512
    n_layers = 32 if is_llama else 36
    rec_32k = build_windowed_exp_field_template_fast(
        n_layers, 32, 8, 128, ctx_toks,
        sink_tokens=4, num_windows=num_win, neurons_per_window_head=neurons_per_win, seed=9000 + inst_idx,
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
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=num_win,
        windowed_exp_field_neurons_per_slot_head=num_win * neurons_per_win,
    )
    for s_i in range(1, 17):
        eng.register_promoted_windowed_exp_field(s_i, rec_32k, long_prefix_ids=prefs[s_i - 1], short_prefix_ids=[])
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


def _run_hayate_pure_weight_coloc3_and_coldstart(qwen_path: str, llama_path: str, repo_root: Path, out_json: Path, *, skip_coloc: bool = False) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.layers.rotary_embedding import _compute_inv_freq
    from tinyvllm.lora.triton_windowed_exp_field import compile_paged_l1_kv_to_windowed_exp_field
    from tinyvllm.sampling_params import SamplingParams

    # 1) 3-Model Same-Card Co-location (`2x Qwen3-8B + 1x Llama-3.1-8B-Instruct` on ONE 80GB A100!)
    coloc_payload = None
    if (not skip_coloc) and llama_path and os.path.isdir(llama_path):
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
                target=_pure_weight_coloc_worker,
                args=(idx, m_path, is_ll, str(repo_root), ready_evs[idx], go_ev, res_q),
            )
            p.start()
            if not ready_evs[idx].wait(timeout=300.0):
                raise RuntimeError(f"Hayate pure-weight coloc worker {idx} timeout")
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

        coloc_payload = {
            "engine": "HayateLLM Pure-Weight Windowed v0.4 (3x 8B Co-Located on 1x 80GB A100, 48x 32K Tenants, 0GB Host DRAM)",
            "nvidia_smi_peak_used_mib": peak_mib,
            "per_instance_seconds": per_inst,
            "simultaneous_wall_seconds": round(coloc_wall_s, 2),
            "aggregate_card_tok_per_s": round((3 * 32 * 128) / coloc_wall_s, 1),
        }

    # 2) Cold-Start K = 1, 2, 3, 4, 8 (32 distinct 32K tenants, counting 100% of real L1-KV -> Pure-Weight Window compilation!)
    num_tenants = 32
    ctx_toks = 32000
    num_win = 8
    neurons_per_win = 512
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
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=num_win,
        windowed_exp_field_neurons_per_slot_head=num_win * neurons_per_win,
    )
    eng.cpp_fast_engine.core.set_auto_archive_policy(True, 4096, 32)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    _ = eng.generate([[100, 101, 102, 103]], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    inv_freq_gpu = _compute_inv_freq(128, 1000000.0, None).to(device=eng.model_runner.kv_cache.device, dtype=torch.float32)
    q_wave_1 = [prefs[t_i] + [7000 + t_i * 10 + j for j in range(64)] for t_i in range(num_tenants)]

    t_cold0 = time.perf_counter()
    k1_raw_s = 0.0
    seal_total_s = 0.0
    next_slot = 1

    for b0 in range(0, num_tenants, 4):
        b1 = min(num_tenants, b0 + 4)
        t_pd = time.perf_counter()
        _ = eng.generate(q_wave_1[b0:b1], sp128, use_tqdm=False)
        torch.cuda.synchronize()
        k1_raw_s += time.perf_counter() - t_pd

        t_sv = time.perf_counter()
        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 8)
        for v in vics:
            if next_slot <= num_tenants and int(v["num_tokens"]) >= 4096:
                p_toks = list(v["prefix_tokens"])[:ctx_toks]
                rec = compile_paged_l1_kv_to_windowed_exp_field(
                    eng.model_runner.kv_cache,
                    list(v["block_ids"]),
                    len(p_toks),
                    num_q_heads=32,
                    inv_freq=inv_freq_gpu,
                    sink_tokens=4,
                    window_size=4000,
                    neurons_per_window_head=neurons_per_win,
                    polish_steps=4,
                )
                eng.register_promoted_windowed_exp_field(
                    next_slot, rec, long_prefix_ids=p_toks, short_prefix_ids=[]
                )
                next_slot += 1
            eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
        torch.cuda.synchronize()
        seal_total_s += time.perf_counter() - t_sv

    assert next_slot - 1 == num_tenants, f"Expected all {num_tenants} tenants compiled, got {next_slot - 1}"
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
                "colocation_3models": coloc_payload,
                "coldstart_32tenants_32k": {
                    "slots_compiled": next_slot - 1,
                    "k1_lazy_l1_no_compile_seconds": round(k1_raw_s, 2),
                    "pure_weight_seal_32tenants_seconds": round(seal_total_s, 2),
                    "per_tenant_seal_seconds": round(seal_total_s / num_tenants, 2),
                    "reuse_wave_32reqs_seconds": round(reuse_wave_s, 2),
                    "cumulative_including_100pct_compile_seconds": cum_compile,
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HayateLLM Pure-Weight Windowed v0.4 SOTA Benchmark (Locked Workload Parity with vLLM 0.35.0 & SGLang 1.0.1)")
    parser.add_argument("--mode", required=True, choices=("full80_and_latency", "coloc3_and_coldstart", "coldstart_only"))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--llama-path", default="")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    repo_p = Path(args.repo_root).resolve()

    if args.mode == "full80_and_latency":
        _run_hayate_pure_weight_full80_and_latency(args.model_path, repo_p, out_p)
    elif args.mode == "coldstart_only":
        _run_hayate_pure_weight_coloc3_and_coldstart(args.model_path, args.llama_path, repo_p, out_p, skip_coloc=True)
    else:
        _run_hayate_pure_weight_coloc3_and_coldstart(args.model_path, args.llama_path, repo_p, out_p)


if __name__ == "__main__":
    main()
