from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys
import time


def _median(xs: list[float]) -> float:
    return round(statistics.median(xs), 3)


def _make_synth_qwen3_8b_adapter(n_layers: int, rank: int, mode: str, seed: int):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    d_model, d_kv, d_ffn = 4096, 1024, 12288
    ad = {}
    for li in range(n_layers):
        pa = f"model.layers.{li}.self_attn"
        pm = f"model.layers.{li}.mlp"
        ad[f"{pa}.q_proj.adapter_a"] = torch.randn((rank, d_model), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
        ad[f"{pa}.q_proj.adapter_b"] = torch.randn((d_model, rank), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
        ad[f"{pa}.v_proj.adapter_a"] = torch.randn((rank, d_model), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
        ad[f"{pa}.v_proj.adapter_b"] = torch.randn((d_kv, rank), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
        if mode in ("3mod", "7mod"):
            ad[f"{pm}.down_proj.adapter_a"] = torch.randn((rank, d_ffn), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
            ad[f"{pm}.down_proj.adapter_b"] = torch.randn((d_model, rank), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
        if mode == "7mod":
            ad[f"{pa}.k_proj.adapter_a"] = torch.randn((rank, d_model), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
            ad[f"{pa}.k_proj.adapter_b"] = torch.randn((d_kv, rank), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
            ad[f"{pa}.o_proj.adapter_a"] = torch.randn((rank, d_model), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
            ad[f"{pa}.o_proj.adapter_b"] = torch.randn((d_model, rank), generator=g, dtype=torch.bfloat16, device="cpu") * 0.02
            ad[f"{pm}.gate_proj.adapter_a"] = torch.randn((rank, d_model), generator=g, dtype=torch.bfloat16, device="cpu") * 0.015
            ad[f"{pm}.gate_proj.adapter_b"] = torch.randn((d_ffn, rank), generator=g, dtype=torch.bfloat16, device="cpu") * 0.015
            ad[f"{pm}.up_proj.adapter_a"] = torch.randn((rank, d_model), generator=g, dtype=torch.bfloat16, device="cpu") * 0.015
            ad[f"{pm}.up_proj.adapter_b"] = torch.randn((d_ffn, rank), generator=g, dtype=torch.bfloat16, device="cpu") * 0.015
    return ad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora import HierarchicalParametricCacheManager, clear_tinyvllm_lora_slot
    from tinyvllm.sampling_params import SamplingParams

    engine = LLMEngine(
        args.model_path,
        max_num_batched_tokens=16384,
        max_num_seqs=16,
        max_model_len=4096,
        gpu_memory_utilization=0.72,
        tensor_parallel_size=1,
        enforce_eager=False,
        prefix_lora_max_slots=2,
        prefix_lora_rank=16,
        prefix_lora_enable_mlp=True,
        prefix_lora_enable_full_kv_mlp=True,
    )

    try:
        model = engine.model_runner.model
        n_layers = len(model.model.layers)

        def _measure_profile(label: str, rank: int, mode: str, prefill_tokens: int) -> dict:
            clear_tinyvllm_lora_slot(model, 1)
            clear_tinyvllm_lora_slot(model, 2)
            engine.clear_reusable_prefix_cache()

            ads = [_make_synth_qwen3_8b_adapter(n_layers, rank, mode, 300 + i) for i in range(4)]
            ad_mib = round(sum(t.numel() * 2 for t in ads[0].values()) / (1024.0 * 1024.0), 2)

            mgr_naive_sync = HierarchicalParametricCacheManager(
                max_gpu_slots=2, max_l2_entries=8, pin_host_memory=True, use_coalesced_slab=False, enable_layer_pipelined_h2d=False
            )
            mgr_coal_sync = HierarchicalParametricCacheManager(
                max_gpu_slots=2, max_l2_entries=8, pin_host_memory=True, use_coalesced_slab=True, enable_layer_pipelined_h2d=False, lookahead_layers=3
            )
            mgr_coal_pipe = HierarchicalParametricCacheManager(
                max_gpu_slots=2, max_l2_entries=8, pin_host_memory=True, use_coalesced_slab=True, enable_layer_pipelined_h2d=True, lookahead_layers=3
            )
            for idx_a, ad in enumerate(ads):
                lp = [100 + idx_a, 101, 102, 103]
                sp = [100 + idx_a]
                for m_u in (mgr_naive_sync, mgr_coal_sync, mgr_coal_pipe):
                    m_u.register_entry(f"t{idx_a}", ad, long_prefix_ids=lp, short_prefix_ids=sp, alpha=2.0 * rank, rank=rank, promote_threshold=1)

            tail_body = [200 + ((k * 7) % 800) for k in range(prefill_tokens - 2)]

            def _make_unique_prompt(head_tok: int, nonce: int) -> list[int]:
                # First token embeds unique nonce so block_manager never deduplicates KV blocks across timed runs!
                return [3000 + nonce, head_tok] + tail_body

            # Prime all 3 managers + CUDA plans
            for m_u in (mgr_naive_sync, mgr_coal_sync, mgr_coal_pipe):
                for idx_a in range(8):
                    tid = idx_a % 4
                    rt = m_u.route_prompt(model, [100 + tid, 101, 102, 103, 50])
                    _ = engine.generate(
                        [_make_unique_prompt(100 + tid, 900 + idx_a)],
                        SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, lora_slot_id=int(rt["lora_slot_id"])),
                        use_tqdm=False,
                    )
            torch.cuda.synchronize()

            # 0) L0 Hot Hit baseline (t3 already resident in L0 -> 0 PCIe bytes transferred!)
            engine.clear_reusable_prefix_cache()
            hot_r = mgr_coal_sync.route_prompt(model, [103, 101, 102, 103, 50])
            assert hot_r["served_tier"] == "L0_GPU_HIT"
            hot_slot = hot_r["lora_slot_id"]
            for w_i in range(8):
                _ = engine.generate(
                    [_make_unique_prompt(103, 1000 + w_i)],
                    SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, lora_slot_id=int(hot_slot)),
                    use_tqdm=False,
                )
            torch.cuda.synchronize()
            hot_times = []
            for it in range(40):
                p_ids = _make_unique_prompt(103, 2000 + it)
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                _ = engine.generate(
                    [p_ids],
                    SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, lora_slot_id=int(hot_slot)),
                    use_tqdm=False,
                )
                torch.cuda.synchronize()
                hot_times.append((time.perf_counter_ns() - t0) / 1e6)

            def _time_manager(mgr_u):
                clear_tinyvllm_lora_slot(model, 1)
                clear_tinyvllm_lora_slot(model, 2)
                engine.clear_reusable_prefix_cache()
                for it in range(8):
                    tid = it % 4
                    rt = mgr_u.route_prompt(model, [100 + tid, 101, 102, 103, 50])
                    _ = engine.generate(
                        [_make_unique_prompt(100 + tid, 4000 + it)],
                        SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, lora_slot_id=int(rt["lora_slot_id"])),
                        use_tqdm=False,
                    )
                torch.cuda.synchronize()
                tot_ms, call_ms, toks = [], [], []
                for it in range(40):
                    tid = it % 4
                    q_toks = [100 + tid, 101, 102, 103, 50]
                    p_ids = _make_unique_prompt(100 + tid, 5000 + it)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter_ns()
                    rt = mgr_u.route_prompt(model, q_toks)
                    assert rt["served_tier"] == "L0_GPU_PROMOTED"
                    out_u = engine.generate(
                        [p_ids],
                        SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True, lora_slot_id=int(rt["lora_slot_id"])),
                        use_tqdm=False,
                    )
                    torch.cuda.synchronize()
                    tot_ms.append((time.perf_counter_ns() - t0) / 1e6)
                    call_ms.append(float(rt["h2d_swap_ms"]))
                    toks.append(out_u[0]["token_ids"])
                return _median(tot_ms), _median(call_ms), toks

            naive_tot, naive_call, toks_naive = _time_manager(mgr_naive_sync)
            coal_tot, coal_call, toks_coal = _time_manager(mgr_coal_sync)
            pipe_tot, pipe_call, toks_pipe = _time_manager(mgr_coal_pipe)

            hot_med = _median(hot_times)
            exp_naive = round(max(0.0, naive_tot - hot_med), 3)
            exp_coal = round(max(0.0, coal_tot - hot_med), 3)
            exp_pipe = round(max(0.0, pipe_tot - hot_med), 3)

            return {
                "profile": label,
                "adapter_mib": ad_mib,
                "prefill_tokens": prefill_tokens,
                "l0_hot_prefill_median_ms": hot_med,
                "arm1_naive_per_tensor_sync": {
                    "standalone_copy_ms": naive_call,
                    "swap_plus_prefill_ms": naive_tot,
                    "exposed_swap_overhead_ms": exp_naive,
                },
                "arm2_coalesced_slab_sync": {
                    "standalone_copy_ms": coal_call,
                    "swap_plus_prefill_ms": coal_tot,
                    "exposed_swap_overhead_ms": exp_coal,
                },
                "arm3_mflashkv_lookahead_pipelined": {
                    "host_enqueue_ms": pipe_call,
                    "swap_plus_prefill_ms": pipe_tot,
                    "exposed_swap_overhead_ms": exp_pipe,
                    "hidden_vs_naive_pct": round(100.0 * (exp_naive - exp_pipe) / exp_naive, 1) if exp_naive > 0 else None,
                    "hidden_vs_coalesced_sync_pct": round(100.0 * (exp_coal - exp_pipe) / exp_coal, 1) if exp_coal > 0 else None,
                },
                "exact_token_match_all_40_swaps": (toks_naive == toks_coal == toks_pipe),
            }

        profiles = [
            _measure_profile("2mod_qv_r8_7p3mib_prefill512", rank=8, mode="2mod", prefill_tokens=512),
            _measure_profile("3mod_qvd_r8_16p3mib_prefill512", rank=8, mode="3mod", prefill_tokens=512),
            _measure_profile("7mod_r16_83p3mib_prefill512", rank=16, mode="7mod", prefill_tokens=512),
            _measure_profile("7mod_r16_83p3mib_prefill1536", rank=16, mode="7mod", prefill_tokens=1536),
        ]

        # End-to-End 8-Tenant Thrashing 2 L0 Slots in full HayateLLM Engine (CUDA Graph decode + Prefill)
        ads_e2e = [_make_synth_qwen3_8b_adapter(n_layers, 16, "7mod", 700 + i) for i in range(8)]
        mgr_e2e_naive = HierarchicalParametricCacheManager(max_gpu_slots=2, max_l2_entries=12, use_coalesced_slab=False, enable_layer_pipelined_h2d=False)
        mgr_e2e_pipe = HierarchicalParametricCacheManager(max_gpu_slots=2, max_l2_entries=12, use_coalesced_slab=True, enable_layer_pipelined_h2d=True, lookahead_layers=3)
        for idx_t, ad in enumerate(ads_e2e):
            lp = [500 + idx_t] + [50 + (j % 40) for j in range(180)]
            sp = [500 + idx_t, 50, 51]
            mgr_e2e_naive.register_entry(f"tenant_{idx_t}", ad, long_prefix_ids=lp, short_prefix_ids=sp, alpha=32.0, rank=16, promote_threshold=1)
            mgr_e2e_pipe.register_entry(f"tenant_{idx_t}", ad, long_prefix_ids=lp, short_prefix_ids=sp, alpha=32.0, rank=16, promote_threshold=1)

        def _run_thrash_wave(mgr_u) -> tuple[float, list[list[int]]]:
            clear_tinyvllm_lora_slot(model, 1)
            clear_tinyvllm_lora_slot(model, 2)
            engine.clear_reusable_prefix_cache()
            for idx_t in range(8):
                q_p = [500 + idx_t] + [50 + (j % 40) for j in range(180)] + [300 + idx_t]
                rt = mgr_u.route_prompt(model, q_p)
                _ = engine.generate([[8000 + idx_t] + rt["rewritten_ids"] + [90 + k for k in range(256)]], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True, lora_slot_id=rt["lora_slot_id"]), use_tqdm=False)
            engine.clear_reusable_prefix_cache()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            tok_seqs = []
            for req_i in range(48):
                idx_t = req_i % 8
                q_p = [500 + idx_t] + [50 + (j % 40) for j in range(180)] + [400 + req_i]
                rt = mgr_u.route_prompt(model, q_p)
                padded_short = [9000 + req_i] + rt["rewritten_ids"] + [120 + ((req_i + k) % 90) for k in range(768)]
                outs = engine.generate(
                    [padded_short],
                    SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True, lora_slot_id=rt["lora_slot_id"]),
                    use_tqdm=False,
                )
                tok_seqs.append(outs[0]["token_ids"])
            torch.cuda.synchronize()
            return (time.perf_counter() - t0), tok_seqs

        e2e_naive_s, seqs_naive = _run_thrash_wave(mgr_e2e_naive)
        e2e_pipe_s, seqs_pipe = _run_thrash_wave(mgr_e2e_pipe)

        report = {
            "kind": "MFLASHKV_COALESCED_LOOKAHEAD_PIPELINED_L2_TO_L0_SWAP_REPORT",
            "gpu_name": torch.cuda.get_device_name(0),
            "model": "Qwen3-8B (36 layers, HayateLLM CUDA Graph + Coalesced 2-Slab Lookahead Event Pipeline)",
            "lookahead_layers": 3,
            "microbenchmark_profiles": profiles,
            "e2e_8tenant_thrashing_2slots_48reqs_83mib_7mod": {
                "legacy_naive_sync_wall_sec": round(e2e_naive_s, 3),
                "mflashkv_lookahead_pipelined_wall_sec": round(e2e_pipe_s, 3),
                "wall_saved_ms_per_swap": round(((e2e_naive_s - e2e_pipe_s) * 1000.0) / 48.0, 3),
                "end_to_end_thrashing_speedup": round(e2e_naive_s / max(e2e_pipe_s, 1e-6), 3),
                "exact_token_match_all_48_requests": bool(seqs_naive == seqs_pipe),
            },
        }
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
