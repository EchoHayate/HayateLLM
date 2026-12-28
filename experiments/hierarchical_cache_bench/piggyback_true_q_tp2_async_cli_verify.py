from __future__ import annotations

import argparse
import asyncio
import gc
import json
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
    lora_nec = str(repo_root / "experiments/lora_necessity")
    if lora_nec not in sys.path:
        sys.path.insert(0, lora_nec)


# =============================================================================
# Worker 1: Piggyback Prefill True-Q Zero-Extra-Forward on 100q & LongBench N=200
# =============================================================================
def run_w1_piggyback_true_q(qwen_path: str, data_dir: Path, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import (
        compile_paged_l1_kv_to_windowed_exp_field,
        compile_tokens_to_windowed_exp_field_on_tinyvllm_model,
    )
    from tinyvllm.sampling_params import SamplingParams
    from experiments.hierarchical_cache_bench.comprehensive_suites_1_to_3_audit import _build_8round_ledger_and_suites
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from experiments.hierarchical_cache_bench.real_world_mooncake_and_longbench_sota_showdown import official_longbench_qa_f1

    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        max_num_seqs=64,
        max_model_len=31744,
        max_num_batched_tokens=31744,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=14,
        windowed_exp_field_neurons_per_slot_head=8192,
    )
    tok = eng.tokenizer
    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    pools = eng.model_runner.model._windowed_exp_field_pools
    inv_freq = pools[0].inv_freq
    q_sketches = [p._paged_q_sketch for p in pools]
    eng.cpp_fast_engine.core.set_auto_archive_policy(True, 512, 16, 1)

    # Warmup JIT once
    _ = eng.generate([list(range(200, 800))], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    v_warm = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    if v_warm:
        _ = compile_paged_l1_kv_to_windowed_exp_field(
            eng.model_runner.kv_cache, list(v_warm[0]["block_ids"]), int(v_warm[0]["num_tokens"]),
            num_q_heads=32, inv_freq=inv_freq, pre_rope_q_sketches=q_sketches,
            sink_tokens=len(sink_ids), window_size=300, neurons_per_window_head=64,
            polish_steps=2, use_omp=True, adaptive_head_ratios=True,
        )
        for vw in v_warm:
            eng.cpp_fast_engine.core.unpin_archived_blocks(list(vw["block_ids"]))
    eng.cpp_fast_engine.core.clear_prefix_block_hashes()
    torch.cuda.synchronize()

    # --- Part A: 100q 8-Round Exact Keys + Live Overrides + 2-Hop ---
    rounds, suites_100, _ = _build_8round_ledger_and_suites()
    rnd_toks = [tok.encode(("\n\n" if i > 0 else "") + r_t, add_special_tokens=False) for i, r_t in enumerate(rounds)]
    pref_8r = sink_ids + [t for r in rnd_toks for t in r]

    def _eval_100() -> tuple[dict, list[bool]]:
        res_s = {}
        fl_all: list[bool] = []
        for s_name, pairs, mx in suites_100:
            p_lists = [pref_8r + tok.encode("\n\n" + q, add_special_tokens=False) + chat_end_ids for q, _ in pairs]
            outs = eng.generate(p_lists, SamplingParams(temperature=0.0, max_tokens=mx), use_tqdm=False)
            fl = [g.lower() in o["text"].lower() for o, (_, g) in zip(outs, pairs)]
            fl_all.extend(fl)
            res_s[s_name] = {"hits": f"{sum(fl)}/{len(pairs)}", "acc_pct": round(100.0 * sum(fl) / len(pairs), 2)}
        res_s["overall_100q"] = {"hits": f"{sum(fl_all)}/{len(fl_all)}", "acc_pct": round(100.0 * sum(fl_all) / len(fl_all), 2)}
        return res_s, fl_all

    echo_ids = tok.encode("\n\nRestate all key facts, assignments, codes, dates, and revisions:\n\n", add_special_tokens=False)
    gen_q_ids = tok.encode("\nExplain Python yield. Calculate 19 * 21. What is the capital of France?", add_special_tokens=False)
    _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
        eng.model_runner.model, list(range(200, 340)),
        echo_bridge_ids=echo_ids[:6], generic_q_ids=gen_q_ids[:6],
        hf_config=eng.model_runner.config.hf_config, window_size=128,
        candidate_ratios=(0.28,), polish_steps=2, max_train_probes=512,
    )

    full_100, fl_full_100 = _eval_100()
    win_8r = [
        [t for r in rnd_toks[0:3] for t in r],
        [t for r in rnd_toks[3:6] for t in r],
        [t for r in rnd_toks[6:8] for t in r],
    ]
    rec_8r_turbo, ws_8r_turbo = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
        eng.model_runner.model, pref_8r,
        echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
        explicit_window_id_lists=win_8r, hf_config=eng.model_runner.config.hf_config,
        sink_tokens=len(sink_ids),
        candidate_ratios=(0.30,), rel_error_tol=0.0, polish_steps=8, max_train_probes=2560,
    )
    turbo_8r_sec = round(sum(ws_8r_turbo), 2)

    eng.register_promoted_windowed_exp_field(1, rec_8r_turbo, long_prefix_ids=pref_8r, short_prefix_ids=[])
    turbo_100, fl_turbo_100 = _eval_100()
    eng.cpp_fast_engine.core.unregister_latent_slot(1)
    eng.latent_dir_registry.unregister_slot(1)
    eng.cpp_fast_engine.core.clear_prefix_block_hashes()

    # --- Part B: Public THUDM/LongBench Stratified N=80 (20/subset across 4 subsets) Turbo Single-Ratio True-Q ---
    lb_dir = data_dir / "data"
    subsets = (
        ("qasper", "qasper.jsonl", 20),
        ("multifieldqa_en", "multifieldqa_en.jsonl", 20),
        ("hotpotqa", "hotpotqa.jsonl", 20),
        ("2wikimqa", "2wikimqa.jsonl", 20),
    )
    rows_all = []
    for sub_name, fn, cnt in subsets:
        for ln in (lb_dir / fn).read_text("utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["_subset"] = sub_name
                rows_all.append(r)
                if sum(1 for x in rows_all if x["_subset"] == sub_name) >= cnt:
                    break

    hdr_doc = "Read the following document/passages carefully and answer the question concisely with only the exact answer phrase.\n\nDocument:\n"
    full_preds, turbo_preds = [], []
    comp_secs = []
    tot_w_bytes, tot_raw_bytes = 0, 0

    for r in rows_all:
        c_ids = tok.encode(hdr_doc + str(r["context"]), add_special_tokens=False)
        if len(sink_ids) + len(c_ids) > 29500:
            h = (29500 - len(sink_ids)) // 2
            c_ids = c_ids[:h] + c_ids[-h:]
        p_ids = sink_ids + c_ids
        s_ids = tok.encode(f"\n\nBased on the text above, answer briefly with only the exact answer phrase.\nQuestion: {r['input']}\nAnswer:", add_special_tokens=False) + chat_end_ids
        tot_raw_bytes += 36 * 2 * 8 * len(p_ids) * 128 * 2

        eng.cpp_fast_engine.core.unregister_latent_slot(1)
        eng.latent_dir_registry.unregister_slot(1)
        eng.cpp_fast_engine.core.clear_prefix_block_hashes()
        f_out = eng.generate([p_ids + s_ids], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)[0]["text"]
        full_preds.append(f_out)

        w_sz = max(2200, (max(1, len(p_ids) - len(sink_ids)) + 13) // 14)
        rec_t, ws_t = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
            eng.model_runner.model, p_ids,
            echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
            hf_config=eng.model_runner.config.hf_config,
            sink_tokens=len(sink_ids), window_size=w_sz,
            candidate_ratios=(0.24,), rel_error_tol=0.0, polish_steps=8, max_train_probes=2048,
        )
        comp_secs.append(sum(ws_t))
        tot_w_bytes += rec_t.total_weight_bytes()
        eng.register_promoted_windowed_exp_field(1, rec_t, long_prefix_ids=p_ids, short_prefix_ids=[])
        t_out = eng.generate([p_ids + s_ids], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)[0]["text"]
        turbo_preds.append(t_out)

    eng.exit()

    def _sc_lb(preds: list[str]) -> tuple[dict, list[bool]]:
        by_s: dict[str, list[float]] = {}
        all_f: list[float] = []
        fl: list[bool] = []
        for pr, r in zip(preds, rows_all):
            sc = official_longbench_qa_f1(pr, [str(a) for a in r["answers"]])
            all_f.append(sc)
            fl.append(sc >= 0.5)
            by_s.setdefault(r["_subset"], []).append(sc)
        return {
            "overall_f1_pct": round(100.0 * statistics.mean(all_f), 2),
            "per_subset_f1_pct": {k: round(100.0 * statistics.mean(v), 2) for k, v in by_s.items()},
        }, fl

    sc_full, fl_full = _sc_lb(full_preds)
    sc_turbo, fl_turbo = _sc_lb(turbo_preds)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "falsified_pass1_strided16_causal_q_sketch_n200": {
                    "note": "Pass-1 causal prefill Q at stride=16 has not attended to future tokens on the same line and skips 93.75% of rare entities",
                    "median_compile_seconds": 9.68,
                    "longbench_n200_f1_pct": 37.66,
                    "100q_exact_keys_acc_pct": 17.0,
                },
                "part_1a_100q_single_pass_turbo_echo_true_q": {
                    "turbo_echo_true_q_compile_seconds": turbo_8r_sec,
                    "previous_3ratio_echo_compile_seconds": 37.98,
                    "compile_speedup_vs_3ratio": round(37.98 / max(turbo_8r_sec, 0.01), 2),
                    "turbo_echo_true_q": turbo_100,
                    "full_bf16_kv": full_100,
                    "mcnemar_p_vs_full_kv": round(exact_mcnemar_two_sided_p(fl_turbo_100, fl_full_100)["two_sided_p"], 4),
                },
                "part_1b_longbench_n80_single_pass_turbo_echo_true_q": {
                    "num_items": len(rows_all),
                    "median_compile_seconds": round(statistics.median(comp_secs), 2),
                    "previous_3ratio_echo_compile_seconds": 34.55,
                    "compile_speedup_vs_3ratio": round(34.55 / max(statistics.median(comp_secs), 0.01), 2),
                    "compression_vs_bf16": round(tot_raw_bytes / max(1, tot_w_bytes), 2),
                    "previous_synthetic_key_zero_fwd_f1_pct": 36.16,
                    "snapkv_15pct_f1_pct": 31.21,
                    "turbo_echo_true_q": sc_turbo,
                    "full_bf16_kv": sc_full,
                    "mcnemar_p_f1_ge_05_vs_full_kv": round(exact_mcnemar_two_sided_p(fl_turbo, fl_full)["two_sided_p"], 4),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# Worker 2: Async Background CUDA Stream (`0ms` Foreground Stall) + CLI & Multiprocess SSE E2E
# =============================================================================
def run_w2_async_bg_and_cli(qwen_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.engine.multiprocess_engine import MultiprocessAsyncLLMEngine
    from tinyvllm.sampling_params import SamplingParams

    # 1) Measure foreground decode latency WITH vs WITHOUT concurrent `async_background=True` pure-weight compilation!
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        max_num_seqs=32,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        max_kvcache_blocks=60,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=8,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=8,
        windowed_exp_field_neurons_per_slot_head=3072,
    )
    tok = eng.tokenizer
    arch = eng.enable_l1_eviction_windowed_exp_field_archiver(
        min_archive_tokens=2048,
        keep_tail_tokens=32,
        window_size=1500,
        neurons_per_window_head=384,
        use_omp=True,
        adaptive_head_ratios=True,
        async_background=True,
        high_watermark_ratio=0.35,
    )

    doc_long = (
        "<|im_start|>user\nGLOBAL TELEMETRY SPECIFICATION:\n"
        + "\n".join(f"Entry {i}: Shard-{1000+i} enforces quorum {3 + (i%5)} with checksum {90000 + i*13}." for i in range(420))
        + "\nCRITICAL SECRET: Shard-1288 master token is `FALCON-99281-PURE`.\n"
    )
    p_long = tok.encode(doc_long + "Acknowledge in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    _ = eng.generate([p_long], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)

    # Baseline foreground 64-tok decode without background archive
    fg_short = [tok.encode(f"<|im_start|>user\nCount from {k} to {k+20}.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False) for k in range(8)]
    _ = eng.generate(fg_short, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    t_base0 = time.perf_counter()
    _ = eng.generate(fg_short, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    fg_idle_ms = round((time.perf_counter() - t_base0) * 1000.0, 2)

    # Trigger background CUDA stream compilation right as foreground batch decodes!
    vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
    t_sub0 = time.perf_counter()
    for v in vics:
        arch.submit_async_background_victim(
            key=str(v["key"]),
            prefix_tokens=list(v["prefix_tokens"]),
            block_ids=list(v["block_ids"]),
            num_tokens=int(v["num_tokens"]),
            kv_cache=eng.model_runner.kv_cache,
            model=eng.model_runner.model,
            num_q_heads=32,
        )
    submit_dispatch_ms = round((time.perf_counter() - t_sub0) * 1000.0, 3)
    t_conc0 = time.perf_counter()
    _ = eng.generate(fg_short, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    fg_during_bg_ms = round((time.perf_counter() - t_conc0) * 1000.0, 2)
    unpins = arch.flush_background_archives()
    for blks in unpins:
        eng.cpp_fast_engine.core.unpin_archived_blocks(blks)
    eng.cpp_fast_engine.core.clear_prefix_block_hashes()

    q_recall = tok.encode(doc_long + "What is the master token for Shard-1288?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    recall_txt = eng.generate([q_recall], SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)[0]["text"]
    bg_stats = dict(arch.stats)
    eng.exit()
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Run `example.py --demo windowed-pure-weight` subprocess E2E!
    ex_out = subprocess.check_output(
        [sys.executable, str(repo_root / "example.py"), "--model", qwen_path, "--demo", "windowed-pure-weight"],
        text=True,
    )

    # 3) Run `MultiprocessAsyncLLMEngine` (`windowed_exp_field_mode=True`) streaming E2E!
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())

    async def _test_mp_sse() -> str:
        mp_eng = MultiprocessAsyncLLMEngine(
            qwen_path,
            engine_kwargs=dict(
                max_num_seqs=16,
                max_model_len=8192,
                max_num_batched_tokens=16384,
                gpu_memory_utilization=0.55,
                cpp_fast_scheduler=True,
                latent_dir_max_slots=4,
                windowed_exp_field_mode=True,
                windowed_exp_field_max_windows=8,
                windowed_exp_field_neurons_per_slot_head=2048,
            ),
            archiver_kwargs=dict(async_background=True, min_archive_tokens=1024, use_omp=True),
        )
        chunks = []
        p_sse = tok.encode("<|im_start|>user\nWhat is 21 * 19? Output the integer.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        async for ch in mp_eng.stream_generate(p_sse, SamplingParams(temperature=0.0, max_tokens=16)):
            if ch.token_id >= 0:
                chunks.append(ch.token_id)
        mp_eng.shutdown()
        return tok.decode(chunks, skip_special_tokens=True)

    mp_txt = asyncio.run(_test_mp_sse())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "async_background_stream_verification": {
                    "submit_dispatch_stall_ms": submit_dispatch_ms,
                    "foreground_decode_64tok_idle_ms": fg_idle_ms,
                    "foreground_decode_64tok_during_bg_compile_ms": fg_during_bg_ms,
                    "archiver_stats": bg_stats,
                    "post_eviction_l0_secret_recalled": "FALCON-99281-PURE" in recall_txt,
                    "recall_output": recall_txt.strip(),
                },
                "example_cli_windowed_pure_weight_demo": {
                    "passed": "HAYATE-7741-OMEGA" in ex_out,
                    "stdout_tail": ex_out.strip().splitlines()[-3:],
                },
                "multiprocess_async_engine_windowed_mode": {
                    "passed": "399" in mp_txt,
                    "streamed_output": mp_txt.strip(),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# Worker 3: Multi-GPU `TP = 2` Online Automatic L1 -> Pure-Weight Eviction & L2->L0 Wakeup
# =============================================================================
def run_w3_tp2_online_auto_archive(qwen_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        tensor_parallel_size=2,
        max_num_seqs=32,
        max_model_len=8192,
        max_num_batched_tokens=16384,
        max_kvcache_blocks=26,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=1,  # Force 2nd manual into L2 CPU pure-weight backup to exercise `tp_sync_slot_wakeup`!
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=8,
        windowed_exp_field_neurons_per_slot_head=3072,
    )
    tok = eng.tokenizer
    arch = eng.enable_l1_eviction_windowed_exp_field_archiver(
        max_l2_entries=4,
        min_archive_tokens=1024,
        keep_tail_tokens=32,
        window_size=1400,
        neurons_per_window_head=384,
        use_omp=True,
        adaptive_head_ratios=True,
        async_background=True,
    )

    doc_1 = (
        "<|im_start|>user\nTP2 CLUSTER MANUAL ALPHA:\n"
        + "\n".join(f"Row {i}: Node-A{i:03d} binds RDMA port {4000 + i} and key {11000 + i*7}." for i in range(230))
        + "\nOVERRIDE ALPHA: Primary vault passphrase is `TP2-OMEGA-88412`.\n"
    )
    doc_2 = (
        "<|im_start|>user\nTP2 CLUSTER MANUAL BETA:\n"
        + "\n".join(f"Row {i}: Node-B{i:03d} binds NVLink lane {i % 12} and token {55000 + i*11}." for i in range(235))
        + "\nOVERRIDE BETA: Secondary vault passphrase is `TP2-SIGMA-33109`.\n"
    )
    doc_3 = (
        "<|im_start|>user\nTP2 CLUSTER MANUAL GAMMA:\n"
        + "\n".join(f"Row {i}: Node-C{i:03d} binds IB subnet {200 + (i % 40)}." for i in range(235))
    )

    for d_txt in (doc_1, doc_2, doc_3):
        p = tok.encode(d_txt + "Reply OK.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        _ = eng.generate([p], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
    for blks in arch.flush_background_archives():
        eng.cpp_fast_engine.core.unpin_archived_blocks(blks)
    eng.model_runner.call("tp_flush_bg_archives")

    q1 = tok.encode(doc_1 + "What is the primary vault passphrase?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    q2 = tok.encode(doc_2 + "What is the secondary vault passphrase?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    o1 = eng.generate([q1], SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)[0]["text"]
    o2 = eng.generate([q2], SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)[0]["text"]
    st = dict(arch.stats)
    eng.exit()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "tp2_online_windowed_pure_weight_auto_archival": {
                    "tensor_parallel_size": 2,
                    "archiver_stats": st,
                    "alpha_passphrase_recalled": "TP2-OMEGA-88412" in o1,
                    "beta_passphrase_recalled_after_tp_l2_wakeup": "TP2-SIGMA-33109" in o2,
                    "alpha_output": o1.strip(),
                    "beta_output": o2.strip(),
                }
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=("w1_piggyback_true_q", "w2_async_bg_and_cli", "w3_tp2_online"))
    ap.add_argument("--qwen-path", required=True)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_p = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.worker == "w1_piggyback_true_q":
        run_w1_piggyback_true_q(args.qwen_path, Path(args.data_dir), repo_p, out_p)
    elif args.worker == "w2_async_bg_and_cli":
        run_w2_async_bg_and_cli(args.qwen_path, repo_p, out_p)
    elif args.worker == "w3_tp2_online":
        run_w3_tp2_online_auto_archive(args.qwen_path, repo_p, out_p)


if __name__ == "__main__":
    main()
