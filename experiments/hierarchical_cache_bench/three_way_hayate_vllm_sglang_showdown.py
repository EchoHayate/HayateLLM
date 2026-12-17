from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import socket
import statistics
import sys
import time


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _build_deterministic_32k_queues(
    num_tenants: int,
    total_reqs: int,
    ctx_toks: int = 32000,
) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    tenant_prefixes = [
        [1500 + t_id * 41 + ((j * 7) % 600) for j in range(ctx_toks)]
        for t_id in range(num_tenants)
    ]
    interleaved = [
        tenant_prefixes[r_i % num_tenants] + [3500 + r_i + (j % 60) for j in range(64)]
        for r_i in range(total_reqs)
    ]
    reqs_per_t = total_reqs // num_tenants
    grouped = [
        tenant_prefixes[t_i] + [4500 + t_i * 16 + k_i + (j % 60) for j in range(64)]
        for t_i in range(num_tenants)
        for k_i in range(reqs_per_t)
    ]
    return tenant_prefixes, interleaved, grouped


def _run_sglang_32k(model_path: str, kv_dtype: str, out_json: Path) -> None:
    import sglang as sgl

    t_init0 = time.perf_counter()
    eng = sgl.Engine(
        model_path=model_path,
        kv_cache_dtype=kv_dtype,
        mem_fraction_static=0.55,
        context_length=32768,
        max_running_requests=64,
        attention_backend="flashinfer",
    )
    init_s = time.perf_counter() - t_init0

    sp_warm = {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True}
    sp128 = {"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": True}

    _ = eng.generate(input_ids=[[2000 + j for j in range(128)] for _ in range(8)], sampling_params=sp_warm)

    t8_prefs, q8_interleaved, q8_grouped = _build_deterministic_32k_queues(8, 64, 32000)
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q8_interleaved, sampling_params=sp128)
    s_8t_inter = time.perf_counter() - t0

    # Pre-warm RadixCache for 8 tenants, then measure Grouped Warm!
    _ = eng.generate(input_ids=[tp + [3100, 3101] for tp in t8_prefs], sampling_params=sp_warm)
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q8_grouped, sampling_params=sp128)
    s_8t_grp = time.perf_counter() - t0

    _, q16_interleaved, q16_grouped = _build_deterministic_32k_queues(16, 64, 32000)
    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q16_interleaved, sampling_params=sp128)
    s_16t_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q16_grouped, sampling_params=sp128)
    s_16t_grp = time.perf_counter() - t0

    eng.shutdown()
    out_json.write_text(
        json.dumps(
            {
                "engine": f"Official SGLang (RadixAttention + FlashInfer + CUDA Graph, kv={kv_dtype})",
                "mem_fraction_static": 0.55,
                "engine_init_seconds": round(init_s, 2),
                "tenants_8_reqs_64": {
                    "interleaved_seconds": round(s_8t_inter, 2),
                    "interleaved_output_tok_per_s": round((64 * 128) / max(s_8t_inter, 1e-4), 1),
                    "grouped_warm_radix_seconds": round(s_8t_grp, 2),
                    "grouped_warm_radix_output_tok_per_s": round((64 * 128) / max(s_8t_grp, 1e-4), 1),
                },
                "tenants_16_reqs_64": {
                    "interleaved_seconds": round(s_16t_inter, 2),
                    "interleaved_output_tok_per_s": round((64 * 128) / max(s_16t_inter, 1e-4), 1),
                    "grouped_radix_seconds": round(s_16t_grp, 2),
                    "grouped_radix_output_tok_per_s": round((64 * 128) / max(s_16t_grp, 1e-4), 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_hayate_qwen_32k_and_sse(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.async_llm_engine import AsyncLLMEngine
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.entrypoints.openai_server import OpenAIServingServer
    from tinyvllm.sampling_params import SamplingParams

    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    rec_32k = _build_synthetic_compiled_receipt_fast(
        36, 32, 8, 128, ctx_toks - 4, layer_group_size=4, rank=384, seed=32001
    )

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    t_i0 = time.perf_counter()
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=512,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=16,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * 16 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
    )
    init_s = time.perf_counter() - t_i0

    t16_prefs, q16_interleaved, q16_grouped = _build_deterministic_32k_queues(16, 64, ctx_toks)
    _, q8_interleaved, q8_grouped = _build_deterministic_32k_queues(8, 64, ctx_toks)

    for s_i in range(1, 9):
        eng.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[]
        )

    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    _ = eng.generate(q8_interleaved, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = eng.generate(q8_interleaved, sp1, use_tqdm=False)
    torch.cuda.synchronize()
    pref_only_8t_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q8_interleaved, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_8t_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q8_grouped, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_8t_grp = time.perf_counter() - t0

    for s_i in range(9, 17):
        eng.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[]
        )
    _ = eng.generate(q16_interleaved, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = eng.generate(q16_interleaved, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16t_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q16_grouped, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16t_grp = time.perf_counter() - t0

    # Live OpenAI HTTP/1.1 + SSE Online Dynamic Streaming Benchmark (32 staggered concurrent requests across 8 32K tenants!)
    async def _bench_live_sse():
        async_eng = AsyncLLMEngine(eng)
        srv = OpenAIServingServer(async_eng, model_name="Qwen3-8B")
        host, port = await srv.start("127.0.0.1", 0)
        try:
            async def _one_sse_client(idx: int):
                # Staggered dynamic arrival (every 8 ms -> joins running batch mid-flight!)
                await asyncio.sleep(idx * 0.008)
                t_send = time.perf_counter()
                reader, writer = await asyncio.open_connection(host, port)
                payload = json.dumps(
                    {
                        "model": "Qwen3-8B",
                        "prompt_token_ids": q8_interleaved[idx],
                        "max_tokens": 64,
                        "temperature": 0.0,
                        "ignore_eos": True,
                        "stream": True,
                    }
                ).encode("utf-8")
                req_hdr = (
                    f"POST /v1/completions HTTP/1.1\r\n"
                    f"Host: {host}:{port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(payload)}\r\n\r\n"
                ).encode("ascii") + payload
                writer.write(req_hdr)
                await writer.drain()

                first_tok_s = None
                chunk_cnt = 0
                while True:
                    line = await reader.readline()
                    if not line:
                        break
                    s_line = line.decode("utf-8", errors="ignore").strip()
                    if s_line.startswith("data: "):
                        data_str = s_line[6:]
                        if data_str == "[DONE]":
                            break
                        if first_tok_s is None:
                            first_tok_s = time.perf_counter()
                        chunk_cnt += 1
                t_end = time.perf_counter()
                writer.close()
                await writer.wait_closed()
                ttft = ((first_tok_s or t_end) - t_send) * 1000.0
                tpot = ((t_end - (first_tok_s or t_send)) * 1000.0) / max(chunk_cnt - 1, 1)
                return ttft, tpot, chunk_cnt

            # Warmup 2 SSE calls
            _ = await asyncio.gather(_one_sse_client(0), _one_sse_client(1))
            t_wall0 = time.perf_counter()
            stats_32 = await asyncio.gather(*[_one_sse_client(i) for i in range(32)])
            wall_s = time.perf_counter() - t_wall0
            ttfts = sorted(x[0] for x in stats_32)
            tpots = sorted(x[1] for x in stats_32)
            tot_toks = sum(x[2] for x in stats_32)
            return {
                "concurrent_sse_clients": 32,
                "total_streamed_tokens": tot_toks,
                "wall_seconds": round(wall_s, 2),
                "online_sse_tok_per_s": round(tot_toks / max(wall_s, 1e-4), 1),
                "median_ttft_ms": round(statistics.median(ttfts), 1),
                "p95_ttft_ms": round(ttfts[int(0.95 * (len(ttfts) - 1))], 1),
                "median_tpot_ms": round(statistics.median(tpots), 2),
                "p95_tpot_ms": round(tpots[int(0.95 * (len(tpots) - 1))], 2),
            }
        finally:
            await srv.close()
            await async_eng.shutdown()

    sse_metrics = asyncio.run(_bench_live_sse())
    eng.exit()

    out_json.write_text(
        json.dumps(
            {
                "engine": "HayateLLM (C++17 + Group-Cached cuBLAS & One-Pass Triton Prefill + Pair-Coalesced INT8 CUDA Graph)",
                "engine_init_seconds": round(init_s, 2),
                "prefill_only_64x64_8slots_seconds": round(pref_only_8t_s, 3),
                "decode_only_127steps_seconds": round(s_8t_inter - pref_only_8t_s, 3),
                "pure_decode_tok_per_s": round((64 * 127) / max(s_8t_inter - pref_only_8t_s, 1e-4), 1),
                "tenants_8_reqs_64": {
                    "interleaved_seconds": round(s_8t_inter, 2),
                    "interleaved_output_tok_per_s": round((64 * 128) / max(s_8t_inter, 1e-4), 1),
                    "grouped_warm_seconds": round(s_8t_grp, 2),
                    "grouped_warm_output_tok_per_s": round((64 * 128) / max(s_8t_grp, 1e-4), 1),
                },
                "tenants_16_reqs_64": {
                    "interleaved_seconds": round(s_16t_inter, 2),
                    "interleaved_output_tok_per_s": round((64 * 128) / max(s_16t_inter, 1e-4), 1),
                    "grouped_seconds": round(s_16t_grp, 2),
                    "grouped_output_tok_per_s": round((64 * 128) / max(s_16t_grp, 1e-4), 1),
                },
                "live_openai_http_sse_streaming_32_staggered_32k_clients": sse_metrics,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_hayate_llama31_native(llama_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoTokenizer
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(llama_path, use_fast=True)
    eot_id = tok.convert_tokens_to_ids("<|eot_id|>")
    stop_ids = [int(eot_id)] if isinstance(eot_id, int) and eot_id > 0 else []

    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    # Llama-3.1-8B: 32 layers, 32 Q heads, 8 KV heads, head_dim=128
    rec_32k = _build_synthetic_compiled_receipt_fast(
        32, 32, 8, 128, ctx_toks - 4, layer_group_size=4, rank=384, seed=31008
    )

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    t_i0 = time.perf_counter()
    eng = LLMEngine(
        llama_path,
        max_num_seqs=64,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=16,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * 16 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
    )
    init_s = time.perf_counter() - t_i0

    # 1) Verify real-language QA accuracy + Llama-3.1 RoPE scaling + custom `<|eot_id|>` stop_token_ids!
    qa_prompts = [
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": "The secret launch key is TITAN-9482. Reply with ONLY the exact launch key."}],
                tokenize=False,
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        ),
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": "What is 19 * 7? Reply with ONLY the integer."}],
                tokenize=False,
                add_generation_prompt=True,
            ),
            add_special_tokens=False,
        ),
    ]
    qa_outs = eng.generate(
        qa_prompts,
        SamplingParams(temperature=0.0, max_tokens=16, stop_token_ids=stop_ids),
        use_tqdm=False,
    )
    qa_pass = int("TITAN-9482" in qa_outs[0]["text"]) + int("133" in qa_outs[1]["text"])

    # 2) Benchmark 8 & 16 32K Tenants on native Meta-Llama-3.1-8B-Instruct!
    t16_prefs, q16_interleaved, q16_grouped = _build_deterministic_32k_queues(16, 64, ctx_toks)
    _, q8_interleaved, q8_grouped = _build_deterministic_32k_queues(8, 64, ctx_toks)

    for s_i in range(1, 9):
        eng.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[]
        )

    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)

    _ = eng.generate(q8_interleaved, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = eng.generate(q8_interleaved, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_8t_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q8_grouped, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_8t_grp = time.perf_counter() - t0

    for s_i in range(9, 17):
        eng.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[]
        )
    _ = eng.generate(q16_interleaved, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = eng.generate(q16_interleaved, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16t_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q16_grouped, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16t_grp = time.perf_counter() - t0

    eng.exit()
    out_json.write_text(
        json.dumps(
            {
                "model": "Meta-Llama-3.1-8B-Instruct (Native LlamaForCausalLM + Llama3 Smooth RoPE + C++17 Scheduler)",
                "engine_init_seconds": round(init_s, 2),
                "native_qa_and_eot_stop_check": f"{qa_pass}/2",
                "sample_outputs": [r["text"].strip() for r in qa_outs],
                "tenants_8_reqs_64": {
                    "interleaved_seconds": round(s_8t_inter, 2),
                    "interleaved_output_tok_per_s": round((64 * 128) / max(s_8t_inter, 1e-4), 1),
                    "grouped_warm_seconds": round(s_8t_grp, 2),
                    "grouped_warm_output_tok_per_s": round((64 * 128) / max(s_8t_grp, 1e-4), 1),
                },
                "tenants_16_reqs_64": {
                    "interleaved_seconds": round(s_16t_inter, 2),
                    "interleaved_output_tok_per_s": round((64 * 128) / max(s_16t_inter, 1e-4), 1),
                    "grouped_seconds": round(s_16t_grp, 2),
                    "grouped_output_tok_per_s": round((64 * 128) / max(s_16t_grp, 1e-4), 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_hayate_bg_async_evict(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoTokenizer
    from experiments.hierarchical_cache_bench.cpp_scheduler_and_l1_eviction_vllm026_study import (
        _build_32k_passkey_topics,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    topics = _build_32k_passkey_topics(tok, num_topics=12, target_prefix_tokens=32000)
    sp_qa = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=False)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    seg_pages = (8192 + 255) // 256 + 1
    tot_pages = ((32000 + 255) // 256 + 4) * 5 + 32
    eng = LLMEngine(
        model_path,
        max_num_seqs=16,
        max_model_len=32768,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=5,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=tot_pages,
        latent_dir_max_blocks_per_slot=seg_pages,
        latent_dir_max_rank=512,
    )
    archiver = eng.enable_l1_eviction_latent_archiver(
        max_l2_entries=16,
        min_archive_tokens=4096,
        keep_tail_tokens=32,
        rank_k=512,
        rank_v=512,
        sink_tokens=4,
        segment_tokens=8192,
        pin_memory=True,
        async_background=True,
        high_watermark_ratio=0.10,  # Proactively archive idle 32K topics in background!
    )
    _ = eng.generate([[1000 + i for i in range(64)]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()

    # Chat on Topic 0, 1, 2 with realistic user reading pauses while background CUDA stream compresses idle topics!
    fg_turn_latencies = []
    for t_i in range(3):
        t0 = time.perf_counter()
        _ = eng.generate([topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]], sp_qa, use_tqdm=False)
        torch.cuda.synchronize()
        fg_turn_latencies.append(round(time.perf_counter() - t0, 2))
        for blks in archiver.flush_background_archives():
            eng.cpp_fast_engine.core.unpin_archived_blocks(blks)

    # Switch across Topic 3..11 (9 intervening 32K topics -> Topic 0..2 completely evicted from L1, 0s stall for Topic 0..2!)
    # Disable further archival on transient Topic 3..11 if we only want to measure zero-stall eviction of pre-archived Topic 0..2,
    # OR let background thread keep archiving! Let's flush between turns to simulate user reading pause (0s foreground stall!).
    fg_switch_latencies = []
    for t_i in range(3, 12):
        t_s0 = time.perf_counter()
        _ = eng.generate([topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]], sp_qa, use_tqdm=False)
        torch.cuda.synchronize()
        fg_switch_latencies.append(round(time.perf_counter() - t_s0, 2))
        for blks in archiver.flush_background_archives():
            eng.cpp_fast_engine.core.unpin_archived_blocks(blks)

    # Re-mention Topic 0..2 -> instant L2 -> L0 wakeup!
    t_re0 = time.perf_counter()
    correct = 0
    for t_i in range(3):
        q_obj = topics[t_i]["queries"][1]
        res = eng.generate([topics[t_i]["prefix_ids"] + q_obj["suffix_ids"]], sp_qa, use_tqdm=False)
        if q_obj["gold"] in res[0]["text"]:
            correct += 1
    torch.cuda.synchronize()
    remention_3topics_s = time.perf_counter() - t_re0

    fg_stall = float(archiver.stats["foreground_stall_seconds"])
    bg_cnt = int(archiver.stats["async_bg_archives"])
    eng.exit()

    out_json.write_text(
        json.dumps(
            {
                "mode": "High-Watermark Proactive Background CUDA-Stream L1->L2 Eviction",
                "initial_3_topic_turn_latencies_s": fg_turn_latencies,
                "switch_9_new_32k_topics_per_turn_s": fg_switch_latencies,
                "foreground_eviction_stall_seconds": round(fg_stall, 4),
                "async_background_archived_topics": bg_cnt,
                "remention_3_evicted_32k_topics_s": round(remention_3topics_s, 3),
                "remention_passkey_accuracy": f"{correct}/3",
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
            "sglang-32k",
            "hayate-qwen-32k-and-sse",
            "hayate-llama31-native",
            "hayate-bg-async-evict",
        ],
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--kv-dtype", default="auto")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "sglang-32k":
        _run_sglang_32k(args.model_path, args.kv_dtype, out_p)
    elif args.mode == "hayate-qwen-32k-and-sse":
        _run_hayate_qwen_32k_and_sse(args.model_path, repo_root, out_p)
    elif args.mode == "hayate-llama31-native":
        _run_hayate_llama31_native(args.model_path, repo_root, out_p)
    else:
        _run_hayate_bg_async_evict(args.model_path, repo_root, out_p)


if __name__ == "__main__":
    main()
