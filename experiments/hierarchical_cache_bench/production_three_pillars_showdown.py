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


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _run_pillar1_stochastic_cudagraph(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from experiments.hierarchical_cache_bench.three_way_hayate_vllm_sglang_showdown import (
        _build_deterministic_32k_queues,
    )
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    rec_32k = _build_synthetic_compiled_receipt_fast(
        36, 32, 8, 128, ctx_toks - 4, layer_group_size=3, rank=384, seed=2600
    )
    t16_prefs, q16_inter, q16_grp = _build_deterministic_32k_queues(16, 64, ctx_toks)
    _, q8_inter, q8_grp = _build_deterministic_32k_queues(8, 64, ctx_toks)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=16,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=n_pages * 16 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
    )
    for s_i in range(1, 9):
        eng.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[])

    # 1) Verify Philox RNG diversity inside captured fast_sample_graphs!
    sp_div = SamplingParams(temperature=0.85, top_p=0.95, top_k=50, max_tokens=24, ignore_eos=True)
    div_outs = [eng.generate([[1200 + j for j in range(32)]], sp_div, use_tqdm=False)[0]["token_ids"] for _ in range(4)]
    unique_trajectories = len({tuple(x) for x in div_outs})

    sp_warm = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, min_p=0.02, max_tokens=2, ignore_eos=True)
    sp_chat = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, min_p=0.02, max_tokens=128, ignore_eos=True)

    _ = eng.generate(q8_inter, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    # 2) Measure Old Eager Sampler fallback (temporarily hide fast_sample_graphs)
    saved_sample_graphs = dict(eng.cpp_fast_engine.fast_sample_graphs)
    eng.cpp_fast_engine.fast_sample_graphs.clear()
    t0 = time.perf_counter()
    _ = eng.generate(q8_inter, sp_chat, use_tqdm=False)
    torch.cuda.synchronize()
    eager_sampler_8t_s = time.perf_counter() - t0
    eng.cpp_fast_engine.fast_sample_graphs.update(saved_sample_graphs)

    # 3) Measure New In-Graph Fused GPU Stochastic Sampler (Temperature + Top-K + Top-P + Min-P inside CUDA Graph!)
    t0 = time.perf_counter()
    _ = eng.generate(q8_inter, sp_chat, use_tqdm=False)
    torch.cuda.synchronize()
    ingraph_8t_inter_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q8_grp, sp_chat, use_tqdm=False)
    torch.cuda.synchronize()
    ingraph_8t_grp_s = time.perf_counter() - t0

    for s_i in range(9, 17):
        eng.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[])
    _ = eng.generate(q16_inter, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = eng.generate(q16_inter, sp_chat, use_tqdm=False)
    torch.cuda.synchronize()
    ingraph_16t_inter_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q16_grp, sp_chat, use_tqdm=False)
    torch.cuda.synchronize()
    ingraph_16t_grp_s = time.perf_counter() - t0

    eng.exit()
    out_json.write_text(
        json.dumps(
            {
                "sampling_config": "temperature=0.7, top_p=0.9, top_k=50, min_p=0.02",
                "philox_rng_unique_trajectories_of_4": f"{unique_trajectories}/4",
                "eager_sampler_8t_interleaved_seconds": round(eager_sampler_8t_s, 2),
                "eager_sampler_8t_tok_per_s": round((64 * 128) / max(eager_sampler_8t_s, 1e-4), 1),
                "ingraph_8t_interleaved_seconds": round(ingraph_8t_inter_s, 2),
                "ingraph_8t_interleaved_tok_per_s": round((64 * 128) / max(ingraph_8t_inter_s, 1e-4), 1),
                "ingraph_8t_grouped_seconds": round(ingraph_8t_grp_s, 2),
                "ingraph_8t_grouped_tok_per_s": round((64 * 128) / max(ingraph_8t_grp_s, 1e-4), 1),
                "ingraph_16t_interleaved_seconds": round(ingraph_16t_inter_s, 2),
                "ingraph_16t_interleaved_tok_per_s": round((64 * 128) / max(ingraph_16t_inter_s, 1e-4), 1),
                "ingraph_16t_grouped_seconds": round(ingraph_16t_grp_s, 2),
                "ingraph_16t_grouped_tok_per_s": round((64 * 128) / max(ingraph_16t_grp_s, 1e-4), 1),
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_pillar2_multiprocess_128_sse(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from experiments.hierarchical_cache_bench.three_way_hayate_vllm_sglang_showdown import (
        _build_deterministic_32k_queues,
    )
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.async_llm_engine import AsyncLLMEngine
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.engine.multiprocess_engine import MultiprocessAsyncLLMEngine
    from tinyvllm.entrypoints.openai_server import OpenAIServingServer

    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    rec_32k = _build_synthetic_compiled_receipt_fast(
        36, 32, 8, 128, ctx_toks - 4, layer_group_size=3, rank=384, seed=2600
    )
    t8_prefs, q8_128, _ = _build_deterministic_32k_queues(8, 128, ctx_toks)

    async def _run_sse_load(srv_host: str, srv_port: int, n_clients: int):
        async def _client(idx: int):
            await asyncio.sleep((idx % 16) * 0.003)
            t_send = time.perf_counter()
            reader, writer = await asyncio.open_connection(srv_host, srv_port)
            payload = json.dumps(
                {
                    "model": "Qwen3-8B",
                    "prompt_token_ids": q8_128[idx],
                    "max_tokens": 64,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "top_k": 50,
                    "ignore_eos": True,
                    "stream": True,
                }
            ).encode("utf-8")
            hdr = (
                f"POST /v1/completions HTTP/1.1\r\n"
                f"Host: {srv_host}:{srv_port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n\r\n"
            ).encode("ascii") + payload
            writer.write(hdr)
            await writer.drain()

            first_s = None
            cnt = 0
            while True:
                line = await reader.readline()
                if not line:
                    break
                s_line = line.decode("utf-8", errors="ignore").strip()
                if s_line.startswith("data: "):
                    if s_line[6:] == "[DONE]":
                        break
                    if first_s is None:
                        first_s = time.perf_counter()
                    cnt += 1
            t_end = time.perf_counter()
            writer.close()
            await writer.wait_closed()
            ttft = ((first_s or t_end) - t_send) * 1000.0
            tpot = ((t_end - (first_s or t_send)) * 1000.0) / max(cnt - 1, 1)
            return ttft, tpot, cnt

        _ = await asyncio.gather(_client(0), _client(1))
        t0 = time.perf_counter()
        rows = await asyncio.gather(*[_client(i) for i in range(n_clients)])
        wall = time.perf_counter() - t0
        ttfts = sorted(x[0] for x in rows)
        tpots = sorted(x[1] for x in rows)
        tot = sum(x[2] for x in rows)
        return {
            "clients": n_clients,
            "total_tokens": tot,
            "wall_seconds": round(wall, 2),
            "online_sse_tok_per_s": round(tot / max(wall, 1e-4), 1),
            "median_ttft_ms": round(statistics.median(ttfts), 1),
            "p95_ttft_ms": round(ttfts[int(0.95 * (len(ttfts) - 1))], 1),
            "median_tpot_ms": round(statistics.median(tpots), 2),
            "p95_tpot_ms": round(tpots[int(0.95 * (len(tpots) - 1))], 2),
        }

    eng_kw = dict(
        max_num_seqs=128,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=8,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=n_pages * 8 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
    )

    # A) Detached Multi-Process EngineCore FIRST (parent HTTP/SSE frontend has 0 MB GPU footprint!)
    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()

    async def _bench_multiproc():
        mp_eng = MultiprocessAsyncLLMEngine(model_path, engine_kwargs=eng_kw)
        srv = OpenAIServingServer(mp_eng, model_name="Qwen3-8B")
        h, p = await srv.start("127.0.0.1", 0)
        try:
            for s_i in range(1, 9):
                mp_eng.register_promoted_latent_index_weights(
                    s_i, rec_32k, long_prefix_ids=t8_prefs[s_i - 1], short_prefix_ids=[]
                )
            m64 = await _run_sse_load(h, p, 64)
            m128 = await _run_sse_load(h, p, 128)
            return m64, m128
        finally:
            await srv.close()
            await mp_eng.shutdown()

    mp_64, mp_128 = asyncio.run(_bench_multiproc())

    # B) Single-process AsyncLLMEngine (shared GIL) at 64 & 128 clients
    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng_sp = LLMEngine(model_path, **eng_kw)
    for s_i in range(1, 9):
        eng_sp.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=t8_prefs[s_i - 1], short_prefix_ids=[])

    async def _bench_inproc():
        ae = AsyncLLMEngine(eng_sp)
        srv = OpenAIServingServer(ae, model_name="Qwen3-8B")
        h, p = await srv.start("127.0.0.1", 0)
        try:
            m64 = await _run_sse_load(h, p, 64)
            m128 = await _run_sse_load(h, p, 128)
            return m64, m128
        finally:
            await srv.close()
            await ae.shutdown()

    sp_64, sp_128 = asyncio.run(_bench_inproc())
    eng_sp.exit()

    out_json.write_text(
        json.dumps(
            {
                "in_process_shared_gil": {"clients_64": sp_64, "clients_128": sp_128},
                "detached_multiprocess_engine_core": {"clients_64": mp_64, "clients_128": mp_128},
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_pillar3_tp4_cpp17(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoTokenizer
    from experiments.hierarchical_cache_bench.three_way_hayate_vllm_sglang_showdown import (
        _build_deterministic_32k_queues,
    )
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    qa_prompts = [
        tok.encode(
            "<|im_start|>user\nThe vault launch code is ORION-7741. Reply with ONLY the exact code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ),
        tok.encode(
            "<|im_start|>user\nCompute 23 * 11. Reply with ONLY the integer.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        ),
    ]
    sp_qa = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=False)

    # First capture TP=1 reference greedy outputs on GPU 0 of visible set? No, we check exact gold QA + compare Python TP=4 vs C++17 TP=4!
    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    rec_32k = _build_synthetic_compiled_receipt_fast(
        36, 32, 8, 128, ctx_toks - 4, layer_group_size=3, rank=384, seed=2600
    )
    t16_prefs, q16_inter, q16_grp = _build_deterministic_32k_queues(16, 64, ctx_toks)
    _, q8_inter, q8_grp = _build_deterministic_32k_queues(8, 64, ctx_toks)

    # Run TP=1 reference greedy outputs in an isolated child process so rank0 never re-inits NCCL in-process!
    import subprocess
    import tempfile

    fd, ref_json_p = tempfile.mkstemp(prefix="hayate_tp1_ref_", suffix=".json")
    os.close(fd)
    try:
        ref_code = (
            "import json, os, socket, sys, time, torch\n"
            f"sys.path.insert(0, {str(repo_root)!r})\n"
            "from experiments.hierarchical_cache_bench.three_way_hayate_vllm_sglang_showdown import _build_deterministic_32k_queues\n"
            "from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import _build_synthetic_compiled_receipt_fast\n"
            "from tinyvllm.engine.llm_engine import LLMEngine\n"
            "from tinyvllm.sampling_params import SamplingParams\n"
            "with socket.socket() as s: s.bind(('127.0.0.1', 0)); os.environ['TINYVLLM_DIST_PORT'] = str(s.getsockname()[1])\n"
            "vis = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]\n"
            "os.environ['CUDA_VISIBLE_DEVICES'] = vis\n"
            "rec = _build_synthetic_compiled_receipt_fast(36, 32, 8, 128, 31996, layer_group_size=3, rank=384, seed=2600)\n"
            "t16, _, _ = _build_deterministic_32k_queues(16, 64, 32000)\n"
            "_, q8, _ = _build_deterministic_32k_queues(8, 64, 32000)\n"
            f"eng = LLMEngine({model_path!r}, max_num_seqs=64, max_model_len=2048, max_num_batched_tokens=16384, gpu_memory_utilization=0.55, enforce_eager=False, cpp_fast_scheduler=True, latent_dir_max_slots=16, latent_dir_layer_group_size=3, latent_dir_num_blocks_per_group=126*16+16, latent_dir_max_blocks_per_slot=126, latent_dir_max_rank=384)\n"
            "for i in range(1, 9): eng.register_promoted_latent_index_weights(i, rec, long_prefix_ids=t16[i-1], short_prefix_ids=[])\n"
            "outs = eng.generate(q8[:16], SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True), use_tqdm=False)\n"
            "eng.exit()\n"
            f"open({ref_json_p!r}, 'w').write(json.dumps([x['token_ids'] for x in outs]))\n"
        )
        subprocess.run([sys.executable, "-c", ref_code], check=True)
        tp1_ref_toks = json.loads(Path(ref_json_p).read_text("utf-8"))
    finally:
        try:
            os.unlink(ref_json_p)
        except OSError:
            pass

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    t_i0 = time.perf_counter()
    eng = LLMEngine(
        model_path,
        tensor_parallel_size=4,
        max_num_seqs=64,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=16,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=n_pages * 16 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
    )
    tp4_init_s = time.perf_counter() - t_i0

    qa_cpp = eng.generate(qa_prompts, sp_qa, use_tqdm=False)
    qa_pass = int("ORION-7741" in qa_cpp[0]["text"]) + int("253" in qa_cpp[1]["text"])

    for s_i in range(1, 9):
        eng.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[])

    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    sp_chat = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, max_tokens=128, ignore_eos=True)

    _ = eng.generate(q8_inter, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    cpp_tp4_outs = eng.generate(
        q8_inter[:16], SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True), use_tqdm=False
    )
    torch.cuda.synchronize()
    cpp_tp4_16x32_s = time.perf_counter() - t0
    token_matches = sum(
        sum(int(a == b) for a, b in zip(r_tp1, r_cpp["token_ids"]))
        for r_tp1, r_cpp in zip(tp1_ref_toks, cpp_tp4_outs)
    )

    t0 = time.perf_counter()
    _ = eng.generate(q8_inter, sp1, use_tqdm=False)
    torch.cuda.synchronize()
    tp4_pref_only_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q8_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    tp4_8t_inter_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q8_grp, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    tp4_8t_grp_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(q8_inter, sp_chat, use_tqdm=False)
    torch.cuda.synchronize()
    tp4_8t_stoch_s = time.perf_counter() - t0

    for s_i in range(9, 17):
        eng.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[])
    _ = eng.generate(q16_inter, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    _ = eng.generate(q16_inter, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    tp4_16t_inter_s = time.perf_counter() - t0

    eng.exit()
    dec_s = max(tp4_8t_inter_s - tp4_pref_only_s, 1e-4)
    out_json.write_text(
        json.dumps(
            {
                "tp_size": 4,
                "cpp17_tp4_init_seconds": round(tp4_init_s, 2),
                "qa_accuracy_check": f"{qa_pass}/2",
                "sample_qa_outputs": [r["text"].strip() for r in qa_cpp],
                "greedy_token_parity_vs_tp1_512toks": f"{token_matches}/512",
                "cpp17_tp4_16x32_s": round(cpp_tp4_16x32_s, 3),
                "prefill_only_64x64_seconds": round(tp4_pref_only_s, 3),
                "pure_decode_127steps_seconds": round(dec_s, 3),
                "pure_decode_tok_per_s": round((64 * 127) / dec_s, 1),
                "tenants_8_interleaved_seconds": round(tp4_8t_inter_s, 2),
                "tenants_8_interleaved_tok_per_s": round((64 * 128) / tp4_8t_inter_s, 1),
                "tenants_8_grouped_seconds": round(tp4_8t_grp_s, 2),
                "tenants_8_grouped_tok_per_s": round((64 * 128) / tp4_8t_grp_s, 1),
                "tenants_8_stochastic_top_p_top_k_tok_per_s": round((64 * 128) / tp4_8t_stoch_s, 1),
                "tenants_16_interleaved_seconds": round(tp4_16t_inter_s, 2),
                "tenants_16_interleaved_tok_per_s": round((64 * 128) / tp4_16t_inter_s, 1),
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_vllm_stochastic_32k(model_path: str, out_json: Path) -> None:
    from vllm import LLM, SamplingParams

    rng_state = 100
    t8_prefs = [[1000 + t * 50 + ((i * 7 + t) % 40) for i in range(32000)] for t in range(8)]
    q8_inter = [{"prompt_token_ids": t8_prefs[r % 8] + [5000 + r * 3 + j for j in range(64)]} for r in range(64)]
    q8_grp = [{"prompt_token_ids": t8_prefs[r // 8] + [5000 + r * 3 + j for j in range(64)]} for r in range(64)]
    _ = rng_state

    llm = LLM(
        model=model_path,
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    sp_w = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, min_p=0.02, max_tokens=2, ignore_eos=True)
    sp_c = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, min_p=0.02, max_tokens=128, ignore_eos=True)
    _ = llm.generate(q8_inter[:8], sp_w, use_tqdm=False)

    t0 = time.perf_counter()
    _ = llm.generate(q8_inter, sp_c, use_tqdm=False)
    s_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = llm.generate(q8_grp, sp_c, use_tqdm=False)
    s_grp = time.perf_counter() - t0

    out_json.write_text(
        json.dumps(
            {
                "engine": "Official vLLM 0.26.0 (FP8 + FlashInfer Top-P/Top-K Sampler)",
                "sampling_config": "temperature=0.7, top_p=0.9, top_k=50, min_p=0.02",
                "tenants_8_interleaved_seconds": round(s_inter, 2),
                "tenants_8_interleaved_tok_per_s": round((64 * 128) / s_inter, 1),
                "tenants_8_grouped_warm_seconds": round(s_grp, 2),
                "tenants_8_grouped_warm_tok_per_s": round((64 * 128) / s_grp, 1),
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_sglang_stochastic_32k(model_path: str, out_json: Path) -> None:
    import sglang as sgl

    t8_prefs = [[1000 + t * 50 + ((i * 7 + t) % 40) for i in range(32000)] for t in range(8)]
    q8_inter = [t8_prefs[r % 8] + [5000 + r * 3 + j for j in range(64)] for r in range(64)]
    q8_grp = [t8_prefs[r // 8] + [5000 + r * 3 + j for j in range(64)] for r in range(64)]

    eng = sgl.Engine(
        model_path=model_path,
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.55,
        context_length=32768,
        max_running_requests=64,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
    )
    sp_w = {"temperature": 0.7, "top_p": 0.9, "top_k": 50, "min_p": 0.02, "max_new_tokens": 2, "ignore_eos": True}
    sp_c = {"temperature": 0.7, "top_p": 0.9, "top_k": 50, "min_p": 0.02, "max_new_tokens": 128, "ignore_eos": True}
    _ = eng.generate(input_ids=q8_inter[:8], sampling_params=sp_w)

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q8_inter, sampling_params=sp_c)
    s_inter = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate(input_ids=q8_grp, sampling_params=sp_c)
    s_grp = time.perf_counter() - t0
    eng.shutdown()

    out_json.write_text(
        json.dumps(
            {
                "engine": "Official SGLang (FP8 E4M3 + FlashInfer Top-P/Top-K Sampler)",
                "sampling_config": "temperature=0.7, top_p=0.9, top_k=50, min_p=0.02",
                "tenants_8_interleaved_seconds": round(s_inter, 2),
                "tenants_8_interleaved_tok_per_s": round((64 * 128) / s_inter, 1),
                "tenants_8_grouped_warm_seconds": round(s_grp, 2),
                "tenants_8_grouped_warm_tok_per_s": round((64 * 128) / s_grp, 1),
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
            "pillar1-stochastic",
            "pillar2-mp-sse",
            "pillar3-tp4",
            "vllm-stochastic-fp8",
            "sglang-stochastic-fp8",
        ],
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "pillar1-stochastic":
        _run_pillar1_stochastic_cudagraph(args.model_path, repo_root, out_p)
    elif args.mode == "pillar2-mp-sse":
        _run_pillar2_multiprocess_128_sse(args.model_path, repo_root, out_p)
    elif args.mode == "pillar3-tp4":
        _run_pillar3_tp4_cpp17(args.model_path, repo_root, out_p)
    elif args.mode == "vllm-stochastic-fp8":
        _run_vllm_stochastic_32k(args.model_path, out_p)
    else:
        _run_sglang_stochastic_32k(args.model_path, out_p)


if __name__ == "__main__":
    main()
