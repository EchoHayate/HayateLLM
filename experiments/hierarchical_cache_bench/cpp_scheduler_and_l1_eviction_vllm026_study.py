from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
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


def _worker_hayate_32k_single_arm(model_path: str, repo_root: Path, use_cpp: bool, out_json: Path) -> None:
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
        36, 32, 8, 128, ctx_toks - 4, layer_group_size=4, rank=384, seed=32001
    )
    per_tenant_mib = round(rec_32k.total_bytes / (1024.0 * 1024.0), 2)

    t16_prefs, q16_interleaved, q16_grouped = _build_deterministic_32k_queues(16, 64, ctx_toks)
    _, q8_interleaved, q8_grouped = _build_deterministic_32k_queues(8, 64, ctx_toks)
    q13_odd = q8_interleaved[:13]

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    t_init0 = time.perf_counter()
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=512,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=bool(use_cpp),
        latent_dir_max_slots=16,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * 16 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
    )
    init_s = time.perf_counter() - t_init0
    if use_cpp:
        assert eng.cpp_fast_engine is not None, "C++17 scheduler failed to initialize!"

    for s_i in range(1, 9):
        eng.register_promoted_latent_index_weights(
            s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[]
        )

    sp32 = SamplingParams(temperature=0.0, max_tokens=32, ignore_eos=True)
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)

    outs_16 = [r["token_ids"] for r in eng.generate(q8_interleaved[:16], sp32, use_tqdm=False)]
    outs_13 = [r["token_ids"] for r in eng.generate(q13_odd, sp32, use_tqdm=False)]

    _ = eng.generate(q8_interleaved, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(q8_interleaved, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_8t_inter = time.perf_counter() - t0

    if not use_cpp:
        eng.exit()
        out_json.write_text(
            json.dumps(
                {
                    "outs_16": outs_16,
                    "outs_13": outs_13,
                    "tenants_8_interleaved_seconds": round(s_8t_inter, 2),
                    "tenants_8_interleaved_tok_per_s": round((64 * 128) / max(s_8t_inter, 1e-4), 1),
                },
                indent=2,
            )
            + "\n",
            "utf-8",
        )
        return

    torch.cuda.synchronize()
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

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(q16_grouped, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    s_16t_grp = time.perf_counter() - t0

    buckets = list(eng.cpp_fast_engine.graph_bs_list)
    eng.exit()
    out_json.write_text(
        json.dumps(
            {
                "per_tenant_state_mib": per_tenant_mib,
                "init_s": round(init_s, 2),
                "buckets": buckets,
                "outs_16": outs_16,
                "outs_13": outs_13,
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


def _build_32k_passkey_topics(tokenizer, num_topics: int = 14, target_prefix_tokens: int = 32000) -> list[dict]:
    # Build a rich, varied 40,000-token natural technical corpus ONCE, then slice distinct windows per topic!
    corpus_lines = []
    for sec in range(1, 220):
        corpus_lines.append(
            f"Section {sec}.1 [Infrastructure Audit]: Cluster rack R-{sec:03d} recorded p99 RPC latency of {11 + (sec * 7) % 83} us "
            f"across {4 + (sec % 12)} active NVMe-oF namespaces while maintaining background scrub bandwidth at {180 + (sec * 13) % 420} MB/s.\n"
            f"Section {sec}.2 [Scheduler Policy]: Cohort queue Q-{sec:03d} enforced credit quantum {64 + (sec * 16) % 512} KiB "
            f"with congestion window backoff factor 0.{35 + (sec % 55)} under dual-homed BGP session failover.\n"
            f"Section {sec}.3 [Memory Hierarchy]: Slab pool S-{sec:03d} pinned {(sec * 3) % 64 + 8} hugepages on NUMA node {sec % 2} "
            f"and verified zero ECC correctable syndromes over {24 + (sec * 5) % 120} continuous operational hours.\n"
        )
    base_pool_ids = tokenizer.encode("".join(corpus_lines), add_special_tokens=False)
    if len(base_pool_ids) < target_prefix_tokens * 2:
        base_pool_ids = base_pool_ids * ((target_prefix_tokens * 2 // len(base_pool_ids)) + 2)

    topics = []
    for t_idx in range(num_topics):
        code_early = f"ALPHA-{7100 + t_idx * 13}"
        code_mid = f"SIGMA-{8200 + t_idx * 17}"
        code_late = f"OMEGA-{9300 + t_idx * 19}"

        header = f"<|im_start|>user\n[DOSSIER ID: TOPIC-{t_idx:02d}]\nRead the following technical dossier carefully.\n\n"
        needle_e = f"\n[CRITICAL RECORD EARLY-{t_idx:02d}]: The primary vault override code for TOPIC-{t_idx:02d} is {code_early}.\n"
        needle_m = f"\n[CRITICAL RECORD MID-{t_idx:02d}]: The secondary relay calibration key for TOPIC-{t_idx:02d} is {code_mid}.\n"
        needle_l = f"\n[CRITICAL RECORD LATE-{t_idx:02d}]: The final checksum seal token for TOPIC-{t_idx:02d} is {code_late}.\n"

        hdr_ids = tokenizer.encode(header, add_special_tokens=False)
        ne_ids = tokenizer.encode(needle_e, add_special_tokens=False)
        nm_ids = tokenizer.encode(needle_m, add_special_tokens=False)
        nl_ids = tokenizer.encode(needle_l, add_special_tokens=False)

        rem = target_prefix_tokens - len(hdr_ids) - len(ne_ids) - len(nm_ids) - len(nl_ids)
        seg1 = int(rem * 0.15)
        seg2 = int(rem * 0.35)
        seg3 = int(rem * 0.35)
        seg4 = rem - seg1 - seg2 - seg3

        off = (t_idx * 1789) % 12000
        prefix_ids = (
            hdr_ids
            + base_pool_ids[off : off + seg1]
            + ne_ids
            + base_pool_ids[off + seg1 : off + seg1 + seg2]
            + nm_ids
            + base_pool_ids[off + seg1 + seg2 : off + seg1 + seg2 + seg3]
            + nl_ids
            + base_pool_ids[off + seg1 + seg2 + seg3 : off + rem]
        )
        assert len(prefix_ids) == target_prefix_tokens

        queries = [
            (
                "early_15pct",
                f"\n\nQuestion: What is the primary vault override code for TOPIC-{t_idx:02d}? Reply with ONLY the exact code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                code_early,
            ),
            (
                "mid_50pct",
                f"\n\nQuestion: What is the secondary relay calibration key for TOPIC-{t_idx:02d}? Reply with ONLY the exact code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                code_mid,
            ),
            (
                "late_85pct",
                f"\n\nQuestion: What is the final checksum seal token for TOPIC-{t_idx:02d}? Reply with ONLY the exact code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                code_late,
            ),
        ]
        q_items = []
        for depth_tag, q_str, gold in queries:
            q_ids = tokenizer.encode(q_str, add_special_tokens=False)
            q_items.append({"depth": depth_tag, "suffix_ids": q_ids, "gold": gold})

        topics.append({"topic_id": t_idx, "prefix_ids": prefix_ids, "queries": q_items})
    return topics


def _worker_l1_only_crosstopic(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    topics = _build_32k_passkey_topics(tok, num_topics=14, target_prefix_tokens=32000)
    sp_qa = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=False)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng = LLMEngine(
        model_path,
        max_num_seqs=16,
        max_model_len=32768,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
    )
    _ = eng.generate([[1000 + i for i in range(64)]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for t_i in range(4):
        _ = eng.generate([topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()
    cold_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate([topics[0]["prefix_ids"] + topics[0]["queries"][1]["suffix_ids"]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()
    hot_hit_s = time.perf_counter() - t0

    for t_i in range(4, 14):
        _ = eng.generate([topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()

    wave_secs = []
    correct = 0
    total = 0
    for r_wave in range(3):
        if r_wave > 0:
            for t_i in range(4, 14):
                _ = eng.generate([topics[t_i]["prefix_ids"] + topics[t_i]["queries"][r_wave]["suffix_ids"]], sp_qa, use_tqdm=False)
            torch.cuda.synchronize()
        t_w0 = time.perf_counter()
        for t_i in range(4):
            q_obj = topics[t_i]["queries"][r_wave]
            res = eng.generate([topics[t_i]["prefix_ids"] + q_obj["suffix_ids"]], sp_qa, use_tqdm=False)
            if q_obj["gold"] in res[0]["text"]:
                correct += 1
            total += 1
        torch.cuda.synchronize()
        wave_secs.append(time.perf_counter() - t_w0)

    eng.exit()
    out_json.write_text(
        json.dumps(
            {
                "cold_4topics_s": round(cold_s, 2),
                "hot_hit_s": round(hot_hit_s, 3),
                "wave_secs": [round(x, 3) for x in wave_secs],
                "correct": correct,
                "total": total,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _worker_hayate_auto_evict_crosstopic(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    topics = _build_32k_passkey_topics(tok, num_topics=14, target_prefix_tokens=32000)
    sp_qa = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=False)

    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    seg_pages = (8192 + 255) // 256 + 1
    tot_pages_6slots = ((32000 + 255) // 256 + 4) * 5 + 32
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
        latent_dir_num_blocks_per_group=tot_pages_6slots,
        latent_dir_max_blocks_per_slot=seg_pages,
        latent_dir_max_rank=512,
    )
    archiver = eng.enable_l1_eviction_latent_archiver(
        max_l2_entries=32,
        min_archive_tokens=4096,
        keep_tail_tokens=32,
        rank_k=512,
        rank_v=512,
        sink_tokens=4,
        segment_tokens=8192,
        pin_memory=True,
    )
    _ = eng.generate([[1000 + i for i in range(64)]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()

    # Cold Topic 0 + immediate hot L1 follow-up on Topic 0 (while guaranteed hot in L1!) + Cold Topic 1..3
    t0 = time.perf_counter()
    _ = eng.generate([topics[0]["prefix_ids"] + topics[0]["queries"][0]["suffix_ids"]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()
    t_c0 = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = eng.generate([topics[0]["prefix_ids"] + topics[0]["queries"][1]["suffix_ids"]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()
    hot_hit_s = time.perf_counter() - t0
    archives_during_hot = int(archiver.stats["l1_eviction_archives"])

    t0 = time.perf_counter()
    for t_i in range(1, 4):
        _ = eng.generate([topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()
    cold_s = t_c0 + (time.perf_counter() - t0)

    # Switch across Topic 4..13 -> automatically triggers pre-eviction zero-forward L1->L2 archival on Topic 0..3!
    for t_i in range(4, 14):
        _ = eng.generate([topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]], sp_qa, use_tqdm=False)
    torch.cuda.synchronize()

    archived_count = int(archiver.stats["l1_eviction_archives"])
    total_archive_s = float(archiver.stats["total_archive_seconds"])
    per_topic_zero_fwd_s = total_archive_s / max(archived_count, 1)

    # Re-mention Topic 0..3 across Reuse = 1, 2, 3 (even if Topic 4..13 keep interleaving, Topic 0..3 stay in L0/L2!)
    wave_secs = []
    correct = 0
    total = 0
    per_depth_correct = {"early_15pct": 0, "mid_50pct": 0, "late_85pct": 0}
    per_depth_total = {"early_15pct": 0, "mid_50pct": 0, "late_85pct": 0}

    for r_wave in range(3):
        t_w0 = time.perf_counter()
        for t_i in range(4):
            q_obj = topics[t_i]["queries"][r_wave]
            res = eng.generate([topics[t_i]["prefix_ids"] + q_obj["suffix_ids"]], sp_qa, use_tqdm=False)
            if q_obj["gold"] in res[0]["text"]:
                correct += 1
                per_depth_correct[q_obj["depth"]] += 1
            total += 1
            per_depth_total[q_obj["depth"]] += 1
        torch.cuda.synchronize()
        wave_secs.append(time.perf_counter() - t_w0)

    avg_wakeup_ms = archiver.stats["total_wakeup_ms"] / max(archiver.stats["l2_to_l0_wakeups"], 1)
    eng.exit()
    out_json.write_text(
        json.dumps(
            {
                "cold_4topics_s": round(cold_s, 2),
                "hot_hit_s": round(hot_hit_s, 3),
                "archives_during_hot": archives_during_hot,
                "archived_count": archived_count,
                "per_topic_zero_fwd_s": round(per_topic_zero_fwd_s, 2),
                "avg_wakeup_ms": round(avg_wakeup_ms, 2),
                "l2_to_l0_wakeups": int(archiver.stats["l2_to_l0_wakeups"]),
                "l0_direct_hits": int(archiver.stats["l0_direct_hits"]),
                "wave_secs": [round(x, 3) for x in wave_secs],
                "correct": correct,
                "total": total,
                "by_depth": {k: f"{per_depth_correct[k]}/{per_depth_total[k]}" for k in per_depth_total},
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _worker_vllm026_crosstopic(model_path: str, kv_dtype: str, out_json: Path) -> None:
    import vllm
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    topics = _build_32k_passkey_topics(tok, num_topics=14, target_prefix_tokens=32000)

    llm = LLM(
        model=model_path,
        kv_cache_dtype=kv_dtype,
        max_model_len=32768,
        max_num_seqs=16,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.55,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    sp_qa = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=False)
    _ = llm.generate([{"prompt_token_ids": [1000 + i for i in range(64)]}], sp_qa, use_tqdm=False)

    t0 = time.perf_counter()
    for t_i in range(4):
        _ = llm.generate(
            [{"prompt_token_ids": topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]}],
            sp_qa,
            use_tqdm=False,
        )
    cold_4topics_s = time.perf_counter() - t0

    for t_i in range(4, 14):
        _ = llm.generate(
            [{"prompt_token_ids": topics[t_i]["prefix_ids"] + topics[t_i]["queries"][0]["suffix_ids"]}],
            sp_qa,
            use_tqdm=False,
        )

    reuse_wave_secs = []
    correct = 0
    total = 0
    for r_wave in range(3):
        if r_wave > 0:
            for t_i in range(4, 14):
                _ = llm.generate(
                    [{"prompt_token_ids": topics[t_i]["prefix_ids"] + topics[t_i]["queries"][r_wave]["suffix_ids"]}],
                    sp_qa,
                    use_tqdm=False,
                )
        t_w0 = time.perf_counter()
        for t_i in range(4):
            q_obj = topics[t_i]["queries"][r_wave]
            outs = llm.generate(
                [{"prompt_token_ids": topics[t_i]["prefix_ids"] + q_obj["suffix_ids"]}],
                sp_qa,
                use_tqdm=False,
            )
            if q_obj["gold"] in outs[0].outputs[0].text:
                correct += 1
            total += 1
        reuse_wave_secs.append(time.perf_counter() - t_w0)

    out_json.write_text(
        json.dumps(
            {
                "vllm_version": vllm.__version__,
                "kv_cache_dtype": kv_dtype,
                "gpu_memory_utilization": 0.55,
                "cold_4topics_s": round(cold_4topics_s, 2),
                "correct": correct,
                "total": total,
                "wave_secs": [round(x, 3) for x in reuse_wave_secs],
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
            "hayate-py-32k",
            "hayate-cpp-32k",
            "l1-only-crosstopic",
            "hayate-auto-crosstopic",
            "vllm026-crosstopic",
        ],
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--kv-dtype", default="auto")
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "hayate-py-32k":
        _worker_hayate_32k_single_arm(args.model_path, repo_root, False, out_p)
    elif args.mode == "hayate-cpp-32k":
        _worker_hayate_32k_single_arm(args.model_path, repo_root, True, out_p)
    elif args.mode == "l1-only-crosstopic":
        _worker_l1_only_crosstopic(args.model_path, repo_root, out_p)
    elif args.mode == "hayate-auto-crosstopic":
        _worker_hayate_auto_evict_crosstopic(args.model_path, repo_root, out_p)
    else:
        _worker_vllm026_crosstopic(args.model_path, args.kv_dtype, out_p)


if __name__ == "__main__":
    main()
