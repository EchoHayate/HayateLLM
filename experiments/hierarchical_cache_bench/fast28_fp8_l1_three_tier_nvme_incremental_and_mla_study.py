"""Four-Pillar Systems & Architecture Upgrade Empirical Suite for HayateLLM (USENIX FAST '28 Edition):

  - Worker 1 (`w1_fp8_l1`): Native `FP8 (E4M3)` L1 Paged KV vs `BF16` L1 Paged KV on all 78 real variable-length
    `LongMemEval` knowledge-update sessions (`Qwen3-8B`) — measuring 2.00x HBM capacity, un-evicted multi-wave
    throughput speedup, matched 16K B=1/B=16 decode TPOT latency, and N=78 QA accuracy parity (paired McNemar p).
  - Worker 2 (`w2_three_tier_nvme`): Compressed 3-Tier `L0 (HBM) <-> Byte-Bounded L2 (Pinned DRAM) <-> Async L3 (NVMe SSD)`
    with wave-pipelined async NVMe prefetch vs Raw Uncompressed `FP8 KV` DRAM+NVMe offload and GPU-only recompute
    across 36 long-context multi-wave workloads under a strict 1.5 GiB Host DRAM cap on physical NVMe storage.
  - Worker 3 (`w3_incremental_window`): Rolling `O(1)` Incremental Single-Window Pure-Weight Sealing (`~1.8s`/win)
    vs Monolithic Full-Prefix Re-Compilation & `Full BF16 KV` across an 8-round growing agent session (`100` probes).
  - Worker 4 (`w4_deepseek_mla`): Real `DeepSeek-V2-Lite-Chat` (`kv_lora_rank=512`, `qk_rope_head_dim=64`) Multi-Head
    Latent Attention (`MLA`) spectral-entropy, logit KL, & 24-passkey exact QA headroom audit vs `Qwen3-8B` GQA.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import sys
import time


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


# =============================================================================
# WORKER 1: Native FP8 (E4M3) L1 Paged KV vs BF16 L1 Paged KV (Full N=78 LongMemEval)
# =============================================================================
def run_w1_fp8_l1(qwen_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams
    from experiments.hierarchical_cache_bench.comprehensive_suites_1_to_3_audit import _format_lme_session
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        exact_mcnemar_two_sided_p,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
    )

    ku78_dir = repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full"
    bundle = load_verified_public_mem_bundle(ku78_dir)
    items = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    oracles = {x["id"]: x for x in bundle["sealed_oracles"]["longmemeval_ku78_oracles"]}

    # Under `gpu_memory_utilization=0.76` (~43 GiB KV budget after 16 GiB weights on 80 GB A100):
    #   - FP8 L1 (`72 KB/tok`) holds ~625K tokens -> fits ALL 78 LongMemEval sessions (~570K tokens) in HBM with 0 thrashing!
    #   - BF16 L1 (`144 KB/tok`) holds ~312K tokens -> overflows on 78 sessions (~570K tokens) and thrashes every wave!
    arm_results: dict[str, dict] = {}
    preds_by_arm: dict[str, list[bool]] = {}

    for arm_name, kv_dt in (("bf16_l1", "auto"), ("fp8_e4m3_l1", "fp8")):
        os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
        eng = LLMEngine(
            qwen_path,
            max_num_seqs=32,
            max_model_len=24576,
            max_num_batched_tokens=24576,
            gpu_memory_utilization=0.76,
            kv_cache_dtype=kv_dt,
            enforce_eager=False,
            cpp_fast_scheduler=True,
        )
        tok = eng.tokenizer
        vis_blocks = int(eng.model_runner.config.num_kvcache_blocks)
        vis_tokens = vis_blocks * int(eng.model_runner.block_size)
        kv_elem_bytes = int(eng.model_runner.kv_cache.element_size())

        w1_prompts, w2_prompts, gold_answers = [], [], []
        total_prefix_toks = 0
        for it in items:
            ora = oracles[it["id"]]
            ctx_body = "\n\n".join(_format_lme_session(s) for s in it["sessions"])
            ctx_hdr = (
                "<|im_start|>user\n# Multi-Session Conversation History\n"
                f"{ctx_body}\n\n"
                "Based strictly on the conversation history above (using the most recent update if any fact changed), "
                "answer concisely and end with `FINAL_ANSWER: <answer>`.\n"
            )
            hdr_ids = tok.encode(ctx_hdr, add_special_tokens=False)
            if len(hdr_ids) > 22000:
                hdr_ids = hdr_ids[:1024] + hdr_ids[-(22000 - 1024) :]
            total_prefix_toks += len(hdr_ids)
            s1_suf = tok.encode(
                f"Warmup Check ({ora['session1_date']}): Briefly state the main topic discussed in the latest session.\n"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False,
            )
            s2_suf = tok.encode(
                f"Current Date: {ora['question_date']}\nQuestion: {ora['question']}\n"
                "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False,
            )
            w1_prompts.append(hdr_ids + s1_suf)
            w2_prompts.append(hdr_ids + s2_suf)
            gold_answers.append(ora["latest_answer"])

        sp = SamplingParams(temperature=0.0, max_tokens=48)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        o_w1 = eng.generate(w1_prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        t_mid = time.perf_counter()
        o_w2 = eng.generate(w2_prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        w1_s = round(t_mid - t0, 3)
        w2_s = round(t_end - t_mid, 3)
        tot_s = round(t_end - t0, 3)
        gen_toks = sum(len(x["token_ids"]) for x in o_w1) + sum(len(x["token_ids"]) for x in o_w2)

        f1_vals: list[float] = []
        judge_prompts = []
        for it, g_ans, r2 in zip(items, gold_answers, o_w2):
            ora = oracles[it["id"]]
            sc = compute_token_f1_and_containment(r2["text"], g_ans)
            f1_vals.append(float(sc["f1"]))
            cand = extract_final_short_answer(r2["text"])
            jp = (
                "<|im_start|>user\nJudge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
                "(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\n"
                f"Question: {ora['question']}\nGold Answer: {g_ans}\nCandidate Answer: {cand}\n"
                "Output ONLY `VERDICT: YES` or `VERDICT: NO`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            judge_prompts.append(tok.encode(jp, add_special_tokens=False))
        j_outs = eng.generate(judge_prompts, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
        hits_flags = ["VERDICT: YES" in o["text"].upper() for o in j_outs]
        preds_by_arm[arm_name] = hits_flags

        # Measure matched 16K-context B=1 & B=16 hot-HBM decode TPOT (64 decode steps)
        long_16k = tok.encode(
            "<|im_start|>user\n" + ("System log alpha beta gamma delta epsilon zeta. " * 1950),
            add_special_tokens=False,
        )[:16000]
        _ = eng.generate([long_16k + [100, 101]], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()
        tb1 = time.perf_counter()
        _ = eng.generate([long_16k + [201, 202]], SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()
        b1_tpot_ms = round(((time.perf_counter() - tb1) * 1000.0) / 64.0, 2)

        b16_reqs = [long_16k + [300 + i, 400 + i] for i in range(16)]
        torch.cuda.synchronize()
        tb16 = time.perf_counter()
        _ = eng.generate(b16_reqs, SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()
        b16_tpot_ms = round(((time.perf_counter() - tb16) * 1000.0) / 64.0, 2)

        arm_results[arm_name] = {
            "kv_element_bytes": kv_elem_bytes,
            "visible_l1_blocks": vis_blocks,
            "visible_l1_tokens_capacity": vis_tokens,
            "workload_active_prefix_tokens": total_prefix_toks,
            "wave1_cold_seconds": w1_s,
            "wave2_reuse_seconds": w2_s,
            "total_wall_seconds": tot_s,
            "output_tok_per_s": round(gen_toks / max(tot_s, 1e-6), 2),
            "longmemeval_ku78_hits": f"{sum(hits_flags)}/{len(hits_flags)}",
            "longmemeval_ku78_acc_pct": round(100.0 * sum(hits_flags) / len(hits_flags), 2),
            "longmemeval_ku78_mean_f1": round(sum(f1_vals) / len(f1_vals), 4),
            "hot_16k_b1_tpot_ms": b1_tpot_ms,
            "hot_16k_b16_step_tpot_ms": b16_tpot_ms,
        }
        eng.exit()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    mcn = exact_mcnemar_two_sided_p(preds_by_arm["fp8_e4m3_l1"], preds_by_arm["bf16_l1"])
    speedup_w2 = round(
        arm_results["bf16_l1"]["wave2_reuse_seconds"] / max(arm_results["fp8_e4m3_l1"]["wave2_reuse_seconds"], 1e-6), 2
    )
    speedup_tot = round(
        arm_results["bf16_l1"]["total_wall_seconds"] / max(arm_results["fp8_e4m3_l1"]["total_wall_seconds"], 1e-6), 2
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "1_native_fp8_l1_vs_bf16_l1_variable_length_study": {
                    "num_sessions": len(items),
                    "l1_token_capacity_ratio_fp8_over_bf16": round(
                        arm_results["fp8_e4m3_l1"]["visible_l1_tokens_capacity"]
                        / max(1, arm_results["bf16_l1"]["visible_l1_tokens_capacity"]),
                        2,
                    ),
                    "wave2_reuse_speedup_fp8_vs_bf16": speedup_w2,
                    "end_to_end_speedup_fp8_vs_bf16": speedup_tot,
                    "mcnemar_fp8_vs_bf16": mcn,
                    "arms": arm_results,
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# =============================================================================
# WORKER 2: Compressed 3-Tier (HBM + Bounded DRAM + Async NVMe) vs Raw KV Offload
# =============================================================================
def run_w2_three_tier_nvme(qwen_path: str, nvme_dir: Path, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    nvme_dir.mkdir(parents=True, exist_ok=True)

    # 36 distinct ~6.4K-token tenant manuals (`~230K` tokens = `15.8 GiB` in raw FP8 KV, `31.6 GiB` in BF16 KV),
    # served under a tight GPU L1 (`max_kvcache_blocks=320` = 81.9K L1 tokens = 12 concurrent tenants)
    # AND a strict Host Pinned DRAM (`L2`) cap (`1.5 GiB`), forcing spillover onto physical NVMe SSD (`nvme_dir`)
    # across 3 waves (`36 x 3 = 108` requests, 48 output tokens each)!
    num_tenants = 36
    batch_wave = 12
    dram_cap_bytes = int(1.5 * (1024 ** 3))
    docs: list[str] = []
    codes: list[str] = []
    filler = (
        "Distributed storage cluster specification enforces end-to-end CRC64 checksums, NVMe-oF queue isolation, "
        "deterministic Erasure-Coding stripe reconstruction, and strict tail-latency SLO bounds across zones. "
    )
    for t_i in range(num_tenants):
        secret = f"NVME-TIER-{10000 + t_i * 137}"
        codes.append(secret)
        body = "\n".join(f"Tenant-{t_i:02d} Block-{r:03d}: {filler * 2}" for r in range(88))
        docs.append(
            f"<|im_start|>user\n# Tenant {t_i:02d} Storage Runbook\n{body}\n"
            f"Critical Master Key for Tenant-{t_i:02d}: `{secret}`.\nAnswer with the exact key.\n"
        )

    # Arm A: GPU-Only FP8 L1 (`max_kvcache_blocks=320`, 0 DRAM, 0 NVMe — recomputes evicted 6.4K prefixes on Waves 2 & 3)
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng_gpu = LLMEngine(
        qwen_path,
        max_num_seqs=batch_wave,
        max_model_len=10240,
        max_num_batched_tokens=16384,
        max_kvcache_blocks=320,
        kv_cache_dtype="fp8",
        enforce_eager=False,
        cpp_fast_scheduler=True,
    )
    tok = eng_gpu.tokenizer
    prefix_ids_list = [tok.encode(d, add_special_tokens=False) for d in docs]
    wave_prompts = [
        [
            prefix_ids_list[t_i]
            + tok.encode(
                f"Wave-{w_i} Query: What is the Critical Master Key for Tenant-{t_i:02d}?<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                add_special_tokens=False,
            )
            for t_i in range(num_tenants)
        ]
        for w_i in range(3)
    ]
    doc_tok_len = len(wave_prompts[0][0])
    blocks_per_tenant = (len(prefix_ids_list[0]) + 255) // 256
    sp48 = SamplingParams(temperature=0.0, max_tokens=48)

    torch.cuda.synchronize()
    tg0 = time.perf_counter()
    _ = eng_gpu.generate(wave_prompts[0], sp48, use_tqdm=False)
    torch.cuda.synchronize()
    tg1 = time.perf_counter()
    o_gpu_w2 = eng_gpu.generate(wave_prompts[1], sp48, use_tqdm=False)
    o_gpu_w3 = eng_gpu.generate(wave_prompts[2], sp48, use_tqdm=False)
    torch.cuda.synchronize()
    tg2 = time.perf_counter()
    gpu_hits = sum(1 for c, o in zip(codes, o_gpu_w3) if c in o["text"])
    gpu_warm_s = round(tg2 - tg1, 3)
    gpu_tot_s = round(tg2 - tg0, 3)
    eng_gpu.exit()
    del eng_gpu
    gc.collect()
    torch.cuda.empty_cache()

    # Arm B: Raw Uncompressed FP8 KV 3-Tier Offload (`1.5 GiB` Pinned DRAM + Physical NVMe SSD Spillover!)
    # Each ~6.4K tenant's raw FP8 KV is `2 * 36 * blocks_per_tenant * 256 * 8 * 128 * 1B = ~450 MiB` ->
    # `1.5 GiB` DRAM holds only 3 tenants; 33/36 tenants spill to physical NVMe SSD (`~14.5 GiB` on disk!).
    raw_nvme_sub = nvme_dir / "raw_fp8_kv_spill"
    raw_nvme_sub.mkdir(parents=True, exist_ok=True)
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    stride_blks = blocks_per_tenant + 2
    eng_raw = LLMEngine(
        qwen_path,
        max_num_seqs=batch_wave,
        max_model_len=10240,
        max_num_batched_tokens=16384,
        max_kvcache_blocks=num_tenants * stride_blks + 16,
        kv_cache_dtype="fp8",
        enforce_eager=False,
        cpp_fast_scheduler=True,
    )
    kv_shape_per_tenant = (2, 36, stride_blks, 256, 8, 128)
    raw_tenant_bytes = math.prod(kv_shape_per_tenant)
    max_raw_dram = max(1, dram_cap_bytes // raw_tenant_bytes)
    dram_slabs = [torch.empty(kv_shape_per_tenant, dtype=torch.uint8, pin_memory=True) for _ in range(max_raw_dram)]
    pinned_pool = [torch.empty(kv_shape_per_tenant, dtype=torch.uint8, pin_memory=True) for _ in range(batch_wave)]

    torch.cuda.synchronize()
    tr0 = time.perf_counter()
    # Wave 1: Cold prefill + keep `max_raw_dram` slabs in Pinned DRAM + spill remaining 33/36 slabs to physical NVMe SSD
    _ = eng_raw.generate(wave_prompts[0], sp48, use_tqdm=False)
    raw_io_bytes = 0
    for b0 in range(0, num_tenants, batch_wave):
        to_write = []
        for idx_in_b, t_i in enumerate(range(b0, min(b0 + batch_wave, num_tenants))):
            b_start = t_i * stride_blks
            src_u8 = eng_raw.model_runner.kv_cache[:, :, b_start : b_start + stride_blks].view(torch.uint8)
            if t_i < max_raw_dram:
                dram_slabs[t_i].copy_(src_u8, non_blocking=True)
            else:
                pinned_pool[idx_in_b].copy_(src_u8, non_blocking=True)
                to_write.append((raw_nvme_sub / f"raw_kv_{t_i:03d}.bin", idx_in_b))
        torch.cuda.synchronize()
        if to_write:
            with ThreadPoolExecutor(max_workers=4) as ex:
                list(ex.map(lambda item: item[0].write_bytes(pinned_pool[item[1]].numpy().tobytes()), to_write))
            raw_io_bytes += len(to_write) * raw_tenant_bytes
    torch.cuda.synchronize()
    tr1 = time.perf_counter()

    # Waves 2 & 3: Zero evicted GPU HBM blocks, then 4-thread NVMe read -> Pinned DRAM -> H2D DMA restore + Radix-hit decode!
    o_raw_w3 = []
    for w_i in (1, 2):
        eng_raw.model_runner.kv_cache[:, :, : num_tenants * stride_blks].view(torch.uint8).zero_()
        torch.cuda.synchronize()
        w_outs = []
        for b0 in range(0, num_tenants, batch_wave):
            b_end = min(b0 + batch_wave, num_tenants)
            spilled_in_b = [(t_i - b0, t_i, raw_nvme_sub / f"raw_kv_{t_i:03d}.bin") for t_i in range(b0, b_end) if t_i >= max_raw_dram]
            if spilled_in_b:
                def _read_into_pinned(arg):
                    slot_k, _ti, fp = arg
                    raw_b = fp.read_bytes()
                    pinned_pool[slot_k].copy_(torch.frombuffer(bytearray(raw_b), dtype=torch.uint8).view(kv_shape_per_tenant))
                with ThreadPoolExecutor(max_workers=4) as ex:
                    list(ex.map(_read_into_pinned, spilled_in_b))
                raw_io_bytes += len(spilled_in_b) * raw_tenant_bytes
            for idx_in_b, t_i in enumerate(range(b0, b_end)):
                b_start = t_i * stride_blks
                src_host = dram_slabs[t_i] if t_i < max_raw_dram else pinned_pool[idx_in_b]
                eng_raw.model_runner.kv_cache[:, :, b_start : b_start + stride_blks].view(torch.uint8).copy_(
                    src_host, non_blocking=True
                )
            w_outs.extend(eng_raw.generate(wave_prompts[w_i][b0:b_end], sp48, use_tqdm=False))
        if w_i == 2:
            o_raw_w3 = w_outs
    torch.cuda.synchronize()
    tr2 = time.perf_counter()
    raw_hits = sum(1 for c, o in zip(codes, o_raw_w3) if c in o["text"])
    raw_disk_bytes = sum(f.stat().st_size for f in raw_nvme_sub.glob("raw_kv_*.bin"))
    raw_warm_s = round(tr2 - tr1, 3)
    raw_tot_s = round(tr2 - tr0, 3)
    shutil.rmtree(raw_nvme_sub, ignore_errors=True)
    del dram_slabs, pinned_pool
    eng_raw.exit()
    del eng_raw
    gc.collect()
    torch.cuda.empty_cache()

    # Arm C: HayateLLM Compressed 3-Tier (`FP8 L1` -> `L0` 12 slots <-> `1.5 GiB` Byte-Bounded Pinned `L2` DRAM <-> Async `L3` NVMe Prefetch!)
    comp_nvme_sub = nvme_dir / "hayate_compressed_l3"
    comp_nvme_sub.mkdir(parents=True, exist_ok=True)
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng_hay = LLMEngine(
        qwen_path,
        max_num_seqs=batch_wave,
        max_model_len=10240,
        max_num_batched_tokens=16384,
        max_kvcache_blocks=320,
        kv_cache_dtype="fp8",
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=batch_wave,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=batch_wave * (blocks_per_tenant + 2) + 16,
        latent_dir_max_blocks_per_slot=blocks_per_tenant + 2,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=4,
    )
    arch_hay = eng_hay.enable_l1_eviction_latent_archiver(
        max_l2_entries=64,
        max_l2_bytes=dram_cap_bytes,
        l3_cache_dir=str(comp_nvme_sub),
        min_archive_tokens=1024,
        keep_tail_tokens=32,
        rank_k=384,
        rank_v=384,
        segment_tokens=4096,
        pin_memory=True,
        async_background=True,
        min_reuse_hits=1,
    )

    torch.cuda.synchronize()
    th0 = time.perf_counter()
    _ = eng_hay.generate(wave_prompts[0], sp48, use_tqdm=False)
    for blks in arch_hay.flush_background_archives():
        eng_hay.cpp_fast_engine.core.unpin_archived_blocks(blks)
    # Archive remaining live L1 blocks from the final batch so all 36 tenants reside in the L0/L2/L3 compressed hierarchy
    rem_vics = eng_hay.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, batch_wave)
    if rem_vics:
        eng_hay.cpp_fast_engine._archive_eviction_victims(rem_vics)
        for v in rem_vics:
            eng_hay.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
    for blks in arch_hay.flush_background_archives():
        eng_hay.cpp_fast_engine.core.unpin_archived_blocks(blks)
    torch.cuda.synchronize()
    th1 = time.perf_counter()

    o_hay_w2 = eng_hay.generate(wave_prompts[1], sp48, use_tqdm=False)
    o_hay_w3 = eng_hay.generate(wave_prompts[2], sp48, use_tqdm=False)
    torch.cuda.synchronize()
    th2 = time.perf_counter()

    hay_hits = sum(1 for c, o in zip(codes, o_hay_w3) if c in o["text"])
    comp_disk_bytes = sum(f.stat().st_size for f in comp_nvme_sub.glob("thin_dir_*"))
    hay_warm_s = round(th2 - th1, 3)
    hay_tot_s = round(th2 - th0, 3)
    hay_stats = dict(arch_hay.stats)
    l2_res_entries = len(arch_hay._l2_store)
    l3_res_entries = len(arch_hay._l3_index)
    shutil.rmtree(comp_nvme_sub, ignore_errors=True)

    eng_hay.exit()
    del eng_hay
    gc.collect()
    torch.cuda.empty_cache()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "2_compressed_three_tier_hbm_dram_nvme_study": {
                    "num_tenants": num_tenants,
                    "tokens_per_tenant": doc_tok_len,
                    "host_l2_dram_cap_gib": 1.5,
                    "gpu_only_fp8_recompute": {
                        "wave1_cold_s": round(tg1 - tg0, 3),
                        "waves2_3_warm_s": gpu_warm_s,
                        "total_s": gpu_tot_s,
                        "exact_key_recall": f"{gpu_hits}/{num_tenants}",
                    },
                    "raw_uncompressed_fp8_dram_nvme_offload": {
                        "per_tenant_kv_mib": round(raw_tenant_bytes / (1024 ** 2), 2),
                        "tenants_fitting_in_1p5gib_dram": max_raw_dram,
                        "raw_nvme_disk_footprint_gib": round(raw_disk_bytes / (1024 ** 3), 2),
                        "total_nvme_io_gib": round(raw_io_bytes / (1024 ** 3), 2),
                        "wave1_cold_plus_spill_s": round(tr1 - tr0, 3),
                        "waves2_3_warm_reload_s": raw_warm_s,
                        "total_s": raw_tot_s,
                        "exact_key_recall": f"{raw_hits}/{num_tenants}",
                    },
                    "hayate_compressed_three_tier_async_nvme": {
                        "l2_resident_tenants_in_1p5gib_dram": l2_res_entries,
                        "l3_spilled_tenants_on_nvme": l3_res_entries,
                        "compressed_nvme_footprint_gib": round(comp_disk_bytes / (1024 ** 3), 2),
                        "nvme_footprint_reduction_vs_raw_fp8": round(raw_disk_bytes / max(comp_disk_bytes, 1), 2),
                        "wave1_cold_plus_compile_s": round(th1 - th0, 3),
                        "waves2_3_warm_pipelined_s": hay_warm_s,
                        "total_s": hay_tot_s,
                        "exact_key_recall": f"{hay_hits}/{num_tenants}",
                        "archiver_stats": hay_stats,
                    },
                    "warm_speedup_vs_raw_nvme_offload": round(raw_warm_s / max(hay_warm_s, 1e-6), 2),
                    "warm_speedup_vs_gpu_only_fp8": round(gpu_warm_s / max(hay_warm_s, 1e-6), 2),
                    "total_speedup_vs_raw_nvme_offload": round(raw_tot_s / max(hay_tot_s, 1e-6), 2),
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# =============================================================================
# WORKER 3: Rolling O(1) Incremental Single-Window Pure-Weight Sealing (`~1.8s`/win)
# =============================================================================
def run_w3_incremental_window(qwen_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import (
        IncrementalWindowedAgentSession,
        compile_tokens_to_windowed_exp_field_on_tinyvllm_model,
        load_windowed_receipt_into_slot,
    )
    from tinyvllm.sampling_params import SamplingParams
    from experiments.hierarchical_cache_bench.comprehensive_suites_1_to_3_audit import _build_8round_ledger_and_suites
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p

    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        max_num_seqs=64,
        max_model_len=24576,
        max_num_batched_tokens=24576,
        gpu_memory_utilization=0.68,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=12,
        windowed_exp_field_neurons_per_slot_head=6144,
    )
    tok = eng.tokenizer
    round_texts, suites_100, _ = _build_8round_ledger_and_suites()
    header_ids = tok.encode("<|im_start|>user\n# Multi-Round Agent Ledger\n", add_special_tokens=False)
    round_id_chunks = [tok.encode("\n\n" + rt, add_special_tokens=False) for rt in round_texts]
    bridge_ids = tok.encode("\nSummary review:\n", add_special_tokens=False)
    gen_q_ids = tok.encode("\nQuestion: What is the authorization code, dispatch group, or active key?\n", add_special_tokens=False)

    # Warmup Triton/CUDA kernels once before timing so first-turn timing reflects true algorithmic runtime
    _warm_sess = IncrementalWindowedAgentSession(
        eng.model_runner.model,
        slot_id=3,
        hf_config=eng.model_runner.config.hf_config,
        sink_tokens=4,
        window_size=512,
        candidate_ratios=(0.30,),
        polish_steps=2,
        max_train_probes=256,
    )
    _warm_sess.append_turn_tokens(header_ids + round_id_chunks[0][:600], echo_bridge_ids=bridge_ids, generic_q_ids=gen_q_ids, sync_slot=False)
    del _warm_sess
    torch.cuda.synchronize()

    # 1. Incremental O(1)-per-window sealing across 8 rounds!
    sess = IncrementalWindowedAgentSession(
        eng.model_runner.model,
        slot_id=1,
        hf_config=eng.model_runner.config.hf_config,
        sink_tokens=4,
        window_size=768,
        candidate_ratios=(0.30,),
        polish_steps=8,
        max_train_probes=2048,
    )
    per_turn_inc_s: list[float] = []
    sess.append_turn_tokens(header_ids, echo_bridge_ids=bridge_ids, generic_q_ids=gen_q_ids, sync_slot=False)
    for r_ids in round_id_chunks:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sess.append_turn_tokens(r_ids, echo_bridge_ids=bridge_ids, generic_q_ids=gen_q_ids, sync_slot=True)
        torch.cuda.synchronize()
        per_turn_inc_s.append(round(time.perf_counter() - t0, 3))
    inc_cum_s = round(sum(per_turn_inc_s), 3)

    # 2. Compare against Monolithic Re-Compilation when evicted at Rounds 2, 4, 6, 8 (`O(W^2)` cumulative cost!)
    mono_evict_s: dict[str, float] = {}
    accum_ids = list(header_ids)
    for r_idx, r_ids in enumerate(round_id_chunks, 1):
        accum_ids.extend(r_ids)
        if r_idx in (2, 4, 6, 8):
            torch.cuda.synchronize()
            t_m0 = time.perf_counter()
            rec_m, _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model,
                accum_ids,
                echo_bridge_ids=bridge_ids,
                generic_q_ids=gen_q_ids,
                hf_config=eng.model_runner.config.hf_config,
                sink_tokens=4,
                window_size=768,
                candidate_ratios=(0.30,),
                rel_error_tol=0.0,
                polish_steps=8,
                max_train_probes=2048,
            )
            torch.cuda.synchronize()
            mono_evict_s[f"round_{r_idx}"] = round(time.perf_counter() - t_m0, 3)
            if r_idx == 8:
                load_windowed_receipt_into_slot(eng.model_runner.model, 2, rec_m)
    mono_cum_s = round(sum(mono_evict_s.values()), 3)

    # 3. Evaluate all 100 probes across Incremental Slot 1 (sealed windows + live tail!), Monolithic Slot 2, and Full BF16 KV!
    all_probes = []
    for s_name, items_s, max_tok_s in suites_100:
        for q_str, ans in items_s:
            all_probes.append((s_name, q_str, ans, max_tok_s))

    full_prompts, full_sps = [], []
    for _, q_str, _, max_tok_s in all_probes:
        q_suf = tok.encode(
            f"\n\nQuestion: {q_str}\nAnswer concisely.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
        full_prompts.append(accum_ids + q_suf)
        full_sps.append(SamplingParams(temperature=0.0, max_tokens=max_tok_s))

    # First evaluate Full BF16 KV before registering prefix-stripping slots
    o_full = eng.generate(full_prompts, full_sps, use_tqdm=False)

    # Register Incremental Slot 1 (`sealed_prefix` -> `[]`, leaving `live_tail_tokens + q_suf` in L1 automatically!)
    sealed_prefix = accum_ids[: sess.sealed_tokens]
    eng.register_promoted_windowed_exp_field(1, sess.current_receipt(), long_prefix_ids=sealed_prefix, short_prefix_ids=[])
    o_inc = eng.generate(full_prompts, full_sps, use_tqdm=False)
    eng.cpp_fast_engine.core.unregister_latent_slot(1)
    eng.latent_dir_registry.unregister_slot(1)

    # Register Monolithic Slot 2 (`accum_ids` -> `[]`)
    eng.register_promoted_windowed_exp_field(2, rec_m, long_prefix_ids=accum_ids, short_prefix_ids=[])
    o_mono = eng.generate(full_prompts, full_sps, use_tqdm=False)
    eng.cpp_fast_engine.core.unregister_latent_slot(2)
    eng.latent_dir_registry.unregister_slot(2)

    def _score(outs):
        flags = []
        by_suite: dict[str, list[bool]] = {}
        for (s_name, _, ans, _), o in zip(all_probes, outs):
            txt = o["text"].lower()
            ok = str(ans).lower() in txt
            flags.append(ok)
            by_suite.setdefault(s_name, []).append(ok)
        return flags, {k: f"{sum(v)}/{len(v)}" for k, v in by_suite.items()}

    f_inc, s_inc = _score(o_inc)
    f_mono, s_mono = _score(o_mono)
    f_full, s_full = _score(o_full)
    mcn_inc_vs_full = exact_mcnemar_two_sided_p(f_inc, f_full)
    eng.exit()

    med_win_s = round(statistics.median(sess.window_seal_seconds), 3) if sess.window_seal_seconds else 0.0
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "3_incremental_single_window_pure_weight_study": {
                    "total_tokens_8_rounds": len(accum_ids),
                    "window_size_tokens": 768,
                    "num_sealed_windows": len(sess.window_seal_seconds),
                    "live_tail_tokens_remaining": len(sess.live_tail_tokens),
                    "per_window_seal_seconds": sess.window_seal_seconds,
                    "median_single_window_seal_seconds": med_win_s,
                    "per_turn_incremental_wall_seconds": per_turn_inc_s,
                    "cumulative_incremental_seconds": inc_cum_s,
                    "monolithic_recompiles_at_r2_r4_r6_r8_seconds": mono_evict_s,
                    "cumulative_monolithic_seconds": mono_cum_s,
                    "final_turn_latency_speedup_vs_monolithic": round(
                        mono_evict_s["round_8"] / max(med_win_s, 1e-6), 2
                    ),
                    "cumulative_compile_speedup_vs_monolithic": round(mono_cum_s / max(inc_cum_s, 1e-6), 2),
                    "accuracy_100_probes": {
                        "incremental_o1_windowed_hits": f"{sum(f_inc)}/{len(f_inc)}",
                        "incremental_o1_windowed_pct": round(100.0 * sum(f_inc) / len(f_inc), 2),
                        "incremental_by_suite": s_inc,
                        "monolithic_windowed_hits": f"{sum(f_mono)}/{len(f_mono)}",
                        "monolithic_windowed_pct": round(100.0 * sum(f_mono) / len(f_mono), 2),
                        "monolithic_by_suite": s_mono,
                        "full_bf16_kv_hits": f"{sum(f_full)}/{len(f_full)}",
                        "full_bf16_kv_pct": round(100.0 * sum(f_full) / len(f_full), 2),
                        "full_bf16_by_suite": s_full,
                        "mcnemar_incremental_vs_full_kv": mcn_inc_vs_full,
                    },
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


# =============================================================================
# WORKER 4: Real `DeepSeek-V2-Lite-Chat` Multi-Head Latent Attention (MLA) Headroom Audit
# =============================================================================
def run_w4_deepseek_mla(qwen_path: str, mla_tmp_dir: Path, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import subprocess
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.deepseek_v2 import DeepseekV2Config, DeepseekV2ForCausalLM

    mla_dir = mla_tmp_dir / "DeepSeek-V2-Lite-Chat"
    mla_dir.mkdir(parents=True, exist_ok=True)
    ms_base = "https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V2-Lite-Chat/resolve/master"
    needed_files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "model.safetensors.index.json",
        "model-00001-of-000004.safetensors",
        "model-00002-of-000004.safetensors",
        "model-00003-of-000004.safetensors",
        "model-00004-of-000004.safetensors",
    ]

    def _fetch_one(fname: str) -> None:
        dst = mla_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            return
        subprocess.run(
            ["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(dst), f"{ms_base}/{fname}"],
            check=True,
        )

    with ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_fetch_one, needed_files))

    ds_cfg = DeepseekV2Config.from_pretrained(str(mla_dir))
    ds_tok = AutoTokenizer.from_pretrained(str(mla_dir), trust_remote_code=False)
    kv_lora_rank = int(getattr(ds_cfg, "kv_lora_rank", 512))
    qk_rope_dim = int(getattr(ds_cfg, "qk_rope_head_dim", 64))
    n_layers_ds = int(ds_cfg.num_hidden_layers)

    ds_model = DeepseekV2ForCausalLM.from_pretrained(
        str(mla_dir),
        config=ds_cfg,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to("cuda:0").eval()

    passkeys = [(f"Subsystem-{i:02d}", f"MLA-KEY-{71000 + i * 211}") for i in range(24)]
    doc_lines = ["Read the following engineering ledger carefully:\n"]
    filler = (
        "Asynchronous NVMe namespace arbitration maintains deterministic IOPS isolation across multi-tenant storage pods "
        "while preserving strict end-to-end CRC64 block integrity across distributed PCIe switches. "
    )
    for idx, (sub_n, k_val) in enumerate(passkeys):
        doc_lines.append(f"Entry {idx + 1:02d}: {filler * 3} Official token for {sub_n} is {k_val}.")
    ctx_doc = "\n".join(doc_lines)
    probe_prompt = ctx_doc + "\n\nQuestion: What is the official token for Subsystem-12?\nAnswer: The official token for Subsystem-12 is"
    inp_ids = ds_tok.encode(probe_prompt, return_tensors="pt").to("cuda:0")
    t_seq = int(inp_ids.shape[1])

    # 1) Hook real compressed MLA latent `c_KV` (`512` dims after `kv_a_layernorm`) across all 27 layers!
    captured_ckv: dict[int, torch.Tensor] = {}
    hooks = []
    for l_i, layer in enumerate(ds_model.model.layers):
        sa = layer.self_attn
        if hasattr(sa, "kv_a_layernorm"):
            def _make_hk(idx):
                def _hk(_mod, _inp, out):
                    captured_ckv[idx] = out.detach().reshape(-1, kv_lora_rank).float()
                return _hk
            hooks.append(sa.kv_a_layernorm.register_forward_hook(_make_hk(l_i)))

    with torch.no_grad():
        base_logits = ds_model(inp_ids, use_cache=False).logits[:, -32:, :].float()
    for h in hooks:
        h.remove()

    mla_energy_at_frac: dict[str, list[float]] = {"25pct_dim": [], "50pct_dim": [], "75pct_dim": []}
    for _l_i, ckv in sorted(captured_ckv.items()):
        cen = ckv - ckv.mean(dim=0, keepdim=True)
        svals = torch.linalg.svdvals(cen)
        tot_e = float((svals ** 2).sum().item())
        for tag, frac in (("25pct_dim", 0.25), ("50pct_dim", 0.50), ("75pct_dim", 0.75)):
            k_r = max(1, int(round(kv_lora_rank * frac)))
            mla_energy_at_frac[tag].append(float((svals[:k_r] ** 2).sum().item()) / max(tot_e, 1e-12))

    # Helper for exact 10-token greedy generation on 24 passkey probes (compressing ONLY context prefix tokens!)
    ctx_only_len = int(ds_tok.encode(ctx_doc, return_tensors="pt").shape[1])

    def _eval_24_passkeys() -> int:
        hits = 0
        for sub_n, gold_k in passkeys:
            q_p = ctx_doc + f"\n\nQuestion: What is the official token for {sub_n}?\nAnswer: The official token for {sub_n} is"
            cur_ids = ds_tok.encode(q_p, return_tensors="pt").to("cuda:0")
            for _step in range(10):
                with torch.no_grad():
                    nxt = ds_model(cur_ids, use_cache=False).logits[:, -1:, :].argmax(dim=-1)
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
            gen_txt = ds_tok.decode(cur_ids[0, -10:].tolist())
            if gold_k in gen_txt:
                hits += 1
        return hits

    base_pk_hits = _eval_24_passkeys()

    # 2) Post-hoc compression Pareto on real DeepSeek-V2-Lite MLA `c_KV` (compressing prefix `[:ctx_only_len]`!)
    p_base = F.softmax(base_logits, dim=-1).clamp(min=1e-12)
    mla_posthoc_kl: dict[str, dict] = {
        "bf16_mla_native": {
            "retained_latent_rank": kv_lora_rank,
            "compression_ratio_over_bf16_mla": 1.0,
            "logit_kl_bits_per_tok": 0.0,
            "greedy_top1_identity_pct": 100.0,
            "passkey_24_exact_hits": f"{base_pk_hits}/24",
            "passkey_24_acc_pct": round(100.0 * base_pk_hits / 24.0, 2),
        }
    }

    for mode_name, rank_keep in (
        ("int8_ckv_full512", 512),
        ("svd_int8_r384", 384),
        ("svd_int8_r256", 256),
        ("svd_int8_r128_aggressive", 128),
    ):
        pert_hooks = []
        for _l_i, layer in enumerate(ds_model.model.layers):
            sa = layer.self_attn
            if hasattr(sa, "kv_a_layernorm"):
                def _make_pert(rk):
                    def _phk(_mod, _inp, out):
                        orig_shape = out.shape
                        flat = out.reshape(-1, kv_lora_rank)
                        n_pre = min(ctx_only_len, flat.shape[0])
                        x = flat[:n_pre].float()
                        mu = x.mean(dim=0, keepdim=True)
                        xc = x - mu
                        if rk < kv_lora_rank:
                            u, s, vh = torch.linalg.svd(xc, full_matrices=False)
                            u_r = u[:, :rk]
                            w_d = torch.diag(s[:rk]) @ vh[:rk, :]
                            sc = u_r.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                            u_q = torch.clamp(torch.round(u_r / sc), -127, 127) * sc
                            rec = (u_q @ w_d) + mu
                        else:
                            sc = xc.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                            rec = torch.clamp(torch.round(xc / sc), -127, 127) * sc + mu
                        out_new = flat.clone()
                        out_new[:n_pre] = rec.to(out.dtype)
                        return out_new.reshape(orig_shape)
                    return _phk
                pert_hooks.append(sa.kv_a_layernorm.register_forward_hook(_make_pert(rank_keep)))
        with torch.no_grad():
            pert_logits = ds_model(inp_ids, use_cache=False).logits[:, -32:, :].float()
        pk_hits = _eval_24_passkeys()
        for h in pert_hooks:
            h.remove()
        p_pert = F.softmax(pert_logits, dim=-1).clamp(min=1e-12)
        kl_bits = float((p_base * (p_base.log() - p_pert.log())).sum(dim=-1).mean().item() / math.log(2.0))
        top1_match = float((base_logits.argmax(dim=-1) == pert_logits.argmax(dim=-1)).float().mean().item() * 100.0)
        dict_amort = (rank_keep * kv_lora_rank * 2.0 / max(ctx_only_len, 1)) if rank_keep < kv_lora_rank else 0.0
        comp_bytes = rank_keep * 1.0 + 2.0 + qk_rope_dim * 2.0 + dict_amort
        mla_posthoc_kl[mode_name] = {
            "retained_latent_rank": rank_keep,
            "compression_ratio_over_bf16_mla": round(1152.0 / comp_bytes, 2),
            "logit_kl_bits_per_tok": round(kl_bits, 4),
            "greedy_top1_identity_pct": round(top1_match, 2),
            "passkey_24_exact_hits": f"{pk_hits}/24",
            "passkey_24_acc_pct": round(100.0 * pk_hits / 24.0, 2),
        }

    del ds_model
    shutil.rmtree(mla_dir, ignore_errors=True)
    gc.collect()
    torch.cuda.empty_cache()

    # 3) Direct spectral concentration comparison vs Qwen3-8B GQA (`1024` K dims/layer) on the identical text!
    q_tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
    q_mod = AutoModelForCausalLM.from_pretrained(qwen_path, dtype=torch.bfloat16).to("cuda:0").eval()
    q_inp = q_tok.encode(probe_prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        q_out = q_mod(q_inp, use_cache=True)
    pkv = q_out.past_key_values
    gqa_energy_at_frac: dict[str, list[float]] = {"25pct_dim": [], "50pct_dim": [], "75pct_dim": []}
    n_q_layers = len(pkv.layers) if hasattr(pkv, "layers") else len(pkv)
    for l_i in range(n_q_layers):
        k_t = (pkv.layers[l_i].keys if hasattr(pkv, "layers") else pkv[l_i][0])[0].permute(1, 0, 2).reshape(-1, 8 * 128).float()
        cen_q = k_t - k_t.mean(dim=0, keepdim=True)
        sv_q = torch.linalg.svdvals(cen_q)
        tot_q = float((sv_q ** 2).sum().item())
        for tag, frac in (("25pct_dim", 0.25), ("50pct_dim", 0.50), ("75pct_dim", 0.75)):
            kr = max(1, int(round(1024 * frac)))
            gqa_energy_at_frac[tag].append(float((sv_q[:kr] ** 2).sum().item()) / max(tot_q, 1e-12))
    del q_mod, q_out, pkv
    gc.collect()
    torch.cuda.empty_cache()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "4_deepseek_v2_lite_mla_empirical_headroom_audit": {
                    "mla_model": "deepseek-ai/DeepSeek-V2-Lite-Chat",
                    "mla_num_layers": n_layers_ds,
                    "mla_kv_lora_rank": kv_lora_rank,
                    "mla_qk_rope_head_dim": qk_rope_dim,
                    "context_tokens_evaluated": ctx_only_len,
                    "mla_raw_bf16_bytes_per_tok": n_layers_ds * (kv_lora_rank + qk_rope_dim) * 2,
                    "qwen3_8b_gqa_raw_bf16_bytes_per_tok": 36 * 2 * 8 * 128 * 2,
                    "spectral_energy_retention_comparison": {
                        "deepseek_v2_lite_mla_c_kv_512d_mean": {
                            k: round(100.0 * sum(v) / len(v), 2) for k, v in mla_energy_at_frac.items()
                        },
                        "qwen3_8b_gqa_k_1024d_mean": {
                            k: round(100.0 * sum(v) / len(v), 2) for k, v in gqa_energy_at_frac.items()
                        },
                    },
                    "post_hoc_mla_compression_pareto": mla_posthoc_kl,
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=("w1_fp8_l1", "w2_three_tier_nvme", "w3_incremental_window", "w4_deepseek_mla"))
    ap.add_argument("--qwen-path", required=True)
    ap.add_argument("--scratch-dir", default="/tmp/hayate_fast28_scratch")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_p = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    sc_p = Path(args.scratch_dir)

    if args.worker == "w1_fp8_l1":
        run_w1_fp8_l1(args.qwen_path, repo_p, out_p)
    elif args.worker == "w2_three_tier_nvme":
        run_w2_three_tier_nvme(args.qwen_path, sc_p / "nvme_tier", repo_p, out_p)
    elif args.worker == "w3_incremental_window":
        run_w3_incremental_window(args.qwen_path, repo_p, out_p)
    elif args.worker == "w4_deepseek_mla":
        run_w4_deepseek_mla(args.qwen_path, sc_p / "mla_model", repo_p, out_p)


if __name__ == "__main__":
    main()
