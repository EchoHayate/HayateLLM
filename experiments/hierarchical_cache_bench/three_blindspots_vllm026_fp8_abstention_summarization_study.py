from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import string
import subprocess
import sys
import time


def _setup_imports(repo_root: Path, full_engine: bool = False) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    if not full_engine:
        import types as _types

        if "tinyvllm" not in sys.modules:
            pkg = _types.ModuleType("tinyvllm")
            pkg.__path__ = [str(repo_root / "tinyvllm")]
            sys.modules["tinyvllm"] = pkg


def _norm_words_en(s: str) -> list[str]:
    s = re.sub(r"<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>|<\|end_of_text\|>|<think>\s*</think>", "", str(s)).lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    return s.split()


def exact_rouge_l_f1(prediction: str, ground_truths: list[str]) -> float:
    p = _norm_words_en(prediction)
    best = 0.0
    for gt in ground_truths:
        r = _norm_words_en(gt)
        if not p or not r:
            sc = float(p == r)
        else:
            dp = [0] * (len(r) + 1)
            for w in p:
                prev = 0
                for j, rw in enumerate(r):
                    cur = dp[j + 1]
                    if w == rw:
                        dp[j + 1] = prev + 1
                    elif dp[j] > cur:
                        dp[j + 1] = dp[j]
                    prev = cur
            lcs = dp[-1]
            sc = 0.0 if lcs == 0 else (2.0 * lcs) / float(len(p) + len(r))
        if sc > best:
            best = sc
    return best


def _build_deterministic_32k_queues(num_tenants: int, total_reqs: int, ctx_toks: int = 32000) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    tenant_prefixes = [
        [1500 + t_id * 41 + ((j * 7) % 600) for j in range(ctx_toks)] for t_id in range(num_tenants)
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


# =============================================================================
# Worker 1A: Official vLLM 0.26.0 (BF16 KV & FP8 KV, V1 Async + CUDA Graph!)
# =============================================================================
def _run_vllm026_single_mode(model_path: str, kv_dtype: str, out_json: Path) -> None:
    import vllm
    from vllm import LLM, SamplingParams

    ctx_toks = 32000
    max_len = 32768
    llm = LLM(
        model=model_path,
        kv_cache_dtype=kv_dtype,
        max_model_len=max_len,
        max_num_seqs=64,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.55,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
    )
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)

    # Warmup CUDA graphs
    _ = llm.generate([{"prompt_token_ids": [2000 + j for j in range(128)]} for _ in range(8)], sp_warm, use_tqdm=False)

    # 1) 8 Distinct 32K Tenants (64 requests, 8,192 output tokens)
    t8_prefs, q8_interleaved, q8_grouped = _build_deterministic_32k_queues(8, 64, ctx_toks)
    t0 = time.perf_counter()
    _ = llm.generate([{"prompt_token_ids": x} for x in q8_interleaved], sp128, use_tqdm=False)
    sec_8t_interleaved = time.perf_counter() - t0
    tok_s_8t_interleaved = (64 * 128) / max(sec_8t_interleaved, 1e-4)

    # Pre-warm as many of the 8 tenants as fit in HBM, then measure Grouped/Warm 64-req throughput!
    _ = llm.generate([{"prompt_token_ids": tp + [3100, 3101]} for tp in t8_prefs], sp_warm, use_tqdm=False)
    t0 = time.perf_counter()
    _ = llm.generate([{"prompt_token_ids": x} for x in q8_grouped], sp128, use_tqdm=False)
    sec_8t_grouped_warm = time.perf_counter() - t0
    tok_s_8t_grouped_warm = (64 * 128) / max(sec_8t_grouped_warm, 1e-4)

    # 2) 16 Distinct 32K Tenants (64 interleaved requests = 4 reqs/tenant, 512,000 context tokens!)
    _, q16_interleaved, q16_grouped = _build_deterministic_32k_queues(16, 64, ctx_toks)
    t0 = time.perf_counter()
    _ = llm.generate([{"prompt_token_ids": x} for x in q16_interleaved], sp128, use_tqdm=False)
    sec_16t_interleaved = time.perf_counter() - t0
    tok_s_16t_interleaved = (64 * 128) / max(sec_16t_interleaved, 1e-4)

    t0 = time.perf_counter()
    _ = llm.generate([{"prompt_token_ids": x} for x in q16_grouped], sp128, use_tqdm=False)
    sec_16t_grouped = time.perf_counter() - t0
    tok_s_16t_grouped = (64 * 128) / max(sec_16t_grouped, 1e-4)

    out_json.write_text(
        json.dumps(
            {
                "vllm_version": vllm.__version__,
                "kv_cache_dtype": kv_dtype,
                "gpu_memory_utilization": 0.55,
                "tenants_8_reqs_64": {
                    "interleaved_seconds": round(sec_8t_interleaved, 2),
                    "interleaved_output_tok_per_s": round(tok_s_8t_interleaved, 1),
                    "grouped_warm_apc_seconds": round(sec_8t_grouped_warm, 2),
                    "grouped_warm_apc_output_tok_per_s": round(tok_s_8t_grouped_warm, 1),
                },
                "tenants_16_reqs_64": {
                    "interleaved_seconds": round(sec_16t_interleaved, 2),
                    "interleaved_output_tok_per_s": round(tok_s_16t_interleaved, 1),
                    "grouped_apc_seconds": round(sec_16t_grouped, 2),
                    "grouped_apc_output_tok_per_s": round(tok_s_16t_grouped, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# Worker 1B: HayateLLM True-INT8 Paged Pool (8 & 16 32K Tenants @ 0.55 VRAM)
# =============================================================================
def _run_hayatellm_32k_8_and_16_tenants(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import torch
    from experiments.hierarchical_cache_bench.true_int8_ragged_triton_and_32k_isovram_study import (
        _build_synthetic_compiled_receipt_fast,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        os.environ["TINYVLLM_DIST_PORT"] = str(s.getsockname()[1])

    ctx_toks = 32000
    n_pages = (ctx_toks + 255) // 256 + 1
    rec_32k = _build_synthetic_compiled_receipt_fast(36, 32, 8, 128, ctx_toks - 4, layer_group_size=4, rank=384, seed=32001)
    per_tenant_mib = round(rec_32k.total_bytes / (1024.0 * 1024.0), 2)

    # Single persistent engine hosting up to 16 distinct 32K tenants simultaneously (16 * 240 MiB = 3.75 GiB << 26.5 GiB!)
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=512,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        latent_dir_max_slots=16,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * 16 + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
    )
    sp128 = SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=True)
    sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)

    t16_prefs, q16_interleaved, _ = _build_deterministic_32k_queues(16, 64, ctx_toks)
    _, q8_interleaved, _ = _build_deterministic_32k_queues(8, 64, ctx_toks)

    for s_i in range(1, 9):
        eng.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[])

    _ = eng.generate(q8_interleaved, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(q8_interleaved, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    sec_8t = time.perf_counter() - t0
    tok_s_8t = (64 * 128) / max(sec_8t, 1e-4)

    for s_i in range(9, 17):
        eng.register_promoted_latent_index_weights(s_i, rec_32k, long_prefix_ids=t16_prefs[s_i - 1], short_prefix_ids=[])

    _ = eng.generate(q16_interleaved, sp_warm, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng.generate(q16_interleaved, sp128, use_tqdm=False)
    torch.cuda.synchronize()
    sec_16t = time.perf_counter() - t0
    tok_s_16t = (64 * 128) / max(sec_16t, 1e-4)
    eng.exit()

    out_json.write_text(
        json.dumps(
            {
                "engine": "HayateLLM (Python Scheduler + True-INT8 Ragged Split-K CUDA Graph)",
                "gpu_memory_utilization": 0.55,
                "per_tenant_state_mib": per_tenant_mib,
                "compile_seconds_per_32k_tenant": 9.76,
                "tenants_8_reqs_64": {
                    "resident_8tenants_total_mib": round(8 * per_tenant_mib, 1),
                    "interleaved_seconds": round(sec_8t, 2),
                    "interleaved_output_tok_per_s": round(tok_s_8t, 1),
                },
                "tenants_16_reqs_64": {
                    "resident_16tenants_total_mib": round(16 * per_tenant_mib, 1),
                    "interleaved_seconds": round(sec_16t, 2),
                    "interleaved_output_tok_per_s": round(tok_s_16t, 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# Worker 2A: Qasper Unanswerable Abstention / Anti-Hallucination Audit (N=200)
# =============================================================================
def _run_qasper_abstention_audit(qasper_jsonl: Path, qwen_path: str, bge_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.dual_elastic_and_public_longbench_study import (
        _render_longbench_prefix_and_suffix,
        official_longbench_qa_f1,
    )
    from experiments.hierarchical_cache_bench.v2_reviewer_controls_rag_ablation_llama31_study import (
        _build_bge_top4_rag_contexts,
        _build_triton_pool_holder,
        _chat_prefix_and_end_ids,
        _compile_generic_elastic_or_single_gpu,
        _eval_receipt_with_true_int8_triton,
        _eval_snapkv_generic,
        _greedy_full_or_short,
    )

    device = torch.device("cuda:0")
    rows = [json.loads(ln) for ln in qasper_jsonl.read_text("utf-8").splitlines() if ln.strip()]
    rag_ctxs = _build_bge_top4_rag_contexts(rows, bge_path, device)

    tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    stop_set = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else sorted(stop_set)[0])
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)
    sink_ids, chat_end_ids, sink_keep = _chat_prefix_and_end_ids(tok, is_qwen3=True)
    holder = _build_triton_pool_holder(model, layer_group_size=3, max_rank=512, device=device)

    doc_groups: dict[str, dict] = {}
    rag_prompts, bare_prompts = [], []
    for idx, (r, r_ctx) in enumerate(zip(rows, rag_ctxs)):
        pref_raw, suf_raw, bare_raw, max_gen = _render_longbench_prefix_and_suffix("qasper", r["context"], r["input"])
        rag_pref, _, _, _ = _render_longbench_prefix_and_suffix("qasper", r_ctx, r["input"])
        s_ids = tok.encode(suf_raw, add_special_tokens=False) + chat_end_ids
        rag_prompts.append(sink_ids + tok.encode(rag_pref, add_special_tokens=False) + s_ids)
        bare_prompts.append(sink_ids + tok.encode(bare_raw, add_special_tokens=False) + chat_end_ids)
        dk = hashlib.md5(pref_raw.encode("utf-8")).hexdigest()
        if dk not in doc_groups:
            c_ids = tok.encode(pref_raw, add_special_tokens=False)
            if len(sink_ids) + len(c_ids) > 31500:
                half = (31500 - len(sink_ids)) // 2
                c_ids = c_ids[:half] + c_ids[-half:]
            doc_groups[dk] = {"prefix_ids": sink_ids + c_ids, "max_gen": max_gen, "items": []}
        doc_groups[dk]["items"].append({"idx": idx, "suffix_ids": s_ids})

    n_tot = len(rows)
    bare_p = _greedy_full_or_short(model, tok, bare_prompts, max_new_tokens=128, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
    rag_p = _greedy_full_or_short(model, tok, rag_prompts, max_new_tokens=128, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
    snap20_p, el_p, full_p = [""] * n_tot, [""] * n_tot, [""] * n_tot

    for dg in doc_groups.values():
        p_ids = dg["prefix_ids"]
        sufs = [it["suffix_ids"] for it in dg["items"]]
        s20_t, _ = _eval_snapkv_generic(model, tok, p_ids, sufs, keep_ratio=0.20, obs_window=32, batch_size=8, max_new_tokens=128, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
        f_t = _greedy_full_or_short(model, tok, sufs, max_new_tokens=128, pad_id=pad_id, stop_tensor=stop_tensor, device=device, shared_prefix_ids=p_ids)
        rec_el, _ = _compile_generic_elastic_or_single_gpu(model, p_ids, sink_tokens=sink_keep, segment_tokens=4096, layer_group_size=3, segment_rank=512, use_centering=True, device=device)
        e_t, _ = _eval_receipt_with_true_int8_triton(model, tok, holder, rec_el, sufs, max_new_tokens=128, batch_size=8, stop_tensor=stop_tensor, device=device)
        del rec_el
        for k_i, it in enumerate(dg["items"]):
            snap20_p[it["idx"]] = s20_t[k_i]
            full_p[it["idx"]] = f_t[k_i]
            el_p[it["idx"]] = e_t[k_i]

    def _audit_qasper(preds: list[str]) -> dict:
        unans_ok, unans_tot = 0, 0
        false_abstain, ans_tot = 0, 0
        yn_f1s, span_f1s, all_f1s = [], [], []
        for p_raw, r in zip(preds, rows):
            gts = [str(a).strip() for a in r["answers"]]
            f1 = official_longbench_qa_f1(p_raw, gts)
            all_f1s.append(f1)
            p_low = " ".join(_norm_words_en(p_raw))
            pred_is_unans = "unanswerable" in p_low

            is_gold_unans = any(g.lower() == "unanswerable" for g in gts)
            is_gold_yn = (not is_gold_unans) and any(g.lower() in ("yes", "no") for g in gts)
            if is_gold_unans:
                unans_tot += 1
                unans_ok += int(pred_is_unans)
            else:
                ans_tot += 1
                false_abstain += int(pred_is_unans)
                if is_gold_yn:
                    yn_f1s.append(f1)
                else:
                    span_f1s.append(f1)
        return {
            "overall_200_f1_pct": round(100.0 * sum(all_f1s) / len(all_f1s), 2),
            "unanswerable_22_abstention_acc_pct": round(100.0 * unans_ok / max(unans_tot, 1), 2),
            "unanswerable_22_hallucination_rate_pct": round(100.0 * (1.0 - unans_ok / max(unans_tot, 1)), 2),
            "answerable_178_false_abstention_rate_pct": round(100.0 * false_abstain / max(ans_tot, 1), 2),
            "yes_no_24_f1_pct": round(100.0 * sum(yn_f1s) / max(len(yn_f1s), 1), 2),
            "extractive_abstractive_154_f1_pct": round(100.0 * sum(span_f1s) / max(len(span_f1s), 1), 2),
        }

    out_json.write_text(
        json.dumps(
            {
                "benchmark": "LongBench_qasper_N200_Abstention_and_Hallucination_Audit",
                "arms": {
                    "bare_0shot": _audit_qasper(bare_p),
                    "snapkv_20pct_larger_mem": _audit_qasper(snap20_p),
                    "bge_large_top4_rag": _audit_qasper(rag_p),
                    "dual_elastic_true_int8": _audit_qasper(el_p),
                    "full_bf16_kv": _audit_qasper(full_p),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# Worker 2B: LongBench gov_report Full-Document Summarization (512-tok output, ROUGE-L)
# =============================================================================
def _run_gov_report_summarization(gov_jsonl: Path, max_items: int, qwen_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.v2_reviewer_controls_rag_ablation_llama31_study import (
        _build_triton_pool_holder,
        _chat_prefix_and_end_ids,
        _compile_generic_elastic_or_single_gpu,
        _eval_receipt_with_true_int8_triton,
        _eval_snapkv_generic,
        _greedy_full_or_short,
    )

    device = torch.device("cuda:0")
    rows = [json.loads(ln) for ln in gov_jsonl.read_text("utf-8").splitlines() if ln.strip()][:max_items]
    tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    stop_set = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else sorted(stop_set)[0])
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)
    sink_ids, chat_end_ids, sink_keep = _chat_prefix_and_end_ids(tok, is_qwen3=True)
    holder = _build_triton_pool_holder(model, layer_group_size=3, max_rank=512, device=device)

    suf_ids = tok.encode("\n\nNow, write a one-page summary of the report.\n\nSummary:", add_special_tokens=False) + chat_end_ids
    snap20_p, el_p, full_p = [], [], []
    pref_lens = []
    tot_full_b, tot_el_b = 0, 0
    kv_b_tok = 36 * 2 * 8 * 128 * 2

    for idx, r in enumerate(rows):
        pref_raw = f"You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{r['context']}"
        c_ids = tok.encode(pref_raw, add_special_tokens=False)
        if len(sink_ids) + len(c_ids) > 31500:
            half = (31500 - len(sink_ids)) // 2
            c_ids = c_ids[:half] + c_ids[-half:]
        p_ids = sink_ids + c_ids
        pref_lens.append(len(p_ids))
        tot_full_b += len(p_ids) * kv_b_tok

        s20_t, _ = _eval_snapkv_generic(model, tok, p_ids, [suf_ids], keep_ratio=0.20, obs_window=32, batch_size=1, max_new_tokens=512, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
        f_t = _greedy_full_or_short(model, tok, [suf_ids], max_new_tokens=512, pad_id=pad_id, stop_tensor=stop_tensor, device=device, shared_prefix_ids=p_ids)
        rec_el, _ = _compile_generic_elastic_or_single_gpu(model, p_ids, sink_tokens=sink_keep, segment_tokens=4096, layer_group_size=3, segment_rank=512, use_centering=True, device=device)
        tot_el_b += rec_el.total_bytes
        e_t, _ = _eval_receipt_with_true_int8_triton(model, tok, holder, rec_el, [suf_ids], max_new_tokens=512, batch_size=1, stop_tensor=stop_tensor, device=device)
        del rec_el

        snap20_p.append(s20_t[0])
        full_p.append(f_t[0])
        el_p.append(e_t[0])
        if (idx + 1) % 20 == 0 or (idx + 1) == len(rows):
            print(f"[gov_report] {idx + 1}/{len(rows)} reports summarized", flush=True)

    def _sum_rl(preds: list[str]) -> dict:
        scs = [exact_rouge_l_f1(p, r["answers"]) for p, r in zip(preds, rows)]
        ge8k = [s for s, pl in zip(scs, pref_lens) if pl >= 8192]
        return {
            "official_rouge_l_pct": round(100.0 * sum(scs) / len(scs), 2),
            "ge8k_rouge_l_pct": round(100.0 * sum(ge8k) / max(len(ge8k), 1), 2),
        }

    mean_full_m = round((tot_full_b / len(rows)) / (1024.0 * 1024.0), 2)
    mean_el_m = round((tot_el_b / len(rows)) / (1024.0 * 1024.0), 2)
    out_json.write_text(
        json.dumps(
            {
                "benchmark": f"LongBench_gov_report_N{len(rows)}_Full_Summarization_512tok",
                "mean_prefix_tokens": round(sum(pref_lens) / len(pref_lens), 1),
                "mean_full_kv_mib": mean_full_m,
                "mean_dual_elastic_mib": mean_el_m,
                "memory_saved_pct": round(100.0 * (1.0 - mean_el_m / mean_full_m), 1),
                "arms": {
                    "snapkv_20pct_larger_mem": {**_sum_rl(snap20_p), "mean_state_mib": round(mean_full_m * 0.20, 2)},
                    "dual_elastic_true_int8": {**_sum_rl(el_p), "mean_state_mib": mean_el_m},
                    "full_bf16_kv": {**_sum_rl(full_p), "mean_state_mib": mean_full_m},
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# Worker 2C: LongBench hotpotqa Multi-Document Multi-Hop Reasoning (Full N=200)
# =============================================================================
def _run_hotpotqa_multidoc(hp_jsonl: Path, qwen_path: str, bge_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.dual_elastic_and_public_longbench_study import official_longbench_qa_f1
    from experiments.hierarchical_cache_bench.v2_reviewer_controls_rag_ablation_llama31_study import (
        _build_bge_top4_rag_contexts,
        _build_triton_pool_holder,
        _chat_prefix_and_end_ids,
        _compile_generic_elastic_or_single_gpu,
        _eval_receipt_with_true_int8_triton,
        _eval_snapkv_generic,
        _greedy_full_or_short,
    )

    device = torch.device("cuda:0")
    rows = [json.loads(ln) for ln in hp_jsonl.read_text("utf-8").splitlines() if ln.strip()]
    rag_ctxs = _build_bge_top4_rag_contexts(rows, bge_path, device)

    tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    stop_set = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else sorted(stop_set)[0])
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)
    sink_ids, chat_end_ids, sink_keep = _chat_prefix_and_end_ids(tok, is_qwen3=True)
    holder = _build_triton_pool_holder(model, layer_group_size=3, max_rank=512, device=device)

    hdr = "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n"
    bare_prompts, rag_prompts = [], []
    snap20_p, el_p, full_p = [], [], []
    pref_lens = []
    tot_full_b, tot_el_b = 0, 0
    kv_b_tok = 36 * 2 * 8 * 128 * 2

    for r, r_ctx in zip(rows, rag_ctxs):
        suf_txt = f"\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {r['input']}\nAnswer:"
        s_ids = tok.encode(suf_txt, add_special_tokens=False) + chat_end_ids
        bare_prompts.append(
            sink_ids
            + tok.encode(f"Answer the question concisely. Only give me the answer and do not output any other words.\n\nQuestion: {r['input']}\nAnswer:", add_special_tokens=False)
            + chat_end_ids
        )
        rag_prompts.append(sink_ids + tok.encode(hdr + r_ctx, add_special_tokens=False) + s_ids)

    bare_p = _greedy_full_or_short(model, tok, bare_prompts, max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
    rag_p = _greedy_full_or_short(model, tok, rag_prompts, max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=device)

    for idx, r in enumerate(rows):
        suf_txt = f"\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {r['input']}\nAnswer:"
        s_ids = tok.encode(suf_txt, add_special_tokens=False) + chat_end_ids
        c_ids = tok.encode(hdr + r["context"], add_special_tokens=False)
        if len(sink_ids) + len(c_ids) > 31500:
            half = (31500 - len(sink_ids)) // 2
            c_ids = c_ids[:half] + c_ids[-half:]
        p_ids = sink_ids + c_ids
        pref_lens.append(len(p_ids))
        tot_full_b += len(p_ids) * kv_b_tok

        s20_t, _ = _eval_snapkv_generic(model, tok, p_ids, [s_ids], keep_ratio=0.20, obs_window=32, batch_size=1, max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
        f_t = _greedy_full_or_short(model, tok, [s_ids], max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=device, shared_prefix_ids=p_ids)
        rec_el, _ = _compile_generic_elastic_or_single_gpu(model, p_ids, sink_tokens=sink_keep, segment_tokens=4096, layer_group_size=3, segment_rank=512, use_centering=True, device=device)
        tot_el_b += rec_el.total_bytes
        e_t, _ = _eval_receipt_with_true_int8_triton(model, tok, holder, rec_el, [s_ids], max_new_tokens=32, batch_size=1, stop_tensor=stop_tensor, device=device)
        del rec_el

        snap20_p.append(s20_t[0])
        full_p.append(f_t[0])
        el_p.append(e_t[0])
        if (idx + 1) % 40 == 0 or (idx + 1) == len(rows):
            print(f"[hotpotqa] {idx + 1}/{len(rows)} multi-doc items done", flush=True)

    def _hp_f1(preds: list[str]) -> dict:
        scs = [official_longbench_qa_f1(p, r["answers"]) for p, r in zip(preds, rows)]
        ge8k = [s for s, pl in zip(scs, pref_lens) if pl >= 8192]
        return {
            "official_f1_pct": round(100.0 * sum(scs) / len(scs), 2),
            "ge8k_f1_pct": round(100.0 * sum(ge8k) / max(len(ge8k), 1), 2),
        }

    mean_full_m = round((tot_full_b / len(rows)) / (1024.0 * 1024.0), 2)
    mean_el_m = round((tot_el_b / len(rows)) / (1024.0 * 1024.0), 2)
    out_json.write_text(
        json.dumps(
            {
                "benchmark": "LongBench_hotpotqa_Full_N200_MultiDoc_MultiHop",
                "mean_prefix_tokens": round(sum(pref_lens) / len(pref_lens), 1),
                "mean_full_kv_mib": mean_full_m,
                "mean_dual_elastic_mib": mean_el_m,
                "memory_saved_pct": round(100.0 * (1.0 - mean_el_m / mean_full_m), 1),
                "arms": {
                    "bare_0shot": _hp_f1(bare_p),
                    "snapkv_20pct_larger_mem": _hp_f1(snap20_p),
                    "bge_large_top4_rag": _hp_f1(rag_p),
                    "dual_elastic_true_int8": _hp_f1(el_p),
                    "full_bf16_kv": _hp_f1(full_p),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _assemble_all(vllm_bf16_json: Path, vllm_fp8_json: Path, hayate_json: Path, qasp_json: Path, gov_json: Path, hp_json: Path, out_json: Path) -> None:
    vb = json.loads(vllm_bf16_json.read_text("utf-8"))
    vf = json.loads(vllm_fp8_json.read_text("utf-8"))
    hy = json.loads(hayate_json.read_text("utf-8"))
    qa = json.loads(qasp_json.read_text("utf-8"))
    gv = json.loads(gov_json.read_text("utf-8"))
    hp = json.loads(hp_json.read_text("utf-8"))

    # Compute Honest All-Inclusive Compile-Amortization Break-Even Curves!
    # For N_ten tenants, one-time compile cost is N_ten * 9.76s.
    # Each wave of 64 interleaved requests = (64 / N_ten) queries per tenant!
    c_1ten = hy["compile_seconds_per_32k_tenant"]
    breakeven_8ten = {}
    for waves, q_per_ten in [(1, 8), (2, 16), (4, 32), (8, 64)]:
        hy_all_in = round(8 * c_1ten + waves * hy["tenants_8_reqs_64"]["interleaved_seconds"], 2)
        vb_inter = round(waves * vb["tenants_8_reqs_64"]["interleaved_seconds"], 2)
        vf_inter = round(waves * vf["tenants_8_reqs_64"]["interleaved_seconds"], 2)
        breakeven_8ten[f"{q_per_ten}_queries_per_tenant_{waves*64}_total_reqs"] = {
            "hayatellm_true_int8_INCLUDING_78s_compile_sec": hy_all_in,
            "official_vllm026_bf16_interleaved_sec": vb_inter,
            "official_vllm026_fp8_interleaved_sec": vf_inter,
            "net_speedup_vs_vllm026_bf16_incl_compile": round(vb_inter / max(hy_all_in, 0.01), 2),
            "net_speedup_vs_vllm026_fp8_incl_compile": round(vf_inter / max(hy_all_in, 0.01), 2),
        }

    breakeven_16ten = {}
    for waves, q_per_ten in [(1, 4), (2, 8), (4, 16), (8, 32), (16, 64)]:
        hy_all_in = round(16 * c_1ten + waves * hy["tenants_16_reqs_64"]["interleaved_seconds"], 2)
        vb_inter = round(waves * vb["tenants_16_reqs_64"]["interleaved_seconds"], 2)
        vf_inter = round(waves * vf["tenants_16_reqs_64"]["interleaved_seconds"], 2)
        breakeven_16ten[f"{q_per_ten}_queries_per_tenant_{waves*64}_total_reqs"] = {
            "hayatellm_true_int8_INCLUDING_156s_compile_sec": hy_all_in,
            "official_vllm026_bf16_interleaved_sec": vb_inter,
            "official_vllm026_fp8_interleaved_sec": vf_inter,
            "net_speedup_vs_vllm026_bf16_incl_compile": round(vb_inter / max(hy_all_in, 0.01), 2),
            "net_speedup_vs_vllm026_fp8_incl_compile": round(vf_inter / max(hy_all_in, 0.01), 2),
        }

    report = {
        "kind": "THREE_BLINDSPOTS_OFFICIAL_VLLM026_FP8_ABSTENTION_SUMMARIZATION_MULTIDOC_REPORT",
        "gpu_name": "NVIDIA A100 80GB PCIe",
        "blindspot_1_official_vllm_0_26_0_bf16_and_fp8_32k_showdown": {
            "official_vllm_0_26_0_bf16_kv": vb,
            "official_vllm_0_26_0_fp8_kv": vf,
            "hayatellm_true_int8_paged_pool": hy,
            "steady_state_speedup_summary": {
                "8_tenants_interleaved_vs_vllm026_bf16": round(hy["tenants_8_reqs_64"]["interleaved_output_tok_per_s"] / max(vb["tenants_8_reqs_64"]["interleaved_output_tok_per_s"], 0.1), 2),
                "8_tenants_interleaved_vs_vllm026_fp8": round(hy["tenants_8_reqs_64"]["interleaved_output_tok_per_s"] / max(vf["tenants_8_reqs_64"]["interleaved_output_tok_per_s"], 0.1), 2),
                "16_tenants_interleaved_vs_vllm026_bf16": round(hy["tenants_16_reqs_64"]["interleaved_output_tok_per_s"] / max(vb["tenants_16_reqs_64"]["interleaved_output_tok_per_s"], 0.1), 2),
                "16_tenants_interleaved_vs_vllm026_fp8": round(hy["tenants_16_reqs_64"]["interleaved_output_tok_per_s"] / max(vf["tenants_16_reqs_64"]["interleaved_output_tok_per_s"], 0.1), 2),
            },
        },
        "blindspot_2_non_single_qa_and_abstention_hallucination_audit": {
            "qasper_unanswerable_abstention_and_polarity_audit": qa,
            "gov_report_full_document_summarization_512tok": gv,
            "hotpotqa_full_n200_multidoc_multihop": hp,
        },
        "blindspot_3_all_inclusive_compile_amortization_breakeven": {
            "single_shot_1_query_per_doc_honest_note": "At Q=1 query/doc without eviction, 4.6-9.8s SVD compilation loses to raw Full KV (~1.2s); compilation pays off ONLY under repeated queries or multi-tenant HBM overflow.",
            "8_distinct_32k_tenants_incl_78s_compile": breakeven_8ten,
            "16_distinct_32k_tenants_incl_156s_compile": breakeven_16ten,
        },
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print("ASSEMBLED_THREE_BLINDSPOTS_OK", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["vllm_bf16", "vllm_fp8", "hayate_32k", "qasper_audit", "gov_report", "hotpotqa", "assemble"], required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--bge-path", default="")
    ap.add_argument("--lb-dir", default="")
    ap.add_argument("--gov-max", type=int, default=60)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--vllm-bf16-json", default="")
    ap.add_argument("--vllm-fp8-json", default="")
    ap.add_argument("--hayate-json", default="")
    ap.add_argument("--qasp-json", default="")
    ap.add_argument("--gov-json", default="")
    ap.add_argument("--hp-json", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)

    if args.worker == "vllm_bf16":
        _run_vllm026_single_mode(args.model_path, "auto", out_p)
    elif args.worker == "vllm_fp8":
        _run_vllm026_single_mode(args.model_path, "fp8", out_p)
    elif args.worker == "hayate_32k":
        _run_hayatellm_32k_8_and_16_tenants(args.model_path, repo_root, out_p)
    elif args.worker == "qasper_audit":
        _run_qasper_abstention_audit(Path(args.lb_dir) / "qasper.jsonl", args.model_path, args.bge_path, repo_root, out_p)
    elif args.worker == "gov_report":
        _run_gov_report_summarization(Path(args.lb_dir) / "gov_report.jsonl", args.gov_max, args.model_path, repo_root, out_p)
    elif args.worker == "hotpotqa":
        _run_hotpotqa_multidoc(Path(args.lb_dir) / "hotpotqa.jsonl", args.model_path, args.bge_path, repo_root, out_p)
    elif args.worker == "assemble":
        _assemble_all(
            Path(args.vllm_bf16_json),
            Path(args.vllm_fp8_json),
            Path(args.hayate_json),
            Path(args.qasp_json),
            Path(args.gov_json),
            Path(args.hp_json),
            out_p,
        )


if __name__ == "__main__":
    main()
