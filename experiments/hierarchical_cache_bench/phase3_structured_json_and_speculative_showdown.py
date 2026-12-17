from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


CLINICAL_SCHEMA = {
    "type": "object",
    "properties": {
        "patient_id": {"type": "integer"},
        "triage_level": {"enum": ["CRITICAL", "URGENT", "ROUTINE"]},
        "dosage_mg": {"type": "number"},
        "requires_icu": {"type": "boolean"},
        "department": {"type": "string"},
    },
}


def _build_clinical_extraction_cases(n_cases: int = 32) -> list[dict]:
    levels = ["CRITICAL", "URGENT", "ROUTINE"]
    depts = ["Cardiology", "Neurology", "Oncology", "Trauma"]
    cases = []
    for i in range(n_cases):
        pid = 10400 + i * 17
        lvl = levels[i % 3]
        dose = round(12.5 + (i % 7) * 5.0, 1)
        icu = (i % 3) == 0
        dept = depts[i % 4]
        text = (
            f"<|im_start|>user\n"
            f"Clinical Note #{i+1}: Patient #{pid} admitted to {dept}. "
            f"Assessed triage severity is {lvl}. Administer {dose} mg IV bolus. "
            f"ICU transfer required: {'yes' if icu else 'no'}.\n"
            f"Extract the record fields (patient_id, triage_level, dosage_mg, requires_icu, department). "
            f"Explain briefly if helpful and format nicely.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        cases.append(
            {
                "prompt": text,
                "gold_pid": pid,
                "gold_lvl": lvl,
                "gold_dose": dose,
                "gold_icu": icu,
                "gold_dept": dept,
            }
        )
    return cases


def _validate_clinical_json(raw_text: str, case: dict) -> tuple[bool, bool]:
    clean = raw_text.replace("<|im_end|>", "").strip()
    try:
        obj = json.loads(clean)
    except Exception:
        return False, False
    if not isinstance(obj, dict):
        return False, False
    schema_ok = (
        isinstance(obj.get("patient_id"), int)
        and not isinstance(obj.get("patient_id"), bool)
        and obj.get("triage_level") in ("CRITICAL", "URGENT", "ROUTINE")
        and isinstance(obj.get("dosage_mg"), (int, float))
        and not isinstance(obj.get("dosage_mg"), bool)
        and isinstance(obj.get("requires_icu"), bool)
        and isinstance(obj.get("department"), str)
    )
    if not schema_ok:
        return False, False
    exact_val_ok = (
        int(obj["patient_id"]) == int(case["gold_pid"])
        and obj["triage_level"] == case["gold_lvl"]
        and abs(float(obj["dosage_mg"]) - float(case["gold_dose"])) < 1e-3
        and bool(obj["requires_icu"]) == bool(case["gold_icu"])
    )
    return True, exact_val_ok


def _build_code_refactor_prompts(n_prompts: int = 8) -> list[str]:
    prompts = []
    for i in range(n_prompts):
        svc = f"OrderSettlementPipelineV{i+1}"
        fn_code = (
            f"class {svc}:\n"
            f"    def __init__(self, ledger_client, retry_budget: int = {3 + (i % 4)}, timeout_ms: int = {250 + i * 50}):\n"
            f"        self.ledger_client = ledger_client\n"
            f"        self.retry_budget = retry_budget\n"
            f"        self.timeout_ms = timeout_ms\n"
            f"        self.audit_namespace = 'settlement.v{i+1}.production'\n\n"
            f"    def process_settlement_batch(self, batch_id: str, records: list[dict]) -> dict:\n"
            f"        validated_records = [r for r in records if r.get('amount_cents', 0) > 0 and r.get('currency') == 'USD']\n"
            f"        total_cents = sum(r['amount_cents'] for r in validated_records)\n"
            f"        receipt = self.ledger_client.commit_atomic(\n"
            f"            namespace=self.audit_namespace,\n"
            f"            batch_id=batch_id,\n"
            f"            records=validated_records,\n"
            f"            total_cents=total_cents,\n"
            f"            timeout_ms=self.timeout_ms,\n"
            f"        )\n"
            f"        return {{'batch_id': batch_id, 'committed_count': len(validated_records), 'total_cents': total_cents, 'tx_hash': receipt['tx_hash']}}\n"
        )
        prompt = (
            f"<|im_start|>user\n"
            f"Rewrite the following Python class `{svc}` verbatim, adding a `dry_run: bool = False` parameter to `process_settlement_batch` "
            f"(when `dry_run` is True, skip `commit_atomic` and set `'tx_hash': 'DRY_RUN'`). Output ONLY the updated Python class code without markdown fences:\n\n"
            f"{fn_code}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        prompts.append(prompt)
    return prompts


def _run_hayate_phase3_json_and_spec(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoTokenizer
    from experiments.hierarchical_cache_bench.cpp_scheduler_and_l1_eviction_vllm026_study import (
        _build_32k_passkey_topics,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.layers.structured_output import _COMPILED_FSM_CACHE, compile_response_format_fsm
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    seg_pages = (8192 + 255) // 256 + 1
    tot_pages = ((32000 + 255) // 256 + 4) * 4 + 32

    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=32768,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.55,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=tot_pages,
        latent_dir_max_blocks_per_slot=seg_pages,
        latent_dir_max_rank=512,
    )

    # =========================================================================
    # PART A: Structured JSON Schema Guided Decoding (`response_format`)
    # =========================================================================
    cases = _build_clinical_extraction_cases(32)
    case_prompts = [tok.encode(c["prompt"], add_special_tokens=False) for c in cases]
    resp_fmt = {"type": "json_schema", "json_schema": {"name": "ClinicalRecord", "schema": CLINICAL_SCHEMA}}

    _COMPILED_FSM_CACHE.clear()
    t_c0 = time.perf_counter()
    fsm_cold = compile_response_format_fsm(resp_fmt, tok, 151936, extra_eos_ids=[eng.cpp_fast_engine.eos])
    _ = fsm_cold.get_gpu_table(eng.cpp_fast_engine.device)
    torch.cuda.synchronize()
    cold_compile_ms = (time.perf_counter() - t_c0) * 1000.0

    t_c1 = time.perf_counter()
    _ = compile_response_format_fsm(resp_fmt, tok, 151936, extra_eos_ids=[eng.cpp_fast_engine.eos])
    cached_compile_ms = (time.perf_counter() - t_c1) * 1000.0

    # 1) Unconstrained baseline at temperature=0.85, top_p=0.95
    sp_unconstrained = SamplingParams(temperature=0.85, top_p=0.95, top_k=50, max_tokens=96, ignore_eos=False)
    _ = eng.generate(case_prompts[:2], sp_unconstrained, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs_uncon = eng.generate(case_prompts, sp_unconstrained, use_tqdm=False)
    torch.cuda.synchronize()
    uncon_s = time.perf_counter() - t0
    uncon_toks = sum(len(o["token_ids"]) for o in outs_uncon)
    uncon_valid = 0
    uncon_acc = 0
    for o, c in zip(outs_uncon, cases):
        v_ok, a_ok = _validate_clinical_json(o["text"], c)
        uncon_valid += int(v_ok)
        uncon_acc += int(a_ok)

    # 2) HayateLLM Constrained JSON Schema FSM + Triton Bitmask at temperature=0.85, top_p=0.95
    sp_json = SamplingParams(
        temperature=0.85,
        top_p=0.95,
        top_k=50,
        max_tokens=96,
        ignore_eos=False,
        response_format=resp_fmt,
    )
    _ = eng.generate(case_prompts[:2], sp_json, use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs_json = eng.generate(case_prompts, sp_json, use_tqdm=False)
    torch.cuda.synchronize()
    json_s = time.perf_counter() - t0
    json_toks = sum(len(o["token_ids"]) for o in outs_json)
    json_valid = 0
    json_acc = 0
    for o, c in zip(outs_json, cases):
        v_ok, a_ok = _validate_clinical_json(o["text"], c)
        json_valid += int(v_ok)
        json_acc += int(a_ok)

    # =========================================================================
    # PART B: C++17 Zero-Memory Suffix N-Gram Speculative Decoding (`B=1`)
    # =========================================================================
    code_prompts = [tok.encode(p, add_special_tokens=False) for p in _build_code_refactor_prompts(8)]
    sp_std = SamplingParams(temperature=0.0, max_tokens=192, ignore_eos=False, speculative_lookahead=0)
    sp_spec = SamplingParams(temperature=0.0, max_tokens=192, ignore_eos=False, speculative_lookahead=5)

    _ = eng.generate([code_prompts[0]], sp_std, use_tqdm=False)
    _ = eng.generate([code_prompts[0]], sp_spec, use_tqdm=False)
    torch.cuda.synchronize()

    eng.cpp_fast_engine.core.clear_prefix_block_hashes()
    t0 = time.perf_counter()
    std_code_outs = []
    for cp in code_prompts:
        eng.cpp_fast_engine.core.clear_prefix_block_hashes()
        std_code_outs.append(eng.generate([cp], sp_std, use_tqdm=False)[0])
    torch.cuda.synchronize()
    std_b1_s = time.perf_counter() - t0

    eng.cpp_fast_engine.core.reset_all()
    t0 = time.perf_counter()
    spec_code_outs = []
    for cp in code_prompts:
        eng.cpp_fast_engine.core.clear_prefix_block_hashes()
        spec_code_outs.append(eng.generate([cp], sp_spec, use_tqdm=False)[0])
    torch.cuda.synchronize()
    spec_b1_s = time.perf_counter() - t0
    spec_stats = dict(eng.cpp_fast_engine.core.get_speculative_stats())

    exact_seq_parity = sum(int(a["token_ids"] == b["token_ids"]) for a, b in zip(std_code_outs, spec_code_outs))
    total_b1_toks = sum(len(a["token_ids"]) for a in std_code_outs)

    # Also verify Synergy: 32K Compressed L0 Latent Prefix + Zero-Memory C++17 Prompt-Lookup Speculation!
    archiver = eng.enable_l1_eviction_latent_archiver(
        max_l2_entries=8,
        min_archive_tokens=4096,
        keep_tail_tokens=32,
        rank_k=512,
        rank_v=512,
        sink_tokens=4,
        segment_tokens=8192,
        pin_memory=True,
        async_background=True,
        high_watermark_ratio=0.01,
    )
    topics = _build_32k_passkey_topics(tok, num_topics=1, target_prefix_tokens=32000)
    _ = eng.generate([topics[0]["prefix_ids"] + topics[0]["queries"][0]["suffix_ids"]], SamplingParams(temperature=0.0, max_tokens=8), use_tqdm=False)
    for blks in archiver.flush_background_archives():
        eng.cpp_fast_engine.core.unpin_archived_blocks(blks)
    eng.cpp_fast_engine.core.clear_prefix_block_hashes()

    quote_suffix = tok.encode(
        "\n\nQuote verbatim the exact paragraph around CRITICAL RECORD MID-00 (at least 4 sentences verbatim) and then repeat CRITICAL RECORD MID-00 verbatim:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    full_32k_quote_prompt = topics[0]["prefix_ids"] + quote_suffix
    # Warm L2 -> L0 swap once
    _ = eng.generate([full_32k_quote_prompt], SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    out_32k_std = eng.generate([full_32k_quote_prompt], SamplingParams(temperature=0.0, max_tokens=160, speculative_lookahead=0), use_tqdm=False)[0]
    torch.cuda.synchronize()
    s_32k_std = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_32k_spec = eng.generate([full_32k_quote_prompt], SamplingParams(temperature=0.0, max_tokens=160, speculative_lookahead=5), use_tqdm=False)[0]
    torch.cuda.synchronize()
    s_32k_spec = time.perf_counter() - t0

    eng.exit()
    out_json.write_text(
        json.dumps(
            {
                "phase_3a_structured_json_schema_decoding": {
                    "num_cases": 32,
                    "sampling": "temperature=0.85, top_p=0.95, top_k=50",
                    "first_time_schema_compile_ms": round(cold_compile_ms, 2),
                    "cached_schema_compile_ms": round(cached_compile_ms, 4),
                    "unconstrained": {
                        "valid_json_schema_rate": f"{uncon_valid}/32 ({round(100.0 * uncon_valid / 32, 1)}%)",
                        "exact_field_extraction_rate": f"{uncon_acc}/32 ({round(100.0 * uncon_acc / 32, 1)}%)",
                        "seconds": round(uncon_s, 3),
                        "tok_per_s": round(uncon_toks / max(uncon_s, 1e-4), 1),
                    },
                    "hayate_fsm_triton_bitmask": {
                        "valid_json_schema_rate": f"{json_valid}/32 ({round(100.0 * json_valid / 32, 1)}%)",
                        "exact_field_extraction_rate": f"{json_acc}/32 ({round(100.0 * json_acc / 32, 1)}%)",
                        "seconds": round(json_s, 3),
                        "tok_per_s": round(json_toks / max(json_s, 1e-4), 1),
                        "sample_output": outs_json[0]["text"].replace("<|im_end|>", "").strip(),
                    },
                },
                "phase_3b_cpp17_zero_memory_ngram_speculative_decoding": {
                    "code_refactoring_8_tasks_b1": {
                        "total_generated_tokens": total_b1_toks,
                        "exact_sequence_parity": f"{exact_seq_parity}/8 (100% lossless)" if exact_seq_parity == 8 else f"{exact_seq_parity}/8",
                        "standard_cudagraph_b1_seconds": round(std_b1_s, 3),
                        "standard_cudagraph_b1_tok_per_s": round(total_b1_toks / max(std_b1_s, 1e-4), 1),
                        "speculative_k5_b1_seconds": round(spec_b1_s, 3),
                        "speculative_k5_b1_tok_per_s": round(total_b1_toks / max(spec_b1_s, 1e-4), 1),
                        "latency_speedup": round(std_b1_s / max(spec_b1_s, 1e-4), 2),
                        "spec_stats": spec_stats,
                    },
                    "compressed_32k_l0_quote_extraction_synergy": {
                        "exact_token_match": out_32k_std["token_ids"] == out_32k_spec["token_ids"],
                        "generated_tokens": len(out_32k_std["token_ids"]),
                        "l0_standard_b1_seconds": round(s_32k_std, 3),
                        "l0_standard_b1_tok_per_s": round(len(out_32k_std["token_ids"]) / max(s_32k_std, 1e-4), 1),
                        "l0_speculative_k5_b1_seconds": round(s_32k_spec, 3),
                        "l0_speculative_k5_b1_tok_per_s": round(len(out_32k_spec["token_ids"]) / max(s_32k_spec, 1e-4), 1),
                        "synergy_speedup": round(s_32k_std / max(s_32k_spec, 1e-4), 2),
                    },
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_sglang_xgrammar_and_b1(model_path: str, out_json: Path) -> None:
    import sglang as sgl
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    cases = _build_clinical_extraction_cases(32)
    case_prompts = [tok.encode(c["prompt"], add_special_tokens=False) for c in cases]
    code_prompts = [tok.encode(p, add_special_tokens=False) for p in _build_code_refactor_prompts(8)]
    schema_str = json.dumps(CLINICAL_SCHEMA)

    eng = sgl.Engine(
        model_path=model_path,
        attention_backend="flashinfer",
        mem_fraction_static=0.55,
        context_length=32768,
        max_running_requests=64,
        disable_cuda_graph=False,
    )
    sp_json = {"temperature": 0.85, "top_p": 0.95, "top_k": 50, "max_new_tokens": 96, "json_schema": schema_str}
    _ = eng.generate(input_ids=case_prompts[:2], sampling_params=sp_json)

    t0 = time.perf_counter()
    outs = eng.generate(input_ids=case_prompts, sampling_params=sp_json)
    sgl_json_s = time.perf_counter() - t0
    sgl_json_toks = sum(int(o["meta_info"]["completion_tokens"]) for o in outs)
    sgl_valid = sum(int(_validate_clinical_json(o["text"], c)[0]) for o, c in zip(outs, cases))

    sp_b1 = {"temperature": 0.0, "max_new_tokens": 192}
    _ = eng.generate(input_ids=[code_prompts[0]], sampling_params=sp_b1)
    t0 = time.perf_counter()
    b1_outs = [eng.generate(input_ids=[cp], sampling_params=sp_b1)[0] for cp in code_prompts]
    sgl_b1_s = time.perf_counter() - t0
    sgl_b1_toks = sum(int(o["meta_info"]["completion_tokens"]) for o in b1_outs)
    eng.shutdown()

    out_json.write_text(
        json.dumps(
            {
                "engine": "Official SGLang (XGrammar json_schema + FlashInfer CUDA Graph)",
                "json_schema_32_reqs": {
                    "valid_rate": f"{sgl_valid}/32",
                    "seconds": round(sgl_json_s, 3),
                    "tok_per_s": round(sgl_json_toks / max(sgl_json_s, 1e-4), 1),
                },
                "code_refactor_b1_8_tasks": {
                    "total_tokens": sgl_b1_toks,
                    "seconds": round(sgl_b1_s, 3),
                    "tok_per_s": round(sgl_b1_toks / max(sgl_b1_s, 1e-4), 1),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["hayate-phase3", "sglang-phase3"])
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "hayate-phase3":
        _run_hayate_phase3_json_and_spec(args.model_path, repo_root, out_p)
    else:
        _run_sglang_xgrammar_and_b1(args.model_path, out_p)


if __name__ == "__main__":
    main()
