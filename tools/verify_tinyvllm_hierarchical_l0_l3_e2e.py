from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _select_idle_a100() -> dict:
    gpu_csv = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.free,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    apps_csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = {ln.split(",")[0].strip() for ln in apps_csv.splitlines() if ln.strip()}
    for ln in gpu_csv.splitlines():
        cols = [seg.strip() for seg in ln.split(",")]
        if len(cols) != 5:
            continue
        idx_s, uuid_s, name_s, free_s, used_s = cols
        if "A100" in name_s and uuid_s not in busy and int(free_s) >= 65536 and int(used_s) <= 512:
            return {"index": int(idx_s), "name": name_s, "free_mib": int(free_s), "used_mib": int(used_s)}
    raise RuntimeError("No idle A100 80GB GPU found")


def _chat_ids(tokenizer, content: str) -> list[int]:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        truncation=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if hasattr(ids, "get") and "input_ids" in ids:
        ids = ids["input_ids"]
    return [int(x) for x in ids]


def _prefix_pair(tokenizer, long_hdr: str, short_hdr: str, sample_q: str) -> tuple[list[int], list[int]]:
    l_ids = _chat_ids(tokenizer, long_hdr + sample_q)
    s_ids = _chat_ids(tokenizer, short_hdr + sample_q)
    suf = 0
    while suf < min(len(l_ids), len(s_ids)) and l_ids[-1 - suf] == s_ids[-1 - suf]:
        suf += 1
    return l_ids[: len(l_ids) - suf], s_ids[: len(s_ids) - suf]


def _drain(engine, sids: list[int], tokenizer) -> dict[int, str]:
    eos_id = getattr(engine.scheduler, "eos", getattr(tokenizer, "eos_token_id", None))
    out: dict[int, str] = {}
    while not engine.is_finished():
        fin, _ = engine.step(completion_only=True)
        for sid, comp_ids in fin:
            dec = list(comp_ids[:-1]) if (comp_ids and comp_ids[-1] == eos_id) else list(comp_ids)
            out[int(sid)] = tokenizer.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    for s in sids:
        if s not in out:
            raise RuntimeError(f"Missing completed sid {s}")
    return out


def _measure_raw_kv_pcie_offload_restore_ms(torch_mod, prefix_tokens: int = 3500) -> dict:
    raw_kv_bytes = prefix_tokens * 36 * 2 * 8 * 128 * 2
    pinned_cpu_kv = torch_mod.empty((raw_kv_bytes // 2,), dtype=torch_mod.bfloat16, pin_memory=True)
    gpu_kv_buf = torch_mod.empty((raw_kv_bytes // 2,), dtype=torch_mod.bfloat16, device="cuda:0")
    stream = torch_mod.cuda.Stream()
    times_ms = []
    for trial in range(7):
        torch_mod.cuda.synchronize()
        t0 = time.perf_counter_ns()
        with torch_mod.cuda.stream(stream):
            gpu_kv_buf.copy_(pinned_cpu_kv, non_blocking=True)
        stream.synchronize()
        el_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if trial >= 2:
            times_ms.append(el_ms)
    del pinned_cpu_kv, gpu_kv_buf
    return {
        "prefix_tokens": prefix_tokens,
        "raw_kv_mib": round(raw_kv_bytes / (1024.0 * 1024.0), 2),
        "median_pcie_h2d_ms": round(statistics.median(times_ms), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-dir", required=True)
    parser.add_argument("--shas-json", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    selected_gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_gpu["index"])

    import torch

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    shas = json.loads(args.shas_json)
    ad_dir = Path(args.adapter_dir).resolve()

    def _load(fname: str, key: str) -> dict:
        raw = (ad_dir / fname).read_bytes()
        if _sha256_bytes(raw) != shas[key]:
            raise ValueError(f"SHA256 mismatch on {fname}")
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["adapter"]

    root_ad = _load("root_chronomesh_sdk.pt", "root_chronomesh_sdk")
    quota_ad = _load("child_quota_ext.pt", "child_quota_ext")
    geo_ad = _load("child_geo_ext.pt", "child_geo_ext")
    ep_ad = _load("episodic_24turn_chat.pt", "episodic_24turn_chat")

    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        build_episodic_24turn_suite,
        build_private_sdk_suite,
        evaluate_sdk_candidate_code,
        score_episodic_answer,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    sdk = build_private_sdk_suite()
    ep24 = build_episodic_24turn_suite()

    with tempfile.TemporaryDirectory(prefix="tinyvllm-l3-") as l3_dir:
        engine = LLMEngine(
            args.model_path,
            max_num_batched_tokens=65536,
            max_num_seqs=64,
            max_model_len=8192,
            gpu_memory_utilization=0.82,
            tensor_parallel_size=1,
            enforce_eager=False,
            prefix_lora_max_slots=2,
            prefix_lora_rank=16,
            prefix_lora_enable_mlp=True,
        )
        try:
            tok = engine.tokenizer
            hier_mgr = engine.enable_hierarchical_parametric_cache(
                max_l2_entries=2,
                l3_cache_dir=l3_dir,
                pin_host_memory=True,
            )

            sdk_long_hdr = sdk["root_doc"] + "\nOutput ONLY the Python `def` function with no markdown prose.\n"
            sdk_short_hdr = "Use the internal ChronoMesh v2.4 SDK (pre-imported in scope). Output ONLY the Python `def` function with no markdown prose.\n"
            root_lp, root_sp = _prefix_pair(tok, sdk_long_hdr, sdk_short_hdr, sdk["sdk_test_tasks"][0]["prompt"])

            q_long_hdr = sdk["root_doc"] + "\n" + sdk["child_quota_doc"] + "\nOutput ONLY the Python `def` function with no markdown prose.\n"
            q_short_hdr = "Use ChronoMesh Core v2.4 + Quota v1.2 (pre-imported). Output ONLY the Python `def` function with no markdown prose.\n"
            q_lp, q_sp = _prefix_pair(tok, q_long_hdr, q_short_hdr, sdk["hierarchical_test_tasks"][0]["prompt"])

            g_long_hdr = sdk["root_doc"] + "\n" + sdk["child_geo_doc"] + "\nOutput ONLY the Python `def` function with no markdown prose.\n"
            g_short_hdr = "Use ChronoMesh Core v2.4 + Geo v1.2 (pre-imported). Output ONLY the Python `def` function with no markdown prose.\n"
            g_lp, g_sp = _prefix_pair(tok, g_long_hdr, g_short_hdr, sdk["hierarchical_test_tasks"][4]["prompt"])

            ep_long_hdr = (
                "Read the 24-turn engineering session log below carefully (note all `OVERRIDING` updates on Day 2 and Day 3):\n\n"
                + ep24["transcript"]
                + "\n\nQuestion:\n"
            )
            ep_short_hdr = "Based on our INC-2026-7741 Helios engineering session history, answer accurately:\n"
            ep_lp, ep_sp = _prefix_pair(tok, ep_long_hdr, ep_short_hdr, ep24["test_questions"][0]["question"])

            hier_mgr.register_entry(
                "root_sdk",
                root_ad,
                long_prefix_ids=root_lp,
                short_prefix_ids=root_sp,
                alpha=32.0,
                rank=16,
                promote_threshold=1,
            )
            hier_mgr.register_entry(
                "child_quota",
                quota_ad,
                long_prefix_ids=q_lp,
                short_prefix_ids=q_sp,
                parent_key="root_sdk",
                alpha=32.0,
                rank=16,
                promote_threshold=1,
            )
            hier_mgr.register_entry(
                "child_geo",
                geo_ad,
                long_prefix_ids=g_lp,
                short_prefix_ids=g_sp,
                parent_key="root_sdk",
                alpha=32.0,
                rank=16,
                promote_threshold=1,
            )
            hier_mgr.register_entry(
                "episodic_inc7741",
                ep_ad,
                long_prefix_ids=ep_lp,
                short_prefix_ids=ep_sp,
                alpha=32.0,
                rank=16,
                promote_threshold=3,
            )

            trace_events = []
            for turn_i, q_idx in enumerate((0, 1, 8, 9)):
                q_obj = ep24["test_questions"][q_idx]
                raw_ids = _chat_ids(tok, ep_long_hdr + q_obj["question"])
                sid = engine.add_request(raw_ids, SamplingParams(temperature=0.0, max_tokens=96))
                q_seq = engine.scheduler.waiting[-1]
                out_txt = _drain(engine, [sid], tok)[sid]
                trace_events.append({
                    "step": f"ep_req_{turn_i + 1}",
                    "question_id": q_obj["id"],
                    "orig_tokens": len(raw_ids),
                    "scheduled_tokens": q_seq.num_prompt_tokens,
                    "lora_slot": q_seq.lora_slot_id,
                    "parent_slot": q_seq.lora_parent_slot_id,
                    "correct": score_episodic_answer(out_txt, q_obj["answer"]),
                })

            t_qa1 = sdk["hierarchical_test_tasks"][0]
            raw_qa = _chat_ids(tok, q_long_hdr + t_qa1["prompt"])
            sid_qa = engine.add_request(raw_qa, SamplingParams(temperature=0.0, max_tokens=220))
            seq_qa = engine.scheduler.waiting[-1]
            qa_meta = {
                "orig_tokens": len(raw_qa),
                "scheduled_tokens": seq_qa.num_prompt_tokens,
                "child_slot": seq_qa.lora_slot_id,
                "parent_slot": seq_qa.lora_parent_slot_id,
            }
            out_qa = _drain(engine, [sid_qa], tok)[sid_qa]
            qa_meta["unit_test_passed"] = evaluate_sdk_candidate_code(out_qa, t_qa1)["passed"]

            t_gb1 = sdk["hierarchical_test_tasks"][4]
            raw_gb = _chat_ids(tok, g_long_hdr + t_gb1["prompt"])
            sid_gb = engine.add_request(raw_gb, SamplingParams(temperature=0.0, max_tokens=220))
            seq_gb = engine.scheduler.waiting[-1]
            gb_meta = {
                "orig_tokens": len(raw_gb),
                "scheduled_tokens": seq_gb.num_prompt_tokens,
                "child_slot": seq_gb.lora_slot_id,
                "parent_slot": seq_gb.lora_parent_slot_id,
            }
            out_gb = _drain(engine, [sid_gb], tok)[sid_gb]
            gb_meta["unit_test_passed"] = evaluate_sdk_candidate_code(out_gb, t_gb1)["passed"]

            for _round in range(3):
                for raw_thrash in (
                    _chat_ids(tok, ep_long_hdr + ep24["test_questions"][4]["question"]),
                    _chat_ids(tok, q_long_hdr + t_qa1["prompt"]),
                    _chat_ids(tok, g_long_hdr + t_gb1["prompt"]),
                ):
                    s_th = engine.add_request(raw_thrash, SamplingParams(temperature=0.0, max_tokens=16))
                    _drain(engine, [s_th], tok)

            mgr_stats = hier_mgr.stats()
            raw_kv_pcie = _measure_raw_kv_pcie_offload_restore_ms(torch, prefix_tokens=3500)
            lora_swap_ms = max(float(mgr_stats["median_h2d_swap_ms"]), 0.001)

            rep = {
                "kind": "TINYVLLM_HIERARCHICAL_L0_L3_AND_TREE_E2E_REPORT",
                "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
                "l0_physical_gpu_slots": 2,
                "l2_pinned_dram_max_entries": 2,
                "registered_entries": 4,
                "l1_to_l0_promotion_trace": trace_events,
                "cudagraph_tree_composition_quota": qa_meta,
                "cudagraph_tree_composition_geo": gb_meta,
                "hierarchy_manager_stats": mgr_stats,
                "pcie_offload_comparison": {
                    "raw_3500tok_kv_cache_l2_to_gpu": raw_kv_pcie,
                    "parametric_r16_qkv_mlp_lora_l2_to_l0_ms": round(lora_swap_ms, 3),
                    "pcie_restore_speedup_vs_raw_kv_offload": round(
                        raw_kv_pcie["median_pcie_h2d_ms"] / lora_swap_ms, 2
                    ),
                },
            }
            Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        finally:
            engine.exit()


if __name__ == "__main__":
    main()
