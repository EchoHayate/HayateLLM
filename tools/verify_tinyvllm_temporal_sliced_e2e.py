from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _select_idle_a100() -> dict:
    gpu_csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps_csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = {ln.split(",")[0].strip() for ln in apps_csv.splitlines() if ln.strip()}
    for ln in gpu_csv.splitlines():
        cols = [seg.strip() for seg in ln.split(",")]
        if len(cols) == 5 and "A100" in cols[2] and cols[1] not in busy and int(cols[3]) >= 65536 and int(cols[4]) <= 512:
            return {"index": int(cols[0]), "name": cols[2], "free_mib": int(cols[3]), "used_mib": int(cols[4])}
    raise RuntimeError("No idle A100 80GB GPU available")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--bundle-pt", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    selected_gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_gpu["index"])

    import torch

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    from experiments.hierarchical_cache_bench.temporal_sliced_pos_lora_study import (
        build_29_natural_temporal_eval_suite,
    )
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        score_episodic_answer,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    raw_pt = Path(args.bundle_pt).resolve().read_bytes()
    if _sha256_bytes(raw_pt) != args.expected_sha256:
        raise ValueError("SHA256 mismatch on temporal_sliced_r24.pt")
    loaded = torch.load(io.BytesIO(raw_pt), map_location="cpu", weights_only=True)

    suite = build_29_natural_temporal_eval_suite()
    short_hdr = "Based on our INC-2026-7741 Helios engineering session memory, answer accurately:\n"
    all_29 = (
        suite["final_16_questions"]
        + suite["natural_day1_7_questions"]
        + suite["mid_day2_6_questions"]
    )

    engine = LLMEngine(
        args.model_path,
        max_num_batched_tokens=65536,
        max_num_seqs=64,
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        tensor_parallel_size=1,
        enforce_eager=False,
        prefix_lora_max_slots=2,
        prefix_lora_rank=4,
        prefix_lora_enable_mlp=True,
    )
    try:
        tok = engine.tokenizer
        eos_id = getattr(engine.scheduler, "eos", getattr(tok, "eos_token_id", None))

        rec = engine.register_promoted_prefix_lora(
            1,
            loaded["adapter"],
            long_prefix_ids=None,
            alpha=float(loaded["alpha"]),
            rank=int(loaded["rank"]),
            name="helios_temporal_sliced_r24",
            rank_positions=loaded["rank_positions"],
            temporal_router_state=loaded["temporal_router_state"],
        )

        sids = []
        for q_obj in all_29:
            p_ids = tok.apply_chat_template(
                [{"role": "user", "content": short_hdr + q_obj["question"]}],
                tokenize=True,
                truncation=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if hasattr(p_ids, "get") and "input_ids" in p_ids:
                p_ids = p_ids["input_ids"]
            sids.append(
                engine.add_request(
                    [int(x) for x in p_ids],
                    SamplingParams(temperature=0.0, max_tokens=64, lora_slot_id=1),
                )
            )

        out_by_sid = {}
        while not engine.is_finished():
            fin, _ = engine.step(completion_only=True)
            for sid, c_ids in fin:
                dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                out_by_sid[int(sid)] = tok.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        f16_ok = [
            q["id"]
            for sid, q in zip(sids[:16], suite["final_16_questions"])
            if score_episodic_answer(out_by_sid[sid], q["answer"])
        ]
        ov7_ok = [qid for qid in f16_ok if qid in set(suite["override_7_ids"])]
        st9_ok = [qid for qid in f16_ok if qid not in set(suite["override_7_ids"])]
        d1_ok = [
            q["id"]
            for sid, q in zip(sids[16:23], suite["natural_day1_7_questions"])
            if score_episodic_answer(out_by_sid[sid], q["answer"])
        ]
        d2_ok = [
            q["id"]
            for sid, q in zip(sids[23:], suite["mid_day2_6_questions"])
            if score_episodic_answer(out_by_sid[sid], q["answer"])
        ]

        tot_ok = len(f16_ok) + len(d1_ok) + len(d2_ok)
        rep = {
            "kind": "TINYVLLM_TEMPORAL_SLICED_POS_LORA_E2E_REPORT",
            "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
            "single_slot_concurrent_mixed_horizons": True,
            "cudagraph_enabled": True,
            "online_rank_expanded": bool(rec.get("rank_expanded")),
            "pool_capacity_after": int(engine.model_runner.model.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.rank),
            "resident_mib": round(rec["slot_resident_bytes"] / (1024.0 * 1024.0), 3),
            "final_16_pass": f"{len(f16_ok)}/16",
            "override_7_pass": f"{len(ov7_ok)}/7",
            "static_9_pass": f"{len(st9_ok)}/9",
            "natural_day1_7_pass": f"{len(d1_ok)}/7",
            "intermediate_day2_6_pass": f"{len(d2_ok)}/6",
            "overall_29_concurrent_pass": f"{tot_ok}/29",
            "overall_29_accuracy": round(tot_ok / 29.0, 4),
        }
        Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
