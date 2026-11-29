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
    raise RuntimeError("No idle A100 80GB GPU found")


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

    from experiments.hierarchical_cache_bench.temporal_overwrite_and_elastic_rank_study import (
        build_4session_scaling_corpus,
    )
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        score_episodic_answer,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    shas = json.loads(args.shas_json)
    ad_dir = Path(args.adapter_dir).resolve()
    sessions4 = build_4session_scaling_corpus()
    all_48_qas = [qa for s in sessions4 for qa in s["qas"]]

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
        initial_pool_rank = int(engine.model_runner.model.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.rank)

        growth_receipts = []
        for r_val in (8, 16, 24, 32):
            raw = (ad_dir / f"elastic_r{r_val}.pt").read_bytes()
            if _sha256_bytes(raw) != shas[f"r{r_val}"]:
                raise ValueError(f"SHA256 mismatch on elastic_r{r_val}.pt")
            loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            rec = engine.register_promoted_prefix_lora(
                1,
                loaded["adapter"],
                long_prefix_ids=None,
                alpha=float(loaded["alpha"]),
                rank=int(loaded["rank"]),
                name=f"elastic_r{r_val}",
            )
            cur_pool_r = int(engine.model_runner.model.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.rank)
            growth_receipts.append({
                "loaded_rank": r_val,
                "rank_expanded_triggered": bool(rec.get("rank_expanded")),
                "pool_capacity_after": cur_pool_r,
                "resident_mib": round(rec["slot_resident_bytes"] / (1024.0 * 1024.0), 3),
            })

        sids = []
        for qa in all_48_qas:
            p_ids = tok.apply_chat_template(
                [{"role": "user", "content": qa["question"]}],
                tokenize=True,
                truncation=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if hasattr(p_ids, "get") and "input_ids" in p_ids:
                p_ids = p_ids["input_ids"]
            sids.append(engine.add_request([int(x) for x in p_ids], SamplingParams(temperature=0.0, max_tokens=48, lora_slot_id=1)))

        out_by_sid = {}
        while not engine.is_finished():
            fin, _ = engine.step(completion_only=True)
            for sid, c_ids in fin:
                dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                out_by_sid[int(sid)] = tok.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        passed_48 = sum(
            1 for sid, qa in zip(sids, all_48_qas) if score_episodic_answer(out_by_sid[sid], qa["answer"])
        )
        rep = {
            "kind": "TINYVLLM_ONLINE_ELASTIC_RANK_GROWTH_E2E_REPORT",
            "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
            "initial_pool_rank": initial_pool_rank,
            "online_growth_steps": growth_receipts,
            "final_r32_48facts_cudagraph_pass": f"{passed_48}/48",
            "final_r32_48facts_accuracy": round(passed_48 / 48.0, 4),
        }
        Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
