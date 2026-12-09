from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    t0 = time.monotonic()
    engine = LLMEngine(
        args.model_path,
        max_num_batched_tokens=16384,
        max_num_seqs=16,
        max_model_len=4096,
        gpu_memory_utilization=0.65,
        tensor_parallel_size=1,
        enforce_eager=False,
        prefix_lora_max_slots=2,
        prefix_lora_rank=16,
        prefix_lora_enable_mlp=True,
        prefix_lora_enable_full_kv_mlp=True,
    )
    try:
        tok = engine.tokenizer
        eos_id = getattr(engine.scheduler, "eos", getattr(tok, "eos_token_id", None))

        torch.manual_seed(2026)
        ad_3mod: dict[str, torch.Tensor] = {}
        ad_7mod: dict[str, torch.Tensor] = {}
        for l_i in range(36):
            for name, in_d, out_d, in_3 in [
                ("self_attn.q_proj", 4096, 4096, True),
                ("self_attn.k_proj", 4096, 1024, False),
                ("self_attn.v_proj", 4096, 1024, True),
                ("self_attn.o_proj", 4096, 4096, False),
                ("mlp.gate_proj", 4096, 12288, False),
                ("mlp.up_proj", 4096, 12288, False),
                ("mlp.down_proj", 12288, 4096, True),
            ]:
                a7 = torch.randn(16, in_d, dtype=torch.float32) * 0.012
                b7 = torch.randn(out_d, 16, dtype=torch.float32) * 0.012
                ad_7mod[f"model.layers.{l_i}.{name}.adapter_a"] = a7
                ad_7mod[f"model.layers.{l_i}.{name}.adapter_b"] = b7
                if in_3:
                    ad_3mod[f"model.layers.{l_i}.{name}.adapter_a"] = torch.randn(16, in_d, dtype=torch.float32) * 0.012
                    ad_3mod[f"model.layers.{l_i}.{name}.adapter_b"] = torch.randn(out_d, 16, dtype=torch.float32) * 0.012

        rec_s1 = engine.register_promoted_prefix_lora(1, ad_3mod, alpha=32.0, rank=16)
        rec_s2 = engine.register_promoted_prefix_lora(2, ad_7mod, alpha=32.0, rank=16)

        def _enc(q_txt: str) -> list[int]:
            pids = tok.apply_chat_template(
                [{"role": "user", "content": q_txt}],
                tokenize=True,
                truncation=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if hasattr(pids, "get") and "input_ids" in pids:
                pids = pids["input_ids"]
            return [int(x) for x in pids]

        reqs = [
            (_enc("Compute 19 * 21 concisely."), 0),
            (_enc("Recall the episodic session fact concisely."), 1),
            (_enc("Evaluate enterprise legal compliance rule precedence concisely."), 2),
            (_enc("What is binary search time complexity?"), 0),
            (_enc("Summarize contract cap matrix rules concisely."), 2),
        ]

        solo_outs = []
        for p_ids, sl_i in reqs:
            sid = engine.add_request(p_ids, SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=sl_i))
            got = ""
            while not engine.is_finished():
                fin, _ = engine.step(completion_only=True)
                for f_id, c_ids in fin:
                    if int(f_id) == int(sid):
                        dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                        got = tok.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            solo_outs.append(got)

        mixed_sids = [
            engine.add_request(p_ids, SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=sl_i))
            for p_ids, sl_i in reqs
        ]
        by_sid = {}
        while not engine.is_finished():
            fin, _ = engine.step(completion_only=True)
            for f_id, c_ids in fin:
                dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                by_sid[int(f_id)] = tok.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        mixed_outs = [by_sid[int(s)] for s in mixed_sids]

        exact_matches = sum(1 for a, b in zip(solo_outs, mixed_outs) if a == b)
        p_test = _enc("Evaluate enterprise legal compliance rule precedence concisely.")
        s0_sid = engine.add_request(p_test, SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=0))
        s0_txt = ""
        while not engine.is_finished():
            fin, _ = engine.step(completion_only=True)
            for f_id, c_ids in fin:
                if int(f_id) == int(s0_sid):
                    dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                    s0_txt = tok.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        rep = {
            "kind": "HAYATELLM_FULL_7MODULE_HETEROGENEOUS_CUDAGRAPH_E2E_REPORT",
            "gpu_name": gpu["name"],
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "slot1_3mod_resident_mib": round(rec_s1["slot_resident_bytes"] / (1024.0 * 1024.0), 2),
            "slot2_7mod_resident_mib": round(rec_s2["slot_resident_bytes"] / (1024.0 * 1024.0), 2),
            "mixed_vs_solo_cudagraph_exact_matches": f"{exact_matches}/{len(reqs)}",
            "all_exact_parity": exact_matches == len(reqs),
            "slot2_7mod_distinct_from_base_slot0": mixed_outs[2] != s0_txt,
        }
        Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
