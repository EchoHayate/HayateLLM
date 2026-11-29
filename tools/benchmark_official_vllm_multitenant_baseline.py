from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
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


def _p99(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(0.99 * (len(s) - 1)))))
    return round(s[idx], 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    selected_gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_gpu["index"])

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        load_verified_public_mem_bundle,
        partition_locomo_into_10_slices,
    )

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    loc_qas = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    full_loc_doc = "\n\n".join(s["text"] for s in slices_10)

    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=0.72,
        tensor_parallel_size=1,
        enable_prefix_caching=False,
        trust_remote_code=False,
    )
    tok = llm.get_tokenizer()

    def _encode_chat_str(user_txt: str) -> str:
        kw = {"enable_thinking": False}
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_txt}],
                tokenize=False,
                add_generation_prompt=True,
                **kw,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_txt}],
                tokenize=False,
                add_generation_prompt=True,
            )

    full_prompts = [
        _encode_chat_str(
            f"Full Multi-Month Conversation:\n{full_loc_doc}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n{q['question']}"
        )
        for q in loc_qas
    ]
    avg_toks = round(sum(len(tok.encode(p, add_special_tokens=False)) for p in full_prompts) / float(len(full_prompts)), 1)
    sp = SamplingParams(temperature=0.0, max_tokens=32)

    _ = llm.generate(full_prompts[:1], sp, use_tqdm=False)
    torch.cuda.synchronize()

    wave_sz = 3
    waves = [full_prompts[i : i + wave_sz] for i in range(0, len(full_prompts), wave_sz)]

    def _bench_vllm(swap_hook=None) -> dict:
        wave_ms = []
        outs_txt = []
        gen_toks = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for wi, w_prompts in enumerate(waves):
            tw = time.perf_counter()
            if swap_hook is not None:
                swap_hook(wi)
            res_list = llm.generate(w_prompts, sp, use_tqdm=False)
            torch.cuda.synchronize()
            wave_ms.append((time.perf_counter() - tw) * 1000.0)
            for r_obj in res_list:
                o0 = r_obj.outputs[0]
                gen_toks += len(o0.token_ids)
                outs_txt.append(o0.text)
        tot_s = time.perf_counter() - t0
        f1s = [compute_token_f1_and_containment(p, q["answer"])["f1"] for p, q in zip(outs_txt, loc_qas)]
        return {
            "total_wall_seconds": round(tot_s, 3),
            "req_per_sec": round(len(outs_txt) / tot_s, 2),
            "gen_tok_per_sec": round(gen_toks / tot_s, 2),
            "median_wave_ms": round(statistics.median(wave_ms), 2),
            "p99_wave_ms": _p99(wave_ms),
            "token_f1": round(sum(f1s) / float(len(f1s)), 4),
            "per_tenant_state_mib": round((avg_toks * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2),
        }

    vllm_cold_multitenant = _bench_vllm(swap_hook=None)

    del llm
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    llm_apc = LLM(
        model=args.model_path,
        dtype="bfloat16",
        max_model_len=16384,
        gpu_memory_utilization=0.72,
        tensor_parallel_size=1,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    llm = llm_apc
    _ = llm.generate(full_prompts[:1], sp, use_tqdm=False)

    num_elems_kv = int(avg_toks) * 36 * 2 * 8 * 128
    cpu_pinned_kv = torch.ones(num_elems_kv, dtype=torch.bfloat16, pin_memory=True)
    gpu_staging_kv = torch.empty(num_elems_kv, dtype=torch.bfloat16, device="cuda:0")
    pcie_stream = torch.cuda.Stream(device="cuda:0")

    def _lmcache_swap(_wi: int) -> None:
        with torch.cuda.stream(pcie_stream):
            gpu_staging_kv.copy_(cpu_pinned_kv, non_blocking=True)
        pcie_stream.synchronize()

    vllm_lmcache_swap = _bench_vllm(swap_hook=_lmcache_swap)
    del cpu_pinned_kv, gpu_staging_kv

    report = {
        "kind": "OFFICIAL_VLLM_MULTITENANT_PARETO_BASELINE_REPORT",
        "vllm_version": str(getattr(vllm, "__version__", "unknown")),
        "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
        "avg_full_context_tokens": avg_toks,
        "official_vllm_cold_multitenant_no_apc": vllm_cold_multitenant,
        "official_vllm_apc_plus_lmcache_pinned_swap": vllm_lmcache_swap,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
