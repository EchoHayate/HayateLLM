from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def _select_first_idle_a100() -> dict:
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
    raise RuntimeError("No idle A100 GPU available")


def _p99(vals: list[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(0.99 * (len(s) - 1)))))
    return round(s[idx], 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    gpu = _select_first_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    import torch
    from torch.nn import functional
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        load_verified_public_mem_bundle,
        partition_locomo_into_10_slices,
    )
    from tinyvllm.engine.block_manager import BlockManager
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora import SharedWeightQwen3CoDistiller, SlackBoundedCoServingDistiller
    from tinyvllm.sampling_params import SamplingParams

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a = loc_blind["speaker_a"]
    spk_b = loc_blind["speaker_b"]

    bounded_kv_blocks = 48
    engine = LLMEngine(
        args.model_path,
        max_num_batched_tokens=32768,
        max_num_seqs=16,
        max_model_len=8192,
        gpu_memory_utilization=0.68,
        num_kvcache_blocks=bounded_kv_blocks,
        tensor_parallel_size=1,
        enforce_eager=False,
        prefix_lora_max_slots=2,
        prefix_lora_rank=8,
        prefix_lora_enable_mlp=True,
    )
    try:
        tok = engine.tokenizer
        eos_id = getattr(engine.scheduler, "eos", getattr(tok, "eos_token_id", None))
        hf_eps = float(getattr(engine.model_runner.config.hf_config, "rms_norm_eps", 1e-6))

        def _encode_chat(user_txt: str) -> list[int]:
            pids = tok.apply_chat_template(
                [{"role": "user", "content": user_txt}],
                tokenize=True,
                truncation=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if hasattr(pids, "get") and "input_ids" in pids:
                pids = pids["input_ids"]
            return [int(x) for x in pids]

        tenants = []
        for t_id, sub_s in [(0, slices_10[0:3]), (1, slices_10[2:5]), (2, slices_10[4:7]), (3, slices_10[6:9])]:
            doc = f"[Tenant-{t_id} Memory Partition]\n" + "\n\n".join(s["text"] for s in sub_s)
            short_h = f"[Tenant-{t_id}] Answer concisely from conversation memory between {spk_a} and {spk_b} and end with `FINAL_ANSWER: <answer>`:\n"
            qs_only = [
                "Who are the two speakers in this conversation?",
                "When did the first session in this segment take place?",
                "When did the middle session in this segment end?",
                "When did the latest session in this segment end?",
            ]
            tenants.append({
                "tenant_id": t_id,
                "long_prompts": [_encode_chat(f"{doc}\n\nAnswer concisely and end with `FINAL_ANSWER: <answer>`:\n{qs}") for qs in qs_only],
                "short_prompts": [_encode_chat(short_h + qs) for qs in qs_only],
            })

        def _reset_engine_state() -> None:
            engine.clear_promoted_prefix_lora(1)
            engine.clear_promoted_prefix_lora(2)
            cfg_e = engine.model_runner.config
            engine.scheduler.block_manager = BlockManager(cfg_e.num_kvcache_blocks, cfg_e.kvcache_block_size)
            gc.collect()
            torch.cuda.empty_cache()

        def _run_honest_trace(num_waves: int, mode: str) -> dict:
            _reset_engine_state()
            reqs_per_wave = 4

            observed_fg_completions: dict[int, list[list[int]]] = {0: [], 1: []}
            online_distillers: dict[int, SlackBoundedCoServingDistiller] = {}
            teacher_fwd_ms_total = 0.0
            promoted_slot: dict[int, int] = {}
            promoted_at_wave: dict[str, int] = {}
            wave_ms: list[float] = []
            l1_reqs = 0
            l0_reqs = 0

            def _build_online_distiller_inside_timer(t_id: int) -> SlackBoundedCoServingDistiller:
                nonlocal teacher_fwd_ms_total
                t_tf0 = time.perf_counter()
                torch.manual_seed(700 + t_id)
                co_mod = SharedWeightQwen3CoDistiller(engine.model_runner.model, rank=8, alpha=16.0, rms_norm_eps=hf_eps)
                opt_d = torch.optim.AdamW(co_mod.parameters(), lr=5e-4, weight_decay=0.01)
                online_rows = []
                with torch.no_grad():
                    for r_j in range(4):
                        lp = tenants[t_id]["long_prompts"][r_j]
                        sp = tenants[t_id]["short_prompts"][r_j]
                        fg_cids = observed_fg_completions[t_id][r_j]
                        a_ids = (fg_cids[:32] if fg_cids else [int(eos_id)])
                        if a_ids[-1] != int(eos_id):
                            a_ids = a_ids + [int(eos_id)]
                        tin = torch.tensor([(lp + a_ids)[:-1]], dtype=torch.long, device="cuda:0")
                        tsl = co_mod.forward_logits(tin, use_lora=False, last_n_positions=len(a_ids))[0].detach().clone()
                        online_rows.append({"s_full": (sp + a_ids)[:-1], "alen": len(a_ids), "t_ids": a_ids, "t_sl": tsl})
                torch.cuda.synchronize()
                teacher_fwd_ms_total += (time.perf_counter() - t_tf0) * 1000.0

                def _step_fn(si: int) -> float:
                    opt_d.zero_grad(set_to_none=True)
                    r = online_rows[si % len(online_rows)]
                    inp = torch.tensor([r["s_full"]], dtype=torch.long, device="cuda:0")
                    ssl = co_mod.forward_logits(inp, use_lora=True, last_n_positions=r["alen"])[0].float()
                    kl = functional.kl_div(
                        functional.log_softmax(ssl, dim=-1),
                        functional.log_softmax(r["t_sl"].float(), dim=-1),
                        log_target=True,
                        reduction="batchmean",
                    )
                    ce = functional.cross_entropy(ssl, torch.tensor(r["t_ids"], dtype=torch.long, device="cuda:0"))
                    lv = 1.1 * kl + 0.9 * ce
                    lv.backward()
                    torch.nn.utils.clip_grad_norm_(co_mod.parameters(), 1.0)
                    opt_d.step()
                    return float(lv.item())

                return SlackBoundedCoServingDistiller(
                    total_steps=16,
                    step_fn=_step_fn,
                    export_fn=co_mod.export_hf_adapter_dict,
                    rank=8,
                    alpha=16.0,
                    device="cuda:0",
                )

            torch.cuda.synchronize()
            t0 = time.perf_counter()

            for w_i in range(num_waves):
                tw = time.perf_counter()
                t_id = w_i % 4
                t_obj = tenants[t_id]

                if mode == "blocking_stop_the_world" and t_id in (0, 1) and w_i >= 4 and t_id not in promoted_slot:
                    if t_id not in online_distillers:
                        online_distillers[t_id] = _build_online_distiller_inside_timer(t_id)
                    online_distillers[t_id].run_blocking_all()
                    slot_assign = t_id + 1
                    engine.register_promoted_prefix_lora(
                        slot_assign, online_distillers[t_id].get_exported_adapter(), alpha=16.0, rank=8
                    )
                    promoted_slot[t_id] = slot_assign
                    promoted_at_wave[f"tenant_{t_id}"] = w_i

                slot_use = promoted_slot.get(t_id, 0)
                use_l0 = slot_use > 0
                sids_wave = []
                for r_j in range(reqs_per_wave):
                    p_ids = t_obj["short_prompts"][r_j] if use_l0 else t_obj["long_prompts"][r_j]
                    sids_wave.append(
                        engine.add_request(p_ids, SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=slot_use))
                    )
                if use_l0:
                    l0_reqs += reqs_per_wave
                else:
                    l1_reqs += reqs_per_wave

                comp_by_sid: dict[int, list[int]] = {}
                while not engine.is_finished():
                    fin, _ = engine.step(completion_only=True)
                    for f_sid, c_ids in fin:
                        comp_by_sid[int(f_sid)] = list(c_ids)

                if t_id in (0, 1) and not observed_fg_completions[t_id]:
                    observed_fg_completions[t_id] = [comp_by_sid[int(s)] for s in sids_wave]

                if mode == "slack_bounded_async_coserving":
                    for cand_t in (0, 1):
                        if cand_t not in promoted_slot and observed_fg_completions[cand_t]:
                            if cand_t not in online_distillers:
                                online_distillers[cand_t] = _build_online_distiller_inside_timer(cand_t)
                            else:
                                rec_s = online_distillers[cand_t].run_slack_microsteps(max_microsteps=4, max_slack_ms=180.0)
                                if rec_s["just_finished"]:
                                    slot_assign = cand_t + 1
                                    engine.register_promoted_prefix_lora(
                                        slot_assign, online_distillers[cand_t].get_exported_adapter(), alpha=16.0, rank=8
                                    )
                                    promoted_slot[cand_t] = slot_assign
                                    promoted_at_wave[f"tenant_{cand_t}"] = w_i + 1
                            break

                torch.cuda.synchronize()
                wave_ms.append((time.perf_counter() - tw) * 1000.0)

            tot_s = time.perf_counter() - t0
            tot_reqs = num_waves * reqs_per_wave
            bwd_ms = sum(d.cumulative_distill_ms for d in online_distillers.values())
            return {
                "total_requests": tot_reqs,
                "net_wall_seconds_all_inclusive": round(tot_s, 3),
                "net_req_per_sec": round(tot_reqs / tot_s, 2),
                "online_teacher_forward_ms_inside_timer": round(teacher_fwd_ms_total, 2),
                "online_student_backward_ms_inside_timer": round(bwd_ms, 2),
                "total_distill_ms_inside_timer": round(teacher_fwd_ms_total + bwd_ms, 2),
                "max_stall_wave_ms": round(max(wave_ms), 2),
                "p99_wave_ms": _p99(wave_ms),
                "median_wave_ms": round(statistics.median(wave_ms), 2),
                "l1_requests_served": l1_reqs,
                "l0_requests_served": l0_reqs,
                "promoted_at_wave": promoted_at_wave,
            }

        results = {}
        for n_waves, label in ((40, "trace_160_requests"), (60, "trace_240_requests")):
            p_l1 = _run_honest_trace(n_waves, "pure_l1")
            p_blk = _run_honest_trace(n_waves, "blocking_stop_the_world")
            p_co = _run_honest_trace(n_waves, "slack_bounded_async_coserving")
            results[label] = {
                "1_pure_l1_bounded_kv": p_l1,
                "2_blocking_stop_the_world": p_blk,
                "3_slack_bounded_coserving": p_co,
                "all_inclusive_net_speedup_coserving_vs_pure_l1": round(
                    p_l1["net_wall_seconds_all_inclusive"] / p_co["net_wall_seconds_all_inclusive"], 3
                ),
                "max_stall_reduction_vs_blocking": round(
                    p_blk["max_stall_wave_ms"] / p_co["max_stall_wave_ms"], 3
                ),
            }

        rep = {
            "kind": "HONEST_ALL_INCLUSIVE_ONLINE_TEACHER_AND_STUDENT_COSERVING_REPORT",
            "gpu_name": gpu["name"],
            "precomputed_teacher_logits_before_timer": False,
            "bounded_kvcache_blocks": bounded_kv_blocks,
            "traces": results,
        }
        Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
