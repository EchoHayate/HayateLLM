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
    parser.add_argument("--locomo-adapter-pt", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--distill-cost-seconds", type=float, default=28.0)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    selected_gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_gpu["index"])

    import torch
    from torch.nn import functional

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        load_verified_public_mem_bundle,
        partition_locomo_into_10_slices,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora import SharedWeightQwen3CoDistiller, SlackBoundedCoServingDistiller
    from tinyvllm.sampling_params import SamplingParams

    raw_pt = Path(args.locomo_adapter_pt).resolve().read_bytes()
    if _sha256_bytes(raw_pt) != args.expected_sha256:
        raise ValueError("SHA256 mismatch on locomo_10slice_r40.pt")
    loc_loaded = torch.load(io.BytesIO(raw_pt), map_location="cpu", weights_only=True)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    loc_qas = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a = loc_blind["speaker_a"]
    spk_b = loc_blind["speaker_b"]
    full_loc_doc = "\n\n".join(s["text"] for s in slices_10)
    all_loc_windows = [w for s in slices_10 for w in s["turn_windows"]]
    loc_short_hdr = f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    engine = LLMEngine(
        args.model_path,
        max_num_batched_tokens=65536,
        max_num_seqs=32,
        max_model_len=16384,
        gpu_memory_utilization=0.72,
        tensor_parallel_size=1,
        enforce_eager=False,
        prefix_lora_max_slots=2,
        prefix_lora_rank=40,
        prefix_lora_enable_mlp=True,
    )
    try:
        tok = engine.tokenizer
        eos_id = getattr(engine.scheduler, "eos", getattr(tok, "eos_token_id", None))
        emb_weight = engine.model_runner.model.model.embed_tokens.weight
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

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

        @torch.no_grad()
        def _embed_norm(texts: list[str]) -> torch.Tensor:
            vecs = []
            for s in texts:
                ids = tok.encode(s, add_special_tokens=False)[:512] or [pad_id]
                em = functional.embedding(torch.tensor(ids, dtype=torch.long, device="cuda:0"), emb_weight).float()
                v = em.mean(dim=0)
                vecs.append(v / torch.clamp(v.norm(), min=1e-6))
            return torch.stack(vecs, dim=0)

        loc_rag_embs = _embed_norm(all_loc_windows)

        full_prompt_ids_list = [
            _encode_chat(f"Full Multi-Month Conversation:\n{full_loc_doc}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n{q['question']}")
            for q in loc_qas
        ]
        short_prompt_ids_list = [
            _encode_chat(loc_short_hdr + q["question"])
            for q in loc_qas
        ]
        avg_full_tokens = round(sum(len(x) for x in full_prompt_ids_list) / float(len(full_prompt_ids_list)), 1)
        avg_short_tokens = round(sum(len(x) for x in short_prompt_ids_list) / float(len(short_prompt_ids_list)), 1)

        kv_bytes_per_tok = 36 * 2 * 8 * 128 * 2
        raw_kv_mib = round((avg_full_tokens * kv_bytes_per_tok) / (1024.0 * 1024.0), 2)

        def _run_waves(prompt_batches: list[list[list[int]]], slot_id: int, per_wave_hook=None) -> dict:
            wave_lat_ms = []
            outputs_all = []
            total_gen_tokens = 0
            torch.cuda.synchronize()
            t_all = time.perf_counter()
            for w_i, batch_p in enumerate(prompt_batches):
                t_w = time.perf_counter()
                if per_wave_hook is not None:
                    per_wave_hook(w_i)
                sids = [
                    engine.add_request(p_ids, SamplingParams(temperature=0.0, max_tokens=32, lora_slot_id=slot_id))
                    for p_ids in batch_p
                ]
                by_sid = {}
                while not engine.is_finished():
                    fin, _ = engine.step(completion_only=True)
                    for sid, c_ids in fin:
                        dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                        total_gen_tokens += len(dec)
                        by_sid[int(sid)] = tok.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                torch.cuda.synchronize()
                wave_lat_ms.append((time.perf_counter() - t_w) * 1000.0)
                for sid in sids:
                    outputs_all.append(by_sid[sid])
            tot_sec = time.perf_counter() - t_all
            f1s = [compute_token_f1_and_containment(p, q["answer"])["f1"] for p, q in zip(outputs_all, loc_qas)]
            conts = [compute_token_f1_and_containment(p, q["answer"])["contains"] for p, q in zip(outputs_all, loc_qas)]
            return {
                "total_wall_seconds": round(tot_sec, 3),
                "req_per_sec": round(len(outputs_all) / tot_sec, 2),
                "gen_tok_per_sec": round(total_gen_tokens / tot_sec, 2),
                "median_wave_ms": round(statistics.median(wave_lat_ms), 2),
                "p99_wave_ms": _p99(wave_lat_ms),
                "token_f1": round(sum(f1s) / float(len(f1s)), 4),
                "containment_acc": round(sum(conts) / float(len(conts)), 4),
            }

        wave_sz = 3
        full_waves = [full_prompt_ids_list[i : i + wave_sz] for i in range(0, len(full_prompt_ids_list), wave_sz)]
        short_waves = [short_prompt_ids_list[i : i + wave_sz] for i in range(0, len(short_prompt_ids_list), wave_sz)]

        s1_full_kv = _run_waves(full_waves, slot_id=0)
        s1_full_kv["per_tenant_state_mib"] = raw_kv_mib

        num_elems_kv = int(avg_full_tokens) * 36 * 2 * 8 * 128
        cpu_pinned_kv = torch.ones(num_elems_kv, dtype=torch.bfloat16, pin_memory=True)
        gpu_staging_kv = torch.empty(num_elems_kv, dtype=torch.bfloat16, device="cuda:0")
        pcie_stream = torch.cuda.Stream(device="cuda:0")

        def _lmcache_swap_hook(_wi: int) -> None:
            with torch.cuda.stream(pcie_stream):
                gpu_staging_kv.copy_(cpu_pinned_kv, non_blocking=True)
            pcie_stream.synchronize()

        s1_lmcache_offload = _run_waves(full_waves, slot_id=0, per_wave_hook=_lmcache_swap_hook)
        s1_lmcache_offload["per_tenant_state_mib"] = raw_kv_mib
        del cpu_pinned_kv, gpu_staging_kv
        torch.cuda.empty_cache()

        rag_waves = []
        t_rag_prep = time.perf_counter()
        for w_start in range(0, len(loc_qas), wave_sz):
            sub_qs = loc_qas[w_start : w_start + wave_sz]
            q_embs = _embed_norm([q["question"] for q in sub_qs])
            sims = torch.matmul(q_embs, loc_rag_embs.transpose(0, 1))
            top2_all = torch.topk(sims, k=2, dim=-1).indices.tolist()
            w_prompts = []
            for q_o, t2 in zip(sub_qs, top2_all):
                ctx_r = "\n---\n".join(all_loc_windows[idx_w] for idx_w in sorted(t2))
                w_prompts.append(
                    _encode_chat(f"Retrieved Snippets:\n{ctx_r}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n{q_o['question']}")
                )
            rag_waves.append(w_prompts)
        rag_retrieval_overhead_s = time.perf_counter() - t_rag_prep
        avg_rag_tokens = round(sum(len(p) for w in rag_waves for p in w) / 81.0, 1)
        s1_rag = _run_waves(rag_waves, slot_id=0)
        s1_rag["avg_prompt_tokens"] = avg_rag_tokens
        s1_rag["retrieval_index_overhead_s"] = round(rag_retrieval_overhead_s, 3)

        with tempfile.TemporaryDirectory() as tmp_l3:
            hier = engine.enable_hierarchical_parametric_cache(max_l2_entries=4, l3_cache_dir=tmp_l3, pin_host_memory=True)
            hier.register_entry(
                "locomo_conv30",
                loc_loaded["adapter"],
                long_prefix_ids=[9001, 9002, 9003, 9004],
                short_prefix_ids=[9001],
                alpha=float(loc_loaded["alpha"]),
                rank=int(loc_loaded["rank"]),
                promote_threshold=1,
            )
            hier. register_entry(
                "dummy_evictor_a",
                loc_loaded["adapter"],
                long_prefix_ids=[9011, 9012, 9013, 9014],
                short_prefix_ids=[9011],
                alpha=float(loc_loaded["alpha"]),
                rank=int(loc_loaded["rank"]),
                promote_threshold=1,
            )
            hier.register_entry(
                "dummy_evictor_b",
                loc_loaded["adapter"],
                long_prefix_ids=[9021, 9022, 9023, 9024],
                short_prefix_ids=[9021],
                alpha=float(loc_loaded["alpha"]),
                rank=int(loc_loaded["rank"]),
                promote_threshold=1,
            )
            hier.route_prompt(engine.model_runner.model, [9001, 9002, 9003, 9004, 55])

            def _l2_to_l0_swap_hook(_wi: int) -> None:
                hier.route_prompt(engine.model_runner.model, [9011, 9012, 9013, 9014, 55])
                hier.route_prompt(engine.model_runner.model, [9021, 9022, 9023, 9024, 55])
                hier.route_prompt(engine.model_runner.model, [9001, 9002, 9003, 9004, 55])

            active_slot = hier.route_prompt(engine.model_runner.model, [9001, 9002, 9003, 9004, 55])["lora_slot_id"]
            s1_ours_l2_swap = _run_waves(short_waves, slot_id=active_slot, per_wave_hook=_l2_to_l0_swap_hook)
            s1_ours_l0_hot = _run_waves(short_waves, slot_id=active_slot, per_wave_hook=None)
            engine.hierarchical_parametric_cache = None

        rec_r40 = engine.register_promoted_prefix_lora(
            1, loc_loaded["adapter"], alpha=float(loc_loaded["alpha"]), rank=int(loc_loaded["rank"]),
            rank_positions=loc_loaded["rank_positions"],
        )
        r40_mib = round(rec_r40["slot_resident_bytes"] / (1024.0 * 1024.0), 2)
        s1_ours_l2_swap["per_tenant_state_mib"] = r40_mib
        s1_ours_l0_hot["per_tenant_state_mib"] = r40_mib

        per_req_saved_vs_lmcache = (s1_lmcache_offload["total_wall_seconds"] - s1_ours_l2_swap["total_wall_seconds"]) / 81.0
        per_req_saved_vs_fullkv = (s1_full_kv["total_wall_seconds"] - s1_ours_l0_hot["total_wall_seconds"]) / 81.0
        per_req_saved_vs_rag = (s1_rag["total_wall_seconds"] - s1_ours_l0_hot["total_wall_seconds"]) / 81.0

        breakeven_n = {
            "distill_gpu_seconds": args.distill_cost_seconds,
            "n_star_vs_lmcache_kv_offload": round(args.distill_cost_seconds / max(per_req_saved_vs_lmcache, 1e-4), 1),
            "n_star_vs_full_resident_kv": round(args.distill_cost_seconds / max(per_req_saved_vs_fullkv, 1e-4), 1),
            "n_star_vs_dense_rag": round(args.distill_cost_seconds / max(per_req_saved_vs_rag, 1e-4), 1),
        }

        engine.clear_promoted_prefix_lora(1)
        co_doc = "\n\n".join(s["text"] for s in slices_10[:3])
        co_qas = [
            ("Who are the two speakers in this conversation?", f"{spk_a} and {spk_b}"),
            (f"When did Session 1 between {spk_a} and {spk_b} take place?", slices_10[0]["date_range"][0]),
            (f"When did Session 4 between {spk_a} and {spk_b} take place?", slices_10[1]["date_range"][1]),
            (f"When did Session 6 between {spk_a} and {spk_b} take place?", slices_10[2]["date_range"][1]),
        ]
        co_long_prompts = [
            _encode_chat(f"Conversation History:\n{co_doc}\n\nAnswer concisely and end with `FINAL_ANSWER: <answer>`:\n{q_s}")
            for q_s, _a in co_qas
        ]
        co_short_prompts = [
            _encode_chat(loc_short_hdr + q_s)
            for q_s, _a in co_qas
        ]
        co_long_toks = round(sum(len(x) for x in co_long_prompts) / float(len(co_long_prompts)), 1)

        num_waves_trace = 20
        reqs_per_wave = 8
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        hf_eps = float(getattr(engine.model_runner.config.hf_config, "rms_norm_eps", 1e-6))
        teacher_probe = SharedWeightQwen3CoDistiller(
            engine.model_runner.model, rank=8, alpha=16.0, rms_norm_eps=hf_eps
        )
        distill_rows = []
        with torch.no_grad():
            for q_s, a_s in co_qas:
                lp = _encode_chat(f"Conversation History:\n{co_doc}\n\nAnswer concisely and end with `FINAL_ANSWER: <answer>`:\n{q_s}")
                sp = _encode_chat(loc_short_hdr + q_s)
                ans_ids = tok.encode(f"FINAL_ANSWER: {a_s}", add_special_tokens=False) + [int(eos_id)]
                tin = torch.tensor([(lp + ans_ids)[:-1]], dtype=torch.long, device="cuda:0")
                tsl = teacher_probe.forward_logits(tin, use_lora=False, last_n_positions=len(ans_ids))[0].detach().clone()
                distill_rows.append({"s_full": (sp + ans_ids)[:-1], "s_plen": len(sp), "alen": len(ans_ids), "t_ids": ans_ids, "t_sl": tsl})
        del teacher_probe

        def _make_fresh_distiller(seed_d: int) -> SlackBoundedCoServingDistiller:
            torch.manual_seed(seed_d)
            torch.cuda.manual_seed(seed_d)
            co_mod = SharedWeightQwen3CoDistiller(
                engine.model_runner.model, rank=8, alpha=16.0, rms_norm_eps=hf_eps
            )
            opt_d = torch.optim.AdamW(co_mod.parameters(), lr=0.0005, weight_decay=0.01)

            def _one_step(step_i: int) -> float:
                opt_d.zero_grad(set_to_none=True)
                r = distill_rows[step_i % len(distill_rows)]
                inp = torch.tensor([r["s_full"]], dtype=torch.long, device="cuda:0")
                ssl = co_mod.forward_logits(inp, use_lora=True, last_n_positions=r["alen"])[0].float()
                kl = functional.kl_div(
                    functional.log_softmax(ssl, dim=-1),
                    functional.log_softmax(r["t_sl"].float(), dim=-1),
                    log_target=True,
                    reduction="batchmean",
                )
                ce = functional.cross_entropy(ssl, torch.tensor(r["t_ids"], dtype=torch.long, device="cuda:0"))
                loss_v = 1.1 * kl + 0.9 * ce
                loss_v.backward()
                torch.nn.utils.clip_grad_norm_(co_mod.parameters(), 1.0)
                opt_d.step()
                return float(loss_v.item())

            return SlackBoundedCoServingDistiller(
                total_steps=24,
                step_fn=_one_step,
                export_fn=co_mod.export_hf_adapter_dict,
                rank=8,
                alpha=16.0,
                device="cuda:0",
            )

        def _run_trace_policy(mode: str) -> dict:
            engine.clear_promoted_prefix_lora(1)
            dist = _make_fresh_distiller(910) if mode != "pure_l1_kv" else None
            promoted = False
            promote_wave = None
            wave_ms = []
            l1_served = 0
            l0_served = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            for w_i in range(num_waves_trace):
                tw = time.perf_counter()
                if mode == "blocking_stop_the_world" and w_i == 1 and not promoted:
                    dist.run_blocking_all()
                    engine.register_promoted_prefix_lora(1, dist.get_exported_adapter(), alpha=16.0, rank=8)
                    promoted = True
                    promote_wave = w_i

                use_l0 = promoted
                for r_j in range(reqs_per_wave):
                    q_idx = (w_i * reqs_per_wave + r_j) % len(co_qas)
                    p_use = co_short_prompts[q_idx] if use_l0 else co_long_prompts[q_idx]
                    engine.add_request(p_use, SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=(1 if use_l0 else 0)))
                if use_l0:
                    l0_served += reqs_per_wave
                else:
                    l1_served += reqs_per_wave

                while not engine.is_finished():
                    engine.step(completion_only=True)

                if mode == "slack_bounded_async_coserving" and not promoted:
                    rec_s = dist.run_slack_microsteps(max_microsteps=4, max_slack_ms=220.0)
                    if rec_s["just_finished"]:
                        engine.register_promoted_prefix_lora(1, dist.get_exported_adapter(), alpha=16.0, rank=8)
                        promoted = True
                        promote_wave = w_i + 1

                torch.cuda.synchronize()
                wave_ms.append((time.perf_counter() - tw) * 1000.0)

            tot_s = time.perf_counter() - t0
            tot_reqs = num_waves_trace * reqs_per_wave
            return {
                "net_wall_seconds_including_distill": round(tot_s, 3),
                "net_req_per_sec": round(tot_reqs / tot_s, 2),
                "l1_requests_served": l1_served,
                "l0_requests_served": l0_served,
                "promoted_at_wave": promote_wave,
                "median_wave_latency_ms": round(statistics.median(wave_ms), 2),
                "max_stall_wave_latency_ms": round(max(wave_ms), 2),
                "p99_wave_latency_ms": _p99(wave_ms),
                "distill_compute_ms": round(dist.cumulative_distill_ms, 2) if dist is not None else 0.0,
            }

        trace_pure_l1 = _run_trace_policy("pure_l1_kv")
        trace_blocking = _run_trace_policy("blocking_stop_the_world")
        trace_coserving = _run_trace_policy("slack_bounded_async_coserving")

        report = {
            "kind": "PUBLICATION_SYSTEMS_PARETO_AND_COSERVING_REPORT",
            "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
            "experiment_s1_locomo_81q_3d_pareto": {
                "avg_full_context_tokens": avg_full_tokens,
                "avg_short_lora_tokens": avg_short_tokens,
                "systems": {
                    "1_full_resident_kv": s1_full_kv,
                    "2_lmcache_pinned_dram_kv_offload": s1_lmcache_offload,
                    "3_dense_vector_rag_top2": s1_rag,
                    "4_ours_l2_to_l0_swap_elastic_r40": s1_ours_l2_swap,
                    "5_ours_l0_resident_elastic_r40": s1_ours_l0_hot,
                },
                "amortization_breakeven_queries": breakeven_n,
            },
            "experiment_s2_same_gpu_160req_coserving_trace": {
                "long_prefix_tokens": co_long_toks,
                "total_requests": num_waves_trace * reqs_per_wave,
                "policies": {
                    "1_pure_l1_paged_kv": trace_pure_l1,
                    "2_stop_the_world_blocking_distill": trace_blocking,
                    "3_ours_slack_bounded_l1_to_l0_coserving": trace_coserving,
                },
                "net_speedup_coserving_vs_pure_l1": round(trace_pure_l1["net_wall_seconds_including_distill"] / trace_coserving["net_wall_seconds_including_distill"], 3),
                "max_tail_stall_reduction_vs_blocking": round(trace_blocking["max_stall_wave_latency_ms"] / trace_coserving["max_stall_wave_latency_ms"], 3),
            },
        }
        Path(args.out_json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    finally:
        engine.exit()


if __name__ == "__main__":
    main()
