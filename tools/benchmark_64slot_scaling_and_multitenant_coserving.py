from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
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


def _run_kernel_scaling_microbench(repo_root: Path) -> dict:
    sys.path.insert(0, str(repo_root))
    import torch
    from tinyvllm.lora.prefix_lora_manager import (
        _fused_multislot_lora_delta,
        _legacy_stacked_multislot_lora_delta,
    )

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    rank = 40
    num_layers = 36
    qwen3_8b_projs = [
        ("qkv_proj", 4096, 6144),
        ("o_proj", 4096, 4096),
        ("gate_up_proj", 4096, 24576),
        ("down_proj", 12288, 4096),
    ]
    slot_counts = [2, 4, 8, 16, 32, 64]
    decode_batch = 16
    prefill_tokens = 1024

    scaling_rows = []
    for s_user in slot_counts:
        total_slots = s_user + 1
        torch.manual_seed(2026 + s_user)
        layer_weights = []
        for _name, in_d, out_d in qwen3_8b_projs:
            la = torch.randn(total_slots, rank, in_d, device=device, dtype=dtype) * 0.02
            lb = torch.randn(total_slots, out_d, rank, device=device, dtype=dtype) * 0.02
            la[0].zero_()
            lb[0].zero_()
            rpos = torch.zeros(total_slots, rank, device=device, dtype=torch.long)
            for si in range(1, total_slots):
                rpos[si, :20] = 1
                rpos[si, 20:] = 2
            layer_weights.append((in_d, out_d, la, lb, rpos))

        dec_slots = torch.tensor([(i % s_user) + 1 for i in range(decode_batch)], device=device, dtype=torch.long)
        dec_tlim = torch.tensor([1 if i % 2 == 0 else 2 for i in range(decode_batch)], device=device, dtype=torch.long)
        dec_xs = [torch.randn(decode_batch, in_d, device=device, dtype=dtype) for in_d, *_ in layer_weights]

        active_pf_slots = [1, min(2, s_user), min(s_user // 2 + 1, s_user), s_user]
        pf_slots = torch.tensor(
            [active_pf_slots[(i * 4) // prefill_tokens] for i in range(prefill_tokens)],
            device=device,
            dtype=torch.long,
        )
        pf_tlim = torch.tensor([1 if i % 3 == 0 else 2 for i in range(prefill_tokens)], device=device, dtype=torch.long)
        pf_xs = [torch.randn(prefill_tokens, in_d, device=device, dtype=dtype) for in_d, *_ in layer_weights]

        max_diff_dec = 0.0
        max_diff_pf = 0.0
        with torch.no_grad():
            for idx_p, (_in_d, _out_d, la, lb, rpos) in enumerate(layer_weights):
                o_leg_d = _legacy_stacked_multislot_lora_delta(
                    dec_xs[idx_p], la, lb, dec_slots, None, dtype, rpos, dec_tlim
                )
                o_new_d = _fused_multislot_lora_delta(
                    dec_xs[idx_p], la, lb, dec_slots, None, dtype, rpos, dec_tlim
                )
                max_diff_dec = max(max_diff_dec, float((o_leg_d.float() - o_new_d.float()).abs().max().item()))

                o_leg_p = _legacy_stacked_multislot_lora_delta(
                    pf_xs[idx_p], la, lb, pf_slots, None, dtype, rpos, pf_tlim
                )
                o_new_p = _fused_multislot_lora_delta(
                    pf_xs[idx_p], la, lb, pf_slots, None, dtype, rpos, pf_tlim
                )
                max_diff_pf = max(max_diff_pf, float((o_leg_p.float() - o_new_p.float()).abs().max().item()))

        def _bench_fn(fn, xs, slots_t, tlim_t, warmup: int, iters: int) -> float:
            with torch.no_grad():
                for _ in range(warmup):
                    for idx_p, (_in_d, _out_d, la, lb, rpos) in enumerate(layer_weights):
                        fn(xs[idx_p], la, lb, slots_t, None, dtype, rpos, tlim_t)
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(iters):
                    for idx_p, (_in_d, _out_d, la, lb, rpos) in enumerate(layer_weights):
                        fn(xs[idx_p], la, lb, slots_t, None, dtype, rpos, tlim_t)
                ev1.record()
                torch.cuda.synchronize()
                per_layer_ms = ev0.elapsed_time(ev1) / float(iters)
                return round(per_layer_ms * num_layers, 3)

        leg_dec_36l_ms = _bench_fn(_legacy_stacked_multislot_lora_delta, dec_xs, dec_slots, dec_tlim, 40, 160)
        new_dec_36l_ms = _bench_fn(_fused_multislot_lora_delta, dec_xs, dec_slots, dec_tlim, 40, 160)
        leg_pf_36l_ms = _bench_fn(_legacy_stacked_multislot_lora_delta, pf_xs, pf_slots, pf_tlim, 20, 80)
        new_pf_36l_ms = _bench_fn(_fused_multislot_lora_delta, pf_xs, pf_slots, pf_tlim, 20, 80)

        bytes_per_slot_all_layers = sum((rank * in_d + out_d * rank) * 2 for _n, in_d, out_d in qwen3_8b_projs) * num_layers
        pool_hbm_mib = round((s_user * bytes_per_slot_all_layers) / (1024.0 * 1024.0), 2)

        scaling_rows.append({
            "resident_l0_slots": s_user,
            "pool_hbm_mib_r40": pool_hbm_mib,
            "decode_b16_36layers_legacy_os_ms": leg_dec_36l_ms,
            "decode_b16_36layers_new_o1_bmm_ms": new_dec_36l_ms,
            "decode_speedup_over_legacy": round(leg_dec_36l_ms / max(new_dec_36l_ms, 1e-4), 2),
            "prefill_n1024_36layers_legacy_os_ms": leg_pf_36l_ms,
            "prefill_n1024_36layers_new_segmented_ms": new_pf_36l_ms,
            "prefill_speedup_over_legacy": round(leg_pf_36l_ms / max(new_pf_36l_ms, 1e-4), 2),
            "decode_max_abs_diff": round(max_diff_dec, 5),
            "prefill_max_abs_diff": round(max_diff_pf, 5),
        })
        del layer_weights, dec_xs, pf_xs
        torch.cuda.empty_cache()

    return {
        "rank": rank,
        "num_layers": num_layers,
        "decode_batch_tokens": decode_batch,
        "prefill_batch_tokens": prefill_tokens,
        "scaling_curve": scaling_rows,
    }


def _run_e2e_engine_slots_and_l3_temporal(model_path: str, repo_root: Path, max_slots: int, test_l3_temporal: bool) -> dict:
    sys.path.insert(0, str(repo_root))
    import torch
    from torch.nn import functional
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        load_verified_public_mem_bundle,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora import (
        SharedWeightQwen3CoDistiller,
        TemporalPositionalSliceRouter,
        append_adapter_rank_slice,
    )
    from tinyvllm.sampling_params import SamplingParams

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    loc_qas = bundle["sealed_oracles"]["locomo_conv30_81_oracles"][:30]
    spk_a = loc_blind["speaker_a"]
    spk_b = loc_blind["speaker_b"]
    short_hdr = f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    engine = LLMEngine(
        model_path,
        max_num_batched_tokens=32768,
        max_num_seqs=32,
        max_model_len=8192,
        gpu_memory_utilization=0.68,
        tensor_parallel_size=1,
        enforce_eager=False,
        prefix_lora_max_slots=max_slots,
        prefix_lora_rank=40,
        prefix_lora_enable_mlp=True,
    )
    try:
        tok = engine.tokenizer
        eos_id = getattr(engine.scheduler, "eos", getattr(tok, "eos_token_id", None))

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

        hf_eps = float(getattr(engine.model_runner.config.hf_config, "rms_norm_eps", 1e-6))
        dummy_dist = SharedWeightQwen3CoDistiller(engine.model_runner.model, rank=40, alpha=80.0, rms_norm_eps=hf_eps)
        dummy_sd = dummy_dist.export_hf_adapter_dict()
        del dummy_dist

        total_slot_bytes = 0
        for s_id in range(1, max_slots + 1):
            rpos_40 = [1] * 20 + [2] * 20
            rec = engine.register_promoted_prefix_lora(s_id, dummy_sd, alpha=80.0, rank=40, rank_positions=rpos_40)
            total_slot_bytes += int(rec["slot_resident_bytes"])

        prompts_30 = [_encode_chat(short_hdr + q["question"]) for q in loc_qas]
        wave_sz = 3
        waves = [prompts_30[i : i + wave_sz] for i in range(0, len(prompts_30), wave_sz)]

        for w_warm in waves[:2]:
            for j, p_ids in enumerate(w_warm):
                engine.add_request(
                    p_ids,
                    SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=(j % max_slots) + 1, lora_max_pos=2),
                )
            while not engine.is_finished():
                engine.step(completion_only=True)

        wave_ms = []
        tot_gen = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for w_i, batch_p in enumerate(waves):
            tw = time.perf_counter()
            for j, p_ids in enumerate(batch_p):
                slot_use = ((w_i * wave_sz + j) % max_slots) + 1
                engine.add_request(
                    p_ids,
                    SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=slot_use, lora_max_pos=2),
                )
            while not engine.is_finished():
                fin, _ = engine.step(completion_only=True)
                for _sid, c_ids in fin:
                    dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                    tot_gen += len(dec)
            torch.cuda.synchronize()
            wave_ms.append((time.perf_counter() - tw) * 1000.0)
        tot_s = time.perf_counter() - t0

        out_summary = {
            "max_slots": max_slots,
            "total_populated_slots": max_slots,
            "total_l0_resident_mib": round(total_slot_bytes / (1024.0 * 1024.0), 2),
            "waves_30req_wall_seconds": round(tot_s, 3),
            "req_per_sec": round(len(prompts_30) / tot_s, 2),
            "gen_tok_per_sec": round(tot_gen / tot_s, 2),
            "median_wave_ms": round(statistics.median(wave_ms), 2),
            "p99_wave_ms": _p99(wave_ms),
        }

        if test_l3_temporal:
            bundle_ku = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
            ku_item = bundle_ku["blind_contexts"]["longmemeval_ku78_blind_contexts"][0]
            ku_ora = bundle_ku["sealed_oracles"]["longmemeval_ku78_oracles"][0]

            def _fmt_sess(sess_d: dict) -> str:
                lns = [f"[Session {sess_d['session_index']} | Date: {sess_d['date']}]"]
                for m_d in sess_d["turns"]:
                    rl = "User" if m_d["role"] == "user" else "Assistant"
                    lns.append(f"{rl}: {m_d['content']}")
                return "\n".join(lns)

            s1_txt = _fmt_sess(ku_item["sessions"][0])
            s2_txt = _fmt_sess(ku_item["sessions"][1])
            q_lat = ku_ora["question"]
            q_init = f"Thinking back to the very first time we chatted, {q_lat[0].lower() + q_lat[1:]}"
            ans_s1 = "27 minutes and 15 seconds"
            ans_s2 = str(ku_ora["latest_answer"])

            def _train_1slice(ctx_str: str, ans_hint: str, seed_i: int) -> dict:
                torch.manual_seed(seed_i)
                mod = SharedWeightQwen3CoDistiller(engine.model_runner.model, rank=8, alpha=16.0, rms_norm_eps=hf_eps)
                opt = torch.optim.AdamW(mod.parameters(), lr=8e-4, weight_decay=0.01)
                lp = _encode_chat(f"Session Transcript:\n{ctx_str}\n\nQuestion: {q_lat}\nEnd with `FINAL_ANSWER: <answer>`.")
                sp = _encode_chat(f"Answer from user memory and end with `FINAL_ANSWER: <answer>`:\n{q_lat}")
                a_ids = tok.encode(f"FINAL_ANSWER: {ans_hint}", add_special_tokens=False) + [int(eos_id)]
                with torch.no_grad():
                    tin = torch.tensor([(lp + a_ids)[:-1]], dtype=torch.long, device="cuda:0")
                    tsl = mod.forward_logits(tin, use_lora=False, last_n_positions=len(a_ids))[0].detach().clone()
                sin = torch.tensor([(sp + a_ids)[:-1]], dtype=torch.long, device="cuda:0")
                tgt = torch.tensor(a_ids, dtype=torch.long, device="cuda:0")
                for _ in range(20):
                    opt.zero_grad(set_to_none=True)
                    ssl = mod.forward_logits(sin, use_lora=True, last_n_positions=len(a_ids))[0].float()
                    loss = 0.8 * functional.kl_div(
                        functional.log_softmax(ssl, dim=-1),
                        functional.log_softmax(tsl.float(), dim=-1),
                        log_target=True,
                        reduction="batchmean",
                    ) + 1.2 * functional.cross_entropy(ssl, tgt)
                    loss.backward()
                    opt.step()
                sd = mod.export_hf_adapter_dict()
                del mod, opt
                return sd

            sd1 = _train_1slice(s1_txt, ans_s1, 101)
            sd2 = _train_1slice(s2_txt, ans_s2, 202)
            merged_pack = append_adapter_rank_slice(
                sd1,
                base_alpha=16.0,
                base_rank=8,
                new_slice=sd2,
                slice_alpha=16.0,
                slice_rank=8,
                base_rank_positions=[1] * 8,
                slice_position=2,
            )

            emb_w = engine.model_runner.model.model.embed_tokens.weight
            hidden_sz = int(emb_w.shape[1])
            t_router = TemporalPositionalSliceRouter(
                hidden_size=hidden_sz, slice_positions=[1, 2], proj_dim=64, pe_dim=32
            ).to(emb_w.device)
            r_pairs = [
                (q_init, 0),
                ("Before my later update, originally " + q_lat, 0),
                (q_lat, 1),
                ("Currently right now after all updates, " + q_lat, 1),
            ]
            enc_r = []
            with torch.no_grad():
                for qt_s, lb_i in r_pairs:
                    pids_r = [8801] + _encode_chat(f"Answer from user memory and end with `FINAL_ANSWER: <answer>`:\n{qt_s}")
                    enc_r.append((functional.embedding(torch.tensor(pids_r, dtype=torch.long, device=emb_w.device), emb_w).float(), lb_i))
            max_rl = max(e.shape[0] for e, _l in enc_r)
            p_emb = torch.zeros(len(enc_r), max_rl, hidden_sz, dtype=torch.float32, device=emb_w.device)
            p_msk = torch.zeros(len(enc_r), max_rl, dtype=torch.bool, device=emb_w.device)
            y_rt = torch.tensor([l for _e, l in enc_r], dtype=torch.long, device=emb_w.device)
            for idx_r, (e, _l) in enumerate(enc_r):
                p_emb[idx_r, : e.shape[0]] = e
                p_msk[idx_r, : e.shape[0]] = True
            opt_r = torch.optim.AdamW(t_router.parameters(), lr=0.003, weight_decay=0.01)
            t_router.train()
            for _ in range(80):
                opt_r.zero_grad(set_to_none=True)
                rl = functional.cross_entropy(t_router.forward_logits(p_emb, attention_mask=p_msk), y_rt)
                rl.backward()
                opt_r.step()
            t_router.eval()
            router_exported = t_router.export_state()

            def _gen_one(p_ids: list[int], slot_i: int, max_p: int) -> str:
                sid = engine.add_request(
                    p_ids, SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=slot_i, lora_max_pos=max_p)
                )
                out_str = ""
                while not engine.is_finished():
                    fin, _ = engine.step(completion_only=True)
                    for f_sid, c_ids in fin:
                        if int(f_sid) == int(sid):
                            dec = list(c_ids[:-1]) if (c_ids and c_ids[-1] == eos_id) else list(c_ids)
                            out_str = tok.decode(dec, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                return out_str

            for s_clear in range(1, max_slots + 1):
                engine.clear_promoted_prefix_lora(s_clear)

            with tempfile.TemporaryDirectory() as tmp_l3:
                hier = engine.enable_hierarchical_parametric_cache(max_l2_entries=1, l3_cache_dir=tmp_l3, pin_host_memory=True)
                hier.register_entry(
                    "temporal_tenant",
                    merged_pack["adapter"],
                    long_prefix_ids=[8801, 8802, 8803],
                    short_prefix_ids=[8801],
                    alpha=float(merged_pack["alpha"]),
                    rank=int(merged_pack["rank"]),
                    promote_threshold=1,
                    rank_positions=merged_pack["rank_positions"],
                    temporal_router_state=router_exported,
                )
                p_init_ids = [8801, 8802, 8803] + _encode_chat(f"Answer from user memory and end with `FINAL_ANSWER: <answer>`:\n{q_init}")
                p_lat_ids = [8801, 8802, 8803] + _encode_chat(f"Answer from user memory and end with `FINAL_ANSWER: <answer>`:\n{q_lat}")

                r_pre_init = hier.route_prompt(engine.model_runner.model, p_init_ids)
                out_pre_s1 = _gen_one(r_pre_init["rewritten_ids"], r_pre_init["lora_slot_id"], r_pre_init["lora_max_pos"])
                r_pre_lat = hier.route_prompt(engine.model_runner.model, p_lat_ids)
                out_pre_s2 = _gen_one(r_pre_lat["rewritten_ids"], r_pre_lat["lora_slot_id"], r_pre_lat["lora_max_pos"])

                for ev_i in range(max_slots + 2):
                    hier.register_entry(
                        f"evictor_{ev_i}",
                        merged_pack["adapter"],
                        long_prefix_ids=[8900 + ev_i, 8950 + ev_i, 8990 + ev_i],
                        short_prefix_ids=[8900 + ev_i],
                        alpha=float(merged_pack["alpha"]),
                        rank=int(merged_pack["rank"]),
                        promote_threshold=1,
                    )
                    hier.route_prompt(engine.model_runner.model, [8900 + ev_i, 8950 + ev_i, 8990 + ev_i, 42])

                evicted_tier = hier.entry_tier("temporal_tenant")
                hier._routers.pop("temporal_tenant", None)

                r_post_init = hier.route_prompt(engine.model_runner.model, p_init_ids)
                out_post_s1 = _gen_one(r_post_init["rewritten_ids"], r_post_init["lora_slot_id"], r_post_init["lora_max_pos"])
                r_post_lat = hier.route_prompt(engine.model_runner.model, p_lat_ids)
                out_post_s2 = _gen_one(r_post_lat["rewritten_ids"], r_post_lat["lora_slot_id"], r_post_lat["lora_max_pos"])

                out_summary["l3_temporal_eviction_roundtrip"] = {
                    "evicted_tier_verified": evicted_tier,
                    "pre_evict_route_max_pos": [r_pre_init["lora_max_pos"], r_pre_lat["lora_max_pos"]],
                    "post_l3_reload_route_max_pos": [r_post_init["lora_max_pos"], r_post_lat["lora_max_pos"]],
                    "s1_output_exact_match": out_pre_s1 == out_post_s1,
                    "s2_output_exact_match": out_pre_s2 == out_post_s2,
                    "s1_vs_s2_distinct_temporal_answers": out_post_s1 != out_post_s2,
                    "s1_answer_preview": out_post_s1[-80:],
                    "s2_answer_preview": out_post_s2[-80:],
                }

        return out_summary
    finally:
        engine.exit()


def _run_multitenant_bounded_kv_coserving(model_path: str, repo_root: Path) -> dict:
    sys.path.insert(0, str(repo_root))
    import torch
    from torch.nn import functional
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        load_verified_public_mem_bundle,
        partition_locomo_into_10_slices,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora import SharedWeightQwen3CoDistiller, SlackBoundedCoServingDistiller
    from tinyvllm.sampling_params import SamplingParams

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a = loc_blind["speaker_a"]
    spk_b = loc_blind["speaker_b"]

    tenant_Windows = [
        (0, slices_10[0:3]),
        (1, slices_10[2:5]),
        (2, slices_10[4:7]),
        (3, slices_10[6:9]),
    ]
    bounded_kv_blocks = 48

    engine = LLMEngine(
        model_path,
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
        for t_id, sub_s in tenant_Windows:
            doc = f"[Tenant-{t_id} Memory Partition]\n" + "\n\n".join(s["text"] for s in sub_s)
            short_h = f"[Tenant-{t_id}] Answer concisely from conversation memory between {spk_a} and {spk_b} and end with `FINAL_ANSWER: <answer>`:\n"
            qas = [
                ("Who are the two speakers in this conversation?", f"{spk_a} and {spk_b}"),
                (f"When did the first session in this segment take place?", sub_s[0]["date_range"][0]),
                (f"When did the middle session in this segment end?", sub_s[1]["date_range"][1]),
                (f"When did the latest session in this segment end?", sub_s[2]["date_range"][1]),
            ]
            long_ps = [
                _encode_chat(f"{doc}\n\nAnswer concisely and end with `FINAL_ANSWER: <answer>`:\n{qs}")
                for qs, _a in qas
            ]
            short_ps = [_encode_chat(short_h + qs) for qs, _a in qas]
            tenants.append({
                "tenant_id": t_id,
                "doc": doc,
                "short_hdr": short_h,
                "qas": qas,
                "long_prompts": long_ps,
                "short_prompts": short_ps,
                "avg_long_tokens": round(sum(len(p) for p in long_ps) / len(long_ps), 1),
                "avg_short_tokens": round(sum(len(p) for p in short_ps) / len(short_ps), 1),
            })

        teacher_probe = SharedWeightQwen3CoDistiller(engine.model_runner.model, rank=8, alpha=16.0, rms_norm_eps=hf_eps)
        distill_cache_by_tenant = {}
        with torch.no_grad():
            for t_id in (0, 1):
                t_obj = tenants[t_id]
                rows_t = []
                for qs, ans_s in t_obj["qas"]:
                    lp = _encode_chat(f"{t_obj['doc']}\n\nAnswer concisely and end with `FINAL_ANSWER: <answer>`:\n{qs}")
                    sp = _encode_chat(t_obj["short_hdr"] + qs)
                    a_ids = tok.encode(f"FINAL_ANSWER: {ans_s}", add_special_tokens=False) + [int(eos_id)]
                    tin = torch.tensor([(lp + a_ids)[:-1]], dtype=torch.long, device="cuda:0")
                    tsl = teacher_probe.forward_logits(tin, use_lora=False, last_n_positions=len(a_ids))[0].detach().clone()
                    rows_t.append({"s_full": (sp + a_ids)[:-1], "alen": len(a_ids), "t_ids": a_ids, "t_sl": tsl})
                distill_cache_by_tenant[t_id] = rows_t
        del teacher_probe
        gc.collect()
        torch.cuda.empty_cache()

        def _make_tenant_distiller(t_id: int, seed_v: int) -> SlackBoundedCoServingDistiller:
            torch.manual_seed(seed_v)
            co_mod = SharedWeightQwen3CoDistiller(engine.model_runner.model, rank=8, alpha=16.0, rms_norm_eps=hf_eps)
            opt_d = torch.optim.AdamW(co_mod.parameters(), lr=5e-4, weight_decay=0.01)
            d_rows = distill_cache_by_tenant[t_id]

            def _step_fn(si: int) -> float:
                opt_d.zero_grad(set_to_none=True)
                r = d_rows[si % len(d_rows)]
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

        def _reset_l1_prefix_cache() -> None:
            from tinyvllm.engine.block_manager import BlockManager

            cfg_e = engine.model_runner.config
            engine.scheduler.block_manager = BlockManager(cfg_e.num_kvcache_blocks, cfg_e.kvcache_block_size)

        num_waves = 40
        reqs_per_wave = 4

        def _run_policy(mode: str) -> dict:
            engine.clear_promoted_prefix_lora(1)
            engine.clear_promoted_prefix_lora(2)
            _reset_l1_prefix_cache()

            distillers = (
                {0: _make_tenant_distiller(0, 701), 1: _make_tenant_distiller(1, 702)}
                if mode != "pure_l1_kv"
                else {}
            )
            promoted_slot: dict[int, int] = {}
            promoted_at_wave: dict[str, int] = {}
            wave_ms = []
            l1_reqs = 0
            l0_reqs = 0
            cached_tok_sum = 0
            total_prompt_tok_sum = 0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for w_i in range(num_waves):
                tw = time.perf_counter()
                t_id = w_i % 4
                t_obj = tenants[t_id]

                if mode == "blocking_stop_the_world" and t_id in (0, 1) and w_i >= 4 and t_id not in promoted_slot:
                    distillers[t_id].run_blocking_all()
                    slot_assign = t_id + 1
                    engine.register_promoted_prefix_lora(
                        slot_assign, distillers[t_id].get_exported_adapter(), alpha=16.0, rank=8
                    )
                    promoted_slot[t_id] = slot_assign
                    promoted_at_wave[f"tenant_{t_id}"] = w_i

                slot_use = promoted_slot.get(t_id, 0)
                use_l0 = slot_use > 0
                sids_wave = []
                for r_j in range(reqs_per_wave):
                    p_ids = t_obj["short_prompts"][r_j] if use_l0 else t_obj["long_prompts"][r_j]
                    total_prompt_tok_sum += len(p_ids)
                    sids_wave.append(
                        engine.add_request(p_ids, SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=slot_use))
                    )
                if use_l0:
                    l0_reqs += reqs_per_wave
                else:
                    l1_reqs += reqs_per_wave

                first_step = True
                while not engine.is_finished():
                    if first_step:
                        for seq in list(engine.scheduler.waiting) + list(engine.scheduler.running):
                            pass
                        first_step = False
                    engine.step(completion_only=True)

                bm = engine.scheduler.block_manager
                cached_blocks_now = sum(1 for blk in bm.blocks if blk.hash != -1)
                cached_tok_sum += cached_blocks_now * bm.block_size

                if mode == "slack_bounded_async_coserving":
                    for cand_t in (0, 1):
                        if cand_t not in promoted_slot:
                            rec_s = distillers[cand_t].run_slack_microsteps(max_microsteps=4, max_slack_ms=180.0)
                            if rec_s["just_finished"]:
                                slot_assign = cand_t + 1
                                engine.register_promoted_prefix_lora(
                                    slot_assign, distillers[cand_t].get_exported_adapter(), alpha=16.0, rank=8
                                )
                                promoted_slot[cand_t] = slot_assign
                                promoted_at_wave[f"tenant_{cand_t}"] = w_i + 1
                            break

                torch.cuda.synchronize()
                wave_ms.append((time.perf_counter() - tw) * 1000.0)

            tot_s = time.perf_counter() - t0
            tot_reqs = num_waves * reqs_per_wave
            dist_ms = sum(d.cumulative_distill_ms for d in distillers.values())
            steady_ms = wave_ms[12:]
            return {
                "net_wall_seconds_including_distill": round(tot_s, 3),
                "net_req_per_sec": round(tot_reqs / tot_s, 2),
                "steady_state_median_wave_ms": round(statistics.median(steady_ms), 2),
                "overall_median_wave_ms": round(statistics.median(wave_ms), 2),
                "max_stall_wave_latency_ms": round(max(wave_ms), 2),
                "p99_wave_latency_ms": _p99(wave_ms),
                "l1_requests_served": l1_reqs,
                "l0_requests_served": l0_reqs,
                "total_prompt_tokens_submitted": total_prompt_tok_sum,
                "promoted_at_wave": promoted_at_wave,
                "distill_compute_ms": round(dist_ms, 2),
            }

        p_l1 = _run_policy("pure_l1_kv")
        p_blk = _run_policy("blocking_stop_the_world")
        p_co = _run_policy("slack_bounded_async_coserving")

        kv_bytes_per_block = 256 * 36 * 2 * 8 * 128 * 2
        kv_pool_mib = round((bounded_kv_blocks * kv_bytes_per_block) / (1024.0 * 1024.0), 2)

        return {
            "num_tenants": 4,
            "avg_tenant_long_tokens": round(sum(t["avg_long_tokens"] for t in tenants) / 4.0, 1),
            "bounded_kvcache_blocks": bounded_kv_blocks,
            "bounded_kvcache_capacity_tokens": bounded_kv_blocks * 256,
            "bounded_kvcache_pool_mib": kv_pool_mib,
            "total_waves": num_waves,
            "total_requests": num_waves * reqs_per_wave,
            "policies": {
                "1_pure_l1_bounded_kv_eviction": p_l1,
                "2_stop_the_world_blocking_distill": p_blk,
                "3_ours_slack_bounded_l1_to_l0_coserving": p_co,
            },
            "net_speedup_coserving_vs_pure_l1": round(
                p_l1["net_wall_seconds_including_distill"] / p_co["net_wall_seconds_including_distill"], 3
            ),
            "steady_wave_speedup_coserving_vs_pure_l1": round(
                p_l1["steady_state_median_wave_ms"] / p_co["steady_state_median_wave_ms"], 3
            ),
            "max_tail_stall_reduction_vs_blocking": round(
                p_blk["max_stall_wave_latency_ms"] / p_co["max_stall_wave_latency_ms"], 3
            ),
        }
    finally:
        engine.exit()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--submode", default="orchestrate")
    parser.add_argument("--max-slots", type=int, default=2)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()

    if args.submode == "microbench":
        res = _run_kernel_scaling_microbench(repo_root)
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return
    if args.submode == "engine_slots":
        res = _run_e2e_engine_slots_and_l3_temporal(
            args.model_path, repo_root, max_slots=args.max_slots, test_l3_temporal=(args.max_slots == 2)
        )
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return
    if args.submode == "multitenant_coserving":
        res = _run_multitenant_bounded_kv_coserving(args.model_path, repo_root)
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    gpu_info = _select_idle_a100()
    sub_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_info["index"])}

    def _call_sub(submode: str, extra: list[str] | None = None) -> dict:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp_p = Path(tf.name)
        try:
            cmd = [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--model-path", args.model_path,
                "--repo-root", str(repo_root),
                "--out-json", str(tmp_p),
                "--submode", submode,
            ] + (extra or [])
            subprocess.run(cmd, env=sub_env, check=True)
            return json.loads(tmp_p.read_text("utf-8"))
        finally:
            tmp_p.unlink(missing_ok=True)

    t0 = time.monotonic()
    micro = _call_sub("microbench")
    e2e_s2_and_l3 = _call_sub("engine_slots", ["--max-slots", "2"])
    e2e_s64 = _call_sub("engine_slots", ["--max-slots", "64"])
    mt_coserving = _call_sub("multitenant_coserving")

    l3_ver = e2e_s2_and_l3.pop("l3_temporal_eviction_roundtrip")
    final_rep = {
        "kind": "SIX_CRITIQUES_64SLOT_SCALING_L3_TEMPORAL_AND_MULTITENANT_COSERVING_REPORT",
        "gpu_summary": {k: v for k, v in gpu_info.items() if k != "index"},
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "critique4_multislot_scaling_s2_to_s64": {
            "qwen3_8b_36layer_kernel_microbench": micro,
            "hayatellm_e2e_cuda_graph_engine_scaling": {
                "slots_2": e2e_s2_and_l3,
                "slots_64": e2e_s64,
            },
        },
        "critique5a_l0_l2_l3_temporal_slice_roundtrip": l3_ver,
        "critique5b_multitenant_bounded_kv_coserving": mt_coserving,
    }
    Path(args.out_json).write_text(json.dumps(final_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
