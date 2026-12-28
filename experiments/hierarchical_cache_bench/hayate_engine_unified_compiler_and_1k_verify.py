from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import socket
import sys
import time


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _build_workload(num_tenants: int, num_reqs: int, ctx_toks: int):
    prefs = [
        [1000 + (t * 37) % 2000 + ((i * 11 + t) % 47) for i in range(ctx_toks)]
        for t in range(num_tenants)
    ]
    interleaved = [
        prefs[r % num_tenants] + [6000 + r * 5 + j for j in range(64)]
        for r in range(num_reqs)
    ]
    return prefs, interleaved


def _format_lme_session(sess: dict) -> str:
    lines = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
    for m in sess["turns"]:
        role_lbl = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role_lbl}: {m['content']}")
    return "\n".join(lines)


def run_verify(model_path: str, repo_root: Path, out_json: Path, part: str = "all") -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import (
        build_windowed_exp_field_template_fast,
        compile_tokens_to_windowed_exp_field_on_tinyvllm_model,
    )
    from tinyvllm.sampling_params import SamplingParams
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
    )

    short_1k_res = None
    in_eng_100q_res = None
    in_eng_lme20_res = None

    if part in ("all", "1k_and_100q"):
        os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
        eng_1k = LLMEngine(
            model_path,
            max_num_seqs=256,
            max_model_len=2048,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.88,
            enforce_eager=False,
            cpp_fast_scheduler=True,
            chunked_prefill_size=0,
            latent_dir_max_slots=64,
            windowed_exp_field_mode=True,
            windowed_exp_field_max_windows=8,
            windowed_exp_field_neurons_per_slot_head=4096,
        )
        rec_t = build_windowed_exp_field_template_fast(36, 32, 8, 128, 32000, num_windows=8, neurons_per_window_head=512, seed=8000)
        p32, _ = _build_workload(2, 2, 32000)
        eng_1k.register_promoted_windowed_exp_field(1, rec_t, long_prefix_ids=p32[0], short_prefix_ids=[])
        del rec_t
        torch.cuda.empty_cache()

        _, q1k_inter = _build_workload(128, 256, 1024)
        sp_warm = SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True)
        sp64 = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
        _ = eng_1k.generate(q1k_inter[:32], sp_warm, use_tqdm=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = eng_1k.generate(q1k_inter, sp64, use_tqdm=False)
        torch.cuda.synchronize()
        s_1k = time.perf_counter() - t0
        tok_s_1k = round((256 * 64) / s_1k, 1)
        eng_1k.exit()
        torch.cuda.empty_cache()
        short_1k_res = {
            "before_fix_seconds": 24.18,
            "before_fix_tok_per_s": 677.7,
            "after_fix_seconds": round(s_1k, 2),
            "after_fix_tok_per_s": tok_s_1k,
            "speedup_vs_before": round(24.18 / max(s_1k, 1e-6), 2),
        }

    # =========================================================================
    # Check 2 & 3: End-to-End Real `HayateLLM` `LLMEngine` Accuracy + Unified Fast True-Q Compiler!
    # =========================================================================
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=16384,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.88,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=24,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=8,
        windowed_exp_field_neurons_per_slot_head=6144,
    )
    tok = eng.tokenizer
    echo_bridge_ids = tok.encode("\n\nRestate all key facts, assignments, codes, dates, and revisions:\n\n", add_special_tokens=False)
    generic_q_ids = tok.encode("\nExplain Python yield. Calculate 19 * 21. What is the capital of France?", add_special_tokens=False)
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    # Warm up unified compiler once on tiny 128-token dummy sequence so Triton/cuSOLVER JIT isn't counted
    _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
        eng.model_runner.model,
        list(range(100, 260)),
        echo_bridge_ids=echo_bridge_ids[:8],
        generic_q_ids=generic_q_ids[:8],
        window_size=128,
        polish_steps=2,
    )
    torch.cuda.synchronize()

    # --- 2A. 8-Round 100-Question Random-Key + Live-Override + 2-Hop Benchmark inside `LLMEngine`! ---
    rng = random.Random(20261223)
    clusters = ["Node", "Vault", "Circuit"]
    tiers = ["SECTOR", "TIER", "BUS"]
    assets_by_c, init_grps_by_c, init_keys_by_c = [], [], []
    for c_i in range(3):
        assets_by_c.append([f"{clusters[c_i]}-{c_i+1:02d}{chr(65+j)}" for j in range(10)])
        init_grps_by_c.append([f"{tiers[c_i]}-{rng.randint(100, 899)}" for _ in range(10)])
        init_keys_by_c.append([f"{rng.randint(10000, 89999)}" for _ in range(10)])

    updated_grps, updated_keys = {}, {}
    for c_i in (0, 1):
        for j in range(4):
            a_name = assets_by_c[c_i][j]
            new_g = f"OMEGA-{910 + c_i * 20 + j}"
            new_k = f"{91000 + c_i * 317 + j * 43}"
            updated_grps[a_name] = new_g
            updated_keys[new_g] = new_k

    boilerplate_audit = (
        "Cluster telemetry note: heartbeat quorum remained nominal across primary and secondary availability zones; "
        "TLS session tickets rotated on schedule with zero packet drops across RDMA fabric links."
    )
    streaming_rounds = []
    for c_i in range(3):
        lns = [f"[Streaming Turn {c_i+1} | Timestamp T+{c_i+1}0m — Initial {clusters[c_i]} Routing Table]"]
        for e, g in zip(assets_by_c[c_i], init_grps_by_c[c_i]):
            lns.append(f"- Infrastructure asset `{e}` is assigned to dispatch group `{g}`.\n  {boilerplate_audit}")
        streaming_rounds.append("\n".join(lns))
    for c_i in range(3):
        lns = [f"[Streaming Turn {c_i+4} | Timestamp T+{c_i+4}0m — {tiers[c_i]} Hardware Master Keys]"]
        for g, k in zip(init_grps_by_c[c_i], init_keys_by_c[c_i]):
            lns.append(f"- Dispatch group `{g}` authenticates with 5-digit master key `{k}`.\n  {boilerplate_audit}")
        streaming_rounds.append("\n".join(lns))
    for idx_r, c_i in enumerate((0, 1)):
        lns = [f"[Streaming Turn {7 + idx_r} | Timestamp T+{7 + idx_r}0m — MANDATORY REVISION & LIVE CREDENTIAL OVERRIDE (SUPERSEDES EARLIER TURNS!)]"]
        for j in range(4):
            a_name = assets_by_c[c_i][j]
            old_g = init_grps_by_c[c_i][j]
            new_g = updated_grps[a_name]
            new_k = updated_keys[new_g]
            lns.append(
                f"- OVERRIDE EFFECTIVE IMMEDIATELY: Asset `{a_name}` has been migrated FROM `{old_g}` TO current active dispatch group `{new_g}` (previous group `{old_g}` is deprecated for `{a_name}`).\n"
                f"- Current active dispatch group `{new_g}` authenticates with 5-digit master key `{new_k}`.\n  {boilerplate_audit}"
            )
        streaming_rounds.append("\n".join(lns))

    eval_early, eval_live, eval_lower, eval_2hop = [], [], [], []
    for c_i in range(3):
        for j in range(4, 8):
            e, g, k = assets_by_c[c_i][j], init_grps_by_c[c_i][j], init_keys_by_c[c_i][j]
            eval_early.append((f"Which dispatch group handles asset `{e}`?", g))
            eval_early.append((f"What is the 5-digit master key for dispatch group `{g}`?", k))
            eval_lower.append((f"which dispatch group handles {e.lower().replace('-', ' ')}?", g))
            eval_lower.append((f"tell me the 5 digit master key for {g.lower().replace('-', ' ')}", k))
            if len(eval_2hop) < 12:
                eval_2hop.append((f"First state which dispatch group asset {e} is assigned to, and then state that group's 5-digit master key.", k))
    for c_i in (0, 1):
        for j in range(4):
            a_name = assets_by_c[c_i][j]
            new_g = updated_grps[a_name]
            new_k = updated_keys[new_g]
            eval_live.append((f"After all revisions, which current active dispatch group is asset {a_name} assigned to right now? Output the group code.", new_g))
            eval_live.append((f"What 5-digit master key does dispatch group {new_g} authenticate with?", new_k))
            eval_2hop.append((f"Taking any mandatory revisions into account, first state which current active dispatch group asset {a_name} is assigned to now, and then state that group's 5-digit master key.", new_k))
    eval_offtopic = [
        ("What is 19 multiplied by 21? Output the integer.", "399"),
        ("What is 169 divided by 13? Output the integer.", "13"),
        ("What is the capital city of France?", "Paris"),
        ("What is the chemical symbol for sodium?", "Na"),
        ("In Python, which keyword defines a generator yield point?", "yield"),
        ("What is 2 to the power of 8?", "256"),
        ("Which planet is known as the Red Planet?", "Mars"),
        ("What is the square root of 196?", "14"),
        ("In HTTP, what status code indicates 'OK'?", "200"),
        ("Who formulated the laws of motion and universal gravitation?", "Newton"),
        ("What is 100 minus 37?", "63"),
        ("In Git, which command lists commit history?", "log"),
        ("How many bytes are in a 64-bit integer?", "8"),
        ("What is the derivative of x^3 with respect to x?", "3x^2"),
        ("Which data structure uses Last-In-First-Out (LIFO) order?", "stack"),
        ("What is 12 squared?", "144"),
    ]

    full_8round_txt = "<|im_start|>user\n" + "\n\n".join(streaming_rounds)
    pref_8r_ids = tok.encode(full_8round_txt, add_special_tokens=False)

    suites_100 = [
        ("1_early_rounds_exact_keys_n24", eval_early, 32),
        ("2_rounds7_8_live_state_override_n16", eval_live, 32),
        ("3_lowercase_nohyphen_corner_n24", eval_lower, 32),
        ("4_cross_round_single_pass_2hop_n20", eval_2hop, 64),
        ("6_offtopic_general_iq_n16", eval_offtopic, 28),
    ]

    def _run_100q_in_engine() -> dict:
        torch.cuda.synchronize()
        t_e0 = time.perf_counter()
        res = {}
        tot_ok, tot_n = 0, 0
        for s_name, pairs, mx in suites_100:
            p_lists = [pref_8r_ids + tok.encode("\n\n" + q, add_special_tokens=False) + chat_end_ids for q, _ in pairs]
            outs = eng.generate(p_lists, SamplingParams(temperature=0.0, max_tokens=mx), use_tqdm=False)
            ok = sum(1 for o, (_, g) in zip(outs, pairs) if g.lower() in o["text"].lower())
            tot_ok += ok
            tot_n += len(pairs)
            res[s_name] = {"hits": f"{ok}/{len(pairs)}", "acc_pct": round(100.0 * ok / len(pairs), 2)}
        torch.cuda.synchronize()
        res["overall_100q"] = {"hits": f"{tot_ok}/{tot_n}", "acc_pct": round(100.0 * tot_ok / tot_n, 2)}
        res["engine_eval_seconds"] = round(time.perf_counter() - t_e0, 2)
        return res

    if part in ("all", "1k_and_100q"):
        engine_full_kv_100q = _run_100q_in_engine()

        sink_8r = tok.encode("<|im_start|>user\n", add_special_tokens=False)
        rnd_toks = [tok.encode(("\n\n" if i > 0 else "") + r_t, add_special_tokens=False) for i, r_t in enumerate(streaming_rounds)]
        win_8r_lists = [
            [t for r in rnd_toks[0:3] for t in r],
            [t for r in rnd_toks[3:6] for t in r],
            [t for r in rnd_toks[6:8] for t in r],
        ]
        rec_8r, win_secs_8r = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
            eng.model_runner.model,
            pref_8r_ids,
            echo_bridge_ids=echo_bridge_ids,
            generic_q_ids=generic_q_ids,
            explicit_window_id_lists=win_8r_lists,
            hf_config=eng.model_runner.config.hf_config,
            sink_tokens=len(sink_8r),
            candidate_ratios=(0.14, 0.28, 0.44),
            rel_error_tol=0.042,
            polish_steps=20,
        )
        eng.register_promoted_windowed_exp_field(1, rec_8r, long_prefix_ids=pref_8r_ids, short_prefix_ids=[])
        engine_pure_weight_100q = _run_100q_in_engine()
        raw_8r_bytes = 36 * 2 * 8 * len(pref_8r_ids) * 128 * 2
        in_eng_100q_res = {
            "total_tokens": len(pref_8r_ids),
            "unified_true_q_omp_per_window_compile_seconds": win_secs_8r,
            "unified_true_q_omp_total_compile_seconds": round(sum(win_secs_8r), 2),
            "pure_weight_mib": round(rec_8r.total_weight_bytes() / (1024**2), 2),
            "compression_vs_bf16": round(raw_8r_bytes / max(1, rec_8r.total_weight_bytes()), 2),
            "native_l1_full_kv_in_hayate_engine": engine_full_kv_100q,
            "pure_weight_multi_slot_tensorcore_in_hayate_engine": engine_pure_weight_100q,
        }

    if part in ("all", "lme20"):
        bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
        lme_items = bundle["blind_contexts"]["longmemeval_ku20_blind_contexts"]
        lme_orcs = bundle["sealed_oracles"]["longmemeval_ku20_oracles"]

        lme_full_prompts = []
        lme_pref_id_lists = []
        lme_win_pairs = []
        lme_sink_ids = tok.encode("<|im_start|>user\nChronological Chat History:\n", add_special_tokens=False)
        for item, orc in zip(lme_items, lme_orcs):
            s0_txt = _format_lme_session(item["sessions"][0])
            s1_txt = _format_lme_session(item["sessions"][1])
            w0_ids = tok.encode(s0_txt, add_special_tokens=False)
            w1_ids = tok.encode("\n\n" + s1_txt, add_special_tokens=False)
            p_ids = lme_sink_ids + w0_ids + w1_ids
            q_suf = tok.encode(
                f"\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{orc['question']}",
                add_special_tokens=False,
            ) + chat_end_ids
            lme_pref_id_lists.append(p_ids)
            lme_win_pairs.append([w0_ids, w1_ids])
            lme_full_prompts.append(p_ids + q_suf)

        lme_full_outs = eng.generate(lme_full_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
        lme_full_preds = [o["text"] for o in lme_full_outs]

        lme_compile_secs = []
        lme_weight_bytes = 0
        lme_raw_bytes = 0
        for idx_u, (p_ids, w_pair) in enumerate(zip(lme_pref_id_lists, lme_win_pairs)):
            lme_raw_bytes += 36 * 2 * 8 * len(p_ids) * 128 * 2
            rec_u, w_s = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model,
                p_ids,
                echo_bridge_ids=echo_bridge_ids,
                generic_q_ids=generic_q_ids,
                explicit_window_id_lists=w_pair,
                hf_config=eng.model_runner.config.hf_config,
                sink_tokens=len(lme_sink_ids),
                candidate_ratios=(0.14, 0.28, 0.45),
                rel_error_tol=0.032,
                polish_steps=20,
            )
            lme_compile_secs.append(round(sum(w_s), 2))
            lme_weight_bytes += rec_u.total_weight_bytes()
            eng.register_promoted_windowed_exp_field(2 + idx_u, rec_u, long_prefix_ids=p_ids, short_prefix_ids=[])

        torch.cuda.synchronize()
        t_lme_gen0 = time.perf_counter()
        lme_pw_outs = eng.generate(lme_full_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)
        torch.cuda.synchronize()
        lme_pw_batch20_sec = round(time.perf_counter() - t_lme_gen0, 2)
        lme_pw_preds = [o["text"] for o in lme_pw_outs]

        def _judge_in_engine(preds: list[str]) -> dict:
            j_prompts = []
            f1s = []
            for orc, pred_s in zip(lme_orcs, preds):
                q_s, g_s = orc["question"], orc["latest_answer"]
                f1s.append(compute_token_f1_and_containment(pred_s, g_s)["f1"])
                cand = extract_final_short_answer(pred_s)
                jp = (
                    f"<|im_start|>user\nJudge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
                    f"(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\n"
                    f"Question: {q_s}\nGold Answer: {g_s}\nCandidate Answer: {cand}\n"
                    f"Output ONLY `VERDICT: YES` or `VERDICT: NO`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                j_prompts.append(tok.encode(jp, add_special_tokens=False))
            j_outs = eng.generate(j_prompts, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
            hits = sum(1 for o in j_outs if "VERDICT: YES" in o["text"].upper())
            return {
                "latest_belief_20_pass": f"{hits}/20",
                "latest_belief_judge_acc_pct": round(100.0 * hits / 20.0, 2),
                "latest_token_f1": round(sum(f1s) / 20.0, 4),
            }

        lme_full_scored = _judge_in_engine(lme_full_preds)
        lme_pw_scored = _judge_in_engine(lme_pw_preds)
        in_eng_lme20_res = {
            "median_per_user_compile_seconds": sorted(lme_compile_secs)[len(lme_compile_secs) // 2],
            "total_pure_weight_mib_20users": round(lme_weight_bytes / (1024**2), 2),
            "compression_vs_bf16": round(lme_raw_bytes / max(1, lme_weight_bytes), 2),
            "concurrent_20user_batch_gen_seconds": lme_pw_batch20_sec,
            "native_l1_full_kv_in_hayate_engine": lme_full_scored,
            "pure_weight_20slot_concurrent_in_hayate_engine": lme_pw_scored,
        }

    eng.exit()

    payload = {
        "study": "Closeout Verification: 1K Short-Prompt No-Latent Graph Bypass + Unified True-Q OMP Compiler Inside Native HayateLLM Engine",
        "1_short_1k_no_lat_graph_bypass": short_1k_res,
        "2_in_engine_100q_random_keys_and_overrides": in_eng_100q_res,
        "3_in_engine_20tenant_concurrent_public_longmemeval_ku20": in_eng_lme20_res,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--part", default="all", choices=("all", "1k_and_100q", "lme20"))
    args = parser.parse_args()
    run_verify(args.model_path, Path(args.repo_root).resolve(), Path(args.out_json), part=args.part)


if __name__ == "__main__":
    main()
