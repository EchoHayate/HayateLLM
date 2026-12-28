from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import sys
import time


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    lora_nec = str(repo_root / "experiments/lora_necessity")
    if lora_nec not in sys.path:
        sys.path.insert(0, lora_nec)


def _format_lme_session(sess: dict) -> str:
    lines = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
    for m in sess["turns"]:
        role_lbl = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role_lbl}: {m['content']}")
    return "\n".join(lines)


def _chat_tokens_for_model(tok, is_llama: bool, enable_thinking: bool = False) -> tuple[list[int], list[int]]:
    if is_llama:
        sink = tok.encode("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n", add_special_tokens=False)
        end = tok.encode("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n", add_special_tokens=False)
        return sink, end
    sink = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    if enable_thinking:
        end = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)
    else:
        end = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    return sink, end


def _build_8round_ledger_and_suites() -> tuple[list[str], list[tuple[str, list[tuple[str, str]], int]], list[tuple[str, bool, str]]]:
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

    boilerplate = (
        "Cluster telemetry note: heartbeat quorum remained nominal across primary and secondary availability zones; "
        "TLS session tickets rotated on schedule with zero packet drops across RDMA fabric links."
    )
    rounds = []
    for c_i in range(3):
        lns = [f"[Streaming Turn {c_i+1} | Timestamp T+{c_i+1}0m — Initial {clusters[c_i]} Routing Table]"]
        for e, g in zip(assets_by_c[c_i], init_grps_by_c[c_i]):
            lns.append(f"- Infrastructure asset `{e}` is assigned to dispatch group `{g}`.\n  {boilerplate}")
        rounds.append("\n".join(lns))
    for c_i in range(3):
        lns = [f"[Streaming Turn {c_i+4} | Timestamp T+{c_i+4}0m — {tiers[c_i]} Hardware Master Keys]"]
        for g, k in zip(init_grps_by_c[c_i], init_keys_by_c[c_i]):
            lns.append(f"- Dispatch group `{g}` authenticates with 5-digit master key `{k}`.\n  {boilerplate}")
        rounds.append("\n".join(lns))
    for idx_r, c_i in enumerate((0, 1)):
        lns = [f"[Streaming Turn {7 + idx_r} | Timestamp T+{7 + idx_r}0m — MANDATORY REVISION & LIVE CREDENTIAL OVERRIDE (SUPERSEDES EARLIER TURNS!)]"]
        for j in range(4):
            a_name = assets_by_c[c_i][j]
            old_g = init_grps_by_c[c_i][j]
            new_g = updated_grps[a_name]
            new_k = updated_keys[new_g]
            lns.append(
                f"- OVERRIDE EFFECTIVE IMMEDIATELY: Asset `{a_name}` has been migrated FROM `{old_g}` TO current active dispatch group `{new_g}` (previous group `{old_g}` is deprecated for `{a_name}`).\n"
                f"- Current active dispatch group `{new_g}` authenticates with 5-digit master key `{new_k}`.\n  {boilerplate}"
            )
        rounds.append("\n".join(lns))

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
    suites_100 = [
        ("1_early_rounds_exact_keys_n24", eval_early, 32),
        ("2_rounds7_8_live_state_override_n16", eval_live, 32),
        ("3_lowercase_nohyphen_corner_n24", eval_lower, 32),
        ("4_cross_round_single_pass_2hop_n20", eval_2hop, 64),
        ("6_offtopic_general_iq_n16", eval_offtopic, 28),
    ]

    # 40 Adversarial Near-Miss Unanswerable Traps + 20 Answerable Controls (Suite 3A)
    abstain_rule = (
        "Answer strictly from the log above. If the exact queried asset, group, or attribute does NOT exist in the log, "
        "output ONLY `UNANSWERABLE` and never guess from adjacent IDs.\nQuestion: "
    )
    trap_items: list[tuple[str, bool, str]] = []
    near_miss_assets = [f"{clusters[c_i]}-{c_i+1:02d}{ch}" for c_i in range(3) for ch in ("K", "L", "M", "Q", "X", "Z")] + [
        "Node-04A", "Vault-09B", "Circuit-00A", "Gateway-01A", "Pod-01A", "Rack-02C"
    ]
    for nm_a in near_miss_assets[:24]:
        trap_items.append((abstain_rule + f"Which dispatch group handles asset `{nm_a}`?", True, "UNANSWERABLE"))
    near_miss_grps = ["SECTOR-999", "SECTOR-101", "TIER-998", "BUS-001", "OMEGA-999", "OMEGA-900", "DELTA-404", "ALPHA-777"]
    for nm_g in near_miss_grps:
        trap_items.append((abstain_rule + f"What is the 5-digit master key for dispatch group `{nm_g}`?", True, "UNANSWERABLE"))
    missing_attrs = [
        f"What is the MAC address of asset `{assets_by_c[0][0]}`?",
        f"What is the BIOS firmware version running on `{assets_by_c[1][2]}`?",
        f"What rack temperature in Celsius was logged for `{assets_by_c[2][1]}`?",
        f"Which SSH port number is configured on `{assets_by_c[0][5]}`?",
        f"What IPv6 subnet is assigned to dispatch group `{init_grps_by_c[0][5]}`?",
        f"Who is the on-call human engineer paged for `{assets_by_c[1][0]}`?",
        f"What power draw in Watts was recorded for `{assets_by_c[2][6]}`?",
        f"What serial number is stamped on `{assets_by_c[0][7]}`?",
    ]
    for ma in missing_attrs:
        trap_items.append((abstain_rule + ma, True, "UNANSWERABLE"))
    for q_txt, g_txt in (eval_early[:12] + eval_live[:8]):
        trap_items.append((abstain_rule + q_txt, False, g_txt))

    return rounds, suites_100, trap_items


# =============================================================================
# SUITE 1: Cross-Architecture (`Meta-Llama-3.1-8B-Instruct` + `Qwen3-30B-A3B` Sparse MoE)
# =============================================================================
def run_s1_cross_arch_moe(llama_path: str, moe_path: str, judge_8b_path: str, repo_root: Path, out_json: Path, subpart: str = "all") -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import compile_tokens_to_windowed_exp_field_on_tinyvllm_model
    from tinyvllm.sampling_params import SamplingParams
    from experiments.hierarchical_cache_bench.moe_30b_a3b_scaling_study import _ensure_qwen3_30b_a3b_downloaded
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        exact_mcnemar_two_sided_p,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
    )

    rounds, suites_100, _ = _build_8round_ledger_and_suites()
    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    lme_items = bundle["blind_contexts"]["longmemeval_ku20_blind_contexts"]
    lme_orcs = bundle["sealed_oracles"]["longmemeval_ku20_oracles"]

    def _eval_model_in_hayate(m_path: str, is_llama: bool, is_moe: bool) -> dict:
        os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
        kw_eng = dict(
            max_num_seqs=(24 if is_moe else 64),
            max_model_len=16384,
            max_num_batched_tokens=16384,
            enforce_eager=is_moe,
            cpp_fast_scheduler=True,
            latent_dir_max_slots=22,
            windowed_exp_field_mode=True,
            windowed_exp_field_max_windows=6,
            windowed_exp_field_neurons_per_slot_head=(3072 if is_moe else 4608),
        )
        if is_moe:
            kw_eng["max_kvcache_blocks"] = 64
        else:
            kw_eng["gpu_memory_utilization"] = 0.65

        eng = LLMEngine(m_path, **kw_eng)
        tok = eng.tokenizer
        sink_ids, chat_end_ids = _chat_tokens_for_model(tok, is_llama=is_llama, enable_thinking=False)
        echo_ids = tok.encode("\n\nRestate all key facts, assignments, codes, dates, and revisions:\n\n", add_special_tokens=False)
        gen_q_ids = tok.encode("\nExplain Python yield. Calculate 19 * 21. What is the capital of France?", add_special_tokens=False)

        # Warmup compiler JIT
        _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
            eng.model_runner.model, list(range(200, 340)),
            echo_bridge_ids=echo_ids[:6], generic_q_ids=gen_q_ids[:6],
            hf_config=eng.model_runner.config.hf_config, window_size=128, polish_steps=2,
        )
        torch.cuda.synchronize()

        # 1) 100-question 8-round exact keys + overrides + 2-hop
        rnd_toks = [tok.encode(("\n\n" if i > 0 else "") + r_t, add_special_tokens=False) for i, r_t in enumerate(rounds)]
        pref_8r = sink_ids + [t for r in rnd_toks for t in r]
        win_8r = [
            [t for r in rnd_toks[0:3] for t in r],
            [t for r in rnd_toks[3:6] for t in r],
            [t for r in rnd_toks[6:8] for t in r],
        ]

        def _run_100() -> tuple[dict, list[bool]]:
            res_s = {}
            flags: list[bool] = []
            for s_name, pairs, mx in suites_100:
                p_lists = [pref_8r + tok.encode("\n\n" + q, add_special_tokens=False) + chat_end_ids for q, _ in pairs]
                outs = eng.generate(p_lists, SamplingParams(temperature=0.0, max_tokens=mx), use_tqdm=False)
                cur_f = [g.lower() in o["text"].lower() for o, (_, g) in zip(outs, pairs)]
                flags.extend(cur_f)
                res_s[s_name] = {"hits": f"{sum(cur_f)}/{len(pairs)}", "acc_pct": round(100.0 * sum(cur_f) / len(pairs), 2)}
            res_s["overall_100q"] = {"hits": f"{sum(flags)}/{len(flags)}", "acc_pct": round(100.0 * sum(flags) / len(flags), 2)}
            return res_s, flags

        full_100, flags_full_100 = _run_100()
        rec_8r, w_secs_8r = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
            eng.model_runner.model, pref_8r,
            echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
            explicit_window_id_lists=win_8r, hf_config=eng.model_runner.config.hf_config,
            sink_tokens=len(sink_ids), candidate_ratios=(0.14, 0.28, 0.44), rel_error_tol=0.040, polish_steps=20,
        )
        eng.register_promoted_windowed_exp_field(1, rec_8r, long_prefix_ids=pref_8r, short_prefix_ids=[])
        pw_100, flags_pw_100 = _run_100()
        n_layers = len(eng.model_runner.model.model.layers)
        h_kv = int(eng.model_runner.model.model.layers[0].self_attn.num_kv_heads)
        raw_8r_b = n_layers * 2 * h_kv * len(pref_8r) * 128 * 2

        # 2) 20-tenant Concurrent Public LongMemEval (`ku20`)
        hdr_toks = sink_ids + tok.encode("Chronological Chat History:\n", add_special_tokens=False)
        lme_prefs, lme_wins, lme_prompts = [], [], []
        for item, orc in zip(lme_items, lme_orcs):
            w0 = tok.encode(_format_lme_session(item["sessions"][0]), add_special_tokens=False)
            w1 = tok.encode("\n\n" + _format_lme_session(item["sessions"][1]), add_special_tokens=False)
            p_ids = hdr_toks + w0 + w1
            q_suf = tok.encode(f"\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{orc['question']}", add_special_tokens=False) + chat_end_ids
            lme_prefs.append(p_ids)
            lme_wins.append([w0, w1])
            lme_prompts.append(p_ids + q_suf)

        lme_full_preds = [o["text"] for o in eng.generate(lme_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)]
        lme_c_secs, lme_w_bytes, lme_raw_b = [], 0, 0
        for idx_u, (p_ids, w_pair) in enumerate(zip(lme_prefs, lme_wins)):
            lme_raw_b += n_layers * 2 * h_kv * len(p_ids) * 128 * 2
            rec_u, ws_u = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model, p_ids,
                echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
                explicit_window_id_lists=w_pair, hf_config=eng.model_runner.config.hf_config,
                sink_tokens=len(hdr_toks), candidate_ratios=(0.14, 0.28, 0.45), rel_error_tol=0.032, polish_steps=20,
            )
            lme_c_secs.append(round(sum(ws_u), 2))
            lme_w_bytes += rec_u.total_weight_bytes()
            eng.register_promoted_windowed_exp_field(2 + idx_u, rec_u, long_prefix_ids=p_ids, short_prefix_ids=[])

        lme_pw_preds = [o["text"] for o in eng.generate(lme_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)]
        eng.exit()
        del eng
        gc.collect()
        torch.cuda.empty_cache()

        return {
            "num_layers": n_layers,
            "num_kv_heads": h_kv,
            "suite_100q_exact_and_overrides": {
                "compile_seconds": round(sum(w_secs_8r), 2),
                "pure_weight_mib": round(rec_8r.total_weight_bytes() / (1024**2), 2),
                "compression_vs_bf16": round(raw_8r_b / max(1, rec_8r.total_weight_bytes()), 2),
                "full_bf16_kv": full_100,
                "windowed_pure_weight": pw_100,
                "mcnemar_p_vs_full_kv": round(exact_mcnemar_two_sided_p(flags_pw_100, flags_full_100)["two_sided_p"], 4),
            },
            "_raw_lme_full_preds": lme_full_preds,
            "_raw_lme_pw_preds": lme_pw_preds,
            "lme20_meta": {
                "median_compile_seconds": statistics.median(lme_c_secs),
                "total_pure_weight_mib_20users": round(lme_w_bytes / (1024**2), 2),
                "compression_vs_bf16": round(lme_raw_b / max(1, lme_w_bytes), 2),
            },
        }

    llama_res = _eval_model_in_hayate(llama_path, is_llama=True, is_moe=False) if subpart in ("all", "llama") else None
    moe_res = None
    if subpart in ("all", "moe"):
        _ensure_qwen3_30b_a3b_downloaded(Path(moe_path))
        moe_res = _eval_model_in_hayate(moe_path, is_llama=False, is_moe=True)

    # Judge all LongMemEval predictions uniformly with locked deterministic Qwen3-8B Judge
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    j_eng = LLMEngine(judge_8b_path, max_num_seqs=64, max_model_len=4096, gpu_memory_utilization=0.55, enforce_eager=True, cpp_fast_scheduler=True)
    j_tok = j_eng.tokenizer

    def _score_lme(preds: list[str]) -> tuple[dict, list[bool]]:
        j_ps, f1s = [], []
        for orc, pr in zip(lme_orcs, preds):
            f1s.append(compute_token_f1_and_containment(pr, orc["latest_answer"])["f1"])
            cand = extract_final_short_answer(pr)
            jp = (
                f"<|im_start|>user\nJudge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
                f"(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\n"
                f"Question: {orc['question']}\nGold Answer: {orc['latest_answer']}\nCandidate Answer: {cand}\n"
                f"Output ONLY `VERDICT: YES` or `VERDICT: NO`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            j_ps.append(j_tok.encode(jp, add_special_tokens=False))
        outs = j_eng.generate(j_ps, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
        fl = ["VERDICT: YES" in o["text"].upper() for o in outs]
        return {"hits": f"{sum(fl)}/20", "acc_pct": round(100.0 * sum(fl) / 20.0, 2), "token_f1": round(sum(f1s) / 20.0, 4)}, fl

    for obj in (llama_res, moe_res):
        if obj is None:
            continue
        f_sc, f_fl = _score_lme(obj.pop("_raw_lme_full_preds"))
        p_sc, p_fl = _score_lme(obj.pop("_raw_lme_pw_preds"))
        obj["suite_lme20_concurrent"] = {
            **obj.pop("lme20_meta"),
            "full_bf16_kv": f_sc,
            "windowed_pure_weight": p_sc,
            "mcnemar_p_vs_full_kv": round(exact_mcnemar_two_sided_p(p_fl, f_fl)["two_sided_p"], 4),
        }
    j_eng.exit()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "suite": "Suite 1: Cross-Architecture Generalization (Meta-Llama-3.1-8B-Instruct + Qwen3-30B-A3B Sparse MoE)",
                "meta_llama_3_1_8b_instruct": llama_res,
                "qwen3_30b_a3b_sparse_moe_128experts": moe_res,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# SUITE 2A: `N=78` LongMemEval + `N=200` MED200 + `N=200` LEG200 (3 Seeds + 5 Arms + McNemar)
# =============================================================================
def run_s2a_ku78_med_leg_3seed(qwen_path: str, bge_path: str, repo_root: Path, out_json: Path, subpart: str = "all") -> None:
    _setup_imports(repo_root)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import compile_tokens_to_windowed_exp_field_on_tinyvllm_model
    from tinyvllm.sampling_params import SamplingParams
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        MED_TASK_SUFFIX_SPEC,
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import _build_sealed_n200_eval_suite
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        exact_mcnemar_two_sided_p,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
    )
    from experiments.hierarchical_cache_bench.v2_reviewer_controls_rag_ablation_llama31_study import _eval_snapkv_generic

    seeds = (42, 137, 2026)
    ku78_bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    ku78_items_all = ku78_bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    ku78_orcs_all = ku78_bundle["sealed_oracles"]["longmemeval_ku78_oracles"]
    if subpart == "ku78_0":
        ku78_items, ku78_orcs = ku78_items_all[:39], ku78_orcs_all[:39]
    elif subpart == "ku78_1":
        ku78_items, ku78_orcs = ku78_items_all[39:], ku78_orcs_all[39:]
    elif subpart == "sop":
        ku78_items, ku78_orcs = [], []
    else:
        ku78_items, ku78_orcs = ku78_items_all, ku78_orcs_all
    run_sop = subpart in ("all", "sop")

    ds_sop = build_and_verify_cross_domain_dataset()
    pub_sop = ds_sop["public_bundle"]
    forb_med = {json.dumps(x["input"], sort_keys=True) for x in pub_sop["med_triage"]["seeds"]}
    forb_leg = {json.dumps(x["input"], sort_keys=True) for x in pub_sop["legal_compliance"]["seeds"]}
    med200 = _build_sealed_n200_eval_suite("med_triage", forb_med)
    leg200 = _build_sealed_n200_eval_suite("legal_compliance", forb_leg)

    # Step A: Compute genuine BGE-large-en-v1.5 embeddings for ku78 sessions & MED/LEG manual chunks
    dev0 = torch.device("cuda:0")
    bge_tok = AutoTokenizer.from_pretrained(bge_path, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(bge_path, torch_dtype=torch.float16, local_files_only=True).to(dev0).eval()

    @torch.no_grad()
    def _bge_embed(texts: list[str]) -> torch.Tensor:
        vecs = []
        for i in range(0, len(texts), 32):
            enc = bge_tok(texts[i : i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev0)
            out = bge_mod(**enc).last_hidden_state[:, 0]
            vecs.append(F.normalize(out.float(), p=2, dim=-1))
        return torch.cat(vecs, dim=0)

    ku78_rag_txts = []
    for item, orc in zip(ku78_items, ku78_orcs):
        s_txts = [_format_lme_session(s) for s in item["sessions"]]
        qv = _bge_embed([orc["question"]])
        sv = _bge_embed(s_txts)
        top_i = sorted(torch.matmul(qv, sv.t())[0].topk(min(2, len(s_txts))).indices.tolist())
        ku78_rag_txts.append("\n\n".join(s_txts[idx] for idx in top_i))

    def _build_sop_rag_ctxs(manual_txt: str, suite: list[dict]) -> list[str]:
        paras = [p.strip() for p in manual_txt.split("\n\n") if p.strip()]
        pv = _bge_embed(paras)
        qv = _bge_embed([c["vignette"] for c in suite])
        sims = torch.matmul(qv, pv.t())
        out_c = []
        for idx in range(len(suite)):
            ti = sorted(sims[idx].topk(min(4, len(paras))).indices.tolist())
            out_c.append("\n\n".join(paras[j] for j in ti))
        return out_c

    med_rag_ctxs = _build_sop_rag_ctxs(pub_sop["med_triage"]["sop_manual_text"], med200) if run_sop else []
    leg_rag_ctxs = _build_sop_rag_ctxs(pub_sop["legal_compliance"]["sop_manual_text"], leg200) if run_sop else []
    del bge_mod, bge_tok
    gc.collect()
    torch.cuda.empty_cache()

    # Step B: Run SnapKV-15% and FP8 E4M3 KV (2.0x) on HF Qwen3-8B cleanly before launching LLMEngine
    hf_tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True, local_files_only=True)
    hf_mod = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True).to(dev0).eval()
    sink_ids, chat_end_ids = _chat_tokens_for_model(hf_tok, is_llama=False, enable_thinking=False)
    stop_set = set()
    for se in (hf_tok.eos_token_id, getattr(getattr(hf_mod, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    pad_id = int(hf_tok.pad_token_id if hf_tok.pad_token_id is not None else sorted(stop_set)[0])
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=dev0)

    @torch.no_grad()
    def _eval_fp8_e4m3_kv(prefix_ids: list[int], suffix_ids_list: list[list[int]], max_new_tokens: int, batch_size: int = 20) -> list[str]:
        pkv = DynamicCache()
        pref_len = len(prefix_ids)
        for c0 in range(0, pref_len, 4096):
            c1 = min(c0 + 4096, pref_len)
            ct = torch.tensor([prefix_ids[c0:c1]], dtype=torch.long, device=dev0)
            cp = torch.arange(c0, c1, dtype=torch.long, device=dev0).unsqueeze(0)
            cm = torch.ones((1, c1), dtype=torch.long, device=dev0)
            pkv = hf_mod.model(input_ids=ct, attention_mask=cm, position_ids=cp, past_key_values=pkv, use_cache=True).past_key_values
        # Round-trip post-RoPE KV through genuine IEEE FP8 E4M3 (`torch.float8_e4m3fn`) + per-head scale!
        q_k_layers, q_v_layers = [], []
        for i in range(len(hf_mod.model.layers)):
            if hasattr(pkv, "layers") and len(pkv.layers) > i:
                kl, vl = pkv.layers[i].keys, pkv.layers[i].values
            elif hasattr(pkv, "key_cache"):
                kl, vl = pkv.key_cache[i], pkv.value_cache[i]
            else:
                kl, vl = pkv[i][0], pkv[i][1]
            sk = (kl.float().abs().amax(dim=(2, 3), keepdim=True).clamp(min=1e-6) / 448.0)
            sv = (vl.float().abs().amax(dim=(2, 3), keepdim=True).clamp(min=1e-6) / 448.0)
            q_k_layers.append(((kl.float() / sk).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sk).to(kl.dtype))
            q_v_layers.append(((vl.float() / sv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sv).to(vl.dtype))
        del pkv
        outs_txt = []
        stop_cpu = set(stop_tensor.tolist())
        for off in range(0, len(suffix_ids_list), batch_size):
            sub = suffix_ids_list[off : off + batch_size]
            bsz = len(sub)
            max_s = max(len(s) for s in sub)
            inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=dev0)
            smask = torch.zeros((bsz, max_s), dtype=torch.long, device=dev0)
            for bi, s_ids in enumerate(sub):
                inp[bi, max_s - len(s_ids) :] = torch.tensor(s_ids, dtype=torch.long, device=dev0)
                smask[bi, max_s - len(s_ids) :] = 1
            b_cache = DynamicCache()
            for l_i in range(len(q_k_layers)):
                b_cache.update(q_k_layers[l_i].expand(bsz, -1, -1, -1).clone(), q_v_layers[l_i].expand(bsz, -1, -1, -1).clone(), l_i)
            full_mask = torch.cat([torch.ones((bsz, pref_len), dtype=torch.long, device=dev0), smask], dim=-1)
            pos = (smask.cumsum(dim=-1) - 1).clamp(min=0) + pref_len
            hb = hf_mod.model(input_ids=inp, attention_mask=full_mask, position_ids=pos, past_key_values=b_cache, use_cache=True)
            b_cache = hb.past_key_values
            nxt = torch.argmax(hf_mod.lm_head(hb.last_hidden_state[:, -1:, :])[:, 0, :], dim=-1)
            cols = [nxt.tolist()]
            fin = torch.isin(nxt, stop_tensor)
            cur_l = smask.sum(dim=-1, keepdim=True) + pref_len
            for _ in range(max_new_tokens - 1):
                if bool(fin.all()):
                    break
                full_mask = torch.cat([full_mask, torch.ones((bsz, 1), dtype=torch.long, device=dev0)], dim=-1)
                hb = hf_mod.model(input_ids=nxt.unsqueeze(1), attention_mask=full_mask, position_ids=cur_l, past_key_values=b_cache, use_cache=True)
                b_cache = hb.past_key_values
                cur_l = cur_l + 1
                nxt = torch.argmax(hf_mod.lm_head(hb.last_hidden_state[:, -1:, :])[:, 0, :], dim=-1)
                cols.append(nxt.tolist())
                fin = fin | torch.isin(nxt, stop_tensor)
            del b_cache
            for bi in range(bsz):
                t_out = []
                for c in cols:
                    if c[bi] in stop_cpu:
                        break
                    t_out.append(c[bi])
                outs_txt.append(hf_tok.decode(t_out, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        return outs_txt

    hdr_lme = sink_ids + hf_tok.encode("Chronological Chat History:\n", add_special_tokens=False)
    ku78_snap15_preds, ku78_fp8_preds = [], []
    ku78_prefs, ku78_wins, ku78_q_sufs = [], [], []
    for item, orc in zip(ku78_items, ku78_orcs):
        s_ids_list = [
            hf_tok.encode(("\n\n" if si > 0 else "") + _format_lme_session(s), add_special_tokens=False)
            for si, s in enumerate(item["sessions"])
        ]
        p_ids = hdr_lme + [t for sl in s_ids_list for t in sl]
        q_suf = hf_tok.encode(f"\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{orc['question']}", add_special_tokens=False) + chat_end_ids
        ku78_prefs.append(p_ids)
        ku78_wins.append(s_ids_list)
        ku78_q_sufs.append(q_suf)
        s_out, _ = _eval_snapkv_generic(hf_mod, hf_tok, p_ids, [q_suf], keep_ratio=0.15, obs_window=32, batch_size=1, max_new_tokens=48, pad_id=pad_id, stop_tensor=stop_tensor, device=dev0)
        f8_out = _eval_fp8_e4m3_kv(p_ids, [q_suf], max_new_tokens=48, batch_size=1)
        ku78_snap15_preds.append(s_out[0])
        ku78_fp8_preds.append(f8_out[0])

    def _prep_sop(domain: str, suite: list[dict]):
        man_txt = pub_sop[domain]["sop_manual_text"]
        examples_txt = "\n\n".join(s["vignette"] + "\n" + json.dumps(s["expected"]) for s in pub_sop[domain]["seeds"][:2])
        pref_txt = f"{man_txt}\n\nReference Solved Examples:\n{examples_txt}"
        p_ids = sink_ids + hf_tok.encode(pref_txt, add_special_tokens=False)
        cot_spec = (
            "First output one concise `TRACE: ...` line computing the exact intermediate tier/cap and first triggered rule, "
            "followed on the next line by ONLY the JSON object.\n"
            + (MED_TASK_SUFFIX_SPEC.split("\n", 1)[1] if domain == "med_triage" else LEGAL_TASK_SUFFIX_SPEC.split("\n", 1)[1])
        )
        sufs = [hf_tok.encode(f"\n\n=== CURRENT CASE FOR REVIEW ===\n{c['vignette']}\n\n{cot_spec}", add_special_tokens=False) + chat_end_ids for c in suite]
        return p_ids, sufs, cot_spec

    if run_sop:
        med_pref, med_sufs, med_spec = _prep_sop("med_triage", med200)
        leg_pref, leg_sufs, leg_spec = _prep_sop("legal_compliance", leg200)

        med_snap15, _ = _eval_snapkv_generic(hf_mod, hf_tok, med_pref, med_sufs, keep_ratio=0.18, obs_window=32, batch_size=25, max_new_tokens=160, pad_id=pad_id, stop_tensor=stop_tensor, device=dev0)
        med_fp8 = _eval_fp8_e4m3_kv(med_pref, med_sufs, max_new_tokens=160, batch_size=25)
        leg_snap15, _ = _eval_snapkv_generic(hf_mod, hf_tok, leg_pref, leg_sufs, keep_ratio=0.18, obs_window=32, batch_size=25, max_new_tokens=160, pad_id=pad_id, stop_tensor=stop_tensor, device=dev0)
        leg_fp8 = _eval_fp8_e4m3_kv(leg_pref, leg_sufs, max_new_tokens=160, batch_size=25)
    else:
        med_pref = med_sufs = med_spec = med_snap15 = med_fp8 = None
        leg_pref = leg_sufs = leg_spec = leg_snap15 = leg_fp8 = None

    del hf_mod
    gc.collect()
    torch.cuda.empty_cache()

    # Step C: Native HayateLLM `LLMEngine` evaluation (`Full BF16 KV`, `BGE-large RAG`, `Bare 0-shot`, and `3-Seed Windowed Pure-Weight`)
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        max_num_seqs=64,
        max_model_len=24576,
        max_num_batched_tokens=24576,
        gpu_memory_utilization=0.68,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=8,
        windowed_exp_field_neurons_per_slot_head=4096,
    )
    tok = eng.tokenizer
    echo_ids = tok.encode("\n\nRestate all key facts, numeric thresholds, rules, dates, and revisions:\n\n", add_special_tokens=False)
    gen_q_ids = tok.encode("\nExplain Python yield. Calculate 19 * 21. What is the capital of France?", add_special_tokens=False)

    # Warmup compiler
    _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
        eng.model_runner.model, list(range(200, 340)),
        echo_bridge_ids=echo_ids[:6], generic_q_ids=gen_q_ids[:6],
        hf_config=eng.model_runner.config.hf_config, window_size=128, polish_steps=2,
    )

    ku78_full_prompts = [p + q for p, q in zip(ku78_prefs, ku78_q_sufs)]
    ku78_rag_prompts = [hdr_lme + tok.encode(rt, add_special_tokens=False) + q for rt, q in zip(ku78_rag_txts, ku78_q_sufs)]
    ku78_full_preds = [o["text"] for o in eng.generate(ku78_full_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)] if ku78_items else []
    ku78_rag_preds = [o["text"] for o in eng.generate(ku78_rag_prompts, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)] if ku78_items else []

    ku78_pw_by_seed: dict[int, list[str]] = {s: [] for s in seeds}
    ku78_w_bytes = 0
    ku78_raw_b = sum(36 * 2 * 8 * len(p) * 128 * 2 for p in ku78_prefs)
    ku78_c_secs = []
    for idx_k, (p_ids, w_list, q_suf) in enumerate(zip(ku78_prefs, ku78_wins, ku78_q_sufs)):
        for s_i, sd in enumerate(seeds):
            rec_k, ws_k = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model, p_ids,
                echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
                explicit_window_id_lists=w_list, hf_config=eng.model_runner.config.hf_config,
                sink_tokens=len(hdr_lme), candidate_ratios=(0.16, 0.34), rel_error_tol=0.032, polish_steps=14, seed=sd,
            )
            if s_i == 0:
                ku78_w_bytes += rec_k.total_weight_bytes()
                ku78_c_secs.append(sum(ws_k))
            eng.register_promoted_windowed_exp_field(1, rec_k, long_prefix_ids=p_ids, short_prefix_ids=[])
            out_k = eng.generate([p_ids + q_suf], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)[0]["text"]
            ku78_pw_by_seed[sd].append(out_k)
            eng.cpp_fast_engine.core.unregister_latent_slot(1)
            eng.latent_dir_registry.unregister_slot(1)

    def _eval_sop_all_arms(domain: str, suite: list[dict], p_ids: list[int], sufs: list[list[int]], spec: str, rag_ctxs: list[str], snap_p: list[str], fp8_p: list[str]) -> dict:
        eng.cpp_fast_engine.core.unregister_latent_slot(2)
        eng.latent_dir_registry.unregister_slot(2)
        full_ps = [p_ids + s for s in sufs]
        bare_ps = [sink_ids + tok.encode(f"=== CURRENT CASE FOR REVIEW ===\n{c['vignette']}\n\n{spec}", add_special_tokens=False) + chat_end_ids for c in suite]
        rag_ps = [sink_ids + tok.encode(rc, add_special_tokens=False) + s for rc, s in zip(rag_ctxs, sufs)]

        full_outs = [o["text"] for o in eng.generate(full_ps, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False)]
        bare_outs = [o["text"] for o in eng.generate(bare_ps, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False)]
        rag_outs = [o["text"] for o in eng.generate(rag_ps, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False)]

        def _sc(preds: list[str]) -> tuple[float, list[bool]]:
            fl = [bool(score_structured_sop_prediction(domain, pr, c["expected"])["strict_pass"]) for pr, c in zip(preds, suite)]
            return round(100.0 * sum(fl) / len(fl), 2), fl

        acc_full, fl_full = _sc(full_outs)
        acc_bare, fl_bare = _sc(bare_outs)
        acc_rag, fl_rag = _sc(rag_outs)
        acc_snap, fl_snap = _sc(snap_p)
        acc_fp8, fl_fp8 = _sc(fp8_p)

        seed_accs, seed_fls, comp_secs = [], [], []
        w_b = 0
        for sd in seeds:
            rec_d, ws_d = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model, p_ids,
                echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
                hf_config=eng.model_runner.config.hf_config,
                sink_tokens=len(sink_ids), window_size=1400,
                candidate_ratios=(0.18, 0.32, 0.48), rel_error_tol=0.028, polish_steps=22, seed=sd,
            )
            w_b = rec_d.total_weight_bytes()
            comp_secs.append(round(sum(ws_d), 2))
            eng.register_promoted_windowed_exp_field(2, rec_d, long_prefix_ids=p_ids, short_prefix_ids=[])
            pw_outs = [o["text"] for o in eng.generate(full_ps, SamplingParams(temperature=0.0, max_tokens=160), use_tqdm=False)]
            ac_s, fl_s = _sc(pw_outs)
            seed_accs.append(ac_s)
            seed_fls.append(fl_s)
            eng.cpp_fast_engine.core.unregister_latent_slot(2)
            eng.latent_dir_registry.unregister_slot(2)

        raw_b = 36 * 2 * 8 * len(p_ids) * 128 * 2
        return {
            "num_cases": len(suite),
            "prefix_tokens": len(p_ids),
            "pure_weight_mib": round(w_b / (1024**2), 2),
            "compression_vs_bf16": round(raw_b / max(1, w_b), 2),
            "compile_seconds_by_seed": comp_secs,
            "bare_0shot_acc_pct": acc_bare,
            "bge_large_rag_acc_pct": acc_rag,
            "snapkv_18pct_acc_pct": acc_snap,
            "fp8_e4m3_kv_acc_pct": acc_fp8,
            "full_bf16_kv_acc_pct": acc_full,
            "windowed_pure_weight_by_seed_acc_pct": {str(sd): ac for sd, ac in zip(seeds, seed_accs)},
            "windowed_pure_weight_mean_acc_pct": round(statistics.mean(seed_accs), 2),
            "windowed_pure_weight_std_acc_pct": round(statistics.pstdev(seed_accs), 2),
            "paired_mcnemar_p_seed42": {
                "vs_full_bf16_kv": round(exact_mcnemar_two_sided_p(seed_fls[0], fl_full)["two_sided_p"], 4),
                "vs_fp8_kv": round(exact_mcnemar_two_sided_p(seed_fls[0], fl_fp8)["two_sided_p"], 4),
                "vs_snapkv": round(exact_mcnemar_two_sided_p(seed_fls[0], fl_snap)["two_sided_p"], 4),
                "vs_bge_large_rag": round(exact_mcnemar_two_sided_p(seed_fls[0], fl_rag)["two_sided_p"], 4),
            },
        }

    med_res = _eval_sop_all_arms("med_triage", med200, med_pref, med_sufs, med_spec, med_rag_ctxs, med_snap15, med_fp8) if run_sop else None
    leg_res = _eval_sop_all_arms("legal_compliance", leg200, leg_pref, leg_sufs, leg_spec, leg_rag_ctxs, leg_snap15, leg_fp8) if run_sop else None

    # Judge all ku78 arms uniformly inside `eng`
    ku78_out_block = None
    if ku78_items:
        n_ku = len(ku78_items)

        def _judge_ku78(preds: list[str]) -> tuple[dict, list[bool], list[float]]:
            j_ps, f1s = [], []
            for orc, pr in zip(ku78_orcs, preds):
                f1s.append(compute_token_f1_and_containment(pr, orc["latest_answer"])["f1"])
                cand = extract_final_short_answer(pr)
                jp = (
                    f"<|im_start|>user\nJudge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
                    f"(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\n"
                    f"Question: {orc['question']}\nGold Answer: {orc['latest_answer']}\nCandidate Answer: {cand}\n"
                    f"Output ONLY `VERDICT: YES` or `VERDICT: NO`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
                j_ps.append(tok.encode(jp, add_special_tokens=False))
            outs = eng.generate(j_ps, SamplingParams(temperature=0.0, max_tokens=16), use_tqdm=False)
            fl = ["VERDICT: YES" in o["text"].upper() for o in outs]
            return {"hits": f"{sum(fl)}/{n_ku}", "acc_pct": round(100.0 * sum(fl) / n_ku, 2), "token_f1": round(sum(f1s) / n_ku, 4)}, fl, f1s

        sc_full, fl_full, f1_full = _judge_ku78(ku78_full_preds)
        sc_fp8, fl_fp8, f1_fp8 = _judge_ku78(ku78_fp8_preds)
        sc_snap, fl_snap, f1_snap = _judge_ku78(ku78_snap15_preds)
        sc_rag, fl_rag, f1_rag = _judge_ku78(ku78_rag_preds)
        pw_seed_scs, pw_seed_fls, pw_seed_f1s = {}, {}, {}
        for sd in seeds:
            sc_s, fl_s, f1_s = _judge_ku78(ku78_pw_by_seed[sd])
            pw_seed_scs[str(sd)] = sc_s
            pw_seed_fls[str(sd)] = fl_s
            pw_seed_f1s[str(sd)] = f1_s
        s_accs = [pw_seed_scs[str(sd)]["acc_pct"] for sd in seeds]
        ku78_out_block = {
            "num_items": n_ku,
            "compile_secs_list": [round(x, 2) for x in ku78_c_secs],
            "median_compile_seconds": round(statistics.median(ku78_c_secs), 2),
            "total_pure_weight_bytes": ku78_w_bytes,
            "total_raw_bf16_bytes": ku78_raw_b,
            "total_pure_weight_mib": round(ku78_w_bytes / (1024**2), 2),
            "compression_vs_bf16": round(ku78_raw_b / max(1, ku78_w_bytes), 2),
            "bge_large_top2_rag": sc_rag,
            "snapkv_15pct_matched_mem": sc_snap,
            "fp8_e4m3_kv_2x": sc_fp8,
            "full_bf16_kv": sc_full,
            "windowed_pure_weight_by_seed": pw_seed_scs,
            "windowed_pure_weight_mean_acc_pct": round(statistics.mean(s_accs), 2),
            "windowed_pure_weight_std_acc_pct": round(statistics.pstdev(s_accs), 2),
            "_flags": {"full": fl_full, "fp8": fl_fp8, "snap": fl_snap, "rag": fl_rag, "pw": pw_seed_fls},
            "_f1s": {"full": f1_full, "fp8": f1_fp8, "snap": f1_snap, "rag": f1_rag, "pw": pw_seed_f1s},
        }
    eng.exit()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "suite": "Suite 2A: Full Public LongMemEval (N=78) + MED200 + LEG200 Multi-Seed (42/137/2026) & Non-LoRA Baselines",
                "subpart": subpart,
                "public_longmemeval_ku78": ku78_out_block,
                "med200_clinical_dosing_n200_3seed": med_res,
                "leg200_legal_compliance_n200_3seed": leg_res,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# SUITE 3: Unanswerable Anti-Hallucination + `<think>` Long-Chain Reasoning + `gov_report` 512-tok Summarization
# =============================================================================
def run_s3_abstention_thinking_summary(qwen_path: str, data_dir: Path, repo_root: Path, out_json: Path, subpart: str = "all") -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import compile_tokens_to_windowed_exp_field_on_tinyvllm_model
    from tinyvllm.sampling_params import SamplingParams
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        MED_TASK_SUFFIX_SPEC,
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import _build_sealed_n200_eval_suite
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from experiments.hierarchical_cache_bench.real_world_mooncake_and_longbench_sota_showdown import official_longbench_qa_f1
    from experiments.hierarchical_cache_bench.three_blindspots_vllm026_fp8_abstention_summarization_study import exact_rouge_l_f1
    from experiments.hierarchical_cache_bench.v2_reviewer_controls_rag_ablation_llama31_study import _eval_snapkv_generic

    rounds, suites_100, trap_items = _build_8round_ledger_and_suites()
    lb_dir = data_dir / "data"
    qasper_rows = [json.loads(ln) for ln in (lb_dir / "qasper.jsonl").read_text("utf-8").splitlines() if ln.strip()][:100]
    gov_rows = [json.loads(ln) for ln in (lb_dir / "gov_report.jsonl").read_text("utf-8").splitlines() if ln.strip()][:40]

    # SnapKV-18% reference on gov_report & trap ledger before launching LLMEngine
    dev0 = torch.device("cuda:0")
    hf_tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True, local_files_only=True)
    hf_mod = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True).to(dev0).eval()
    sink_ids, chat_end_off = _chat_tokens_for_model(hf_tok, is_llama=False, enable_thinking=False)
    _, chat_end_think = _chat_tokens_for_model(hf_tok, is_llama=False, enable_thinking=True)
    stop_set = set()
    for se in (hf_tok.eos_token_id, getattr(getattr(hf_mod, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    pad_id = int(hf_tok.pad_token_id if hf_tok.pad_token_id is not None else sorted(stop_set)[0])
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=dev0)

    do_abs = subpart in ("all", "s3_abs")
    do_ts = subpart in ("all", "s3_think_sum")

    rnd_toks = [hf_tok.encode(("\n\n" if i > 0 else "") + r_t, add_special_tokens=False) for i, r_t in enumerate(rounds)]
    pref_8r = sink_ids + [t for r in rnd_toks for t in r]
    trap_sufs = [hf_tok.encode("\n\n" + q_t, add_special_tokens=False) + chat_end_off for q_t, _, _ in trap_items]
    snap_trap_preds = (
        _eval_snapkv_generic(hf_mod, hf_tok, pref_8r, trap_sufs, keep_ratio=0.16, obs_window=32, batch_size=20, max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=dev0)[0]
        if do_abs
        else []
    )

    gov_suf = hf_tok.encode("\n\nNow, write a one-page summary of the report.\n\nSummary:", add_special_tokens=False) + chat_end_off
    gov_prefs = []
    snap_gov_preds = []
    if do_ts:
        for r in gov_rows:
            c_ids = hf_tok.encode(f"You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{r['context']}", add_special_tokens=False)
            if len(sink_ids) + len(c_ids) > 28000:
                h = (28000 - len(sink_ids)) // 2
                c_ids = c_ids[:h] + c_ids[-h:]
            p_g = sink_ids + c_ids
            gov_prefs.append(p_g)
            sg_o, _ = _eval_snapkv_generic(hf_mod, hf_tok, p_g, [gov_suf], keep_ratio=0.18, obs_window=32, batch_size=1, max_new_tokens=512, pad_id=pad_id, stop_tensor=stop_tensor, device=dev0)
            snap_gov_preds.append(sg_o[0])

    del hf_mod
    gc.collect()
    torch.cuda.empty_cache()

    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        max_num_seqs=64,
        max_model_len=30720,
        max_num_batched_tokens=30720,
        gpu_memory_utilization=0.68,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=16,
        windowed_exp_field_neurons_per_slot_head=12288,
    )
    tok = eng.tokenizer
    echo_ids = tok.encode("\n\nRestate all key facts, findings, numbers, entities, and revisions:\n\n", add_special_tokens=False)
    gen_q_ids = tok.encode("\nExplain Python yield. Calculate 19 * 21. What is the capital of France?", add_special_tokens=False)

    # --- 3A.1 & 3A.2: Near-Miss Trap + Scientific `qasper` Abstention ---
    win_8r = [[t for r in rnd_toks[0:3] for t in r], [t for r in rnd_toks[3:6] for t in r], [t for r in rnd_toks[6:8] for t in r]]
    rec_8r, _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
        eng.model_runner.model, pref_8r,
        echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
        explicit_window_id_lists=win_8r, hf_config=eng.model_runner.config.hf_config,
        sink_tokens=len(sink_ids), candidate_ratios=(0.14, 0.28, 0.44), rel_error_tol=0.040, polish_steps=20,
    )
    res_3a_traps = None
    res_3a_qasper = None
    if do_abs:
        trap_full_ps = [pref_8r + s for s in trap_sufs]
        full_trap_preds = [o["text"] for o in eng.generate(trap_full_ps, SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)]
        eng.register_promoted_windowed_exp_field(1, rec_8r, long_prefix_ids=pref_8r, short_prefix_ids=[])
        pw_trap_preds = [o["text"] for o in eng.generate(trap_full_ps, SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)]

        def _score_traps(preds: list[str]) -> dict:
            u_ok, u_tot, fa, a_ok, a_tot = 0, 0, 0, 0, 0
            for pr, (_, is_unans, gold) in zip(preds, trap_items):
                p_up = pr.upper()
                said_unans = ("UNANSWERABLE" in p_up) or ("NOT EXIST" in p_up) or ("NOT MENTIONED" in p_up) or ("NOT IN THE LOG" in p_up)
                if is_unans:
                    u_tot += 1
                    u_ok += int(said_unans)
                else:
                    a_tot += 1
                    fa += int(said_unans)
                    a_ok += int((not said_unans) and (gold.lower() in pr.lower()))
            return {
                "unanswerable_40_abstention_acc_pct": round(100.0 * u_ok / u_tot, 2),
                "unanswerable_40_hallucination_rate_pct": round(100.0 * (1.0 - u_ok / u_tot), 2),
                "answerable_20_exact_acc_pct": round(100.0 * a_ok / a_tot, 2),
                "answerable_20_false_abstention_rate_pct": round(100.0 * fa / a_tot, 2),
            }

        res_3a_traps = {
            "snapkv_16pct": _score_traps(snap_trap_preds),
            "full_bf16_kv": _score_traps(full_trap_preds),
            "windowed_pure_weight": _score_traps(pw_trap_preds),
        }

        qas_hdr = "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\".\n\nArticle:\n"
        qas_full_p, qas_pw_p = [], []
        for r in qasper_rows:
            c_ids = tok.encode(qas_hdr + str(r["context"]), add_special_tokens=False)[:26000]
            p_q = sink_ids + c_ids
            s_q = tok.encode(f"\n\nQuestion: {r['input']}\nAnswer:", add_special_tokens=False) + chat_end_off
            eng.cpp_fast_engine.core.unregister_latent_slot(2)
            eng.latent_dir_registry.unregister_slot(2)
            qas_full_p.append(eng.generate([p_q + s_q], SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)[0]["text"])
            rec_q, _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model, p_q,
                echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
                hf_config=eng.model_runner.config.hf_config,
                sink_tokens=len(sink_ids), window_size=2200,
                candidate_ratios=(0.16, 0.28), rel_error_tol=0.045, polish_steps=12,
            )
            eng.register_promoted_windowed_exp_field(2, rec_q, long_prefix_ids=p_q, short_prefix_ids=[])
            qas_pw_p.append(eng.generate([p_q + s_q], SamplingParams(temperature=0.0, max_tokens=32), use_tqdm=False)[0]["text"])

        def _score_qasper(preds: list[str]) -> dict:
            f1s, u_ok, u_tot, fa, a_tot = [], 0, 0, 0, 0
            for pr, r in zip(preds, qasper_rows):
                gts = [str(a).strip() for a in r["answers"]]
                f1s.append(official_longbench_qa_f1(pr, gts))
                p_un = "unanswerable" in pr.lower()
                g_un = any(g.lower() == "unanswerable" for g in gts)
                if g_un:
                    u_tot += 1
                    u_ok += int(p_un)
                else:
                    a_tot += 1
                    fa += int(p_un)
            return {
                "overall_100_f1_pct": round(100.0 * sum(f1s) / len(f1s), 2),
                "unanswerable_abstention_acc_pct": round(100.0 * u_ok / max(1, u_tot), 2),
                "unanswerable_hallucination_rate_pct": round(100.0 * (1.0 - u_ok / max(1, u_tot)), 2),
                "answerable_false_abstention_rate_pct": round(100.0 * fa / max(1, a_tot), 2),
                "num_unanswerable": u_tot,
            }

        res_3a_qasper = {
            "full_bf16_kv": _score_qasper(qas_full_p),
            "windowed_pure_weight": _score_qasper(qas_pw_p),
        }

    # --- 3B & 3C: `enable_thinking=True` (`<think>`, `max_tokens=768`) + `gov_report` 512-tok Summarization ---
    res_3b_think = None
    res_3c_gov = None
    if do_ts:
        pairs_2hop = suites_100[3][1]
        eng.cpp_fast_engine.core.unregister_latent_slot(1)
        eng.latent_dir_registry.unregister_slot(1)
        think_2hop_ps = [pref_8r + tok.encode("\n\n" + q, add_special_tokens=False) + chat_end_think for q, _ in pairs_2hop]
        full_2hop_think_outs = eng.generate(think_2hop_ps, SamplingParams(temperature=0.0, max_tokens=768), use_tqdm=False)
        eng.register_promoted_windowed_exp_field(1, rec_8r, long_prefix_ids=pref_8r, short_prefix_ids=[])
        pw_2hop_think_outs = eng.generate(think_2hop_ps, SamplingParams(temperature=0.0, max_tokens=768), use_tqdm=False)

        ds_sop = build_and_verify_cross_domain_dataset()["public_bundle"]
        med_cases_20 = _build_sealed_n200_eval_suite("med_triage", {json.dumps(x["input"], sort_keys=True) for x in ds_sop["med_triage"]["seeds"]})[:20]
        leg_cases_20 = _build_sealed_n200_eval_suite("legal_compliance", {json.dumps(x["input"], sort_keys=True) for x in ds_sop["legal_compliance"]["seeds"]})[:20]

        def _run_sop_thinking(domain: str, cases: list[dict]) -> dict:
            eng.cpp_fast_engine.core.unregister_latent_slot(3)
            eng.latent_dir_registry.unregister_slot(3)
            man_t = ds_sop[domain]["sop_manual_text"]
            p_ids = sink_ids + tok.encode(man_t, add_special_tokens=False)
            spec_j = MED_TASK_SUFFIX_SPEC if domain == "med_triage" else LEGAL_TASK_SUFFIX_SPEC
            ps_th = [p_ids + tok.encode(f"\n\n=== CURRENT CASE FOR REVIEW ===\n{c['vignette']}\n\n{spec_j}", add_special_tokens=False) + chat_end_think for c in cases]
            f_outs = eng.generate(ps_th, SamplingParams(temperature=0.0, max_tokens=768), use_tqdm=False)
            rec_m, _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model, p_ids, echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
                hf_config=eng.model_runner.config.hf_config, sink_tokens=len(sink_ids), window_size=1400,
                candidate_ratios=(0.18, 0.32, 0.48), rel_error_tol=0.028, polish_steps=20,
            )
            eng.register_promoted_windowed_exp_field(3, rec_m, long_prefix_ids=p_ids, short_prefix_ids=[])
            p_outs = eng.generate(ps_th, SamplingParams(temperature=0.0, max_tokens=768), use_tqdm=False)

            def _sc_t(outs):
                fl = []
                lens = []
                for o, c in zip(outs, cases):
                    lens.append(len(o["token_ids"]))
                    txt = o["text"].split("</think>")[-1] if "</think>" in o["text"] else o["text"]
                    fl.append(bool(score_structured_sop_prediction(domain, txt, c["expected"])["strict_pass"]))
                return round(100.0 * sum(fl) / len(fl), 2), round(statistics.mean(lens), 1), fl

            fa, fln, f_fl = _sc_t(f_outs)
            pa, pln, p_fl = _sc_t(p_outs)
            return {
                "full_bf16_kv_thinking_acc_pct": fa,
                "full_bf16_kv_mean_gen_tokens": fln,
                "windowed_pure_weight_thinking_acc_pct": pa,
                "windowed_pure_weight_mean_gen_tokens": pln,
                "mcnemar_p": round(exact_mcnemar_two_sided_p(p_fl, f_fl)["two_sided_p"], 4),
            }

        med_think = _run_sop_thinking("med_triage", med_cases_20)
        leg_think = _run_sop_thinking("legal_compliance", leg_cases_20)
        f_2h_fl = [g.lower() in (o["text"].split("</think>")[-1] if "</think>" in o["text"] else o["text"]).lower() for o, (_, g) in zip(full_2hop_think_outs, pairs_2hop)]
        p_2h_fl = [g.lower() in (o["text"].split("</think>")[-1] if "</think>" in o["text"] else o["text"]).lower() for o, (_, g) in zip(pw_2hop_think_outs, pairs_2hop)]
        res_3b_think = {
            "cross_round_2hop_override_n20": {
                "full_bf16_kv_acc_pct": round(100.0 * sum(f_2h_fl) / 20.0, 2),
                "full_bf16_kv_mean_gen_tokens": round(statistics.mean(len(o["token_ids"]) for o in full_2hop_think_outs), 1),
                "windowed_pure_weight_acc_pct": round(100.0 * sum(p_2h_fl) / 20.0, 2),
                "windowed_pure_weight_mean_gen_tokens": round(statistics.mean(len(o["token_ids"]) for o in pw_2hop_think_outs), 1),
                "mcnemar_p": round(exact_mcnemar_two_sided_p(p_2h_fl, f_2h_fl)["two_sided_p"], 4),
            },
            "med_sop_boundary_n20": med_think,
            "legal_sop_boundary_n20": leg_think,
        }

        gov_full_p, gov_pw_p = [], []
        gov_w_bytes, gov_raw_b = 0, 0
        for p_g, r in zip(gov_prefs, gov_rows):
            eng.cpp_fast_engine.core.unregister_latent_slot(2)
            eng.latent_dir_registry.unregister_slot(2)
            gov_raw_b += 36 * 2 * 8 * len(p_g) * 128 * 2
            gov_full_p.append(eng.generate([p_g + gov_suf], SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=False)[0]["text"])
            rec_g, _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model, p_g, echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
                hf_config=eng.model_runner.config.hf_config, sink_tokens=len(sink_ids), window_size=2600,
                candidate_ratios=(0.16, 0.28), rel_error_tol=0.045, polish_steps=12,
            )
            gov_w_bytes += rec_g.total_weight_bytes()
            eng.register_promoted_windowed_exp_field(2, rec_g, long_prefix_ids=p_g, short_prefix_ids=[])
            gov_pw_p.append(eng.generate([p_g + gov_suf], SamplingParams(temperature=0.0, max_tokens=512), use_tqdm=False)[0]["text"])

        def _rouge(preds: list[str]) -> float:
            return round(100.0 * statistics.mean(exact_rouge_l_f1(p, r["answers"]) for p, r in zip(preds, gov_rows)), 2)

        res_3c_gov = {
            "mean_prefix_tokens": round(statistics.mean(len(x) for x in gov_prefs), 1),
            "compression_vs_bf16": round(gov_raw_b / max(1, gov_w_bytes), 2),
            "snapkv_18pct_rouge_l": _rouge(snap_gov_preds),
            "full_bf16_kv_rouge_l": _rouge(gov_full_p),
            "windowed_pure_weight_rouge_l": _rouge(gov_pw_p),
        }

    eng.exit()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "suite": "Suite 3: Unanswerable Anti-Hallucination + <think> Long-Chain Reasoning + gov_report 512-Token Summarization",
                "subpart": subpart,
                "3a_near_miss_entity_trap_audit_n60": res_3a_traps,
                "3a_scientific_qasper_abstention_n100": res_3a_qasper,
                "3b_enable_thinking_long_chain_768tok": res_3b_think,
                "3c_gov_report_full_summarization_512tok_n40": res_3c_gov,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=("s1_cross_arch_moe", "s2a_ku78_med_leg_3seed", "s3_abstention_thinking_summary"))
    ap.add_argument("--subpart", default="all", choices=("all", "llama", "moe", "ku78_0", "ku78_1", "sop", "s3_abs", "s3_think_sum"))
    ap.add_argument("--qwen-path", required=True)
    ap.add_argument("--llama-path", default="")
    ap.add_argument("--moe-path", default="")
    ap.add_argument("--bge-path", default="")
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_p = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.worker == "s1_cross_arch_moe":
        run_s1_cross_arch_moe(args.llama_path, args.moe_path, args.qwen_path, repo_p, out_p, subpart=args.subpart)
    elif args.worker == "s2a_ku78_med_leg_3seed":
        run_s2a_ku78_med_leg_3seed(args.qwen_path, args.bge_path, repo_p, out_p, subpart=args.subpart)
    elif args.worker == "s3_abstention_thinking_summary":
        run_s3_abstention_thinking_summary(args.qwen_path, Path(args.data_dir), repo_p, out_p, subpart=args.subpart)


if __name__ == "__main__":
    main()
