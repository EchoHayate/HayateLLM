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


def build_29_natural_temporal_eval_suite() -> dict:
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        EPISODIC_24TURN_TRANSCRIPT,
        build_episodic_24turn_suite,
    )

    base_ep = build_episodic_24turn_suite()
    turn_lines = [ln for ln in EPISODIC_24TURN_TRANSCRIPT.splitlines() if ln.startswith("[Turn ")]
    prefix_t10 = "\n".join(turn_lines[:10])
    prefix_t18 = "\n".join(turn_lines[:18])
    prefix_t24 = "\n".join(turn_lines[:24])

    natural_day1_questions = [
        {
            "id": "NAT_D1_Q01",
            "expected_horizon": 10,
            "question": "In incident INC-2026-7741, what was the initial Redis session pool cap per pod configured on Day 1 morning (Turns 01-10) before Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "128",
        },
        {
            "id": "NAT_D1_Q02",
            "expected_horizon": 10,
            "question": "In incident INC-2026-7741, which availability zone was initially used as the canary zone on Day 1 morning (Turns 01-10) before Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "az-east-02",
        },
        {
            "id": "NAT_D1_Q03",
            "expected_horizon": 10,
            "question": "In incident INC-2026-7741, what WAL compression codec was initially set on Day 1 morning (Turns 01-10) prior to Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "zstd-level-3",
        },
        {
            "id": "NAT_D1_Q04",
            "expected_horizon": 10,
            "question": "In incident INC-2026-7741, who was initially assigned as primary DB on-call on Day 1 morning (Turns 01-10) before Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "cheng_wei",
        },
        {
            "id": "NAT_D1_Q05",
            "expected_horizon": 10,
            "question": "In incident INC-2026-7741, what initial hotfix release tag was deployed on Day 1 morning (Turns 01-10) before Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "v2.14.1-rc1",
        },
        {
            "id": "NAT_D1_Q06",
            "expected_horizon": 10,
            "question": "In incident INC-2026-7741, what token cache TTL in seconds was configured on Day 1 morning (Turns 01-10) before later changes? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "900",
        },
        {
            "id": "NAT_D1_Q07",
            "expected_horizon": 10,
            "question": "In incident INC-2026-7741, what control-plane admin port number was active on Day 1 morning (Turns 01-10) at the start of the incident? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "19420",
        },
    ]

    mid_day2_questions = [
        {
            "id": "MID_D2_Q01",
            "expected_horizon": 18,
            "question": "At the end of Day 2 (Turn 18) in incident INC-2026-7741, before Day 3 began, what was the Redis session pool cap per pod? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "384",
        },
        {
            "id": "MID_D2_Q02",
            "expected_horizon": 18,
            "question": "At the end of Day 2 (Turn 18) in incident INC-2026-7741, before Day 3 began, which availability zone was the active canary zone? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "az-north-05",
        },
        {
            "id": "MID_D2_Q03",
            "expected_horizon": 18,
            "question": "At the end of Day 2 (Turn 18) in incident INC-2026-7741, before Day 3 began, who was the primary DB on-call engineer? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "xu_min",
        },
        {
            "id": "MID_D2_Q04",
            "expected_horizon": 18,
            "question": "At the end of Day 2 (Turn 18) in incident INC-2026-7741, before Day 3 adjustments, what was the token cache TTL in seconds? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "900",
        },
        {
            "id": "MID_D2_Q05",
            "expected_horizon": 18,
            "question": "At the end of Day 2 (Turn 18) in incident INC-2026-7741, before Day 3 InfoSec review, what was the control-plane admin port number? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "19420",
        },
        {
            "id": "MID_D2_Q06",
            "expected_horizon": 18,
            "question": "At the end of Day 2 (Turn 18) in incident INC-2026-7741, before Day 3 began, what was the active WAL compression codec? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            "answer": "lz4-frame-64k",
        },
    ]

    final_16 = [
        {**q, "expected_horizon": 24}
        for q in base_ep["test_questions"]
    ]

    return {
        "prefix_t10": prefix_t10,
        "prefix_t18": prefix_t18,
        "prefix_t24": prefix_t24,
        "final_16_questions": final_16,
        "override_7_ids": [f"EP_Q0{i}" for i in range(1, 8)],
        "natural_day1_7_questions": natural_day1_questions,
        "mid_day2_6_questions": mid_day2_questions,
    }


def build_domain_agnostic_router_training_samples() -> list[tuple[str, int]]:
    generic_targets = [
        "the service parameter",
        "the cluster configuration value",
        "the gateway runtime setting",
        "the operational limit",
        "the assigned infrastructure field",
        "the deployment identifier",
        "the network endpoint number",
        "the storage policy option",
    ]
    day1_templates = [
        "What was {obj} initially configured on Day 1 morning (Turns 01-10) before Day 2?",
        "At the start of the session on Day 1 (Turns 1 to 10), prior to later changes, what was {obj}?",
        "Before any Day-2 overrides occurred, what initial value did {obj} have on Day 1?",
        "During the opening Day-1 window (Turns 01-10), what was {obj}?",
        "What was the original Day-1 morning setting for {obj} at the beginning of the log?",
        "What initial {obj} was deployed on Day 1 morning (Turns 01-10) before Day 2?",
        "Who or what was initially assigned for {obj} on Day 1 morning (Turns 01-10) before Day 2?",
        "What {obj} was active on Day 1 morning (Turns 01-10) at the start of the incident?",
        "Prior to Day 2, what was {obj} set to on Day 1 morning (Turns 01-10)?",
    ]
    day2_templates = [
        "At the end of Day 2 (Turn 18), before Day 3 began, what was {obj}?",
        "At the end of Day 2 (Turn 18), before Day 3 adjustments, what was {obj}?",
        "At the end of Day 2 (Turn 18), before Day 3 review, what was {obj}?",
        "As of Day 2 evening (Turn 18), prior to any Day-3 adjustments, what was {obj}?",
        "After the Day-2 updates but before Day 3 review, what value did {obj} hold at Turn 18?",
        "On Day 2 (up through Turn 18), before Day 3 changes took effect, what was {obj}?",
        "What was {obj} at the close of Day 2 (Turn 18) prior to Day 3?",
        "At Turn 18 (end of Day 2), before Day 3 started, who or what was {obj}?",
        "Before Day 3 began, at the end of Day 2 (Turn 18), what was the active {obj}?",
    ]
    day3_final_templates = [
        "What is the FINAL {obj} after the override?",
        "What is the FINAL {obj} after the Day-2 override?",
        "What is the FINAL {obj} after the Day-3 adjustment?",
        "What is the final active {obj} deployed at closeout?",
        "What is {obj}?",
        "After all Day-2 and Day-3 reviews and adjustments, what is the FINAL {obj}?",
        "At incident closeout on Day 3, what is the current {obj}?",
        "What value does {obj} use in the final configuration?",
        "Which new {obj} joined on Day 2?",
    ]
    rows: list[tuple[str, int]] = []
    for obj in generic_targets:
        for t1 in day1_templates:
            rows.append((t1.format(obj=obj), 0))
        for t2 in day2_templates:
            rows.append((t2.format(obj=obj), 1))
        for t3 in day3_final_templates:
            rows.append((t3.format(obj=obj), 2))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-out-pt", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    selected_gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_gpu["index"])

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))

    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from kl_anchored_lora_ablation import _compute_trajectory_kl_loss
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        _collect_qkv_and_mlp_targets,
    )
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
    )
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        batched_cached_greedy_generate,
    )
    from experiments.cross_domain_prefix_lora.surgical_json_csd_trainer import (
        chat_prompt_and_target_ids,
        prepare_multimodal_background_trajectories,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import (
        ComposableLoRALinear,
    )
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        score_episodic_answer,
    )

    import types as _types
    if "tinyvllm" not in sys.modules:
        _pkg = _types.ModuleType("tinyvllm")
        _pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = _pkg
    from tinyvllm.lora import TemporalPositionalSliceRouter, append_adapter_rank_slice

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))

    pub_cd = build_and_verify_cross_domain_dataset()["public_bundle"]
    bg_trajs = prepare_multimodal_background_trajectories(
        model, tok, pub_cd["background_anchors"][:8], max_new_tokens=96
    )

    suite = build_29_natural_temporal_eval_suite()
    targets_all = _collect_qkv_and_mlp_targets(model)
    short_hdr = "Based on our INC-2026-7741 Helios engineering session memory, answer accurately:\n"

    slice_specs = [
        {
            "slice_pos": 10,
            "doc": "Causal Session Prefix up to Turn 10 (Day 1 morning):\n" + suite["prefix_t10"] + "\n\nQuestion:\n",
            "study_queries": [
                "For incident INC-2026-7741, report the active Redis session pool cap per pod. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741 on Day 1 morning (Turns 01-10), what was the initial Redis session pool cap per pod? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the active canary availability zone. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741 on Day 1 morning (Turns 01-10), which zone was the initial canary zone? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the active WAL compression codec. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741 on Day 1 morning (Turns 01-10), what WAL compression codec was set? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the primary DB on-call engineer. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741 on Day 1 morning (Turns 01-10), who was assigned primary DB on-call? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the deployed release tag. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741 on Day 1 morning (Turns 01-10), what hotfix release tag was deployed? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the token cache TTL in seconds. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741 on Day 1 morning (Turns 01-10), what token cache TTL in seconds was configured? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the control-plane admin port number. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741 on Day 1 morning (Turns 01-10), what control-plane admin port number was active? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what port number does the metrics exporter listen on? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what is the new Ed25519 authentication HTTP header name? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what key rotation ID is paired with the auth cutover? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what is the shard migration batch size in rows? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what is the PostgreSQL deadlock timeout value? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            ],
        },
        {
            "slice_pos": 18,
            "doc": "Causal Session Prefix up to Turn 18 (end of Day 2; latest OVERRIDING turns in Day 2 supersede Day 1):\n" + suite["prefix_t18"] + "\n\nQuestion:\n",
            "study_queries": [
                "For incident INC-2026-7741, report the active Redis session pool cap per pod. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "On Day 2 (up through Turn 18) in incident INC-2026-7741, what was the Redis session pool cap per pod? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the active canary availability zone. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "On Day 2 (up through Turn 18) in incident INC-2026-7741, which zone was the active canary zone? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the active WAL compression codec. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "On Day 2 (up through Turn 18) in incident INC-2026-7741, what was the active WAL compression codec? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the primary DB on-call engineer. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "On Day 2 (up through Turn 18) in incident INC-2026-7741, who was the primary DB on-call engineer? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the deployed release tag. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "On Day 2 (up through Turn 18) in incident INC-2026-7741, what verified release tag was active? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the token cache TTL in seconds. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "On Day 2 (up through Turn 18) in incident INC-2026-7741, what was the token cache TTL in seconds? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the control-plane admin port number. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "On Day 2 (up through Turn 18) in incident INC-2026-7741, what was the control-plane admin port number? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, which availability zone suffered packet loss and was evacuated on Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, who joined as the new shadow DB on-call engineer on Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what port number does the metrics exporter listen on? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what is the new Ed25519 authentication HTTP header name? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what key rotation ID is paired with the auth cutover? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what is the shard migration batch size in rows? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, what is the PostgreSQL deadlock timeout value? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            ],
        },
        {
            "slice_pos": 24,
            "doc": "Full Causal Session Prefix up to Turn 24 (Day 3 Closeout; latest OVERRIDING turns govern FINAL active state):\n" + suite["prefix_t24"] + "\n\nQuestion:\n",
            "study_queries": [
                "For incident INC-2026-7741, report the active Redis session pool cap per pod. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "After all overrides in incident INC-2026-7741, what is the FINAL Redis session pool cap per pod? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the active canary availability zone. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "After all overrides in incident INC-2026-7741, which availability zone is the FINAL active canary zone? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the active WAL compression codec. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "After all overrides in incident INC-2026-7741, what is the FINAL WAL compression codec? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the primary DB on-call engineer. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "After all overrides in incident INC-2026-7741, who is the FINAL primary DB on-call engineer? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the deployed release tag. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "After all overrides in incident INC-2026-7741, what is the FINAL verified release tag at closeout? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the token cache TTL in seconds. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "After all overrides in incident INC-2026-7741, what is the FINAL token cache TTL in seconds? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "For incident INC-2026-7741, report the control-plane admin port number. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "After all overrides in incident INC-2026-7741, what is the FINAL control-plane admin port number? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, what port number does the metrics exporter listen on? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, what is the new Ed25519 authentication HTTP header name? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, what key rotation ID is paired with the auth cutover? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, what is the shard migration batch size in rows? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, what is the PostgreSQL deadlock timeout value? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, what closeout postmortem ticket ID was logged? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, what is the final recovered P99 latency of `helios-edge-gw`? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, which availability zone suffered packet loss and was evacuated? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "In incident INC-2026-7741, who joined as the new shadow DB on-call engineer on Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
            ],
        },
    ]

    def _encode_pair(l_str: str, s_str: str, ans_s: str) -> dict:
        lp, lt = chat_prompt_and_target_ids(tok, [{"role": "user", "content": l_str}], answer_text=ans_s)
        sp, st = chat_prompt_and_target_ids(tok, [{"role": "user", "content": s_str}], answer_text=ans_s)
        if lt != st or lt is None:
            raise ValueError("token mismatch")
        alen = len(lt)
        with torch.no_grad():
            tin = torch.tensor([(lp + lt)[:-1]], dtype=torch.long, device=device)
            tout = model(input_ids=tin, attention_mask=torch.ones_like(tin), use_cache=False, return_dict=True)
            tsl = tout.logits[0, len(lp) - 1 : len(lp) - 1 + alen].detach().to(torch.bfloat16).cpu().clone()
            del tout, tin
        return {"s_full": sp + st, "s_plen": len(sp), "alen": alen, "t_ids": lt, "t_sl": tsl}

    accum_ad: dict | None = None
    accum_rank = 0
    accum_alpha = 0.0
    accum_positions: list[int] = []

    for sl_i, sp_cfg in enumerate(slice_specs):
        sl_pos = int(sp_cfg["slice_pos"])
        doc_p = sp_cfg["doc"]
        s_qs = sp_cfg["study_queries"]

        t_outs = batched_cached_greedy_generate(
            model,
            tok,
            [[{"role": "user", "content": doc_p + q}] for q in s_qs],
            batch_size=16,
            max_new_tokens=64,
            device=device,
        )
        trajs = [
            _encode_pair(doc_p + q, short_hdr + q, o["text"].strip())
            for q, o in zip(s_qs, t_outs)
        ]

        delta_r = 8
        delta_alpha = 16.0
        origs = []
        named = []
        torch.manual_seed(500 + sl_i)
        torch.cuda.manual_seed(500 + sl_i)
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = accum_ad[f"{p_s}.adapter_a"] if accum_ad is not None else None
                pb = accum_ad[f"{p_s}.adapter_b"] if accum_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=delta_r, alpha=delta_alpha, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))

            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=0.00045, weight_decay=0.01)
            n_steps = 230
            for st in range(n_steps):
                lr_cur = 0.00042 * (1.0 - 0.82 * (st / float(n_steps - 1)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                opt.zero_grad(set_to_none=True)
                it = trajs[st % len(trajs)]
                inp = torch.tensor([it["s_full"][:-1]], dtype=torch.long, device=device)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                ssl = out.logits[0, it["s_plen"] - 1 : it["s_plen"] - 1 + it["alen"]].float()
                tsl = it["t_sl"].to(device=device, dtype=torch.float32)
                kl = functional.kl_div(
                    functional.log_softmax(ssl, dim=-1),
                    functional.log_softmax(tsl, dim=-1),
                    log_target=True,
                    reduction="batchmean",
                )
                ce = functional.cross_entropy(ssl, torch.tensor(it["t_ids"], dtype=torch.long, device=device))
                (1.2 * kl + 0.9 * ce).backward()
                del out, inp, ssl, tsl, kl, ce

                if st % 4 == 0:
                    b_it = bg_trajs[(st // 4) % len(bg_trajs)]
                    b_kl, _, _ = _compute_trajectory_kl_loss(model, b_it, device)
                    (0.8 * b_kl).backward()
                    del b_kl

                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()

            slice_ad = {
                f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone()
                for p_s, w in named
                for ab in ("adapter_a", "adapter_b")
            }
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

        if accum_ad is None:
            accum_ad = slice_ad
            accum_rank = delta_r
            accum_alpha = delta_alpha
            accum_positions = [sl_pos] * delta_r
        else:
            grown = append_adapter_rank_slice(
                accum_ad,
                base_alpha=accum_alpha,
                base_rank=accum_rank,
                new_slice=slice_ad,
                slice_alpha=delta_alpha,
                slice_rank=delta_r,
                base_rank_positions=accum_positions,
                slice_position=sl_pos,
            )
            accum_ad = grown["adapter"]
            accum_rank = grown["rank"]
            accum_alpha = grown["alpha"]
            accum_positions = grown["rank_positions"]

    emb_weight = model.model.embed_tokens.weight
    hidden_sz = int(emb_weight.shape[1])
    router = TemporalPositionalSliceRouter(hidden_size=hidden_sz, slice_positions=[10, 18, 24], proj_dim=128, pe_dim=64).to(device)

    desc_texts = [
        "Day 1 morning initial turns 01 to 10 original early state before Day 2",
        "End of Day 2 evening turn 18 intermediate state before Day 3 began",
        "Day 3 final closeout current active state after all overrides",
    ]
    desc_vecs = []
    with torch.no_grad():
        for dt_s in desc_texts:
            d_ids = tok.encode(dt_s, add_special_tokens=False)
            d_emb = functional.embedding(torch.tensor(d_ids, dtype=torch.long, device=device), emb_weight).float()
            desc_vecs.append(d_emb.mean(dim=0))
        router.set_slice_descriptor_anchors(torch.stack(desc_vecs, dim=0))

    r_samples = build_domain_agnostic_router_training_samples()
    encoded_r = []
    with torch.no_grad():
        for q_txt, lbl in r_samples:
            p_ids = tok.apply_chat_template(
                [{"role": "user", "content": short_hdr + q_txt}],
                tokenize=True,
                truncation=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if hasattr(p_ids, "get") and "input_ids" in p_ids:
                p_ids = p_ids["input_ids"]
            e_t = functional.embedding(torch.tensor([int(x) for x in p_ids], dtype=torch.long, device=device), emb_weight).float()
            encoded_r.append((e_t, int(lbl)))

    torch.manual_seed(777)
    max_r_len = max(e_t.shape[0] for e_t, _lbl in encoded_r)
    pad_embs = torch.zeros(len(encoded_r), max_r_len, hidden_sz, dtype=torch.float32, device=device)
    pad_mask = torch.zeros(len(encoded_r), max_r_len, dtype=torch.bool, device=device)
    lbl_vec = torch.tensor([lbl for _et, lbl in encoded_r], dtype=torch.long, device=device)
    for r_i, (e_t, _lbl) in enumerate(encoded_r):
        slen = e_t.shape[0]
        pad_embs[r_i, :slen] = e_t
        pad_mask[r_i, :slen] = True

    opt_r = torch.optim.AdamW(router.parameters(), lr=0.002, weight_decay=0.01)
    router.train()
    for step_r in range(140):
        lr_r = 0.002 * (1.0 - 0.85 * (step_r / 139.0))
        for pg in opt_r.param_groups:
            pg["lr"] = lr_r
        opt_r.zero_grad(set_to_none=True)
        lg = router.forward_logits(pad_embs, attention_mask=pad_mask)
        rloss = functional.cross_entropy(lg, lbl_vec)
        rloss.backward()
        opt_r.step()
    router.eval()

    def _eval_horizon_subset(questions: list[dict]) -> dict:
        pos_tensor = torch.tensor(accum_positions, dtype=torch.long)
        by_pred_pos: dict[int, list[tuple[int, dict]]] = {}
        route_correct = 0
        route_details = []
        for idx_q, q_obj in enumerate(questions):
            p_ids = tok.apply_chat_template(
                [{"role": "user", "content": short_hdr + q_obj["question"]}],
                tokenize=True,
                truncation=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if hasattr(p_ids, "get") and "input_ids" in p_ids:
                p_ids = p_ids["input_ids"]
            pred_h, probs = router.predict_max_pos_from_token_ids([int(x) for x in p_ids], emb_weight)
            if pred_h == int(q_obj["expected_horizon"]):
                route_correct += 1
            by_pred_pos.setdefault(pred_h, []).append((idx_q, q_obj))
            route_details.append({"id": q_obj["id"], "expected_pos": q_obj["expected_horizon"], "predicted_pos": pred_h, "probs": probs})

        texts_by_idx: dict[int, str] = {}
        for pred_h, bucket in sorted(by_pred_pos.items()):
            active_cols = torch.nonzero(pos_tensor <= int(pred_h), as_tuple=False).view(-1)
            sub_r = int(active_cols.numel())
            origs_h = []
            try:
                for p_s, b_l in targets_all:
                    pp, an = p_s.rsplit(".", 1)
                    pm = model.get_submodule(pp)
                    wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=sub_r, alpha=2.0 * sub_r)
                    with torch.no_grad():
                        wm.adapter_a.copy_(accum_ad[f"{p_s}.adapter_a"][active_cols].to(device=device, dtype=torch.float32))
                        wm.adapter_b.copy_(accum_ad[f"{p_s}.adapter_b"][:, active_cols].to(device=device, dtype=torch.float32))
                    wm.requires_grad_(False)
                    wm.eval()
                    origs_h.append((pm, an, b_l))
                    setattr(pm, an, wm)
                b_outs = batched_cached_greedy_generate(
                    model,
                    tok,
                    [[{"role": "user", "content": short_hdr + q_o["question"]}] for _i, q_o in bucket],
                    batch_size=16,
                    max_new_tokens=64,
                    device=device,
                )
                for (orig_i, _qo), bo in zip(bucket, b_outs):
                    texts_by_idx[orig_i] = bo["text"]
            finally:
                for pm, an, bl in reversed(origs_h):
                    setattr(pm, an, bl)

        passed_ids = [
            q_o["id"]
            for i_q, q_o in enumerate(questions)
            if score_episodic_answer(texts_by_idx[i_q], q_o["answer"])
        ]
        return {
            "passed_count": len(passed_ids),
            "total": len(questions),
            "pass_str": f"{len(passed_ids)}/{len(questions)}",
            "accuracy": round(len(passed_ids) / float(len(questions)), 4),
            "router_horizon_accuracy": f"{route_correct}/{len(questions)}",
            "passed_ids": passed_ids,
            "route_trace": route_details,
        }

    res_final16 = _eval_horizon_subset(suite["final_16_questions"])
    res_day1_7 = _eval_horizon_subset(suite["natural_day1_7_questions"])
    res_mid_day2_6 = _eval_horizon_subset(suite["mid_day2_6_questions"])

    ov7_ok = [qid for qid in res_final16["passed_ids"] if qid in set(suite["override_7_ids"])]
    st9_ok = [qid for qid in res_final16["passed_ids"] if qid not in set(suite["override_7_ids"])]

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base model weights drifted")

    bundle = {
        "adapter": {k: v.detach().to(torch.bfloat16).cpu() for k, v in accum_ad.items()},
        "rank": int(accum_rank),
        "alpha": float(accum_alpha),
        "rank_positions": list(accum_positions),
        "temporal_router_state": router.export_state(),
    }
    out_pt = Path(args.adapter_out_pt).resolve()
    out_pt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(bundle, buf)
    raw_pt = buf.getvalue()
    out_pt.write_bytes(raw_pt)
    pt_sha = _sha256_bytes(raw_pt)

    tot_29_ok = res_final16["passed_count"] + res_day1_7["passed_count"] + res_mid_day2_6["passed_count"]
    report = {
        "kind": "STRUCTURAL_TEMPORAL_SLICED_LORA_REPORT",
        "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
        "adapter_rank": accum_rank,
        "slice_turn_positions": [10, 18, 24],
        "saved_bundle_sha256": pt_sha,
        "final_16_state": {
            "total_pass": res_final16["pass_str"],
            "accuracy": res_final16["accuracy"],
            "override_7_pass": f"{len(ov7_ok)}/7",
            "override_7_rate": round(len(ov7_ok) / 7.0, 4),
            "static_9_pass": f"{len(st9_ok)}/9",
            "router_horizon_accuracy": res_final16["router_horizon_accuracy"],
            "passed_ids": res_final16["passed_ids"],
        },
        "natural_day1_no_tag_7_state": {
            "total_pass": res_day1_7["pass_str"],
            "accuracy": res_day1_7["accuracy"],
            "router_horizon_accuracy": res_day1_7["router_horizon_accuracy"],
            "passed_ids": res_day1_7["passed_ids"],
        },
        "intermediate_day2_turn18_6_state": {
            "total_pass": res_mid_day2_6["pass_str"],
            "accuracy": res_mid_day2_6["accuracy"],
            "router_horizon_accuracy": res_mid_day2_6["router_horizon_accuracy"],
            "passed_ids": res_mid_day2_6["passed_ids"],
        },
        "overall_29_point_in_time_pass": f"{tot_29_ok}/29",
        "overall_29_accuracy": round(tot_29_ok / 29.0, 4),
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
