from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _select_idle_a100() -> dict:
    gpu_csv = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,memory.free,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    apps_csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = {ln.split(",")[0].strip() for ln in apps_csv.splitlines() if ln.strip()}
    for ln in gpu_csv.splitlines():
        cols = [seg.strip() for seg in ln.split(",")]
        if len(cols) != 5:
            continue
        idx_s, uuid_s, name_s, free_s, used_s = cols
        if "A100" in name_s and uuid_s not in busy and int(free_s) >= 65536 and int(used_s) <= 512:
            return {"index": int(idx_s), "name": name_s, "free_mib": int(free_s), "used_mib": int(used_s)}
    raise RuntimeError("No idle A100 80GB GPU available")


def build_temporal_override_dataset() -> dict:
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        EPISODIC_24TURN_TRANSCRIPT,
        build_episodic_24turn_suite,
    )

    base_ep = build_episodic_24turn_suite()
    lines = [ln for ln in EPISODIC_24TURN_TRANSCRIPT.splitlines() if ln.startswith("[Turn ")]
    chunk_day1 = "\n".join(lines[:10])
    chunk_day2 = "\n".join(lines[10:18])
    chunk_day3 = "\n".join(lines[18:])

    day1_initial_audit_questions = [
        ("HIST_Q01", "[Timeline=INITIAL_DAY1] In incident INC-2026-7741, what was the INITIAL Day-1 Redis session pool cap per pod BEFORE the Day-2 override? Output ONLY `FINAL_ANSWER: <exact_value>`.", "128"),
        ("HIST_Q02", "[Timeline=INITIAL_DAY1] In incident INC-2026-7741, which availability zone was the INITIAL Day-1 canary zone BEFORE packet-loss evacuation? Output ONLY `FINAL_ANSWER: <exact_value>`.", "az-east-02"),
        ("HIST_Q03", "[Timeline=INITIAL_DAY1] In incident INC-2026-7741, what was the INITIAL Day-1 WAL compression codec BEFORE switching on Day 2? Output ONLY `FINAL_ANSWER: <exact_value>`.", "zstd-level-3"),
        ("HIST_Q04", "[Timeline=INITIAL_DAY1] In incident INC-2026-7741, who was the INITIAL Day-1 primary DB on-call engineer BEFORE the Day-2 staffing change? Output ONLY `FINAL_ANSWER: <exact_value>`.", "cheng_wei"),
        ("HIST_Q05", "[Timeline=INITIAL_DAY1] In incident INC-2026-7741, what was the INITIAL Day-1 hotfix release tag BEFORE it was aborted? Output ONLY `FINAL_ANSWER: <exact_value>`.", "v2.14.1-rc1"),
        ("HIST_Q06", "[Timeline=INITIAL_DAY1] In incident INC-2026-7741, what was the INITIAL Day-1 token cache TTL in seconds BEFORE the Day-3 reduction? Output ONLY `FINAL_ANSWER: <exact_value>`.", "900"),
        ("HIST_Q07", "[Timeline=INITIAL_DAY1] In incident INC-2026-7741, what was the INITIAL Day-1 control-plane admin port BEFORE InfoSec blocked it? Output ONLY `FINAL_ANSWER: <exact_value>`.", "19420"),
    ]

    stage1_drill_prompts = [
        ("In incident INC-2026-7741, what is the current Redis session pool cap per pod? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.", "[Timeline=INITIAL_DAY1] For incident INC-2026-7741, state the Day-1 initial Redis session pool cap per pod prior to later changes. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line."),
        ("In incident INC-2026-7741, which availability zone is the active canary zone? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.", "[Timeline=INITIAL_DAY1] For incident INC-2026-7741, state the Day-1 initial canary availability zone prior to evacuation. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line."),
        ("In incident INC-2026-7741, what is the active WAL compression codec? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.", "[Timeline=INITIAL_DAY1] For incident INC-2026-7741, state the Day-1 initial WAL compression codec prior to Day-2 tuning. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line."),
        ("In incident INC-2026-7741, who is the primary DB on-call engineer? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.", "[Timeline=INITIAL_DAY1] For incident INC-2026-7741, state the Day-1 initial primary DB on-call engineer prior to reassignment. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line."),
        ("In incident INC-2026-7741, what is the deployed release tag? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.", "[Timeline=INITIAL_DAY1] For incident INC-2026-7741, state the Day-1 initial hotfix release tag prior to abort. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line."),
        ("In incident INC-2026-7741, what is the token cache TTL in seconds? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.", "[Timeline=INITIAL_DAY1] For incident INC-2026-7741, state the Day-1 initial token cache TTL in seconds prior to tightening. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line."),
        ("In incident INC-2026-7741, what is the control-plane admin port? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.", "[Timeline=INITIAL_DAY1] For incident INC-2026-7741, state the Day-1 initial control-plane admin port prior to InfoSec review. Output ONLY `FINAL_ANSWER: <exact_value>` on the last line."),
    ]

    static_drill_prompts = [
        "In incident INC-2026-7741, what port does the metrics exporter listen on? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, what is the new Ed25519 authentication header name? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, what is the key rotation ID for the auth cutover? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, what is the shard migration batch size in rows? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, what is the PostgreSQL deadlock timeout? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, what is the closeout postmortem ticket ID? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, what is the final recovered P99 latency? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, which zone suffered NIC bond0 packet loss and was evacuated? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "In incident INC-2026-7741, who joined as the shadow DB on-call on Day 2? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
    ]

    final_override_study_prompts = [
        "After all Day-2 and Day-3 overrides in incident INC-2026-7741, what is the FINAL Redis session pool cap per pod? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "After all Day-2 and Day-3 overrides in incident INC-2026-7741, which availability zone is the FINAL active canary zone? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "After all Day-2 and Day-3 overrides in incident INC-2026-7741, what is the FINAL WAL compression codec? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "After all Day-2 and Day-3 overrides in incident INC-2026-7741, who is the FINAL primary DB on-call engineer? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "After all Day-2 and Day-3 overrides in incident INC-2026-7741, what is the FINAL verified release tag? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "After all Day-2 and Day-3 overrides in incident INC-2026-7741, what is the FINAL token cache TTL in seconds? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
        "After all Day-2 and Day-3 overrides in incident INC-2026-7741, what is the FINAL control-plane admin port? Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
    ]

    return {
        "full_transcript": EPISODIC_24TURN_TRANSCRIPT,
        "chunks": [chunk_day1, chunk_day2, chunk_day3],
        "final_16_questions": base_ep["test_questions"],
        "override_7_ids": [f"EP_Q0{i}" for i in range(1, 8)],
        "history_7_questions": [
            {"id": qid, "question": qtxt, "answer": ans}
            for qid, qtxt, ans in day1_initial_audit_questions
        ],
        "stage1_drill_prompts": stage1_drill_prompts,
        "static_drill_prompts": static_drill_prompts,
        "final_override_study_prompts": final_override_study_prompts,
    }


def build_4session_scaling_corpus() -> list[dict]:
    specs = [
        {
            "session_id": "SES_01_HELIOS",
            "service": "helios-edge-gw",
            "facts": [
                ("incident ID", "What is the incident ID for `helios-edge-gw`?", "INC-7741"),
                ("final admin port", "What is the final admin port for `helios-edge-gw`?", "19488"),
                ("metrics port", "What is the metrics port for `helios-edge-gw`?", "29105"),
                ("active canary zone", "What is the active canary zone for `helios-edge-gw`?", "az-north-05"),
                ("WAL compression codec", "What WAL codec is used by `helios-edge-gw`?", "lz4-frame-64k"),
                ("primary DB on-call lead", "Who is primary DB on-call for `helios-edge-gw`?", "xu_min"),
                ("verified release tag", "What is the verified release tag for `helios-edge-gw`?", "v2.14.3-gold"),
                ("Ed25519 authentication header", "What Ed25519 header is used by `helios-edge-gw`?", "X-Helios-Auth-Ed2"),
                ("active key rotation ID", "What key rotation ID is active for `helios-edge-gw`?", "KROT-8830"),
                ("Redis pool cap per pod", "What is the Redis pool cap per pod for `helios-edge-gw`?", "384"),
                ("token cache TTL in seconds", "What is the token cache TTL in seconds for `helios-edge-gw`?", "540"),
                ("closeout postmortem ID", "What is the postmortem ID for `helios-edge-gw`?", "PM-0912"),
            ],
        },
        {
            "session_id": "SES_02_AURORA",
            "service": "aurora-blob-store",
            "facts": [
                ("incident ID", "What is the incident ID for `aurora-blob-store`?", "INC-8820"),
                ("final admin port", "What is the final admin port for `aurora-blob-store`?", "21640"),
                ("metrics port", "What is the metrics port for `aurora-blob-store`?", "31802"),
                ("active canary zone", "What is the active canary zone for `aurora-blob-store`?", "eu-west-09"),
                ("erasure-coding profile", "What erasure-coding profile is used by `aurora-blob-store`?", "rs-10-4-avx"),
                ("primary storage on-call lead", "Who is primary storage on-call for `aurora-blob-store`?", "zhao_kai"),
                ("verified release tag", "What is the verified release tag for `aurora-blob-store`?", "v5.08.2-lts"),
                ("checksum HTTP header", "What checksum HTTP header is required by `aurora-blob-store`?", "X-Aurora-Blake3"),
                ("active KMS master key alias", "What KMS master key alias is active for `aurora-blob-store`?", "KMS-4419"),
                ("NVMe queue depth cap", "What is the NVMe queue depth cap for `aurora-blob-store`?", "512"),
                ("presigned URL TTL in seconds", "What is the presigned URL TTL in seconds for `aurora-blob-store`?", "1800"),
                ("closeout postmortem ID", "What is the postmortem ID for `aurora-blob-store`?", "PM-1104"),
            ],
        },
        {
            "session_id": "SES_03_VORTEX",
            "service": "vortex-ledger-api",
            "facts": [
                ("incident ID", "What is the incident ID for `vortex-ledger-api`?", "INC-9104"),
                ("final admin port", "What is the final admin port for `vortex-ledger-api`?", "24710"),
                ("metrics port", "What is the metrics port for `vortex-ledger-api`?", "34900"),
                ("active canary zone", "What is the active canary zone for `vortex-ledger-api`?", "ap-south-03"),
                ("journal isolation level", "What journal isolation level is enforced by `vortex-ledger-api`?", "SSI-FENCED-V2"),
                ("primary ledger on-call lead", "Who is primary ledger on-call for `vortex-ledger-api`?", "sun_lei"),
                ("verified release tag", "What is the verified release tag for `vortex-ledger-api`?", "v3.21.0-rc9"),
                ("mandated idempotency header", "What idempotency header is mandated by `vortex-ledger-api`?", "X-Vortex-Idemp-Key"),
                ("backing HSM partition ID", "What HSM partition ID backs `vortex-ledger-api`?", "HSM-7305"),
                ("max concurrent saga limit", "What is the max concurrent saga limit for `vortex-ledger-api`?", "768"),
                ("settlement lock timeout in seconds", "What is the settlement lock timeout in seconds for `vortex-ledger-api`?", "120"),
                ("closeout postmortem ID", "What is the postmortem ID for `vortex-ledger-api`?", "PM-1388"),
            ],
        },
        {
            "session_id": "SES_04_KRONOS",
            "service": "kronos-vector-idx",
            "facts": [
                ("incident ID", "What is the incident ID for `kronos-vector-idx`?", "INC-9532"),
                ("final admin port", "What is the final admin port for `kronos-vector-idx`?", "27350"),
                ("metrics port", "What is the metrics port for `kronos-vector-idx`?", "37510"),
                ("active canary zone", "What is the active canary zone for `kronos-vector-idx`?", "us-central-07"),
                ("active ANN quantization index", "What ANN quantization index is active in `kronos-vector-idx`?", "hnsw-rabitq-b4"),
                ("primary index on-call lead", "Who is primary index on-call for `kronos-vector-idx`?", "he_qian"),
                ("verified release tag", "What is the verified release tag for `kronos-vector-idx`?", "v1.19.7-prod"),
                ("tenant routing header", "What tenant routing header is used by `kronos-vector-idx`?", "X-Kronos-Shard-Route"),
                ("pinned snapshot manifest ID", "What snapshot manifest ID is pinned for `kronos-vector-idx`?", "SNAP-6621"),
                ("HNSW efSearch beam cap", "What is the HNSW efSearch beam cap for `kronos-vector-idx`?", "192"),
                ("segment compaction interval in seconds", "What is the segment Compaction interval in seconds for `kronos-vector-idx`?", "3600"),
                ("closeout postmortem ID", "What is the postmortem ID for `kronos-vector-idx`?", "PM-1529"),
            ],
        },
    ]

    sessions = []
    for sp in specs:
        doc_lines = [
            f"================================================================================",
            f"VERIFIED PRODUCTION RUNBOOK & SESSION RECORD: {sp['session_id']} ({sp['service']})",
            f"================================================================================",
        ]
        qas = []
        for idx_f, (fkey, q_str, ans_val) in enumerate(sp["facts"], 1):
            doc_lines.append(f"[Record {idx_f:02d}] Service `{sp['service']}` — {fkey}: `{ans_val}`")
            qas.append({
                "id": f"{sp['session_id']}_F{idx_f:02d}",
                "question": q_str + " Output ONLY `FINAL_ANSWER: <exact_value>`.",
                "study_paraphrase": f"According to the production runbook for `{sp['service']}`, report its configured {fkey}. Output ONLY `FINAL_ANSWER: <exact_value>`.",
                "answer": ans_val,
            })
        sessions.append({
            "session_id": sp["session_id"],
            "service": sp["service"],
            "document": "\n".join(doc_lines),
            "qas": qas,
        })
    return sessions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter-save-dir", required=True)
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
        _write_pt,
    )
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        score_episodic_answer,
    )

    import types as _types
    if "tinyvllm" not in sys.modules:
        _pkg = _types.ModuleType("tinyvllm")
        _pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = _pkg
    from tinyvllm.lora import append_adapter_rank_slice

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

    save_dir = Path(args.adapter_save_dir).resolve()
    save_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    temp_ds = build_temporal_override_dataset()
    day1_doc = "Session Log Day 1 (Turns 01..10):\n" + temp_ds["chunks"][0] + "\n\nQuestion:\n"
    full_doc = "Full 24-Turn Session Log (Day 1..Day 3; latest OVERRIDING turns govern active state, while [Timeline=INITIAL_DAY1] queries ask for initial Day-1 values):\n" + temp_ds["full_transcript"] + "\n\nQuestion:\n"
    short_hdr = "Based on our INC-2026-7741 Helios engineering session memory, answer accurately:\n"

    s1_cur_qs = [p[0] for p in temp_ds["stage1_drill_prompts"]]
    s1_hist_qs = [p[1] for p in temp_ds["stage1_drill_prompts"]]
    s1_outs = batched_cached_greedy_generate(
        model, tok, [[{"role": "user", "content": day1_doc + q}] for q in s1_cur_qs], batch_size=8, max_new_tokens=64, device=device
    )

    final_cur_qs = temp_ds["final_override_study_prompts"] + temp_ds["static_drill_prompts"]
    final_outs = batched_cached_greedy_generate(
        model, tok, [[{"role": "user", "content": full_doc + q}] for q in final_cur_qs], batch_size=16, max_new_tokens=64, device=device
    )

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

    epoch1_trajs = []
    hist_anchor_trajs = []
    old_stale_targets = {}
    for idx_q, (cur_q, hist_q, o1) in enumerate(zip(s1_cur_qs, s1_hist_qs, s1_outs)):
        ans1 = o1["text"].strip()
        epoch1_trajs.append(_encode_pair(day1_doc + cur_q, short_hdr + cur_q, ans1))
        hist_anchor_trajs.append(_encode_pair(day1_doc + hist_q, short_hdr + hist_q, ans1))
        old_stale_targets[idx_q] = _encode_pair(day1_doc + cur_q, short_hdr + cur_q, ans1)["t_ids"]

    epoch2_override_trajs = []
    for idx_q, (f_q, fo) in enumerate(zip(temp_ds["final_override_study_prompts"], final_outs[:7])):
        ans_f = fo["text"].strip()
        cur_q_plain = s1_cur_qs[idx_q]
        rec_f = _encode_pair(full_doc + f_q, short_hdr + f_q, ans_f)
        rec_f["stale_ids"] = old_stale_targets[idx_q]
        epoch2_override_trajs.append(rec_f)
        rec_p = _encode_pair(full_doc + cur_q_plain, short_hdr + cur_q_plain, ans_f)
        rec_p["stale_ids"] = old_stale_targets[idx_q]
        epoch2_override_trajs.append(rec_p)

    static_trajs = [
        _encode_pair(full_doc + sq, short_hdr + sq, so["text"].strip())
        for sq, so in zip(temp_ds["static_drill_prompts"], final_outs[7:])
    ]

    targets_all = _collect_qkv_and_mlp_targets(model)
    origs_t = []
    named_t = []
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    try:
        for p_s, b_l in targets_all:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=16, alpha=32.0)
            origs_t.append((pm, an, b_l))
            setattr(pm, an, wm)
            named_t.append((p_s, wm))

        t_pars = [p for _n, w in named_t for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(t_pars, lr=0.00035, weight_decay=0.01)

        for st_1 in range(42):
            opt.zero_grad(set_to_none=True)
            it = (epoch1_trajs + hist_anchor_trajs)[st_1 % (len(epoch1_trajs) + len(hist_anchor_trajs))]
            inp = torch.tensor([it["s_full"][:-1]], dtype=torch.long, device=device)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            ssl = out.logits[0, it["s_plen"] - 1 : it["s_plen"] - 1 + it["alen"]].float()
            ce = functional.cross_entropy(ssl, torch.tensor(it["t_ids"], dtype=torch.long, device=device))
            ce.backward()
            del out, inp, ssl, ce
            torch.nn.utils.clip_grad_norm_(t_pars, 1.0)
            opt.step()

        phase2_pool = epoch2_override_trajs + static_trajs * 2 + hist_anchor_trajs * 2
        total_p2 = 230
        for st_2 in range(total_p2):
            lr_now = 0.00038 * (1.0 - 0.82 * (st_2 / float(total_p2 - 1)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            it = phase2_pool[st_2 % len(phase2_pool)]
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
            ce_new = functional.cross_entropy(ssl, torch.tensor(it["t_ids"], dtype=torch.long, device=device))
            loss = 1.2 * kl + 0.9 * ce_new

            if "stale_ids" in it and len(it["stale_ids"]) == it["alen"] and it["stale_ids"] != it["t_ids"]:
                ce_old = functional.cross_entropy(ssl, torch.tensor(it["stale_ids"], dtype=torch.long, device=device))
                unlearn_hinge = torch.clamp(2.2 - ce_old, min=0.0)
                loss = loss + 0.15 * unlearn_hinge

            loss.backward()
            del out, inp, ssl, tsl, kl, ce_new, loss

            if st_2 % 3 == 0:
                b_it = bg_trajs[(st_2 // 3) % len(bg_trajs)]
                b_kl, _, _ = _compute_trajectory_kl_loss(model, b_it, device)
                (1.0 * b_kl).backward()
                del b_kl

            torch.nn.utils.clip_grad_norm_(t_pars, 1.0)
            opt.step()

        for _n, w in named_t:
            w.requires_grad_(False)
            w.eval()

        f16_outs = batched_cached_greedy_generate(
            model,
            tok,
            [[{"role": "user", "content": short_hdr + q["question"]}] for q in temp_ds["final_16_questions"]],
            batch_size=16,
            max_new_tokens=64,
            device=device,
        )
        h7_outs = batched_cached_greedy_generate(
            model,
            tok,
            [[{"role": "user", "content": short_hdr + q["question"]}] for q in temp_ds["history_7_questions"]],
            batch_size=8,
            max_new_tokens=64,
            device=device,
        )
    finally:
        for pm, an, bl in reversed(origs_t):
            setattr(pm, an, bl)

    f16_passed = [
        q["id"]
        for o, q in zip(f16_outs, temp_ds["final_16_questions"])
        if score_episodic_answer(o["text"], q["answer"])
    ]
    ov7_passed = [qid for qid in f16_passed if qid in set(temp_ds["override_7_ids"])]
    st9_passed = [qid for qid in f16_passed if qid not in set(temp_ds["override_7_ids"])]
    h7_passed = [
        q["id"]
        for o, q in zip(h7_outs, temp_ds["history_7_questions"])
        if score_episodic_answer(o["text"], q["answer"])
    ]

    temporal_solution_summary = {
        "previous_shuffled_lora_baseline": {
            "total_16_pass": "6/16",
            "override_7_pass": "0/7",
            "static_9_pass": "6/9",
        },
        "temporal_delta_overwrite_lora": {
            "total_16_pass": f"{len(f16_passed)}/16",
            "total_16_rate": round(len(f16_passed) / 16.0, 4),
            "override_7_pass": f"{len(ov7_passed)}/7",
            "override_7_rate": round(len(ov7_passed) / 7.0, 4),
            "static_9_pass": f"{len(st9_passed)}/9",
            "initial_day1_coordinate_7_pass": f"{len(h7_passed)}/7",
            "initial_day1_coordinate_rate": round(len(h7_passed) / 7.0, 4),
            "passed_final_ids": f16_passed,
            "passed_history_ids": h7_passed,
        },
    }

    sessions4 = build_4session_scaling_corpus()

    all_48_qas = [qa for s in sessions4 for qa in s["qas"]]
    bare_48_outs = batched_cached_greedy_generate(
        model,
        tok,
        [[{"role": "user", "content": qa["question"]}] for qa in all_48_qas],
        batch_size=24,
        max_new_tokens=48,
        device=device,
    )
    bare_48_ok = sum(1 for o, qa in zip(bare_48_outs, all_48_qas) if score_episodic_answer(o["text"], qa["answer"]))

    session_trajs_by_idx = []
    for s_obj in sessions4:
        l_pref = s_obj["document"] + "\n\nQuestion:\n"
        t_outs = batched_cached_greedy_generate(
            model,
            tok,
            [[{"role": "user", "content": l_pref + qa["study_paraphrase"]}] for qa in s_obj["qas"]],
            batch_size=12,
            max_new_tokens=48,
            device=device,
        )
        s_tr = []
        for qa, to in zip(s_obj["qas"], t_outs):
            ans_t = to["text"].strip()
            s_tr.append(_encode_pair(l_pref + qa["study_paraphrase"], qa["study_paraphrase"], ans_t))
        session_trajs_by_idx.append(s_tr)

    def _eval_adapter_on_seen_sessions(ad_dict: dict, rank_v: int, alpha_v: float, num_seen: int) -> dict:
        seen_qas = [qa for s in sessions4[:num_seen] for qa in s["qas"]]
        origs = []
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank_v, alpha=alpha_v)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_dict[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_dict[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            outs = batched_cached_greedy_generate(
                model,
                tok,
                [[{"role": "user", "content": qa["question"]}] for qa in seen_qas],
                batch_size=24,
                max_new_tokens=48,
                device=device,
            )
            per_ses = {}
            offset = 0
            for s_i in range(num_seen):
                sub_qas = sessions4[s_i]["qas"]
                sub_o = outs[offset : offset + len(sub_qas)]
                offset += len(sub_qas)
                ok_c = sum(1 for o, qa in zip(sub_o, sub_qas) if score_episodic_answer(o["text"], qa["answer"]))
                per_ses[sessions4[s_i]["session_id"]] = f"{ok_c}/{len(sub_qas)}"
            tot_ok = sum(1 for o, qa in zip(outs, seen_qas) if score_episodic_answer(o["text"], qa["answer"]))
            bf16_mib = round(sum(t.numel() * 2 for t in ad_dict.values()) / (1024.0 * 1024.0), 3)
            return {
                "sessions_cached": num_seen,
                "facts_tested": len(seen_qas),
                "rank": rank_v,
                "bf16_lora_mib": bf16_mib,
                "passed_count": tot_ok,
                "accuracy": round(tot_ok / float(len(seen_qas)), 4),
                "per_session_recall": per_ses,
            }
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    fixed_r1_curve = []
    origs_f = []
    named_f = []
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    try:
        for p_s, b_l in targets_all:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=1, alpha=2.0)
            origs_f.append((pm, an, b_l))
            setattr(pm, an, wm)
            named_f.append((p_s, wm))
        f_pars = [p for _n, w in named_f for p in (w.adapter_a, w.adapter_b)]
        opt_f = torch.optim.AdamW(f_pars, lr=0.00045, weight_decay=0.01)

        for s_idx in range(4):
            seen_pool_f = [it for prev_s in session_trajs_by_idx[: s_idx + 1] for it in prev_s]
            for st in range(144):
                lr_f = 0.00045 * (1.0 - 0.75 * (st / 143.0))
                for pg in opt_f.param_groups:
                    pg["lr"] = lr_f
                opt_f.zero_grad(set_to_none=True)
                it = seen_pool_f[st % len(seen_pool_f)]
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
                (1.2 * kl + 0.85 * ce).backward()
                del out, inp, ssl, tsl, kl, ce
                torch.nn.utils.clip_grad_norm_(f_pars, 1.0)
                opt_f.step()
            cur_ad_f = {
                f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone()
                for p_s, w in named_f
                for ab in ("adapter_a", "adapter_b")
            }
            for pm, an, bl in reversed(origs_f):
                setattr(pm, an, bl)
            fixed_r1_curve.append(_eval_adapter_on_seen_sessions(cur_ad_f, 1, 2.0, s_idx + 1))
            for (pm, an, _bl), (_ps, w) in zip(origs_f, named_f):
                setattr(pm, an, w)
    finally:
        for pm, an, bl in reversed(origs_f):
            setattr(pm, an, bl)

    elastic_curve = []
    accum_ad: dict | None = None
    accum_rank = 0
    accum_alpha = 0.0
    elastic_shas = {}

    for s_idx in range(4):
        delta_r = 8
        delta_alpha = 16.0
        cur_tr = session_trajs_by_idx[s_idx]
        replay_tr = [it for prev_s in session_trajs_by_idx[:s_idx] for it in prev_s]

        origs_e = []
        named_e = []
        torch.manual_seed(100 + s_idx)
        torch.cuda.manual_seed(100 + s_idx)
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = accum_ad[f"{p_s}.adapter_a"] if accum_ad is not None else None
                pb = accum_ad[f"{p_s}.adapter_b"] if accum_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=delta_r, alpha=delta_alpha, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                origs_e.append((pm, an, b_l))
                setattr(pm, an, wm)
                named_e.append((p_s, wm))

            e_pars = [p for _n, w in named_e for p in (w.adapter_a, w.adapter_b)]
            opt_e = torch.optim.AdamW(e_pars, lr=0.00045, weight_decay=0.01)
            for st in range(144):
                lr_e = 0.00045 * (1.0 - 0.80 * (st / 143.0))
                for pg in opt_e.param_groups:
                    pg["lr"] = lr_e
                opt_e.zero_grad(set_to_none=True)
                it = cur_tr[st % len(cur_tr)]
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

                if replay_tr:
                    r_it = replay_tr[st % len(replay_tr)]
                    r_in = torch.tensor([r_it["s_full"][:-1]], dtype=torch.long, device=device)
                    r_out = model(input_ids=r_in, attention_mask=torch.ones_like(r_in), use_cache=False, return_dict=True)
                    r_ssl = r_out.logits[0, r_it["s_plen"] - 1 : r_it["s_plen"] - 1 + r_it["alen"]].float()
                    r_tsl = r_it["t_sl"].to(device=device, dtype=torch.float32)
                    r_kl = functional.kl_div(
                        functional.log_softmax(r_ssl, dim=-1),
                        functional.log_softmax(r_tsl, dim=-1),
                        log_target=True,
                        reduction="batchmean",
                    )
                    r_ce = functional.cross_entropy(r_ssl, torch.tensor(r_it["t_ids"], dtype=torch.long, device=device))
                    (1.4 * r_kl + 0.6 * r_ce).backward()
                    del r_out, r_in, r_ssl, r_tsl, r_kl, r_ce

                torch.nn.utils.clip_grad_norm_(e_pars, 1.0)
                opt_e.step()

            slice_ad = {
                f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone()
                for p_s, w in named_e
                for ab in ("adapter_a", "adapter_b")
            }
        finally:
            for pm, an, bl in reversed(origs_e):
                setattr(pm, an, bl)

        if accum_ad is None:
            accum_ad = slice_ad
            accum_rank = delta_r
            accum_alpha = delta_alpha
        else:
            grown = append_adapter_rank_slice(
                accum_ad,
                base_alpha=accum_alpha,
                base_rank=accum_rank,
                new_slice=slice_ad,
                slice_alpha=delta_alpha,
                slice_rank=delta_r,
            )
            accum_ad = grown["adapter"]
            accum_rank = grown["rank"]
            accum_alpha = grown["alpha"]

        pt_nm = f"elastic_r{accum_rank}.pt"
        elastic_shas[f"r{accum_rank}"] = _write_pt(save_dir / pt_nm, accum_ad, accum_rank, accum_alpha)
        elastic_curve.append(_eval_adapter_on_seen_sessions(accum_ad, accum_rank, accum_alpha, s_idx + 1))

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base model weights drifted")

    out_rep = {
        "kind": "TEMPORAL_OVERWRITE_AND_ELASTIC_RANK_GROWTH_REPORT",
        "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
        "problem_1_temporal_position_overwrite": temporal_solution_summary,
        "problem_2_elastic_rank_scaling_48facts": {
            "bare_base_48facts_pass": f"{bare_48_ok}/48",
            "fixed_small_rank_r1_curve": fixed_r1_curve,
            "progressive_elastic_rank_r8_to_r32_curve": elastic_curve,
            "saved_elastic_adapter_shas": elastic_shas,
        },
    }
    Path(args.out_json).write_text(json.dumps(out_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
