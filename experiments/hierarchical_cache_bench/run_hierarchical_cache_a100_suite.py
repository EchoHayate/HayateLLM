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


def _write_pt(path_obj: Path, adapter_dict: dict, rank: int, alpha: float) -> str:
    import torch

    buf = io.BytesIO()
    torch.save({"adapter": adapter_dict, "rank": rank, "alpha": alpha}, buf)
    raw = buf.getvalue()
    fd = os.open(path_obj, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as st:
        os.fchmod(st.fileno(), 0o600)
        st.write(raw)
        st.flush()
        os.fsync(st.fileno())
    return _sha256_bytes(raw)


def _build_synthetic_sdk_study_prompts() -> list[str]:
    prompts = []
    for fn_i, (pol, hb, band, ttl, sver, ctag, cmode) in enumerate([
        ("STRICT_MAJORITY", 250, "HIGH_P0", 30, 4, "CRC16_X", "SYNC_WAL"),
        ("ALL_SYNC_NODES", 150, "STD_P1", 60, 4, "CRC16_X", "SYNC_WAL"),
        ("STRICT_MAJORITY", 200, "BATCH_P2", 90, 3, "XXH64_Z", "ASYNC_RING"),
        ("ALL_SYNC_NODES", 300, "HIGH_P0", 45, 3, "XXH64_Z", "SYNC_WAL"),
        ("STRICT_MAJORITY", 100, "STD_P1", 75, 4, "XXH64_Z", "ASYNC_RING"),
        ("ALL_SYNC_NODES", 250, "BATCH_P2", 120, 4, "CRC16_X", "ASYNC_RING"),
        ("STRICT_MAJORITY", 180, "HIGH_P0", 55, 3, "CRC16_X", "SYNC_WAL"),
        ("ALL_SYNC_NODES", 120, "STD_P1", 35, 4, "CRC16_X", "SYNC_WAL"),
    ]):
        prompts.append(
            f"Write only the Python function `study_commit_{fn_i}(uri, epoch, key, rows)` using ChronoMesh v2.4: "
            f"connect with `{pol}` and `hb_ms={hb}` at `fence_epoch=epoch`, issue a `{band}` lease on `key` for `{ttl}` ticks, "
            f"pack `rows` (`schema_ver={sver}`, `checksum_tag=\"{ctag}\"`), append via `{cmode}`, and return `(lease.token_hex, lease.expiry_tick, ack.highwater_lsn, ack.status_tag)`."
        )
    for d_i, mlag in enumerate([8, 12, 16, 24]):
        prompts.append(
            f"Write only `study_drift_{d_i}(sess, local_lsn, remote_lsn)` using ChronoMesh v2.4: "
            f"call `sess.reconcile_drift(local_lsn, remote_lsn, max_lag_lsn={mlag})`, catching `MeshSplitBrainError` to return `(\"FENCED\", -1)` and otherwise returning the `(mode_str, delta_int)` tuple."
        )
    for e_i, (sv, ct) in enumerate([(4, "CRC16_X"), (3, "XXH64_Z"), (4, "XXH64_Z"), (3, "CRC16_X")]):
        prompts.append(
            f"Write only `study_pack_only_{e_i}(sess, key, items)` using ChronoMesh v2.4: "
            f"if `not items`, issue a `STD_P1` lease on `key` for `25` ticks and return `(lease.band_code, 0)`. "
            f"Otherwise issue `HIGH_P0` for `50` ticks, pack `items` (`schema_ver={sv}`, `checksum_tag=\"{ct}\"`), append with `SYNC_WAL`, and return `(lease.band_code, ack.committed_count)`."
        )
    return prompts


def _build_synthetic_child_study_prompts(child_kind: str) -> list[str]:
    out = []
    if child_kind == "quota":
        for idx, (pol, band, ttl, ov_pol, sver, cmode) in enumerate([
            ("STRICT_MAJORITY", "HIGH_P0", 40, "HARD_DENY", 4, "SYNC_WAL"),
            ("ALL_SYNC_NODES", "STD_P1", 60, "SOFT_WARN", 3, "ASYNC_RING"),
            ("STRICT_MAJORITY", "BATCH_P2", 80, "HARD_DENY", 4, "ASYNC_RING"),
            ("ALL_SYNC_NODES", "HIGH_P0", 50, "SOFT_WARN", 4, "SYNC_WAL"),
            ("STRICT_MAJORITY", "STD_P1", 30, "HARD_DENY", 3, "SYNC_WAL"),
            ("ALL_SYNC_NODES", "BATCH_P2", 90, "HARD_DENY", 4, "SYNC_WAL"),
        ]):
            out.append(
                f"Write only `quota_study_{idx}(uri, epoch, key, rows, cost, cap)` using ChronoMesh Core v2.4 + ChronoQuota v1.2: "
                f"connect `{pol}` (`hb_ms=200`, `fence_epoch=epoch`), issue `{band}` lease on `key` for `{ttl}` ticks, "
                f"call `QuotaMeter.charge_credits(lease.token_hex, unit_cost=cost, budget_cap=cap, overdraft_policy=\"{ov_pol}\")`. "
                f"If not `slip.approved`, return `(\"DENIED\", slip.remaining_credits)`. Otherwise pack `rows` (`schema_ver={sver}`, `CRC16_X`), "
                f"append via `{cmode}`, and return `(slip.ledger_tag, slip.remaining_credits, ack.highwater_lsn)`."
            )
    else:
        for idx, (pol, band, rpo, sver, cmode) in enumerate([
            ("STRICT_MAJORITY", "HIGH_P0", 35, 4, "SYNC_WAL"),
            ("ALL_SYNC_NODES", "STD_P1", 50, 3, "ASYNC_RING"),
            ("STRICT_MAJORITY", "BATCH_P2", 25, 4, "ASYNC_RING"),
            ("ALL_SYNC_NODES", "HIGH_P0", 45, 4, "SYNC_WAL"),
            ("STRICT_MAJORITY", "STD_P1", 20, 3, "SYNC_WAL"),
            ("ALL_SYNC_NODES", "HIGH_P0", 60, 4, "SYNC_WAL"),
        ]):
            out.append(
                f"Write only `geo_study_{idx}(uri, epoch, candidates, bad_zone, rows)` using ChronoMesh Core v2.4 + ChronoGeo v1.2: "
                f"connect `{pol}` (`hb_ms=200`, `fence_epoch=epoch`), elect `target = GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=bad_zone, max_rpo_ms={rpo})`. "
                f"If `target is None`, return `None`. Issue `{band}` lease on `target.zone_id` for `45` ticks, pack `rows` (`schema_ver={sver}`, `CRC16_X`), "
                f"append via `{cmode}`, and return `(target.zone_id, target.endpoint_port, target.lag_ms, ack.highwater_lsn)`."
            )
    return out


def _build_episodic_self_study_probes() -> list[str]:
    return [
        "Summarize the initial Day-1 Redis pool cap and its final Day-2 override value in incident INC-2026-7741, ending with `FINAL_ANSWER: <final_number>`.",
        "Trace the canary availability zone change from Day 1 to Day 2 in INC-2026-7741 and state the active zone after evacuation, ending with `FINAL_ANSWER: <zone>`.",
        "Explain why WAL compression was changed on Day 2 in INC-2026-7741 and give the final codec name, ending with `FINAL_ANSWER: <codec>`.",
        "List the initial Day-1 primary DB on-call and who replaced them as primary on Day 2 in INC-2026-7741, ending with `FINAL_ANSWER: <final_primary>`.",
        "Who took over the shadow DB on-call role on Day 2 in INC-2026-7741? End with `FINAL_ANSWER: <shadow_name>`.",
        "Trace the release tags from Day 1 hotfix to final closeout in INC-2026-7741, ending with `FINAL_ANSWER: <final_tag>`.",
        "What was the initial token cache TTL on Day 1 and what was it reduced to on Day 3 in INC-2026-7741? End with `FINAL_ANSWER: <final_seconds>`.",
        "Why was the control-plane admin port changed on Day 3 in INC-2026-7741, and what is the final admin port? End with `FINAL_ANSWER: <port>`.",
        "What port number is used by the metrics exporter throughout INC-2026-7741? End with `FINAL_ANSWER: <port>`.",
        "What new Ed25519 HTTP authentication header was introduced in Turn 10 of INC-2026-7741? End with `FINAL_ANSWER: <header>`.",
        "What key rotation ID was paired with the auth header migration in INC-2026-7741? End with `FINAL_ANSWER: <id>`.",
        "What shard migration batch size in rows was configured and kept in INC-2026-7741? End with `FINAL_ANSWER: <rows>`.",
        "What PostgreSQL deadlock timeout value was confirmed in Turn 8 and Turn 22 of INC-2026-7741? End with `FINAL_ANSWER: <timeout>`.",
        "What gRPC keepalive interval was reported in Turn 8 of INC-2026-7741? End with `FINAL_ANSWER: <interval>`.",
        "What postmortem ticket ID was created at the closeout of INC-2026-7741? End with `FINAL_ANSWER: <ticket_id>`.",
        "What was the initial P99 latency spike vs the final recovered P99 latency of `helios-edge-gw` in INC-2026-7741? End with `FINAL_ANSWER: <recovered_latency>`.",
        "Which cluster experienced the `helios-edge-gw` latency spike in INC-2026-7741? End with `FINAL_ANSWER: <cluster>`.",
        "Which early canary zone suffered 3.2% TCP packet loss on NIC bond0 and had to be evacuated in INC-2026-7741? End with `FINAL_ANSWER: <evacuated_zone>`.",
        "What legacy HMAC header was flagged by security audit in Turn 9 of INC-2026-7741? End with `FINAL_ANSWER: <legacy_header>`.",
        "Provide a complete 8-bullet state table of ALL final active configuration values at Turn 24 closeout of INC-2026-7741 (cluster, admin port, metrics port, Redis cap, canary zone, WAL codec, primary/shadow DB on-call, release tag, token TTL, batch size, deadlock timeout, auth header, key rotation ID, postmortem ID, final P99).",
    ]


class ComposableLoRALinear:
    @staticmethod
    def wrap_trainable_with_frozen_parent(torch_mod, nn_mod, base_lin, rank: int, alpha: float, frozen_parent_a=None, frozen_parent_b=None, parent_scale: float = 2.0):
        class _Mod(nn_mod.Module):
            def __init__(self):
                super().__init__()
                self.base = base_lin
                self.scale = float(alpha) / float(rank)
                in_f = int(base_lin.in_features)
                out_f = int(base_lin.out_features)
                dev = base_lin.weight.device
                self.p_a = frozen_parent_a.to(device=dev, dtype=torch_mod.float32) if frozen_parent_a is not None else None
                self.p_b = frozen_parent_b.to(device=dev, dtype=torch_mod.float32) if frozen_parent_b is not None else None
                self.p_scale = float(parent_scale)
                self.adapter_a = nn_mod.Parameter(torch_mod.empty((rank, in_f), device=dev, dtype=torch_mod.float32))
                self.adapter_b = nn_mod.Parameter(torch_mod.zeros((out_f, rank), device=dev, dtype=torch_mod.float32))
                nn_mod.init.kaiming_uniform_(self.adapter_a, a=math.sqrt(5))

            def forward(self, x):
                y = self.base(x)
                xf = x.float()
                upd = self.scale * nn_mod.functional.linear(nn_mod.functional.linear(xf, self.adapter_a), self.adapter_b)
                if self.p_a is not None and self.p_b is not None:
                    upd = upd + self.p_scale * nn_mod.functional.linear(nn_mod.functional.linear(xf, self.p_a), self.p_b)
                return y + upd.to(y.dtype)

        return _Mod()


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
    from experiments.hierarchical_cache_bench.true_cache_workloads import (
        build_episodic_24turn_suite,
        build_private_sdk_suite,
        evaluate_sdk_candidate_code,
        score_episodic_answer,
    )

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
        model, tok, pub_cd["background_anchors"][:12], max_new_tokens=96
    )

    sdk = build_private_sdk_suite()
    ep24 = build_episodic_24turn_suite()
    save_dir = Path(args.adapter_save_dir).resolve()
    save_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _distill_adapter(
        long_short_ans_triples: list[tuple[list[dict], list[dict], str]],
        *,
        rank: int = 16,
        alpha: float = 32.0,
        steps: int = 160,
        lr: float = 0.00032,
        frozen_parent: dict | None = None,
    ) -> dict[str, torch.Tensor]:
        trajs = []
        with torch.no_grad():
            for l_m, s_m, ans_txt in long_short_ans_triples:
                lp, lt = chat_prompt_and_target_ids(tok, l_m, answer_text=ans_txt)
                sp, st = chat_prompt_and_target_ids(tok, s_m, answer_text=ans_txt)
                if lt != st or lt is None:
                    continue
                alen = len(lt)
                tin = torch.tensor([(lp + lt)[:-1]], dtype=torch.long, device=device)
                tout = model(input_ids=tin, attention_mask=torch.ones_like(tin), use_cache=False, return_dict=True)
                tsl = tout.logits[0, len(lp) - 1 : len(lp) - 1 + alen].detach().to(torch.bfloat16).cpu().clone()
                del tout, tin
                trajs.append({"s_full": sp + st, "s_plen": len(sp), "alen": alen, "t_ids": lt, "t_sl": tsl})

        targets = _collect_qkv_and_mlp_targets(model)
        origs = []
        named_w = []
        torch.manual_seed(42)
        torch.cuda.manual_seed(42)
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = frozen_parent[f"{p_s}.adapter_a"] if frozen_parent is not None else None
                pb = frozen_parent[f"{p_s}.adapter_b"] if frozen_parent is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=rank, alpha=alpha, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named_w.append((p_s, wm))

            t_pars = [p for _n, w in named_w for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(t_pars, lr=lr, weight_decay=0.01)
            for st_i in range(steps):
                cur_lr = lr * (1.0 - 0.85 * (st_i / float(max(steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                it = trajs[st_i % len(trajs)]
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
                tgt = torch.tensor(it["t_ids"], dtype=torch.long, device=device)
                ce = functional.cross_entropy(ssl, tgt)
                (1.5 * kl + 0.65 * ce).backward()
                del out, inp, ssl, tsl, kl, ce

                b_it = bg_trajs[st_i % len(bg_trajs)]
                b_kl, _, _ = _compute_trajectory_kl_loss(model, b_it, device)
                (1.5 * b_kl).backward()
                del b_kl

                torch.nn.utils.clip_grad_norm_(t_pars, 1.0)
                opt.step()

            return {
                f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone()
                for p_s, w in named_w
                for ab in ("adapter_a", "adapter_b")
            }
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _eval_batches_with_adapters(
        msgs_list: list[list[dict]],
        primary_ad: dict | None,
        parent_ad: dict | None = None,
        max_toks: int = 200,
    ) -> list[dict]:
        targets = _collect_qkv_and_mlp_targets(model)
        origs = []
        try:
            if primary_ad is not None:
                for p_s, b_l in targets:
                    pp, an = p_s.rsplit(".", 1)
                    pm = model.get_submodule(pp)
                    pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                    pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                    wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                        torch, nn, b_l, rank=16, alpha=32.0, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                    )
                    with torch.no_grad():
                        wm.adapter_a.copy_(primary_ad[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                        wm.adapter_b.copy_(primary_ad[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                    wm.requires_grad_(False)
                    wm.eval()
                    origs.append((pm, an, b_l))
                    setattr(pm, an, wm)
            return batched_cached_greedy_generate(
                model, tok, msgs_list, batch_size=16, max_new_tokens=max_toks, device=device
            )
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    sdk_short_hdr = "Use the internal ChronoMesh v2.4 SDK (pre-imported in scope). Output ONLY the Python `def` function with no markdown prose.\n"
    sdk_long_hdr = sdk["root_doc"] + "\nOutput ONLY the Python `def` function with no markdown prose.\n"

    study_sdk_prompts = _build_synthetic_sdk_study_prompts()
    teacher_sdk_outs = batched_cached_greedy_generate(
        model,
        tok,
        [[{"role": "user", "content": sdk_long_hdr + p}] for p in study_sdk_prompts],
        batch_size=16,
        max_new_tokens=200,
        device=device,
    )
    root_triples = []
    for _sid, _ep, s_prm, s_ref in sdk["train_seeds"]:
        root_triples.append((
            [{"role": "user", "content": sdk_long_hdr + s_prm}],
            [{"role": "user", "content": sdk_short_hdr + s_prm}],
            s_ref.strip(),
        ))
    for p_txt, t_out in zip(study_sdk_prompts, teacher_sdk_outs):
        if t_out["stop_eos"] and "def " in t_out["text"]:
            root_triples.append((
                [{"role": "user", "content": sdk_long_hdr + p_txt}],
                [{"role": "user", "content": sdk_short_hdr + p_txt}],
                t_out["text"].strip(),
            ))

    root_sdk_ad = _distill_adapter(root_triples, rank=16, alpha=32.0, steps=160, lr=0.00032)
    root_sha = _write_pt(save_dir / "root_chronomesh_sdk.pt", root_sdk_ad, 16, 32.0)

    sdk_test_short = [[{"role": "user", "content": sdk_short_hdr + t["prompt"]}] for t in sdk["sdk_test_tasks"]]
    sdk_test_long = [[{"role": "user", "content": sdk_long_hdr + t["prompt"]}] for t in sdk["sdk_test_tasks"]]

    sdk_base_outs = _eval_batches_with_adapters(sdk_test_short, None)
    sdk_l1_outs = _eval_batches_with_adapters(sdk_test_long, None)
    sdk_l0_outs = _eval_batches_with_adapters(sdk_test_short, root_sdk_ad)

    def _score_sdk_list(outs, tasks):
        ok = [t["id"] for o, t in zip(outs, tasks) if evaluate_sdk_candidate_code(o["text"], t)["passed"]]
        return {"passed_count": len(ok), "total": len(tasks), "rate": round(len(ok) / len(tasks), 4), "passed_ids": ok}

    private_sdk_results = {
        "bare_base_no_cache": _score_sdk_list(sdk_base_outs, sdk["sdk_test_tasks"]),
        "l1_full_kv_cache": _score_sdk_list(sdk_l1_outs, sdk["sdk_test_tasks"]),
        "l0_parametric_lora_0_docs": _score_sdk_list(sdk_l0_outs, sdk["sdk_test_tasks"]),
    }

    child_adapters = {}
    child_shas = {}
    for c_kind, c_doc, pt_nm in (
        ("quota", sdk["child_quota_doc"], "child_quota_ext.pt"),
        ("geo", sdk["child_geo_doc"], "child_geo_ext.pt"),
    ):
        c_prompts = _build_synthetic_child_study_prompts(c_kind)
        full_tree_hdr = sdk["root_doc"] + "\n" + c_doc + "\nOutput ONLY the Python `def` function with no markdown prose.\n"
        short_tree_hdr = f"Use ChronoMesh Core v2.4 + {c_kind.capitalize()} v1.2 (pre-imported). Output ONLY the Python `def` function with no markdown prose.\n"
        c_t_outs = batched_cached_greedy_generate(
            model,
            tok,
            [[{"role": "user", "content": full_tree_hdr + p}] for p in c_prompts],
            batch_size=8,
            max_new_tokens=220,
            device=device,
        )
        c_triples = [
            (
                [{"role": "user", "content": full_tree_hdr + p}],
                [{"role": "user", "content": short_tree_hdr + p}],
                o["text"].strip(),
            )
            for p, o in zip(c_prompts, c_t_outs)
            if o["stop_eos"] and "def " in o["text"]
        ]
        c_ad = _distill_adapter(c_triples, rank=16, alpha=32.0, steps=128, lr=0.00032, frozen_parent=root_sdk_ad)
        child_adapters[c_kind] = c_ad
        child_shas[c_kind] = _write_pt(save_dir / pt_nm, c_ad, 16, 32.0)

    tree_tasks = sdk["hierarchical_test_tasks"]
    tree_base, tree_root_only, tree_child_only, tree_composed, tree_full_kv = [], [], [], [], []
    for sub_k, sub_doc in (("quota", sdk["child_quota_doc"]), ("geo", sdk["child_geo_doc"])):
        sub_ts = [t for t in tree_tasks if t["child"] == sub_k]
        s_hdr = f"Use ChronoMesh Core v2.4 + {sub_k.capitalize()} v1.2 (pre-imported). Output ONLY the Python `def` function with no markdown prose.\n"
        l_hdr = sdk["root_doc"] + "\n" + sub_doc + "\nOutput ONLY the Python `def` function with no markdown prose.\n"
        s_ms = [[{"role": "user", "content": s_hdr + t["prompt"]}] for t in sub_ts]
        l_ms = [[{"role": "user", "content": l_hdr + t["prompt"]}] for t in sub_ts]

        tree_base.extend(zip(_eval_batches_with_adapters(s_ms, None), sub_ts))
        tree_root_only.extend(zip(_eval_batches_with_adapters(s_ms, root_sdk_ad, None), sub_ts))
        tree_child_only.extend(zip(_eval_batches_with_adapters(s_ms, child_adapters[sub_k], None), sub_ts))
        tree_composed.extend(zip(_eval_batches_with_adapters(s_ms, child_adapters[sub_k], root_sdk_ad), sub_ts))
        tree_full_kv.extend(zip(_eval_batches_with_adapters(l_ms, None), sub_ts))

    def _sc_pairs(pairs):
        ok = [t["id"] for o, t in pairs if evaluate_sdk_candidate_code(o["text"], t)["passed"]]
        return {"passed_count": len(ok), "total": len(pairs), "rate": round(len(ok) / len(pairs), 4), "passed_ids": ok}

    hierarchical_tree_results = {
        "bare_base": _sc_pairs(tree_base),
        "root_slot_only": _sc_pairs(tree_root_only),
        "child_slot_only": _sc_pairs(tree_child_only),
        "composed_root_plus_child_slots": _sc_pairs(tree_composed),
        "l1_full_root_plus_child_kv": _sc_pairs(tree_full_kv),
    }

    ep_long_hdr = (
        "Read the 24-turn engineering session log below carefully (note all `OVERRIDING` updates on Day 2 and Day 3):\n\n"
        + ep24["transcript"]
        + "\n\nQuestion:\n"
    )
    ep_short_hdr = "Based on our INC-2026-7741 Helios engineering session history, answer accurately:\n"

    ep_probes = _build_episodic_self_study_probes()
    ep_t_outs = batched_cached_greedy_generate(
        model,
        tok,
        [[{"role": "user", "content": ep_long_hdr + p}] for p in ep_probes],
        batch_size=10,
        max_new_tokens=220,
        device=device,
    )
    ep_triples = [
        (
            [{"role": "user", "content": ep_long_hdr + p}],
            [{"role": "user", "content": ep_short_hdr + p}],
            o["text"].strip(),
        )
        for p, o in zip(ep_probes, ep_t_outs)
        if o["stop_eos"]
    ]
    ep_ad = _distill_adapter(ep_triples, rank=16, alpha=32.0, steps=180, lr=0.00035)
    ep_sha = _write_pt(save_dir / "episodic_24turn_chat.pt", ep_ad, 16, 32.0)

    ep_q_short = [[{"role": "user", "content": ep_short_hdr + q["question"]}] for q in ep24["test_questions"]]
    ep_q_long = [[{"role": "user", "content": ep_long_hdr + q["question"]}] for q in ep24["test_questions"]]

    ep_base_o = _eval_batches_with_adapters(ep_q_short, None, max_toks=96)
    ep_l1_o = _eval_batches_with_adapters(ep_q_long, None, max_toks=96)
    ep_l0_o = _eval_batches_with_adapters(ep_q_short, ep_ad, max_toks=96)

    def _sc_ep(outs):
        ok = [q["id"] for o, q in zip(outs, ep24["test_questions"]) if score_episodic_answer(o["text"], q["answer"])]
        return {"passed_count": len(ok), "total": len(ep24["test_questions"]), "rate": round(len(ok) / len(ep24["test_questions"]), 4), "passed_ids": ok}

    episodic_24turn_results = {
        "bare_base_0_history": _sc_ep(ep_base_o),
        "l1_full_24turn_kv": _sc_ep(ep_l1_o),
        "l0_parametric_session_lora_0_history": _sc_ep(ep_l0_o),
    }

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base model weights drifted")

    report = {
        "kind": "TRUE_CACHE_IN_WEIGHTS_AND_TREE_COMPOSITION_REPORT",
        "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
        "sealed_adapter_sha256": {
            "root_chronomesh_sdk": root_sha,
            "child_quota_ext": child_shas["quota"],
            "child_geo_ext": child_shas["geo"],
            "episodic_24turn_chat": ep_sha,
        },
        "private_unseen_sdk_8tasks": private_sdk_results,
        "episodic_24turn_override_16questions": episodic_24turn_results,
        "hierarchical_tree_root_plus_child_8tasks": hierarchical_tree_results,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
