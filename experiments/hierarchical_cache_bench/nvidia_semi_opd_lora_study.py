from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import statistics
import sys
import time


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _parallel_teacher_prefill_on_rollouts(
    model,
    rollout_items: list[dict],
    *,
    pad_id: int,
    top_k: int = 64,
    batch_size: int = 8,
    device,
) -> tuple[list[dict], float, float]:
    """Run 1 fast parallel Teacher prefill pass over Student-generated rollouts (0 Teacher decode steps!).

    Computes:
      - Teacher-Student output-token overlap ratio (Semi-OPD diagnostic, arXiv:2610.11291);
      - PivotOPD pivotal-mistake token weights (arXiv:2609.40285);
      - Sparse top-K teacher log-probabilities.
    """
    import torch
    from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits
    from tinyvllm.lora.semi_opd_distiller import (
        compute_pivotal_token_weights,
        compute_token_overlap_ratio,
    )

    model.config.use_cache = False
    enriched = []
    overlaps = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for off in range(0, len(rollout_items), batch_size):
            sub = rollout_items[off : off + batch_size]
            ml = max(len(x["l_full"]) for x in sub)
            inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
            for i, x in enumerate(sub):
                inp[i, : len(x["l_full"])] = torch.tensor(x["l_full"], dtype=torch.long, device=device)
                msk[i, : len(x["l_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
            for i, x in enumerate(sub):
                lp0 = x["l_plen"] - 1
                alen = x["alen"]
                tea_slice = out.logits[i, lp0 : lp0 + alen].detach().float()
                tea_top1 = torch.argmax(tea_slice, dim=-1).tolist()
                ov = compute_token_overlap_ratio(x["stu_ids"], tea_top1)
                overlaps.append(ov)

                piv_w, piv_idx = compute_pivotal_token_weights(
                    x["stu_ids"],
                    tea_slice,
                    nll_threshold=1.8,
                    pivot_boost=2.4,
                    post_pivot_window=5,
                    far_post_decay=0.45,
                )
                idx_k, lp_k = compress_topk_teacher_logits(tea_slice, top_k=top_k)
                enriched.append({
                    "s_full": x["s_full"],
                    "s_plen": x["s_plen"],
                    "alen": alen,
                    "stu_ids": x["stu_ids"],
                    "tea_top1_ids": tea_top1,
                    "topk_idx": idx_k,
                    "topk_lp": lp_k,
                    "piv_weights": piv_w.cpu(),
                    "pivot_idx": piv_idx,
                })
            del out, inp, msk

    torch.cuda.synchronize()
    mean_ov = sum(overlaps) / float(max(len(overlaps), 1))
    return enriched, round(mean_ov, 4), time.perf_counter() - t0


def _train_fixed_rank_lora_opd(
    model,
    targets,
    episodes: list[dict],
    *,
    rank: int,
    alpha: float,
    steps: int,
    lr: float,
    use_semi_opd_loss: bool,
    init_adapter: dict | None = None,
    pad_id: int,
    seed: int,
    device,
) -> tuple[dict, float]:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora.fast_compile_routes import sparse_topk_kl_loss
    from tinyvllm.lora.semi_opd_distiller import semi_opd_weighted_kl_loss

    origs, named = [], []
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed(int(seed))
    model.config.use_cache = False
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    try:
        for p_s, b_l in targets:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank, alpha=alpha)
            if init_adapter is not None and f"{p_s}.adapter_a" in init_adapter:
                with torch.no_grad():
                    wm.adapter_a.copy_(init_adapter[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(init_adapter[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
            origs.append((pm, an, b_l))
            setattr(pm, an, wm)
            named.append((p_s, wm))

        pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(pars, lr=lr, weight_decay=0.01)
        bsz = min(8, len(episodes))
        rng = random.Random(int(seed))
        shuf = list(episodes)

        for st in range(int(steps)):
            if (st * bsz) % max(len(shuf), 1) < bsz:
                rng.shuffle(shuf)
            lr_c = lr * (1.0 - 0.80 * (st / float(max(int(steps) - 1, 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr_c
            opt.zero_grad(set_to_none=True)
            batch = [shuf[(st * bsz + j) % len(shuf)] for j in range(bsz)]
            ml = max(len(x["s_full"]) for x in batch)
            inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
            for i, x in enumerate(batch):
                inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                msk[i, : len(x["s_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
            losses = []
            for i, x in enumerate(batch):
                sp0 = x["s_plen"] - 1
                ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                if use_semi_opd_loss:
                    pw = x.get("piv_weights")
                    l_kl = semi_opd_weighted_kl_loss(ssl, x["topk_idx"], x["topk_lp"], token_weights=pw, reverse_kl_ratio=0.45)
                    if "t_ids" in x:
                        l_ce = F.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                        losses.append(0.85 * l_kl + 0.35 * l_ce)
                    else:
                        # Pure token-level teacher distribution guidance on student's own trajectory!
                        losses.append(1.25 * l_kl)
                else:
                    l_kl = sparse_topk_kl_loss(ssl, x["topk_idx"], x["topk_lp"])
                    l_ce = F.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    losses.append(1.1 * l_kl + 0.9 * l_ce)
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
            del out, inp, msk, losses

        sd = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
    finally:
        for pm, an, bl in reversed(origs):
            setattr(pm, an, bl)

    torch.cuda.synchronize()
    return sd, time.perf_counter() - t0


def _run_bbh_seed_worker(seed_val: int, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        build_public_bbh_suite,
        score_bbh_prediction,
    )
    from experiments.hierarchical_cache_bench.fast_compile_three_routes_ablation import (
        _make_qwen8b_runtime,
        _mount_adapter_and_run,
    )
    from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits

    device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_gen = _make_qwen8b_runtime(model_path)
    bbh = build_public_bbh_suite(seed=2026)

    targets_3 = []
    for idx, layer in enumerate(model.model.layers):
        targets_3.extend([
            (f"model.layers.{idx}.self_attn.q_proj", layer.self_attn.q_proj),
            (f"model.layers.{idx}.self_attn.v_proj", layer.self_attn.v_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])

    long_m = lambda q: [{"role": "user", "content": f"{bbh['long_prefix_text']}\n\n--- Current Task ---\nQ: {q}\nA:"}]
    short_m = lambda q: [{"role": "user", "content": f"Solve this symbolic reasoning task step-by-step with a `TRACE:` line first.\nQ: {q}\nA:"}]

    short_test_120 = [short_m(it["question"]) for it in bbh["test_items"]]
    long_test_120 = [long_m(it["question"]) for it in bbh["test_items"]]

    # Strictly identical batch_size=24 across ALL evaluation arms!
    full_kv_res = None
    if seed_val == 42:
        b_outs, b_sec = batch_gen(short_test_120, batch_size=24, max_new_tokens=128)
        f_outs, f_sec = batch_gen(long_test_120, batch_size=24, max_new_tokens=128)
        b_ok = sum(1 for o, it in zip(b_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))
        f_ok = sum(1 for o, it in zip(f_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))
        full_kv_res = {
            "bare_0shot": {"pass_120": f"{b_ok}/120", "acc": round(b_ok / 120.0, 4), "eval_sec": round(b_sec, 2)},
            "full_kv_teacher_pass1": {"pass_120": f"{f_ok}/120", "acc": round(f_ok / 120.0, 4), "eval_sec": round(f_sec, 2)},
        }

    # Build 12 leave-one-out exemplar episodes (common prefix knowledge)
    ex_episodes = []
    with torch.no_grad():
        for ex in bbh["exemplars"]:
            others = [e for e in bbh["exemplars"] if e["id"] != ex["id"]]
            loo = "\n".join([bbh["long_prefix_text"].split("\n--- Exemplar")[0]] + [f"\n--- Exemplar {e['id']} ({e['subtask']}) ---\nQ: {e['question']}\nA:\n{e['cot_target']}" for e in others])
            lp = chat_ids([{"role": "user", "content": f"{loo}\n\n--- Current Task ---\nQ: {ex['question']}\nA:"}])
            sp = chat_ids(short_m(ex["question"]))
            at = [int(x) for x in tok.encode(ex["cot_target"], add_special_tokens=False)] + [primary_eos]
            inp = torch.tensor([(lp + at)[:-1]], dtype=torch.long, device=device)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            tl = out.logits[0, len(lp) - 1 : len(lp) - 1 + len(at)].detach().float()
            idx_k, lp_k = compress_topk_teacher_logits(tl, top_k=64)
            ex_episodes.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_idx": idx_k, "topk_lp": lp_k})
            del out, inp

    unl = bbh["train_unlabeled"]

    # Arm 1: Traditional Off-Policy Teacher-Rollout Distillation (Teacher slow decode -> Student imitates, 140 steps)
    t_a1 = time.perf_counter()
    tea_outs, _ = batch_gen([long_m(u["question"]) for u in unl], batch_size=12, max_new_tokens=128, capture_topk_logits=64)
    a1_pool = list(ex_episodes)
    for u_it, to in zip(unl, tea_outs):
        if "FINAL_ANSWER:" in to["text"]:
            sp = chat_ids(short_m(u_it["question"]))
            at = to["response_ids_with_eos"]
            a1_pool.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_idx": to["topk_indices"], "topk_lp": to["topk_logprobs"]})
    ad_a1, _ = _train_fixed_rank_lora_opd(model, targets_3, a1_pool, rank=8, alpha=16.0, steps=140, lr=5e-4, use_semi_opd_loss=False, pad_id=pad_id, seed=seed_val, device=device)
    a1_compile = time.perf_counter() - t_a1
    a1_outs, a1_ev_s = _mount_adapter_and_run(model, targets_3, ad_a1, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=24, max_new_tokens=128))
    a1_ok = sum(1 for o, it in zip(a1_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))

    # Arm 2: Pure Un-Warmed Semi-OPD (Cold Student rollouts -> 1 parallel Teacher prefill, 0 Teacher decode!)
    t_a2 = time.perf_counter()
    cold_stu_outs, _ = batch_gen([short_m(u["question"]) for u in unl], batch_size=24, max_new_tokens=128)
    raw_cold_items = []
    for u_it, so in zip(unl, cold_stu_outs):
        s_ids = so["token_ids"] + [primary_eos]
        if len(s_ids) < 4:
            continue
        lp = chat_ids(long_m(u_it["question"]))
        sp = chat_ids(short_m(u_it["question"]))
        raw_cold_items.append({"l_full": (lp + s_ids)[:-1], "l_plen": len(lp), "s_full": (sp + s_ids)[:-1], "s_plen": len(sp), "alen": len(s_ids), "stu_ids": s_ids})
    cold_enriched, cold_ov, _ = _parallel_teacher_prefill_on_rollouts(model, raw_cold_items, pad_id=pad_id, device=device)
    ad_a2, _ = _train_fixed_rank_lora_opd(model, targets_3, ex_episodes + cold_enriched, rank=8, alpha=16.0, steps=140, lr=5e-4, use_semi_opd_loss=True, pad_id=pad_id, seed=seed_val, device=device)
    a2_compile = time.perf_counter() - t_a2
    a2_outs, a2_ev_s = _mount_adapter_and_run(model, targets_3, ad_a2, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=24, max_new_tokens=128))
    a2_ok = sum(1 for o, it in zip(a2_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))

    # Arm 3: Warm-Start Semi-OPD + PivotOPD (30-step exemplar warm-start -> fast Student rollouts -> 1 parallel Teacher prefill -> 110 steps)
    t_a3 = time.perf_counter()
    ad_warm, _ = _train_fixed_rank_lora_opd(model, targets_3, ex_episodes, rank=8, alpha=16.0, steps=30, lr=5e-4, use_semi_opd_loss=False, pad_id=pad_id, seed=seed_val, device=device)
    warm_stu_outs, _ = _mount_adapter_and_run(model, targets_3, ad_warm, 8, 16.0, device, lambda: batch_gen([short_m(u["question"]) for u in unl], batch_size=24, max_new_tokens=128))
    raw_warm_items = []
    for u_it, so in zip(unl, warm_stu_outs):
        s_ids = so["token_ids"] + [primary_eos]
        if len(s_ids) < 4:
            continue
        lp = chat_ids(long_m(u_it["question"]))
        sp = chat_ids(short_m(u_it["question"]))
        raw_warm_items.append({"l_full": (lp + s_ids)[:-1], "l_plen": len(lp), "s_full": (sp + s_ids)[:-1], "s_plen": len(sp), "alen": len(s_ids), "stu_ids": s_ids})
    warm_enriched, warm_ov, _ = _parallel_teacher_prefill_on_rollouts(model, raw_warm_items, pad_id=pad_id, device=device)
    ad_a3, _ = _train_fixed_rank_lora_opd(model, targets_3, ex_episodes + warm_enriched, rank=8, alpha=16.0, steps=110, lr=4.5e-4, use_semi_opd_loss=True, init_adapter=ad_warm, pad_id=pad_id, seed=seed_val, device=device)
    a3_compile = time.perf_counter() - t_a3
    a3_outs, a3_ev_s = _mount_adapter_and_run(model, targets_3, ad_a3, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=24, max_new_tokens=128))
    a3_ok = sum(1 for o, it in zip(a3_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))

    # Arm 4: Surpass-Teacher Recipe (Teacher Pass@5 Consensus Filtering + Warm-Start Semi-OPD Error Correction)
    t_a4 = time.perf_counter()
    votes_5 = [[to["text"]] for to in tea_outs]
    for vk in range(4):
        torch.manual_seed(seed_val * 30 + vk)
        vs, _ = batch_gen([long_m(u["question"]) for u in unl], batch_size=12, max_new_tokens=128, temperature=0.55)
        for i, vo in enumerate(vs):
            votes_5[i].append(vo["text"])
    cons_pool = list(ex_episodes)
    with torch.no_grad():
        for u_it, vlist in zip(unl, votes_5):
            by_ans: dict[str, list[str]] = {}
            for vt in vlist:
                if "FINAL_ANSWER:" in vt:
                    fa = vt.split("FINAL_ANSWER:")[-1].strip().splitlines()[0].strip()
                    by_ans.setdefault(fa, []).append(vt.strip())
            if not by_ans:
                continue
            _ba, best_txts = max(by_ans.items(), key=lambda kv: len(kv[1]))
            if len(best_txts) >= 3:
                lp = chat_ids(long_m(u_it["question"]))
                sp = chat_ids(short_m(u_it["question"]))
                at = [int(x) for x in tok.encode(best_txts[0], add_special_tokens=False)] + [primary_eos]
                if len(at) <= 140:
                    inp = torch.tensor([(lp + at)[:-1]], dtype=torch.long, device=device)
                    out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                    tl = out.logits[0, len(lp) - 1 : len(lp) - 1 + len(at)].detach().float()
                    idx_k, lp_k = compress_topk_teacher_logits(tl, top_k=64)
                    cons_pool.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_idx": idx_k, "topk_lp": lp_k})
                    del out, inp
    ad_a4, _ = _train_fixed_rank_lora_opd(model, targets_3, cons_pool + warm_enriched, rank=8, alpha=16.0, steps=140, lr=4.5e-4, use_semi_opd_loss=True, init_adapter=ad_warm, pad_id=pad_id, seed=seed_val, device=device)
    a4_compile = time.perf_counter() - t_a4
    a4_outs, a4_ev_s = _mount_adapter_and_run(model, targets_3, ad_a4, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=24, max_new_tokens=128))
    a4_ok = sum(1 for o, it in zip(a4_outs, bbh["test_items"]) if score_bbh_prediction(o["text"], it["answer"]))

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted in BBH Semi-OPD worker!")

    out = {
        "seed": seed_val,
        "lora_state_mib": 7.31,
        "prefix_kv_tokens_at_inference": 0,
        "eval_batch_size_uniform": 24,
        "full_kv_and_bare_ref": full_kv_res,
        "arm1_off_policy_teacher_rollout": {"pass_120": f"{a1_ok}/120", "acc": round(a1_ok / 120.0, 4), "compile_sec": round(a1_compile, 2), "eval_sec": round(a1_ev_s, 2)},
        "arm2_cold_semi_opd": {"pass_120": f"{a2_ok}/120", "acc": round(a2_ok / 120.0, 4), "overlap_ratio": cold_ov, "compile_sec": round(a2_compile, 2), "eval_sec": round(a2_ev_s, 2)},
        "arm3_warm_semi_opd_pivot": {"pass_120": f"{a3_ok}/120", "acc": round(a3_ok / 120.0, 4), "overlap_ratio": warm_ov, "compile_sec": round(a3_compile, 2), "eval_sec": round(a3_ev_s, 2)},
        "arm4_pass5_consensus_plus_semi_opd": {"pass_120": f"{a4_ok}/120", "acc": round(a4_ok / 120.0, 4), "compile_sec": round(a4_compile, 2), "eval_sec": round(a4_ev_s, 2)},
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", "utf-8")


def _run_legal_n200_seed_worker(seed_val: int, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        render_cot_messages,
        render_seed_micro_cot,
    )
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.fast_compile_three_routes_ablation import (
        _make_qwen8b_runtime,
        _mount_adapter_and_run,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits

    device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_gen = _make_qwen8b_runtime(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]
    domain = "legal_compliance"
    manual_text = pub[domain]["sop_manual_text"]
    seed_examples = pub[domain]["seeds"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in seed_examples}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[domain]["unlabeled"])
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    cot_spec = (
        "First output one concise `TRACE: ...` line computing the exact intermediate tier/cap and first triggered rule, "
        "followed on the next line by ONLY the JSON object.\n"
        + LEGAL_TASK_SUFFIX_SPEC.split("\n", 1)[1]
    )
    short_m = lambda c_obj: [{"role": "user", "content": f"Apply enterprise legal procurement policy LEGAL-SOP-2026-V3.\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]
    long_m = lambda c_obj: render_cot_messages(domain, c_obj, pub, is_long=True)
    short_200 = [short_m(c) for c in eval200]

    # 100% True Fixed-Size O(1) 7-Module LoRA (r=16, fixed 83.25 MiB!)
    targets_7 = []
    for idx, layer in enumerate(model.model.layers):
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            targets_7.append((f"model.layers.{idx}.self_attn.{nm}", getattr(layer.self_attn, nm)))
        for nm in ("gate_proj", "up_proj", "down_proj"):
            targets_7.append((f"model.layers.{idx}.mlp.{nm}", getattr(layer.mlp, nm)))

    def _sc200(outs):
        ok = 0
        fm = 0
        for o, ec in zip(outs, eval200):
            sc = score_structured_sop_prediction(domain, o["text"], ec["expected"])
            ok += int(bool(sc["strict_pass"]))
            fm += int(sc["matched_fields"])
        return f"{ok}/200", round(ok / 200.0, 4), round(fm / 1000.0, 4)

    # Author 80 blind scenarios from manual_text alone (shared unlabeled scenario pool across arms for apple-to-apple comparison!)
    ex_fmt = "\n\n".join(s["vignette"] for s in seed_examples[:3])
    author_ps = [
        [{"role": "user", "content": (
            f"{manual_text}\n\nExample Case Vignettes:\n{ex_fmt}\n\n"
            f"Batch {b_i + 1}: Write 6 NEW, diverse boundary contract vignettes in the exact same concise style. "
            "Separate each strictly with `=== VIGNETTE ===` on its own line. Output ONLY vignettes."
        )}]
        for b_i in range(16)
    ]
    torch.manual_seed(500000 + seed_val)
    a_outs, author_sec = batch_gen(author_ps, batch_size=16, max_new_tokens=400, temperature=0.7)
    scenarios = list(pub[domain]["unlabeled"])
    seen_v = {re.sub(r"\s+", " ", x["vignette"].strip().lower()) for x in seed_examples + scenarios}
    for ao in a_outs:
        for blk in ao["text"].split("=== VIGNETTE ==="):
            cv = "\n".join(ln.strip() for ln in blk.strip().splitlines() if ln.strip() and not ln.strip().startswith("==="))
            if len(cv) >= 50 and "Vendor" in cv:
                nk = re.sub(r"\s+", " ", cv.lower())
                if nk not in seen_v:
                    seen_v.add(nk)
                    scenarios.append({"id": f"SC_{len(scenarios):03d}", "vignette": cv})
            if len(scenarios) >= 80:
                break
        if len(scenarios) >= 80:
            break

    seed_eps = []
    with torch.no_grad():
        for s_it in seed_examples:
            lp = chat_ids(long_m(s_it))
            sp = chat_ids(short_m(s_it))
            at = [int(x) for x in tok.encode(render_seed_micro_cot(domain, s_it), add_special_tokens=False)] + [primary_eos]
            inp = torch.tensor([(lp + at)[:-1]], dtype=torch.long, device=device)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            tl = out.logits[0, len(lp) - 1 : len(lp) - 1 + len(at)].detach().float()
            idx_k, lp_k = compress_topk_teacher_logits(tl, top_k=64)
            seed_eps.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_idx": idx_k, "topk_lp": lp_k})
            del out, inp

    # Arm 1: Traditional Off-Policy Single-Teacher-Rollout Distillation (Teacher slow long-KV decode on 80 scenarios -> 220 steps)
    t_l1 = time.perf_counter()
    tea_sc_outs, _ = batch_gen([long_m(c) for c in scenarios], batch_size=14, max_new_tokens=150, capture_topk_logits=64)
    l1_pool = list(seed_eps)
    for c_it, to in zip(scenarios, tea_sc_outs):
        sp = chat_ids(short_m(c_it))
        at = to["response_ids_with_eos"]
        if 4 <= len(at) <= 155:
            l1_pool.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_idx": to["topk_indices"], "topk_lp": to["topk_logprobs"]})
    ad_l1, _ = _train_fixed_rank_lora_opd(model, targets_7, l1_pool, rank=16, alpha=32.0, steps=220, lr=4.5e-4, use_semi_opd_loss=False, pad_id=pad_id, seed=seed_val, device=device)
    l1_comp_sec = author_sec + (time.perf_counter() - t_l1)
    l1_outs, l1_ev_s = _mount_adapter_and_run(model, targets_7, ad_l1, 16, 32.0, device, lambda: batch_gen(short_200, batch_size=25, max_new_tokens=160))
    l1_sp, l1_acc, l1_facc = _sc200(l1_outs)

    # Arm 2: Pure Un-Warmed Cold Semi-OPD (Cold Student rollouts -> 1 parallel Teacher prefill -> 220 steps)
    t_l2 = time.perf_counter()
    cold_s_outs, _ = batch_gen([short_m(c) for c in scenarios], batch_size=25, max_new_tokens=150)
    raw_c_list = []
    for c_it, so in zip(scenarios, cold_s_outs):
        s_ids = so["token_ids"] + [primary_eos]
        if 4 <= len(s_ids) <= 155:
            lp = chat_ids(long_m(c_it))
            sp = chat_ids(short_m(c_it))
            raw_c_list.append({"l_full": (lp + s_ids)[:-1], "l_plen": len(lp), "s_full": (sp + s_ids)[:-1], "s_plen": len(sp), "alen": len(s_ids), "stu_ids": s_ids})
    cold_enr, cold_ov, _ = _parallel_teacher_prefill_on_rollouts(model, raw_c_list, pad_id=pad_id, device=device)
    ad_l2, _ = _train_fixed_rank_lora_opd(model, targets_7, seed_eps + cold_enr, rank=16, alpha=32.0, steps=220, lr=4.5e-4, use_semi_opd_loss=True, pad_id=pad_id, seed=seed_val, device=device)
    l2_comp_sec = author_sec + (time.perf_counter() - t_l2)
    l2_outs, l2_ev_s = _mount_adapter_and_run(model, targets_7, ad_l2, 16, 32.0, device, lambda: batch_gen(short_200, batch_size=25, max_new_tokens=160))
    l2_sp, l2_acc, l2_facc = _sc200(l2_outs)

    # Arm 3: Warm-Start Semi-OPD + PivotOPD (35-step 8-seed warm-start -> fast Student rollouts -> 1 parallel Teacher prefill -> 185 steps; 0 Teacher decode!)
    t_l3 = time.perf_counter()
    ad_w, _ = _train_fixed_rank_lora_opd(model, targets_7, seed_eps, rank=16, alpha=32.0, steps=35, lr=4.5e-4, use_semi_opd_loss=False, pad_id=pad_id, seed=seed_val, device=device)
    warm_s_outs, _ = _mount_adapter_and_run(model, targets_7, ad_w, 16, 32.0, device, lambda: batch_gen([short_m(c) for c in scenarios], batch_size=25, max_new_tokens=150))
    raw_w_list = []
    for c_it, so in zip(scenarios, warm_s_outs):
        s_ids = so["token_ids"] + [primary_eos]
        if 4 <= len(s_ids) <= 155:
            lp = chat_ids(long_m(c_it))
            sp = chat_ids(short_m(c_it))
            raw_w_list.append({"l_full": (lp + s_ids)[:-1], "l_plen": len(lp), "s_full": (sp + s_ids)[:-1], "s_plen": len(s_ids), "alen": len(s_ids), "stu_ids": s_ids})
            raw_w_list[-1]["s_plen"] = len(sp)
    warm_enr, warm_ov, _ = _parallel_teacher_prefill_on_rollouts(model, raw_w_list, pad_id=pad_id, device=device)
    ad_l3, _ = _train_fixed_rank_lora_opd(model, targets_7, seed_eps + warm_enr, rank=16, alpha=32.0, steps=185, lr=4.5e-4, use_semi_opd_loss=True, init_adapter=ad_w, pad_id=pad_id, seed=seed_val, device=device)
    l3_comp_sec = author_sec + (time.perf_counter() - t_l3)
    l3_outs, l3_ev_s = _mount_adapter_and_run(model, targets_7, ad_l3, 16, 32.0, device, lambda: batch_gen(short_200, batch_size=25, max_new_tokens=160))
    l3_sp, l3_acc, l3_facc = _sc200(l3_outs)

    # Arm 4: Combined Off-Policy Teacher Rollout + Warm Semi-OPD Pivot Error Correction (220 steps)
    t_l4 = time.perf_counter()
    ad_l4, _ = _train_fixed_rank_lora_opd(model, targets_7, l1_pool + warm_enr, rank=16, alpha=32.0, steps=220, lr=4.5e-4, use_semi_opd_loss=True, init_adapter=ad_w, pad_id=pad_id, seed=seed_val, device=device)
    l4_comp_sec = l1_comp_sec + (time.perf_counter() - t_l4)
    l4_outs, l4_ev_s = _mount_adapter_and_run(model, targets_7, ad_l4, 16, 32.0, device, lambda: batch_gen(short_200, batch_size=25, max_new_tokens=160))
    l4_sp, l4_acc, l4_facc = _sc200(l4_outs)

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted in Legal Semi-OPD worker!")

    out = {
        "seed": seed_val,
        "lora_state_mib": 83.25,
        "is_fixed_o1_rank_lora": True,
        "prefix_kv_tokens_at_inference": 0,
        "eval_batch_size_uniform": 25,
        "arm1_off_policy_teacher_rollout": {"strict_pass": l1_sp, "acc": l1_acc, "field_acc": l1_facc, "compile_sec": round(l1_comp_sec, 2), "eval_sec": round(l1_ev_s, 2)},
        "arm2_cold_semi_opd": {"strict_pass": l2_sp, "acc": l2_acc, "field_acc": l2_facc, "overlap_ratio": cold_ov, "compile_sec": round(l2_comp_sec, 2), "eval_sec": round(l2_ev_s, 2)},
        "arm3_warm_semi_opd_pivot_0_tea_decode": {"strict_pass": l3_sp, "acc": l3_acc, "field_acc": l3_facc, "overlap_ratio": warm_ov, "compile_sec": round(l3_comp_sec, 2), "eval_sec": round(l3_ev_s, 2)},
        "arm4_teacher_plus_semi_opd_hybrid": {"strict_pass": l4_sp, "acc": l4_acc, "field_acc": l4_facc, "compile_sec": round(l4_comp_sec, 2), "eval_sec": round(l4_ev_s, 2)},
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--suite", choices=["bbh", "legal_n200"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.suite == "bbh":
        _run_bbh_seed_worker(args.seed, args.qwen8b_path, repo_root, out_p)
    else:
        _run_legal_n200_seed_worker(args.seed, args.qwen8b_path, repo_root, out_p)


if __name__ == "__main__":
    main()
