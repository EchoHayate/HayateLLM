from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def run_whitened_180keys_study(
    model_path: str,
    repo_root: Path,
    out_json: Path,
    *,
    ngram_hash_only: bool = False,
) -> None:
    _setup_imports(repo_root)
    from experiments.hierarchical_cache_bench.elastic_weight_and_tenant_codebook_study import _load_hf_8b
    from tinyvllm.lora.elastic_memory_and_tenant_codebook import (
        JointVariableSizeLinearLoRA,
        compute_surprisal_token_weights,
    )
    from tinyvllm.lora.whitened_orthogonal_memory import (
        StatefulNGramHashController,
        SubspaceWhiteningTransform,
        WhitenedOrthogonalLinearLoRA,
        WhitenedTopKSparseMemoryBank,
        fit_damped_whitening_transform,
    )

    dev, tok, model, pad_id, primary_eos, chat_ids, batch_gen = _load_hf_8b(model_path)

    # Exact same 18-module 180-fact random 5-digit authorization key benchmark (seed=20261222)!
    rng = random.Random(20261222)
    modules = []
    single_hop_std = []
    single_hop_paraphrase = []
    two_hop_single_prompt = []
    relay_specs = []

    prefixes_a = ["Node", "Vault", "Circuit", "Reactor", "Gateway", "Beacon", "Cluster", "Pipeline", "Archive"]
    prefixes_b = ["SECTOR", "TIER", "BUS", "RING", "CELL", "ZONE", "FABRIC", "PLANE", "DECK"]

    for c_idx in range(9):
        pa, pb = prefixes_a[c_idx], prefixes_b[c_idx]
        ents = [f"{pa}-{c_idx+1:02d}{chr(65+j)}" for j in range(10)]
        mids = [f"{pb}-{rng.randint(100, 999)}" for _ in range(10)]
        vals = [f"{rng.randint(10000, 99999)}" for _ in range(10)]

        doc0 = "\n".join(f"- Asset `{e}` maps to routing group `{m}`." for e, m in zip(ents, mids))
        doc1 = "\n".join(f"- Routing group `{m}` uses authorization key `{v}`." for m, v in zip(mids, vals))

        # Two blind single-hop phrasings per atomic fact (strictly 0 overlap with unseen paraphrase test templates & 0 2-hop!)
        qas0 = [
            (f"Which routing group does asset {e} map to?", f"Asset {e} maps to routing group {m}.")
            for e, m in zip(ents, mids)
        ] + [
            (f"Lookup routing group for asset {e}:", f"Asset {e} maps to routing group {m}.")
            for e, m in zip(ents, mids)
        ]
        qas1 = [
            (f"What authorization key does routing group {m} use?", f"Routing group {m} uses authorization key {v}.")
            for m, v in zip(mids, vals)
        ] + [
            (f"Lookup authorization key for routing group {m}:", f"Routing group {m} uses authorization key {v}.")
            for m, v in zip(mids, vals)
        ]
        modules.append((f"M{2*c_idx}_Asset_Group", doc0, qas0))
        modules.append((f"M{2*c_idx+1}_Group_Key", doc1, qas1))

        for j in range(3):
            single_hop_std.append((f"Which routing group does asset {ents[j]} map to?", mids[j]))
            single_hop_std.append((f"What authorization key does routing group {mids[j]} use?", vals[j]))
            # Unseen sentence structures to test whether whitening distorts under novel user phrasings!
            single_hop_paraphrase.append(
                (f"Could you tell me which routing group is assigned to asset {ents[j]}?", mids[j])
            )
            single_hop_paraphrase.append(
                (f"Please state the 5-digit authorization key configured for routing group {mids[j]}.", vals[j])
            )

        for j in range(4 if c_idx < 3 else 3):
            two_hop_single_prompt.append(
                (
                    f"Answer in two short steps (Step 1: state which routing group asset {ents[j]} maps to; Step 2: state that routing group's 5-digit authorization key): What authorization key applies to asset {ents[j]}?",
                    mids[j],
                    vals[j],
                )
            )
            relay_specs.append(
                (
                    f"Which routing group does asset {ents[j]} map to?",
                    lambda s: (re.findall(r"[A-Z]+-\d{3}", s) or ["UNKNOWN"])[0],
                    "What authorization key does routing group {mid} use?",
                    vals[j],
                )
            )

    # Precompute single-hop atomic teacher targets + blind base surprisal weights (ZERO 2-hop leakage!)
    all_single_items: list[dict] = []
    for _m_name, doc_txt, qas in modules:
        for q_s, a_s in qas:
            t_p = chat_ids([{"role": "user", "content": f"Reference Document:\n{doc_txt}\n\n{q_s}"}])
            s_p = chat_ids([{"role": "user", "content": q_s}])
            a_ids = tok.encode(a_s, add_special_tokens=False) + [primary_eos]
            t_full = torch.tensor([t_p + a_ids], dtype=torch.long, device=dev)
            s_full_t = torch.tensor([s_p + a_ids], dtype=torch.long, device=dev)
            with torch.no_grad():
                t_out = model(input_ids=t_full, use_cache=False, return_dict=True)
                t_lg = t_out.logits[0, len(t_p) - 1 : len(t_p) - 1 + len(a_ids)].detach().to(torch.bfloat16).cpu()
                b_out = model(input_ids=s_full_t, use_cache=False, return_dict=True)
                b_lg = b_out.logits[0, len(s_p) - 1 : len(s_p) - 1 + len(a_ids)].detach().float()
                tok_w = compute_surprisal_token_weights(b_lg, a_ids, boost_gain=3.5, max_nats=7.0).cpu()
            all_single_items.append(
                {"s_full": s_p + a_ids, "s_plen": len(s_p), "alen": len(a_ids), "t_lg": t_lg, "a_ids": a_ids, "tok_w": tok_w}
            )

    anchor_texts = [
        "Explain how a hash table resolves collisions in two short sentences.",
        "If a train travels 120 km in 2 hours, what is its average speed?",
    ]
    anchor_tensors = [torch.tensor([chat_ids([{"role": "user", "content": t}])], device=dev) for t in anchor_texts]
    with torch.no_grad():
        anchor_base_lps = [
            F.log_softmax(model(input_ids=at, use_cache=False).logits.float(), dim=-1).detach() for at in anchor_tensors
        ]

    # Calibrate frozen SubspaceWhiteningTransforms on Upper Layers (layers 14..35) in ONE fast no_grad pass (~1.5s)!
    # Keeping layers 0..13 base-frozen ensures base attention heads copy `Node-01A` vs `Node-01B` onto the answer span
    # with ZERO early-layer covariate drift!
    upper_start = 14
    n_layers = len(model.model.layers)
    cap_o: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(upper_start, n_layers)}
    cap_d: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(upper_start, n_layers)}
    cap_mlp_in: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(upper_start, n_layers)}

    # Also specifically measure twin cosine similarity on the exact prediction token ("group" / "key") across `Node-01A..J`!
    twin_prompt_ids = [
        chat_ids([{"role": "user", "content": f"Which routing group does asset Node-01{chr(65+j)} map to?"}])
        for j in range(10)
    ]

    whiten_o: dict[int, SubspaceWhiteningTransform] = {}
    whiten_d: dict[int, SubspaceWhiteningTransform] = {}
    whiten_mlp: dict[int, SubspaceWhiteningTransform] = {}
    whiten_dim = 512
    whiten_calib_seconds = 0.0
    exact_node01_twin_cos_before = 0.0
    exact_node01_twin_cos_after = 0.0

    if not ngram_hash_only:
        torch.cuda.synchronize(dev)
        t_wh0 = time.perf_counter()
        hks = []
        span_holder = {"s0": 0, "s1": 1}
        for l_i in range(upper_start, n_layers):
            layer = model.model.layers[l_i]
            hks.append(
                layer.self_attn.o_proj.register_forward_pre_hook(
                    lambda _m, args, idx=l_i: cap_o[idx].append(
                        args[0][0, span_holder["s0"] : span_holder["s1"]].detach().float().cpu()
                    )
                )
            )
            hks.append(
                layer.mlp.down_proj.register_forward_pre_hook(
                    lambda _m, args, idx=l_i: cap_d[idx].append(
                        args[0][0, span_holder["s0"] : span_holder["s1"]].detach().float().cpu()
                    )
                )
            )
            hks.append(
                layer.mlp.register_forward_pre_hook(
                    lambda _m, args, idx=l_i: cap_mlp_in[idx].append(
                        args[0][0, span_holder["s0"] : span_holder["s1"]].detach().float().cpu()
                    )
                )
            )

        with torch.no_grad():
            for rec in all_single_items:
                span_holder["s0"] = rec["s_plen"] - 1
                span_holder["s1"] = rec["s_plen"] - 1 + rec["alen"]
                _ = model(input_ids=torch.tensor([rec["s_full"]], device=dev), use_cache=False)
        for h in hks:
            h.remove()

        for l_i in range(upper_start, n_layers):
            whiten_o[l_i] = fit_damped_whitening_transform(
                torch.cat(cap_o[l_i], dim=0).to(dev), whiten_dim=whiten_dim, rel_reg=2e-3, max_samples=6000
            )
            whiten_d[l_i] = fit_damped_whitening_transform(
                torch.cat(cap_d[l_i], dim=0).to(dev), whiten_dim=whiten_dim, rel_reg=2e-3, max_samples=6000
            )
            whiten_mlp[l_i] = fit_damped_whitening_transform(
                torch.cat(cap_mlp_in[l_i], dim=0).to(dev), whiten_dim=whiten_dim, rel_reg=2e-3, max_samples=6000
            )
        torch.cuda.synchronize(dev)
        whiten_calib_seconds = round(time.perf_counter() - t_wh0, 2)

        twin_vecs = []
        hk_tw = model.model.layers[20].mlp.register_forward_pre_hook(
            lambda _m, args: twin_vecs.append(args[0][0, -1].detach().float())
        )
        with torch.no_grad():
            for tids in twin_prompt_ids:
                _ = model(input_ids=torch.tensor([tids], device=dev), use_cache=False)
        hk_tw.remove()
        tw_mat = torch.stack(twin_vecs, dim=0)
        tw_raw_u = F.normalize(tw_mat, p=2, dim=-1)
        off10 = ~torch.eye(10, dtype=torch.bool, device=dev)
        exact_node01_twin_cos_before = round(float((tw_raw_u @ tw_raw_u.t())[off10].mean().item()), 4)
        w20 = whiten_mlp[20]
        tw_wh = F.linear(tw_mat - w20.mean_vec.to(dev), w20.proj_matrix.to(dev))
        tw_wh_u = F.normalize(tw_wh, p=2, dim=-1)
        exact_node01_twin_cos_after = round(float((tw_wh_u @ tw_wh_u.t())[off10].abs().mean().item()), 4)

    del cap_o, cap_d
    gc.collect()
    torch.cuda.empty_cache()

    def _eval_all_metrics(prefix_doc: str = "") -> dict:
        p_std = [[{"role": "user", "content": (prefix_doc + "\n\n" + q) if prefix_doc else q}] for q, _ in single_hop_std]
        p_para = [[{"role": "user", "content": (prefix_doc + "\n\n" + q) if prefix_doc else q}] for q, _ in single_hop_paraphrase]
        p_2h = [[{"role": "user", "content": (prefix_doc + "\n\n" + q) if prefix_doc else q}] for q, _, _ in two_hop_single_prompt]

        o_std, t1 = batch_gen(p_std, 18, 40)
        o_para, t2 = batch_gen(p_para, 18, 40)
        o_2h, t3 = batch_gen(p_2h, 15, 72)

        h_std = sum(1 for pred, (_, g) in zip(o_std, single_hop_std) if g.lower() in pred.lower())
        h_para = sum(1 for pred, (_, g) in zip(o_para, single_hop_paraphrase) if g.lower() in pred.lower())
        h_2h_sp = sum(1 for pred, (_, _, fin) in zip(o_2h, two_hop_single_prompt) if fin.lower() in pred.lower())

        r_p1 = [[{"role": "user", "content": (prefix_doc + "\n\n" + q1) if prefix_doc else q1}] for q1, _, _, _ in relay_specs]
        r_o1, tr1 = batch_gen(r_p1, 15, 40)
        mids_pred = [ext_fn(txt) for txt, (_, ext_fn, _, _) in zip(r_o1, relay_specs)]
        r_p2 = [
            [{"role": "user", "content": (prefix_doc + "\n\n" + q2_t.format(mid=m)) if prefix_doc else q2_t.format(mid=m)}]
            for m, (_, _, q2_t, _) in zip(mids_pred, relay_specs)
        ]
        r_o2, tr2 = batch_gen(r_p2, 15, 40)
        h_relay = sum(1 for pred, (_, _, _, fin) in zip(r_o2, relay_specs) if fin.lower() in pred.lower())

        return {
            "single_hop_std_hits": f"{h_std}/{len(single_hop_std)}",
            "single_hop_std_acc_pct": round(100.0 * h_std / len(single_hop_std), 2),
            "single_hop_unseen_paraphrase_hits": f"{h_para}/{len(single_hop_paraphrase)}",
            "single_hop_unseen_paraphrase_acc_pct": round(100.0 * h_para / len(single_hop_paraphrase), 2),
            "two_hop_single_prompt_hits": f"{h_2h_sp}/{len(two_hop_single_prompt)}",
            "two_hop_single_prompt_acc_pct": round(100.0 * h_2h_sp / len(two_hop_single_prompt), 2),
            "two_hop_dynamic_relay_hits": f"{h_relay}/{len(relay_specs)}",
            "two_hop_dynamic_relay_acc_pct": round(100.0 * h_relay / len(relay_specs), 2),
            "eval_wall_seconds": round(t1 + t2 + t3 + tr1 + tr2, 2),
        }

    def _train_steps(
        pars: list[nn.Parameter],
        steps: int,
        base_lr: float,
        sparse_mods: list[WhitenedTopKSparseMemoryBank] | None = None,
    ) -> float:
        model.config.use_cache = False
        opt = torch.optim.AdamW(pars, lr=base_lr, weight_decay=0.005)
        bsz = 12
        rng_shuf = random.Random(20261288 + steps)
        order = list(range(len(all_single_items)))
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        cur = 0
        for st in range(steps):
            if cur + bsz > len(order):
                rng_shuf.shuffle(order)
                cur = 0
            batch = [all_single_items[i] for i in order[cur : cur + bsz]]
            cur += bsz
            lr_now = base_lr * (1.0 - 0.85 * (st / float(max(1, steps - 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)

            ml = max(len(x["s_full"]) for x in batch)
            inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
            for i, x in enumerate(batch):
                inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], device=dev)
                msk[i, : len(x["s_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False)
            ls = []
            for i, x in enumerate(batch):
                sl = out.logits[i, x["s_plen"] - 1 : x["s_plen"] - 1 + x["alen"]].float()
                tl = x["t_lg"].to(dev).float()
                tw = x["tok_w"].to(dev).float()
                per_kl = F.kl_div(F.log_softmax(sl, dim=-1), F.log_softmax(tl, dim=-1), log_target=True, reduction="none").sum(dim=-1)
                per_ce = F.cross_entropy(sl, torch.tensor(x["a_ids"], device=dev), reduction="none")
                ls.append(((per_kl + per_ce) * tw).mean())
            loss = torch.stack(ls).mean()
            if sparse_mods:
                lb = torch.stack([m.last_load_balance_loss for m in sparse_mods if m.last_load_balance_loss is not None]).mean()
                loss = loss + 0.01 * lb
            if st % 6 == 5:
                ai = (st // 6) % len(anchor_tensors)
                cur_lp = F.log_softmax(model(input_ids=anchor_tensors[ai], use_cache=False).logits.float(), dim=-1)
                loss = loss + 0.4 * F.kl_div(cur_lp, anchor_base_lps[ai], log_target=True, reduction="batchmean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
        torch.cuda.synchronize(dev)
        return time.perf_counter() - t0

    arms: dict[str, dict] = {}
    n_steps = 260
    hidden_d = int(model.config.hidden_size)

    if ngram_hash_only:
        # Arm 5 (Solution 2): Causal Token N-Gram Hash Weight Table (early/mid layers 3, 7, 11, 15) + rsLoRA readout!
        # Strictly 0 regexes, 0 string rules, 0 prefix KV, 0 two-hop training leakage!
        torch.manual_seed(3005)
        saved_h, pars_h = [], []
        hash_layers = [model.model.layers[idx] for idx in (3, 7, 11, 15)]
        ctrl = StatefulNGramHashController(
            model.model.embed_tokens, hash_layers, hidden_size=hidden_d, num_buckets=4096, device=dev, scale=2.2
        )
        bytes_h = ctrl.total_weight_bytes_bf16()
        try:
            for l_i in range(14, n_layers):
                layer = model.model.layers[l_i]
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    orig = getattr(layer.self_attn, nm)
                    w = JointVariableSizeLinearLoRA(orig, rank=32, alpha=16.0, rank_stabilized=True)
                    saved_h.append((layer.self_attn, nm, orig))
                    setattr(layer.self_attn, nm, w)
                    pars_h.extend(w.trainable_adapter_parameters())
                    bytes_h += w.total_weight_bytes_bf16()
                orig_d = layer.mlp.down_proj
                wd = JointVariableSizeLinearLoRA(orig_d, rank=96, alpha=16.0, rank_stabilized=True)
                saved_h.append((layer.mlp, "down_proj", orig_d))
                layer.mlp.down_proj = wd
                pars_h.extend(wd.trainable_adapter_parameters())
                bytes_h += wd.total_weight_bytes_bf16()

            # Separate higher lr for disjoint sparse hash embedding buckets (zero gradient collision -> fast step size!)
            model.config.use_cache = False
            opt = torch.optim.AdamW(
                [
                    {"params": ctrl.trainable_parameters(), "lr": 1.8e-2, "weight_decay": 0.0},
                    {"params": pars_h, "lr": 8.0e-4, "weight_decay": 0.005},
                ]
            )
            bsz = 12
            rng_shuf = random.Random(20261295)
            order = list(range(len(all_single_items)))
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            cur = 0
            for st in range(n_steps):
                if cur + bsz > len(order):
                    rng_shuf.shuffle(order)
                    cur = 0
                batch = [all_single_items[i] for i in order[cur : cur + bsz]]
                cur += bsz
                decay = 1.0 - 0.85 * (st / float(max(1, n_steps - 1)))
                opt.param_groups[0]["lr"] = 1.8e-2 * decay
                opt.param_groups[1]["lr"] = 8.0e-4 * decay
                opt.zero_grad(set_to_none=True)

                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=dev)
                msk = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
                for i, x in enumerate(batch):
                    # Left-pad or right-pad? In training `s_plen` assumes index 0 start -> right-pad is exact causal!
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], device=dev)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False)
                ls = []
                for i, x in enumerate(batch):
                    sl = out.logits[i, x["s_plen"] - 1 : x["s_plen"] - 1 + x["alen"]].float()
                    tl = x["t_lg"].to(dev).float()
                    tw = x["tok_w"].to(dev).float()
                    per_kl = F.kl_div(F.log_softmax(sl, dim=-1), F.log_softmax(tl, dim=-1), log_target=True, reduction="none").sum(dim=-1)
                    per_ce = F.cross_entropy(sl, torch.tensor(x["a_ids"], device=dev), reduction="none")
                    ls.append(((per_kl + per_ce) * tw).mean())
                loss = torch.stack(ls).mean()
                if st % 6 == 5:
                    ai = (st // 6) % len(anchor_tensors)
                    cur_lp = F.log_softmax(model(input_ids=anchor_tensors[ai], use_cache=False).logits.float(), dim=-1)
                    loss = loss + 0.4 * F.kl_div(cur_lp, anchor_base_lps[ai], log_target=True, reduction="batchmean")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ctrl.trainable_parameters() + pars_h, 1.5)
                opt.step()
            torch.cuda.synchronize(dev)
            dt_h = time.perf_counter() - t0

            res_h = _eval_all_metrics("")
            res_h["train_seconds"] = round(dt_h, 2)
            res_h["total_weight_mib"] = round(bytes_h / (1024**2), 2)
            res_h["ngram_hash_table_mib"] = round(ctrl.total_weight_bytes_bf16() / (1024**2), 2)
            arms["5_solution2_lexical_ngram_hash_pure_weight"] = res_h
        finally:
            ctrl.remove()
            for p, at, orig in reversed(saved_h):
                setattr(p, at, orig)

        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"arms": arms}, indent=2) + "\n", "utf-8")
        return

    arms["0_bare_base"] = _eval_all_metrics("")
    all_docs = "\n\n".join(f"[{nm}]\n{txt}" for nm, txt, _ in modules)
    arms["1_full_kv_all_18_modules"] = _eval_all_metrics(all_docs)

    # Arm 2: Unwhitened rsLoRA on exact same upper layers (layers 14..35, rank=448) & exact same 260 steps + surprisal weights!
    torch.manual_seed(3001)
    saved_u, pars_u = [], []
    bytes_u = 0
    try:
        for l_i in range(upper_start, n_layers):
            layer = model.model.layers[l_i]
            wo = JointVariableSizeLinearLoRA(layer.self_attn.o_proj, rank=whiten_dim, alpha=16.0, rank_stabilized=True)
            wd = JointVariableSizeLinearLoRA(layer.mlp.down_proj, rank=whiten_dim, alpha=16.0, rank_stabilized=True)
            saved_u.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
            saved_u.append((layer.mlp, "down_proj", layer.mlp.down_proj))
            layer.self_attn.o_proj = wo
            layer.mlp.down_proj = wd
            pars_u.extend(wo.trainable_adapter_parameters() + wd.trainable_adapter_parameters())
            bytes_u += wo.total_weight_bytes_bf16() + wd.total_weight_bytes_bf16()
        dt_u = _train_steps(pars_u, steps=n_steps, base_lr=6e-4)
        res_u = _eval_all_metrics("")
        res_u["train_seconds"] = round(dt_u, 2)
        res_u["total_weight_mib"] = round(bytes_u / (1024**2), 2)
        arms["2_unwhitened_rslora_same_layers_and_steps"] = res_u
    finally:
        for p, at, orig in reversed(saved_u):
            setattr(p, at, orig)

    # Arm 3: Whitened Orthogonal Linear LoRA (layers 14..35, whiten_dim=448, exact same 260 steps!)
    torch.manual_seed(3002)
    saved_w, pars_w = [], []
    bytes_w_merged_equiv = 0
    bytes_w_unmerged = 0
    try:
        for l_i in range(upper_start, n_layers):
            layer = model.model.layers[l_i]
            wo = WhitenedOrthogonalLinearLoRA(layer.self_attn.o_proj, whiten_o[l_i], alpha=20.0)
            wd = WhitenedOrthogonalLinearLoRA(layer.mlp.down_proj, whiten_d[l_i], alpha=20.0)
            saved_w.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
            saved_w.append((layer.mlp, "down_proj", layer.mlp.down_proj))
            layer.self_attn.o_proj = wo
            layer.mlp.down_proj = wd
            pars_w.extend(wo.trainable_adapter_parameters() + wd.trainable_adapter_parameters())
            bytes_w_unmerged += wo.unmerged_weight_bytes_bf16() + wd.unmerged_weight_bytes_bf16()
        dt_w = _train_steps(pars_w, steps=n_steps, base_lr=3.2e-3)
        res_w = _eval_all_metrics("")
        res_w["whiten_calib_seconds"] = whiten_calib_seconds
        res_w["train_seconds"] = round(dt_w, 2)
        res_w["unmerged_weight_mib"] = round(bytes_w_unmerged / (1024**2), 2)
        res_w["merged_into_base_extra_mib"] = 0.0
        arms["3_whitened_orthogonal_linear_pure_weight"] = res_w
    finally:
        for p, at, orig in reversed(saved_w):
            setattr(p, at, orig)

    # Arm 4: Whitened Orthogonal Top-4 Micro-Expert Sparse Memory (layers 14..35, 1080 slots/layer, top_k=4!)
    torch.manual_seed(3003)
    saved_s, pars_s, sp_mods = [], [], []
    bytes_s = 0
    hidden_d = int(model.config.hidden_size)
    try:
        for l_i in range(upper_start, n_layers):
            layer = model.model.layers[l_i]
            wo = WhitenedOrthogonalLinearLoRA(layer.self_attn.o_proj, whiten_o[l_i], alpha=16.0)
            mb = WhitenedTopKSparseMemoryBank(
                layer.mlp,
                in_features=hidden_d,
                out_features=hidden_d,
                whitening=whiten_mlp[l_i],
                num_slots=1080,
                top_k=4,
                temperature=28.0,
                scale=3.2,
            )
            mb.seed_keys_from_raw_states(torch.cat(cap_mlp_in[l_i], dim=0).to(dev))
            mb.train()
            saved_s.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
            saved_s.append((layer, "mlp", layer.mlp))
            layer.self_attn.o_proj = wo
            layer.mlp = mb
            sp_mods.append(mb)
            pars_s.extend(wo.trainable_adapter_parameters() + mb.trainable_adapter_parameters())
            bytes_s += wo.unmerged_weight_bytes_bf16() + mb.total_weight_bytes_bf16()
        dt_s = _train_steps(pars_s, steps=n_steps, base_lr=3.0e-3, sparse_mods=sp_mods)
        for mb in sp_mods:
            mb.eval()
        res_s = _eval_all_metrics("")
        res_s["whiten_calib_seconds"] = whiten_calib_seconds
        res_s["train_seconds"] = round(dt_s, 2)
        res_s["total_weight_mib"] = round(bytes_s / (1024**2), 2)
        arms["4_whitened_orthogonal_top4_sparse_micro_experts"] = res_s
    finally:
        for p, at, orig in reversed(saved_s):
            setattr(p, at, orig)

    summary = {
        "experiment": "High-Load 18-Module 180 Random 5-Digit Keys + 30 Unseen 2-Hop + 54 Unseen Paraphrases: Unwhitened vs ZCA-Whitened Pure Weights",
        "num_atomic_facts": 180,
        "zero_two_hop_training_leakage": True,
        "zero_prefix_kv_at_inference": True,
        "twin_crowding_diagnostic_layer20_node01A_to_01J": {
            "mean_cosine_similarity_before_whitening": exact_node01_twin_cos_before,
            "mean_abs_cosine_similarity_after_whitening": exact_node01_twin_cos_after,
            "whitening_calibration_seconds": whiten_calib_seconds,
        },
        "previous_round1_best_reference": {
            "1_hop_std_acc_pct": 29.63,
            "2_hop_acc_pct": 0.0,
        },
        "arms": arms,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--ngram-hash-only", action="store_true")
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    run_whitened_180keys_study(
        args.model_path, Path(args.repo_root).resolve(), Path(args.out_json), ngram_hash_only=args.ngram_hash_only
    )


if __name__ == "__main__":
    main()
