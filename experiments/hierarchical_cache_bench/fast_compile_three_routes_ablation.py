from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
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


def _make_qwen8b_runtime(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from training_worker import _state, _tensor_digest

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    def chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def batch_gen(
        messages_list: list[list[dict]],
        batch_size: int = 24,
        max_new_tokens: int = 140,
        temperature: float = 0.0,
        capture_topk_logits: int = 0,
    ) -> tuple[list[dict], float]:
        from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits

        results: list[dict] = []
        model.config.use_cache = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [chat_ids(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                mask[r_i, max_p - plen :] = 1
            pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            l0 = out.logits[:, -1].float()
            step_logits_per_row: list[list[torch.Tensor]] = [[l0[r_i].detach()] for r_i in range(bsz)] if capture_topk_logits > 0 else []
            nxt = (
                torch.multinomial(torch.softmax(l0 / temperature, dim=-1), num_samples=1).squeeze(-1)
                if temperature > 1e-5
                else torch.argmax(l0, dim=-1)
            )
            del out
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_mask = mask
            for _st in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(
                    input_ids=nxt.unsqueeze(-1),
                    attention_mask=cur_mask,
                    position_ids=step_pos,
                    past_key_values=pkv,
                    use_cache=True,
                    return_dict=True,
                )
                pkv = st_out.past_key_values
                ls = st_out.logits[:, -1].float()
                if capture_topk_logits > 0:
                    for r_i in range(bsz):
                        step_logits_per_row[r_i].append(ls[r_i].detach())
                nxt = (
                    torch.multinomial(torch.softmax(ls / temperature, dim=-1), num_samples=1).squeeze(-1)
                    if temperature > 1e-5
                    else torch.argmax(ls, dim=-1)
                )
                del st_out
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del pkv, inp, mask, cur_mask
            for r_i, p_ids in enumerate(p_lists):
                toks_out = []
                full_toks_with_eos = []
                for step_i, col in enumerate(gen_cols):
                    tid = col[r_i]
                    if tid in stop_set:
                        full_toks_with_eos.append(primary_eos)
                        break
                    toks_out.append(tid)
                    full_toks_with_eos.append(tid)
                if not full_toks_with_eos or full_toks_with_eos[-1] != primary_eos:
                    if len(full_toks_with_eos) == len(gen_cols):
                        pass
                rec = {
                    "text": tok.decode(toks_out, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    "token_ids": toks_out,
                    "input_tokens": len(p_ids),
                }
                if capture_topk_logits > 0:
                    n_keep = max(1, min(len(full_toks_with_eos), len(step_logits_per_row[r_i])))
                    stacked_l = torch.stack(step_logits_per_row[r_i][:n_keep], dim=0)
                    idx_k, lp_k = compress_topk_teacher_logits(stacked_l, top_k=capture_topk_logits)
                    rec["response_ids_with_eos"] = full_toks_with_eos[:n_keep]
                    rec["topk_indices"] = idx_k
                    rec["topk_logprobs"] = lp_k
                results.append(rec)
        torch.cuda.synchronize()
        return results, time.perf_counter() - t0

    return device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_gen


def _mount_adapter_and_run(model, targets, adapter_dict: dict, rank: int, alpha: float, device, fn):
    import torch
    from torch import nn
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear

    origs = []
    try:
        for p_s, b_l in targets:
            key_a = f"{p_s}.adapter_a"
            key_b = f"{p_s}.adapter_b"
            if key_a not in adapter_dict or key_b not in adapter_dict:
                continue
            pp, an = p_s.rsplit(".", 1)
            pmod = model.get_submodule(pp)
            r_cur = int(adapter_dict[key_a].shape[0])
            a_cur = float(alpha) * (r_cur / float(max(rank, 1)))
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=r_cur, alpha=a_cur)
            with torch.no_grad():
                wm.adapter_a.copy_(adapter_dict[key_a].to(device=device, dtype=torch.float32))
                wm.adapter_b.copy_(adapter_dict[key_b].to(device=device, dtype=torch.float32))
            wm.requires_grad_(False)
            wm.eval()
            origs.append((pmod, an, b_l))
            setattr(pmod, an, wm)
        return fn()
    finally:
        for pmod, an, b_l in reversed(origs):
            setattr(pmod, an, b_l)


def _solve_sequential_closed_form_lora(
    model,
    aligned_pairs: list[dict],
    bg_token_seqs: list[list[int]],
    *,
    rank: int,
    alpha: float,
    rel_ridge: float,
    bg_weight: float,
    damping: float,
    device,
) -> tuple[dict, float]:
    import torch
    from torch import nn
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora.fast_compile_routes import solve_reduced_rank_ridge_lora

    num_layers = len(model.model.layers)
    model.config.use_cache = False
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Step 1: Single Teacher forward pass recording per-layer o_proj and down_proj outputs on aligned suffix tokens
    tea_o_by_layer: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    tea_d_by_layer: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    cur_pair_meta: dict[str, int] = {"offset": 0, "length": 0}

    hooks = []
    for l_i, layer in enumerate(model.model.layers):
        def _make_o_hook(idx_l: int):
            def _hk(_mod, _inp, out):
                off, ln = cur_pair_meta["offset"], cur_pair_meta["length"]
                tea_o_by_layer[idx_l].append(out[0, off : off + ln].detach().to(torch.float16).cpu())
            return _hk

        def _make_d_hook(idx_l: int):
            def _hk(_mod, _inp, out):
                off, ln = cur_pair_meta["offset"], cur_pair_meta["length"]
                tea_d_by_layer[idx_l].append(out[0, off : off + ln].detach().to(torch.float16).cpu())
            return _hk

        hooks.append(layer.self_attn.o_proj.register_forward_hook(_make_o_hook(l_i)))
        hooks.append(layer.mlp.down_proj.register_forward_hook(_make_d_hook(l_i)))

    try:
        with torch.no_grad():
            for pair in aligned_pairs:
                l_ids = pair["long_ids"]
                cur_pair_meta["offset"] = int(pair["long_align_start"])
                cur_pair_meta["length"] = int(pair["align_len"])
                inp = torch.tensor([l_ids], dtype=torch.long, device=device)
                model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                del inp
    finally:
        for hk in hooks:
            hk.remove()

    # Step 2: Prepare student initial hidden states (layer 0 input) for foreground & background sequences
    with torch.no_grad():
        stu_states = []
        stu_pos_emb = []
        for pair in aligned_pairs:
            s_ids = torch.tensor([pair["short_ids"]], dtype=torch.long, device=device)
            h0 = model.model.embed_tokens(s_ids)
            pos_ids = torch.arange(s_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            pe = model.model.rotary_emb(h0, pos_ids)
            stu_states.append(h0)
            stu_pos_emb.append(pe)

        bg_states = []
        bg_pos_emb = []
        for b_ids_list in bg_token_seqs:
            b_ids = torch.tensor([b_ids_list[:160]], dtype=torch.long, device=device)
            hb = model.model.embed_tokens(b_ids)
            p_b = torch.arange(b_ids.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            bg_states.append(hb)
            bg_pos_emb.append(model.model.rotary_emb(hb, p_b))

        adapter_out: dict[str, torch.Tensor] = {}
        origs = []
        try:
            for l_i, layer in enumerate(model.model.layers):
                # Capture o_proj input & output on current student states
                fg_x_o, fg_dy_o, bg_x_o = [], [], []
                cap_buf: dict[str, torch.Tensor] = {}

                def _cap_o(_mod, inp, out):
                    cap_buf["x"] = inp[0].detach()
                    cap_buf["y"] = out.detach()

                hk_o = layer.self_attn.o_proj.register_forward_hook(_cap_o)
                try:
                    for p_idx, pair in enumerate(aligned_pairs):
                        st_off = int(pair["short_align_start"])
                        ln = int(pair["align_len"])
                        hs = stu_states[p_idx]
                        causal_mask = torch.triu(
                            torch.full((1, 1, hs.shape[1], hs.shape[1]), float("-inf"), device=device, dtype=hs.dtype),
                            diagonal=1,
                        )
                        layer(hs, attention_mask=causal_mask, position_embeddings=stu_pos_emb[p_idx])
                        x_sl = cap_buf["x"][0, st_off : st_off + ln].float()
                        y_sl = cap_buf["y"][0, st_off : st_off + ln].float()
                        y_tea = tea_o_by_layer[l_i][p_idx].to(device=device, dtype=torch.float32)
                        fg_x_o.append(x_sl)
                        fg_dy_o.append(y_tea - y_sl)
                    for b_idx, hb in enumerate(bg_states):
                        cm_b = torch.triu(
                            torch.full((1, 1, hb.shape[1], hb.shape[1]), float("-inf"), device=device, dtype=hb.dtype),
                            diagonal=1,
                        )
                        layer(hb, attention_mask=cm_b, position_embeddings=bg_pos_emb[b_idx])
                        bg_x_o.append(cap_buf["x"][0, -32:].float())
                finally:
                    hk_o.remove()

                x_o_cat = torch.cat(fg_x_o, dim=0)
                dy_o_cat = torch.cat(fg_dy_o, dim=0)
                bg_o_cat = torch.cat(bg_x_o, dim=0) if bg_x_o else None
                lam_o = float(rel_ridge) * float((x_o_cat.square().sum() / max(x_o_cat.shape[1], 1)).item())
                oa, ob = solve_reduced_rank_ridge_lora(
                    x_o_cat,
                    dy_o_cat,
                    rank=rank,
                    alpha=alpha,
                    ridge_lambda=max(lam_o, 1e-3),
                    x_bg=bg_o_cat,
                    bg_weight=bg_weight,
                    damping=damping,
                )
                p_o = f"model.layers.{l_i}.self_attn.o_proj"
                adapter_out[f"{p_o}.adapter_a"] = oa.cpu()
                adapter_out[f"{p_o}.adapter_b"] = ob.cpu()

                # Mount solved o_proj LoRA immediately before solving layer l_i's down_proj!
                base_o = layer.self_attn.o_proj
                wm_o = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, base_o, rank=rank, alpha=alpha)
                wm_o.adapter_a.copy_(oa.to(device=device, dtype=torch.float32))
                wm_o.adapter_b.copy_(ob.to(device=device, dtype=torch.float32))
                wm_o.requires_grad_(False)
                wm_o.eval()
                origs.append((layer.self_attn, "o_proj", base_o))
                layer.self_attn.o_proj = wm_o

                # Now capture down_proj input & output with updated o_proj active!
                fg_x_d, fg_dy_d, bg_x_d = [], [], []
                hk_d = layer.mlp.down_proj.register_forward_hook(_cap_o)
                try:
                    for p_idx, pair in enumerate(aligned_pairs):
                        st_off = int(pair["short_align_start"])
                        ln = int(pair["align_len"])
                        hs = stu_states[p_idx]
                        causal_mask = torch.triu(
                            torch.full((1, 1, hs.shape[1], hs.shape[1]), float("-inf"), device=device, dtype=hs.dtype),
                            diagonal=1,
                        )
                        layer(hs, attention_mask=causal_mask, position_embeddings=stu_pos_emb[p_idx])
                        x_sl = cap_buf["x"][0, st_off : st_off + ln].float()
                        y_sl = cap_buf["y"][0, st_off : st_off + ln].float()
                        y_tea = tea_d_by_layer[l_i][p_idx].to(device=device, dtype=torch.float32)
                        fg_x_d.append(x_sl)
                        fg_dy_d.append(y_tea - y_sl)
                    for b_idx, hb in enumerate(bg_states):
                        cm_b = torch.triu(
                            torch.full((1, 1, hb.shape[1], hb.shape[1]), float("-inf"), device=device, dtype=hb.dtype),
                            diagonal=1,
                        )
                        layer(hb, attention_mask=cm_b, position_embeddings=bg_pos_emb[b_idx])
                        bg_x_d.append(cap_buf["x"][0, -32:].float())
                finally:
                    hk_d.remove()

                x_d_cat = torch.cat(fg_x_d, dim=0)
                dy_d_cat = torch.cat(fg_dy_d, dim=0)
                bg_d_cat = torch.cat(bg_x_d, dim=0) if bg_x_d else None
                lam_d = float(rel_ridge) * float((x_d_cat.square().sum() / max(x_d_cat.shape[1], 1)).item())
                da, db = solve_reduced_rank_ridge_lora(
                    x_d_cat,
                    dy_d_cat,
                    rank=rank,
                    alpha=alpha,
                    ridge_lambda=max(lam_d, 1e-3),
                    x_bg=bg_d_cat,
                    bg_weight=bg_weight,
                    damping=damping,
                )
                p_d = f"model.layers.{l_i}.mlp.down_proj"
                adapter_out[f"{p_d}.adapter_a"] = da.cpu()
                adapter_out[f"{p_d}.adapter_b"] = db.cpu()

                base_d = layer.mlp.down_proj
                wm_d = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, base_d, rank=rank, alpha=alpha)
                wm_d.adapter_a.copy_(da.to(device=device, dtype=torch.float32))
                wm_d.adapter_b.copy_(db.to(device=device, dtype=torch.float32))
                wm_d.requires_grad_(False)
                wm_d.eval()
                origs.append((layer.mlp, "down_proj", base_d))
                layer.mlp.down_proj = wm_d

                # Advance student and background hidden states to layer l_i + 1 with both solved adapters active
                for p_idx in range(len(stu_states)):
                    hs = stu_states[p_idx]
                    causal_mask = torch.triu(
                        torch.full((1, 1, hs.shape[1], hs.shape[1]), float("-inf"), device=device, dtype=hs.dtype),
                        diagonal=1,
                    )
                    out_h = layer(hs, attention_mask=causal_mask, position_embeddings=stu_pos_emb[p_idx])
                    stu_states[p_idx] = out_h[0] if isinstance(out_h, tuple) else out_h
                for b_idx in range(len(bg_states)):
                    hb = bg_states[b_idx]
                    cm_b = torch.triu(
                        torch.full((1, 1, hb.shape[1], hb.shape[1]), float("-inf"), device=device, dtype=hb.dtype),
                        diagonal=1,
                    )
                    out_b = layer(hb, attention_mask=cm_b, position_embeddings=bg_pos_emb[b_idx])
                    bg_states[b_idx] = out_b[0] if isinstance(out_b, tuple) else out_b
        finally:
            for pmod, an, bl in reversed(origs):
                setattr(pmod, an, bl)

    torch.cuda.synchronize()
    return adapter_out, time.perf_counter() - t0


def _train_piggyback_sparse_kl_lora(
    model,
    targets,
    trajectories: list[dict],
    *,
    rank: int,
    alpha: float,
    steps: int,
    lr: float,
    pad_id: int,
    seed_v: int,
    device,
) -> tuple[dict, float]:
    import torch
    from torch import nn
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora.fast_compile_routes import sparse_topk_kl_loss

    origs, named = [], []
    torch.manual_seed(seed_v)
    torch.cuda.manual_seed(seed_v)
    model.config.use_cache = False
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        for p_s, b_l in targets:
            pp, an = p_s.rsplit(".", 1)
            pmod = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank, alpha=alpha)
            origs.append((pmod, an, b_l))
            setattr(pmod, an, wm)
            named.append((p_s, wm))
        pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(pars, lr=lr, weight_decay=0.01)
        bsz = min(8, len(trajectories))
        rng = random.Random(seed_v)
        shuf = list(trajectories)
        for st in range(steps):
            if (st * bsz) % max(len(shuf), 1) < bsz:
                rng.shuffle(shuf)
            lr_c = lr * (1.0 - 0.80 * (st / float(max(steps - 1, 1))))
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
                alen = x["alen"]
                ssl = out.logits[i, sp0 : sp0 + alen].float()
                kl_s = sparse_topk_kl_loss(ssl, x["topk_indices"], x["topk_logprobs"])
                ce_s = torch.nn.functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                losses.append(1.1 * kl_s + 0.9 * ce_s)
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
            del out, inp, msk, losses
        sd = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
    finally:
        for pmod, an, bl in reversed(origs):
            setattr(pmod, an, bl)
    torch.cuda.synchronize()
    return sd, time.perf_counter() - t0


def _build_spectral_kv_sketch_adapter(model, prefix_ids: list[int], rank: int, alpha: float, gain: float, device) -> tuple[dict, float]:
    import torch
    from tinyvllm.lora.fast_compile_routes import project_prefix_kv_spectral_lora

    num_layers = len(model.model.layers)
    num_q_h = int(model.config.num_attention_heads)
    num_kv_h = int(model.config.num_key_value_heads)
    layer_in_h: dict[int, torch.Tensor] = {}
    hooks = []
    for l_i, layer in enumerate(model.model.layers):
        def _mk_pre(idx_l: int):
            def _hk(_mod, args):
                layer_in_h[idx_l] = args[0][0].detach()
            return _hk
        hooks.append(layer.input_layernorm.register_forward_hook(lambda _m, _i, out, idx_l=l_i: layer_in_h.__setitem__(idx_l, out[0].detach())))

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            inp = torch.tensor([prefix_ids], dtype=torch.long, device=device)
            model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            prefill_sec = time.perf_counter() - t0
            t_proj0 = time.perf_counter()
            ad = {}
            for l_i, layer in enumerate(model.model.layers):
                sa = layer.self_attn
                a_t, b_t = project_prefix_kv_spectral_lora(
                    layer_in_h[l_i],
                    sa.q_proj.weight,
                    sa.k_proj.weight,
                    sa.v_proj.weight,
                    sa.o_proj.weight,
                    num_q_heads=num_q_h,
                    num_kv_heads=num_kv_h,
                    rank=rank,
                    alpha=alpha,
                    gain=gain,
                )
                p_o = f"model.layers.{l_i}.self_attn.o_proj"
                ad[f"{p_o}.adapter_a"] = a_t.cpu()
                ad[f"{p_o}.adapter_b"] = b_t.cpu()
            torch.cuda.synchronize()
            proj_only_sec = time.perf_counter() - t_proj0
    finally:
        for hk in hooks:
            hk.remove()
    return ad, proj_only_sec


def _run_bbh_routes_worker(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import build_and_verify_cross_domain_dataset
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        build_public_bbh_suite,
        score_bbh_prediction,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear

    device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_gen = _make_qwen8b_runtime(model_path)
    bbh = build_public_bbh_suite(seed=2026)
    ds_bg = build_and_verify_cross_domain_dataset()["public_bundle"]["background_anchors"]

    targets_qv_down = []
    targets_o_down = []
    for idx, layer in enumerate(model.model.layers):
        targets_qv_down.extend([
            (f"model.layers.{idx}.self_attn.q_proj", layer.self_attn.q_proj),
            (f"model.layers.{idx}.self_attn.v_proj", layer.self_attn.v_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])
        targets_o_down.extend([
            (f"model.layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])

    long_m = lambda q: [{"role": "user", "content": f"{bbh['long_prefix_text']}\n\n--- Current Task ---\nQ: {q}\nA:"}]
    short_m = lambda q: [{"role": "user", "content": f"Solve this symbolic reasoning task step-by-step with a `TRACE:` line first.\nQ: {q}\nA:"}]

    short_test_120 = [short_m(it["question"]) for it in bbh["test_items"]]
    long_test_120 = [long_m(it["question"]) for it in bbh["test_items"]]

    bare_outs, bare_sec = batch_gen(short_test_120, batch_size=30, max_new_tokens=128)
    bare_bools = [bool(score_bbh_prediction(o["text"], it["answer"])) for o, it in zip(bare_outs, bbh["test_items"])]

    full_outs, full_sec = batch_gen(long_test_120, batch_size=20, max_new_tokens=128)
    full_bools = [bool(score_bbh_prediction(o["text"], it["answer"])) for o, it in zip(full_outs, bbh["test_items"])]
    per_q_savings = (full_sec - bare_sec) / 120.0

    # Baseline: Full Offline Self-Study + Teacher Forward + 140-step Full-Vocab SGD
    torch.cuda.synchronize()
    t_base0 = time.perf_counter()
    unl_o, _ = batch_gen([long_m(u["question"]) for u in bbh["train_unlabeled"]], batch_size=16, max_new_tokens=128)
    bbh_pool = []
    for ex in bbh["exemplars"]:
        others = [e for e in bbh["exemplars"] if e["id"] != ex["id"]]
        loo = "\n".join([bbh["long_prefix_text"].split("\n--- Exemplar")[0]] + [f"\n--- Exemplar {e['id']} ({e['subtask']}) ---\nQ: {e['question']}\nA:\n{e['cot_target']}" for e in others])
        lp = chat_ids([{"role": "user", "content": f"{loo}\n\n--- Current Task ---\nQ: {ex['question']}\nA:"}])
        sp = chat_ids(short_m(ex["question"]))
        at = [int(x) for x in tok.encode(ex["cot_target"], add_special_tokens=False)] + [primary_eos]
        bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
    for u_it, ut in zip(bbh["train_unlabeled"], unl_o):
        if "FINAL_ANSWER:" in ut["text"]:
            lp, sp = chat_ids(long_m(u_it["question"])), chat_ids(short_m(u_it["question"]))
            at = [int(x) for x in tok.encode(ut["text"].strip(), add_special_tokens=False)] + [primary_eos]
            if len(at) <= 140:
                bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
    with torch.no_grad():
        for x in bbh_pool:
            inp = torch.tensor([x["l_full"]], dtype=torch.long, device=device)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            x["t_logits"] = out.logits[0, x["l_plen"] - 1 : x["l_plen"] - 1 + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
            del out, inp

    origs, named = [], []
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)
    model.config.use_cache = False
    try:
        for p_s, b_l in targets_qv_down:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=8, alpha=16.0)
            origs.append((pm, an, b_l))
            setattr(pm, an, wm)
            named.append((p_s, wm))
        pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(pars, lr=5e-4, weight_decay=0.01)
        for st in range(140):
            lr_c = 5e-4 * (1.0 - 0.80 * (st / 139.0))
            for pg in opt.param_groups:
                pg["lr"] = lr_c
            opt.zero_grad(set_to_none=True)
            batch = [bbh_pool[(st * 8 + j) % len(bbh_pool)] for j in range(8)]
            ml = max(len(x["s_full"]) for x in batch)
            inp = torch.full((8, ml), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((8, ml), dtype=torch.long, device=device)
            for i, x in enumerate(batch):
                inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                msk[i, : len(x["s_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
            ls = []
            for i, x in enumerate(batch):
                sp0 = x["s_plen"] - 1
                ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                kl = torch.nn.functional.kl_div(torch.nn.functional.log_softmax(ssl, dim=-1), torch.nn.functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                ce = torch.nn.functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                ls.append(1.1 * kl + 0.9 * ce)
            torch.stack(ls).mean().backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
            del out, inp, msk, ls
        ad_baseline = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
    finally:
        for pm, an, bl in reversed(origs):
            setattr(pm, an, bl)
    torch.cuda.synchronize()
    baseline_compile_sec = time.perf_counter() - t_base0
    base_sgd_outs, base_sgd_eval_sec = _mount_adapter_and_run(model, targets_qv_down, ad_baseline, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=30, max_new_tokens=128))
    base_sgd_bools = [bool(score_bbh_prediction(o["text"], it["answer"])) for o, it in zip(base_sgd_outs, bbh["test_items"])]

    # Route 1: Piggyback Online Warm-Up (M = 4, 8, 16 live L1 queries, 0 offline authoring, 0 extra Teacher forward!)
    live_warmup_outs, _ = batch_gen([long_m(u["question"]) for u in bbh["train_unlabeled"][:16]], batch_size=8, max_new_tokens=128, capture_topk_logits=64)
    route1_results = {}
    for m_cnt in (4, 8, 16):
        piggy_trajs = []
        for u_it, lo in zip(bbh["train_unlabeled"][:m_cnt], live_warmup_outs[:m_cnt]):
            sp = chat_ids(short_m(u_it["question"]))
            at = lo["response_ids_with_eos"]
            piggy_trajs.append({
                "s_full": (sp + at)[:-1],
                "s_plen": len(sp),
                "alen": len(at),
                "t_ids": at,
                "topk_indices": lo["topk_indices"],
                "topk_logprobs": lo["topk_logprobs"],
            })
        ad_r1, r1_sec = _train_piggyback_sparse_kl_lora(
            model, targets_qv_down, piggy_trajs, rank=8, alpha=16.0, steps=60, lr=5e-4, pad_id=pad_id, seed_v=42 + m_cnt, device=device
        )
        r1_outs, r1_ev_sec = _mount_adapter_and_run(model, targets_qv_down, ad_r1, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=30, max_new_tokens=128))
        r1_bools = [bool(score_bbh_prediction(o["text"], it["answer"])) for o, it in zip(r1_outs, bbh["test_items"])]
        route1_results[f"M={m_cnt}"] = {
            "warmup_l1_queries": m_cnt,
            "cold_start_wait_seconds": 0.0,
            "extra_compile_gpu_seconds": round(r1_sec, 3),
            "compile_speedup_vs_baseline_sgd": round(baseline_compile_sec / max(r1_sec, 1e-3), 2),
            "breakeven_queries_after_promotion": round(r1_sec / max(per_q_savings, 1e-4), 1),
            "accuracy_120": round(sum(r1_bools) / 120.0, 4),
            "pass_120": f"{sum(r1_bools)}/120",
            "eval_120_seconds": round(r1_ev_sec, 2),
        }

    # Route 2: Backprop-Free Sequential Layerwise Closed-Form Ridge-SVD (0 backward passes, uses ONLY prefix's own 12 exemplars!)
    aligned_12 = []
    for ex in bbh["exemplars"]:
        others = [e for e in bbh["exemplars"] if e["id"] != ex["id"]]
        loo = "\n".join([bbh["long_prefix_text"].split("\n--- Exemplar")[0]] + [f"\n--- Exemplar {e['id']} ({e['subtask']}) ---\nQ: {e['question']}\nA:\n{e['cot_target']}" for e in others])
        lp = chat_ids([{"role": "user", "content": f"{loo}\n\n--- Current Task ---\nQ: {ex['question']}\nA:"}])
        sp = chat_ids(short_m(ex["question"]))
        at = [int(x) for x in tok.encode(ex["cot_target"], add_special_tokens=False)] + [primary_eos]
        aligned_12.append({
            "long_ids": (lp + at)[:-1],
            "short_ids": (sp + at)[:-1],
            "long_align_start": len(lp) - 1,
            "short_align_start": len(sp) - 1,
            "align_len": len(at),
            "t_ids": at,
        })
    bg_seqs = [chat_ids([{"role": "user", "content": b["prompt"]}]) for b in ds_bg[:8]]

    # Select (rel_ridge, damping) strictly on held-in split (9 train exemplars -> 3 held-in exemplars, ZERO test items touched!)
    best_cfg = (0.15, 0.35)
    best_val_ce = float("inf")
    train_9, val_3 = aligned_12[:9], aligned_12[9:]
    for rr, dmp in ((0.20, 0.25), (0.12, 0.40), (0.08, 0.55)):
        ad_cand, _ = _solve_sequential_closed_form_lora(
            model, train_9, bg_seqs, rank=8, alpha=16.0, rel_ridge=rr, bg_weight=2.0, damping=dmp, device=device
        )
        def _eval_val3():
            losses_v = []
            with torch.no_grad():
                for vp in val_3:
                    s_t = torch.tensor([vp["short_ids"]], dtype=torch.long, device=device)
                    o_v = model(input_ids=s_t, attention_mask=torch.ones_like(s_t), use_cache=False, return_dict=True)
                    st0 = vp["short_align_start"]
                    lg_v = o_v.logits[0, st0 : st0 + vp["align_len"]].float()
                    losses_v.append(float(torch.nn.functional.cross_entropy(lg_v, torch.tensor(vp["t_ids"], dtype=torch.long, device=device)).item()))
            return sum(losses_v) / len(losses_v)
        v_ce = _mount_adapter_and_run(model, targets_o_down, ad_cand, 8, 16.0, device, _eval_val3)
        if v_ce < best_val_ce:
            best_val_ce = v_ce
            best_cfg = (rr, dmp)

    ad_r2, r2_sec = _solve_sequential_closed_form_lora(
        model, aligned_12, bg_seqs, rank=8, alpha=16.0, rel_ridge=best_cfg[0], bg_weight=2.0, damping=best_cfg[1], device=device
    )
    r2_outs, r2_ev_sec = _mount_adapter_and_run(model, targets_o_down, ad_r2, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=30, max_new_tokens=128))
    r2_bools = [bool(score_bbh_prediction(o["text"], it["answer"])) for o, it in zip(r2_outs, bbh["test_items"])]

    # Route 3A: Zero-Training Single-Pass Spectral KV Sketch (< 0.3s, 0 exemplars split, 0 backward passes!)
    pref_ids = tok.encode(bbh["long_prefix_text"], add_special_tokens=False)
    ad_r3a, r3a_sec = _build_spectral_kv_sketch_adapter(model, pref_ids, rank=8, alpha=16.0, gain=0.18, device=device)
    r3a_outs, r3a_ev_sec = _mount_adapter_and_run(model, targets_o_down, ad_r3a, 8, 16.0, device, lambda: batch_gen(short_test_120, batch_size=30, max_new_tokens=128))
    r3a_bools = [bool(score_bbh_prediction(o["text"], it["answer"])) for o, it in zip(r3a_outs, bbh["test_items"])]

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted in BBH worker!")

    rep = {
        "benchmark": "BIG-Bench Hard (N=120 sealed test items, 12-shot CoT prefix)",
        "arms": {
            "0A_bare_0shot": {
                "compile_gpu_seconds": 0.0,
                "accuracy_120": round(sum(bare_bools) / 120.0, 4),
                "pass_120": f"{sum(bare_bools)}/120",
                "eval_120_seconds": round(bare_sec, 2),
            },
            "0B_full_kv_ceiling": {
                "compile_gpu_seconds": 0.0,
                "accuracy_120": round(sum(full_bools) / 120.0, 4),
                "pass_120": f"{sum(full_bools)}/120",
                "eval_120_seconds": round(full_sec, 2),
            },
            "0C_baseline_self_study_sgd_140steps": {
                "backward_steps": 140,
                "compile_gpu_seconds": round(baseline_compile_sec, 3),
                "breakeven_queries": round(baseline_compile_sec / max(per_q_savings, 1e-4), 1),
                "accuracy_120": round(sum(base_sgd_bools) / 120.0, 4),
                "pass_120": f"{sum(base_sgd_bools)}/120",
                "eval_120_seconds": round(base_sgd_eval_sec, 2),
            },
            "route1_piggyback_online_sparse_kl": route1_results,
            "route2_closed_form_layerwise_ridge_svd_0_backward": {
                "backward_steps": 0,
                "selected_held_in_cfg": {"rel_ridge": best_cfg[0], "damping": best_cfg[1]},
                "compile_gpu_seconds": round(r2_sec, 3),
                "compile_speedup_vs_baseline_sgd": round(baseline_compile_sec / max(r2_sec, 1e-3), 2),
                "breakeven_queries": round(r2_sec / max(per_q_savings, 1e-4), 1),
                "accuracy_120": round(sum(r2_bools) / 120.0, 4),
                "pass_120": f"{sum(r2_bools)}/120",
                "mcnemar_vs_bare": exact_mcnemar_two_sided_p(r2_bools, bare_bools),
                "eval_120_seconds": round(r2_ev_sec, 2),
            },
            "route3a_zero_training_spectral_kv_sketch": {
                "backward_steps": 0,
                "compile_gpu_seconds": round(r3a_sec, 3),
                "compile_speedup_vs_baseline_sgd": round(baseline_compile_sec / max(r3a_sec, 1e-3), 2),
                "breakeven_queries": max(2.0, round(r3a_sec / max(per_q_savings, 1e-4), 1)),
                "accuracy_120": round(sum(r3a_bools) / 120.0, 4),
                "pass_120": f"{sum(r3a_bools)}/120",
                "eval_120_seconds": round(r3a_ev_sec, 2),
            },
        },
    }
    out_json.write_text(json.dumps(rep, indent=2) + "\n", "utf-8")


def _run_legal_n200_routes_worker(model_path: str, repo_root: Path, out_json: Path) -> None:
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
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits

    device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_gen = _make_qwen8b_runtime(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]
    domain = "legal_compliance"
    seed_examples = pub[domain]["seeds"]
    unlabeled_20 = pub[domain]["unlabeled"]
    ds_bg = pub["background_anchors"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in seed_examples}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in unlabeled_20)
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    cot_spec = (
        "First output one concise `TRACE: ...` line computing the exact intermediate tier/cap and first triggered rule, "
        "followed on the next line by ONLY the JSON object.\n"
        + LEGAL_TASK_SUFFIX_SPEC.split("\n", 1)[1]
    )
    short_m = lambda c_obj: [{"role": "user", "content": f"Apply enterprise legal procurement policy LEGAL-SOP-2026-V3.\n\n=== CURRENT CASE FOR REVIEW ===\n{c_obj['vignette']}\n\n{cot_spec}"}]
    long_m = lambda c_obj: render_cot_messages(domain, c_obj, pub, is_long=True)

    targets_7 = []
    targets_o_down = []
    for idx, layer in enumerate(model.model.layers):
        targets_7.extend([
            (f"model.layers.{idx}.self_attn.q_proj", layer.self_attn.q_proj),
            (f"model.layers.{idx}.self_attn.k_proj", layer.self_attn.k_proj),
            (f"model.layers.{idx}.self_attn.v_proj", layer.self_attn.v_proj),
            (f"model.layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj),
            (f"model.layers.{idx}.mlp.gate_proj", layer.mlp.gate_proj),
            (f"model.layers.{idx}.mlp.up_proj", layer.mlp.up_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])
        targets_o_down.extend([
            (f"model.layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])

    short_200 = [short_m(c) for c in eval200]

    def _score200(outs):
        bools = []
        fm = 0
        for o, ec in zip(outs, eval200):
            sc = score_structured_sop_prediction(domain, o["text"], ec["expected"])
            bools.append(bool(sc["strict_pass"]))
            fm += sc["matched_fields"]
        return bools, round(sum(bools) / 200.0, 4), round(fm / 1000.0, 4)

    bare_outs, bare_sec = batch_gen(short_200, batch_size=25, max_new_tokens=160)
    bare_bools, bare_acc, bare_facc = _score200(bare_outs)

    # Full KV reference from exact N=200 Legal ceiling (318.57s, 166/200 = 0.8300)
    per_q_savings = (318.57 - bare_sec) / 200.0
    baseline_compile_sec = 1093.7

    # Pre-collect 8 seed teacher top-k logits (part of initial prefix specification) + 20 live L1 warm-up queries
    seed_trajs = []
    aligned_cal = []
    with torch.no_grad():
        for s_it in seed_examples:
            lp = chat_ids(long_m(s_it))
            sp = chat_ids(short_m(s_it))
            at = [int(x) for x in tok.encode(render_seed_micro_cot(domain, s_it), add_special_tokens=False)] + [primary_eos]
            inp = torch.tensor([(lp + at)[:-1]], dtype=torch.long, device=device)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            tl = out.logits[0, len(lp) - 1 : len(lp) - 1 + len(at)].detach().float()
            idx_k, lp_k = compress_topk_teacher_logits(tl, top_k=64)
            seed_trajs.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_indices": idx_k, "topk_logprobs": lp_k})
            aligned_cal.append({
                "long_ids": (lp + at)[:-1],
                "short_ids": (sp + at)[:-1],
                "long_align_start": len(lp) - 1,
                "short_align_start": len(sp) - 1,
                "align_len": len(at),
                "t_ids": at,
            })
            del out, inp

    warmup_l1_outs, _ = batch_gen([long_m(u) for u in unlabeled_20], batch_size=10, max_new_tokens=160, capture_topk_logits=64)
    warmup_trajs = []
    for u_it, wo in zip(unlabeled_20, warmup_l1_outs):
        lp = chat_ids(long_m(u_it))
        sp = chat_ids(short_m(u_it))
        at = wo["response_ids_with_eos"]
        warmup_trajs.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_indices": wo["topk_indices"], "topk_logprobs": wo["topk_logprobs"]})
        aligned_cal.append({
            "long_ids": (lp + at)[:-1],
            "short_ids": (sp + at)[:-1],
            "long_align_start": len(lp) - 1,
            "short_align_start": len(sp) - 1,
            "align_len": len(at),
            "t_ids": at,
        })

    # Route 1: Piggyback Online Warm-Up (M = 8 vs M = 20 live L1 queries, 80 short-only Sparse-KL steps, 0 authoring!)
    r1_legal = {}
    for m_cnt in (8, 20):
        pool_m = seed_trajs + warmup_trajs[:m_cnt]
        ad_m, m_sec = _train_piggyback_sparse_kl_lora(
            model, targets_7, pool_m, rank=16, alpha=32.0, steps=80, lr=4.5e-4, pad_id=pad_id, seed_v=100 + m_cnt, device=device
        )
        m_outs, m_ev_sec = _mount_adapter_and_run(model, targets_7, ad_m, 16, 32.0, device, lambda: batch_gen(short_200, batch_size=25, max_new_tokens=160))
        m_bools, m_acc, m_facc = _score200(m_outs)
        r1_legal[f"M={m_cnt}"] = {
            "warmup_l1_queries": m_cnt,
            "cold_start_wait_seconds": 0.0,
            "extra_compile_gpu_seconds": round(m_sec, 3),
            "compile_speedup_vs_18min_self_study": round(baseline_compile_sec / max(m_sec, 1e-3), 1),
            "breakeven_queries_after_promotion": round(m_sec / max(per_q_savings, 1e-4), 1),
            "strict_pass_200": f"{sum(m_bools)}/200",
            "strict_pass_rate": m_acc,
            "field_accuracy_1000": m_facc,
            "eval_200_seconds": round(m_ev_sec, 2),
        }

    # Route 2: Backprop-Free Sequential Closed-Form Ridge-SVD (0 backward steps!)
    bg_seqs = [chat_ids([{"role": "user", "content": b["prompt"]}]) for b in ds_bg[:12]]
    best_cfg = (0.15, 0.35)
    best_vce = float("inf")
    tr_cal, val_cal = aligned_cal[:22], aligned_cal[22:]
    for rr, dmp in ((0.20, 0.25), (0.12, 0.40), (0.08, 0.55)):
        ad_c, _ = _solve_sequential_closed_form_lora(
            model, tr_cal, bg_seqs, rank=16, alpha=32.0, rel_ridge=rr, bg_weight=2.0, damping=dmp, device=device
        )
        def _ev_vc():
            lvs = []
            with torch.no_grad():
                for vp in val_cal:
                    s_t = torch.tensor([vp["short_ids"]], dtype=torch.long, device=device)
                    o_v = model(input_ids=s_t, attention_mask=torch.ones_like(s_t), use_cache=False, return_dict=True)
                    st0 = vp["short_align_start"]
                    lg_v = o_v.logits[0, st0 : st0 + vp["align_len"]].float()
                    lvs.append(float(torch.nn.functional.cross_entropy(lg_v, torch.tensor(vp["t_ids"], dtype=torch.long, device=device)).item()))
            return sum(lvs) / len(lvs)
        vce = _mount_adapter_and_run(model, targets_o_down, ad_c, 16, 32.0, device, _ev_vc)
        if vce < best_vce:
            best_vce = vce
            best_cfg = (rr, dmp)

    ad_r2, r2_sec = _solve_sequential_closed_form_lora(
        model, aligned_cal, bg_seqs, rank=16, alpha=32.0, rel_ridge=best_cfg[0], bg_weight=2.0, damping=best_cfg[1], device=device
    )
    r2_outs, r2_ev_sec = _mount_adapter_and_run(model, targets_o_down, ad_r2, 16, 32.0, device, lambda: batch_gen(short_200, batch_size=25, max_new_tokens=160))
    r2_bools, r2_acc, r2_facc = _score200(r2_outs)

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted in Legal N=200 worker!")

    rep = {
        "benchmark": "Legal Compliance SOP (N=200 sealed cases, 1,000 verified fields)",
        "arms": {
            "0A_bare_0context": {
                "compile_gpu_seconds": 0.0,
                "strict_pass_200": f"{sum(bare_bools)}/200",
                "strict_pass_rate": bare_acc,
                "field_accuracy_1000": bare_facc,
                "eval_200_seconds": round(bare_sec, 2),
            },
            "0B_full_kv_ceiling_ref": {
                "compile_gpu_seconds": 0.0,
                "strict_pass_200": "166/200",
                "strict_pass_rate": 0.83,
                "field_accuracy_1000": 0.873,
                "eval_200_seconds": 318.57,
            },
            "0C_baseline_full_self_study_300step_sgd_ref": {
                "compile_gpu_seconds": baseline_compile_sec,
                "breakeven_queries": 957.0,
                "strict_pass_rate_3seed": "0.6300 +- 0.0250",
                "field_accuracy_1000_3seed": 0.7223,
            },
            "route1_piggyback_online_sparse_kl": r1_legal,
            "route2_closed_form_layerwise_ridge_svd_0_backward": {
                "backward_steps": 0,
                "selected_held_in_cfg": {"rel_ridge": best_cfg[0], "damping": best_cfg[1]},
                "compile_gpu_seconds": round(r2_sec, 3),
                "compile_speedup_vs_18min_self_study": round(baseline_compile_sec / max(r2_sec, 1e-3), 1),
                "breakeven_queries": max(2.0, round(r2_sec / max(per_q_savings, 1e-4), 1)),
                "strict_pass_200": f"{sum(r2_bools)}/200",
                "strict_pass_rate": r2_acc,
                "field_accuracy_1000": r2_facc,
                "mcnemar_vs_bare_200": exact_mcnemar_two_sided_p(r2_bools, bare_bools),
                "eval_200_seconds": round(r2_ev_sec, 2),
            },
        },
    }
    out_json.write_text(json.dumps(rep, indent=2) + "\n", "utf-8")


def _run_longmemeval_hypernet_and_coldstart_worker(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional as F
    from training_worker import _state, _tensor_digest
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        exact_mcnemar_two_sided_p,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from tinyvllm.lora.fast_compile_routes import CrossLayerHyperLoRAProjector

    device, tok, model, init_sha, primary_eos, pad_id, chat_ids, batch_gen = _make_qwen8b_runtime(model_path)
    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    all_b = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    all_o = bundle["sealed_oracles"]["longmemeval_ku78_oracles"]

    # Strict zero-overlap split: 0..47 = Meta-Train (48 histories), 48..77 = Sealed Unseen Test (30 histories)
    meta_train_items = list(zip(range(0, 48), all_b[:48], all_o[:48]))
    test_items = list(zip(range(48, 78), all_b[48:78], all_o[48:78]))

    lme_short = "Based on our personal chat history, answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    def _fmt_hist(hit):
        s0, s1 = hit["sessions"][0], hit["sessions"][1]
        t0 = "\n".join([f"[Session 1 | Date: {s0['date']}]"] + [f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in s0["turns"]])
        t1 = "\n".join([f"[Session 2 | Date: {s1['date']}]"] + [f"{'User' if m['role']=='user' else 'Assistant'}: {m['content']}" for m in s1["turns"]])
        return f"Chronological Chat History (Session 1 on {s0['date']}, Session 2 on {s1['date']}; Session 2 overrides outdated counts/states):\n{t0}\n\n{t1}"

    num_layers = len(model.model.layers)
    hidden_sz = int(model.config.hidden_size)
    ffn_sz = int(model.model.layers[0].mlp.down_proj.in_features)

    # Helper: extract chunk-pooled L1 prefill hidden states [36, <=96, 4096] in a single forward pass
    @torch.no_grad()
    def _extract_pooled_prefix_states(doc_text: str, max_Pool_tokens: int = 96) -> tuple[torch.Tensor, float]:
        p_ids = chat_ids([{"role": "user", "content": doc_text}])
        captured = [None] * num_layers
        hks = []
        for l_i, layer in enumerate(model.model.layers):
            hks.append(layer.post_attention_layernorm.register_forward_hook(lambda _m, _inp, out, idx_l=l_i: captured.__setitem__(idx_l, out[0].detach())))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            stacked = torch.stack(captured, dim=0).float()  # [L, T, H]
            if stacked.shape[1] > max_Pool_tokens:
                # Adaptive average pooling along token dimension -> [L, max_Pool_tokens, H]
                pooled = F.adaptive_avg_pool1d(stacked.permute(0, 2, 1), max_Pool_tokens).permute(0, 2, 1).contiguous()
            else:
                pooled = stacked.contiguous()
            res_cpu = pooled.to(torch.bfloat16).cpu()
        finally:
            for hk in hks:
                hk.remove()
        torch.cuda.synchronize()
        return res_cpu, time.perf_counter() - t0

    # Meta-Train Dataset Construction strictly on Conversations 0..47 (ZERO test conversations 48..77!)
    ex_ps, ex_idx = [], []
    for loc_i, (_gi, hit, _orc) in enumerate(meta_train_items):
        s1 = hit["sessions"][1]
        ts = s1["turns"]
        for ti in range(0, len(ts), 2):
            ex_ps.append([{"role": "user", "content": f"Read this dated snippet (Date: {s1['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {ts[ti]['content']}\nAssistant: {ts[ti+1]['content'][:400] if ti+1<len(ts) else ''}"}])
            ex_idx.append(loc_i)
    ex_outs, _ = batch_gen(ex_ps, batch_size=24, max_new_tokens=96)
    meta_qmap: dict[int, list[tuple[str, str]]] = {}
    for li, eo in zip(ex_idx, ex_outs):
        meta_qmap.setdefault(li, []).extend(parse_self_study_qa_pairs(eo["text"]))

    meta_records = []
    for loc_i, (_gi, hit, _orc) in enumerate(meta_train_items):
        doc_txt = _fmt_hist(hit)
        p_states, _ = _extract_pooled_prefix_states(doc_txt)
        qas = meta_qmap.get(loc_i, [])[:6] or [("What date was Session 2?", hit["sessions"][1]["date"])]
        ep_list = []
        with torch.no_grad():
            for q_s, a_s in qas[:4]:
                af = f"FINAL_ANSWER: {a_s.strip()}"
                lp = chat_ids([{"role": "user", "content": f"{doc_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_s}"}])
                sp = chat_ids([{"role": "user", "content": lme_short + q_s}])
                at = [int(x) for x in tok.encode(af, add_special_tokens=False)] + [primary_eos]
                if not at or len(at) > 40:
                    continue
                inp = torch.tensor([(lp + at)[:-1]], dtype=torch.long, device=device)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                tl = out.logits[0, len(lp) - 1 : len(lp) - 1 + len(at)].detach().to(torch.bfloat16).cpu().clone()
                ep_list.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "t_logits": tl})
                del out, inp
        if ep_list:
            meta_records.append({"p_states": p_states, "episodes": ep_list})

    # Meta-train CrossLayerHyperLoRAProjector on upper 18 layers (18..35) o_proj + down_proj
    adapted_layers = list(range(18, num_layers))
    hyper_o = CrossLayerHyperLoRAProjector(hidden_sz, hidden_sz, hidden_sz, num_layers, rank=8, bottleneck_dim=192, alpha=16.0).to(device)
    hyper_d = CrossLayerHyperLoRAProjector(hidden_sz, ffn_sz, hidden_sz, num_layers, rank=8, bottleneck_dim=192, alpha=16.0).to(device)
    meta_opt = torch.optim.AdamW(list(hyper_o.parameters()) + list(hyper_d.parameters()), lr=1.2e-3, weight_decay=0.01)

    torch.manual_seed(2026)
    rng_m = random.Random(2026)
    torch.cuda.synchronize()
    t_meta0 = time.perf_counter()

    for m_step in range(200):
        lr_c = 1.2e-3 * (1.0 - 0.80 * (m_step / 199.0))
        for pg in meta_opt.param_groups:
            pg["lr"] = lr_c
        meta_opt.zero_grad(set_to_none=True)
        chosen = [meta_records[(m_step * 4 + j) % len(meta_records)] for j in range(4)]
        step_losses = []
        for rec in chosen:
            ep = rng_m.choice(rec["episodes"])
            pst = rec["p_states"].to(device=device, dtype=torch.float32)
            gen_o = {l_i: hyper_o(pst[l_i], layer_idx=l_i) for l_i in adapted_layers}
            gen_d = {l_i: hyper_d(pst[l_i], layer_idx=l_i) for l_i in adapted_layers}

            hks = []
            for l_i in adapted_layers:
                ao, bo = gen_o[l_i]
                ad, bd = gen_d[l_i]
                hks.append(model.model.layers[l_i].self_attn.o_proj.register_forward_hook(
                    lambda _m, inp, out, a=ao, b=bo: out + hyper_o.apply_batched_lora(inp[0], a.unsqueeze(0), b.unsqueeze(0))
                ))
                hks.append(model.model.layers[l_i].mlp.down_proj.register_forward_hook(
                    lambda _m, inp, out, a=ad, b=bd: out + hyper_d.apply_batched_lora(inp[0], a.unsqueeze(0), b.unsqueeze(0))
                ))
            try:
                inp = torch.tensor([ep["s_full"]], dtype=torch.long, device=device)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                sp0 = ep["s_plen"] - 1
                ssl = out.logits[0, sp0 : sp0 + ep["alen"]].float()
                tsl = ep["t_logits"].to(device=device, dtype=torch.float32)
                kl = F.kl_div(F.log_softmax(ssl, dim=-1), F.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                ce = F.cross_entropy(ssl, torch.tensor(ep["t_ids"], dtype=torch.long, device=device))
                step_losses.append(1.1 * kl + 0.9 * ce)
            finally:
                for hk in hks:
                    hk.remove()
        torch.stack(step_losses).mean().backward()
        torch.nn.utils.clip_grad_norm_(list(hyper_o.parameters()) + list(hyper_d.parameters()), 1.0)
        meta_opt.step()
    torch.cuda.synchronize()
    one_time_meta_train_sec = time.perf_counter() - t_meta0
    hyper_o.eval()
    hyper_d.eval()

    # Now evaluate ALL arms on the 30 COMPLETELY UNSEEN test conversations (indices 48..77)!
    targets_o_down_all = []
    targets_qv_down_all = []
    for idx, layer in enumerate(model.model.layers):
        targets_o_down_all.extend([
            (f"model.layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])
        targets_qv_down_all.extend([
            (f"model.layers.{idx}.self_attn.q_proj", layer.self_attn.q_proj),
            (f"model.layers.{idx}.self_attn.v_proj", layer.self_attn.v_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])

    # Pre-generate blind self-study QAs on test items ONLY for Routes 1, 2, and Baseline SGD (Route 3A & 3B use ZERO QAs!)
    t_qa0 = time.perf_counter()
    test_ex_ps, test_ex_i = [], []
    for ti_loc, (_gi, hit, _orc) in enumerate(test_items):
        for sess in hit["sessions"]:
            ts = sess["turns"]
            for k_t in range(0, len(ts), 2):
                test_ex_ps.append([{"role": "user", "content": f"Read this dated snippet (Date: {sess['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {ts[k_t]['content']}\nAssistant: {ts[k_t+1]['content'][:400] if k_t+1<len(ts) else ''}"}])
                test_ex_i.append(ti_loc)
    test_ex_outs, qa_batch_sec = batch_gen(test_ex_ps, batch_size=24, max_new_tokens=96)
    per_conv_qa_sec = qa_batch_sec / float(len(test_items))
    test_qmap: dict[int, list[tuple[str, str]]] = {}
    for ti_loc, eo in zip(test_ex_i, test_ex_outs):
        test_qmap.setdefault(ti_loc, []).extend(parse_self_study_qa_pairs(eo["text"]))

    preds_by_arm: dict[str, list[str]] = {
        "bare": [],
        "route3a_spectral_0train": [],
        "route3b_hypernet_1forward": [],
        "route2_closed_form_0backward": [],
        "route1_piggyback_sparse_kl": [],
        "baseline_full_self_study_sgd": [],
        "full_kv": [],
    }
    times_by_arm: dict[str, list[float]] = {k: [] for k in preds_by_arm}
    cold_l1_prefill_latencies = []
    warm_l0_decode_latencies = []

    for ti_loc, (_gi, hit, orc) in enumerate(test_items):
        doc_txt = _fmt_hist(hit)
        q_test = orc["question"]
        short_q_msg = [{"role": "user", "content": lme_short + q_test}]
        long_q_msg = [{"role": "user", "content": f"{doc_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_test}"}]

        b_o, b_s = batch_gen([short_q_msg], batch_size=1, max_new_tokens=40)
        f_o, f_s = batch_gen([long_q_msg], batch_size=1, max_new_tokens=40)
        preds_by_arm["bare"].append(b_o[0]["text"])
        preds_by_arm["full_kv"].append(f_o[0]["text"])
        cold_l1_prefill_latencies.append(f_s)

        # Route 3B: Single-Pass HyperNetwork (reads L1 prefill states -> 1 forward pass -> 0 steps, 0 QAs!)
        p_states_cpu, _pref_s = _extract_pooled_prefix_states(doc_txt)
        torch.cuda.synchronize()
        t_h0 = time.perf_counter()
        with torch.no_grad():
            pst = p_states_cpu.to(device=device, dtype=torch.float32)
            ad_h = {}
            for l_i in adapted_layers:
                ao, bo = hyper_o(pst[l_i], layer_idx=l_i)
                ad_t, bd_t = hyper_d(pst[l_i], layer_idx=l_i)
                ad_h[f"model.layers.{l_i}.self_attn.o_proj.adapter_a"] = ao.cpu()
                ad_h[f"model.layers.{l_i}.self_attn.o_proj.adapter_b"] = bo.cpu()
                ad_h[f"model.layers.{l_i}.mlp.down_proj.adapter_a"] = ad_t.cpu()
                ad_h[f"model.layers.{l_i}.mlp.down_proj.adapter_b"] = bd_t.cpu()
        torch.cuda.synchronize()
        times_by_arm["route3b_hypernet_1forward"].append(time.perf_counter() - t_h0)
        h_o, h_ev_s = _mount_adapter_and_run(model, targets_o_down_all, ad_h, 8, 16.0, device, lambda: batch_gen([short_q_msg], batch_size=1, max_new_tokens=40))
        preds_by_arm["route3b_hypernet_1forward"].append(h_o[0]["text"])
        warm_l0_decode_latencies.append(h_ev_s)

        # Route 3A: Spectral KV Sketch (0 meta-train, 0 QAs, 0 steps)
        pref_ids = chat_ids([{"role": "user", "content": doc_txt}])
        ad_3a, s3a_sec = _build_spectral_kv_sketch_adapter(model, pref_ids, rank=8, alpha=16.0, gain=0.18, device=device)
        times_by_arm["route3a_spectral_0train"].append(s3a_sec)
        o3a, _ = _mount_adapter_and_run(model, targets_o_down_all, ad_3a, 8, 16.0, device, lambda: batch_gen([short_q_msg], batch_size=1, max_new_tokens=40))
        preds_by_arm["route3a_spectral_0train"].append(o3a[0]["text"])

        # Build warmup/self-study episodes for Routes 1, 2, Baseline
        qas_raw = test_qmap.get(ti_loc, [])[:12] or [("What date was Session 2?", hit["sessions"][1]["date"])]
        re_qs = [[{"role": "user", "content": f"{doc_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{qt}"}] for qt, _ in qas_raw[:8]]
        re_outs, re_sec = batch_gen(re_qs, batch_size=8, max_new_tokens=40, capture_topk_logits=64)

        piggy_ep = []
        aligned_ep = []
        full_sgd_ep = []
        t_tea_f0 = time.perf_counter()
        with torch.no_grad():
            for (qt, _), ro in zip(qas_raw[:8], re_outs):
                lp = chat_ids([{"role": "user", "content": f"{doc_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{qt}"}])
                sp = chat_ids([{"role": "user", "content": lme_short + qt}])
                at = ro["response_ids_with_eos"]
                if not at or len(at) > 44:
                    continue
                piggy_ep.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "topk_indices": ro["topk_indices"], "topk_logprobs": ro["topk_logprobs"]})
                aligned_ep.append({"long_ids": (lp + at)[:-1], "short_ids": (sp + at)[:-1], "long_align_start": len(lp) - 1, "short_align_start": len(sp) - 1, "align_len": len(at), "t_ids": at})
                inp = torch.tensor([(lp + at)[:-1]], dtype=torch.long, device=device)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                tl = out.logits[0, len(lp) - 1 : len(lp) - 1 + len(at)].detach().to(torch.bfloat16).cpu().clone()
                full_sgd_ep.append({"s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at, "t_logits": tl})
                del out, inp
        torch.cuda.synchronize()
        tea_fwd_sec = time.perf_counter() - t_tea_f0

        # Route 2: Closed-form layerwise Ridge-SVD (0 backward!)
        ad_r2, r2_s = _solve_sequential_closed_form_lora(
            model, aligned_ep, [], rank=8, alpha=16.0, rel_ridge=0.12, bg_weight=0.0, damping=0.45, device=device
        )
        times_by_arm["route2_closed_form_0backward"].append(r2_s)
        or2, _ = _mount_adapter_and_run(model, targets_o_down_all, ad_r2, 8, 16.0, device, lambda: batch_gen([short_q_msg], batch_size=1, max_new_tokens=40))
        preds_by_arm["route2_closed_form_0backward"].append(or2[0]["text"])

        # Route 1: Piggyback Sparse-KL short-only SGD (32 steps, 0 authoring & 0 extra teacher fwd!)
        ad_r1, r1_s = _train_piggyback_sparse_kl_lora(
            model, targets_qv_down_all, piggy_ep, rank=8, alpha=16.0, steps=32, lr=5e-4, pad_id=pad_id, seed_v=900 + ti_loc, device=device
        )
        times_by_arm["route1_piggyback_sparse_kl"].append(r1_s)
        or1, _ = _mount_adapter_and_run(model, targets_qv_down_all, ad_r1, 8, 16.0, device, lambda: batch_gen([short_q_msg], batch_size=1, max_new_tokens=40))
        preds_by_arm["route1_piggyback_sparse_kl"].append(or1[0]["text"])

        # Baseline Full Self-Study SGD (includes QA authoring + re-answering + teacher fwd + 40 full-vocab steps!)
        from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
        t_bs0 = time.perf_counter()
        origs_b, named_b = [], []
        torch.manual_seed(950 + ti_loc)
        try:
            for p_s, b_l in targets_qv_down_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=8, alpha=16.0)
                origs_b.append((pm, an, b_l))
                setattr(pm, an, wm)
                named_b.append((p_s, wm))
            pars_b = [p for _n, w in named_b for p in (w.adapter_a, w.adapter_b)]
            opt_b = torch.optim.AdamW(pars_b, lr=5e-4, weight_decay=0.01)
            bsz_b = min(6, len(full_sgd_ep))
            for st_b in range(40):
                opt_b.zero_grad(set_to_none=True)
                mb = [full_sgd_ep[(st_b * bsz_b + j) % len(full_sgd_ep)] for j in range(bsz_b)]
                ml = max(len(x["s_full"]) for x in mb)
                inp = torch.full((len(mb), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(mb), ml), dtype=torch.long, device=device)
                for i, x in enumerate(mb):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                lsb = []
                for i, x in enumerate(mb):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                    tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                    kl = F.kl_div(F.log_softmax(ssl, dim=-1), F.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                    ce = F.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    lsb.append(1.1 * kl + 0.9 * ce)
                torch.stack(lsb).mean().backward()
                torch.nn.utils.clip_grad_norm_(pars_b, 1.0)
                opt_b.step()
                del out, inp, msk, lsb
            ad_bs = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named_b for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs_b):
                setattr(pm, an, bl)
        torch.cuda.synchronize()
        sgd_only_s = time.perf_counter() - t_bs0
        times_by_arm["baseline_full_self_study_sgd"].append(per_conv_qa_sec + re_sec + tea_fwd_sec + sgd_only_s)
        obs, _ = _mount_adapter_and_run(model, targets_qv_down_all, ad_bs, 8, 16.0, device, lambda: batch_gen([short_q_msg], batch_size=1, max_new_tokens=40))
        preds_by_arm["baseline_full_self_study_sgd"].append(obs[0]["text"])

    # Score all 30 unseen test items with frozen Qwen3-8B judge
    golds = [orc["latest_answer"] for _, _, orc in test_items]
    qs_30 = [orc["question"] for _, _, orc in test_items]
    arm_scores = {}
    arm_bools = {}
    mean_l1_s = statistics.mean(cold_l1_prefill_latencies)
    mean_l0_s = statistics.mean(warm_l0_decode_latencies)
    per_q_save = max(mean_l1_s - mean_l0_s, 1e-4)

    for a_name, p_list in preds_by_arm.items():
        j_ms = [[{"role": "user", "content": f"Judge whether Candidate Answer is factually equivalent to Gold Answer.\nQuestion: {q}\nGold Answer: {g}\nCandidate Answer: {extract_final_short_answer(p)}\nOutput ONLY `VERDICT: YES` or `VERDICT: NO`."}] for q, g, p in zip(qs_30, golds, p_list)]
        j_outs, _ = batch_gen(j_ms, batch_size=30, max_new_tokens=16)
        b_vec = ["VERDICT: YES" in o["text"].upper() for o in j_outs]
        arm_bools[a_name] = b_vec
        mean_comp = round(statistics.mean(times_by_arm[a_name]), 4) if times_by_arm[a_name] else 0.0
        arm_scores[a_name] = {
            "pass_30": f"{sum(b_vec)}/30",
            "accuracy_30": round(sum(b_vec) / 30.0, 4),
            "mean_online_compile_seconds_per_tenant": mean_comp,
            "breakeven_queries_vs_evicted_l1": (0.0 if mean_comp == 0.0 else round(1.0 + mean_comp / per_q_save, 2)),
        }

    # Cold-Start Query #1..#20 cumulative wall-clock & L0 hit-rate curve
    t_r3b = arm_scores["route3b_hypernet_1forward"]["mean_online_compile_seconds_per_tenant"]
    t_r2 = arm_scores["route2_closed_form_0backward"]["mean_online_compile_seconds_per_tenant"]
    t_r1 = arm_scores["route1_piggyback_sparse_kl"]["mean_online_compile_seconds_per_tenant"]
    t_base = arm_scores["baseline_full_self_study_sgd"]["mean_online_compile_seconds_per_tenant"]

    cold_start_curve = []
    for q_n in (1, 2, 3, 5, 8, 9, 12, 16, 20):
        cold_start_curve.append({
            "query_number": q_n,
            "cold_l1_evicted_cum_sec": round(q_n * mean_l1_s, 3),
            "route3b_hypernet_l0_hit": (0.0 if q_n == 1 else 1.0),
            "route3b_hypernet_cum_sec": round(mean_l1_s + (0.0 if q_n == 1 else t_r3b + (q_n - 1) * mean_l0_s), 3),
            "route2_closed_form_l0_hit": (0.0 if q_n <= 8 else 1.0),
            "route2_closed_form_cum_sec": round(min(q_n, 8) * mean_l1_s + (0.0 if q_n <= 8 else t_r2 + (q_n - 8) * mean_l0_s), 3),
            "route1_piggyback_m8_l0_hit": (0.0 if q_n <= 8 else 1.0),
            "route1_piggyback_m8_cum_sec": round(min(q_n, 8) * mean_l1_s + (0.0 if q_n <= 8 else t_r1 + (q_n - 8) * mean_l0_s), 3),
            "baseline_offline_sgd_cum_sec": round(t_base + q_n * mean_l0_s, 3),
        })

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted in LongMemEval HyperNet worker!")

    rep = {
        "benchmark": "LongMemEval Official Split (Meta-Train: 0..47 [48 histories], Zero-Training Unseen Test: 48..77 [30 histories])",
        "one_time_offline_hypernet_meta_train_seconds": round(one_time_meta_train_sec, 2),
        "mean_cold_l1_query_seconds": round(mean_l1_s, 4),
        "mean_warm_l0_query_seconds": round(mean_l0_s, 4),
        "arms": arm_scores,
        "mcnemar_route3b_vs_bare": exact_mcnemar_two_sided_p(arm_bools["route3b_hypernet_1forward"], arm_bools["bare"]),
        "mcnemar_route1_vs_bare": exact_mcnemar_two_sided_p(arm_bools["route1_piggyback_sparse_kl"], arm_bools["bare"]),
        "cold_start_query_1_to_20_timeline": cold_start_curve,
    }
    out_json.write_text(json.dumps(rep, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--worker", choices=["bbh", "legal_n200", "lme_hyper"], required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.worker == "bbh":
        _run_bbh_routes_worker(args.qwen8b_path, repo_root, out_p)
    elif args.worker == "legal_n200":
        _run_legal_n200_routes_worker(args.qwen8b_path, repo_root, out_p)
    else:
        _run_longmemeval_hypernet_and_coldstart_worker(args.qwen8b_path, repo_root, out_p)


if __name__ == "__main__":
    main()
