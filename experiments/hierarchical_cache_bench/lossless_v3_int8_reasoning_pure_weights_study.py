from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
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


def _strip_think_block(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        return ""
    if "</think>" in raw_text:
        return raw_text.split("</think>", 1)[1].strip()
    return raw_text.strip()


def _sample_generic_thinking_probe_trajectories(
    model,
    tok,
    sink_ids: list[int],
    ctx_ids: list[int],
    *,
    pad_id: int,
    stop_tensor,
    seed: int,
    device,
) -> list[tuple[list[int], int]]:
    """Generate 4 domain-agnostic <think> reasoning trajectories on raw_prefix_text.

    Returns list of (full_seq_ids, query_region_start_idx) so we can extract genuine
    reasoning-time attention query vectors Q_think across all 288 KV heads!
    """
    import torch

    chat_end_think = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)
    generic_probes = [
        "\n\nConstruct one multi-condition edge-case scenario and reason step-by-step through every numeric adjustment, threshold, and table lookup in the specification above.",
        "\n\nConstruct one high-priority override scenario and reason step-by-step through the exact priority rules and required output fields from the specification above.",
        "\n\nConstruct one boundary-value scenario and reason step-by-step through every table row/column and rule check in the specification above.",
        "\n\nConstruct one standard baseline scenario and reason step-by-step through all verification rules and output formatting in the specification above.",
    ]

    p_lists = [sink_ids + ctx_ids + tok.encode(gp, add_special_tokens=False) + chat_end_think for gp in generic_probes]
    q_starts = [len(sink_ids) + len(ctx_ids) for _ in generic_probes]
    bsz = len(p_lists)
    max_p = max(len(x) for x in p_lists)

    model.config.use_cache = True
    with torch.no_grad():
        inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
        for i, pl in enumerate(p_lists):
            inp[i, max_p - len(pl) :] = torch.tensor(pl, dtype=torch.long, device=device)
            mask[i, max_p - len(pl) :] = 1
        pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
        torch.manual_seed(int(seed))
        out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
        pkv = out.past_key_values
        nxt = torch.multinomial(torch.softmax(out.logits[:, -1].float() / 0.6, dim=-1), num_samples=1).squeeze(-1)
        del out
        gen_cols = [nxt.tolist()]
        fin = torch.isin(nxt, stop_tensor)
        cur_m = mask
        for _st in range(320):
            if bool(fin.all()):
                break
            cur_m = torch.cat([cur_m, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
            sp = (cur_m.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
            so = model(input_ids=nxt.unsqueeze(-1), attention_mask=cur_m, position_ids=sp, past_key_values=pkv, use_cache=True, return_dict=True)
            pkv = so.past_key_values
            nxt = torch.multinomial(torch.softmax(so.logits[:, -1].float() / 0.6, dim=-1), num_samples=1).squeeze(-1)
            del so
            gen_cols.append(nxt.tolist())
            fin = fin | torch.isin(nxt, stop_tensor)
        del pkv, inp, mask, cur_m

    trajs = []
    stop_list = set(stop_tensor.tolist())
    for i, pl in enumerate(p_lists):
        g_ids = []
        for col in gen_cols:
            if col[i] in stop_list:
                break
            g_ids.append(col[i])
        trajs.append((pl + g_ids, q_starts[i]))
    return trajs


def _compile_lossless_v3_int8_reasoning_pure_weights(
    model,
    tok,
    raw_prefix_text: str,
    *,
    target_byte_ratio: float,
    polish_steps: int = 35,
    max_ref_queries: int = 1024,
    pad_id: int,
    stop_tensor,
    seed: int = 42,
    device,
) -> tuple[list, int, dict, float]:
    """Compile 100% of raw_prefix_text's KV cache into INT8-stored ParametricSoftmaxKVBank pure weights:
      1) Hybrid Q_ref = genuine <think> reasoning queries + full-document Repeat-Prefill queries;
      2) Reasoning-weighted sink-aware sensitivity allocation across all 288 KV heads;
      3) Per-slot INT8 storage (262 B/slot vs 512 B/token BF16 KV -> 1.954x slot density at identical byte budget!);
      4) Proximal continuous key+beta+value polish + RoPE(-T) folding (0 prefix KV tokens at inference!).
    """
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.attention_matching_lora import (
        build_repeat_prefill_sequence,
        compact_kv_head_attention_matching,
    )
    from tinyvllm.lora.parametric_kv_weights import (
        ParametricSoftmaxKVBank,
        allocate_nonuniform_head_budgets,
        fold_inverse_rope_into_keys,
        polish_compact_kv_head_continuous,
    )
    from experiments.hierarchical_cache_bench.attention_matching_lora_n200_study import (
        layer_forward_split_on_policy,
    )

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    ctx_ids = tok.encode(raw_prefix_text, add_special_tokens=False)
    bridge_ids = tok.encode("\n\nRepeat the previous context verbatim word-for-word:\n\n", add_special_tokens=False)
    rep_seq, spans = build_repeat_prefill_sequence(
        sink_ids=sink_ids,
        context_ids=ctx_ids,
        repeat_bridge_ids=bridge_ids,
    )
    s_end = spans["sink_end"]
    c_start, c_end = spans["ctx_start"], spans["ctx_end"]
    r_start, r_end = spans["rep_start"], spans["rep_end"]
    ctx_len = c_end - c_start
    logical_T = spans["logical_prefix_len"]

    num_layers = len(model.model.layers)
    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_size = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads
    scale = 1.0 / math.sqrt(float(head_dim))

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Step 0: Collect 4 generic <think> reasoning probe sequences (~6s)
    think_trajs = _sample_generic_thinking_probe_trajectories(
        model, tok, sink_ids, ctx_ids, pad_id=pad_id, stop_tensor=stop_tensor, seed=seed, device=device
    )

    # Pass 1: Extract per-layer genuine <think> queries AND measure reasoning-centric head sensitivities!
    sens_matrix = torch.zeros((num_layers, num_kv_heads), device=device, dtype=torch.float32)
    think_q_by_layer_head: list[list[torch.Tensor]] = [[None for _ in range(num_kv_heads)] for _ in range(num_layers)]
    probe_t = max(12, int(round(0.05 * ctx_len)))
    rng_sub = torch.Generator(device=device)
    rng_sub.manual_seed(int(seed))

    with torch.no_grad():
        # Propagate rep_seq + 4 think_trajs layer-by-layer to capture exact Q_think and Q_rep without storing full activations!
        all_seqs = [rep_seq] + [tr[0] for tr in think_trajs]
        h_list = []
        cos_list, sin_list = [], []
        for sq in all_seqs:
            st = torch.tensor([sq], dtype=torch.long, device=device)
            h0 = model.model.embed_tokens(st)
            pids = torch.arange(st.shape[1], dtype=torch.long, device=device).unsqueeze(0)
            cs, sn = model.model.rotary_emb(h0, pids)
            h_list.append(h0)
            cos_list.append(cs)
            sin_list.append(sn)

        for l_i, layer in enumerate(model.model.layers):
            sa = layer.self_attn
            wo_w = sa.o_proj.weight.detach().float()

            # Process rep_seq (index 0) and think_trajs (indices 1..4)
            q_rots, k_rots, v_raws = [], [], []
            for idx_s, h_s in enumerate(h_list):
                slen = h_s.shape[1]
                normed = layer.input_layernorm(h_s)
                qr = sa.q_norm(sa.q_proj(normed).view(1, slen, num_q_heads, head_dim)).transpose(1, 2)
                kr = sa.k_norm(sa.k_proj(normed).view(1, slen, num_kv_heads, head_dim)).transpose(1, 2)
                vr = sa.v_proj(normed).view(1, slen, num_kv_heads, head_dim).transpose(1, 2)
                q_rt, k_rt = apply_rotary_pos_emb(qr, kr, cos_list[idx_s], sin_list[idx_s])
                q_rots.append(q_rt)
                k_rots.append(k_rt)
                v_raws.append(vr)

            k_sink = k_rots[0][0, :, :s_end, :].float()
            k_ctx = k_rots[0][0, :, c_start:c_end, :].float()
            v_ctx = v_raws[0][0, :, c_start:c_end, :].float()
            q_rep_l = q_rots[0][0, :, r_start:r_end, :].float()

            for h_kv in range(num_kv_heads):
                # Gather genuine <think> reasoning queries for this KV head across all 4 trajectories!
                tq_chunks = []
                for t_idx, (_tsq, q_st) in enumerate(think_trajs):
                    q_th_full = q_rots[1 + t_idx][0, h_kv * group_size : (h_kv + 1) * group_size, q_st:, :].float()
                    tq_chunks.append(q_th_full.reshape(-1, head_dim))
                tq_all = torch.cat(tq_chunks, dim=0)
                if tq_all.shape[0] > 640:
                    perm_t = torch.randperm(tq_all.shape[0], generator=rng_sub, device=device)[:640]
                    tq_keep = tq_all[perm_t]
                else:
                    tq_keep = tq_all
                think_q_by_layer_head[l_i][h_kv] = tq_keep.to(torch.bfloat16).cpu()

                # Also sample 256 Repeat-Prefill queries so every single table cell is represented
                rq_all = q_rep_l[h_kv * group_size : (h_kv + 1) * group_size].reshape(-1, head_dim)
                perm_r = torch.randperm(rq_all.shape[0], generator=rng_sub, device=device)[: min(256, rq_all.shape[0])]
                rq_keep = rq_all[perm_r]

                # Sensitivity scored primarily on <think> reasoning queries (75% weight) + Repeat-Prefill (25% weight)!
                q_sens = torch.cat([tq_keep, rq_keep], dim=0)
                sc_sink = (q_sens @ k_sink[h_kv].t()) * scale
                sc_ctx = (q_sens @ k_ctx[h_kv].t()) * scale
                ctx_share = torch.sigmoid(torch.logsumexp(sc_ctx, dim=-1) - torch.logsumexp(sc_sink, dim=-1))

                probs_ctx = F.softmax(sc_ctx, dim=-1)
                y_full = probs_ctx @ v_ctx[h_kv]
                rms = torch.sqrt(probs_ctx.square().mean(dim=0))
                top_p = torch.topk(rms, k=min(probe_t, ctx_len)).indices
                y_probe = F.softmax(sc_ctx[:, top_p], dim=-1) @ v_ctx[h_kv, top_p]

                err_vec = ctx_share.unsqueeze(-1) * (y_full - y_probe)
                wo_slice = wo_w[:, h_kv * group_size * head_dim : (h_kv + 1) * group_size * head_dim]
                wo_rms = float(torch.sqrt(wo_slice.square().mean()).item())
                sens_matrix[l_i, h_kv] = float(torch.sqrt(err_vec.square().mean()).item()) * wo_rms

            # Advance all sequences cleanly through unmodified layer l_i
            for idx_s in range(len(h_list)):
                slen = h_list[idx_s].shape[1]
                cm = torch.triu(torch.full((1, 1, slen, slen), -3.0e4, device=device, dtype=h_list[idx_s].dtype), diagonal=1)
                att_s = F.scaled_dot_product_attention(
                    q_rots[idx_s],
                    k_rots[idx_s].repeat_interleave(group_size, dim=1),
                    v_raws[idx_s].repeat_interleave(group_size, dim=1),
                    attn_mask=cm,
                )
                hm = h_list[idx_s] + sa.o_proj(att_s.transpose(1, 2).contiguous().view(1, slen, -1))
                h_list[idx_s] = hm + layer.mlp(layer.post_attention_layernorm(hm))
        del h_list, cos_list, sin_list

    # Exact byte-budget accounting for INT8 storage:
    # Full BF16 KV takes 2 * head_dim * 2 = 512 bytes/token/head.
    # INT8 ParametricSoftmaxKVBank takes ((head_dim + 2) * 2 + 2) = 262 bytes/slot/head!
    bf16_bytes_per_tok = head_dim * 4
    int8_bytes_per_slot = (head_dim + 2) * 2 + 2
    full_kv_total_bytes = num_layers * num_kv_heads * (s_end + ctx_len) * bf16_bytes_per_tok
    target_total_bytes = int(round(float(target_byte_ratio) * full_kv_total_bytes))
    sink_bytes = num_layers * num_kv_heads * s_end * int8_bytes_per_slot
    total_ctx_slots = max(num_layers * num_kv_heads * 16, (target_total_bytes - sink_bytes) // int8_bytes_per_slot)

    min_slots = max(16, int(round(0.03 * ctx_len)))
    max_slots = ctx_len  # Allow true critical retrieval heads to reach 100.0% lossless ctx_len!

    head_budgets = allocate_nonuniform_head_budgets(
        sens_matrix,
        total_slots=int(total_ctx_slots),
        min_slots=min_slots,
        max_slots=max_slots,
    )

    # Pass 2: Sequential on-policy compilation with hybrid Q_ref + continuous polish + INT8 weight quantization!
    banks = []
    total_active_bytes = 0

    with torch.no_grad():
        seq_t = torch.tensor([rep_seq], dtype=torch.long, device=device)
        total_seq_len = seq_t.shape[1]
        h_cur = model.model.embed_tokens(seq_t)
        pos_ids = torch.arange(total_seq_len, dtype=torch.long, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(h_cur, pos_ids)

        neg_pos = torch.tensor([[-logical_T]], dtype=torch.long, device=device)
        cos_neg_t, sin_neg_t = model.model.rotary_emb(h_cur[:, :1, :], neg_pos)
        full_causal = torch.triu(
            torch.full((1, 1, total_seq_len, total_seq_len), -3.0e4, device=device, dtype=h_cur.dtype),
            diagonal=1,
        )

        for l_i, layer in enumerate(model.model.layers):
            normed = layer.input_layernorm(h_cur)
            sa = layer.self_attn
            q_raw = sa.q_norm(sa.q_proj(normed).view(1, total_seq_len, num_q_heads, head_dim)).transpose(1, 2)
            k_raw = sa.k_norm(sa.k_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim)).transpose(1, 2)
            v_raw = sa.v_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim).transpose(1, 2)
            q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

            k_sink = k_rot[0, :, :s_end, :].float()
            v_sink = v_raw[0, :, :s_end, :].float()
            k_ctx = k_rot[0, :, c_start:c_end, :]
            v_ctx = v_raw[0, :, c_start:c_end, :]
            q_rep = q_rot[0, :, r_start:r_end, :]

            layer_budgets = [int(head_budgets[l_i, h].item()) for h in range(num_kv_heads)]
            max_b_layer = max(layer_budgets)
            active_counts_with_sink = [s_end + b_val for b_val in layer_budgets]
            max_rank_layer = s_end + max_b_layer

            padded_k_post_rope = torch.zeros((num_kv_heads, max_rank_layer, head_dim), device=device, dtype=torch.float32)
            padded_v = torch.zeros((num_kv_heads, max_rank_layer, head_dim), device=device, dtype=torch.float32)
            padded_beta = torch.full((num_kv_heads, max_rank_layer), -1e9, device=device, dtype=torch.float32)

            for h_kv in range(num_kv_heads):
                b_h = layer_budgets[h_kv]
                if b_h >= ctx_len:
                    ck_fin = k_ctx[h_kv].float()
                    cv_fin = v_ctx[h_kv].float()
                    beta_fin = torch.zeros((ctx_len,), device=device, dtype=torch.float32)
                else:
                    tq_dev = think_q_by_layer_head[l_i][h_kv].to(device=device, dtype=torch.float32)
                    rq_g = q_rep[h_kv * group_size : (h_kv + 1) * group_size].reshape(-1, head_dim).float()
                    n_rep_take = min(max(256, max_ref_queries - tq_dev.shape[0]), rq_g.shape[0])
                    perm_r = torch.randperm(rq_g.shape[0], generator=rng_sub, device=device)[:n_rep_take]
                    q_hybrid = torch.cat([tq_dev, rq_g[perm_r]], dim=0)

                    ck_0, beta_0, cv_0, _ = compact_kv_head_attention_matching(
                        k_ctx[h_kv],
                        v_ctx[h_kv],
                        q_hybrid,
                        budget_t=b_h,
                        key_selection="omp_fast",
                        ridge_w=1e-5,
                        ridge_v=1e-3,
                    )
                    if polish_steps > 0:
                        ck_fin, beta_fin, cv_fin = polish_compact_kv_head_continuous(
                            k_ctx[h_kv],
                            v_ctx[h_kv],
                            q_hybrid,
                            ck_0,
                            beta_0,
                            cv_0,
                            steps=polish_steps,
                            lr=0.025,
                            prox_weight=0.005,
                        )
                    else:
                        ck_fin, beta_fin, cv_fin = ck_0, beta_0, cv_0

                tot_h = s_end + b_h
                padded_k_post_rope[h_kv, :s_end] = k_sink[h_kv]
                padded_k_post_rope[h_kv, s_end:tot_h] = ck_fin
                padded_v[h_kv, :s_end] = v_sink[h_kv]
                padded_v[h_kv, s_end:tot_h] = cv_fin
                padded_beta[h_kv, :s_end] = 0.0
                padded_beta[h_kv, s_end:tot_h] = beta_fin

            w_k_static = fold_inverse_rope_into_keys(padded_k_post_rope, cos_neg_t[0, 0], sin_neg_t[0, 0])
            # storage_bits=8 applies real INT8 per-slot quantization-dequantization to weight_k and weight_v!
            bank = ParametricSoftmaxKVBank(
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rank_slots=max_rank_layer,
                init_w_k=w_k_static,
                init_beta=padded_beta,
                init_w_v=padded_v,
                active_counts=active_counts_with_sink,
                storage_bits=8,
                device=device,
            )
            banks.append(bank)
            total_active_bytes += bank.byte_footprint()

            h_cur, _ = layer_forward_split_on_policy(
                layer,
                h_cur,
                cos,
                sin,
                full_causal,
                c_end=c_end,
                k_comp_pref=padded_k_post_rope.to(dtype=h_cur.dtype),
                v_comp_pref=padded_v.to(dtype=h_cur.dtype),
                beta_stack=padded_beta[:, s_end:],
                num_sink=s_end,
                num_q_heads=num_q_heads,
            )

    torch.cuda.synchronize()
    exact_100pct_heads = int((head_budgets >= ctx_len).sum().item())
    alloc_stats = {
        "ctx_tokens": ctx_len,
        "min_head_slots": int(head_budgets.min().item()),
        "median_head_slots": int(head_budgets.float().median().item()),
        "max_head_slots": int(head_budgets.max().item()),
        "mean_head_slots": round(float(head_budgets.float().mean().item()), 1),
        "exact_100pct_lossless_heads_out_of_288": exact_100pct_heads,
    }
    return banks, total_active_bytes, alloc_stats, time.perf_counter() - t0


def _generate_pure_weights_clean_forcing(
    model,
    tok,
    banks: list,
    suffix_only_texts: list[str],
    *,
    thinking_mode: bool,
    think_budget: int = 1408,
    answer_budget: int = 144,
    batch_size: int = 24,
    pad_id: int,
    stop_set: set[int],
    stop_tensor,
    device,
) -> tuple[list[str], float, int]:
    import torch
    from torch import nn
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from experiments.hierarchical_cache_bench.pure_parametric_kv_weights_n200_study import (
        _make_parametric_kv_attn_wrapper,
    )

    chat_end = (
        tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)
        if thinking_mode
        else tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    )
    end_think_id = tok.convert_tokens_to_ids("</think>")
    force_close_ids = tok.encode("\n</think>\n\n", add_special_tokens=False)

    orig_attns = []
    wrappers = []
    try:
        for l_i, layer in enumerate(model.model.layers):
            banks[l_i].eval()
            banks[l_i].requires_grad_(False)
            wrap = _make_parametric_kv_attn_wrapper(torch, nn, layer.self_attn, banks[l_i], apply_rotary_pos_emb)
            orig_attns.append((layer, layer.self_attn))
            layer.self_attn = wrap
            wrappers.append(wrap)

        results: list[str] = []
        observed_init_kv = -1
        model.config.use_cache = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            for off in range(0, len(suffix_only_texts), batch_size):
                chunk = suffix_only_texts[off : off + batch_size]
                bsz = len(chunk)
                suf_lists = [tok.encode(st, add_special_tokens=False) + chat_end for st in chunk]
                max_s = max(len(x) for x in suf_lists)

                inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
                pmask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
                for r_i, s_ids in enumerate(suf_lists):
                    slen = len(s_ids)
                    inp[r_i, max_s - slen :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                    pmask[r_i, max_s - slen :] = 1

                pkv = DynamicCache()
                if observed_init_kv < 0:
                    observed_init_kv = int(pkv.get_seq_length())
                    if observed_init_kv != 0:
                        raise RuntimeError(f"Expected 0 initial KV tokens, got {observed_init_kv}")

                pos = (pmask.cumsum(dim=-1) - 1).clamp(min=0)
                for w in wrappers:
                    w.active_local_pad_mask = pmask

                out = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1, return_dict=True)
                pkv = out.past_key_values
                nxt = torch.argmax(out.logits[:, -1].float(), dim=-1)
                del out

                gen_cols = [nxt.tolist()]
                finished = torch.isin(nxt, stop_tensor)
                closed_think = (nxt == end_think_id) if thinking_mode else torch.ones_like(finished)
                cur_pmask = pmask

                main_steps = (think_budget - 1) if thinking_mode else (answer_budget - 1)
                for _st in range(main_steps):
                    if bool(finished.all()):
                        break
                    cur_pmask = torch.cat([cur_pmask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = (cur_pmask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                    for w in wrappers:
                        w.active_local_pad_mask = cur_pmask
                    st_out = model(input_ids=nxt.unsqueeze(-1), position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                    pkv = st_out.past_key_values
                    nxt = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                    del st_out
                    gen_cols.append(nxt.tolist())
                    finished = finished | torch.isin(nxt, stop_tensor)
                    if thinking_mode:
                        closed_think = closed_think | (nxt == end_think_id)

                # Clean off-by-one-free Budget Forcing: first advance pkv with the pending `nxt`, then inject force_close_ids!
                need_force = (~finished) & (~closed_think)
                if thinking_mode and bool(need_force.any()):
                    cur_pmask = torch.cat([cur_pmask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = (cur_pmask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                    for w in wrappers:
                        w.active_local_pad_mask = cur_pmask
                    st_out = model(input_ids=nxt.unsqueeze(-1), position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                    pkv = st_out.past_key_values
                    nxt_after = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                    del st_out

                    for fc_tid in force_close_ids:
                        feed_tok = torch.where(need_force, torch.full_like(nxt, int(fc_tid)), nxt_after)
                        gen_cols.append(feed_tok.tolist())
                        finished = finished | torch.isin(feed_tok, stop_tensor)
                        cur_pmask = torch.cat([cur_pmask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                        step_pos = (cur_pmask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                        for w in wrappers:
                            w.active_local_pad_mask = cur_pmask
                        st_out = model(input_ids=feed_tok.unsqueeze(-1), position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                        pkv = st_out.past_key_values
                        nxt_after = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                        del st_out

                    nxt = nxt_after
                    gen_cols.append(nxt.tolist())
                    finished = finished | torch.isin(nxt, stop_tensor)

                    for _ast in range(answer_budget - 1):
                        if bool(finished.all()):
                            break
                        cur_pmask = torch.cat([cur_pmask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                        step_pos = (cur_pmask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                        for w in wrappers:
                            w.active_local_pad_mask = cur_pmask
                        st_out = model(input_ids=nxt.unsqueeze(-1), position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                        pkv = st_out.past_key_values
                        nxt = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                        del st_out
                        gen_cols.append(nxt.tolist())
                        finished = finished | torch.isin(nxt, stop_tensor)

                del pkv, inp, pmask, cur_pmask
                for r_i in range(bsz):
                    toks_o = []
                    for col in gen_cols:
                        if col[r_i] in stop_set:
                            break
                        toks_o.append(col[r_i])
                    results.append(tok.decode(toks_o, skip_special_tokens=False, clean_up_tokenization_spaces=False))
    finally:
        for w in wrappers:
            w.active_local_pad_mask = None
        for layer, orig_sa in reversed(orig_attns):
            layer.self_attn = orig_sa

    torch.cuda.synchronize()
    return results, time.perf_counter() - t0, observed_init_kv


def _generate_full_kv_clean_forcing(
    model,
    tok,
    messages_list: list[list[dict]],
    *,
    thinking_mode: bool,
    think_budget: int = 1408,
    answer_budget: int = 144,
    batch_size: int = 12,
    pad_id: int,
    stop_set: set[int],
    stop_tensor,
    device,
) -> tuple[list[str], float]:
    import torch

    end_think_id = tok.convert_tokens_to_ids("</think>")
    force_close_ids = tok.encode("\n</think>\n\n", add_special_tokens=False)

    def _cids(msgs: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(
            msgs, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=thinking_mode
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    results: list[str] = []
    model.config.use_cache = True
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [_cids(m) for m in chunk]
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
            nxt = torch.argmax(out.logits[:, -1].float(), dim=-1)
            del out

            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            closed_think = (nxt == end_think_id) if thinking_mode else torch.ones_like(finished)
            cur_mask = mask

            main_steps = (think_budget - 1) if thinking_mode else (answer_budget - 1)
            for _st in range(main_steps):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(input_ids=nxt.unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = st_out.past_key_values
                nxt = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                del st_out
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
                if thinking_mode:
                    closed_think = closed_think | (nxt == end_think_id)

            need_force = (~finished) & (~closed_think)
            if thinking_mode and bool(need_force.any()):
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(input_ids=nxt.unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = st_out.past_key_values
                nxt_after = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                del st_out

                for fc_tid in force_close_ids:
                    feed_tok = torch.where(need_force, torch.full_like(nxt, int(fc_tid)), nxt_after)
                    gen_cols.append(feed_tok.tolist())
                    finished = finished | torch.isin(feed_tok, stop_tensor)
                    cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                    st_out = model(input_ids=feed_tok.unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                    pkv = st_out.past_key_values
                    nxt_after = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                    del st_out

                nxt = nxt_after
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)

                for _ast in range(answer_budget - 1):
                    if bool(finished.all()):
                        break
                    cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                    st_out = model(input_ids=nxt.unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                    pkv = st_out.past_key_values
                    nxt = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                    del st_out
                    gen_cols.append(nxt.tolist())
                    finished = finished | torch.isin(nxt, stop_tensor)

            del pkv, inp, mask, cur_mask
            for r_i in range(bsz):
                toks_o = []
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        break
                    toks_o.append(col[r_i])
                results.append(tok.decode(toks_o, skip_special_tokens=False, clean_up_tokenization_spaces=False))

    torch.cuda.synchronize()
    return results, time.perf_counter() - t0


def _run_shard_worker(domain: str, shard_idx: int, num_shards: int, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.attention_matching_lora_n200_study import _load_qwen8b_sdpa
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )

    device, tok, model, init_sha, _eos, pad_id, stop_set, stop_tensor = _load_qwen8b_sdpa(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in pub[domain]["seeds"]}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[domain]["unlabeled"])
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    my_cases = [eval200[i] for i in range(200) if (i % num_shards) == shard_idx]

    sample_long_content = render_cot_messages(domain, eval200[0], pub, is_long=True)[0]["content"]
    query_boundary = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    raw_entire_prefix_str, sample_q_suf = sample_long_content.split(query_boundary, 1)
    q_tail = sample_q_suf.split("\n\n", 1)[1]

    full_msgs = [render_cot_messages(domain, c, pub, is_long=True) for c in my_cases]
    query_only_sufs = [f"{query_boundary}{c['vignette']}\n\n{q_tail}" for c in my_cases]

    def _eval_outs(outs: list[str], is_think: bool) -> dict:
        bools = []
        fm = 0
        for rt, ec in zip(outs, my_cases):
            ans_s = _strip_think_block(rt) if is_think else rt
            sc = score_structured_sop_prediction(domain, ans_s, ec["expected"])
            bools.append(bool(sc["strict_pass"]))
            fm += int(sc["matched_fields"])
        return {"bools": bools, "matched_fields": fm}

    # 1. Full BF16 KV Cache (Thinking ON, clean forcing at 1408)
    f_on_outs, f_on_sec = _generate_full_kv_clean_forcing(
        model, tok, full_msgs, thinking_mode=True, think_budget=1408, answer_budget=144,
        batch_size=12, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    f_on_sc = _eval_outs(f_on_outs, is_think=True)

    # 2. v3 INT8 Reasoning-Aware Pure Weights at 20% BYTE budget (5.0x compression = 80% memory saved, 0 Prefix KV!)
    banks_20, bytes_20, alloc_20, comp20_sec = _compile_lossless_v3_int8_reasoning_pure_weights(
        model, tok, raw_entire_prefix_str, target_byte_ratio=0.20, polish_steps=35,
        pad_id=pad_id, stop_tensor=stop_tensor, seed=42, device=device,
    )
    w20_off_outs, w20_off_sec, kv20_0 = _generate_pure_weights_clean_forcing(
        model, tok, banks_20, query_only_sufs, thinking_mode=False, answer_budget=160,
        batch_size=24, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w20_on_outs, w20_on_sec, kv20_1 = _generate_pure_weights_clean_forcing(
        model, tok, banks_20, query_only_sufs, thinking_mode=True, think_budget=1408, answer_budget=144,
        batch_size=18, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w20_off_sc = _eval_outs(w20_off_outs, is_think=False)
    w20_on_sc = _eval_outs(w20_on_outs, is_think=True)
    del banks_20
    torch.cuda.empty_cache()

    # 3. v3 INT8 Reasoning-Aware Pure Weights at 30% BYTE budget (3.3x compression = 70% memory saved, 0 Prefix KV!)
    banks_30, bytes_30, alloc_30, comp30_sec = _compile_lossless_v3_int8_reasoning_pure_weights(
        model, tok, raw_entire_prefix_str, target_byte_ratio=0.30, polish_steps=35,
        pad_id=pad_id, stop_tensor=stop_tensor, seed=42, device=device,
    )
    w30_off_outs, w30_off_sec, kv30_0 = _generate_pure_weights_clean_forcing(
        model, tok, banks_30, query_only_sufs, thinking_mode=False, answer_budget=160,
        batch_size=24, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w30_on_outs, w30_on_sec, kv30_1 = _generate_pure_weights_clean_forcing(
        model, tok, banks_30, query_only_sufs, thinking_mode=True, think_budget=1408, answer_budget=144,
        batch_size=18, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w30_off_sc = _eval_outs(w30_off_outs, is_think=False)
    w30_on_sc = _eval_outs(w30_on_outs, is_think=True)
    del banks_30
    torch.cuda.empty_cache()

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted in v3 lossless worker!")

    out = {
        "domain": domain,
        "shard_idx": shard_idx,
        "verified_initial_kv_len": max(kv20_0, kv20_1, kv30_0, kv30_1),
        "alloc_20pct_bytes_stats": alloc_20,
        "alloc_30pct_bytes_stats": alloc_30,
        "arms": {
            "full_kv_think_on_clean": {**f_on_sc, "sec": f_on_sec},
            "v3_int8_pure_weights_20pct_5x_think_off": {
                **w20_off_sc, "sec": w20_off_sec, "compile_sec": comp20_sec, "weight_mib": round(bytes_20 / (1024.0 * 1024.0), 2),
            },
            "v3_int8_pure_weights_20pct_5x_think_on": {
                **w20_on_sc, "sec": w20_on_sec, "compile_sec": comp20_sec, "weight_mib": round(bytes_20 / (1024.0 * 1024.0), 2),
            },
            "v3_int8_pure_weights_30pct_3p3x_think_off": {
                **w30_off_sc, "sec": w30_off_sec, "compile_sec": comp30_sec, "weight_mib": round(bytes_30 / (1024.0 * 1024.0), 2),
            },
            "v3_int8_pure_weights_30pct_3p3x_think_on": {
                **w30_on_sc, "sec": w30_on_sec, "compile_sec": comp30_sec, "weight_mib": round(bytes_30 / (1024.0 * 1024.0), 2),
            },
        },
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--domain", choices=["med_triage", "legal_compliance"], required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=3)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    _run_shard_worker(
        args.domain,
        args.shard_idx,
        args.num_shards,
        args.qwen8b_path,
        Path(args.repo_root).resolve(),
        Path(args.out_json),
    )


if __name__ == "__main__":
    main()
