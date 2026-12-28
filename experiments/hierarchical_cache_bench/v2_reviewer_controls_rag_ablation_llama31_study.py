from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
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


def _rotate_half(x):
    half = x.shape[-1] // 2
    import torch

    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_generic(q, k, cos, sin):
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    return (q * c) + (_rotate_half(q) * s), (k * c) + (_rotate_half(k) * s)


def _proj_qkv_rot(sa, normed, cos, sin, bsz: int, seq_len: int, n_q: int, n_kv: int, d: int):
    q_r = sa.q_proj(normed).view(bsz, seq_len, n_q, d)
    k_r = sa.k_proj(normed).view(bsz, seq_len, n_kv, d)
    if hasattr(sa, "q_norm") and sa.q_norm is not None:
        q_r = sa.q_norm(q_r)
    if hasattr(sa, "k_norm") and sa.k_norm is not None:
        k_r = sa.k_norm(k_r)
    q_r = q_r.transpose(1, 2)
    k_r = k_r.transpose(1, 2)
    v_r = sa.v_proj(normed).view(bsz, seq_len, n_kv, d).transpose(1, 2)
    q_rot, k_rot = _apply_rotary_generic(q_r, k_r, cos, sin)
    return q_rot, k_rot, v_r


def _chat_prefix_and_end_ids(tok, is_qwen3: bool) -> tuple[list[int], list[int], int]:
    if is_qwen3:
        s_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
        e_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        return s_ids, e_ids, len(s_ids)
    # Generic chat template (e.g. Meta-Llama-3.1-8B-Instruct): keep sink_tokens=4 <= max_sink=8!
    marker = "__UNIQUE_CTX_BODY_MARKER_991__"
    rendered = tok.apply_chat_template([{"role": "user", "content": marker}], tokenize=False, add_generation_prompt=True)
    p0, p1 = rendered.split(marker, 1)
    s_ids = tok.encode(p0, add_special_tokens=False)
    e_ids = tok.encode(p1, add_special_tokens=False)
    return s_ids, e_ids, min(4, len(s_ids))


def _compile_generic_elastic_or_single_gpu(
    model,
    prefix_token_ids: list[int],
    *,
    sink_tokens: int,
    segment_tokens: int,
    layer_group_size: int,
    segment_rank: int,
    use_centering: bool,
    device,
):
    """Architecture-agnostic GPU FlashAttention + Randomized SVD compiler (Qwen3 & Llama-3.1!)."""
    import torch
    import torch.nn.functional as F
    from tinyvllm.lora.latent_index_weight_cache import (
        LatentIndexWeightCompilationReceipt,
        _rebuild_elastic_receipt_from_segments,
        compile_block_shared_latent_index_and_weights,
    )

    logical_T = len(prefix_token_ids)
    s_toks = min(max(int(sink_tokens), 0), max(logical_T - 1, 0))
    seg_sz = max(64, int(segment_tokens))

    spans = []
    cur = s_toks + seg_sz
    if cur >= logical_T:
        spans.append((0, logical_T, s_toks))
    else:
        spans.append((0, cur, s_toks))
        while cur < logical_T:
            nxt = min(logical_T, cur + seg_sz)
            if logical_T - nxt < 64:
                nxt = logical_T
            spans.append((cur, nxt, 0))
            cur = nxt

    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    group_sz = n_q // n_kv
    d = int(getattr(model.config, "head_dim", int(model.config.hidden_size) // n_q))
    num_layers = len(model.model.layers)

    n_segs = len(spans)
    seg_dirs = [[] for _ in range(n_segs)]
    seg_banks = [[] for _ in range(n_segs)]
    seg_dir_b = [0 for _ in range(n_segs)]
    seg_w_b = [0 for _ in range(n_segs)]

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        seq_t = torch.tensor([prefix_token_ids], dtype=torch.long, device=device)
        h_cur = model.model.embed_tokens(seq_t)
        pos_ids = torch.arange(logical_T, dtype=torch.long, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(h_cur, pos_ids)
        neg_pos = torch.tensor([[-logical_T]], dtype=torch.long, device=device)
        cos_neg_t, sin_neg_t = model.model.rotary_emb(h_cur[:, :1, :], neg_pos)
        cos_neg_vec = cos_neg_t[0, 0]
        sin_neg_vec = sin_neg_t[0, 0]

        grp_b = max(1, int(layer_group_size))
        for g_start in range(0, num_layers, grp_b):
            g_end = min(g_start + grp_b, num_layers)
            blk_k_post, blk_v = [], []
            for l_idx in range(g_start, g_end):
                layer = model.model.layers[l_idx]
                normed = layer.input_layernorm(h_cur)
                sa = layer.self_attn
                q_rot, k_rot, v_raw = _proj_qkv_rot(sa, normed, cos, sin, 1, logical_T, n_q, n_kv, d)
                blk_k_post.append(k_rot[0].float())
                blk_v.append(v_raw[0].float())

                att_out = F.scaled_dot_product_attention(
                    q_rot,
                    k_rot.repeat_interleave(group_sz, dim=1),
                    v_raw.repeat_interleave(group_sz, dim=1),
                    is_causal=True,
                )
                hm = h_cur + sa.o_proj(att_out.transpose(1, 2).contiguous().view(1, logical_T, -1))
                h_cur = hm + layer.mlp(layer.post_attention_layernorm(hm))
                del q_rot, k_rot, v_raw, att_out, hm

            for seg_i, (s0, s1, sk_cnt) in enumerate(spans):
                sub_rec = compile_block_shared_latent_index_and_weights(
                    layer_keys_post_rope=[lk[:, s0:s1, :] for lk in blk_k_post],
                    layer_values=[lv[:, s0:s1, :] for lv in blk_v],
                    layer_ref_queries=None,
                    cos_neg_total_len=cos_neg_vec,
                    sin_neg_total_len=sin_neg_vec,
                    num_q_heads=n_q,
                    sink_tokens=sk_cnt,
                    layer_group_size=g_end - g_start,
                    rank_k=segment_rank,
                    rank_v=segment_rank,
                    index_bits=8,
                    weight_bits=8,
                    use_centering=use_centering,
                    use_query_whitening=False,
                    use_randomized_svd=True,
                    compute_dtype=torch.bfloat16,
                    device="cpu",
                )
                seg_dirs[seg_i].extend(sub_rec.shared_directories)
                seg_banks[seg_i].extend(sub_rec.layer_banks)
                seg_dir_b[seg_i] += sub_rec.directory_bytes
                seg_w_b[seg_i] += sub_rec.weight_bytes
            del blk_k_post, blk_v

    torch.cuda.synchronize()
    comp_sec = time.perf_counter() - t0
    seg_receipts = [
        LatentIndexWeightCompilationReceipt(
            layer_banks=seg_banks[i],
            shared_directories=seg_dirs[i],
            directory_bytes=seg_dir_b[i],
            weight_bytes=seg_w_b[i],
            total_bytes=seg_dir_b[i] + seg_w_b[i],
            layer_group_size=grp_b,
            rank_k=segment_rank,
            rank_v=segment_rank,
        )
        for i in range(n_segs)
    ]
    if n_segs == 1:
        return seg_receipts[0], comp_sec
    return _rebuild_elastic_receipt_from_segments(seg_receipts), comp_sec


def _build_triton_pool_holder(model, layer_group_size: int, max_rank: int, device):
    """Create a persistent True-INT8 Paged Pool holder matching any HF CausalLM (Qwen3 or Llama-3.1!)."""
    import torch
    from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools

    n_layers = len(model.model.layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    d = int(getattr(model.config, "head_dim", int(model.config.hidden_size) // n_q))

    class _Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()

            class _A(torch.nn.Module):
                num_heads = n_q
                num_kv_heads = n_kv
                head_dim = d

            class _SA(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.attn = _A()

            class _L(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.self_attn = _SA()

            class _I(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layers = torch.nn.ModuleList([_L() for _ in range(n_layers)])

            self.model = _I()
            self.p = torch.nn.Parameter(torch.zeros(1, device=device))

    holder = _Holder()
    install_paged_latent_index_weight_pools(
        holder,
        max_slots=2,
        layer_group_size=layer_group_size,
        num_blocks_per_group=260,
        block_size=256,
        max_blocks_per_slot=140,
        max_rank=max_rank,
        page_storage_bits=8,
        dtype=torch.bfloat16,
    )
    return holder


def _eval_receipt_with_true_int8_triton(
    model,
    tok,
    holder,
    receipt,
    suffix_ids_list: list[list[int]],
    *,
    max_new_tokens: int,
    batch_size: int,
    stop_tensor,
    device,
) -> tuple[list[str], float]:
    """Execute True-INT8 2D-Grid Triton Prefill + Parallel-Segment Ragged Split-K Triton Decode on any HF model!"""
    import torch
    import torch.nn.functional as F
    from tinyvllm.lora.paged_latent_index_pool import clear_paged_latent_slot, load_receipt_into_paged_latent_slot

    clear_paged_latent_slot(holder, 1)
    load_receipt_into_paged_latent_slot(holder, 1, receipt)

    n_layers = len(model.model.layers)
    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    group_sz = n_q // n_kv
    d = int(getattr(model.config, "head_dim", int(model.config.hidden_size) // n_q))
    scale = 1.0 / math.sqrt(float(d))
    stop_cpu = set(stop_tensor.tolist())
    outputs_txt: list[str] = []

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for off in range(0, len(suffix_ids_list), batch_size):
            sub = suffix_ids_list[off : off + batch_size]
            bsz = len(sub)
            lens = [len(s) for s in sub]
            tot_q = sum(lens)
            cu = [0]
            for ln in lens:
                cu.append(cu[-1] + ln)
            cu_gpu = torch.tensor(cu, dtype=torch.int32, device=device)
            seq_slots = [1] * bsz

            flat_ids = [tid for s in sub for tid in s]
            h_flat = model.model.embed_tokens(torch.tensor(flat_ids, dtype=torch.long, device=device))

            # Build per-sequence local positions 0 .. len_i - 1
            pos_flat = torch.cat([torch.arange(ln, dtype=torch.long, device=device) for ln in lens], dim=0).unsqueeze(0)
            cos_p, sin_p = model.model.rotary_emb(h_flat.unsqueeze(0), pos_flat)
            cos_f, sin_f = cos_p[0], sin_p[0]

            local_k_cache: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
            local_v_cache: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]

            for l_i, layer in enumerate(model.model.layers):
                normed = layer.input_layernorm(h_flat)
                sa = layer.self_attn
                q_r = sa.q_proj(normed).view(tot_q, n_q, d)
                k_r = sa.k_proj(normed).view(tot_q, n_kv, d)
                if hasattr(sa, "q_norm") and sa.q_norm is not None:
                    q_r = sa.q_norm(q_r)
                if hasattr(sa, "k_norm") and sa.k_norm is not None:
                    k_r = sa.k_norm(k_r)
                v_r = sa.v_proj(normed).view(tot_q, n_kv, d)
                q_rot = (q_r * cos_f.unsqueeze(1)) + (_rotate_half(q_r) * sin_f.unsqueeze(1))
                k_rot = (k_r * cos_f.unsqueeze(1)) + (_rotate_half(k_r) * sin_f.unsqueeze(1))

                # Compute exact causal local attention + lse per sequence
                o_loc_parts = []
                lse_loc_parts = []
                for bi in range(bsz):
                    q0, q1 = cu[bi], cu[bi + 1]
                    sq = q1 - q0
                    qi = q_rot[q0:q1].permute(1, 0, 2)  # [H_q, sq, D]
                    ki = k_rot[q0:q1].permute(1, 0, 2)  # [H_kv, sq, D]
                    vi = v_r[q0:q1].permute(1, 0, 2)
                    local_k_cache[l_i].append(ki)
                    local_v_cache[l_i].append(vi)

                    ki_rep = ki.repeat_interleave(group_sz, dim=0)
                    vi_rep = vi.repeat_interleave(group_sz, dim=0)
                    sc = torch.bmm(qi.float(), ki_rep.float().transpose(1, 2)) * scale
                    cmask = torch.arange(sq, device=device).unsqueeze(0) > torch.arange(sq, device=device).unsqueeze(1)
                    sc = sc.masked_fill(cmask.unsqueeze(0), -1e9)
                    lse_i = torch.logsumexp(sc, dim=-1)  # [H_q, sq]
                    o_i = torch.bmm(F.softmax(sc, dim=-1).to(dtype=vi_rep.dtype), vi_rep).permute(1, 0, 2)  # [sq, H_q, D]
                    o_loc_parts.append(o_i)
                    lse_loc_parts.append(lse_i)

                o_loc_nhd = torch.cat(o_loc_parts, dim=0)
                lse_loc_hn = torch.cat(lse_loc_parts, dim=1)
                wp = holder.model.layers[l_i].self_attn.attn.latent_weight_pool
                merged_nhd = wp.merge_prefill_varlen(q_rot, o_loc_nhd, lse_loc_hn, cu_gpu, seq_slots, scale)
                hm = h_flat + sa.o_proj(merged_nhd.reshape(tot_q, -1))
                h_flat = hm + layer.mlp(layer.post_attention_layernorm(hm))

            last_idx = torch.tensor([cu[bi + 1] - 1 for bi in range(bsz)], dtype=torch.long, device=device)
            logits_last = model.lm_head(model.model.norm(h_flat[last_idx]))
            nxt = torch.argmax(logits_last, dim=-1)
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)

            # Pad local KV cache to uniform max_s across batch for fast vectorized decode!
            max_s = max(lens)
            k_pad_layers = []
            v_pad_layers = []
            valid_mask_bt = torch.zeros((bsz, max_s), dtype=torch.bool, device=device)
            for bi, ln in enumerate(lens):
                valid_mask_bt[bi, :ln] = True
            for l_i in range(n_layers):
                kp = torch.zeros((bsz, n_kv, max_s, d), dtype=torch.bfloat16, device=device)
                vp = torch.zeros((bsz, n_kv, max_s, d), dtype=torch.bfloat16, device=device)
                for bi, ln in enumerate(lens):
                    kp[bi, :, :ln, :] = local_k_cache[l_i][bi]
                    vp[bi, :, :ln, :] = local_v_cache[l_i][bi]
                k_pad_layers.append(kp)
                v_pad_layers.append(vp)
            del local_k_cache, local_v_cache

            cur_lens = torch.tensor(lens, dtype=torch.long, device=device)
            slots_gpu = torch.ones((bsz,), dtype=torch.int64, device=device)

            for _ in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                h_step = model.model.embed_tokens(nxt.unsqueeze(1))  # [bsz, 1, hidden]
                cos_s, sin_s = model.model.rotary_emb(h_step, cur_lens.unsqueeze(1))
                cur_lens = cur_lens + 1
                valid_mask_bt = torch.cat([valid_mask_bt, torch.ones((bsz, 1), dtype=torch.bool, device=device)], dim=-1)

                for l_i, layer in enumerate(model.model.layers):
                    normed = layer.input_layernorm(h_step)
                    sa = layer.self_attn
                    q_rot, k_rot, v_raw = _proj_qkv_rot(sa, normed, cos_s, sin_s, bsz, 1, n_q, n_kv, d)
                    k_pad_layers[l_i] = torch.cat([k_pad_layers[l_i], k_rot], dim=2)
                    v_pad_layers[l_i] = torch.cat([v_pad_layers[l_i], v_raw], dim=2)

                    sc_d = torch.einsum(
                        "bkgsd,bktd->bkgst",
                        q_rot.float().view(bsz, n_kv, group_sz, 1, d),
                        k_pad_layers[l_i].float(),
                    ) * scale
                    sc_d = sc_d.masked_fill(~valid_mask_bt.view(bsz, 1, 1, 1, -1), -1e9)
                    lse_d = torch.logsumexp(sc_d, dim=-1).reshape(bsz, n_q, 1)
                    o_d = torch.einsum("bkgst,bktd->bkgsd", F.softmax(sc_d, dim=-1), v_pad_layers[l_i].float()).reshape(
                        bsz, 1, n_q, d
                    ).to(dtype=torch.bfloat16)

                    wp = holder.model.layers[l_i].self_attn.attn.latent_weight_pool
                    merged_d = wp.merge_decode_cudagraph_safe(q_rot.squeeze(2), o_d, lse_d, slots_gpu, scale)
                    hm = h_step + sa.o_proj(merged_d.reshape(bsz, 1, -1))
                    h_step = hm + layer.mlp(layer.post_attention_layernorm(hm))

                nxt = torch.argmax(model.lm_head(model.model.norm(h_step))[:, 0, :], dim=-1)
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)

            del k_pad_layers, v_pad_layers
            for bi in range(bsz):
                seq_g = [gen_cols[si][bi] for si in range(len(gen_cols))]
                cut = next((i for i, t_id in enumerate(seq_g) if t_id in stop_cpu), len(seq_g))
                outputs_txt.append(tok.decode(seq_g[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False))

    torch.cuda.synchronize()
    return outputs_txt, round(time.perf_counter() - t0, 2)


def _eval_snapkv_generic(
    model,
    tok,
    prefix_ids: list[int],
    suffix_ids_list: list[list[int]],
    *,
    keep_ratio: float,
    obs_window: int = 32,
    batch_size: int = 8,
    max_new_tokens: int = 64,
    pad_id: int,
    stop_tensor,
    device,
) -> tuple[list[str], float]:
    """Architecture-agnostic SnapKV (supports both Qwen3 with qk_norm and Llama-3.1 without qk_norm!)."""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    group_sz = n_q // n_kv
    d = int(getattr(model.config, "head_dim", int(model.config.hidden_size) // n_q))
    scale = 1.0 / math.sqrt(float(d))
    pref_len = len(prefix_ids)
    keep_k = max(obs_window + 16, int(pref_len * keep_ratio))

    with torch.no_grad():
        pkv = DynamicCache()
        chunk_sz = 4096
        for c0 in range(0, pref_len, chunk_sz):
            c1 = min(c0 + chunk_sz, pref_len)
            ct = torch.tensor([prefix_ids[c0:c1]], dtype=torch.long, device=device)
            cp = torch.arange(c0, c1, dtype=torch.long, device=device).unsqueeze(0)
            cm = torch.ones((1, c1), dtype=torch.long, device=device)
            out_m = model.model(input_ids=ct, attention_mask=cm, position_ids=cp, past_key_values=pkv, use_cache=True)
            pkv = out_m.past_key_values

        if hasattr(pkv, "layers") and len(pkv.layers) >= len(model.model.layers):
            k_list = [pkv.layers[i].keys for i in range(len(model.model.layers))]
            v_list = [pkv.layers[i].values for i in range(len(model.model.layers))]
        elif hasattr(pkv, "key_cache"):
            k_list = [pkv.key_cache[i] for i in range(len(model.model.layers))]
            v_list = [pkv.value_cache[i] for i in range(len(model.model.layers))]
        else:
            k_list = [pkv[i][0] for i in range(len(model.model.layers))]
            v_list = [pkv[i][1] for i in range(len(model.model.layers))]

        if pref_len <= keep_k:
            comp_k_layers = [kl.contiguous() for kl in k_list]
            comp_v_layers = [vl.contiguous() for vl in v_list]
        else:
            hist_len = pref_len - obs_window
            hist_keep = keep_k - obs_window
            obs_t = torch.tensor([prefix_ids[-obs_window:]], dtype=torch.long, device=device)
            obs_pos = torch.arange(hist_len, pref_len, dtype=torch.long, device=device).unsqueeze(0)
            h_obs = model.model.embed_tokens(obs_t)
            cos_o, sin_o = model.model.rotary_emb(h_obs, obs_pos)

            comp_k_layers, comp_v_layers = [], []
            for l_i, layer in enumerate(model.model.layers):
                normed = layer.input_layernorm(h_obs)
                sa = layer.self_attn
                q_rot_o, _, _ = _proj_qkv_rot(sa, normed, cos_o, sin_o, 1, obs_window, n_q, n_kv, d)
                k_full_l = k_list[l_i]
                v_full_l = v_list[l_i]
                att_o = F.scaled_dot_product_attention(
                    q_rot_o,
                    k_full_l.repeat_interleave(group_sz, dim=1),
                    v_full_l.repeat_interleave(group_sz, dim=1),
                    is_causal=False,
                )
                hm = h_obs + sa.o_proj(att_o.transpose(1, 2).contiguous().view(1, obs_window, -1))
                h_obs = hm + layer.mlp(layer.post_attention_layernorm(hm))

                q_g = q_rot_o[0].float().reshape(n_kv, group_sz * obs_window, d)
                sc = torch.bmm(q_g, k_full_l[0, :, :hist_len, :].float().transpose(1, 2)) * scale
                probs = F.softmax(sc, dim=-1).mean(dim=1, keepdim=True)
                pooled = F.avg_pool1d(probs, kernel_size=5, stride=1, padding=2).squeeze(1)
                topk_idx = pooled.topk(hist_keep, dim=-1).indices.sort(dim=-1).values
                idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, d)
                comp_k_layers.append(
                    torch.cat([torch.gather(k_full_l[0, :, :hist_len, :], 1, idx_exp), k_full_l[0, :, hist_len:, :]], dim=1).unsqueeze(0).contiguous()
                )
                comp_v_layers.append(
                    torch.cat([torch.gather(v_full_l[0, :, :hist_len, :], 1, idx_exp), v_full_l[0, :, hist_len:, :]], dim=1).unsqueeze(0).contiguous()
                )

        del pkv, k_list, v_list
        outputs_txt = []
        comp_len = int(comp_k_layers[0].shape[2])
        stop_cpu = set(stop_tensor.tolist())
        for off in range(0, len(suffix_ids_list), batch_size):
            sub = suffix_ids_list[off : off + batch_size]
            bsz = len(sub)
            max_s = max(len(s) for s in sub)
            inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
            smask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
            for bi, s_ids in enumerate(sub):
                inp[bi, max_s - len(s_ids) :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                smask[bi, max_s - len(s_ids) :] = 1

            b_cache = DynamicCache()
            for l_i in range(len(comp_k_layers)):
                b_cache.update(comp_k_layers[l_i].expand(bsz, -1, -1, -1).clone(), comp_v_layers[l_i].expand(bsz, -1, -1, -1).clone(), l_i)
            full_mask = torch.cat([torch.ones((bsz, comp_len), dtype=torch.long, device=device), smask], dim=-1)
            pos = (smask.cumsum(dim=-1) - 1).clamp(min=0) + pref_len

            hb = model.model(input_ids=inp, attention_mask=full_mask, position_ids=pos, past_key_values=b_cache, use_cache=True)
            b_cache = hb.past_key_values
            nxt = torch.argmax(model.lm_head(hb.last_hidden_state[:, -1:, :])[:, 0, :], dim=-1)
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_lens = smask.sum(dim=-1, keepdim=True)

            for _ in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                full_mask = torch.cat([full_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = cur_lens + pref_len
                cur_lens = cur_lens + 1
                st_m = model.model(input_ids=nxt.unsqueeze(-1), attention_mask=full_mask, position_ids=step_pos, past_key_values=b_cache, use_cache=True)
                b_cache = st_m.past_key_values
                nxt = torch.argmax(model.lm_head(st_m.last_hidden_state)[:, 0, :], dim=-1)
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del b_cache
            for bi in range(bsz):
                seq_g = [gen_cols[si][bi] for si in range(len(gen_cols))]
                cut = next((i for i, t_id in enumerate(seq_g) if t_id in stop_cpu), len(seq_g))
                outputs_txt.append(tok.decode(seq_g[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False))

    torch.cuda.synchronize()
    return outputs_txt, round(time.perf_counter() - t0, 2)


def _build_bge_top4_rag_contexts(rows: list[dict], bge_model_path: str, device) -> list[str]:
    """Retrieve Top-4 280-word overlapping chunks (~1,350 tokens >= Dual-Elastic 16.5% budget!) via BAAI/bge-large-en-v1.5."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    btok = AutoTokenizer.from_pretrained(bge_model_path)
    bmod = AutoModel.from_pretrained(bge_model_path, torch_dtype=torch.bfloat16).to(device).eval()

    def _embed_texts(txts: list[str]) -> torch.Tensor:
        vecs = []
        with torch.no_grad():
            for off in range(0, len(txts), 32):
                enc = btok(txts[off : off + 32], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
                out = bmod(**enc)
                cls_v = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1)
                vecs.append(cls_v)
        return torch.cat(vecs, dim=0)

    doc_chunk_cache: dict[str, tuple[list[str], torch.Tensor]] = {}
    rag_ctxs: list[str] = []
    q_instr = "Represent this sentence for searching relevant passages: "

    for r in rows:
        ctx = r["context"]
        dk = hashlib.md5(ctx.encode("utf-8")).hexdigest()
        if dk not in doc_chunk_cache:
            words = ctx.split()
            chunks = []
            step, win = 220, 280
            for start in range(0, max(1, len(words)), step):
                ch = " ".join(words[start : start + win])
                if ch:
                    chunks.append(ch)
                if start + win >= len(words):
                    break
            doc_chunk_cache[dk] = (chunks, _embed_texts(chunks))
        chunks, ch_emb = doc_chunk_cache[dk]
        if len(chunks) <= 4:
            rag_ctxs.append(ctx)
        else:
            q_emb = _embed_texts([q_instr + r["input"]])  # [1, D]
            sims = torch.matmul(q_emb, ch_emb.t())[0]
            top_idx = sims.topk(min(4, len(chunks))).indices.sort().values.tolist()
            rag_ctxs.append("\n\n...\n\n".join(chunks[i] for i in top_idx))

    del bmod, btok, doc_chunk_cache
    gc.collect()
    torch.cuda.empty_cache()
    return rag_ctxs


def _greedy_full_or_short(model, tok, prompt_ids_list: list[list[int]], *, max_new_tokens: int, pad_id: int, stop_tensor, device, shared_prefix_ids: list[int] | None = None) -> list[str]:
    import torch
    from transformers.cache_utils import DynamicCache

    outs_txt: list[str] = []
    stop_cpu = set(stop_tensor.tolist())
    with torch.no_grad():
        if shared_prefix_ids is not None:
            pref_len = len(shared_prefix_ids)
            pkv = DynamicCache()
            for c0 in range(0, pref_len, 4096):
                c1 = min(c0 + 4096, pref_len)
                ct = torch.tensor([shared_prefix_ids[c0:c1]], dtype=torch.long, device=device)
                cp = torch.arange(c0, c1, dtype=torch.long, device=device).unsqueeze(0)
                cm = torch.ones((1, c1), dtype=torch.long, device=device)
                op = model.model(input_ids=ct, attention_mask=cm, position_ids=cp, past_key_values=pkv, use_cache=True)
                pkv = op.past_key_values
            base_k = [pkv.key_cache[i].contiguous() if hasattr(pkv, "key_cache") else pkv[i][0].contiguous() for i in range(len(model.model.layers))]
            base_v = [pkv.value_cache[i].contiguous() if hasattr(pkv, "value_cache") else pkv[i][1].contiguous() for i in range(len(model.model.layers))]
            del pkv
        else:
            pref_len = 0
            base_k, base_v = None, None

        for off in range(0, len(prompt_ids_list), 8):
            sub = prompt_ids_list[off : off + 8]
            bsz = len(sub)
            max_s = max(len(x) for x in sub)
            inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
            smask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
            for bi, s_ids in enumerate(sub):
                inp[bi, max_s - len(s_ids) :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                smask[bi, max_s - len(s_ids) :] = 1

            b_cache = DynamicCache()
            if base_k is not None:
                for l_i in range(len(base_k)):
                    b_cache.update(base_k[l_i].expand(bsz, -1, -1, -1).clone(), base_v[l_i].expand(bsz, -1, -1, -1).clone(), l_i)
                full_mask = torch.cat([torch.ones((bsz, pref_len), dtype=torch.long, device=device), smask], dim=-1)
            else:
                full_mask = smask
            pos = (smask.cumsum(dim=-1) - 1).clamp(min=0) + pref_len

            hb = model.model(input_ids=inp, attention_mask=full_mask, position_ids=pos, past_key_values=b_cache, use_cache=True)
            b_cache = hb.past_key_values
            nxt = torch.argmax(model.lm_head(hb.last_hidden_state[:, -1:, :])[:, 0, :], dim=-1)
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_lens = smask.sum(dim=-1, keepdim=True)

            for _ in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                full_mask = torch.cat([full_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = cur_lens + pref_len
                cur_lens = cur_lens + 1
                st_m = model.model(input_ids=nxt.unsqueeze(-1), attention_mask=full_mask, position_ids=step_pos, past_key_values=b_cache, use_cache=True)
                b_cache = st_m.past_key_values
                nxt = torch.argmax(model.lm_head(st_m.last_hidden_state)[:, 0, :], dim=-1)
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del b_cache
            for bi in range(bsz):
                seq_g = [gen_cols[si][bi] for si in range(len(gen_cols))]
                cut = next((i for i, t_id in enumerate(seq_g) if t_id in stop_cpu), len(seq_g))
                outs_txt.append(tok.decode(seq_g[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False))
        if base_k is not None:
            del base_k, base_v
    return outs_txt


def _run_longbench_controls_worker(
    *,
    subset: str,
    jsonl_path: Path,
    model_path: str,
    bge_path: str,
    is_qwen3: bool,
    run_full_and_dual_elastic: bool,
    repo_root: Path,
    out_json: Path,
) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.dual_elastic_and_public_longbench_study import (
        _render_longbench_prefix_and_suffix,
        official_longbench_qa_f1,
    )

    device = torch.device("cuda:0")
    rows = [json.loads(ln) for ln in jsonl_path.read_text("utf-8").splitlines() if ln.strip()]

    # Step 1: Build BAAI/bge-large-en-v1.5 Top-4 RAG contexts first before loading the 8B LLM!
    rag_ctxs = _build_bge_top4_rag_contexts(rows, bge_path, device)

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None), getattr(model.config, "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    primary_eos = sorted(stop_set)[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    sink_ids, chat_end_ids, sink_keep = _chat_prefix_and_end_ids(tok, is_qwen3)
    grp_sz = 3 if is_qwen3 else 2  # 36/3=12 groups for Qwen3-8B; 32/2=16 groups for Llama-3.1-8B
    holder = _build_triton_pool_holder(model, layer_group_size=grp_sz, max_rank=512, device=device)

    MAX_PREF_TOKS = 31500
    doc_groups: dict[str, dict] = {}
    rag_prompt_ids_all: list[list[int]] = []
    bare_prompt_ids_all: list[list[int]] = []
    rag_tok_lens: list[int] = []
    max_gen_glob = 64

    for idx, (r, r_ctx) in enumerate(zip(rows, rag_ctxs)):
        pref_raw, suf_raw, bare_raw, max_gen = _render_longbench_prefix_and_suffix(subset, r["context"], r["input"])
        rag_pref_raw, _, _, _ = _render_longbench_prefix_and_suffix(subset, r_ctx, r["input"])
        max_gen_glob = max_gen

        r_p_ids = sink_ids + tok.encode(rag_pref_raw, add_special_tokens=False)
        s_ids = tok.encode(suf_raw, add_special_tokens=False) + chat_end_ids
        rag_tok_lens.append(len(r_p_ids))
        rag_prompt_ids_all.append(r_p_ids + s_ids)
        bare_prompt_ids_all.append(sink_ids + tok.encode(bare_raw, add_special_tokens=False) + chat_end_ids)

        dk = hashlib.md5(pref_raw.encode("utf-8")).hexdigest()
        if dk not in doc_groups:
            c_ids = tok.encode(pref_raw, add_special_tokens=False)
            if len(sink_ids) + len(c_ids) > MAX_PREF_TOKS:
                half = (MAX_PREF_TOKS - len(sink_ids)) // 2
                c_ids = c_ids[:half] + c_ids[-half:]
            doc_groups[dk] = {"prefix_ids": sink_ids + c_ids, "max_gen": max_gen, "items": []}
        doc_groups[dk]["items"].append({"idx": idx, "suffix_ids": s_ids})

    n_total = len(rows)
    answers_all = [r["answers"] for r in rows]
    rag_preds = _greedy_full_or_short(model, tok, rag_prompt_ids_all, max_new_tokens=max_gen_glob, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
    bare_preds = (
        _greedy_full_or_short(model, tok, bare_prompt_ids_all, max_new_tokens=max_gen_glob, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
        if run_full_and_dual_elastic
        else None
    )

    snap20_preds = [""] * n_total
    uncentered_single_preds = [""] * n_total
    centered_single_preds = [""] * n_total
    dual_elastic_preds = [""] * n_total if run_full_and_dual_elastic else None
    full_kv_preds = [""] * n_total if run_full_and_dual_elastic else None

    item_pref_lens = [0] * n_total
    tot_full_bytes = 0
    tot_single_bytes = 0
    tot_elastic_bytes = 0
    tot_elastic_compile_sec = 0.0
    kv_bytes_per_tok = len(model.model.layers) * 2 * int(model.config.num_key_value_heads) * 128 * 2

    for d_i, dg in enumerate(doc_groups.values()):
        p_ids = dg["prefix_ids"]
        sufs = [it["suffix_ids"] for it in dg["items"]]
        m_gen = dg["max_gen"]
        tot_full_bytes += len(p_ids) * kv_bytes_per_tok

        s20_txts, _ = _eval_snapkv_generic(
            model, tok, p_ids, sufs, keep_ratio=0.20, obs_window=32, batch_size=8, max_new_tokens=m_gen, pad_id=pad_id, stop_tensor=stop_tensor, device=device
        )

        # Ablation 1: Uncentered Single-Dict SVD (Palu/xKV-style, use_centering=False)
        rec_unc, _ = _compile_generic_elastic_or_single_gpu(
            model, p_ids, sink_tokens=sink_keep, segment_tokens=65536, layer_group_size=grp_sz, segment_rank=512, use_centering=False, device=device
        )
        unc_txts, _ = _eval_receipt_with_true_int8_triton(
            model, tok, holder, rec_unc, sufs, max_new_tokens=m_gen, batch_size=8, stop_tensor=stop_tensor, device=device
        )
        del rec_unc

        # Ablation 2: + Mean-Centered Single-Dict SVD (use_centering=True, fixed single dictionary)
        rec_cen1, _ = _compile_generic_elastic_or_single_gpu(
            model, p_ids, sink_tokens=sink_keep, segment_tokens=65536, layer_group_size=grp_sz, segment_rank=512, use_centering=True, device=device
        )
        tot_single_bytes += rec_cen1.total_bytes
        cen1_txts, _ = _eval_receipt_with_true_int8_triton(
            model, tok, holder, rec_cen1, sufs, max_new_tokens=m_gen, batch_size=8, stop_tensor=stop_tensor, device=device
        )
        del rec_cen1

        if run_full_and_dual_elastic:
            f_txts = _greedy_full_or_short(model, tok, sufs, max_new_tokens=m_gen, pad_id=pad_id, stop_tensor=stop_tensor, device=device, shared_prefix_ids=p_ids)
            rec_el, c_sec = _compile_generic_elastic_or_single_gpu(
                model, p_ids, sink_tokens=sink_keep, segment_tokens=4096, layer_group_size=grp_sz, segment_rank=512, use_centering=True, device=device
            )
            tot_elastic_compile_sec += c_sec
            tot_elastic_bytes += rec_el.total_bytes
            el_txts, _ = _eval_receipt_with_true_int8_triton(
                model, tok, holder, rec_el, sufs, max_new_tokens=m_gen, batch_size=8, stop_tensor=stop_tensor, device=device
            )
            del rec_el
        else:
            f_txts, el_txts = None, None

        for k_i, it in enumerate(dg["items"]):
            idx = it["idx"]
            item_pref_lens[idx] = len(p_ids)
            snap20_preds[idx] = s20_txts[k_i]
            uncentered_single_preds[idx] = unc_txts[k_i]
            centered_single_preds[idx] = cen1_txts[k_i]
            if run_full_and_dual_elastic:
                full_kv_preds[idx] = f_txts[k_i]
                dual_elastic_preds[idx] = el_txts[k_i]

        if (d_i + 1) % 25 == 0 or (d_i + 1) == len(doc_groups):
            print(f"[Controls {'Qwen3' if is_qwen3 else 'Llama3.1'} {subset}] {d_i + 1}/{len(doc_groups)} docs done", flush=True)

    def _clean_pred(p: str) -> str:
        for sp_tok in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>"):
            p = p.replace(sp_tok, "")
        return p

    def _f1_summary(preds: list[str]) -> dict:
        scs = [official_longbench_qa_f1(_clean_pred(p), gts) for p, gts in zip(preds, answers_all)]
        ge4k = [sc for sc, pl in zip(scs, item_pref_lens) if pl >= 4096]
        ge8k = [sc for sc, pl in zip(scs, item_pref_lens) if pl >= 8192]
        return {
            "official_f1_pct": round(100.0 * sum(scs) / len(scs), 2),
            "ge4k_f1_pct": round(100.0 * sum(ge4k) / max(len(ge4k), 1), 2),
            "ge8k_f1_pct": round(100.0 * sum(ge8k) / max(len(ge8k), 1), 2),
        }

    n_docs = len(doc_groups)
    mean_full_mib = round((tot_full_bytes / n_docs) / (1024.0 * 1024.0), 2)
    mean_single_mib = round((tot_single_bytes / n_docs) / (1024.0 * 1024.0), 2)
    mean_rag_kv_mib = round(((sum(rag_tok_lens) / len(rag_tok_lens)) * kv_bytes_per_tok) / (1024.0 * 1024.0), 2)

    arms_out = {
        "snapkv_20pct_larger_mem": {**_f1_summary(snap20_preds), "mean_state_mib": round(mean_full_mib * 0.20, 2)},
        "bge_large_en_v15_top4_rag": {
            **_f1_summary(rag_preds),
            "mean_retrieved_tokens": round(sum(rag_tok_lens) / len(rag_tok_lens), 1),
            "mean_active_kv_mib": mean_rag_kv_mib,
        },
        "ablation_1_uncentered_xkv_single_dict": {**_f1_summary(uncentered_single_preds), "mean_state_mib": mean_single_mib},
        "ablation_2_centered_single_dict": {**_f1_summary(centered_single_preds), "mean_state_mib": mean_single_mib},
    }
    if run_full_and_dual_elastic:
        mean_el_mib = round((tot_elastic_bytes / n_docs) / (1024.0 * 1024.0), 2)
        arms_out["bare_0shot"] = {**_f1_summary(bare_preds), "mean_state_mib": 0.0}
        arms_out["ablation_3_dual_elastic_true_int8"] = {
            **_f1_summary(dual_elastic_preds),
            "mean_state_mib": mean_el_mib,
            "memory_saved_pct_vs_full_kv": round(100.0 * (1.0 - mean_el_mib / mean_full_mib), 1),
            "mean_compile_sec_per_doc": round(tot_elastic_compile_sec / n_docs, 2),
        }
        arms_out["full_bf16_kv"] = {**_f1_summary(full_kv_preds), "mean_state_mib": mean_full_mib}

    out_json.write_text(
        json.dumps(
            {
                "model": "Qwen3-8B" if is_qwen3 else "Meta-Llama-3.1-8B-Instruct",
                "subset": subset,
                "total_questions": n_total,
                "unique_documents": n_docs,
                "mean_full_kv_mib": mean_full_mib,
                "arms": arms_out,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _run_llama31_locomo_streaming_worker(llama_path: str, judge_qwen_path: str, repo_root: Path, out_json: Path) -> None:
    """Verify Zero-Raw-KV 10-Slice Streaming Dual-Elastic + Centering Ablation on Meta-Llama-3.1-8B-Instruct (NO QK-Norm, Scaled Llama-3 RoPE!)."""
    _setup_imports(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        exact_mcnemar_two_sided_p,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        partition_locomo_into_10_slices,
    )
    from tinyvllm.lora.latent_index_weight_cache import append_streaming_segment_elastic_dictionary

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(llama_path)
    model = AutoModelForCausalLM.from_pretrained(llama_path, torch_dtype=torch.bfloat16).to(device).eval()

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(model.config, "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else sorted(stop_set)[0])
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    sink_ids, chat_end_ids, sink_keep = _chat_prefix_and_end_ids(tok, is_qwen3=False)
    holder = _build_triton_pool_holder(model, layer_group_size=2, max_rank=384, device=device)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    loc_oracles = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a, spk_b = loc_blind["speaker_a"], loc_blind["speaker_b"]

    doc_hdr = "Full Multi-Month Conversation:\n"
    full_loc_doc = doc_hdr + "\n\n".join(s["text"] for s in slices_10)
    q_hdr = "\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
    bare_hdr = f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    prefix_loc_ids = sink_ids + tok.encode(full_loc_doc, add_special_tokens=False)
    suffix_81_ids = [tok.encode(q_hdr + q["question"], add_special_tokens=False) + chat_end_ids for q in loc_oracles]
    bare_81_ids = [sink_ids + tok.encode(bare_hdr + q["question"], add_special_tokens=False) + chat_end_ids for q in loc_oracles]

    bare_txts = _greedy_full_or_short(model, tok, bare_81_ids, max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=device)
    full_txts = _greedy_full_or_short(model, tok, suffix_81_ids, max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=device, shared_prefix_ids=prefix_loc_ids)
    snap20_txts, _ = _eval_snapkv_generic(
        model, tok, prefix_loc_ids, suffix_81_ids, keep_ratio=0.20, obs_window=32, batch_size=16, max_new_tokens=32, pad_id=pad_id, stop_tensor=stop_tensor, device=device
    )

    rec_unc_1, _ = _compile_generic_elastic_or_single_gpu(
        model, prefix_loc_ids, sink_tokens=sink_keep, segment_tokens=65536, layer_group_size=2, segment_rank=256, use_centering=False, device=device
    )
    unc1_txts, _ = _eval_receipt_with_true_int8_triton(
        model, tok, holder, rec_unc_1, suffix_81_ids, max_new_tokens=32, batch_size=27, stop_tensor=stop_tensor, device=device
    )
    unc1_mib = rec_unc_1.total_bytes / (1024.0 * 1024.0)
    del rec_unc_1

    rec_cen_1, _ = _compile_generic_elastic_or_single_gpu(
        model, prefix_loc_ids, sink_tokens=sink_keep, segment_tokens=65536, layer_group_size=2, segment_rank=256, use_centering=True, device=device
    )
    cen1_txts, _ = _eval_receipt_with_true_int8_triton(
        model, tok, holder, rec_cen_1, suffix_81_ids, max_new_tokens=32, batch_size=27, stop_tensor=stop_tensor, device=device
    )
    cen1_mib = rec_cen_1.total_bytes / (1024.0 * 1024.0)
    del rec_cen_1

    # True 10-Slice Zero-Raw-KV Streaming on Meta-Llama-3.1-8B-Instruct (testing Scaled Llama-3 RoPE(-dT)!)
    s0_ids = sink_ids + tok.encode(doc_hdr + slices_10[0]["text"], add_special_tokens=False)
    rec_s0, s0_sec = _compile_generic_elastic_or_single_gpu(
        model, s0_ids, sink_tokens=sink_keep, segment_tokens=len(s0_ids) + 64, layer_group_size=2, segment_rank=256, use_centering=True, device=device
    )
    from tinyvllm.lora.latent_index_weight_cache import ElasticSegmentedLatentReceipt, _rebuild_elastic_receipt_from_segments

    el_cur = rec_s0 if isinstance(rec_s0, ElasticSegmentedLatentReceipt) else _rebuild_elastic_receipt_from_segments([rec_s0])
    for seg in el_cur.segments:
        for sd in seg.shared_directories:
            sd.to(device)
        for bk in seg.layer_banks:
            bk.to(device)
    for eb in el_cur.layer_banks:
        eb.to(device)

    n_q = int(model.config.num_attention_heads)
    n_kv = int(model.config.num_key_value_heads)
    d = int(getattr(model.config, "head_dim", int(model.config.hidden_size) // n_q))
    scale = 1.0 / math.sqrt(float(d))
    append_secs = [round(s0_sec, 3)]

    with torch.no_grad():
        for sl_obj in slices_10[1:]:
            d_ids = tok.encode("\n\n" + sl_obj["text"], add_special_tokens=False)
            dt = len(d_ids)
            torch.cuda.synchronize()
            t_a = time.perf_counter()
            seq_t = torch.tensor([d_ids], dtype=torch.long, device=device)
            h_c = model.model.embed_tokens(seq_t)
            pos_l = torch.arange(dt, dtype=torch.long, device=device).unsqueeze(0)
            cos_l, sin_l = model.model.rotary_emb(h_c, pos_l)
            cos_ndt, sin_ndt = model.model.rotary_emb(h_c[:, :1, :], torch.tensor([[-dt]], dtype=torch.long, device=device))
            dk_p, dv_p = [], []
            for l_i, layer in enumerate(model.model.layers):
                nm = layer.input_layernorm(h_c)
                sa = layer.self_attn
                qr, kr, vr = _proj_qkv_rot(sa, nm, cos_l, sin_l, 1, dt, n_q, n_kv, d)
                dk_p.append(kr[0].float())
                dv_p.append(vr[0].float())
                ao = el_cur.layer_banks[l_i].forward_fused_attention(qr, kr, vr, is_causal_local=True, scale=scale)
                hm = h_c + sa.o_proj(ao.transpose(1, 2).contiguous().view(1, dt, -1))
                h_c = hm + layer.mlp(layer.post_attention_layernorm(hm))

            el_cur = append_streaming_segment_elastic_dictionary(
                el_cur,
                delta_layer_keys_post_rope=dk_p,
                delta_layer_values=dv_p,
                cos_neg_delta_len=cos_ndt[0, 0],
                sin_neg_delta_len=sin_ndt[0, 0],
                delta_keys_global_positions=False,
                index_bits=8,
                weight_bits=8,
                use_randomized_svd=True,
                compute_dtype=torch.bfloat16,
                device=device,
            )
            torch.cuda.synchronize()
            append_secs.append(round(time.perf_counter() - t_a, 3))

    stream_txts, stream_eval_sec = _eval_receipt_with_true_int8_triton(
        model, tok, holder, el_cur, suffix_81_ids, max_new_tokens=32, batch_size=27, stop_tensor=stop_tensor, device=device
    )
    stream_mib = el_cur.total_bytes / (1024.0 * 1024.0)

    del model, holder, el_cur
    gc.collect()
    torch.cuda.empty_cache()

    # Judge all Llama-3.1 arms with the exact same frozen Qwen3-8B deterministic judge used across the paper!
    jtok = AutoTokenizer.from_pretrained(judge_qwen_path, trust_remote_code=True)
    jmod = AutoModelForCausalLM.from_pretrained(judge_qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
    j_stops = set()
    for se in (jtok.eos_token_id, getattr(getattr(jmod, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            j_stops.update(int(x) for x in se)
        elif isinstance(se, int):
            j_stops.add(int(se))
    j_pad = int(jtok.pad_token_id if jtok.pad_token_id is not None else sorted(j_stops)[0])
    j_stop_t = torch.tensor(sorted(j_stops), dtype=torch.long, device=device)

    def _clean_l(s: str) -> str:
        for sp_t in ("<|eot_id|>", "<|end_of_text|>"):
            s = s.replace(sp_t, "")
        return s.strip()

    def _score_arm(txts: list[str], mib_v: float, extra: dict | None = None) -> dict:
        j_ids = []
        cleaned = [_clean_l(t) for t in txts]
        for ct, qo in zip(cleaned, loc_oracles):
            cand = extract_final_short_answer(ct)
            jp = (
                "Judge whether Candidate Answer is factually equivalent to Gold Answer for the Question "
                "(accepting date/month/number paraphrases like 'May 7, 2023' == '7 May 2023').\n"
                f"Question: {qo['question']}\nGold Answer: {qo['answer']}\nCandidate Answer: {cand}\n"
                "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
            )
            rj = jtok.apply_chat_template([{"role": "user", "content": jp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            j_ids.append(jtok.encode(rj, add_special_tokens=False))
        j_outs = _greedy_full_or_short(jmod, jtok, j_ids, max_new_tokens=16, pad_id=j_pad, stop_tensor=j_stop_t, device=device)
        vs = ["VERDICT: YES" in x.upper() for x in j_outs]
        f1s = [compute_token_f1_and_containment(ct, q["answer"])["f1"] for ct, q in zip(cleaned, loc_oracles)]
        res = {
            "bools": vs,
            "overall_81_pass": f"{sum(vs)}/81",
            "overall_81_judge_acc": round(sum(vs) / 81.0, 4),
            "mean_token_f1": round(sum(f1s) / 81.0, 4),
            "state_mib": round(mib_v, 2),
        }
        if extra:
            res.update(extra)
        return res

    full_kv_mib = (len(prefix_loc_ids) * 32 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0)
    sc_bare = _score_arm(bare_txts, 0.0)
    sc_s20 = _score_arm(snap20_txts, full_kv_mib * 0.20)
    sc_unc1 = _score_arm(unc1_txts, unc1_mib)
    sc_cen1 = _score_arm(cen1_txts, cen1_mib)
    sc_str = _score_arm(
        stream_txts,
        stream_mib,
        {
            "eval_81_seconds": stream_eval_sec,
            "mean_delta_slice_append_seconds": round(sum(append_secs[1:]) / len(append_secs[1:]), 3),
        },
    )
    sc_full = _score_arm(full_txts, full_kv_mib)

    for ad in (sc_s20, sc_unc1, sc_cen1, sc_str):
        ad["mcnemar_vs_full_kv"] = exact_mcnemar_two_sided_p(ad["bools"], sc_full["bools"])
        ad["memory_saved_pct_vs_full_kv"] = round(100.0 * (1.0 - ad["state_mib"] / full_kv_mib), 1)
    for ad in (sc_bare, sc_s20, sc_unc1, sc_cen1, sc_str, sc_full):
        ad.pop("bools", None)

    out_json.write_text(
        json.dumps(
            {
                "model": "Meta-Llama-3.1-8B-Instruct (Zero QK-Norm, Scaled Llama-3 RoPE)",
                "benchmark": "ACL_2024_LoCoMo_conv30_10slice_streaming_81questions",
                "total_prefix_tokens": len(prefix_loc_ids),
                "full_kv_bf16_mib": round(full_kv_mib, 2),
                "arms": {
                    "bare_0shot": sc_bare,
                    "snapkv_20pct_larger_mem": sc_s20,
                    "ablation_1_uncentered_xkv_single_r256": sc_unc1,
                    "ablation_2_centered_single_r256": sc_cen1,
                    "ablation_3_dual_elastic_10slice_streaming_r256": sc_str,
                    "full_bf16_kv": sc_full,
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["orchestrate", "qwen_mfqa", "qwen_qasper", "llama_mfqa", "llama_qasper", "llama_locomo"], required=True)
    ap.add_argument("--gpus", default="1,2,3,4,5")
    ap.add_argument("--qwen-path", required=True)
    ap.add_argument("--llama-path", required=True)
    ap.add_argument("--bge-path", required=True)
    ap.add_argument("--lb-dir", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    lb_dir = Path(args.lb_dir).resolve()

    if args.worker == "qwen_mfqa":
        _run_longbench_controls_worker(subset="multifieldqa_en", jsonl_path=lb_dir / "multifieldqa_en.jsonl", model_path=args.qwen_path, bge_path=args.bge_path, is_qwen3=True, run_full_and_dual_elastic=False, repo_root=repo_root, out_json=Path(args.out_json))
        return
    if args.worker == "qwen_qasper":
        _run_longbench_controls_worker(subset="qasper", jsonl_path=lb_dir / "qasper.jsonl", model_path=args.qwen_path, bge_path=args.bge_path, is_qwen3=True, run_full_and_dual_elastic=False, repo_root=repo_root, out_json=Path(args.out_json))
        return
    if args.worker == "llama_mfqa":
        _run_longbench_controls_worker(subset="multifieldqa_en", jsonl_path=lb_dir / "multifieldqa_en.jsonl", model_path=args.llama_path, bge_path=args.bge_path, is_qwen3=False, run_full_and_dual_elastic=True, repo_root=repo_root, out_json=Path(args.out_json))
        return
    if args.worker == "llama_qasper":
        _run_longbench_controls_worker(subset="qasper", jsonl_path=lb_dir / "qasper.jsonl", model_path=args.llama_path, bge_path=args.bge_path, is_qwen3=False, run_full_and_dual_elastic=True, repo_root=repo_root, out_json=Path(args.out_json))
        return
    if args.worker == "llama_locomo":
        _run_llama31_locomo_streaming_worker(args.llama_path, args.qwen_path, repo_root, Path(args.out_json))
        return

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_ids) < 5:
        raise ValueError("Expected 5 idle GPUs in --gpus")
    pid = os.getpid()
    jobs = ["qwen_mfqa", "qwen_qasper", "llama_mfqa", "llama_qasper", "llama_locomo"]
    tmp_files = {j: Path(f"/dev/shm/hayate_v2ctrl_{j}_{pid}.json") for j in jobs}
    procs = []
    t0 = time.perf_counter()
    try:
        for j, gid in zip(jobs, gpu_ids[:5]):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gid
            cmd = [
                sys.executable,
                __file__,
                "--worker",
                j,
                "--qwen-path",
                args.qwen_path,
                "--llama-path",
                args.llama_path,
                "--bge-path",
                args.bge_path,
                "--lb-dir",
                str(lb_dir),
                "--repo-root",
                str(repo_root),
                "--out-json",
                str(tmp_files[j]),
            ]
            procs.append((j, gid, subprocess.Popen(cmd, env=env)))
        failed = []
        for j, gid, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((j, gid, rc))
        if failed:
            raise RuntimeError(f"Workers failed: {failed}")

        qm = json.loads(tmp_files["qwen_mfqa"].read_text("utf-8"))
        qq = json.loads(tmp_files["qwen_qasper"].read_text("utf-8"))
        lm = json.loads(tmp_files["llama_mfqa"].read_text("utf-8"))
        lq = json.loads(tmp_files["llama_qasper"].read_text("utf-8"))
        lloc = json.loads(tmp_files["llama_locomo"].read_text("utf-8"))

        # Merge Qwen3-8B controls with previously verified Qwen3-8B Bare/SnapKV-10%/Dual-Elastic/Full-KV on LongBench 350
        prev_rep = json.loads((repo_root / "artifacts/hierarchical_cache_v1/dual-elastic-triton-prefill-and-public-longbench-report.json").read_text("utf-8"))
        prev_qm = prev_rep["part_3_public_thudm_longbench_full_350_questions"]["multifieldqa_en_full_150"]["arms"]
        prev_qq = prev_rep["part_3_public_thudm_longbench_full_350_questions"]["qasper_full_200"]["arms"]

        qwen_macro_350 = {
            "bare_0shot": round((prev_qm["bare_0shot"]["official_f1_pct"] + prev_qq["bare_0shot"]["official_f1_pct"]) / 2.0, 2),
            "snapkv_10pct": round((prev_qm["snapkv_10pct"]["official_f1_pct"] + prev_qq["snapkv_10pct"]["official_f1_pct"]) / 2.0, 2),
            "snapkv_20pct_larger_mem": round((qm["arms"]["snapkv_20pct_larger_mem"]["official_f1_pct"] + qq["arms"]["snapkv_20pct_larger_mem"]["official_f1_pct"]) / 2.0, 2),
            "bge_large_en_v15_top4_rag": round((qm["arms"]["bge_large_en_v15_top4_rag"]["official_f1_pct"] + qq["arms"]["bge_large_en_v15_top4_rag"]["official_f1_pct"]) / 2.0, 2),
            "ablation_1_uncentered_xkv_single_dict": round((qm["arms"]["ablation_1_uncentered_xkv_single_dict"]["official_f1_pct"] + qq["arms"]["ablation_1_uncentered_xkv_single_dict"]["official_f1_pct"]) / 2.0, 2),
            "ablation_2_centered_single_dict": round((qm["arms"]["ablation_2_centered_single_dict"]["official_f1_pct"] + qq["arms"]["ablation_2_centered_single_dict"]["official_f1_pct"]) / 2.0, 2),
            "ablation_3_dual_elastic_true_int8": round((prev_qm["dual_elastic_true_int8_engine"]["official_f1_pct"] + prev_qq["dual_elastic_true_int8_engine"]["official_f1_pct"]) / 2.0, 2),
            "full_bf16_kv": round((prev_qm["full_bf16_kv"]["official_f1_pct"] + prev_qq["full_bf16_kv"]["official_f1_pct"]) / 2.0, 2),
        }
        llama_macro_350 = {
            k: round((lm["arms"][k]["official_f1_pct"] + lq["arms"][k]["official_f1_pct"]) / 2.0, 2)
            for k in ("bare_0shot", "snapkv_20pct_larger_mem", "bge_large_en_v15_top4_rag", "ablation_1_uncentered_xkv_single_dict", "ablation_2_centered_single_dict", "ablation_3_dual_elastic_true_int8", "full_bf16_kv")
        }

        report = {
            "kind": "V2_REVIEWER_CONTROLS_EQUAL_MEM_SNAPKV20_BGE_RAG_ABLATION_AND_LLAMA31_REPORT",
            "gpu_name": "NVIDIA A100 80GB PCIe",
            "wall_clock_5gpu_parallel_seconds": round(time.perf_counter() - t0, 2),
            "longbench_350q_macro_f1_summary": {
                "Qwen3_8B": qwen_macro_350,
                "Meta_Llama_3_1_8B_Instruct": llama_macro_350,
            },
            "qwen3_8b_longbench_controls": {"multifieldqa_en_150": qm, "qasper_200": qq},
            "llama31_8b_longbench_full_350": {"multifieldqa_en_150": lm, "qasper_200": lq},
            "llama31_8b_locomo_10slice_streaming_81": lloc,
        }
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", "utf-8")
        print(f"V2_CONTROLS_ALL_DONE_IN={round(time.perf_counter() - t0, 2)}s", flush=True)
    finally:
        for p in tmp_files.values():
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
