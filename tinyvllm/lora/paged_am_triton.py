from __future__ import annotations

import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


def _next_pow2(val: int) -> int:
    out = 1
    while out < int(val):
        out *= 2
    return out


if _HAS_TRITON:
    @triton.jit
    def _paged_decode_attn_beta_kernel(
        q_ptr,              # [B, H_q, D]
        k_cache_ptr,        # [N_BLK, BLK_SZ, H_kv, D]
        v_cache_ptr,        # [N_BLK, BLK_SZ, H_kv, D]
        beta_cache_ptr,     # [N_BLK, BLK_SZ, H_kv] fp32
        block_tables_ptr,   # [B, MAX_BLKS] int32
        context_lens_ptr,   # [B] int32
        out_ptr,            # [B, H_q, D]
        softmax_scale,
        stride_qb, stride_qh, stride_qd,
        stride_kb, stride_ks, stride_kh, stride_kd,
        stride_vb, stride_vs, stride_vh, stride_vd,
        stride_bb, stride_bs, stride_bh,
        stride_btb, stride_btm,
        stride_ob, stride_oh, stride_od,
        GROUP_SIZE: tl.constexpr,
        MAX_BLKS: tl.constexpr,
        BLK_SZ: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hq = tl.program_id(1)
        pid_hkv = pid_hq // GROUP_SIZE

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < HEAD_DIM

        q_off = pid_b * stride_qb + pid_hq * stride_qh + offs_d * stride_qd
        q_vec = tl.load(q_ptr + q_off, mask=mask_d, other=0.0).to(tl.float32)

        seq_len = tl.load(context_lens_ptr + pid_b)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        for blk_idx in range(0, MAX_BLKS):
            tok_base = blk_idx * BLK_SZ
            if tok_base < seq_len:
                phys_blk = tl.load(block_tables_ptr + pid_b * stride_btb + blk_idx * stride_btm)
                valid_blk = phys_blk >= 0
                safe_blk = tl.where(valid_blk, phys_blk, 0).to(tl.int64)

                for intra in range(0, BLK_SZ):
                    tok_pos = tok_base + intra
                    active = valid_blk & (tok_pos < seq_len)
                    k_off = safe_blk * stride_kb + intra * stride_ks + pid_hkv * stride_kh + offs_d * stride_kd
                    k_vec = tl.load(k_cache_ptr + k_off, mask=mask_d & active, other=0.0).to(tl.float32)
                    b_off = safe_blk * stride_bb + intra * stride_bs + pid_hkv * stride_bh
                    beta_val = tl.load(beta_cache_ptr + b_off, mask=active, other=0.0).to(tl.float32)

                    dot = tl.sum(q_vec * k_vec, axis=0) * softmax_scale + beta_val
                    score = tl.where(active, dot, -float("inf"))

                    m_new = tl.maximum(m_i, score)
                    m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
                    alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
                    p_val = tl.where(active, tl.exp(score - m_safe), 0.0)

                    v_off = safe_blk * stride_vb + intra * stride_vs + pid_hkv * stride_vh + offs_d * stride_vd
                    v_vec = tl.load(v_cache_ptr + v_off, mask=mask_d & active, other=0.0).to(tl.float32)

                    acc = acc * alpha + p_val * v_vec
                    l_i = l_i * alpha + p_val
                    m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        out_vec = acc * inv_l
        out_off = pid_b * stride_ob + pid_hq * stride_oh + offs_d * stride_od
        tl.store(out_ptr + out_off, out_vec, mask=mask_d)


@torch.no_grad()
def write_compacted_am_blocks(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    *,
    block_ids: list[int],
    c_k: torch.Tensor,
    c_v: torch.Tensor,
    beta: torch.Tensor,
) -> int:
    # c_k, c_v: [num_kv_heads, compact_t, head_dim]; beta: [num_kv_heads, compact_t]
    block_size = int(k_cache.shape[1])
    compact_t = int(c_k.shape[1])
    max_cap = len(block_ids) * block_size
    if compact_t > max_cap:
        raise ValueError(f"compact_t={compact_t} exceeds allocated block capacity={max_cap}")

    ck_tok = c_k.permute(1, 0, 2).to(device=k_cache.device, dtype=k_cache.dtype).contiguous()
    cv_tok = c_v.permute(1, 0, 2).to(device=v_cache.device, dtype=v_cache.dtype).contiguous()
    b_tok = beta.permute(1, 0).to(device=beta_cache.device, dtype=torch.float32).contiguous()

    written = 0
    for b_id in block_ids:
        k_cache[int(b_id)].zero_()
        v_cache[int(b_id)].zero_()
        beta_cache[int(b_id)].zero_()
        rem = compact_t - written
        if rem <= 0:
            continue
        take = min(block_size, rem)
        k_cache[int(b_id), :take].copy_(ck_tok[written : written + take])
        v_cache[int(b_id), :take].copy_(cv_tok[written : written + take])
        beta_cache[int(b_id), :take].copy_(b_tok[written : written + take])
        written += take
    return written


@torch.no_grad()
def reset_beta_for_new_slots(beta_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
    if beta_cache.numel() == 0 or slot_mapping is None or slot_mapping.numel() == 0:
        return
    flat_beta = beta_cache.view(-1, beta_cache.shape[-1])
    valid = slot_mapping >= 0
    safe_slots = slot_mapping.clamp_min(0).to(torch.long)
    if bool(valid.all()):
        flat_beta.index_fill_(0, safe_slots, 0.0)
    else:
        zeros = torch.zeros((safe_slots.shape[0], flat_beta.shape[1]), device=beta_cache.device, dtype=beta_cache.dtype)
        cur = flat_beta.index_select(0, safe_slots)
        flat_beta.index_copy_(0, safe_slots, torch.where(valid.unsqueeze(-1), zeros, cur))


def _paged_decode_attn_beta_torch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    bsz, num_q_heads, head_dim = q.shape
    block_size = int(k_cache.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    group_size = num_q_heads // num_kv_heads
    max_blocks = int(block_tables.shape[1])
    max_tokens = max_blocks * block_size

    safe_bt = block_tables.clamp_min(0).to(torch.long)
    k_dense = k_cache[safe_bt].reshape(bsz, max_tokens, num_kv_heads, head_dim).float()
    v_dense = v_cache[safe_bt].reshape(bsz, max_tokens, num_kv_heads, head_dim).float()
    b_dense = beta_cache[safe_bt].reshape(bsz, max_tokens, num_kv_heads).float()

    q_grp = q.float().view(bsz, num_kv_heads, group_size, head_dim)
    scores = torch.einsum("bkgd,btkd->bkgt", q_grp, k_dense) * float(scale) + b_dense.permute(0, 2, 1).unsqueeze(2)

    tok_pos = torch.arange(max_tokens, device=q.device, dtype=torch.int32).view(1, 1, 1, max_tokens)
    blk_valid = (block_tables >= 0).repeat_interleave(block_size, dim=1).view(bsz, 1, 1, max_tokens)
    valid = blk_valid & (tok_pos < context_lens.view(bsz, 1, 1, 1))
    scores = scores.masked_fill(~valid, float("-inf"))

    probs = F.softmax(scores, dim=-1)
    out = torch.einsum("bkgt,btkd->bkgd", probs, v_dense).reshape(bsz, num_q_heads, head_dim)
    return out.to(dtype=q.dtype)


def paged_decode_attention_with_beta(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    scale: float,
    use_triton_if_cuda: bool = True,
) -> torch.Tensor:
    if use_triton_if_cuda and _HAS_TRITON and q.is_cuda:
        bsz, num_q_heads, head_dim = q.shape
        num_kv_heads = int(k_cache.shape[2])
        group_size = num_q_heads // num_kv_heads
        out = torch.empty_like(q)
        _paged_decode_attn_beta_kernel[(bsz, num_q_heads)](
            q,
            k_cache,
            v_cache,
            beta_cache,
            block_tables,
            context_lens,
            out,
            float(scale),
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
            beta_cache.stride(0), beta_cache.stride(1), beta_cache.stride(2),
            block_tables.stride(0), block_tables.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            GROUP_SIZE=group_size,
            MAX_BLKS=int(block_tables.shape[1]),
            BLK_SZ=int(k_cache.shape[1]),
            HEAD_DIM=head_dim,
            BLOCK_D=_next_pow2(head_dim),
        )
        return out
    return _paged_decode_attn_beta_torch(q, k_cache, v_cache, beta_cache, block_tables, context_lens, scale)


def paged_prefill_attention_with_beta(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    block_tables: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    bsz = int(block_tables.shape[0])
    num_q_heads, head_dim = int(q.shape[1]), int(q.shape[2])
    block_size = int(k_cache.shape[1])
    num_kv_heads = int(k_cache.shape[2])
    group_size = num_q_heads // num_kv_heads

    cu_q_list = cu_seqlens_q.detach().cpu().tolist()
    cu_k_list = cu_seqlens_k.detach().cpu().tolist()
    out = torch.empty_like(q)

    for b_i in range(bsz):
        qs, qe = int(cu_q_list[b_i]), int(cu_q_list[b_i + 1])
        q_len = qe - qs
        if q_len <= 0:
            continue
        k_len = int(cu_k_list[b_i + 1] - cu_k_list[b_i])
        n_blks = (k_len + block_size - 1) // block_size
        blks = block_tables[b_i, :n_blks].clamp_min(0).to(torch.long)

        k_seq = k_cache[blks].reshape(-1, num_kv_heads, head_dim)[:k_len].float()
        v_seq = v_cache[blks].reshape(-1, num_kv_heads, head_dim)[:k_len].float()
        b_seq = beta_cache[blks].reshape(-1, num_kv_heads)[:k_len].float()

        q_sub = q[qs:qe].float().view(q_len, num_kv_heads, group_size, head_dim)
        scores = torch.einsum("qkgd,tkd->qkgt", q_sub, k_seq) * float(scale) + b_seq.permute(1, 0).unsqueeze(0).unsqueeze(2)

        pref_len = k_len - q_len
        q_idx = torch.arange(q_len, device=q.device).unsqueeze(1) + pref_len
        k_idx = torch.arange(k_len, device=q.device).unsqueeze(0)
        causal_mask = k_idx <= q_idx
        scores = scores.masked_fill(~causal_mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        probs = F.softmax(scores, dim=-1)
        o_sub = torch.einsum("qkgt,tkd->qkgd", probs, v_seq).reshape(q_len, num_q_heads, head_dim)
        out[qs:qe] = o_sub.to(dtype=q.dtype)
    return out
