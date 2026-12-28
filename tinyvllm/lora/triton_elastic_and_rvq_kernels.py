from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


# =============================================================================
# 1. Option 1 Fast Path: Inference-Frozen & Triton-Fused Top-K Sparse Memory Bank
# =============================================================================


if HAS_TRITON:

    @triton.jit
    def _fused_top4_gather_accumulate_bf16_kernel(
        base_ptr,        # [N, D] bf16/fp16
        vals_ptr,        # [S, D] bf16/fp16
        idx_ptr,         # [N, 4] int64/int32
        w_ptr,           # [N, 4] fp32 (already multiplied by scale * relu(cos)!)
        out_ptr,         # [N, D] bf16/fp16
        n_tokens,
        d_out: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        if pid_n >= n_tokens:
            return

        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_d = offs_d < d_out

        i0 = tl.load(idx_ptr + pid_n * 4 + 0)
        i1 = tl.load(idx_ptr + pid_n * 4 + 1)
        i2 = tl.load(idx_ptr + pid_n * 4 + 2)
        i3 = tl.load(idx_ptr + pid_n * 4 + 3)

        w0 = tl.load(w_ptr + pid_n * 4 + 0).to(tl.float32)
        w1 = tl.load(w_ptr + pid_n * 4 + 1).to(tl.float32)
        w2 = tl.load(w_ptr + pid_n * 4 + 2).to(tl.float32)
        w3 = tl.load(w_ptr + pid_n * 4 + 3).to(tl.float32)

        base_v = tl.load(base_ptr + pid_n * d_out + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v0 = tl.load(vals_ptr + i0 * d_out + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v1 = tl.load(vals_ptr + i1 * d_out + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v2 = tl.load(vals_ptr + i2 * d_out + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        v3 = tl.load(vals_ptr + i3 * d_out + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        acc = base_v + w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3
        tl.store(out_ptr + pid_n * d_out + offs_d, acc.to(out_ptr.dtype.element_ty), mask=mask_d)


class FastInferenceSparseMemoryBank(nn.Module):
    """Zero-overhead inference wrapper for `ElasticTopKMemoryWeightBank`:
      1) Pre-normalizes and caches `slot_keys_bf16`, `query_proj_bf16`, `slot_values_bf16`, and scalar `temp` ONCE;
      2) Executes BF16 TensorCore `q @ K^T` + fused Top-4 Triton gather-accumulate kernel without per-step FP32
         weight casts or key re-normalization!
    """

    def __init__(self, trained_bank: nn.Module) -> None:
        super().__init__()
        self.base_module = trained_bank.base_module
        self.in_features = int(trained_bank.in_features)
        self.out_features = int(trained_bank.out_features)
        self.num_slots = int(trained_bank.num_slots)
        self.key_dim = int(trained_bank.key_dim)
        self.top_k = int(trained_bank.top_k)
        self.scale = float(trained_bank.scale)

        ref_p = next(self.base_module.parameters())
        dt = ref_p.dtype if ref_p.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        dev = ref_p.device

        with torch.no_grad():
            self.register_buffer("q_proj_w", trained_bank.query_proj.detach().to(device=dev, dtype=dt).contiguous())
            k_n = F.normalize(trained_bank.slot_keys.detach().float(), p=2, dim=-1).t().to(device=dev, dtype=dt).contiguous()
            self.register_buffer("k_norm_t", k_n)  # [d_key, N_slots] contiguous for single cublas gemv/gemm
            self.register_buffer("vals_bf16", trained_bank.slot_values.detach().to(device=dev, dtype=dt).contiguous())
            self.temp_val = float(trained_bank.log_temp.detach().float().exp().clamp(min=1.0, max=60.0).item())

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_module(x)
        orig_shape = base_out.shape
        n_tok = int(x.numel() // self.in_features)
        if n_tok == 0:
            return base_out

        xf = x.reshape(n_tok, self.in_features)
        q_raw = F.linear(xf, self.q_proj_w)  # [N, d_key] bf16
        q_norm = F.normalize(q_raw.float(), p=2, dim=-1).to(dtype=xf.dtype)
        cos_sim = torch.matmul(q_norm, self.k_norm_t).float()  # [N, N_slots]

        topk_cos, topk_idx = torch.topk(cos_sim, self.top_k, dim=-1)  # [N, K]
        topk_probs = F.softmax(topk_cos * self.temp_val, dim=-1)
        eff_w = (self.scale * topk_probs * F.relu(topk_cos)).contiguous()  # [N, K] fp32

        base_2d = base_out.reshape(n_tok, self.out_features).contiguous()
        if HAS_TRITON and base_2d.is_cuda and self.top_k == 4 and base_2d.dtype in (torch.bfloat16, torch.float16):
            out_2d = torch.empty_like(base_2d)
            block_d = 256
            grid = (n_tok, triton.cdiv(self.out_features, block_d))
            _fused_top4_gather_accumulate_bf16_kernel[grid](
                base_2d,
                self.vals_bf16,
                topk_idx.contiguous(),
                eff_w,
                out_2d,
                n_tok,
                d_out=self.out_features,
                BLOCK_D=block_d,
            )
            return out_2d.view(orig_shape)

        gathered = self.vals_bf16.index_select(0, topk_idx.reshape(-1)).view(n_tok, self.top_k, self.out_features).float()
        delta = torch.sum(eff_w.unsqueeze(-1) * gathered, dim=1).to(dtype=base_2d.dtype)
        return (base_2d + delta).view(orig_shape)


# =============================================================================
# 2. Option 2 Fast Path: Compressed Resident Tenant RVQ-3 + Sparse INT4 Escape
#    Zero-Decompression Split-K Triton Decode Attention!
# =============================================================================


@dataclass
class CompressedSubagentRVQState:
    """True compressed GPU-resident representation for a Subagent (NEVER materializes BF16 KV in HBM!):
      - `k_codes`: [L, H_kv, T, M] int32/uint8 packed or [L, H_kv, T, M, S] uint8 pointer IDs
      - `v_codes`: [L, H_kv, T, M, S] uint8 pointer IDs
      - `k_norms`: [L, H_kv, T] float16
      - `v_norms`: [L, H_kv, T] float16
      - Optional compact per-layer sparse INT4 escape patch (`esc_tok_idx`, `esc_packed_int4`, `esc_scales`)
    """

    num_tokens: int
    stages: int
    k_codes: torch.Tensor   # [L, H_kv, T, M, S] uint8
    v_codes: torch.Tensor   # [L, H_kv, T, M, S] uint8
    k_norms: torch.Tensor   # [L, H_kv, T] fp16
    v_norms: torch.Tensor   # [L, H_kv, T] fp16

    @property
    def resident_vram_bytes(self) -> int:
        return int(
            self.k_codes.numel() * self.k_codes.element_size()
            + self.v_codes.numel() * self.v_codes.element_size()
            + self.k_norms.numel() * self.k_norms.element_size()
            + self.v_norms.numel() * self.v_norms.element_size()
        )


if HAS_TRITON:

    @triton.jit
    def _rvq3_splitk_decode_clean_stage1_kernel(
        q_ptr,          # [B, H_q, D] fp16/bf16
        k_codes_ptr,    # [B, H_kv, T, M, 3] uint8
        v_codes_ptr,    # [B, H_kv, T, M, 3] uint8
        k_norms_ptr,    # [B, H_kv, T] fp16
        v_norms_ptr,    # [B, H_kv, T] fp16
        cb_k_ptr,       # [3, M, 256, d_sub] fp16
        cb_v_ptr,       # [3, M, 256, d_sub] fp16
        cos_ptr,        # [T, D // 2] fp16
        sin_ptr,        # [T, D // 2] fp16
        mid_out_ptr,    # [B, H_q, NUM_SPLITS, D] fp32
        mid_lse_ptr,    # [B, H_q, NUM_SPLITS] fp32
        seq_len,
        sm_scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        M_SUB: tl.constexpr,
        D_SUB: tl.constexpr,
        D_HEAD: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_sp = tl.program_id(1)

        b_idx = pid_bh // H_Q
        hq_idx = pid_bh % H_Q
        hkv_idx = hq_idx // GQA_GROUP

        per_split = tl.cdiv(seq_len, NUM_SPLITS)
        t_start = pid_sp * per_split
        t_end = tl.minimum(seq_len, t_start + per_split)

        offs_d = tl.arange(0, D_HEAD)
        out_base = ((b_idx * H_Q + hq_idx) * NUM_SPLITS + pid_sp) * D_HEAD
        lse_off = (b_idx * H_Q + hq_idx) * NUM_SPLITS + pid_sp

        if t_start >= t_end:
            tl.store(mid_out_ptr + out_base + offs_d, tl.zeros([D_HEAD], dtype=tl.float32))
            tl.store(mid_lse_ptr + lse_off, -float("inf"))
            return

        half_d: tl.constexpr = D_HEAD // 2
        q_base = (b_idx * H_Q + hq_idx) * D_HEAD
        offs_ds = tl.arange(0, D_SUB)
        bh_kv_base = (b_idx * H_KV + hkv_idx) * seq_len

        # Pass 1 over split [t_start, t_end): compute exact m_split and l_split in SRAM
        m_i = -float("inf")
        l_i = 0.0
        for t0 in range(t_start, t_end, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mask_t = offs_t < t_end
            dot_sum = tl.zeros([BLOCK_T], dtype=tl.float32)

            for m_s in tl.static_range(0, M_SUB):
                code_ptr_base = ((bh_kv_base + offs_t) * M_SUB + m_s) * 3
                c0 = tl.load(k_codes_ptr + code_ptr_base + 0, mask=mask_t, other=0).to(tl.int32)
                c1 = tl.load(k_codes_ptr + code_ptr_base + 1, mask=mask_t, other=0).to(tl.int32)
                c2 = tl.load(k_codes_ptr + code_ptr_base + 2, mask=mask_t, other=0).to(tl.int32)

                cb0_off = (0 * M_SUB + m_s) * 256 * D_SUB
                cb1_off = (1 * M_SUB + m_s) * 256 * D_SUB
                cb2_off = (2 * M_SUB + m_s) * 256 * D_SUB

                kv0 = tl.load(cb_k_ptr + cb0_off + c0[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                kv1 = tl.load(cb_k_ptr + cb1_off + c1[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                kv2 = tl.load(cb_k_ptr + cb2_off + c2[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                k_sub = kv0 + kv1 + kv2

                if m_s < (M_SUB // 2):
                    col_a = m_s * D_SUB
                    q_cos = tl.load(cos_ptr + offs_t[:, None] * half_d + (col_a + offs_ds)[None, :], mask=mask_t[:, None], other=1.0).to(tl.float32)
                    q_sin = tl.load(sin_ptr + offs_t[:, None] * half_d + (col_a + offs_ds)[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                    qa = tl.load(q_ptr + q_base + col_a + offs_ds).to(tl.float32)
                    qb = tl.load(q_ptr + q_base + half_d + col_a + offs_ds).to(tl.float32)
                    q_sub = qa[None, :] * q_cos + qb[None, :] * q_sin
                else:
                    col_b = (m_s - (M_SUB // 2)) * D_SUB
                    q_cos = tl.load(cos_ptr + offs_t[:, None] * half_d + (col_b + offs_ds)[None, :], mask=mask_t[:, None], other=1.0).to(tl.float32)
                    q_sin = tl.load(sin_ptr + offs_t[:, None] * half_d + (col_b + offs_ds)[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                    qa = tl.load(q_ptr + q_base + col_b + offs_ds).to(tl.float32)
                    qb = tl.load(q_ptr + q_base + half_d + col_b + offs_ds).to(tl.float32)
                    q_sub = qb[None, :] * q_cos - qa[None, :] * q_sin

                dot_sum += tl.sum(q_sub * k_sub, axis=1)

            kn = tl.load(k_norms_ptr + bh_kv_base + offs_t, mask=mask_t, other=0.0).to(tl.float32)
            scores = tl.where(mask_t, dot_sum * kn * sm_scale, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
            l_i = l_i * tl.exp(m_i - m_ij) + tl.sum(tl.exp(scores - m_ij), axis=0)
            m_i = m_ij

        # Initialize 16 x 8 partial V accumulators via clean per-subspace store!
        for m_s in tl.static_range(0, M_SUB):
            tl.store(mid_out_ptr + out_base + m_s * D_SUB + offs_ds, tl.zeros([D_SUB], dtype=tl.float32))

        inv_l = 1.0 / tl.maximum(l_i, 1e-12)
        for t0 in range(t_start, t_end, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            mask_t = offs_t < t_end
            dot_sum = tl.zeros([BLOCK_T], dtype=tl.float32)

            for m_s in tl.static_range(0, M_SUB):
                code_ptr_base = ((bh_kv_base + offs_t) * M_SUB + m_s) * 3
                c0 = tl.load(k_codes_ptr + code_ptr_base + 0, mask=mask_t, other=0).to(tl.int32)
                c1 = tl.load(k_codes_ptr + code_ptr_base + 1, mask=mask_t, other=0).to(tl.int32)
                c2 = tl.load(k_codes_ptr + code_ptr_base + 2, mask=mask_t, other=0).to(tl.int32)

                cb0_off = (0 * M_SUB + m_s) * 256 * D_SUB
                cb1_off = (1 * M_SUB + m_s) * 256 * D_SUB
                cb2_off = (2 * M_SUB + m_s) * 256 * D_SUB

                kv0 = tl.load(cb_k_ptr + cb0_off + c0[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                kv1 = tl.load(cb_k_ptr + cb1_off + c1[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                kv2 = tl.load(cb_k_ptr + cb2_off + c2[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                k_sub = kv0 + kv1 + kv2

                if m_s < (M_SUB // 2):
                    col_a = m_s * D_SUB
                    q_cos = tl.load(cos_ptr + offs_t[:, None] * half_d + (col_a + offs_ds)[None, :], mask=mask_t[:, None], other=1.0).to(tl.float32)
                    q_sin = tl.load(sin_ptr + offs_t[:, None] * half_d + (col_a + offs_ds)[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                    qa = tl.load(q_ptr + q_base + col_a + offs_ds).to(tl.float32)
                    qb = tl.load(q_ptr + q_base + half_d + col_a + offs_ds).to(tl.float32)
                    q_sub = qa[None, :] * q_cos + qb[None, :] * q_sin
                else:
                    col_b = (m_s - (M_SUB // 2)) * D_SUB
                    q_cos = tl.load(cos_ptr + offs_t[:, None] * half_d + (col_b + offs_ds)[None, :], mask=mask_t[:, None], other=1.0).to(tl.float32)
                    q_sin = tl.load(sin_ptr + offs_t[:, None] * half_d + (col_b + offs_ds)[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                    qa = tl.load(q_ptr + q_base + col_b + offs_ds).to(tl.float32)
                    qb = tl.load(q_ptr + q_base + half_d + col_b + offs_ds).to(tl.float32)
                    q_sub = qb[None, :] * q_cos - qa[None, :] * q_sin

                dot_sum += tl.sum(q_sub * k_sub, axis=1)

            kn = tl.load(k_norms_ptr + bh_kv_base + offs_t, mask=mask_t, other=0.0).to(tl.float32)
            scores = tl.where(mask_t, dot_sum * kn * sm_scale, -float("inf"))
            vn = tl.load(v_norms_ptr + bh_kv_base + offs_t, mask=mask_t, other=0.0).to(tl.float32)
            pw = tl.exp(scores - m_i) * inv_l * vn

            for m_s in tl.static_range(0, M_SUB):
                code_ptr_base = ((bh_kv_base + offs_t) * M_SUB + m_s) * 3
                vc0 = tl.load(v_codes_ptr + code_ptr_base + 0, mask=mask_t, other=0).to(tl.int32)
                vc1 = tl.load(v_codes_ptr + code_ptr_base + 1, mask=mask_t, other=0).to(tl.int32)
                vc2 = tl.load(v_codes_ptr + code_ptr_base + 2, mask=mask_t, other=0).to(tl.int32)

                cb0_off = (0 * M_SUB + m_s) * 256 * D_SUB
                cb1_off = (1 * M_SUB + m_s) * 256 * D_SUB
                cb2_off = (2 * M_SUB + m_s) * 256 * D_SUB

                vv0 = tl.load(cb_v_ptr + cb0_off + vc0[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                vv1 = tl.load(cb_v_ptr + cb1_off + vc1[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                vv2 = tl.load(cb_v_ptr + cb2_off + vc2[:, None] * D_SUB + offs_ds[None, :], mask=mask_t[:, None], other=0.0).to(tl.float32)
                v_part = tl.sum(pw[:, None] * (vv0 + vv1 + vv2), axis=0)

                prev = tl.load(mid_out_ptr + out_base + m_s * D_SUB + offs_ds)
                tl.store(mid_out_ptr + out_base + m_s * D_SUB + offs_ds, prev + v_part)

        tl.store(mid_lse_ptr + lse_off, m_i + tl.log(tl.maximum(l_i, 1e-20)))


@torch.no_grad()
def rvq3_zero_decompression_decode_attention(
    q: torch.Tensor,          # [B, H_q, D] (post-RoPE query at current decode step)
    k_codes: torch.Tensor,    # [B, H_kv, T, M, 3] uint8
    v_codes: torch.Tensor,    # [B, H_kv, T, M, 3] uint8
    k_norms: torch.Tensor,    # [B, H_kv, T] fp16
    v_norms: torch.Tensor,    # [B, H_kv, T] fp16
    cb_k_fp16: torch.Tensor,  # [3, M, 256, d_sub] fp16
    cb_v_fp16: torch.Tensor,  # [3, M, 256, d_sub] fp16
    cos_half: torch.Tensor,   # [T, D // 2] fp16
    sin_half: torch.Tensor,   # [T, D // 2] fp16
    *,
    num_splits: int = 16,
) -> torch.Tensor:
    """Execute exact Split-K GQA decode attention directly over uint8 3-stage Tenant RVQ pointers (0 BF16 KV in HBM!).

    Includes exact reference fallback on CPU/macOS for unit testing.
    """
    bsz, h_q, d_head = [int(x) for x in q.shape]
    _, h_kv, seq_len, m_sub, _ = [int(x) for x in k_codes.shape]
    d_sub = d_head // m_sub
    gqa_group = h_q // h_kv
    sm_scale = 1.0 / math.sqrt(float(d_head))

    if HAS_TRITON and q.is_cuda and m_sub == 16 and d_sub == 8 and d_head == 128:
        mid_out = torch.empty((bsz, h_q, num_splits, d_head), device=q.device, dtype=torch.float32)
        mid_lse = torch.empty((bsz, h_q, num_splits), device=q.device, dtype=torch.float32)
        grid = (bsz * h_q, num_splits)
        _rvq3_splitk_decode_clean_stage1_kernel[grid](
            q.contiguous(),
            k_codes.contiguous(),
            v_codes.contiguous(),
            k_norms.contiguous(),
            v_norms.contiguous(),
            cb_k_fp16.contiguous(),
            cb_v_fp16.contiguous(),
            cos_half.contiguous(),
            sin_half.contiguous(),
            mid_out,
            mid_lse,
            seq_len,
            sm_scale,
            H_Q=h_q,
            H_KV=h_kv,
            GQA_GROUP=gqa_group,
            M_SUB=m_sub,
            D_SUB=d_sub,
            D_HEAD=d_head,
            NUM_SPLITS=num_splits,
            BLOCK_T=64,
        )
        w_sp = torch.softmax(mid_lse, dim=-1).unsqueeze(-1)  # [B, H_q, S, 1]
        return torch.sum(w_sp * mid_out, dim=2).to(dtype=q.dtype)

    # Exact mathematical reference (used on CPU / unit tests)
    half = d_head // 2
    c_full = torch.cat([cos_half.float(), cos_half.float()], dim=-1)  # [T, D]
    s_full = torch.cat([sin_half.float(), sin_half.float()], dim=-1)

    def _lut(codes_u8: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
        # codes_u8: [B, H_kv, T, M, 3], cb: [3, M, 256, d_sub]
        acc = torch.zeros((bsz, h_kv, seq_len, m_sub, d_sub), device=q.device, dtype=torch.float32)
        for st in range(3):
            idx = codes_u8[..., st].long()  # [B, H_kv, T, M]
            for m_i in range(m_sub):
                acc[:, :, :, m_i, :] += cb[st, m_i].float().index_select(0, idx[:, :, :, m_i].reshape(-1)).view(bsz, h_kv, seq_len, d_sub)
        return acc.reshape(bsz, h_kv, seq_len, d_head)

    k_pre = _lut(k_codes, cb_k_fp16) * k_norms.float().unsqueeze(-1)
    v_rec = _lut(v_codes, cb_v_fp16) * v_norms.float().unsqueeze(-1)
    k_rot = torch.cat([-k_pre[..., half:], k_pre[..., :half]], dim=-1)
    k_post = k_pre * c_full.view(1, 1, seq_len, d_head) + k_rot * s_full.view(1, 1, seq_len, d_head)

    k_exp = k_post.repeat_interleave(gqa_group, dim=1)  # [B, H_q, T, D]
    v_exp = v_rec.repeat_interleave(gqa_group, dim=1)
    scores = torch.matmul(q.float().unsqueeze(2), k_exp.transpose(-1, -2)).squeeze(2) * sm_scale  # [B, H_q, T]
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs.unsqueeze(2), v_exp).squeeze(2)
    return out.to(dtype=q.dtype)
