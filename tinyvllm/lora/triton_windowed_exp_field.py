from __future__ import annotations

import math
import os
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.parametric_kv_weights import fold_inverse_rope_into_keys
from tinyvllm.lora.streaming_lsm_kv_field import PackedLayerWeightSlice, StreamingLSMWeightLayer

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU / macOS fallback
    _HAS_TRITON = False

    class _DummyTriton:
        @staticmethod
        def jit(fn):
            return fn

    class _DummyTL:
        constexpr = int

    triton = _DummyTriton()  # type: ignore[assignment]
    tl = _DummyTL()  # type: ignore[assignment]


@triton.jit
def _ragged_windowed_exp_field_fwd_kernel(
    q_rot_ptr,          # [N_tok, H_q, D]
    q_pos_ptr,          # [N_tok] int64
    u_loc_ptr,          # [N_tok] int32 (clamped turn-local offset in [0..64])
    inv_freq_ptr,       # [HALF_D] float32
    sink_k_ptr,         # [H_kv, S_sink, D] bf16/fp16
    sink_v_ptr,         # [H_kv, S_sink, D] bf16/fp16
    wk_int8_ptr,        # [Cap_M, D] int8
    wv_int8_ptr,        # [Cap_M, D] int8
    wk_row_s_ptr,       # [Cap_M] fp16
    wv_row_s_ptr,       # [Cap_M] fp16
    b_ell_ptr,          # [Cap_M] fp16
    wk_col_s_ptr,       # [Max_W, H_kv, D] fp16
    wv_col_s_ptr,       # [Max_W, H_kv, D] fp16
    win_offsets_ptr,    # [Max_W, H_kv, 2] int32 -> (start_m, len_m)
    win_lags_ptr,       # [Max_W] int32 -> exact non-overlapping cumulative token lag per sealed window!
    num_win_ptr,        # [1] int32 (GPU scalar -> 100% CUDA Graph safe dynamic window growth!)
    extra_lag_ptr,      # [1] int32 (0 if no active live tail, else active live tail token count)
    live_o_ptr,         # [N_tok, H_q, D] optional live FlashAttention output
    live_lse_ptr,       # [N_tok, H_q] or [H_q, N_tok] float32 optional live LSE
    out_mu_ptr,         # [N_tok, H_q, D]
    out_lse_ptr,        # [N_tok, H_q] float32
    n_tok: int,
    s_sink: int,
    sm_scale: float,
    stride_qt: int,
    stride_qh: int,
    stride_live_lse_t: int,
    stride_live_lse_h: int,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    LAG_STEP: tl.constexpr,
    LAG_CAP: tl.constexpr,
    HAS_LIVE_KV: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_hq = tl.program_id(1)
    if pid_t >= n_tok:
        return

    h_kv = pid_hq // GQA
    D: tl.constexpr = HALF_D * 2
    offs_h = tl.arange(0, HALF_D)

    q_base = q_rot_ptr + pid_t * stride_qt + pid_hq * stride_qh
    q_lo = tl.load(q_base + offs_h).to(tl.float32)
    q_hi = tl.load(q_base + HALF_D + offs_h).to(tl.float32)

    pos_t = tl.load(q_pos_ptr + pid_t).to(tl.float32)
    u_t = tl.load(u_loc_ptr + pid_t).to(tl.float32)
    inv_f = tl.load(inv_freq_ptr + offs_h).to(tl.float32)

    if HAS_LIVE_KV:
        live_lse = tl.load(live_lse_ptr + pid_t * stride_live_lse_t + pid_hq * stride_live_lse_h).to(tl.float32)
        lo_base = live_o_ptr + (pid_t * H_Q + pid_hq) * D
        v_lo_run = tl.load(lo_base + offs_h).to(tl.float32)
        v_hi_run = tl.load(lo_base + HALF_D + offs_h).to(tl.float32)
        m_run = live_lse
        l_run = tl.full([], 1.0, dtype=tl.float32)
    else:
        m_run = tl.full([], -1.0e20, dtype=tl.float32)
        l_run = tl.full([], 0.0, dtype=tl.float32)
        v_lo_run = tl.zeros([HALF_D], dtype=tl.float32)
        v_hi_run = tl.zeros([HALF_D], dtype=tl.float32)

    # 1. Exact Sink evaluation (`tau_sink = 2048 + u_t`)
    if s_sink > 0:
        ang_s = (2048.0 + u_t - pos_t) * inv_f
        cs_s = tl.cos(ang_s)
        sn_s = tl.sin(ang_s)
        qs_lo = (q_lo * cs_s - q_hi * sn_s) * sm_scale
        qs_hi = (q_hi * cs_s + q_lo * sn_s) * sm_scale
        sk_base = sink_k_ptr + h_kv * s_sink * D
        sv_base = sink_v_ptr + h_kv * s_sink * D
        for s_i in range(s_sink):
            k_s_lo = tl.load(sk_base + s_i * D + offs_h).to(tl.float32)
            k_s_hi = tl.load(sk_base + s_i * D + HALF_D + offs_h).to(tl.float32)
            z_s = tl.sum(qs_lo * k_s_lo, axis=0) + tl.sum(qs_hi * k_s_hi, axis=0)
            v_s_lo = tl.load(sv_base + s_i * D + offs_h).to(tl.float32)
            v_s_hi = tl.load(sv_base + s_i * D + HALF_D + offs_h).to(tl.float32)
            m_new = tl.maximum(m_run, z_s)
            a_old = tl.exp(m_run - m_new)
            a_new = tl.exp(z_s - m_new)
            v_lo_run = a_old * v_lo_run + a_new * v_s_lo
            v_hi_run = a_old * v_hi_run + a_new * v_s_hi
            l_run = a_old * l_run + a_new
            m_run = m_new

    # 2. Stream across all `n_win` Ragged INT8 Sealed Pure-Weight Windows in ONE kernel!
    n_win = tl.load(num_win_ptr)
    extra_lag = tl.load(extra_lag_ptr)
    offs_m = tl.arange(0, BLOCK_M)

    for w_i in range(n_win):
        lag_raw = tl.load(win_lags_ptr + w_i) + extra_lag
        lag_w = tl.minimum(lag_raw, LAG_CAP)
        tau_w = lag_w.to(tl.float32) + u_t
        ang_w = (tau_w - pos_t) * inv_f
        cw = tl.cos(ang_w)
        sw = tl.sin(ang_w)

        col_idx_base = (w_i * H_KV + h_kv) * D
        ck_col_lo = tl.load(wk_col_s_ptr + col_idx_base + offs_h).to(tl.float32)
        ck_col_hi = tl.load(wk_col_s_ptr + col_idx_base + HALF_D + offs_h).to(tl.float32)

        # Associative SRAM pre-scaling: multiply `q_w` by `wk_col_scale` ONCE per window!
        qw_lo = (q_lo * cw - q_hi * sw) * ck_col_lo * sm_scale
        qw_hi = (q_hi * cw + q_lo * sw) * ck_col_hi * sm_scale

        off_pair_base = (w_i * H_KV + h_kv) * 2
        start_m = tl.load(win_offsets_ptr + off_pair_base)
        len_m = tl.load(win_offsets_ptr + off_pair_base + 1)

        if len_m > 0:
            m_w = tl.full([], -1.0e20, dtype=tl.float32)
            l_w = tl.full([], 0.0, dtype=tl.float32)
            vw_lo = tl.zeros([HALF_D], dtype=tl.float32)
            vw_hi = tl.zeros([HALF_D], dtype=tl.float32)

            for m_blk in range(0, len_m, BLOCK_M):
                cur_m = m_blk + offs_m
                mask_m = cur_m < len_m
                glob_m = (start_m + cur_m).to(tl.int64)

                rk_s = tl.load(wk_row_s_ptr + glob_m, mask=mask_m, other=0.0).to(tl.float32)
                b_m = tl.load(b_ell_ptr + glob_m, mask=mask_m, other=-1.0e20).to(tl.float32)

                row_ptrs = glob_m[:, None] * D
                k_i8_lo = tl.load(wk_int8_ptr + row_ptrs + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)
                k_i8_hi = tl.load(wk_int8_ptr + row_ptrs + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)

                dots = (
                    tl.sum(k_i8_lo * qw_lo[None, :], axis=1)
                    + tl.sum(k_i8_hi * qw_hi[None, :], axis=1)
                ) * rk_s + b_m
                dots = tl.where(mask_m, dots, -1.0e20)

                blk_max = tl.max(dots, axis=0)
                m_w_new = tl.maximum(m_w, blk_max)
                a_w_old = tl.exp(m_w - m_w_new)
                p_tile = tl.where(mask_m, tl.exp(dots - m_w_new), 0.0)

                rv_s = tl.load(wv_row_s_ptr + glob_m, mask=mask_m, other=0.0).to(tl.float32)
                pr_s = p_tile * rv_s

                v_i8_lo = tl.load(wv_int8_ptr + row_ptrs + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)
                v_i8_hi = tl.load(wv_int8_ptr + row_ptrs + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)

                vw_lo = a_w_old * vw_lo + tl.sum(v_i8_lo * pr_s[:, None], axis=0)
                vw_hi = a_w_old * vw_hi + tl.sum(v_i8_hi * pr_s[:, None], axis=0)
                l_w = a_w_old * l_w + tl.sum(p_tile, axis=0)
                m_w = m_w_new

            # Apply `wv_col_scale` ONCE per window after accumulating INT8 tiles!
            cv_col_lo = tl.load(wv_col_s_ptr + col_idx_base + offs_h).to(tl.float32)
            cv_col_hi = tl.load(wv_col_s_ptr + col_idx_base + HALF_D + offs_h).to(tl.float32)
            vw_lo = vw_lo * cv_col_lo
            vw_hi = vw_hi * cv_col_hi

            m_new = tl.maximum(m_run, m_w)
            a_old = tl.exp(m_run - m_new)
            a_win = tl.exp(m_w - m_new)
            v_lo_run = a_old * v_lo_run + a_win * vw_lo
            v_hi_run = a_old * v_hi_run + a_win * vw_hi
            l_run = a_old * l_run + a_win * l_w
            m_run = m_new

    denom = tl.maximum(l_run, 1.0e-20)
    out_lo = v_lo_run / denom
    out_hi = v_hi_run / denom
    lse_fin = m_run + tl.log(denom)

    out_base = out_mu_ptr + (pid_t * H_Q + pid_hq) * D
    tl.store(out_base + offs_h, out_lo.to(out_mu_ptr.dtype.element_ty))
    tl.store(out_base + HALF_D + offs_h, out_hi.to(out_mu_ptr.dtype.element_ty))
    tl.store(out_lse_ptr + pid_t * H_Q + pid_hq, lse_fin)


@triton.jit
def _ragged_windowed_splitk_part_kernel(
    q_rot_ptr,
    q_pos_ptr,
    u_loc_ptr,
    inv_freq_ptr,
    sink_k_ptr,
    sink_v_ptr,
    wk_int8_ptr,
    wv_int8_ptr,
    wk_row_s_ptr,
    wv_row_s_ptr,
    b_ell_ptr,
    wk_col_s_ptr,
    wv_col_s_ptr,
    win_offsets_ptr,
    win_lags_ptr,
    num_win_ptr,
    extra_lag_ptr,
    part_v_ptr,         # [N_tok, H_q, NUM_SPLITS, D] float32
    part_lse_ptr,       # [N_tok, H_q, NUM_SPLITS] float32
    n_tok: int,
    s_sink: int,
    sm_scale: float,
    stride_qt: int,
    stride_qh: int,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    HALF_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    LAG_STEP: tl.constexpr,
    LAG_CAP: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_hq = tl.program_id(1)
    pid_sp = tl.program_id(2)
    if pid_t >= n_tok:
        return

    h_kv = pid_hq // GQA
    D: tl.constexpr = HALF_D * 2
    offs_h = tl.arange(0, HALF_D)

    q_base = q_rot_ptr + pid_t * stride_qt + pid_hq * stride_qh
    q_lo = tl.load(q_base + offs_h).to(tl.float32)
    q_hi = tl.load(q_base + HALF_D + offs_h).to(tl.float32)
    pos_t = tl.load(q_pos_ptr + pid_t).to(tl.float32)
    u_t = tl.load(u_loc_ptr + pid_t).to(tl.float32)
    inv_f = tl.load(inv_freq_ptr + offs_h).to(tl.float32)

    m_run = tl.full([], -1.0e20, dtype=tl.float32)
    l_run = tl.full([], 0.0, dtype=tl.float32)
    v_lo_run = tl.zeros([HALF_D], dtype=tl.float32)
    v_hi_run = tl.zeros([HALF_D], dtype=tl.float32)

    if s_sink > 0 and pid_sp == 0:
        ang_s = (2048.0 + u_t - pos_t) * inv_f
        cs_s = tl.cos(ang_s)
        sn_s = tl.sin(ang_s)
        qs_lo = (q_lo * cs_s - q_hi * sn_s) * sm_scale
        qs_hi = (q_hi * cs_s + q_lo * sn_s) * sm_scale
        sk_base = sink_k_ptr + h_kv * s_sink * D
        sv_base = sink_v_ptr + h_kv * s_sink * D
        for s_i in range(s_sink):
            k_s_lo = tl.load(sk_base + s_i * D + offs_h).to(tl.float32)
            k_s_hi = tl.load(sk_base + s_i * D + HALF_D + offs_h).to(tl.float32)
            z_s = tl.sum(qs_lo * k_s_lo, axis=0) + tl.sum(qs_hi * k_s_hi, axis=0)
            v_s_lo = tl.load(sv_base + s_i * D + offs_h).to(tl.float32)
            v_s_hi = tl.load(sv_base + s_i * D + HALF_D + offs_h).to(tl.float32)
            m_new = tl.maximum(m_run, z_s)
            a_old = tl.exp(m_run - m_new)
            a_new = tl.exp(z_s - m_new)
            v_lo_run = a_old * v_lo_run + a_new * v_s_lo
            v_hi_run = a_old * v_hi_run + a_new * v_s_hi
            l_run = a_old * l_run + a_new
            m_run = m_new

    n_win = tl.load(num_win_ptr)
    extra_lag = tl.load(extra_lag_ptr)
    offs_m = tl.arange(0, BLOCK_M)

    for w_i in range(n_win):
        off_pair_base = (w_i * H_KV + h_kv) * 2
        start_m = tl.load(win_offsets_ptr + off_pair_base)
        len_m = tl.load(win_offsets_ptr + off_pair_base + 1)
        chunk_m = tl.cdiv(len_m, NUM_SPLITS)
        m0 = pid_sp * chunk_m
        m1 = tl.minimum(len_m, m0 + chunk_m)

        if m0 < m1:
            lag_raw = tl.load(win_lags_ptr + w_i) + extra_lag
            lag_w = tl.minimum(lag_raw, LAG_CAP)
            tau_w = lag_w.to(tl.float32) + u_t
            ang_w = (tau_w - pos_t) * inv_f
            cw = tl.cos(ang_w)
            sw = tl.sin(ang_w)

            col_idx_base = (w_i * H_KV + h_kv) * D
            ck_col_lo = tl.load(wk_col_s_ptr + col_idx_base + offs_h).to(tl.float32)
            ck_col_hi = tl.load(wk_col_s_ptr + col_idx_base + HALF_D + offs_h).to(tl.float32)
            qw_lo = (q_lo * cw - q_hi * sw) * ck_col_lo * sm_scale
            qw_hi = (q_hi * cw + q_lo * sw) * ck_col_hi * sm_scale

            m_w = tl.full([], -1.0e20, dtype=tl.float32)
            l_w = tl.full([], 0.0, dtype=tl.float32)
            vw_lo = tl.zeros([HALF_D], dtype=tl.float32)
            vw_hi = tl.zeros([HALF_D], dtype=tl.float32)

            for m_blk in range(m0, m1, BLOCK_M):
                cur_m = m_blk + offs_m
                mask_m = cur_m < m1
                glob_m = (start_m + cur_m).to(tl.int64)

                rk_s = tl.load(wk_row_s_ptr + glob_m, mask=mask_m, other=0.0).to(tl.float32)
                b_m = tl.load(b_ell_ptr + glob_m, mask=mask_m, other=-1.0e20).to(tl.float32)

                row_ptrs = glob_m[:, None] * D
                k_i8_lo = tl.load(wk_int8_ptr + row_ptrs + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)
                k_i8_hi = tl.load(wk_int8_ptr + row_ptrs + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)

                dots = (
                    tl.sum(k_i8_lo * qw_lo[None, :], axis=1)
                    + tl.sum(k_i8_hi * qw_hi[None, :], axis=1)
                ) * rk_s + b_m
                dots = tl.where(mask_m, dots, -1.0e20)

                blk_max = tl.max(dots, axis=0)
                m_w_new = tl.maximum(m_w, blk_max)
                a_w_old = tl.exp(m_w - m_w_new)
                p_tile = tl.where(mask_m, tl.exp(dots - m_w_new), 0.0)

                rv_s = tl.load(wv_row_s_ptr + glob_m, mask=mask_m, other=0.0).to(tl.float32)
                pr_s = p_tile * rv_s

                v_i8_lo = tl.load(wv_int8_ptr + row_ptrs + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)
                v_i8_hi = tl.load(wv_int8_ptr + row_ptrs + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)

                vw_lo = a_w_old * vw_lo + tl.sum(v_i8_lo * pr_s[:, None], axis=0)
                vw_hi = a_w_old * vw_hi + tl.sum(v_i8_hi * pr_s[:, None], axis=0)
                l_w = a_w_old * l_w + tl.sum(p_tile, axis=0)
                m_w = m_w_new

            cv_col_lo = tl.load(wv_col_s_ptr + col_idx_base + offs_h).to(tl.float32)
            cv_col_hi = tl.load(wv_col_s_ptr + col_idx_base + HALF_D + offs_h).to(tl.float32)
            vw_lo = vw_lo * cv_col_lo
            vw_hi = vw_hi * cv_col_hi

            m_new = tl.maximum(m_run, m_w)
            a_old = tl.exp(m_run - m_new)
            a_win = tl.exp(m_w - m_new)
            v_lo_run = a_old * v_lo_run + a_win * vw_lo
            v_hi_run = a_old * v_hi_run + a_win * vw_hi
            l_run = a_old * l_run + a_win * l_w
            m_run = m_new

    has_mass = l_run > 0.0
    inv_l = tl.where(has_mass, 1.0 / tl.maximum(l_run, 1.0e-20), 0.0)
    lse_sp = tl.where(has_mass, m_run + tl.log(tl.maximum(l_run, 1.0e-20)), -1.0e20)

    p_idx = (pid_t * H_Q + pid_hq) * NUM_SPLITS + pid_sp
    pv_base = part_v_ptr + p_idx * D
    tl.store(pv_base + offs_h, v_lo_run * inv_l)
    tl.store(pv_base + HALF_D + offs_h, v_hi_run * inv_l)
    tl.store(part_lse_ptr + p_idx, lse_sp)


@triton.jit
def _ragged_windowed_splitk_reduce_kernel(
    part_v_ptr,         # [N_tok, H_q, NUM_SPLITS, D] float32
    part_lse_ptr,       # [N_tok, H_q, NUM_SPLITS] float32
    live_o_ptr,
    live_lse_ptr,
    out_mu_ptr,
    out_lse_ptr,
    n_tok: int,
    stride_live_lse_t: int,
    stride_live_lse_h: int,
    H_Q: tl.constexpr,
    HALF_D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HAS_LIVE_KV: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_hq = tl.program_id(1)
    if pid_t >= n_tok:
        return

    D: tl.constexpr = HALF_D * 2
    offs_h = tl.arange(0, HALF_D)

    if HAS_LIVE_KV:
        live_lse = tl.load(live_lse_ptr + pid_t * stride_live_lse_t + pid_hq * stride_live_lse_h).to(tl.float32)
        lo_base = live_o_ptr + (pid_t * H_Q + pid_hq) * D
        v_lo_run = tl.load(lo_base + offs_h).to(tl.float32)
        v_hi_run = tl.load(lo_base + HALF_D + offs_h).to(tl.float32)
        m_run = live_lse
        l_run = tl.full([], 1.0, dtype=tl.float32)
    else:
        m_run = tl.full([], -1.0e20, dtype=tl.float32)
        l_run = tl.full([], 0.0, dtype=tl.float32)
        v_lo_run = tl.zeros([HALF_D], dtype=tl.float32)
        v_hi_run = tl.zeros([HALF_D], dtype=tl.float32)

    base_sp = (pid_t * H_Q + pid_hq) * NUM_SPLITS
    for sp_i in range(NUM_SPLITS):
        lse_s = tl.load(part_lse_ptr + base_sp + sp_i)
        if lse_s > -1.0e19:
            pv_base = part_v_ptr + (base_sp + sp_i) * D
            vs_lo = tl.load(pv_base + offs_h)
            vs_hi = tl.load(pv_base + HALF_D + offs_h)
            m_new = tl.maximum(m_run, lse_s)
            a_old = tl.exp(m_run - m_new)
            a_s = tl.exp(lse_s - m_new)
            v_lo_run = a_old * v_lo_run + a_s * vs_lo
            v_hi_run = a_old * v_hi_run + a_s * vs_hi
            l_run = a_old * l_run + a_s
            m_run = m_new

    denom = tl.maximum(l_run, 1.0e-20)
    out_lo = v_lo_run / denom
    out_hi = v_hi_run / denom
    lse_fin = m_run + tl.log(denom)

    out_base = out_mu_ptr + (pid_t * H_Q + pid_hq) * D
    tl.store(out_base + offs_h, out_lo.to(out_mu_ptr.dtype.element_ty))
    tl.store(out_base + HALF_D + offs_h, out_hi.to(out_mu_ptr.dtype.element_ty))
    tl.store(out_lse_ptr + pid_t * H_Q + pid_hq, lse_fin)


_SPLITK_SCRATCH_CACHE: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_splitk_scratch(dev: torch.device, h_q: int, d: int, max_tok: int = 8, max_splits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    key = (int(dev.index or 0), int(h_q), int(d))
    pair = _SPLITK_SCRATCH_CACHE.get(key)
    if pair is None:
        pv = torch.empty((max_tok * h_q * max_splits, d), device=dev, dtype=torch.float32)
        pl = torch.empty((max_tok * h_q * max_splits,), device=dev, dtype=torch.float32)
        pair = (pv, pl)
        _SPLITK_SCRATCH_CACHE[key] = pair
    return pair


def _rotate_delta_pytorch(
    q_rot: torch.Tensor,      # [N_tok, H_q, D]
    delta_pos: torch.Tensor,  # [N_tok]
    inv_freq: torch.Tensor,   # [D // 2]
) -> torch.Tensor:
    qf = q_rot.float()
    half = qf.shape[-1] // 2
    ang = torch.outer(delta_pos.float(), inv_freq.float())  # [N_tok, half]
    cs = ang.cos().unsqueeze(1)
    sn = ang.sin().unsqueeze(1)
    lo, hi = qf[..., :half], qf[..., half:]
    return torch.cat([lo * cs - hi * sn, hi * cs + lo * sn], dim=-1)


class CompiledWindowedWeightLayer(nn.Module):
    """CUDA-Graph-safe, zero-padding CSR INT8 Multi-Window Pure-Weight Field Layer.

    Supports:
      - O(1) incremental window sealing (`append_packed_window`) WITHOUT recapturing CUDA Graphs;
      - Single-launch fused Triton execution (`forward_fused`) with in-register relative RoPE rotation;
      - Direct single-kernel fusion with live FlashAttention `(live_o, live_lse)` for active rolling windows.
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        inv_freq: torch.Tensor,
        sink_k_post_rope: torch.Tensor | None = None,  # [H_kv, S_sink, D]
        sink_v: torch.Tensor | None = None,            # [H_kv, S_sink, D]
        *,
        max_windows: int = 32,
        max_total_neurons_per_layer: int = 32768,
        lag_step: int = 96,
        lag_cap: int = 384,
        use_true_window_spans: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.max_windows = int(max_windows)
        self.cap_m = int(max_total_neurons_per_layer)
        self.lag_step = int(lag_step)
        self.lag_cap = int(lag_cap)
        self.use_true_window_spans = bool(use_true_window_spans)
        self.win_span_lengths: list[int] = []

        dev = torch.device(device)
        self.register_buffer("inv_freq", inv_freq.detach().to(device=dev, dtype=torch.float32).contiguous())

        if sink_k_post_rope is not None and sink_v is not None and sink_k_post_rope.shape[1] > 0:
            self.s_sink = int(sink_k_post_rope.shape[1])
            self.register_buffer("sink_k", sink_k_post_rope.detach().to(device=dev, dtype=torch.bfloat16).contiguous())
            self.register_buffer("sink_v", sink_v.detach().to(device=dev, dtype=torch.bfloat16).contiguous())
        else:
            self.s_sink = 0
            self.register_buffer("sink_k", torch.empty((self.num_kv_heads, 0, self.head_dim), device=dev, dtype=torch.bfloat16))
            self.register_buffer("sink_v", torch.empty((self.num_kv_heads, 0, self.head_dim), device=dev, dtype=torch.bfloat16))

        self.register_buffer("wk_int8", torch.zeros((self.cap_m, self.head_dim), device=dev, dtype=torch.int8))
        self.register_buffer("wv_int8", torch.zeros((self.cap_m, self.head_dim), device=dev, dtype=torch.int8))
        self.register_buffer("wk_row_s", torch.zeros((self.cap_m,), device=dev, dtype=torch.float16))
        self.register_buffer("wv_row_s", torch.zeros((self.cap_m,), device=dev, dtype=torch.float16))
        self.register_buffer("b_ell", torch.zeros((self.cap_m,), device=dev, dtype=torch.float16))
        self.register_buffer("wk_col_s", torch.ones((self.max_windows, self.num_kv_heads, self.head_dim), device=dev, dtype=torch.float16))
        self.register_buffer("wv_col_s", torch.ones((self.max_windows, self.num_kv_heads, self.head_dim), device=dev, dtype=torch.float16))
        self.register_buffer("win_offsets", torch.zeros((self.max_windows, self.num_kv_heads, 2), device=dev, dtype=torch.int32))
        self.register_buffer("win_lags", torch.zeros((self.max_windows,), device=dev, dtype=torch.int32))
        self.register_buffer("num_win_gpu", torch.zeros((1,), device=dev, dtype=torch.int32))
        self.register_buffer("zero_lag_gpu", torch.zeros((1,), device=dev, dtype=torch.int32))
        self.register_buffer("step_lag_gpu", torch.tensor([self.lag_step], device=dev, dtype=torch.int32))
        self.register_buffer("dyn_live_lag_gpu", torch.zeros((1,), device=dev, dtype=torch.int32))

        self.num_windows: int = 0
        self.used_neurons: int = 0

    @classmethod
    def from_streaming_lsm_layer(
        cls,
        lsm_layer: StreamingLSMWeightLayer,
        inv_freq: torch.Tensor,
        *,
        max_windows: int = 32,
        lag_step: int = 96,
        lag_cap: int = 384,
    ) -> "CompiledWindowedWeightLayer":
        slices = lsm_layer.l2_blocks + lsm_layer.l1_slices
        tot_m = sum(int(sl.wk_int8.shape[0]) for sl in slices)
        dev = lsm_layer.sink_k.device if lsm_layer.sink_k is not None else slices[0].wk_int8.device
        cap = max(4096, tot_m + 2048)
        mod = cls(
            lsm_layer.num_q_heads,
            lsm_layer.num_kv_heads,
            lsm_layer.head_dim,
            inv_freq,
            lsm_layer.sink_k,
            lsm_layer.sink_v,
            max_windows=max(max_windows, len(slices) + 4),
            max_total_neurons_per_layer=cap,
            lag_step=lag_step,
            lag_cap=lag_cap,
            device=dev,
        )
        for sl in slices:
            mod.append_packed_window(sl)
        return mod

    @torch.no_grad()
    def append_packed_window(self, sl: PackedLayerWeightSlice) -> None:
        if self.num_windows >= self.max_windows:
            raise RuntimeError(f"Exceeded max_windows={self.max_windows}")
        m_add = int(sl.wk_int8.shape[0])
        if self.used_neurons + m_add > self.cap_m:
            raise RuntimeError(f"Exceeded pre-allocated neuron capacity {self.cap_m} (need {self.used_neurons + m_add})")

        w_i = self.num_windows
        base = self.used_neurons
        self.wk_int8[base : base + m_add].copy_(sl.wk_int8)
        self.wv_int8[base : base + m_add].copy_(sl.wv_int8)
        self.wk_row_s[base : base + m_add].copy_(sl.wk_scale.reshape(-1))
        self.wv_row_s[base : base + m_add].copy_(sl.wv_scale.reshape(-1))
        self.b_ell[base : base + m_add].copy_(sl.b_ell_fp16)
        self.wk_col_s[w_i].copy_(sl.wk_col_scale)
        self.wv_col_s[w_i].copy_(sl.wv_col_scale)

        offs = torch.zeros((self.num_kv_heads, 2), dtype=torch.int32, device=self.win_offsets.device)
        for h_i in range(self.num_kv_heads):
            st = base + int(sl.head_offsets[h_i])
            ln = int(sl.head_widths[h_i])
            offs[h_i, 0] = st
            offs[h_i, 1] = ln
        self.win_offsets[w_i].copy_(offs)

        self.used_neurons += m_add
        self.num_windows += 1
        self.win_span_lengths.append(max(1, int(sl.end_clock_pos - sl.start_clock_pos)))
        lags_host = []
        for idx_w in range(self.num_windows):
            if self.use_true_window_spans:
                cum_l = sum(self.win_span_lengths[idx_w + 1 :])
            else:
                cum_l = (self.num_windows - 1 - idx_w) * self.lag_step
            lags_host.append(min(cum_l, self.lag_cap))
        self.win_lags[: self.num_windows].copy_(torch.tensor(lags_host, dtype=torch.int32, device=self.win_lags.device))
        self.num_win_gpu.fill_(self.num_windows)

    def active_weight_bytes(self) -> int:
        sink_b = (self.sink_k.numel() + self.sink_v.numel()) * 2
        row_b = self.used_neurons * (self.head_dim * 2 + 6)
        col_b = self.num_windows * self.num_kv_heads * self.head_dim * 4
        meta_b = self.num_windows * self.num_kv_heads * 8
        return int(sink_b + row_b + col_b + meta_b)

    @torch.no_grad()
    def forward_fused(
        self,
        q_rot: torch.Tensor,                 # [N_tok, H_q, D]
        q_pos: torch.Tensor,                 # [N_tok] int64
        u_loc: torch.Tensor,                 # [N_tok] int32
        *,
        has_active_live_tail: bool = False,
        active_live_tail_tokens: int | None = None,
        live_o: torch.Tensor | None = None,  # [N_tok, H_q, D]
        live_lse: torch.Tensor | None = None,# [N_tok, H_q] or [H_q, N_tok] float32
        sm_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, h_q, d = [int(x) for x in q_rot.shape]
        scale = float(sm_scale if sm_scale is not None else (d ** -0.5))
        use_live = live_o is not None and live_lse is not None

        if _HAS_TRITON and q_rot.is_cuda:
            out_mu = torch.empty_like(q_rot)
            out_lse = torch.empty((n_tok, h_q), device=q_rot.device, dtype=torch.float32)
            if active_live_tail_tokens is not None and int(active_live_tail_tokens) > 0:
                self.dyn_live_lag_gpu.fill_(int(active_live_tail_tokens))
                lag_buf = self.dyn_live_lag_gpu
            else:
                lag_buf = self.step_lag_gpu if has_active_live_tail else self.zero_lag_gpu

            if use_live:
                assert live_o is not None and live_lse is not None
                lo_c = live_o.contiguous()
                if live_lse.shape == (n_tok, h_q):
                    st_t, st_h = int(live_lse.stride(0)), int(live_lse.stride(1))
                elif live_lse.shape == (h_q, n_tok):
                    st_t, st_h = int(live_lse.stride(1)), int(live_lse.stride(0))
                else:
                    raise ValueError(f"Unexpected live_lse shape {tuple(live_lse.shape)} for (n_tok={n_tok}, h_q={h_q})")
            else:
                lo_c = q_rot
                live_lse = out_lse
                st_t, st_h = 0, 0

            if n_tok <= 8:
                n_splits = 8 if n_tok <= 2 else 4
                pv_buf, pl_buf = _get_splitk_scratch(q_rot.device, h_q, d, max_tok=8, max_splits=8)
                _ragged_windowed_splitk_part_kernel[(n_tok, h_q, n_splits)](
                    q_rot,
                    q_pos,
                    u_loc,
                    self.inv_freq,
                    self.sink_k,
                    self.sink_v,
                    self.wk_int8,
                    self.wv_int8,
                    self.wk_row_s,
                    self.wv_row_s,
                    self.b_ell,
                    self.wk_col_s,
                    self.wv_col_s,
                    self.win_offsets,
                    self.win_lags,
                    self.num_win_gpu,
                    lag_buf,
                    pv_buf,
                    pl_buf,
                    n_tok,
                    self.s_sink,
                    scale,
                    int(q_rot.stride(0)),
                    int(q_rot.stride(1)),
                    H_Q=self.num_q_heads,
                    H_KV=self.num_kv_heads,
                    GQA=self.gqa,
                    HALF_D=self.head_dim // 2,
                    BLOCK_M=64,
                    LAG_STEP=self.lag_step,
                    LAG_CAP=self.lag_cap,
                    NUM_SPLITS=n_splits,
                    num_warps=4,
                )
                _ragged_windowed_splitk_reduce_kernel[(n_tok, h_q)](
                    pv_buf,
                    pl_buf,
                    lo_c,
                    live_lse,
                    out_mu,
                    out_lse,
                    n_tok,
                    st_t,
                    st_h,
                    H_Q=self.num_q_heads,
                    HALF_D=self.head_dim // 2,
                    NUM_SPLITS=n_splits,
                    HAS_LIVE_KV=use_live,
                    num_warps=2,
                )
                return out_mu, out_lse

            grid = (n_tok, h_q)
            _ragged_windowed_exp_field_fwd_kernel[grid](
                q_rot,
                q_pos,
                u_loc,
                self.inv_freq,
                self.sink_k,
                self.sink_v,
                self.wk_int8,
                self.wv_int8,
                self.wk_row_s,
                self.wv_row_s,
                self.b_ell,
                self.wk_col_s,
                self.wv_col_s,
                self.win_offsets,
                self.win_lags,
                self.num_win_gpu,
                lag_buf,
                lo_c,
                live_lse,
                out_mu,
                out_lse,
                n_tok,
                self.s_sink,
                scale,
                int(q_rot.stride(0)),
                int(q_rot.stride(1)),
                st_t,
                st_h,
                H_Q=self.num_q_heads,
                H_KV=self.num_kv_heads,
                GQA=self.gqa,
                HALF_D=self.head_dim // 2,
                BLOCK_M=64,
                LAG_STEP=self.lag_step,
                LAG_CAP=self.lag_cap,
                HAS_LIVE_KV=use_live,
                num_warps=4,
            )
            return out_mu, out_lse

        return self._forward_pytorch_ref(
            q_rot, q_pos, u_loc,
            has_active_live_tail=has_active_live_tail,
            active_live_tail_tokens=active_live_tail_tokens,
            live_o=live_o,
            live_lse=live_lse,
            sm_scale=scale,
        )

    @torch.no_grad()
    def _forward_pytorch_ref(
        self,
        q_rot: torch.Tensor,
        q_pos: torch.Tensor,
        u_loc: torch.Tensor,
        *,
        has_active_live_tail: bool = False,
        active_live_tail_tokens: int | None = None,
        live_o: torch.Tensor | None = None,
        live_lse: torch.Tensor | None = None,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_tok, h_q, d = [int(x) for x in q_rot.shape]
        dev = q_rot.device
        if live_o is not None and live_lse is not None:
            lse_2d = live_lse if live_lse.shape == (n_tok, h_q) else live_lse.transpose(0, 1)
            m_run = lse_2d.float().unsqueeze(-1)
            l_run = torch.ones_like(m_run)
            v_run = live_o.float().clone()
        else:
            m_run = torch.full((n_tok, h_q, 1), -1.0e20, device=dev, dtype=torch.float32)
            l_run = torch.zeros((n_tok, h_q, 1), device=dev, dtype=torch.float32)
            v_run = torch.zeros((n_tok, h_q, d), device=dev, dtype=torch.float32)

        def _merge(ell_p: torch.Tensor, mu_p: torch.Tensor) -> None:
            nonlocal m_run, l_run, v_run
            m_new = torch.maximum(m_run, ell_p)
            a_old = torch.exp(m_run - m_new)
            a_new = torch.exp(ell_p - m_new)
            v_run = a_old * v_run + a_new * mu_p
            l_run = a_old * l_run + a_new
            m_run = m_new

        if self.s_sink > 0:
            q_s = _rotate_delta_pytorch(q_rot, 2048.0 + u_loc.float() - q_pos.float(), self.inv_freq)
            q_sg = q_s.view(n_tok, self.num_kv_heads, self.gqa, d)
            z_s = torch.einsum("nhgd,hsd->nhgs", q_sg, self.sink_k.float()) * sm_scale
            ell_s = torch.logsumexp(z_s, dim=-1, keepdim=True).reshape(n_tok, h_q, 1)
            mu_s = torch.einsum("nhgs,hsd->nhgd", torch.softmax(z_s, dim=-1), self.sink_v.float()).reshape(n_tok, h_q, d)
            _merge(ell_s, mu_s)

        if active_live_tail_tokens is not None and int(active_live_tail_tokens) > 0:
            ex_lag = int(active_live_tail_tokens)
        else:
            ex_lag = self.lag_step if has_active_live_tail else 0
        for w_i in range(self.num_windows):
            base_w_lag = int(self.win_lags[w_i].item())
            lag_w = min(base_w_lag + ex_lag, self.lag_cap)
            q_w = _rotate_delta_pytorch(q_rot, float(lag_w) + u_loc.float() - q_pos.float(), self.inv_freq)
            ell_w = torch.full((n_tok, self.num_kv_heads, self.gqa, 1), -1.0e20, device=dev, dtype=torch.float32)
            mu_w = torch.zeros((n_tok, self.num_kv_heads, self.gqa, d), device=dev, dtype=torch.float32)
            q_wg = q_w.view(n_tok, self.num_kv_heads, self.gqa, d)
            for h_i in range(self.num_kv_heads):
                st = int(self.win_offsets[w_i, h_i, 0].item())
                ln = int(self.win_offsets[w_i, h_i, 1].item())
                if ln <= 0:
                    continue
                wk = (
                    self.wk_int8[st : st + ln].float()
                    * self.wk_row_s[st : st + ln].float().unsqueeze(-1)
                    * self.wk_col_s[w_i, h_i].float().unsqueeze(0)
                )
                wv = (
                    self.wv_int8[st : st + ln].float()
                    * self.wv_row_s[st : st + ln].float().unsqueeze(-1)
                    * self.wv_col_s[w_i, h_i].float().unsqueeze(0)
                )
                be = self.b_ell[st : st + ln].float()
                z = torch.einsum("ngd,md->ngm", q_wg[:, h_i], wk) * sm_scale + be.view(1, 1, ln)
                ell_w[:, h_i] = torch.logsumexp(z, dim=-1, keepdim=True)
                mu_w[:, h_i] = torch.einsum("ngm,md->ngd", torch.softmax(z, dim=-1), wv)
            _merge(ell_w.reshape(n_tok, h_q, 1), mu_w.reshape(n_tok, h_q, d))

        denom = l_run.clamp(min=1.0e-20)
        return (v_run / denom).to(q_rot.dtype), (m_run + torch.log(denom)).squeeze(-1)


# -----------------------------------------------------------------------------
# Zero-Sync Cross-Head Batched OMP + FISTA + Ridge + Adam Window Sealer (~10x faster!)
# -----------------------------------------------------------------------------

@torch.no_grad()
def _batched_nnls_fista_zero_sync(
    gram: torch.Tensor,  # [B, M, M]
    rhs: torch.Tensor,   # [B, M, 1]
    *,
    num_iters: int = 32,
    min_val: float = 1e-4,
) -> torch.Tensor:
    bsz, m_dim, _ = [int(x) for x in gram.shape]
    if m_dim == 0:
        return torch.empty((bsz, 0, 1), device=gram.device, dtype=torch.float32)

    v = torch.ones((bsz, m_dim, 1), device=gram.device, dtype=torch.float32)
    v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-8)
    for _ in range(4):
        gv = torch.bmm(gram, v)
        v = gv / gv.norm(dim=1, keepdim=True).clamp(min=1e-8)
    lip = torch.bmm(v.transpose(1, 2), torch.bmm(gram, v)).clamp(min=1e-6)  # [B, 1, 1]
    inv_lip = 1.0 / lip

    w = torch.ones((bsz, m_dim, 1), device=gram.device, dtype=torch.float32)
    y = w.clone()
    tau = 1.0
    for _ in range(int(num_iters)):
        grad = torch.bmm(gram, y) - rhs
        w_next = (y - inv_lip * grad).clamp(min=float(min_val))
        tau_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tau * tau))
        y = w_next + ((tau - 1.0) / tau_next) * (w_next - w)
        w = w_next
        tau = tau_next
    return w


def seal_window_layer_batched_omp_fast(
    k_win_post_rope: torch.Tensor,  # [H_kv, T, D]
    v_win: torch.Tensor,            # [H_kv, T, D]
    q_train: torch.Tensor,          # [H_kv, N_tr, D]
    q_val: torch.Tensor,            # [H_kv, N_vl, D]
    cos_neg_end: torch.Tensor,      # [D]
    sin_neg_end: torch.Tensor,      # [D]
    *,
    key_bias: torch.Tensor | None = None,
    rel_error_tol: float = 0.045,
    candidate_ratios: Sequence[float] = (0.12, 0.24, 0.42),
    polish_steps: int = 20,
    lr: float = 0.025,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[float]]:
    """Solves exact `omp_fast` + FISTA + Ridge + Adam across ALL `H_kv` heads in parallel with ZERO per-step GPU-CPU syncs!"""
    dev = k_win_post_rope.device
    h_kv, t_ctx, d = [int(x) for x in k_win_post_rope.shape]
    sc = 1.0 / math.sqrt(float(d))

    with torch.inference_mode(False):
        with torch.no_grad():
            kf = k_win_post_rope.detach().float().clone()
            vf = v_win.detach().float().clone()
            qtr = q_train.detach().float().clone()
            qvl = q_val.detach().float().clone()
            kb = key_bias.detach().float().clone() if key_bias is not None else None
            cos_neg_end = cos_neg_end.detach().float().clone()
            sin_neg_end = sin_neg_end.detach().float().clone()

            # 1. Batched teacher targets across all H_kv heads in 2 Tensor-Core `bmm` calls!
            sc_tr = torch.bmm(qtr, kf.transpose(1, 2)) * sc + (kb.unsqueeze(1) if kb is not None else 0.0)
            lse_tr = torch.logsumexp(sc_tr, dim=-1, keepdim=True)
            phi_all = torch.exp(sc_tr - lse_tr)
            y_tr_all = torch.bmm(phi_all, vf)
            v_var_all = vf.square().mean(dim=(1, 2), keepdim=True).clamp(min=1e-4)
            med_all = lse_tr.median(dim=1, keepdim=True).values

            sc_vl = torch.bmm(qvl, kf.transpose(1, 2)) * sc + (kb.unsqueeze(1) if kb is not None else 0.0)
            lse_vl = torch.logsumexp(sc_vl, dim=-1, keepdim=True)
            mu_vl = torch.bmm(torch.softmax(sc_vl, dim=-1), vf)
            eff_vl = torch.sigmoid(lse_vl - med_all) * mu_vl
            denom_vl = eff_vl.square().mean(dim=(1, 2)).clamp(min=1e-6)  # [H_kv]

            offsets = torch.tensor([-2.5, -1.0, 0.0, 1.0, 2.5], device=dev, dtype=torch.float32).view(1, 1, 5)
            fut_grid_all = med_all + offsets                              # [H_kv, 1, 5]
            alpha_tr_all = torch.sigmoid(lse_tr - fut_grid_all)           # [H_kv, N_tr, 5]

    best_k: list[torch.Tensor | None] = [None] * h_kv
    best_b: list[torch.Tensor | None] = [None] * h_kv
    best_v: list[torch.Tensor | None] = [None] * h_kv
    best_err = [1.0e9] * h_kv
    unfinished = list(range(h_kv))

    for r_cand in candidate_ratios:
        if not unfinished:
            break
        m_w = max(4, min(t_ctx, int(round(float(r_cand) * t_ctx))))
        act_t = torch.tensor(unfinished, device=dev, dtype=torch.long)
        b_act = len(unfinished)

        if m_w >= t_ctx:
            with torch.no_grad():
                k_canon_full = fold_inverse_rope_into_keys(kf.index_select(0, act_t), cos_neg_end, sin_neg_end)
                for ii, h_i in enumerate(unfinished):
                    best_k[h_i] = k_canon_full[ii].contiguous()
                    best_b[h_i] = torch.zeros((t_ctx,), device=dev, dtype=torch.float32)
                    best_v[h_i] = vf[h_i].clone().contiguous()
                    best_err[h_i] = 0.0
            break

        with torch.no_grad():
            phi_sub = phi_all.index_select(0, act_t)
            kf_sub = kf.index_select(0, act_t)
            vf_sub = vf.index_select(0, act_t)
            qtr_sub = qtr.index_select(0, act_t)
            qvl_sub = qvl.index_select(0, act_t)
            y_sub = y_tr_all.index_select(0, act_t)
            vvar_sub = v_var_all.index_select(0, act_t)
            fgrid_sub = fut_grid_all.index_select(0, act_t)
            atr_sub = alpha_tr_all.index_select(0, act_t)
            med_sub = med_all.index_select(0, act_t)
            eff_vl_sub = eff_vl.index_select(0, act_t)
            den_vl_sub = denom_vl.index_select(0, act_t)
            n_tr = int(qtr_sub.shape[1])

            # Batched Zero-Sync Block-OMP on GPU (`12` batched iterations instead of `8 * 16` CPU-synced loops!)
            step_k = max(1, (m_w + 11) // 12)
            chosen_mask = (kb.index_select(0, act_t) < -1.0e6).clone() if kb is not None else torch.zeros((b_act, t_ctx), device=dev, dtype=torch.bool)
            chosen_chunks: list[torch.Tensor] = []
            residual = torch.ones((b_act, n_tr, 1), device=dev, dtype=torch.float32)
            cur_len = 0

            while cur_len < m_w:
                need = min(step_k, m_w - cur_len)
                corr = torch.bmm(phi_sub.transpose(1, 2), residual).squeeze(-1)  # [B_act, T]
                corr = corr.masked_fill(chosen_mask, -1.0e30)
                new_idx = torch.topk(corr, k=need, dim=-1, largest=True).indices  # [B_act, need]
                chosen_mask.scatter_(1, new_idx, True)
                chosen_chunks.append(new_idx)
                cur_len += need

                all_chosen = torch.cat(chosen_chunks, dim=1)
                phi_c = torch.gather(phi_sub, 2, all_chosen.unsqueeze(1).expand(-1, n_tr, -1))
                eye_c = torch.eye(cur_len, device=dev, dtype=torch.float32).unsqueeze(0)
                gram_c = torch.bmm(phi_c.transpose(1, 2), phi_c) + 1e-5 * eye_c
                rhs_c = phi_c.sum(dim=1, keepdim=True).transpose(1, 2)
                w_c = _batched_nnls_fista_fista(gram_c, rhs_c, num_iters=28)
                residual = 1.0 - torch.bmm(phi_c, w_c)

            sel_idx = torch.cat(chosen_chunks, dim=1).sort(dim=-1).values  # [B_act, m_w]
            ck_init = torch.gather(kf_sub, 1, sel_idx.unsqueeze(-1).expand(-1, -1, d))
            phi_sel = torch.gather(phi_sub, 2, sel_idx.unsqueeze(1).expand(-1, n_tr, -1))
            eye_m = torch.eye(m_w, device=dev, dtype=torch.float32).unsqueeze(0)
            gram_w = torch.bmm(phi_sel.transpose(1, 2), phi_sel) + 1e-5 * eye_m
            rhs_w = phi_sel.sum(dim=1, keepdim=True).transpose(1, 2)
            w_star = _batched_nnls_fista_fista(gram_w, rhs_w, num_iters=48)
            b_init = torch.log(w_star.squeeze(-1).clamp(min=1e-4))

            x_des = F.softmax(torch.bmm(qtr_sub, ck_init.transpose(1, 2)) * sc + b_init.unsqueeze(1), dim=-1)
            gram_v = torch.bmm(x_des.transpose(1, 2), x_des) + 1e-3 * eye_m
            rhs_v = torch.bmm(x_des.transpose(1, 2), y_sub)
            cv_init = torch.linalg.solve(gram_v, rhs_v)

        # Batched Continuous Adam Polish across all active heads simultaneously!
        if int(polish_steps) > 0:
            with torch.inference_mode(False), torch.enable_grad():
                qtr_g = qtr_sub.detach().clone()
                fgrid_g = fgrid_sub.detach().clone()
                atr_g = atr_sub.detach().clone()
                y_g = y_sub.detach().clone()
                vvar_g = vvar_sub.detach().clone()
                ck_ref = ck_init.detach().clone()
                ck_p = nn.Parameter(ck_ref.clone())
                b_p = nn.Parameter(b_init.detach().clone())
                cv_p = nn.Parameter(cv_init.detach().clone())
                opt = torch.optim.Adam([ck_p, b_p, cv_p], lr=float(lr))
                for st_i in range(int(polish_steps)):
                    cur_lr = float(lr) * (1.0 - 0.75 * (st_i / float(max(1, int(polish_steps) - 1))))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    opt.zero_grad(set_to_none=True)
                    sh = torch.bmm(qtr_g, ck_p.transpose(1, 2)) * sc + b_p.unsqueeze(1)
                    lh = torch.logsumexp(sh, dim=-1, keepdim=True)
                    yh = torch.bmm(F.softmax(sh, dim=-1), cv_p)
                    ah = torch.sigmoid(lh - fgrid_g)
                    diff = ah.unsqueeze(-1) * yh.unsqueeze(2) - atr_g.unsqueeze(-1) * y_g.unsqueeze(2)
                    loss = (
                        diff.square().mean()
                        + (vvar_g.unsqueeze(-1) * (ah - atr_g).square()).mean()
                        + 0.005 * (ck_p - ck_ref).square().mean()
                    )
                    loss.backward()
                    opt.step()
                ck_fin, b_fin, cv_fin = ck_p.detach(), b_p.detach(), cv_p.detach()
        else:
            ck_fin, b_fin, cv_fin = ck_init, b_init, cv_init

        with torch.no_grad():
            sv_hat = torch.bmm(qvl_sub, ck_fin.transpose(1, 2)) * sc + b_fin.unsqueeze(1)
            lv_hat = torch.logsumexp(sv_hat, dim=-1, keepdim=True)
            mv_hat = torch.bmm(F.softmax(sv_hat, dim=-1), cv_fin)
            ev_hat = torch.sigmoid(lv_hat - med_sub) * mv_hat
            rel_errs = ((ev_hat - eff_vl_sub).square().mean(dim=(1, 2)) / den_vl_sub).cpu().tolist()
            ck_canon = fold_inverse_rope_into_keys(ck_fin, cos_neg_end, sin_neg_end)

            still_unfinished = []
            for ii, h_i in enumerate(unfinished):
                err_val = float(rel_errs[ii])
                if err_val < best_err[h_i]:
                    best_err[h_i] = err_val
                    best_k[h_i] = ck_canon[ii].contiguous()
                    best_b[h_i] = b_fin[ii].contiguous()
                    best_v[h_i] = cv_fin[ii].contiguous()
                if best_err[h_i] > float(rel_error_tol):
                    still_unfinished.append(h_i)
            unfinished = still_unfinished

    return (
        [x for x in best_k if x is not None],
        [x for x in best_b if x is not None],
        [x for x in best_v if x is not None],
        best_err,
    )


def _batched_nnls_fista_fista(gram: torch.Tensor, rhs: torch.Tensor, *, num_iters: int) -> torch.Tensor:
    return _batched_nnls_fista_zero_sync(gram, rhs, num_iters=num_iters, min_val=1e-4)


# =============================================================================
# Multi-Slot Tensor-Core Windowed Pure-Weight Pool for Native HayateLLM Engine
# (Zero SVD, Zero Per-Token KV Directory, 4-Request Cohort BF16 Tensor-Core MMA)
# =============================================================================

from dataclasses import dataclass


@dataclass
class WindowedExpFieldReceipt:
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    logical_tokens: int
    window_size: int
    per_layer_sink_k: list[torch.Tensor]                # L x [H_kv, S_sink, D] bf16
    per_layer_sink_v: list[torch.Tensor]                # L x [H_kv, S_sink, D] bf16
    per_layer_slices: list[list[PackedLayerWeightSlice]]  # L x W pure-weight blocks

    def total_weight_bytes(self) -> int:
        tot = 0
        for sk, sv, sls in zip(self.per_layer_sink_k, self.per_layer_sink_v, self.per_layer_slices):
            tot += (sk.numel() + sv.numel()) * 2
            for s in sls:
                tot += s.weight_bytes()
        return int(tot)


@triton.jit
def _pack_same_slot_cohorts_kernel(
    sl_ptr,             # [N_TOK] int64/int32
    c_slot_ptr,         # [N_TOK] int32
    c_reqs_ptr,         # [N_TOK * R_PACK] int32
    n_tok: int,
    R_PACK: tl.constexpr,
):
    for i in range(0, n_tok):
        si = tl.load(sl_ptr + i).to(tl.int32)
        if si <= 0:
            tl.store(c_slot_ptr + i, 0)
        else:
            prev_cnt = 0
            for j in range(0, i):
                sj = tl.load(sl_ptr + j).to(tl.int32)
                if sj == si:
                    prev_cnt += 1
            if (prev_cnt % R_PACK) != 0:
                tl.store(c_slot_ptr + i, 0)
            else:
                tl.store(c_slot_ptr + i, si)
                for r_init in range(R_PACK):
                    tl.store(c_reqs_ptr + i * R_PACK + r_init, -1)
                found = 0
                for k in range(i, n_tok):
                    sk = tl.load(sl_ptr + k).to(tl.int32)
                    if sk == si and found < R_PACK:
                        tl.store(c_reqs_ptr + i * R_PACK + found, k)
                        found += 1


@triton.jit
def _multislot_tc_splitk_part_kernel(
    q_rot_ptr,          # [N_tok, H_q, D] bf16/fp16
    pos_ptr,            # [N_tok] int32 (0-based token position in short sequence, or context_lens - 1)
    pos_is_ctx_len: tl.constexpr,
    c_slot_ptr,         # [N_cohorts] int32
    c_reqs_ptr,         # [N_cohorts, R_PACK] int32
    inv_freq_ptr,       # [HALF_D] fp32
    sink_k_ptr,         # [S_max, H_kv, MAX_SINK, D] bf16
    sink_v_ptr,         # [S_max, H_kv, MAX_SINK, D] bf16
    slot_sink_len_ptr,  # [S_max] int32
    wk_int8_ptr,        # [S_max, H_kv, M_CAP, D] int8
    wv_int8_ptr,        # [S_max, H_kv, M_CAP, D] int8
    wk_row_s_ptr,       # [S_max, H_kv, M_CAP] fp16
    wv_row_s_ptr,       # [S_max, H_kv, M_CAP] fp16
    b_ell_ptr,          # [S_max, H_kv, M_CAP] fp16
    wk_col_s_ptr,       # [S_max, MAX_W, H_kv, D] fp16
    wv_col_s_ptr,       # [S_max, MAX_W, H_kv, D] fp16
    win_offsets_ptr,    # [S_max, MAX_W, H_kv, 2] int32
    win_lags_ptr,       # [S_max, MAX_W] int32
    slot_num_win_ptr,   # [S_max] int32
    part_v_ptr,         # [N_tok, H_q, NUM_SPLITS, D] fp32
    part_lse_ptr,       # [N_tok, H_q, NUM_SPLITS] fp32
    sm_scale: float,
    stride_qt: int,
    stride_qh: int,
    H_Q: tl.constexpr,
    H_KV: tl.constexpr,
    GQA: tl.constexpr,
    R_PACK: tl.constexpr,
    HALF_D: tl.constexpr,
    M_CAP: tl.constexpr,
    MAX_W: tl.constexpr,
    MAX_SINK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    LAG_CAP: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_hkv = tl.program_id(1)
    pid_sp = tl.program_id(2)

    slot_id = tl.load(c_slot_ptr + pid_c)
    if slot_id <= 0:
        return

    s_idx = (slot_id - 1).to(tl.int64)
    D: tl.constexpr = HALF_D * 2
    offs_r = tl.arange(0, 16)
    offs_h = tl.arange(0, HALF_D)
    offs_m = tl.arange(0, BLOCK_M)

    r_pack_i = offs_r // GQA
    g_in_hkv = offs_r % GQA
    in_pack = r_pack_i < R_PACK
    req_idx = tl.load(c_reqs_ptr + pid_c * R_PACK + r_pack_i, mask=in_pack, other=-1)
    valid_r = req_idx >= 0
    safe_req = tl.maximum(req_idx, 0).to(tl.int64)
    hq_idx = pid_hkv * GQA + g_in_hkv

    q_ptrs = q_rot_ptr + safe_req[:, None] * stride_qt + hq_idx[:, None] * stride_qh
    q_lo = tl.load(q_ptrs + offs_h[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)
    q_hi = tl.load(q_ptrs + HALF_D + offs_h[None, :], mask=valid_r[:, None], other=0.0).to(tl.float32)

    raw_p = tl.load(pos_ptr + safe_req, mask=valid_r, other=0).to(tl.float32)
    pos_r = tl.maximum(raw_p - 1.0, 0.0) if pos_is_ctx_len else tl.maximum(raw_p, 0.0)
    u_r = tl.minimum(pos_r, 64.0)
    inv_f = tl.load(inv_freq_ptr + offs_h).to(tl.float32)

    m_run = tl.full([16], -1.0e20, dtype=tl.float32)
    l_run = tl.zeros([16], dtype=tl.float32)
    v_lo_run = tl.zeros([16, HALF_D], dtype=tl.float32)
    v_hi_run = tl.zeros([16, HALF_D], dtype=tl.float32)

    if pid_sp == 0:
        s_len = tl.load(slot_sink_len_ptr + s_idx)
        if s_len > 0:
            ang_s = (2048.0 + u_r[:, None] - pos_r[:, None]) * inv_f[None, :]
            cs_s = tl.cos(ang_s)
            sn_s = tl.sin(ang_s)
            qs_lo = (q_lo * cs_s - q_hi * sn_s) * sm_scale
            qs_hi = (q_hi * cs_s + q_lo * sn_s) * sm_scale
            sk_base = sink_k_ptr + ((s_idx * H_KV + pid_hkv) * MAX_SINK) * D
            sv_base = sink_v_ptr + ((s_idx * H_KV + pid_hkv) * MAX_SINK) * D
            for s_i in range(s_len):
                ks_lo = tl.load(sk_base + s_i * D + offs_h).to(tl.float32)
                ks_hi = tl.load(sk_base + s_i * D + HALF_D + offs_h).to(tl.float32)
                z_s = tl.sum(qs_lo * ks_lo[None, :], axis=1) + tl.sum(qs_hi * ks_hi[None, :], axis=1)
                vs_lo = tl.load(sv_base + s_i * D + offs_h).to(tl.float32)
                vs_hi = tl.load(sv_base + s_i * D + HALF_D + offs_h).to(tl.float32)
                m_new = tl.maximum(m_run, z_s)
                a_old = tl.exp(m_run - m_new)
                a_new = tl.exp(z_s - m_new)
                v_lo_run = a_old[:, None] * v_lo_run + a_new[:, None] * vs_lo[None, :]
                v_hi_run = a_old[:, None] * v_hi_run + a_new[:, None] * vs_hi[None, :]
                l_run = a_old * l_run + a_new
                m_run = m_new

    n_win = tl.load(slot_num_win_ptr + s_idx)
    head_row_base = (s_idx * H_KV + pid_hkv) * M_CAP

    for w_i in range(n_win):
        off_base = ((s_idx * MAX_W + w_i) * H_KV + pid_hkv) * 2
        start_m = tl.load(win_offsets_ptr + off_base)
        len_m = tl.load(win_offsets_ptr + off_base + 1)
        chunk_m = tl.cdiv(len_m, NUM_SPLITS)
        m0 = pid_sp * chunk_m
        m1 = tl.minimum(len_m, m0 + chunk_m)

        if m0 < m1:
            lag_w = tl.minimum(tl.load(win_lags_ptr + s_idx * MAX_W + w_i), LAG_CAP).to(tl.float32)
            ang_w = (lag_w + u_r[:, None] - pos_r[:, None]) * inv_f[None, :]
            cw = tl.cos(ang_w)
            sw = tl.sin(ang_w)

            col_base = ((s_idx * MAX_W + w_i) * H_KV + pid_hkv) * D
            ck_lo = tl.load(wk_col_s_ptr + col_base + offs_h).to(tl.float32)
            ck_hi = tl.load(wk_col_s_ptr + col_base + HALF_D + offs_h).to(tl.float32)
            qw_lo = ((q_lo * cw - q_hi * sw) * (ck_lo[None, :] * sm_scale)).to(tl.bfloat16)
            qw_hi = ((q_hi * cw + q_lo * sw) * (ck_hi[None, :] * sm_scale)).to(tl.bfloat16)

            m_w = tl.full([16], -1.0e20, dtype=tl.float32)
            l_w = tl.zeros([16], dtype=tl.float32)
            vw_lo = tl.zeros([16, HALF_D], dtype=tl.float32)
            vw_hi = tl.zeros([16, HALF_D], dtype=tl.float32)

            for m_blk in range(m0, m1, BLOCK_M):
                cur_m = m_blk + offs_m
                mask_m = cur_m < m1
                glob_m = head_row_base + (start_m + cur_m).to(tl.int64)

                rk_s = tl.load(wk_row_s_ptr + glob_m, mask=mask_m, other=0.0).to(tl.float32)
                b_m = tl.load(b_ell_ptr + glob_m, mask=mask_m, other=-1.0e20).to(tl.float32)

                row_d_base = glob_m[:, None] * D
                k_lo = tl.load(wk_int8_ptr + row_d_base + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.bfloat16)
                k_hi = tl.load(wk_int8_ptr + row_d_base + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.bfloat16)

                dots = (tl.dot(qw_lo, tl.trans(k_lo)) + tl.dot(qw_hi, tl.trans(k_hi))) * rk_s[None, :] + b_m[None, :]
                dots = tl.where(mask_m[None, :], dots, -1.0e20)

                blk_max = tl.max(dots, axis=1)
                m_w_new = tl.maximum(m_w, blk_max)
                a_w_old = tl.exp(m_w - m_w_new)
                p_tile = tl.where(mask_m[None, :], tl.exp(dots - m_w_new[:, None]), 0.0)

                rv_s = tl.load(wv_row_s_ptr + glob_m, mask=mask_m, other=0.0).to(tl.float32)
                pr_bf16 = (p_tile * rv_s[None, :]).to(tl.bfloat16)

                v_lo = tl.load(wv_int8_ptr + row_d_base + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.bfloat16)
                v_hi = tl.load(wv_int8_ptr + row_d_base + HALF_D + offs_h[None, :], mask=mask_m[:, None], other=0).to(tl.bfloat16)

                vw_lo = a_w_old[:, None] * vw_lo + tl.dot(pr_bf16, v_lo)
                vw_hi = a_w_old[:, None] * vw_hi + tl.dot(pr_bf16, v_hi)
                l_w = a_w_old * l_w + tl.sum(p_tile, axis=1)
                m_w = m_w_new

            cv_lo = tl.load(wv_col_s_ptr + col_base + offs_h).to(tl.float32)
            cv_hi = tl.load(wv_col_s_ptr + col_base + HALF_D + offs_h).to(tl.float32)
            vw_lo = vw_lo * cv_lo[None, :]
            vw_hi = vw_hi * cv_hi[None, :]

            m_new = tl.maximum(m_run, m_w)
            a_old = tl.exp(m_run - m_new)
            a_win = tl.exp(m_w - m_new)
            v_lo_run = a_old[:, None] * v_lo_run + a_win[:, None] * vw_lo
            v_hi_run = a_old[:, None] * v_hi_run + a_win[:, None] * vw_hi
            l_run = a_old * l_run + a_win * l_w
            m_run = m_new

    has_m = l_run > 0.0
    inv_l = tl.where(has_m, 1.0 / tl.maximum(l_run, 1.0e-20), 0.0)
    lse_sp = tl.where(has_m, m_run + tl.log(tl.maximum(l_run, 1.0e-20)), -1.0e20)

    dst_p = (safe_req * H_Q + hq_idx) * NUM_SPLITS + pid_sp
    tl.store(part_lse_ptr + dst_p, lse_sp, mask=valid_r)
    tl.store(part_v_ptr + dst_p[:, None] * D + offs_h[None, :], v_lo_run * inv_l[:, None], mask=valid_r[:, None])
    tl.store(part_v_ptr + dst_p[:, None] * D + HALF_D + offs_h[None, :], v_hi_run * inv_l[:, None], mask=valid_r[:, None])


@triton.jit
def _multislot_tc_reduce_merge_kernel(
    slot_ids_ptr,       # [N_tok] int64/int32
    part_v_ptr,         # [N_tok, H_q, NUM_SPLITS, D] fp32
    part_lse_ptr,       # [N_tok, H_q, NUM_SPLITS] fp32
    live_o_ptr,         # [N_tok, H_q, D] contiguous
    live_lse_ptr,       # [N_tok, H_q] or [H_q, N_tok] fp32
    out_o_ptr,          # [N_tok, H_q, D] contiguous
    n_tok: int,
    stride_live_lse_t: int,
    stride_live_lse_h: int,
    H_Q: tl.constexpr,
    HALF_D: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_hq = tl.program_id(1)
    if pid_t >= n_tok:
        return

    D: tl.constexpr = HALF_D * 2
    offs_h = tl.arange(0, HALF_D)
    io_base = (pid_t * H_Q + pid_hq) * D

    sl_val = tl.load(slot_ids_ptr + pid_t).to(tl.int32)
    lo_val = tl.load(live_o_ptr + io_base + offs_h)
    hi_val = tl.load(live_o_ptr + io_base + HALF_D + offs_h)
    if sl_val <= 0:
        tl.store(out_o_ptr + io_base + offs_h, lo_val)
        tl.store(out_o_ptr + io_base + HALF_D + offs_h, hi_val)
        return

    m_run = tl.load(live_lse_ptr + pid_t * stride_live_lse_t + pid_hq * stride_live_lse_h).to(tl.float32)
    l_run = tl.full([], 1.0, dtype=tl.float32)
    v_lo_run = lo_val.to(tl.float32)
    v_hi_run = hi_val.to(tl.float32)

    base_sp = (pid_t * H_Q + pid_hq) * NUM_SPLITS
    for sp_i in range(NUM_SPLITS):
        lse_s = tl.load(part_lse_ptr + base_sp + sp_i)
        if lse_s > -1.0e19:
            pv_b = part_v_ptr + (base_sp + sp_i) * D
            vs_lo = tl.load(pv_b + offs_h)
            vs_hi = tl.load(pv_b + HALF_D + offs_h)
            m_new = tl.maximum(m_run, lse_s)
            a_old = tl.exp(m_run - m_new)
            a_s = tl.exp(lse_s - m_new)
            v_lo_run = a_old * v_lo_run + a_s * vs_lo
            v_hi_run = a_old * v_hi_run + a_s * vs_hi
            l_run = a_old * l_run + a_s
            m_run = m_new

    denom = tl.maximum(l_run, 1.0e-20)
    tl.store(out_o_ptr + io_base + offs_h, (v_lo_run / denom).to(out_o_ptr.dtype.element_ty))
    tl.store(out_o_ptr + io_base + HALF_D + offs_h, (v_hi_run / denom).to(out_o_ptr.dtype.element_ty))


@triton.jit
def _record_prefill_q_sketch_kernel(
    q_ptr,              # [N_tok, H_Q_D] pre-RoPE Q after q_norm
    slot_ptr,           # [N_tok] int32/int64 physical slot = block_id * BLOCK_SIZE + blk_off
    sketch_ptr,         # [max_sketch_rows, H_Q_D] fp16 contiguous
    n_tok: int,
    max_sketch_rows: int,
    stride_qt: int,
    H_Q_D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SAMPLES_PER_BLK: tl.constexpr,
    STRIDE_TOK: tl.constexpr,
    BLOCK_HD: tl.constexpr,
):
    tid = tl.program_id(0)
    if tid >= n_tok:
        return
    slot = tl.load(slot_ptr + tid).to(tl.int64)
    if slot < 0:
        return
    blk_off = slot % BLOCK_SIZE
    if (blk_off % STRIDE_TOK) != 0:
        return
    sample_idx = blk_off // STRIDE_TOK
    if sample_idx >= SAMPLES_PER_BLK:
        return
    dst_row = (slot // BLOCK_SIZE) * SAMPLES_PER_BLK + sample_idx
    if dst_row >= max_sketch_rows:
        return
    q_row = q_ptr + tid * stride_qt
    s_row = sketch_ptr + dst_row * H_Q_D
    for off in range(0, H_Q_D, BLOCK_HD):
        cols = off + tl.arange(0, BLOCK_HD)
        m = cols < H_Q_D
        v = tl.load(q_row + cols, mask=m, other=0.0).to(tl.float16)
        tl.store(s_row + cols, v, mask=m)


class MultiSlotWindowedExpFieldPool(nn.Module):
    """Native HayateLLM Multi-Slot Pure-Weight Windowed Pool (Zero SVD, Zero Token Directory).

    Plugs directly into `Attention.latent_weight_pool` (`merge_decode_cudagraph_safe` & `merge_prefill_varlen`).
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        inv_freq: torch.Tensor,
        *,
        max_slots: int,
        max_windows_per_slot: int = 8,
        max_neurons_per_slot_head: int = 4096,
        max_sink_tokens: int = 12,
        lag_cap: int = 32768,
        is_first_layer: bool = False,
        shared_step_cache: dict | None = None,
        shared_scratch_holder: dict | None = None,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa = self.num_q_heads // self.num_kv_heads
        self.r_pack = max(1, 16 // self.gqa)
        self.head_dim = int(head_dim)
        self.max_slots = int(max_slots)
        self.max_windows = int(max_windows_per_slot)
        self.cap_m = int(max_neurons_per_slot_head)
        self.max_sink = int(max_sink_tokens)
        self.lag_cap = int(lag_cap)
        self.is_first_layer = bool(is_first_layer)
        self._shared_step_cache = shared_step_cache
        self._scratch_holder = shared_scratch_holder if shared_scratch_holder is not None else {"eager": {}, "graph": {}}
        self.has_any_active_slot: bool = False
        self._paged_q_sketch: torch.Tensor | None = None
        self._q_sketch_block_size: int = 256

        dev = torch.device(device)
        self.register_buffer("inv_freq", inv_freq.detach().to(device=dev, dtype=torch.float32).contiguous())
        self.register_buffer("sink_k", torch.zeros((self.max_slots, self.num_kv_heads, self.max_sink, self.head_dim), device=dev, dtype=torch.bfloat16))
        self.register_buffer("sink_v", torch.zeros((self.max_slots, self.num_kv_heads, self.max_sink, self.head_dim), device=dev, dtype=torch.bfloat16))
        self.register_buffer("slot_sink_len", torch.zeros((self.max_slots,), device=dev, dtype=torch.int32))

        self.register_buffer("wk_int8", torch.zeros((self.max_slots, self.num_kv_heads, self.cap_m, self.head_dim), device=dev, dtype=torch.int8))
        self.register_buffer("wv_int8", torch.zeros((self.max_slots, self.num_kv_heads, self.cap_m, self.head_dim), device=dev, dtype=torch.int8))
        self.register_buffer("wk_row_s", torch.zeros((self.max_slots, self.num_kv_heads, self.cap_m), device=dev, dtype=torch.float16))
        self.register_buffer("wv_row_s", torch.zeros((self.max_slots, self.num_kv_heads, self.cap_m), device=dev, dtype=torch.float16))
        self.register_buffer("b_ell", torch.zeros((self.max_slots, self.num_kv_heads, self.cap_m), device=dev, dtype=torch.float16))
        self.register_buffer("wk_col_s", torch.ones((self.max_slots, self.max_windows, self.num_kv_heads, self.head_dim), device=dev, dtype=torch.float16))
        self.register_buffer("wv_col_s", torch.ones((self.max_slots, self.max_windows, self.num_kv_heads, self.head_dim), device=dev, dtype=torch.float16))
        self.register_buffer("win_offsets", torch.zeros((self.max_slots, self.max_windows, self.num_kv_heads, 2), device=dev, dtype=torch.int32))
        self.register_buffer("win_lags", torch.zeros((self.max_slots, self.max_windows), device=dev, dtype=torch.int32))
        self.register_buffer("slot_num_win", torch.zeros((self.max_slots,), device=dev, dtype=torch.int32))

    def bind_paged_q_sketch(self, paged_q_sketch: torch.Tensor, block_size: int = 256) -> None:
        """Bind `[num_blocks, samples_per_block, H_q, D]` FP16 buffer for zero-overhead prefill True-Q piggybacking."""
        self._paged_q_sketch = paged_q_sketch
        self._q_sketch_block_size = int(block_size)

    @torch.no_grad()
    def record_prefill_pre_rope_q(self, q_pre_rope: torch.Tensor) -> None:
        """Zero-sync piggyback capture of pre-RoPE `Q` vectors (post-`q_norm`, pre-`rotary_emb`) during L1 Prefill."""
        sketch = self._paged_q_sketch
        if sketch is None:
            return
        from tinyvllm.utils.context import get_context

        ctx = get_context()
        if not ctx.is_prefill or ctx.slot_mapping is None or ctx.latent_dir_has_active:
            return
        n_tok = int(q_pre_rope.shape[0])
        if n_tok <= 0:
            return
        hq_d = self.num_q_heads * self.head_dim
        q_2d = q_pre_rope.view(n_tok, hq_d)
        nb, spb = int(sketch.shape[0]), int(sketch.shape[1])
        bs = max(1, int(self._q_sketch_block_size))
        stride_tok = max(1, bs // spb)
        max_rows = nb * spb
        flat_sketch = sketch.view(max_rows, hq_d)

        if _HAS_TRITON and q_2d.is_cuda:
            _record_prefill_q_sketch_kernel[(n_tok,)](
                q_2d,
                ctx.slot_mapping,
                flat_sketch,
                n_tok,
                max_rows,
                int(q_2d.stride(0)),
                H_Q_D=hq_d,
                BLOCK_SIZE=bs,
                SAMPLES_PER_BLK=spb,
                STRIDE_TOK=stride_tok,
                BLOCK_HD=min(512, max(64, 1 << (hq_d - 1).bit_length())),
                num_warps=2,
            )
            return

        slots = ctx.slot_mapping[:n_tok].to(dtype=torch.long, device=q_2d.device)
        blk_off = torch.remainder(slots, bs)
        s_idx = torch.div(blk_off, stride_tok, rounding_mode="floor")
        valid = (slots >= 0) & (torch.remainder(blk_off, stride_tok) == 0) & (s_idx < spb)
        if bool(valid.any()):
            dst = torch.div(slots[valid], bs, rounding_mode="floor") * spb + s_idx[valid]
            in_b = dst < max_rows
            if bool(in_b.any()):
                flat_sketch.index_copy_(0, dst[in_b], q_2d[valid][in_b].to(dtype=flat_sketch.dtype))

    @torch.no_grad()
    def load_slot(
        self,
        slot_id: int,
        sink_k_l: torch.Tensor,
        sink_v_l: torch.Tensor,
        slices_l: Sequence[PackedLayerWeightSlice],
    ) -> None:
        s_idx = int(slot_id) - 1
        if s_idx < 0 or s_idx >= self.max_slots:
            raise ValueError(f"slot_id={slot_id} out of range [1, {self.max_slots}]")
        if len(slices_l) > self.max_windows:
            raise ValueError(f"len(slices_l)={len(slices_l)} exceeds max_windows={self.max_windows}")

        s_len = min(int(sink_k_l.shape[1]), self.max_sink)
        if s_len > 0:
            self.sink_k[s_idx, :, :s_len, :].copy_(sink_k_l[:, :s_len, :].to(dtype=torch.bfloat16))
            self.sink_v[s_idx, :, :s_len, :].copy_(sink_v_l[:, :s_len, :].to(dtype=torch.bfloat16))
        self.slot_sink_len[s_idx] = s_len

        used_per_h = [0] * self.num_kv_heads
        span_lens = [max(1, int(sl.end_clock_pos - sl.start_clock_pos)) for sl in slices_l]
        offs_host = torch.zeros((self.max_windows, self.num_kv_heads, 2), dtype=torch.int32)
        lags_host = torch.zeros((self.max_windows,), dtype=torch.int32)

        for w_i, sl in enumerate(slices_l):
            self.wk_col_s[s_idx, w_i].copy_(sl.wk_col_scale)
            self.wv_col_s[s_idx, w_i].copy_(sl.wv_col_scale)
            lags_host[w_i] = min(sum(span_lens[w_i + 1 :]), self.lag_cap)
            for h_i in range(self.num_kv_heads):
                h0, h1 = int(sl.head_offsets[h_i]), int(sl.head_offsets[h_i + 1])
                ln = h1 - h0
                st = used_per_h[h_i]
                if st + ln > self.cap_m:
                    raise RuntimeError(f"Slot {slot_id} head {h_i} exceeded neuron cap {self.cap_m} (need {st + ln})")
                if ln > 0:
                    self.wk_int8[s_idx, h_i, st : st + ln].copy_(sl.wk_int8[h0:h1])
                    self.wv_int8[s_idx, h_i, st : st + ln].copy_(sl.wv_int8[h0:h1])
                    self.wk_row_s[s_idx, h_i, st : st + ln].copy_(sl.wk_scale[h0:h1].reshape(-1))
                    self.wv_row_s[s_idx, h_i, st : st + ln].copy_(sl.wv_scale[h0:h1].reshape(-1))
                    self.b_ell[s_idx, h_i, st : st + ln].copy_(sl.b_ell_fp16[h0:h1])
                offs_host[w_i, h_i, 0] = st
                offs_host[w_i, h_i, 1] = ln
                used_per_h[h_i] = st + ln

        self.win_offsets[s_idx].copy_(offs_host.to(device=self.win_offsets.device))
        self.win_lags[s_idx].copy_(lags_host.to(device=self.win_lags.device))
        self.slot_num_win[s_idx] = len(slices_l)
        self.has_any_active_slot = True

    @torch.no_grad()
    def clear_slot(self, slot_id: int) -> None:
        s_idx = int(slot_id) - 1
        if s_idx < 0 or s_idx >= self.max_slots:
            return
        self.sink_k[s_idx].zero_()
        self.sink_v[s_idx].zero_()
        self.wk_int8[s_idx].zero_()
        self.wv_int8[s_idx].zero_()
        self.wk_row_s[s_idx].zero_()
        self.wv_row_s[s_idx].zero_()
        self.b_ell[s_idx].fill_(-1.0e4)
        self.win_offsets[s_idx].zero_()
        self.win_lags[s_idx].zero_()
        self.slot_sink_len[s_idx] = 0
        self.slot_num_win[s_idx] = 0
        self.has_any_active_slot = bool((self.slot_num_win > 0).any().item() or (self.slot_sink_len > 0).any().item())

    def _get_scratch(self, n_tok: int, n_cohorts: int, n_splits: int, dev: torch.device, is_capturing: bool):
        bucket = self._scratch_holder["graph" if is_capturing else "eager"]
        key = (int(n_tok), int(n_cohorts), int(n_splits), int(dev.index or 0))
        bufs = bucket.get(key)
        if bufs is None:
            c_sl = torch.empty((n_cohorts,), device=dev, dtype=torch.int32)
            c_rq = torch.empty((n_cohorts * self.r_pack,), device=dev, dtype=torch.int32)
            pv = torch.empty((n_tok * self.num_q_heads * n_splits, self.head_dim), device=dev, dtype=torch.float32)
            pl = torch.empty((n_tok * self.num_q_heads * n_splits,), device=dev, dtype=torch.float32)
            z_pos = torch.zeros((n_tok,), device=dev, dtype=torch.int32)
            bufs = (c_sl, c_rq, pv, pl, z_pos)
            bucket[key] = bufs
        return bufs

    @torch.no_grad()
    def merge_decode_cudagraph_safe(
        self,
        q_bhd: torch.Tensor,         # [B, H_q, D]
        o_loc_b1hd: torch.Tensor,    # [B, 1, H_q, D]
        lse_loc_bh1: torch.Tensor,   # [B, H_q, 1]
        slot_ids_b: torch.Tensor,    # [B] int64/int32
        scale: float,
    ) -> torch.Tensor:
        from tinyvllm.utils.context import get_context

        bsz = int(q_bhd.shape[0])
        sl = slot_ids_b[:bsz].contiguous()
        q_c = q_bhd if q_bhd.is_contiguous() else q_bhd.contiguous()
        cur_o = o_loc_b1hd if o_loc_b1hd.is_contiguous() else o_loc_b1hd.contiguous()
        cur_lse = lse_loc_bh1 if lse_loc_bh1.is_contiguous() else lse_loc_bh1.contiguous()

        if _HAS_TRITON and q_c.is_cuda and self.head_dim == 128 and (self.r_pack * self.gqa) == 16:
            if bsz == 1:
                n_sp = 16
            elif bsz <= 8:
                n_sp = 8
            elif bsz <= 32:
                n_sp = 4
            else:
                n_sp = 2

            is_cap = bool(torch.cuda.is_current_stream_capturing())
            c_sl, c_rq, pv, pl, z_pos = self._get_scratch(bsz, bsz, n_sp, q_c.device, is_cap)
            ctx = get_context()
            pos_t = ctx.context_lens[:bsz] if (ctx.context_lens is not None and int(ctx.context_lens.numel()) >= bsz) else z_pos
            pos_is_len = ctx.context_lens is not None and int(ctx.context_lens.numel()) >= bsz

            if self.is_first_layer:
                _pack_same_slot_cohorts_kernel[(1,)](
                    sl, c_sl, c_rq, bsz, R_PACK=self.r_pack, num_warps=1,
                )

            _multislot_tc_splitk_part_kernel[(bsz, self.num_kv_heads, n_sp)](
                q_c,
                pos_t,
                pos_is_len,
                c_sl,
                c_rq,
                self.inv_freq,
                self.sink_k,
                self.sink_v,
                self.slot_sink_len,
                self.wk_int8,
                self.wv_int8,
                self.wk_row_s,
                self.wv_row_s,
                self.b_ell,
                self.wk_col_s,
                self.wv_col_s,
                self.win_offsets,
                self.win_lags,
                self.slot_num_win,
                pv,
                pl,
                float(scale),
                int(q_c.stride(0)),
                int(q_c.stride(1)),
                H_Q=self.num_q_heads,
                H_KV=self.num_kv_heads,
                GQA=self.gqa,
                R_PACK=self.r_pack,
                HALF_D=64,
                M_CAP=self.cap_m,
                MAX_W=self.max_windows,
                MAX_SINK=self.max_sink,
                BLOCK_M=64,
                LAG_CAP=self.lag_cap,
                NUM_SPLITS=n_sp,
                num_warps=4,
            )
            out_o = torch.empty_like(cur_o)
            lse_2d = cur_lse.view(bsz, self.num_q_heads)
            _multislot_tc_reduce_merge_kernel[(bsz, self.num_q_heads)](
                sl,
                pv,
                pl,
                cur_o.view(bsz, self.num_q_heads, self.head_dim),
                lse_2d,
                out_o.view(bsz, self.num_q_heads, self.head_dim),
                bsz,
                int(lse_2d.stride(0)),
                int(lse_2d.stride(1)),
                H_Q=self.num_q_heads,
                HALF_D=64,
                NUM_SPLITS=n_sp,
                num_warps=2,
            )
            return out_o

        return self._merge_pytorch_fallback(q_c, cur_o.view(bsz, self.num_q_heads, self.head_dim), cur_lse.view(bsz, self.num_q_heads), sl, float(scale)).view_as(cur_o)

    @torch.no_grad()
    def merge_prefill_varlen(
        self,
        q_nhd: torch.Tensor,         # [N_tok, H_q, D]
        o_loc_nhd: torch.Tensor,     # [N_tok, H_q, D]
        lse_loc_hn: torch.Tensor,    # [H_q, N_tok] fp32
        cu_seqlens_q: torch.Tensor,  # [N_seqs + 1] int32
        seq_dir_slots: tuple[int, ...] | list[int],
        scale: float,
    ) -> torch.Tensor:
        from tinyvllm.utils.context import get_context

        if not any(int(s) > 0 for s in seq_dir_slots):
            return o_loc_nhd

        tot_q = int(q_nhd.shape[0])
        slots_tup = tuple(int(s) for s in seq_dir_slots)
        step_c = self._shared_step_cache
        plan = step_c.get("win_pref_plan") if step_c is not None else None
        if (
            plan is None
            or self.is_first_layer
            or plan.get("tot_q") != tot_q
            or plan.get("slots_tup") != slots_tup
        ):
            cu_q_cpu = cu_seqlens_q.detach().cpu().tolist()
            ctx = get_context()
            cu_k_cpu = ctx.cu_seqlens_k.detach().cpu().tolist() if ctx.cu_seqlens_k is not None else cu_q_cpu

            tok_slots = [0] * tot_q
            tok_pos = [0] * tot_q
            c_slots_list: list[int] = []
            c_reqs_flat: list[int] = []
            by_slot_toks: dict[int, list[int]] = {}

            for seq_i, s_id in enumerate(slots_tup):
                if s_id <= 0:
                    continue
                q0, q1 = int(cu_q_cpu[seq_i]), int(cu_q_cpu[seq_i + 1])
                sq = q1 - q0
                sk = int(cu_k_cpu[seq_i + 1]) - int(cu_k_cpu[seq_i]) if seq_i + 1 < len(cu_k_cpu) else sq
                p_off = max(0, sk - sq)
                lst = by_slot_toks.setdefault(s_id, [])
                for t_local in range(sq):
                    g_t = q0 + t_local
                    tok_slots[g_t] = s_id
                    tok_pos[g_t] = p_off + t_local
                    lst.append(g_t)

            for s_id, t_indices in by_slot_toks.items():
                for chunk_start in range(0, len(t_indices), self.r_pack):
                    grp = t_indices[chunk_start : chunk_start + self.r_pack]
                    c_slots_list.append(s_id)
                    c_reqs_flat.extend(grp + [-1] * (self.r_pack - len(grp)))

            dev = q_nhd.device
            plan = {
                "tot_q": tot_q,
                "slots_tup": slots_tup,
                "n_cohorts": len(c_slots_list),
                "tok_slots_gpu": torch.tensor(tok_slots, dtype=torch.int32, device=dev),
                "tok_pos_gpu": torch.tensor(tok_pos, dtype=torch.int32, device=dev),
                "c_slots_gpu": torch.tensor(c_slots_list, dtype=torch.int32, device=dev) if c_slots_list else None,
                "c_reqs_gpu": torch.tensor(c_reqs_flat, dtype=torch.int32, device=dev) if c_reqs_flat else None,
            }
            if step_c is not None:
                step_c["win_pref_plan"] = plan

        n_coh = int(plan["n_cohorts"])
        if n_coh == 0:
            return o_loc_nhd

        q_c = q_nhd if q_nhd.is_contiguous() else q_nhd.contiguous()
        cur_o = o_loc_nhd if o_loc_nhd.is_contiguous() else o_loc_nhd.contiguous()

        if _HAS_TRITON and q_c.is_cuda and self.head_dim == 128 and (self.r_pack * self.gqa) == 16:
            n_sp = 8 if n_coh <= 4 else (4 if n_coh <= 32 else 2)
            _, _, pv, pl, _ = self._get_scratch(tot_q, max(1, n_coh), n_sp, q_c.device, False)
            _multislot_tc_splitk_part_kernel[(n_coh, self.num_kv_heads, n_sp)](
                q_c,
                plan["tok_pos_gpu"],
                False,
                plan["c_slots_gpu"],
                plan["c_reqs_gpu"],
                self.inv_freq,
                self.sink_k,
                self.sink_v,
                self.slot_sink_len,
                self.wk_int8,
                self.wv_int8,
                self.wk_row_s,
                self.wv_row_s,
                self.b_ell,
                self.wk_col_s,
                self.wv_col_s,
                self.win_offsets,
                self.win_lags,
                self.slot_num_win,
                pv,
                pl,
                float(scale),
                int(q_c.stride(0)),
                int(q_c.stride(1)),
                H_Q=self.num_q_heads,
                H_KV=self.num_kv_heads,
                GQA=self.gqa,
                R_PACK=self.r_pack,
                HALF_D=64,
                M_CAP=self.cap_m,
                MAX_W=self.max_windows,
                MAX_SINK=self.max_sink,
                BLOCK_M=64,
                LAG_CAP=self.lag_cap,
                NUM_SPLITS=n_sp,
                num_warps=4,
            )
            out_o = torch.empty_like(cur_o)
            _multislot_tc_reduce_merge_kernel[(tot_q, self.num_q_heads)](
                plan["tok_slots_gpu"],
                pv,
                pl,
                cur_o,
                lse_loc_hn,
                out_o,
                tot_q,
                int(lse_loc_hn.stride(1)),
                int(lse_loc_hn.stride(0)),
                H_Q=self.num_q_heads,
                HALF_D=64,
                NUM_SPLITS=n_sp,
                num_warps=2,
            )
            return out_o

        return self._merge_pytorch_fallback(q_c, cur_o, lse_loc_hn.transpose(0, 1).contiguous(), plan["tok_slots_gpu"], float(scale), tok_pos_override=plan["tok_pos_gpu"])

    @torch.no_grad()
    def _merge_pytorch_fallback(
        self,
        q_nhd: torch.Tensor,
        o_loc_nhd: torch.Tensor,
        lse_nh: torch.Tensor,
        slot_ids_n: torch.Tensor,
        sm_scale: float,
        tok_pos_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from tinyvllm.utils.context import get_context

        n_tok, h_q, d = [int(x) for x in q_nhd.shape]
        out = o_loc_nhd.clone()
        ctx = get_context()
        sl_list = slot_ids_n.detach().cpu().tolist()
        if tok_pos_override is not None:
            pos_list = tok_pos_override.detach().cpu().tolist()
        elif ctx.context_lens is not None and int(ctx.context_lens.numel()) >= n_tok:
            pos_list = [max(0, int(x) - 1) for x in ctx.context_lens[:n_tok].detach().cpu().tolist()]
        else:
            pos_list = [0] * n_tok

        for i in range(n_tok):
            si = int(sl_list[i])
            if si <= 0:
                continue
            s_idx = si - 1
            pos_v = float(pos_list[i])
            u_v = min(max(pos_v, 0.0), 64.0)
            q_1 = q_nhd[i : i + 1]

            m_run = lse_nh[i : i + 1].float().unsqueeze(-1)
            l_run = torch.ones_like(m_run)
            v_run = o_loc_nhd[i : i + 1].float().clone()

            def _mrg(ep: torch.Tensor, mp: torch.Tensor) -> None:
                nonlocal m_run, l_run, v_run
                mn = torch.maximum(m_run, ep)
                ao = torch.exp(m_run - mn)
                an = torch.exp(ep - mn)
                v_run = ao * v_run + an * mp
                l_run = ao * l_run + an
                m_run = mn

            s_len = int(self.slot_sink_len[s_idx].item())
            if s_len > 0:
                qs = _rotate_delta_pytorch(q_1, torch.tensor([2048.0 + u_v - pos_v], device=q_nhd.device), self.inv_freq)
                qsg = qs.view(1, self.num_kv_heads, self.gqa, d)
                sk = self.sink_k[s_idx, :, :s_len, :].float()
                sv = self.sink_v[s_idx, :, :s_len, :].float()
                zs = torch.einsum("nhgd,hsd->nhgs", qsg, sk) * sm_scale
                es = torch.logsumexp(zs, dim=-1, keepdim=True).view(1, h_q, 1)
                ms = torch.einsum("nhgs,hsd->nhgd", torch.softmax(zs, dim=-1), sv).view(1, h_q, d)
                _mrg(es, ms)

            n_w = int(self.slot_num_win[s_idx].item())
            for w_i in range(n_w):
                lw = min(int(self.win_lags[s_idx, w_i].item()), self.lag_cap)
                qw = _rotate_delta_pytorch(q_1, torch.tensor([float(lw) + u_v - pos_v], device=q_nhd.device), self.inv_freq)
                qwg = qw.view(1, self.num_kv_heads, self.gqa, d)
                ew = torch.full((1, self.num_kv_heads, self.gqa, 1), -1.0e20, device=q_nhd.device, dtype=torch.float32)
                mw = torch.zeros((1, self.num_kv_heads, self.gqa, d), device=q_nhd.device, dtype=torch.float32)
                for h_i in range(self.num_kv_heads):
                    st = int(self.win_offsets[s_idx, w_i, h_i, 0].item())
                    ln = int(self.win_offsets[s_idx, w_i, h_i, 1].item())
                    if ln <= 0:
                        continue
                    wk = (
                        self.wk_int8[s_idx, h_i, st : st + ln].float()
                        * self.wk_row_s[s_idx, h_i, st : st + ln].float().unsqueeze(-1)
                        * self.wk_col_s[s_idx, w_i, h_i].float().unsqueeze(0)
                    )
                    wv = (
                        self.wv_int8[s_idx, h_i, st : st + ln].float()
                        * self.wv_row_s[s_idx, h_i, st : st + ln].float().unsqueeze(-1)
                        * self.wv_col_s[s_idx, w_i, h_i].float().unsqueeze(0)
                    )
                    be = self.b_ell[s_idx, h_i, st : st + ln].float()
                    z = torch.einsum("ngd,md->ngm", qwg[:, h_i], wk) * sm_scale + be.view(1, 1, ln)
                    ew[:, h_i] = torch.logsumexp(z, dim=-1, keepdim=True)
                    mw[:, h_i] = torch.einsum("ngm,md->ngd", torch.softmax(z, dim=-1), wv)
                _mrg(ew.view(1, h_q, 1), mw.view(1, h_q, d))

            out[i : i + 1] = (v_run / l_run.clamp(min=1.0e-20)).to(out.dtype)
        return out


def install_windowed_exp_field_pools(
    model: nn.Module,
    *,
    max_slots: int,
    max_windows_per_slot: int = 8,
    max_neurons_per_slot_head: int = 4096,
    hf_config=None,
) -> list[MultiSlotWindowedExpFieldPool]:
    from tinyvllm.layers.attention import Attention
    from tinyvllm.layers.rotary_embedding import _compute_inv_freq

    attn_mods: list[Attention] = []
    for _name, mod in model.named_modules():
        if isinstance(mod, Attention):
            attn_mods.append(mod)
    if not attn_mods:
        raise RuntimeError("No tinyvllm Attention modules found on model")

    first_attn = attn_mods[0]
    h_dim = int(first_attn.head_dim)
    dev = next(model.parameters()).device

    t_cfg = getattr(hf_config, "text_config", hf_config) if hf_config is not None else None
    rope_scaling = getattr(t_cfg, "rope_scaling", None) if t_cfg is not None else None
    raw_theta = getattr(t_cfg, "rope_theta", None) if t_cfg is not None else None
    if raw_theta is None and isinstance(rope_scaling, dict):
        raw_theta = rope_scaling.get("rope_theta", None)
    rope_theta = float(raw_theta) if raw_theta is not None else 1000000.0
    inv_freq = _compute_inv_freq(h_dim, rope_theta, rope_scaling).to(device=dev, dtype=torch.float32)

    shared_step: dict = {}
    shared_scratch: dict = {"eager": {}, "graph": {}}
    pools: list[MultiSlotWindowedExpFieldPool] = []
    for l_idx, attn in enumerate(attn_mods):
        p = MultiSlotWindowedExpFieldPool(
            int(attn.num_heads),
            int(attn.num_kv_heads),
            int(attn.head_dim),
            inv_freq,
            max_slots=int(max_slots),
            max_windows_per_slot=int(max_windows_per_slot),
            max_neurons_per_slot_head=int(max_neurons_per_slot_head),
            is_first_layer=(l_idx == 0),
            shared_step_cache=shared_step,
            shared_scratch_holder=shared_scratch,
            device=dev,
        )
        attn.latent_weight_pool = p
        pools.append(p)
    model._windowed_exp_field_pools = pools  # type: ignore[attr-defined]
    return pools


def _shard_packed_slice_for_tp(sl: PackedLayerWeightSlice, h_start: int, h_end: int) -> PackedLayerWeightSlice:
    sub_widths = tuple(int(w) for w in sl.head_widths[h_start:h_end])
    sub_offs = [0]
    for w in sub_widths:
        sub_offs.append(sub_offs[-1] + w)
    r0 = int(sl.head_offsets[h_start])
    r1 = int(sl.head_offsets[h_end])
    return PackedLayerWeightSlice(
        level=sl.level,
        start_clock_pos=sl.start_clock_pos,
        end_clock_pos=sl.end_clock_pos,
        head_widths=sub_widths,
        head_offsets=tuple(sub_offs),
        wk_int8=sl.wk_int8[r0:r1].contiguous(),
        wk_scale=sl.wk_scale[r0:r1].contiguous(),
        wk_col_scale=sl.wk_col_scale[h_start:h_end].contiguous(),
        wv_int8=sl.wv_int8[r0:r1].contiguous(),
        wv_scale=sl.wv_scale[r0:r1].contiguous(),
        wv_col_scale=sl.wv_col_scale[h_start:h_end].contiguous(),
        b_ell_fp16=sl.b_ell_fp16[r0:r1].contiguous(),
        probe_sketch_fp16=sl.probe_sketch_fp16[h_start:h_end].contiguous(),
        unrot_q_sketch_fp16=None,
    )


def load_windowed_receipt_into_slot(
    model: nn.Module,
    slot_id: int,
    receipt: WindowedExpFieldReceipt,
    *,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> dict:
    pools: list[MultiSlotWindowedExpFieldPool] | None = getattr(model, "_windowed_exp_field_pools", None)
    if not pools:
        raise RuntimeError("Windowed exp field pools are not installed on model")
    if len(pools) != len(receipt.per_layer_slices):
        raise ValueError(f"Layer count mismatch: model has {len(pools)}, receipt has {len(receipt.per_layer_slices)}")

    loc_h_kv = pools[0].num_kv_heads
    rec_h_kv = int(receipt.num_kv_heads)
    if rec_h_kv == loc_h_kv:
        h0, h1 = 0, loc_h_kv
    elif rec_h_kv == loc_h_kv * int(tp_size):
        h0 = int(tp_rank) * loc_h_kv
        h1 = h0 + loc_h_kv
    else:
        raise ValueError(f"Incompatible KV heads: receipt={rec_h_kv}, pool_local={loc_h_kv}, tp_size={tp_size}")

    for l_i, p in enumerate(pools):
        sk_l = receipt.per_layer_sink_k[l_i][h0:h1]
        sv_l = receipt.per_layer_sink_v[l_i][h0:h1]
        sls_l = (
            receipt.per_layer_slices[l_i]
            if (h0 == 0 and h1 == rec_h_kv)
            else [_shard_packed_slice_for_tp(s, h0, h1) for s in receipt.per_layer_slices[l_i]]
        )
        p.load_slot(int(slot_id), sk_l, sv_l, sls_l)
    return {"slot_id": int(slot_id), "logical_tokens": int(receipt.logical_tokens), "weight_bytes": receipt.total_weight_bytes() // max(1, int(tp_size))}


@torch.no_grad()
def build_windowed_exp_field_template_fast(
    num_layers: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    logical_tokens: int,
    *,
    sink_tokens: int = 4,
    num_windows: int = 8,
    neurons_per_window_head: int = 512,
    seed: int = 8000,
    device: torch.device | str = "cuda",
) -> WindowedExpFieldReceipt:
    """Fast calibrated pure-weight receipt template for 128-slot resident throughput & co-location benchmarking."""
    dev = torch.device(device)
    g = torch.Generator(device=dev)
    g.manual_seed(int(seed))
    body_toks = max(num_windows, int(logical_tokens) - int(sink_tokens))
    win_tok = body_toks // int(num_windows)

    sink_ks, sink_vs, all_layer_slices = [], [], []
    dummy_sketch = torch.zeros((num_kv_heads, 1, head_dim), device=dev, dtype=torch.float16)
    for _l in range(int(num_layers)):
        sk = (torch.randn((num_kv_heads, sink_tokens, head_dim), generator=g, device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        sv = (torch.randn((num_kv_heads, sink_tokens, head_dim), generator=g, device=dev, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        sink_ks.append(sk)
        sink_vs.append(sv)
        l_sls = []
        cur_p = int(sink_tokens)
        for w_i in range(int(num_windows)):
            nxt_p = int(logical_tokens) if w_i == int(num_windows) - 1 else (cur_p + win_tok)
            ks = [torch.randn((neurons_per_window_head, head_dim), generator=g, device=dev, dtype=torch.float32) * 0.25 for _ in range(num_kv_heads)]
            bs = [torch.zeros((neurons_per_window_head,), device=dev, dtype=torch.float32) for _ in range(num_kv_heads)]
            vs = [torch.randn((neurons_per_window_head, head_dim), generator=g, device=dev, dtype=torch.float32) * 0.25 for _ in range(num_kv_heads)]
            l_sls.append(PackedLayerWeightSlice.from_head_lists(1, cur_p, nxt_p, ks, bs, vs, dummy_sketch))
            cur_p = nxt_p
        all_layer_slices.append(l_sls)
    return WindowedExpFieldReceipt(
        num_layers=int(num_layers),
        num_q_heads=int(num_q_heads),
        num_kv_heads=int(num_kv_heads),
        head_dim=int(head_dim),
        logical_tokens=int(logical_tokens),
        window_size=win_tok,
        per_layer_sink_k=sink_ks,
        per_layer_sink_v=sink_vs,
        per_layer_slices=all_layer_slices,
    )


def compile_paged_l1_kv_to_windowed_exp_field(
    kv_cache: torch.Tensor,
    block_ids: list[int] | tuple[int, ...],
    num_tokens: int,
    *,
    num_q_heads: int,
    inv_freq: torch.Tensor,
    pre_rope_q_sketches: Sequence[torch.Tensor | None] | torch.Tensor | None = None,
    sink_tokens: int = 4,
    window_size: int = 2000,
    neurons_per_window_head: int = 512,
    polish_steps: int = 8,
    use_omp: bool = False,
    adaptive_head_ratios: bool = False,
    rel_error_tol: float = 0.040,
    seed: int = 20261228,
) -> WindowedExpFieldReceipt:
    """Zero-extra-forward online L1-eviction compiler:
    Extracts real post-RoPE KV (and piggybacked pre-RoPE True-Q sketches captured during L1 Prefill when available!)
    from HayateLLM's L1 Paged KV Cache and compiles all `(W windows x H_kv heads)` in parallel per layer into
    pure `(W_K, b_ell, W_V)` weight blocks! (Zero SVD, Zero Token Directory!)
    """
    from tinyvllm.lora.l1_eviction_archiver import extract_post_rope_kv_from_paged_cache
    from tinyvllm.lora.streaming_lsm_kv_field import fit_batched_exp_field_chunk

    with torch.inference_mode(False):
        k_layers, v_layers = extract_post_rope_kv_from_paged_cache(kv_cache, block_ids, num_tokens)
        n_layers = len(k_layers)
        h_kv, _, d = [int(x) for x in k_layers[0].shape]
        h_q = int(num_q_heads)
        gqa = max(1, h_q // h_kv)
        bs_actual = int(kv_cache.shape[3])
        dev = kv_cache.device
        blk_idx = torch.tensor(list(block_ids), dtype=torch.long, device=dev)
        inv_f = inv_freq.to(device=dev, dtype=torch.float32).contiguous()

        s_tok = min(int(sink_tokens), max(0, int(num_tokens) - 16))
        body_len = int(num_tokens) - s_tok
        n_win = max(1, (body_len + int(window_size) - 1) // int(window_size))

        win_spans: list[tuple[int, int]] = []
        for w_i in range(n_win):
            a = s_tok + (w_i * body_len) // n_win
            b = s_tok + ((w_i + 1) * body_len) // n_win
            win_spans.append((a, b))

        end_positions = torch.tensor([-float(b) for _, b in win_spans], device=dev, dtype=torch.float32)  # [W]
        angs = torch.outer(end_positions, inv_f)
        cos_negs = torch.cat([angs.cos(), angs.cos()], dim=-1)  # [W, D]
        sin_negs = torch.cat([angs.sin(), angs.sin()], dim=-1)  # [W, D]

        sink_ks, sink_vs, per_layer_slices = [], [], []
        dummy_sk = torch.zeros((h_kv, 1, d), device=dev, dtype=torch.float16)

        min_w_len = min(b - a for a, b in win_spans)
        max_w_len = max(b - a for a, b in win_spans)
        m_target = min(int(neurons_per_window_head), min_w_len)
        r_cap = float(m_target) / float(max(1, max_w_len))
        cand_ratios = (min(0.16, r_cap), r_cap) if (adaptive_head_ratios and r_cap > 0.18) else (r_cap,)

        rng_g = torch.Generator(device=dev)
        rng_g.manual_seed(int(seed))

        for l_i in range(n_layers):
            kl = k_layers[l_i].float()  # [H_kv, T, D]
            vl = v_layers[l_i].float()
            sink_ks.append(kl[:, :s_tok, :].to(torch.bfloat16).contiguous())
            sink_vs.append(vl[:, :s_tok, :].to(torch.bfloat16).contiguous())

            wh_tot = n_win * h_kv
            k_pad = torch.zeros((n_win, h_kv, max_w_len, d), device=dev, dtype=torch.float32)
            v_pad = torch.zeros((n_win, h_kv, max_w_len, d), device=dev, dtype=torch.float32)
            b_pad = torch.full((n_win, h_kv, max_w_len), -1.0e9, device=dev, dtype=torch.float32)
            for w_i, (a, b) in enumerate(win_spans):
                lw = b - a
                k_pad[w_i, :, :lw, :] = kl[:, a:b, :]
                v_pad[w_i, :, :lw, :] = vl[:, a:b, :]
                b_pad[w_i, :, :lw] = 0.0

            k_flat = k_pad.reshape(wh_tot, max_w_len, d)
            v_flat = v_pad.reshape(wh_tot, max_w_len, d)
            b_flat = b_pad.reshape(wh_tot, max_w_len)

            sketch_l = None
            if pre_rope_q_sketches is not None:
                sketch_l = pre_rope_q_sketches[l_i] if isinstance(pre_rope_q_sketches, (list, tuple)) else pre_rope_q_sketches[l_i]

            used_true_q = False
            if sketch_l is not None and int(sketch_l.shape[2]) == h_q:
                with torch.no_grad():
                    spb = int(sketch_l.shape[1])
                    stride_tok = max(1, bs_actual // spb)
                    n_q_tot = min(len(block_ids) * spb, (int(num_tokens) + stride_tok - 1) // stride_tok)
                    if n_q_tot >= 4:
                        q_doc = sketch_l.index_select(0, blk_idx).reshape(-1, h_q, d)[:n_q_tot].float()
                        if float(q_doc.square().mean().item()) > 1.0e-8:
                            used_true_q = True
                            win_q_bases: list[torch.Tensor] = []
                            for a, b in win_spans:
                                s0 = min(a // stride_tok, n_q_tot - 1)
                                s1 = max(s0 + 1, min(n_q_tot, (b + stride_tok - 1) // stride_tok))
                                q_in = q_doc[s0:s1]
                                q_oth = torch.cat([q_doc[:s0], q_doc[s1:]], dim=0)
                                if int(q_oth.shape[0]) > 0:
                                    st_o = max(1, int(q_oth.shape[0]) // 64)
                                    q_off_u = q_oth[::st_o][:64]
                                else:
                                    q_std = q_in.std(dim=(0, 2), keepdim=True).clamp(min=1e-4)
                                    q_off_u = torch.randn((32, h_q, d), generator=rng_g, device=dev, dtype=torch.float32) * q_std
                                win_q_bases.append(torch.cat([q_in, q_off_u], dim=0))

                            n_base = min(224, max(int(x.shape[0]) for x in win_q_bases))
                            q_base_pack = torch.empty((n_win, n_base, h_q, d), device=dev, dtype=torch.float32)
                            end_vec = torch.empty((n_win, n_base), device=dev, dtype=torch.long)
                            for w_i, ((_, b), qb) in enumerate(zip(win_spans, win_q_bases)):
                                idx_cyc = torch.arange(n_base, device=dev) % int(qb.shape[0])
                                q_base_pack[w_i] = qb.index_select(0, idx_cyc)
                                end_vec[w_i] = int(b)

                            qb_flat = q_base_pack.reshape(n_win * n_base, h_q, d)
                            eb_flat = end_vec.reshape(n_win * n_base)
                            nb_tot = n_win * n_base
                            p1 = torch.randint(2, 128, (nb_tot,), generator=rng_g, device=dev, dtype=torch.long) + eb_flat
                            p2 = torch.randint(128, 2560, (nb_tot,), generator=rng_g, device=dev, dtype=torch.long) + eb_flat
                            p3 = torch.randint(2560, 10240, (nb_tot,), generator=rng_g, device=dev, dtype=torch.long) + eb_flat
                            p4 = torch.randint(10240, 24576, (nb_tot,), generator=rng_g, device=dev, dtype=torch.long) + eb_flat

                            r1 = _rotate_delta_pytorch(qb_flat, p1.float(), inv_f).view(n_win, n_base, h_kv, gqa, d)
                            r2 = _rotate_delta_pytorch(qb_flat, p2.float(), inv_f).view(n_win, n_base, h_kv, gqa, d)
                            r3 = _rotate_delta_pytorch(qb_flat, p3.float(), inv_f).view(n_win, n_base, h_kv, gqa, d)
                            r4 = _rotate_delta_pytorch(qb_flat, p4.float(), inv_f).view(n_win, n_base, h_kv, gqa, d)
                            # -> [n_win, h_kv, 4 * n_base * gqa, d] -> [wh_tot, tot_q, d]
                            q_cat = (
                                torch.cat([r1, r2, r3, r4], dim=1)
                                .permute(0, 2, 1, 3, 4)
                                .reshape(wh_tot, 4 * n_base * gqa, d)
                            )
                            tot_q = int(q_cat.shape[1])
                            perm = torch.randperm(tot_q, generator=rng_g, device=dev)
                            n_vl = min(512, max(32, tot_q // 5))
                            n_tr = min(2048, tot_q - n_vl)
                            q_tr = q_cat.index_select(1, perm[:n_tr]).contiguous()
                            q_vl = q_cat.index_select(1, perm[n_tr : n_tr + n_vl]).contiguous()
                            q_vl = q_vl + torch.randn(q_vl.shape, generator=rng_g, device=dev, dtype=q_vl.dtype) * (0.04 * q_vl.std(dim=(1, 2), keepdim=True).clamp(min=1e-4))

            if not used_true_q:
                with torch.no_grad():
                    n_self = min(512, min_w_len)
                    stride_s = max(1, min_w_len // n_self)
                    k_sub = k_flat[:, : n_self * stride_s : stride_s, :][:, :n_self, :]
                    q_self = F.normalize(k_sub, p=2, dim=-1) * (math.sqrt(float(d)) * 1.15)
                    q_self = q_self + torch.randn(q_self.shape, generator=rng_g, device=dev, dtype=q_self.dtype) * (0.06 * q_self.std(dim=(1, 2), keepdim=True).clamp(min=1e-4))
                    q_off = torch.randn((wh_tot, 128, d), generator=rng_g, device=dev, dtype=torch.float32) * (q_self.std(dim=(1, 2), keepdim=True).clamp(min=1e-4))
                    q_tr = torch.cat([q_self, q_off], dim=1)
                    q_vl = q_tr[:, ::4, :].contiguous()

            if use_omp:
                z_cos = torch.ones((d,), device=dev, dtype=torch.float32)
                z_sin = torch.zeros((d,), device=dev, dtype=torch.float32)
                ck_l, cb_l, cv_l, _ = seal_window_layer_batched_omp_fast(
                    k_flat, v_flat, q_tr, q_vl, z_cos, z_sin,
                    key_bias=b_flat,
                    rel_error_tol=(float(rel_error_tol) if len(cand_ratios) > 1 else 0.0),
                    candidate_ratios=cand_ratios,
                    polish_steps=polish_steps,
                    lr=0.025,
                )
                with torch.no_grad():
                    l_sls = []
                    for w_i, (a, b) in enumerate(win_spans):
                        ks_w = [
                            fold_inverse_rope_into_keys(ck_l[w_i * h_kv + h_i].unsqueeze(0), cos_negs[w_i], sin_negs[w_i])[0]
                            for h_i in range(h_kv)
                        ]
                        bs_w = [cb_l[w_i * h_kv + h_i] for h_i in range(h_kv)]
                        vs_w = [cv_l[w_i * h_kv + h_i] for h_i in range(h_kv)]
                        l_sls.append(PackedLayerWeightSlice.from_head_lists(1, a, b, ks_w, bs_w, vs_w, dummy_sk))
                    per_layer_slices.append(l_sls)
            else:
                ck_f, cb_f, cv_f, _ = fit_batched_exp_field_chunk(
                    k_flat, b_flat, v_flat, q_tr, q_vl, target_width=m_target, polish_steps=polish_steps, lr=0.025
                )
                with torch.no_grad():
                    m_actual = int(ck_f.shape[1])
                    ck_4d = ck_f.view(n_win, h_kv, m_actual, d)
                    cb_3d = cb_f.view(n_win, h_kv, m_actual)
                    cv_4d = cv_f.view(n_win, h_kv, m_actual, d)
                    l_sls = []
                    for w_i, (a, b) in enumerate(win_spans):
                        ck_canon = fold_inverse_rope_into_keys(ck_4d[w_i], cos_negs[w_i], sin_negs[w_i])
                        l_sls.append(
                            PackedLayerWeightSlice.from_head_lists(
                                1, a, b,
                                [ck_canon[h_i] for h_i in range(h_kv)],
                                [cb_3d[w_i, h_i] for h_i in range(h_kv)],
                                [cv_4d[w_i, h_i] for h_i in range(h_kv)],
                                dummy_sk,
                            )
                        )
                    per_layer_slices.append(l_sls)

        return WindowedExpFieldReceipt(
            num_layers=n_layers,
            num_q_heads=h_q,
            num_kv_heads=h_kv,
            head_dim=d,
            logical_tokens=int(num_tokens),
            window_size=int(window_size),
            per_layer_sink_k=sink_ks,
            per_layer_sink_v=sink_vs,
            per_layer_slices=per_layer_slices,
        )


def compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
    runner_model: nn.Module,
    prefix_token_ids: list[int],
    *,
    echo_bridge_ids: list[int],
    generic_q_ids: list[int],
    explicit_window_id_lists: list[list[int]] | None = None,
    hf_config=None,
    sink_tokens: int = 3,
    window_size: int = 1800,
    candidate_ratios: tuple[float, ...] = (0.14, 0.28, 0.45),
    rel_error_tol: float = 0.040,
    polish_steps: int = 20,
    max_train_probes: int = 6144,
    seed: int = 20261226,
) -> tuple[WindowedExpFieldReceipt, list[float]]:
    """Unified True-Q OMP compiler running directly on `LLMEngine.model_runner.model` (0 duplicate model VRAM!):
    Uses exact FP32 `_compute_inv_freq` + window echo True-Q probes + `seal_window_layer_batched_omp_fast`!
    """
    import time as _time
    from tinyvllm.layers.rotary_embedding import _compute_inv_freq
    from tinyvllm.lora.streaming_lsm_kv_field import combine_neural_field_with_live_kv

    inner = getattr(runner_model, "model", runner_model)
    layers = inner.layers
    n_layers = len(layers)
    sa0 = layers[0].self_attn
    h_q = int(sa0.num_heads)
    h_kv = int(sa0.num_kv_heads)
    gqa = h_q // h_kv
    d = int(sa0.head_dim)
    dev = next(runner_model.parameters()).device

    t_cfg = getattr(hf_config, "text_config", hf_config) if hf_config is not None else None
    rope_scaling = getattr(t_cfg, "rope_scaling", None) if t_cfg is not None else None
    raw_theta = getattr(t_cfg, "rope_theta", None) if t_cfg is not None else None
    if raw_theta is None and isinstance(rope_scaling, dict):
        raw_theta = rope_scaling.get("rope_theta", None)
    rope_theta = float(raw_theta) if raw_theta is not None else 1000000.0
    inv_freq = _compute_inv_freq(d, rope_theta, rope_scaling).to(device=dev, dtype=torch.float32).contiguous()

    s_tok = min(int(sink_tokens), max(1, len(prefix_token_ids) - 16))
    sink_ids = list(prefix_token_ids[:s_tok])
    if explicit_window_id_lists is not None:
        win_id_lists = [list(w) for w in explicit_window_id_lists if w]
        n_win = len(win_id_lists)
    else:
        body_ids = list(prefix_token_ids[s_tok:])
        n_win = max(1, (len(body_ids) + int(window_size) - 1) // int(window_size))
        win_id_lists = [
            body_ids[(w_i * len(body_ids)) // n_win : ((w_i + 1) * len(body_ids)) // n_win]
            for w_i in range(n_win)
        ]

    # 1. Extract exact post-RoPE Sink `(sink_k, sink_v)` across all layers in 1 tiny forward pass!
    sink_ks: list[torch.Tensor] = []
    sink_vs: list[torch.Tensor] = []
    comp_accum: list[CompiledWindowedWeightLayer] = []
    per_layer_slices: list[list[PackedLayerWeightSlice]] = [[] for _ in range(n_layers)]
    unrot_sketches: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]

    with torch.no_grad():
        s_in = torch.tensor(sink_ids, dtype=torch.long, device=dev)
        s_pos = torch.arange(len(sink_ids), dtype=torch.long, device=dev)
        h_s = inner.embed_tokens(s_in)
        res_s = None
        for layer in layers:
            sa = layer.self_attn
            if res_s is None:
                res_s = h_s
                norm_s = layer.input_layernorm(h_s)
            else:
                norm_s, res_s = layer.input_layernorm(h_s, res_s)
            qkv_s = sa.qkv_proj(norm_s)
            qs, ks, vs = qkv_s.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
            if getattr(sa, "q_norm", None) is not None and getattr(sa, "k_norm", None) is not None:
                qs = sa.q_norm(qs.view(-1, h_q, d)).view(qs.shape)
                ks = sa.k_norm(ks.view(-1, h_kv, d)).view(ks.shape)
            qs_rot, ks_rot = sa.rotary_emb(s_pos, qs.clone(), ks.clone())
            sk_t = ks_rot.view(len(sink_ids), h_kv, d).permute(1, 0, 2).to(torch.bfloat16).contiguous()
            sv_t = vs.view(len(sink_ids), h_kv, d).permute(1, 0, 2).to(torch.bfloat16).contiguous()
            sink_ks.append(sk_t)
            sink_vs.append(sv_t)
            comp_accum.append(
                CompiledWindowedWeightLayer(
                    h_q, h_kv, d, inv_freq, sk_t, sv_t,
                    max_windows=max(24, n_win + 4),
                    max_total_neurons_per_layer=max(49152, n_win * h_kv * int(window_size)),
                    lag_cap=32768,
                    use_true_window_spans=True,
                    device=dev,
                )
            )
            # Causal self-attention on sink tokens
            q4 = qs_rot.view(1, len(sink_ids), h_q, d).transpose(1, 2)
            k4 = ks_rot.view(1, len(sink_ids), h_kv, d).transpose(1, 2).repeat_interleave(gqa, dim=1)
            v4 = vs.view(1, len(sink_ids), h_kv, d).transpose(1, 2).repeat_interleave(gqa, dim=1)
            att_s = F.scaled_dot_product_attention(q4, k4, v4, is_causal=True).transpose(1, 2).reshape(len(sink_ids), h_q * d)
            o_s = sa.o_proj(att_s)
            norm_m, res_s = layer.post_attention_layernorm(o_s, res_s)
            h_s = layer.mlp(norm_m)

    rng_g = torch.Generator(device=dev)
    rng_g.manual_seed(int(seed))
    cur_clock = len(sink_ids)
    per_win_secs: list[float] = []

    for w_ids in win_id_lists:
        t_w = len(w_ids)
        end_clock = cur_clock + t_w
        comb = w_ids + list(echo_bridge_ids) + w_ids + list(generic_q_ids)
        tot_len = len(comb)
        n_echo = tot_len - t_w

        if dev.type == "cuda":
            torch.cuda.current_stream(dev).synchronize()
        t_w0 = _time.perf_counter()

        inp_t = torch.tensor(comb, dtype=torch.long, device=dev)
        pos_t = torch.arange(cur_clock, cur_clock + tot_len, dtype=torch.long, device=dev)
        pos_c_1d = torch.arange(cur_clock, end_clock, dtype=torch.long, device=dev)
        u_c_1d = torch.arange(t_w, dtype=torch.int32, device=dev)
        pos_e_1d = torch.arange(end_clock, cur_clock + tot_len, dtype=torch.long, device=dev)
        u_e_1d = torch.arange(n_echo, dtype=torch.int32, device=dev).clamp(max=64)

        probe_p1 = torch.randint(2, 128, (n_echo,), generator=rng_g, device=dev, dtype=torch.long) + end_clock
        probe_p2 = torch.randint(128, 3072, (n_echo,), generator=rng_g, device=dev, dtype=torch.long) + end_clock
        probe_p3 = torch.randint(3072, 10240, (n_echo,), generator=rng_g, device=dev, dtype=torch.long) + end_clock

        with torch.no_grad():
            ang_e = (-float(end_clock)) * inv_freq
            cos_neg_e = torch.cat([ang_e.cos(), ang_e.cos()], dim=-1)
            sin_neg_e = torch.cat([ang_e.sin(), ang_e.sin()], dim=-1)
            h_cur = inner.embed_tokens(inp_t)
            res_cur = None

        for l_i, layer in enumerate(layers):
            sa = layer.self_attn
            comp_mod = comp_accum[l_i]
            with torch.no_grad():
                if res_cur is None:
                    res_cur = h_cur
                    normed = layer.input_layernorm(h_cur)
                else:
                    normed, res_cur = layer.input_layernorm(h_cur, res_cur)

                qkv = sa.qkv_proj(normed)
                q_raw, k_raw, v_raw = qkv.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
                if getattr(sa, "q_norm", None) is not None and getattr(sa, "k_norm", None) is not None:
                    q_raw = sa.q_norm(q_raw.view(-1, h_q, d)).view(q_raw.shape)
                    k_raw = sa.k_norm(k_raw.view(-1, h_kv, d)).view(k_raw.shape)

                q_rot_flat, k_rot_flat = sa.rotary_emb(pos_t, q_raw.clone(), k_raw.clone())
                q_rot_4d = q_rot_flat.view(1, tot_len, h_q, d).transpose(1, 2)
                k_rot_4d = k_rot_flat.view(1, tot_len, h_kv, d).transpose(1, 2)
                v_4d = v_raw.view(1, tot_len, h_kv, d).transpose(1, 2)

                k_win = k_rot_4d[0, :, :t_w, :].float()
                v_win = v_4d[0, :, :t_w, :].float()

                q_echo_3d = q_raw[t_w:].view(n_echo, h_q, d)
                u_step = max(1, n_echo // 64)
                my_usk = q_echo_3d[::u_step][:64].permute(1, 0, 2).contiguous()

                qr1 = _rotate_delta_pytorch(q_echo_3d, probe_p1.float(), inv_freq)
                qr2 = _rotate_delta_pytorch(q_echo_3d, probe_p2.float(), inv_freq)
                qr3 = _rotate_delta_pytorch(q_echo_3d, probe_p3.float(), inv_freq)
                q_list = [
                    qr1.permute(1, 0, 2).float(),
                    qr2.permute(1, 0, 2).float(),
                    qr3.permute(1, 0, 2).float(),
                ]
                if unrot_sketches[l_i]:
                    off_u = torch.cat(unrot_sketches[l_i], dim=1)  # [h_q, n_off, d]
                    n_off = int(off_u.shape[1])
                    po = torch.randint(2, 6144, (n_off,), generator=rng_g, device=dev, dtype=torch.long) + end_clock
                    qro = _rotate_delta_pytorch(off_u.permute(1, 0, 2), po.float(), inv_freq)
                    q_list.append(qro.permute(1, 0, 2).float())

                q_cat = torch.cat(q_list, dim=1).view(h_kv, gqa * sum(int(x.shape[1]) for x in q_list), d)
                tot_q = int(q_cat.shape[1])
                perm = torch.randperm(tot_q, generator=rng_g, device=dev)
                n_vl = min(512, max(64, tot_q // 6))
                n_tr = min(int(max_train_probes), tot_q - n_vl)
                q_tr_b = q_cat.index_select(1, perm[:n_tr])
                q_vl_b = q_cat.index_select(1, perm[n_tr : n_tr + n_vl])
                q_vl_b = q_vl_b + torch.randn(q_vl_b.shape, generator=rng_g, device=dev, dtype=q_vl_b.dtype) * (0.05 * q_vl_b.std(dim=(1, 2), keepdim=True))
                sk_stack = q_tr_b[:, :48, :].clone()

            wk_canon, wb_heads, wv_heads, _ = seal_window_layer_batched_omp_fast(
                k_win, v_win, q_tr_b, q_vl_b, cos_neg_e, sin_neg_e,
                rel_error_tol=rel_error_tol,
                candidate_ratios=candidate_ratios,
                polish_steps=polish_steps,
            )

            with torch.no_grad():
                qc_3d = q_rot_4d[0, :, :t_w, :].permute(1, 0, 2).contiguous()
                mu_p_3d, lse_p_2d = comp_mod.forward_fused(qc_3d, pos_c_1d, u_c_1d, has_active_live_tail=False, sm_scale=sa.scaling)
                mu_prev = mu_p_3d.permute(1, 0, 2).unsqueeze(0).float()
                ell_prev = lse_p_2d.permute(1, 0).unsqueeze(0).unsqueeze(-1).float()
                attn_c = combine_neural_field_with_live_kv(
                    q_rot_4d[:, :, :t_w, :], mu_prev, ell_prev, k_rot_4d[:, :, :t_w, :], v_4d[:, :, :t_w, :],
                    is_causal_local=True, scale=sa.scaling,
                )

                sl_l = PackedLayerWeightSlice.from_head_lists(
                    1, cur_clock, end_clock, wk_canon, wb_heads, wv_heads, sk_stack, unrot_q_sketch=my_usk
                )
                comp_mod.append_packed_window(sl_l)
                per_layer_slices[l_i].append(sl_l)
                unrot_sketches[l_i].append(my_usk)

                qe_3d = q_rot_4d[0, :, t_w:, :].permute(1, 0, 2).contiguous()
                mu_n_3d, lse_n_2d = comp_mod.forward_fused(qe_3d, pos_e_1d, u_e_1d, has_active_live_tail=False, sm_scale=sa.scaling)
                mu_now = mu_n_3d.permute(1, 0, 2).unsqueeze(0).float()
                ell_now = lse_n_2d.permute(1, 0).unsqueeze(0).unsqueeze(-1).float()
                attn_e = combine_neural_field_with_live_kv(
                    q_rot_4d[:, :, t_w:, :], mu_now, ell_now, k_rot_4d[:, :, t_w:, :], v_4d[:, :, t_w:, :],
                    is_causal_local=True, scale=sa.scaling,
                )
                attn_both = torch.cat([attn_c, attn_e], dim=2).transpose(1, 2).contiguous().reshape(tot_len, h_q * d)
                o_all = sa.o_proj(attn_both)
                norm_m, res_cur = layer.post_attention_layernorm(o_all, res_cur)
                h_cur = layer.mlp(norm_m)

        if dev.type == "cuda":
            torch.cuda.current_stream(dev).synchronize()
        per_win_secs.append(round(_time.perf_counter() - t_w0, 2))
        cur_clock = end_clock

    return (
        WindowedExpFieldReceipt(
            num_layers=n_layers,
            num_q_heads=h_q,
            num_kv_heads=h_kv,
            head_dim=d,
            logical_tokens=len(prefix_token_ids),
            window_size=int(window_size),
            per_layer_sink_k=sink_ks,
            per_layer_sink_v=sink_vs,
            per_layer_slices=per_layer_slices,
        ),
        per_win_secs,
    )


def _move_windowed_receipt_to_device(rec: WindowedExpFieldReceipt, device: torch.device | str) -> WindowedExpFieldReceipt:
    dev = torch.device(device)
    sk = [t.detach().to(dev, non_blocking=True).contiguous() for t in rec.per_layer_sink_k]
    sv = [t.detach().to(dev, non_blocking=True).contiguous() for t in rec.per_layer_sink_v]
    sls_all: list[list[PackedLayerWeightSlice]] = []
    for l_sls in rec.per_layer_slices:
        sls_all.append(
            [
                PackedLayerWeightSlice(
                    level=s.level,
                    start_clock_pos=s.start_clock_pos,
                    end_clock_pos=s.end_clock_pos,
                    head_widths=s.head_widths,
                    head_offsets=s.head_offsets,
                    wk_int8=s.wk_int8.detach().to(dev, non_blocking=True).contiguous(),
                    wk_scale=s.wk_scale.detach().to(dev, non_blocking=True).contiguous(),
                    wk_col_scale=s.wk_col_scale.detach().to(dev, non_blocking=True).contiguous(),
                    wv_int8=s.wv_int8.detach().to(dev, non_blocking=True).contiguous(),
                    wv_scale=s.wv_scale.detach().to(dev, non_blocking=True).contiguous(),
                    wv_col_scale=s.wv_col_scale.detach().to(dev, non_blocking=True).contiguous(),
                    b_ell_fp16=s.b_ell_fp16.detach().to(dev, non_blocking=True).contiguous(),
                    probe_sketch_fp16=s.probe_sketch_fp16.detach().to(dev, non_blocking=True).contiguous(),
                    unrot_q_sketch_fp16=None,
                )
                for s in l_sls
            ]
        )
    return WindowedExpFieldReceipt(
        num_layers=rec.num_layers,
        num_q_heads=rec.num_q_heads,
        num_kv_heads=rec.num_kv_heads,
        head_dim=rec.head_dim,
        logical_tokens=rec.logical_tokens,
        window_size=rec.window_size,
        per_layer_sink_k=sk,
        per_layer_sink_v=sv,
        per_layer_slices=sls_all,
    )


def save_windowed_receipt_to_l3(
    l3_dir: str | os.PathLike,
    key: str,
    prefix_tokens: Sequence[int],
    receipt: WindowedExpFieldReceipt,
) -> "os.PathLike":
    import hashlib
    import io
    import json
    from pathlib import Path

    out_dir = Path(l3_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    key_hash = hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:32]
    pt_path = out_dir / f"win_exp_{key_hash}.pt"
    meta_path = out_dir / f"win_exp_{key_hash}.json"

    cpu_rec = _move_windowed_receipt_to_device(receipt, "cpu")
    payload = {
        "format": "hayate_windowed_exp_field_v1",
        "key": str(key),
        "prefix_tokens": [int(t) for t in prefix_tokens],
        "num_layers": int(cpu_rec.num_layers),
        "num_q_heads": int(cpu_rec.num_q_heads),
        "num_kv_heads": int(cpu_rec.num_kv_heads),
        "head_dim": int(cpu_rec.head_dim),
        "logical_tokens": int(cpu_rec.logical_tokens),
        "window_size": int(cpu_rec.window_size),
        "sink_k": cpu_rec.per_layer_sink_k,
        "sink_v": cpu_rec.per_layer_sink_v,
        "slices": [
            [
                {
                    "level": int(s.level),
                    "start_clock_pos": int(s.start_clock_pos),
                    "end_clock_pos": int(s.end_clock_pos),
                    "head_widths": tuple(int(x) for x in s.head_widths),
                    "head_offsets": tuple(int(x) for x in s.head_offsets),
                    "wk_int8": s.wk_int8,
                    "wk_scale": s.wk_scale,
                    "wk_col_scale": s.wk_col_scale,
                    "wv_int8": s.wv_int8,
                    "wv_scale": s.wv_scale,
                    "wv_col_scale": s.wv_col_scale,
                    "b_ell_fp16": s.b_ell_fp16,
                    "probe_sketch_fp16": s.probe_sketch_fp16,
                }
                for s in l_sls
            ]
            for l_sls in cpu_rec.per_layer_slices
        ],
    }
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    pt_path.write_bytes(raw)
    meta_path.write_text(
        json.dumps(
            {
                "key": str(key),
                "pt_file": pt_path.name,
                "sha256": sha,
                "num_tokens": len(prefix_tokens),
                "head64": [int(t) for t in list(prefix_tokens)[:64]],
                "window_size": int(cpu_rec.window_size),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return pt_path


def load_windowed_receipt_from_l3(pt_path: str | os.PathLike) -> tuple[str, tuple[int, ...], WindowedExpFieldReceipt]:
    import hashlib
    import io
    import json
    from pathlib import Path

    p = Path(pt_path)
    meta_p = p.with_suffix(".json")
    raw = p.read_bytes()
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        expected = str(meta.get("sha256", ""))
        actual = hashlib.sha256(raw).hexdigest()
        if expected and actual != expected:
            raise ValueError(f"SHA256 integrity mismatch on L3 pure-weight receipt {p}: expected {expected}, got {actual}")
    data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    if data.get("format") != "hayate_windowed_exp_field_v1":
        raise ValueError(f"Unsupported L3 pure-weight format in {p}")
    slices_all: list[list[PackedLayerWeightSlice]] = []
    for l_sls in data["slices"]:
        slices_all.append(
            [
                PackedLayerWeightSlice(
                    level=int(s["level"]),
                    start_clock_pos=int(s["start_clock_pos"]),
                    end_clock_pos=int(s["end_clock_pos"]),
                    head_widths=tuple(int(x) for x in s["head_widths"]),
                    head_offsets=tuple(int(x) for x in s["head_offsets"]),
                    wk_int8=s["wk_int8"],
                    wk_scale=s["wk_scale"],
                    wk_col_scale=s["wk_col_scale"],
                    wv_int8=s["wv_int8"],
                    wv_scale=s["wv_scale"],
                    wv_col_scale=s["wv_col_scale"],
                    b_ell_fp16=s["b_ell_fp16"],
                    probe_sketch_fp16=s["probe_sketch_fp16"],
                    unrot_q_sketch_fp16=None,
                )
                for s in l_sls
            ]
        )
    rec = WindowedExpFieldReceipt(
        num_layers=int(data["num_layers"]),
        num_q_heads=int(data["num_q_heads"]),
        num_kv_heads=int(data["num_kv_heads"]),
        head_dim=int(data["head_dim"]),
        logical_tokens=int(data["logical_tokens"]),
        window_size=int(data["window_size"]),
        per_layer_sink_k=list(data["sink_k"]),
        per_layer_sink_v=list(data["sink_v"]),
        per_layer_slices=slices_all,
    )
    return str(data["key"]), tuple(int(t) for t in data["prefix_tokens"]), rec


@torch.no_grad()
def verify_windowed_receipt_attention_kl(
    kv_cache: torch.Tensor,
    block_ids: Sequence[int],
    num_tokens: int,
    inv_freq: torch.Tensor,
    receipt: WindowedExpFieldReceipt,
    *,
    max_probe_kl_bits: float = 0.90,
    num_probes: int = 16,
) -> tuple[bool, float]:
    """Stage-3 Micro-Probe Attention Output & LogSumExp Circuit Breaker for O(W) Pure-Weight Receipts.

    Compares the compiled `O(W)` pure-weight field against exact uncompressed L1 post-RoPE KV on the sharpest
    high-norm key probes across sampled layers `(0, L//2, L-1)`. Aborts archival if relative attention distortion
    exceeds `max_probe_kl_bits`.
    """
    from tinyvllm.lora.l1_eviction_archiver import extract_post_rope_kv_from_paged_cache

    with torch.inference_mode(False):
        k_layers, v_layers = extract_post_rope_kv_from_paged_cache(kv_cache, list(block_ids), int(num_tokens))
        n_layers = len(k_layers)
        sample_layers = sorted({0, n_layers // 2, max(0, n_layers - 1)})
        dev = kv_cache.device
        inv_f = inv_freq.to(device=dev, dtype=torch.float32).contiguous()
        h_q = int(receipt.num_q_heads)
        h_kv = int(receipt.num_kv_heads)
        gqa = max(1, h_q // h_kv)
        d = int(receipt.head_dim)
        sm_scale = 1.0 / math.sqrt(float(d))

        dist_vals: list[float] = []
        for l_idx in sample_layers:
            kl = k_layers[l_idx].float()  # [H_kv, T, D]
            vl = v_layers[l_idx].float()
            t_len = int(kl.shape[1])
            m_pr = min(int(num_probes), t_len)
            norms = kl.norm(dim=-1)  # [H_kv, T]
            top_idx = norms.topk(m_pr, dim=-1).indices  # [H_kv, M]
            # Construct sharp aligned queries in post-RoPE space at position `t_len + u`
            k_sel = torch.gather(kl, 1, top_idx.unsqueeze(-1).expand(h_kv, m_pr, d))  # [H_kv, M, D]
            q_post_kv = F.normalize(k_sel, p=2, dim=-1) * (math.sqrt(float(d)) * 1.25)  # [H_kv, M, D]
            # Exact full-KV output on `q_post_kv`
            logits_full = torch.bmm(q_post_kv, kl.transpose(1, 2)) * sm_scale  # [H_kv, M, T]
            p_full = torch.softmax(logits_full, dim=-1)
            o_full = torch.bmm(p_full, vl).repeat_interleave(gqa, dim=0)  # [H_q, M, D]

            # Pure-weight output: note `CompiledWindowedWeightLayer` unrotates `q_rot` by `q_pos` then rotates by lag!
            # At `q_pos = t_len`, `u_loc = 0`, `lag_w = t_len - end_w`, so `q_rot` at global clock `t_len` matches `q_post_kv`!
            q_rot_3d = q_post_kv.repeat_interleave(gqa, dim=0).permute(1, 0, 2).to(torch.bfloat16).contiguous()  # [M, H_q, D]
            comp = CompiledWindowedWeightLayer(
                h_q,
                h_kv,
                d,
                inv_f,
                receipt.per_layer_sink_k[l_idx].to(dev),
                receipt.per_layer_sink_v[l_idx].to(dev),
                max_windows=max(8, len(receipt.per_layer_slices[l_idx]) + 2),
                max_total_neurons_per_layer=max(4096, sum(int(s.wk_int8.shape[0]) for s in receipt.per_layer_slices[l_idx]) + 64),
                lag_cap=max(32768, t_len + 64),
                use_true_window_spans=True,
                device=dev,
            )
            for sl in receipt.per_layer_slices[l_idx]:
                sl_dev = PackedLayerWeightSlice(
                    level=sl.level,
                    start_clock_pos=sl.start_clock_pos,
                    end_clock_pos=sl.end_clock_pos,
                    head_widths=sl.head_widths,
                    head_offsets=sl.head_offsets,
                    wk_int8=sl.wk_int8.to(dev),
                    wk_scale=sl.wk_scale.to(dev),
                    wk_col_scale=sl.wk_col_scale.to(dev),
                    wv_int8=sl.wv_int8.to(dev),
                    wv_scale=sl.wv_scale.to(dev),
                    wv_col_scale=sl.wv_col_scale.to(dev),
                    b_ell_fp16=sl.b_ell_fp16.to(dev),
                    probe_sketch_fp16=sl.probe_sketch_fp16.to(dev),
                )
                comp.append_packed_window(sl_dev)
            q_pos = torch.full((m_pr,), t_len, dtype=torch.long, device=dev)
            u_z = torch.zeros((m_pr,), dtype=torch.int32, device=dev)
            o_pure_3d, _ = comp.forward_fused(q_rot_3d, q_pos, u_z, has_active_live_tail=False, sm_scale=sm_scale)
            o_pure = o_pure_3d.permute(1, 0, 2).float()  # [H_q, M, D]

            rel_mse = float((o_pure - o_full).square().sum().item() / max(float(o_full.square().sum().item()), 1e-8))
            dist_vals.append(rel_mse)

        mean_dist = float(sum(dist_vals) / max(1, len(dist_vals)))
        return (mean_dist <= float(max_probe_kl_bits)), mean_dist


@dataclass
class ArchivedWindowedWeightEntry:
    key: str
    prefix_tokens: tuple[int, ...]
    head64: tuple[int, ...]
    num_tokens: int
    l0_slot_id: int = 0
    cpu_backup: WindowedExpFieldReceipt | None = None
    archive_compile_seconds: float = 0.0
    hit_count: int = 0
    segment_tokens_used: int = 2000
    l3_path: str | None = None


def _tp_world_size_safe() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size())
    except Exception:
        pass
    return 1


def _can_run_true_q_echo_on_model(model: nn.Module) -> bool:
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "embed_tokens") or not hasattr(inner, "layers") or len(inner.layers) == 0:
        return False
    l0 = inner.layers[0]
    sa0 = getattr(l0, "self_attn", None)
    if sa0 is None or not hasattr(sa0, "qkv_proj") or not hasattr(sa0, "rotary_emb") or not hasattr(sa0, "o_proj"):
        return False
    for mod in model.modules():
        if getattr(mod, "prefix_lora_pool", None) is not None:
            return False
    return True


class WindowedExpFieldL1EvictionArchiver:
    """Online Zero-SVD, Zero-Directory L1-Eviction -> Windowed Pure-Weight Archiver for HayateLLM.

    Drop-in compatible with `cpp_fast_scheduler.py` (`archive_victim_from_kv_cache` + `match_and_promote_if_needed`):
      - Runs Turbo Echo True-Q compilation on single-rank CausalLM instances (`use_true_q_echo=True`) and lockstep
        zero-forward KV shard compilation under `TP > 1`;
      - Supports Stage-3 micro-probe KL/MSE circuit-breaker fallback (`enable_kl_circuit_breaker`) and SHA256-verified
        `L3` NVMe disk persistence (`l3_cache_dir`) across restarts.
    """

    def __init__(
        self,
        *,
        max_l0_slots: int,
        max_l2_entries: int = 256,
        min_archive_tokens: int = 4096,
        keep_tail_tokens: int = 48,
        sink_tokens: int = 4,
        window_size: int = 2000,
        neurons_per_window_head: int = 384,
        polish_steps: int = 8,
        use_omp: bool = True,
        adaptive_head_ratios: bool = True,
        use_true_q_echo: bool = True,
        enable_kl_circuit_breaker: bool = False,
        max_probe_kl_bits: float = 0.90,
        l3_cache_dir: str | None = None,
        async_background: bool = False,
        min_reuse_hits: int = 1,
        high_watermark_ratio: float = 0.65,
    ) -> None:
        from collections import OrderedDict
        import json
        from pathlib import Path
        import queue
        import threading

        self.max_l0_slots = int(max_l0_slots)
        self.max_l2_entries = max(int(max_l2_entries), int(max_l0_slots))
        self.min_archive_tokens = int(min_archive_tokens)
        self.keep_tail_tokens = int(keep_tail_tokens)
        self.sink_tokens = int(sink_tokens)
        self.window_size = int(window_size)
        self.neurons_per_window_head = int(neurons_per_window_head)
        self.polish_steps = int(polish_steps)
        self.use_omp = bool(use_omp)
        self.adaptive_head_ratios = bool(adaptive_head_ratios)
        self.use_true_q_echo = bool(use_true_q_echo)
        self.max_probe_kl_bits = float(max_probe_kl_bits)
        self.l3_cache_dir = str(l3_cache_dir) if l3_cache_dir else None
        self.min_reuse_hits = int(min_reuse_hits)
        self.high_watermark_ratio = float(high_watermark_ratio)

        # Compatibility flags checked by `cpp_fast_scheduler.py`
        self.async_background: bool = bool(async_background)
        self.enable_online_stage1_gate: bool = False
        self.adaptive_svd_gate: bool = False
        self.enable_kl_circuit_breaker: bool = bool(enable_kl_circuit_breaker)
        self.segment_tokens: int = int(window_size)

        self._lock = threading.Lock()
        self._bg_cv = threading.Condition(self._lock)
        self._bg_queue: queue.Queue = queue.Queue()
        self._bg_thread: threading.Thread | None = None
        self._bg_stream = None
        self._inflight_count: int = 0
        self._completed_unpins: list[list[int]] = []

        self._store: OrderedDict[str, ArchivedWindowedWeightEntry] = OrderedDict()
        self._free_l0_slots: list[int] = list(range(1, self.max_l0_slots + 1))
        self._l0_lru_slots: OrderedDict[int, str] = OrderedDict()
        self.stats: dict[str, float | int] = {
            "l1_eviction_archives": 0,
            "async_bg_archives": 0,
            "true_q_echo_compiles": 0,
            "kl_circuit_breaker_trips": 0,
            "l3_saves": 0,
            "l3_reloads": 0,
            "l0_direct_hits": 0,
            "l2_to_l0_wakeups": 0,
            "l1_hot_bypasses": 0,
            "total_archive_seconds": 0.0,
            "total_wakeup_ms": 0.0,
        }

        if self.l3_cache_dir is not None:
            l3_p = Path(self.l3_cache_dir)
            if l3_p.is_dir():
                for meta_f in sorted(l3_p.glob("win_exp_*.json")):
                    try:
                        meta = json.loads(meta_f.read_text(encoding="utf-8"))
                        pt_f = l3_p / str(meta["pt_file"])
                        if pt_f.exists():
                            k_m = str(meta["key"])
                            h64 = tuple(int(x) for x in meta.get("head64", []))
                            self._store[k_m] = ArchivedWindowedWeightEntry(
                                key=k_m,
                                prefix_tokens=(),
                                head64=h64,
                                num_tokens=int(meta["num_tokens"]),
                                l0_slot_id=0,
                                cpu_backup=None,
                                segment_tokens_used=int(meta.get("window_size", self.window_size)),
                                l3_path=str(pt_f),
                            )
                    except Exception:
                        continue

    def _ensure_bg_worker(self) -> None:
        import threading

        with self._lock:
            if self._bg_thread is not None and self._bg_thread.is_alive():
                return
            t = threading.Thread(target=self._bg_worker_loop, name="hayate-windowed-bg-archiver", daemon=True)
            self._bg_thread = t
            t.start()

    def _bg_worker_loop(self) -> None:
        while True:
            job = self._bg_queue.get()
            if job is None:
                break
            try:
                self._run_bg_job(job)
            finally:
                with self._bg_cv:
                    self._inflight_count = max(0, self._inflight_count - 1)
                    self._completed_unpins.append(list(job["block_ids"]))
                    self._bg_cv.notify_all()

    def _compile_job_receipt(
        self,
        *,
        kv_cache: torch.Tensor,
        block_ids: list[int] | tuple[int, ...],
        num_tokens: int,
        model: nn.Module,
        num_q_heads: int,
        prefix_tokens: Sequence[int] | None = None,
    ) -> tuple[WindowedExpFieldReceipt | None, float, int]:
        import time as _time

        pools: list[MultiSlotWindowedExpFieldPool] | None = getattr(model, "_windowed_exp_field_pools", None)
        if not pools:
            raise RuntimeError("WindowedExpFieldL1EvictionArchiver requires windowed_exp_field_mode=True on model")
        inv_freq = pools[0].inv_freq
        max_win_cap = int(pools[0].max_windows)
        max_m_cap = int(pools[0].cap_m)
        q_sketches = [p._paged_q_sketch for p in pools]
        has_sketches = any(s is not None for s in q_sketches)

        body_est = max(1, int(num_tokens) - self.sink_tokens)
        eff_win_sz = max(int(self.window_size), (body_est + max_win_cap - 1) // max_win_cap)
        n_win_est = max(1, (body_est + eff_win_sz - 1) // eff_win_sz)
        eff_neurons = min(int(self.neurons_per_window_head), max_m_cap // n_win_est)

        t0 = _time.perf_counter()
        can_echo = (
            self.use_true_q_echo
            and not has_sketches
            and prefix_tokens is not None
            and len(prefix_tokens) >= int(num_tokens)
            and _tp_world_size_safe() == 1
            and _can_run_true_q_echo_on_model(model)
        )
        if can_echo:
            with torch.inference_mode(False):
                pt_list = [int(t) for t in prefix_tokens[: int(num_tokens)]]
                bridge_ids = pt_list[: min(8, len(pt_list))]
                # Sample diverse query anchor tokens across the document tail/middle (tokenizer-agnostic!)
                step_g = max(1, len(pt_list) // 96)
                gen_q_ids = pt_list[::step_g][:96]
                r_cap = min(0.85, max(0.05, float(eff_neurons) / float(max(1, eff_win_sz))))
                receipt, _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                    model,
                    pt_list,
                    echo_bridge_ids=bridge_ids,
                    generic_q_ids=gen_q_ids,
                    sink_tokens=self.sink_tokens,
                    window_size=eff_win_sz,
                    candidate_ratios=(r_cap,),
                    rel_error_tol=0.0,
                    polish_steps=self.polish_steps,
                    max_train_probes=2048,
                )
            with self._lock:
                self.stats["true_q_echo_compiles"] = int(self.stats["true_q_echo_compiles"]) + 1
        else:
            receipt = compile_paged_l1_kv_to_windowed_exp_field(
                kv_cache,
                block_ids,
                int(num_tokens),
                num_q_heads=int(num_q_heads),
                inv_freq=inv_freq,
                pre_rope_q_sketches=(q_sketches if has_sketches else None),
                sink_tokens=self.sink_tokens,
                window_size=eff_win_sz,
                neurons_per_window_head=eff_neurons,
                polish_steps=self.polish_steps,
                use_omp=self.use_omp,
                adaptive_head_ratios=self.adaptive_head_ratios,
            )

        if self.enable_kl_circuit_breaker:
            kl_ok, _ = verify_windowed_receipt_attention_kl(
                kv_cache,
                block_ids,
                int(num_tokens),
                inv_freq,
                receipt,
                max_probe_kl_bits=self.max_probe_kl_bits,
            )
            if not kl_ok:
                del receipt
                with self._lock:
                    self.stats["kl_circuit_breaker_trips"] = int(self.stats["kl_circuit_breaker_trips"]) + 1
                return None, (_time.perf_counter() - t0), eff_win_sz

        return receipt, (_time.perf_counter() - t0), eff_win_sz

    def _persist_l3_if_enabled(self, key: str, prefix_tokens: tuple[int, ...], receipt: WindowedExpFieldReceipt) -> str | None:
        if self.l3_cache_dir is None:
            return None
        pt_p = save_windowed_receipt_to_l3(self.l3_cache_dir, key, prefix_tokens, receipt)
        with self._lock:
            self.stats["l3_saves"] = int(self.stats["l3_saves"]) + 1
        return str(pt_p)

    def _run_bg_job(self, job: dict) -> None:
        import time as _time

        k_str = str(job["key"])
        kv_cache: torch.Tensor = job["kv_cache"]
        model: nn.Module = job["model"]
        reserved_slot: int = int(job["reserved_slot"])
        fg_ev = job.get("fg_ready_event")
        pt_tup = tuple(int(t) for t in job["prefix_tokens"][: int(job["num_tokens"])])

        t0 = _time.perf_counter()
        if kv_cache.is_cuda:
            if self._bg_stream is None:
                self._bg_stream = torch.cuda.Stream(device=kv_cache.device)
            if fg_ev is not None:
                self._bg_stream.wait_event(fg_ev)
            with torch.cuda.stream(self._bg_stream):
                receipt, _, eff_win_sz = self._compile_job_receipt(
                    kv_cache=kv_cache,
                    block_ids=job["block_ids"],
                    num_tokens=job["num_tokens"],
                    model=model,
                    num_q_heads=job["num_q_heads"],
                    prefix_tokens=pt_tup,
                )
                if receipt is None:
                    if reserved_slot > 0:
                        with self._lock:
                            if reserved_slot not in self._free_l0_slots:
                                self._free_l0_slots.insert(0, reserved_slot)
                    return
                if reserved_slot > 0:
                    load_windowed_receipt_into_slot(model, reserved_slot, receipt)
                need_cpu = reserved_slot == 0 or self.max_l2_entries > self.max_l0_slots or self.l3_cache_dir is not None
                cpu_bak = _move_windowed_receipt_to_device(receipt, "cpu") if need_cpu else None
                del receipt
                done_ev = torch.cuda.Event()
                done_ev.record(self._bg_stream)
            done_ev.synchronize()
        else:
            receipt, _, eff_win_sz = self._compile_job_receipt(
                kv_cache=kv_cache,
                block_ids=job["block_ids"],
                num_tokens=job["num_tokens"],
                model=model,
                num_q_heads=job["num_q_heads"],
                prefix_tokens=pt_tup,
            )
            if receipt is None:
                if reserved_slot > 0:
                    with self._lock:
                        if reserved_slot not in self._free_l0_slots:
                            self._free_l0_slots.insert(0, reserved_slot)
                return
            if reserved_slot > 0:
                load_windowed_receipt_into_slot(model, reserved_slot, receipt)
            need_cpu = reserved_slot == 0 or self.max_l2_entries > self.max_l0_slots or self.l3_cache_dir is not None
            cpu_bak = _move_windowed_receipt_to_device(receipt, "cpu") if need_cpu else None
            del receipt
        dt = _time.perf_counter() - t0
        l3_path = self._persist_l3_if_enabled(k_str, pt_tup, cpu_bak) if cpu_bak is not None else None

        with self._lock:
            if reserved_slot > 0:
                self._l0_lru_slots[reserved_slot] = k_str
            entry = ArchivedWindowedWeightEntry(
                key=k_str,
                prefix_tokens=pt_tup,
                head64=pt_tup[:64],
                num_tokens=int(job["num_tokens"]),
                l0_slot_id=reserved_slot,
                cpu_backup=cpu_bak,
                archive_compile_seconds=dt,
                segment_tokens_used=eff_win_sz,
                l3_path=l3_path,
            )
            self._store[k_str] = entry
            self.stats["l1_eviction_archives"] = int(self.stats["l1_eviction_archives"]) + 1
            self.stats["async_bg_archives"] = int(self.stats["async_bg_archives"]) + 1
            self.stats["total_archive_seconds"] = float(self.stats["total_archive_seconds"]) + dt

    def submit_async_background_victim(
        self,
        *,
        key: str,
        prefix_tokens: list[int] | tuple[int, ...],
        block_ids: list[int] | tuple[int, ...],
        num_tokens: int,
        kv_cache: torch.Tensor,
        model: nn.Module,
        num_q_heads: int,
        rope_theta: float = 1000000.0,
        segment_tokens_override: int | None = None,
    ) -> None:
        k_str = str(key)
        with self._bg_cv:
            if k_str in self._store or int(num_tokens) < self.min_archive_tokens:
                self._completed_unpins.append(list(block_ids))
                return
            while len(self._store) + self._inflight_count >= self.max_l2_entries and self._store:
                _old_k, old_ent = self._store.popitem(last=False)
                if old_ent.l0_slot_id > 0:
                    s_old = old_ent.l0_slot_id
                    self._l0_lru_slots.pop(s_old, None)
                    if s_old not in self._free_l0_slots:
                        self._free_l0_slots.append(s_old)
            reserved_slot = self._free_l0_slots.pop(0) if self._free_l0_slots else 0
            self._inflight_count += 1

        self._ensure_bg_worker()
        fg_ev = None
        if kv_cache.is_cuda:
            fg_ev = torch.cuda.Event()
            fg_ev.record(torch.cuda.current_stream(kv_cache.device))
        self._bg_queue.put(
            {
                "key": k_str,
                "prefix_tokens": list(prefix_tokens),
                "block_ids": list(block_ids),
                "num_tokens": int(num_tokens),
                "kv_cache": kv_cache,
                "model": model,
                "num_q_heads": int(num_q_heads),
                "reserved_slot": reserved_slot,
                "fg_ready_event": fg_ev,
            }
        )

    def drain_completed_unpins(self) -> list[list[int]]:
        with self._lock:
            if not self._completed_unpins:
                return []
            out = list(self._completed_unpins)
            self._completed_unpins.clear()
            return out

    def flush_background_archives(self) -> list[list[int]]:
        with self._bg_cv:
            while self._inflight_count > 0:
                self._bg_cv.wait(timeout=0.05)
            out = list(self._completed_unpins)
            self._completed_unpins.clear()
            return out

    def archive_victim_from_kv_cache(
        self,
        *,
        key: str,
        prefix_tokens: list[int] | tuple[int, ...],
        block_ids: list[int] | tuple[int, ...],
        num_tokens: int,
        kv_cache: torch.Tensor,
        model: nn.Module,
        num_q_heads: int,
        rope_theta: float = 1000000.0,
        segment_tokens_override: int | None = None,
    ) -> ArchivedWindowedWeightEntry | None:
        if self.async_background:
            self.flush_background_archives()
        k_str = str(key)
        with self._lock:
            if k_str in self._store and (self._store[k_str].l0_slot_id > 0 or self._store[k_str].cpu_backup is not None):
                return self._store[k_str]
            if int(num_tokens) < self.min_archive_tokens:
                return None

        pt_tup = tuple(int(t) for t in prefix_tokens[: int(num_tokens)])
        if kv_cache.is_cuda:
            torch.cuda.synchronize(kv_cache.device)
        receipt, dt, eff_win_sz = self._compile_job_receipt(
            kv_cache=kv_cache,
            block_ids=block_ids,
            num_tokens=int(num_tokens),
            model=model,
            num_q_heads=int(num_q_heads),
            prefix_tokens=pt_tup,
        )
        if kv_cache.is_cuda:
            torch.cuda.synchronize(kv_cache.device)
        if receipt is None:
            return None

        need_cpu = self.max_l2_entries > self.max_l0_slots or self.l3_cache_dir is not None or not self._free_l0_slots
        cpu_bak = _move_windowed_receipt_to_device(receipt, "cpu") if need_cpu else None
        l3_path = self._persist_l3_if_enabled(k_str, pt_tup, cpu_bak) if cpu_bak is not None else None

        with self._lock:
            while len(self._store) >= self.max_l2_entries:
                _old_k, old_ent = self._store.popitem(last=False)
                if old_ent.l0_slot_id > 0:
                    s_old = old_ent.l0_slot_id
                    self._l0_lru_slots.pop(s_old, None)
                    if s_old not in self._free_l0_slots:
                        self._free_l0_slots.append(s_old)

            if self._free_l0_slots:
                slot_id = self._free_l0_slots.pop(0)
                load_windowed_receipt_into_slot(model, slot_id, receipt)
                self._l0_lru_slots[slot_id] = k_str
                del receipt
            else:
                slot_id = 0
                if cpu_bak is None:
                    cpu_bak = _move_windowed_receipt_to_device(receipt, "cpu")
                del receipt

            entry = ArchivedWindowedWeightEntry(
                key=k_str,
                prefix_tokens=pt_tup,
                head64=pt_tup[:64],
                num_tokens=int(num_tokens),
                l0_slot_id=slot_id,
                cpu_backup=cpu_bak,
                archive_compile_seconds=dt,
                segment_tokens_used=eff_win_sz,
                l3_path=l3_path,
            )
            self._store[k_str] = entry
            self.stats["l1_eviction_archives"] = int(self.stats["l1_eviction_archives"]) + 1
            self.stats["total_archive_seconds"] = float(self.stats["total_archive_seconds"]) + dt
            return entry

    def match_and_promote_if_needed(
        self,
        prompt_tokens: list[int],
        *,
        model: nn.Module,
        has_live_l1_fn=None,
        on_slot_bound_fn=None,
        on_slot_evicted_fn=None,
        on_graph_expand_fn=None,
    ) -> tuple[list[int], int]:
        import time as _time

        with self._lock:
            p_len = len(prompt_tokens)
            if p_len <= self.min_archive_tokens or not self._store:
                return prompt_tokens, 0
            p_h64 = tuple(int(t) for t in prompt_tokens[:64])
            best_entry: ArchivedWindowedWeightEntry | None = None
            for ent in self._store.values():
                n_t = ent.num_tokens
                if p_len > n_t and n_t > (best_entry.num_tokens if best_entry else 0):
                    if p_h64 == ent.head64:
                        if not ent.prefix_tokens and ent.l3_path is not None:
                            _, loaded_pt, loaded_rec = load_windowed_receipt_from_l3(ent.l3_path)
                            ent.prefix_tokens = loaded_pt
                            ent.cpu_backup = loaded_rec
                            self.stats["l3_reloads"] = int(self.stats["l3_reloads"]) + 1
                        if tuple(int(t) for t in prompt_tokens[:n_t]) == ent.prefix_tokens:
                            best_entry = ent
            if best_entry is None:
                return prompt_tokens, 0

            if has_live_l1_fn is not None and bool(has_live_l1_fn(list(best_entry.prefix_tokens))):
                self.stats["l1_hot_bypasses"] = int(self.stats["l1_hot_bypasses"]) + 1
                return prompt_tokens, 0

            self._store.move_to_end(best_entry.key)
            best_entry.hit_count += 1

            if best_entry.l0_slot_id > 0:
                s_id = best_entry.l0_slot_id
                self._l0_lru_slots.move_to_end(s_id)
                self.stats["l0_direct_hits"] = int(self.stats["l0_direct_hits"]) + 1
                return list(prompt_tokens[best_entry.num_tokens :]), int(s_id)

            if best_entry.cpu_backup is None and best_entry.l3_path is not None:
                _, loaded_pt, loaded_rec = load_windowed_receipt_from_l3(best_entry.l3_path)
                best_entry.prefix_tokens = loaded_pt
                best_entry.cpu_backup = loaded_rec
                self.stats["l3_reloads"] = int(self.stats["l3_reloads"]) + 1

            if best_entry.cpu_backup is None:
                return prompt_tokens, 0

            if self._free_l0_slots:
                s_id = self._free_l0_slots.pop(0)
            else:
                s_id, old_k = self._l0_lru_slots.popitem(last=False)
                old_ent = self._store.get(old_k)
                if old_ent is not None:
                    old_ent.l0_slot_id = 0
                if on_slot_evicted_fn is not None:
                    on_slot_evicted_fn(s_id)

            dev = next(model.parameters()).device
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = _time.perf_counter()
            gpu_rec = _move_windowed_receipt_to_device(best_entry.cpu_backup, dev)
            load_windowed_receipt_into_slot(model, s_id, gpu_rec)
            del gpu_rec
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            swap_ms = (_time.perf_counter() - t0) * 1000.0

            best_entry.l0_slot_id = s_id
            self._l0_lru_slots[s_id] = best_entry.key
            self.stats["l2_to_l0_wakeups"] = int(self.stats["l2_to_l0_wakeups"]) + 1
            self.stats["total_wakeup_ms"] = float(self.stats["total_wakeup_ms"]) + swap_ms
            if on_slot_bound_fn is not None:
                on_slot_bound_fn(s_id, list(best_entry.prefix_tokens))
            return list(prompt_tokens[best_entry.num_tokens :]), int(s_id)

    def force_promote_key_to_slot(
        self,
        key: str,
        *,
        slot_id: int,
        evicted_slot_id: int,
        model: nn.Module,
        new_c_max: int = 0,
    ) -> bool:
        """Deterministic TP worker mirror for CPU L2 -> GPU L0 pure-weight wakeup orchestrated by Rank 0."""
        if self.async_background:
            self.flush_background_archives()
        with self._lock:
            entry = self._store.get(str(key))
            if entry is None:
                return False
            if entry.cpu_backup is None and entry.l3_path is not None:
                _, loaded_pt, loaded_rec = load_windowed_receipt_from_l3(entry.l3_path)
                entry.prefix_tokens = loaded_pt
                entry.cpu_backup = loaded_rec
            if entry.cpu_backup is None:
                return False
            s_id = int(slot_id)
            ev_s = int(evicted_slot_id)
            if ev_s > 0:
                old_k = self._l0_lru_slots.pop(ev_s, None)
                if old_k is not None and old_k in self._store:
                    self._store[old_k].l0_slot_id = 0
            if s_id in self._free_l0_slots:
                self._free_l0_slots.remove(s_id)
            dev = next(model.parameters()).device
            gpu_rec = _move_windowed_receipt_to_device(entry.cpu_backup, dev)
            load_windowed_receipt_into_slot(model, s_id, gpu_rec)
            del gpu_rec
            entry.l0_slot_id = s_id
            self._l0_lru_slots[s_id] = entry.key
            self._l0_lru_slots.move_to_end(s_id)
            self._store.move_to_end(entry.key)
            self.stats["l2_to_l0_wakeups"] = int(self.stats["l2_to_l0_wakeups"]) + 1
            return True


class HybridLatentAndPureWeightPool(nn.Module):
    """CUDA-Graph-safe unified router multiplexing Modality B Thin-Dir (`1..S_thin`) and O(W) Pure-Weight (`> S_thin`)
    inside the exact same `Attention` module and mixed decode/prefill batches!
    """

    def __init__(self, thin_pool: nn.Module, pure_pool: MultiSlotWindowedExpFieldPool, thin_max_slots: int) -> None:
        super().__init__()
        self.thin_pool = thin_pool
        self.pure_pool = pure_pool
        self.thin_max_slots = int(thin_max_slots)

    @property
    def has_any_active_slot(self) -> bool:
        return bool(self.thin_pool.has_any_active_slot or self.pure_pool.has_any_active_slot)

    @has_any_active_slot.setter
    def has_any_active_slot(self, val: bool) -> None:
        self.thin_pool.has_any_active_slot = bool(val)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            modules = self.__dict__.get("_modules")
            if modules and "thin_pool" in modules:
                return getattr(modules["thin_pool"], name)
            raise

    def merge_prefill_varlen(
        self,
        q: torch.Tensor,
        o_loc: torch.Tensor,
        lse_loc: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seq_slot_ids: Sequence[int],
        scale: float,
    ) -> torch.Tensor:
        thin_slots = tuple(int(s) if 0 < int(s) <= self.thin_max_slots else 0 for s in seq_slot_ids)
        pure_slots = tuple((int(s) - self.thin_max_slots) if int(s) > self.thin_max_slots else 0 for s in seq_slot_ids)
        out = o_loc
        if any(s > 0 for s in thin_slots) and self.thin_pool.has_any_active_slot:
            out = self.thin_pool.merge_prefill_varlen(q, out, lse_loc, cu_seqlens_q, thin_slots, scale)
        if any(s > 0 for s in pure_slots) and self.pure_pool.has_any_active_slot:
            out = self.pure_pool.merge_prefill_varlen(q, out, lse_loc, cu_seqlens_q, pure_slots, scale)
        return out

    def merge_decode_cudagraph_safe(
        self,
        q: torch.Tensor,
        o_loc: torch.Tensor,
        lse_loc: torch.Tensor,
        slot_ids: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        # Pure tensor-masked slot routing: ALWAYS record both kernels into static CUDA Graphs!
        # Inactive rows (`slot <= 0`) pass `o_loc` through untouched inside each Triton kernel.
        thin_ids = torch.where(slot_ids <= self.thin_max_slots, slot_ids, torch.zeros_like(slot_ids))
        pure_ids = torch.clamp(slot_ids - self.thin_max_slots, min=0)
        out = self.thin_pool.merge_decode_cudagraph_safe(q, o_loc, lse_loc, thin_ids, scale)
        out = self.pure_pool.merge_decode_cudagraph_safe(q, out, lse_loc, pure_ids, scale)
        return out


def install_hybrid_thin_and_pure_weight_pools(
    model: nn.Module,
    *,
    thin_max_slots: int,
    pure_max_slots: int,
    layer_group_size: int = 3,
    num_blocks_per_group: int = 128,
    block_size: int = 256,
    max_blocks_per_slot: int = 32,
    max_rank: int = 640,
    max_segments_per_slot: int = 12,
    max_windows_per_slot: int = 8,
    max_neurons_per_slot_head: int = 4096,
    hf_config=None,
) -> list[HybridLatentAndPureWeightPool]:
    from tinyvllm.layers.attention import Attention
    from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools

    install_paged_latent_index_weight_pools(
        model,
        max_slots=int(thin_max_slots),
        layer_group_size=int(layer_group_size),
        num_blocks_per_group=int(num_blocks_per_group),
        block_size=int(block_size),
        max_blocks_per_slot=int(max_blocks_per_slot),
        max_rank=int(max_rank),
        max_segments_per_slot=int(max_segments_per_slot),
    )
    attn_mods = [m for _, m in model.named_modules() if isinstance(m, Attention)]
    thin_layer_pools = [attn.latent_weight_pool for attn in attn_mods]
    pure_pools = install_windowed_exp_field_pools(
        model,
        max_slots=int(pure_max_slots),
        max_windows_per_slot=int(max_windows_per_slot),
        max_neurons_per_slot_head=int(max_neurons_per_slot_head),
        hf_config=hf_config,
    )
    hybrids: list[HybridLatentAndPureWeightPool] = []
    for attn, tp, pp in zip(attn_mods, thin_layer_pools, pure_pools):
        hp = HybridLatentAndPureWeightPool(tp, pp, int(thin_max_slots))
        attn.latent_weight_pool = hp
        hybrids.append(hp)
    model._hybrid_latent_pure_pools = hybrids  # type: ignore[attr-defined]
    return hybrids


class AutoTieredHybridArchiver:
    """Automatic Heat-Gated L1 -> Modality B Thin-Dir (`2.85s` K=2 break-even) -> O(W) Pure-Weight (`2,345 tok/s`) Promoter.

    - Cold 1-Hit requests stay in native `L1` KV (`0s` compile);
    - Warm evicted prefixes first land in `L1EvictionLatentArchiver` (`slot_id in [1..S_thin]`);
    - Once `hit_count >= promote_pure_weight_hits`, the tenant is automatically promoted into `O(W)` pure weights
      (`slot_id = S_thin + pure_slot_id`), freeing the `O(T)` coordinate directory slot!
    """

    def __init__(
        self,
        *,
        thin_max_l0_slots: int,
        pure_max_l0_slots: int,
        max_l2_entries: int = 256,
        min_archive_tokens: int = 4096,
        keep_tail_tokens: int = 48,
        promote_pure_weight_hits: int = 8,
        thin_rank: int = 384,
        thin_layer_group_size: int = 3,
        pure_window_size: int = 1400,
        pure_neurons_per_window_head: int = 448,
        pure_polish_steps: int = 12,
        l3_cache_dir: str | None = None,
        async_background: bool = False,
        min_reuse_hits: int = 2,
        high_watermark_ratio: float = 0.70,
    ) -> None:
        from tinyvllm.lora.l1_eviction_archiver import L1EvictionLatentArchiver

        self.thin_max_l0_slots = int(thin_max_l0_slots)
        self.pure_max_l0_slots = int(pure_max_l0_slots)
        self.promote_pure_weight_hits = max(1, int(promote_pure_weight_hits))
        self.min_archive_tokens = int(min_archive_tokens)
        self.keep_tail_tokens = int(keep_tail_tokens)
        self.min_reuse_hits = int(min_reuse_hits)
        self.high_watermark_ratio = float(high_watermark_ratio)
        self.async_background = bool(async_background)
        self.enable_online_stage1_gate = False
        self.adaptive_svd_gate = True
        self.enable_kl_circuit_breaker = False
        self.segment_tokens = int(pure_window_size)

        self.thin_archiver = L1EvictionLatentArchiver(
            max_l0_slots=int(thin_max_l0_slots),
            max_l2_entries=int(max_l2_entries),
            min_archive_tokens=int(min_archive_tokens),
            keep_tail_tokens=int(keep_tail_tokens),
            layer_group_size=int(thin_layer_group_size),
            rank_k=int(thin_rank),
            rank_v=int(thin_rank),
            async_background=bool(async_background),
            min_reuse_hits=int(min_reuse_hits),
            high_watermark_ratio=float(high_watermark_ratio),
        )
        self.pure_archiver = WindowedExpFieldL1EvictionArchiver(
            max_l0_slots=int(pure_max_l0_slots),
            max_l2_entries=int(max_l2_entries),
            min_archive_tokens=int(min_archive_tokens),
            keep_tail_tokens=int(keep_tail_tokens),
            window_size=int(pure_window_size),
            neurons_per_window_head=int(pure_neurons_per_window_head),
            polish_steps=int(pure_polish_steps),
            l3_cache_dir=l3_cache_dir,
            async_background=False,
        )
        self._kv_snap_for_promo: dict[str, tuple[torch.Tensor, torch.Tensor, int]] = {}
        self.stats: dict[str, float | int] = {"pure_weight_promotions": 0}

    def drain_completed_unpins(self) -> list[list[int]]:
        return self.thin_archiver.drain_completed_unpins()

    def flush_background_archives(self) -> list[list[int]]:
        return self.thin_archiver.flush_background_archives()

    def submit_async_background_victim(self, **kwargs) -> None:
        self.thin_archiver.submit_async_background_victim(**kwargs)

    def archive_victim_from_kv_cache(
        self,
        *,
        key: str,
        prefix_tokens: list[int] | tuple[int, ...],
        block_ids: list[int] | tuple[int, ...],
        num_tokens: int,
        kv_cache: torch.Tensor,
        model: nn.Module,
        num_q_heads: int,
        rope_theta: float = 1000000.0,
        segment_tokens_override: int | None = None,
    ):
        from tinyvllm.lora.l1_eviction_archiver import extract_post_rope_kv_from_paged_cache

        if not _can_run_true_q_echo_on_model(model):
            k_l, v_l = extract_post_rope_kv_from_paged_cache(kv_cache, list(block_ids), int(num_tokens))
            # Compact CPU snapshot for mock models lacking `embed_tokens`
            bs = int(kv_cache.shape[3])
            n_b = len(block_ids)
            snap = torch.zeros(
                (2, len(k_l), n_b, bs, int(k_l[0].shape[0]), int(k_l[0].shape[2])),
                dtype=torch.bfloat16,
                device="cpu",
            )
            for li in range(len(k_l)):
                kt = k_l[li].permute(1, 0, 2).to("cpu", dtype=torch.bfloat16)
                vt = v_l[li].permute(1, 0, 2).to("cpu", dtype=torch.bfloat16)
                snap[0, li].view(-1, kt.shape[1], kt.shape[2])[: kt.shape[0]] = kt
                snap[1, li].view(-1, vt.shape[1], vt.shape[2])[: vt.shape[0]] = vt
            self._kv_snap_for_promo[str(key)] = (snap, torch.arange(n_b), int(num_q_heads))
        else:
            self._kv_snap_for_promo[str(key)] = (torch.empty(0), torch.empty(0), int(num_q_heads))

        return self.thin_archiver.archive_victim_from_kv_cache(
            key=key,
            prefix_tokens=prefix_tokens,
            block_ids=block_ids,
            num_tokens=num_tokens,
            kv_cache=kv_cache,
            model=model,
            num_q_heads=num_q_heads,
            rope_theta=rope_theta,
            segment_tokens_override=segment_tokens_override,
        )

    def match_and_promote_if_needed(
        self,
        prompt_tokens: list[int],
        *,
        model: nn.Module,
        has_live_l1_fn=None,
        on_slot_bound_fn=None,
        on_slot_evicted_fn=None,
        on_graph_expand_fn=None,
    ) -> tuple[list[int], int]:
        from tinyvllm.lora.paged_latent_index_pool import clear_paged_latent_slot

        # 1. Check already-promoted O(W) Pure-Weight pool first!
        rew_p, s_p = self.pure_archiver.match_and_promote_if_needed(
            prompt_tokens,
            model=model,
            has_live_l1_fn=has_live_l1_fn,
            on_slot_bound_fn=(
                (lambda ps, ptoks: on_slot_bound_fn(self.thin_max_l0_slots + int(ps), ptoks))
                if on_slot_bound_fn is not None
                else None
            ),
            on_slot_evicted_fn=(
                (lambda old_ps: on_slot_evicted_fn(self.thin_max_l0_slots + int(old_ps)))
                if on_slot_evicted_fn is not None
                else None
            ),
        )
        if s_p > 0:
            return rew_p, int(self.thin_max_l0_slots + s_p)

        # 2. Otherwise serve from Modality B Thin-Dir, and promote to O(W) Pure-Weight once hot!
        rew_t, s_t = self.thin_archiver.match_and_promote_if_needed(
            prompt_tokens,
            model=model,
            has_live_l1_fn=has_live_l1_fn,
            on_slot_bound_fn=on_slot_bound_fn,
            on_slot_evicted_fn=on_slot_evicted_fn,
            on_graph_expand_fn=on_graph_expand_fn,
        )
        if s_t <= 0:
            return rew_t, 0

        matched_key = self.thin_archiver._l0_lru_slots.get(int(s_t))
        thin_ent = self.thin_archiver._l2_store.get(matched_key) if matched_key else None
        if thin_ent is not None and thin_ent.hit_count >= self.promote_pure_weight_hits:
            snap_info = self._kv_snap_for_promo.pop(thin_ent.key, None)
            n_q = snap_info[2] if snap_info is not None else int(getattr(model, "_windowed_exp_field_pools")[0].num_q_heads)
            dev = next(model.parameters()).device
            if snap_info is not None and snap_info[0].numel() > 0:
                kv_src = snap_info[0].to(dev)
                b_ids = list(range(int(kv_src.shape[2])))
            else:
                # Full CausalLM path uses `prefix_tokens` via `use_true_q_echo=True` directly!
                pools = getattr(model, "_windowed_exp_field_pools")
                h_kv, d = pools[0].num_kv_heads, pools[0].head_dim
                n_b = (thin_ent.num_tokens + 63) // 64
                kv_src = torch.zeros((2, len(pools), n_b, 64, h_kv, d), dtype=torch.bfloat16, device=dev)
                b_ids = list(range(n_b))
            p_ent = self.pure_archiver.archive_victim_from_kv_cache(
                key=thin_ent.key,
                prefix_tokens=list(thin_ent.prefix_tokens),
                block_ids=b_ids,
                num_tokens=thin_ent.num_tokens,
                kv_cache=kv_src,
                model=model,
                num_q_heads=n_q,
            )
            if p_ent is not None:
                # Release Modality B Thin-Dir slot & entry!
                with self.thin_archiver._lock:
                    self.thin_archiver._l2_store.pop(thin_ent.key, None)
                    self.thin_archiver._l0_lru_slots.pop(int(s_t), None)
                    if int(s_t) not in self.thin_archiver._free_l0_slots:
                        self.thin_archiver._free_l0_slots.insert(0, int(s_t))
                    clear_paged_latent_slot(model, int(s_t))
                if on_slot_evicted_fn is not None:
                    on_slot_evicted_fn(int(s_t))
                self.stats["pure_weight_promotions"] = int(self.stats["pure_weight_promotions"]) + 1
                rew_p2, s_p2 = self.pure_archiver.match_and_promote_if_needed(
                    prompt_tokens,
                    model=model,
                    has_live_l1_fn=has_live_l1_fn,
                    on_slot_bound_fn=(
                        (lambda ps, ptoks: on_slot_bound_fn(self.thin_max_l0_slots + int(ps), ptoks))
                        if on_slot_bound_fn is not None
                        else None
                    ),
                )
                if s_p2 > 0:
                    return rew_p2, int(self.thin_max_l0_slots + s_p2)
        return rew_t, int(s_t)


class IncrementalWindowedAgentSession:
    """Rolling O(1)-per-Turn Incremental Pure-Weight Window Sealer for Long-Horizon Multi-Turn Agents.

    Instead of waiting for 32K eviction and compiling all 16 windows from scratch (`~15s`), seals each newly
    accumulated `window_size` (`~1,800-2,000` tokens) incrementally in `~1.8s` while keeping all earlier windows
    frozen (`0` historical re-computation, `0` historical weight re-fitting!), hot-updating `slot_id` in-place!
    """

    def __init__(
        self,
        runner_model: nn.Module,
        *,
        slot_id: int = 1,
        hf_config=None,
        sink_tokens: int = 4,
        window_size: int = 1800,
        candidate_ratios: tuple[float, ...] = (0.30,),
        polish_steps: int = 8,
        max_train_probes: int = 2048,
        seed: int = 20261229,
    ) -> None:
        from tinyvllm.layers.rotary_embedding import _compute_inv_freq

        self.model = runner_model
        self.slot_id = int(slot_id)
        self.sink_tokens = int(sink_tokens)
        self.window_size = int(window_size)
        self.candidate_ratios = tuple(float(x) for x in candidate_ratios)
        self.polish_steps = int(polish_steps)
        self.max_train_probes = int(max_train_probes)
        self.seed = int(seed)

        inner = getattr(runner_model, "model", runner_model)
        self.inner = inner
        self.layers = inner.layers
        self.n_layers = len(self.layers)
        sa0 = self.layers[0].self_attn
        self.h_q = int(sa0.num_heads)
        self.h_kv = int(sa0.num_kv_heads)
        self.gqa = max(1, self.h_q // self.h_kv)
        self.d = int(sa0.head_dim)
        self.dev = next(runner_model.parameters()).device

        t_cfg = getattr(hf_config, "text_config", hf_config) if hf_config is not None else None
        rope_scaling = getattr(t_cfg, "rope_scaling", None) if t_cfg is not None else None
        raw_theta = getattr(t_cfg, "rope_theta", None) if t_cfg is not None else None
        if raw_theta is None and isinstance(rope_scaling, dict):
            raw_theta = rope_scaling.get("rope_theta", None)
        rope_theta = float(raw_theta) if raw_theta is not None else 1000000.0
        self.inv_freq = _compute_inv_freq(self.d, rope_theta, rope_scaling).to(device=self.dev, dtype=torch.float32).contiguous()

        self.rng_g = torch.Generator(device=self.dev)
        self.rng_g.manual_seed(self.seed)

        self.sink_initialized = False
        self.sink_ids: list[int] = []
        self.sink_ks: list[torch.Tensor] = []
        self.sink_vs: list[torch.Tensor] = []
        self.comp_accum: list[CompiledWindowedWeightLayer] = []
        self.per_layer_slices: list[list[PackedLayerWeightSlice]] = [[] for _ in range(self.n_layers)]
        self.unrot_sketches: list[list[torch.Tensor]] = [[] for _ in range(self.n_layers)]
        self.sealed_tokens: int = 0
        self.live_tail_tokens: list[int] = []
        self.window_seal_seconds: list[float] = []

    def _init_sink(self, init_sink_ids: list[int]) -> None:
        with torch.inference_mode(False), torch.no_grad():
            s_in = torch.tensor(init_sink_ids, dtype=torch.long, device=self.dev)
            s_pos = torch.arange(len(init_sink_ids), dtype=torch.long, device=self.dev)
            h_s = self.inner.embed_tokens(s_in)
            res_s = None
            for layer in self.layers:
                sa = layer.self_attn
                if res_s is None:
                    res_s = h_s
                    norm_s = layer.input_layernorm(h_s)
                else:
                    norm_s, res_s = layer.input_layernorm(h_s, res_s)
                qkv_s = sa.qkv_proj(norm_s)
                qs, ks, vs = qkv_s.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
                if getattr(sa, "q_norm", None) is not None and getattr(sa, "k_norm", None) is not None:
                    qs = sa.q_norm(qs.view(-1, self.h_q, self.d)).view(qs.shape)
                    ks = sa.k_norm(ks.view(-1, self.h_kv, self.d)).view(ks.shape)
                qs_rot, ks_rot = sa.rotary_emb(s_pos, qs.clone(), ks.clone())
                sk_t = ks_rot.view(len(init_sink_ids), self.h_kv, self.d).permute(1, 0, 2).to(torch.bfloat16).contiguous()
                sv_t = vs.view(len(init_sink_ids), self.h_kv, self.d).permute(1, 0, 2).to(torch.bfloat16).contiguous()
                self.sink_ks.append(sk_t)
                self.sink_vs.append(sv_t)
                self.comp_accum.append(
                    CompiledWindowedWeightLayer(
                        self.h_q,
                        self.h_kv,
                        self.d,
                        self.inv_freq,
                        sk_t,
                        sv_t,
                        max_windows=32,
                        max_total_neurons_per_layer=65536,
                        lag_cap=32768,
                        use_true_window_spans=True,
                        device=self.dev,
                    )
                )
                q4 = qs_rot.view(1, len(init_sink_ids), self.h_q, self.d).transpose(1, 2)
                k4 = ks_rot.view(1, len(init_sink_ids), self.h_kv, self.d).transpose(1, 2).repeat_interleave(self.gqa, dim=1)
                v4 = vs.view(1, len(init_sink_ids), self.h_kv, self.d).transpose(1, 2).repeat_interleave(self.gqa, dim=1)
                att_s = F.scaled_dot_product_attention(q4, k4, v4, is_causal=True).transpose(1, 2).reshape(len(init_sink_ids), self.h_q * self.d)
                o_s = sa.o_proj(att_s)
                norm_m, res_s = layer.post_attention_layernorm(o_s, res_s)
                h_s = layer.mlp(norm_m)
        self.sink_ids = list(init_sink_ids)
        self.sealed_tokens = len(init_sink_ids)
        self.sink_initialized = True

    def _seal_one_window(self, w_ids: list[int], *, echo_bridge_ids: list[int] | None = None, generic_q_ids: list[int] | None = None) -> float:
        import time as _time
        from tinyvllm.lora.streaming_lsm_kv_field import combine_neural_field_with_live_kv

        t_w = len(w_ids)
        cur_clock = self.sealed_tokens
        end_clock = cur_clock + t_w
        br = list(echo_bridge_ids) if echo_bridge_ids is not None else w_ids[: min(8, t_w)]
        step_g = max(1, t_w // 64)
        gq = list(generic_q_ids) if generic_q_ids is not None else w_ids[::step_g][:64]
        comb = w_ids + br + w_ids + gq
        tot_len = len(comb)
        n_echo = tot_len - t_w

        if self.dev.type == "cuda":
            torch.cuda.current_stream(self.dev).synchronize()
        t0 = _time.perf_counter()

        with torch.inference_mode(False):
            inp_t = torch.tensor(comb, dtype=torch.long, device=self.dev)
            pos_t = torch.arange(cur_clock, cur_clock + tot_len, dtype=torch.long, device=self.dev)
            pos_c_1d = torch.arange(cur_clock, end_clock, dtype=torch.long, device=self.dev)
            u_c_1d = torch.arange(t_w, dtype=torch.int32, device=self.dev)
            pos_e_1d = torch.arange(end_clock, cur_clock + tot_len, dtype=torch.long, device=self.dev)
            u_e_1d = torch.arange(n_echo, dtype=torch.int32, device=self.dev).clamp(max=64)

            probe_p1 = torch.randint(2, 128, (n_echo,), generator=self.rng_g, device=self.dev, dtype=torch.long) + end_clock
            probe_p2 = torch.randint(128, 3072, (n_echo,), generator=self.rng_g, device=self.dev, dtype=torch.long) + end_clock
            probe_p3 = torch.randint(3072, 10240, (n_echo,), generator=self.rng_g, device=self.dev, dtype=torch.long) + end_clock

            with torch.no_grad():
                ang_e = (-float(end_clock)) * self.inv_freq
                cos_neg_e = torch.cat([ang_e.cos(), ang_e.cos()], dim=-1)
                sin_neg_e = torch.cat([ang_e.sin(), ang_e.sin()], dim=-1)
                h_cur = self.inner.embed_tokens(inp_t)
                res_cur = None

            for l_i, layer in enumerate(self.layers):
                sa = layer.self_attn
                comp_mod = self.comp_accum[l_i]
                with torch.no_grad():
                    if res_cur is None:
                        res_cur = h_cur
                        normed = layer.input_layernorm(h_cur)
                    else:
                        normed, res_cur = layer.input_layernorm(h_cur, res_cur)
                    qkv = sa.qkv_proj(normed)
                    q_raw, k_raw, v_raw = qkv.split([sa.q_size, sa.kv_size, sa.kv_size], dim=-1)
                    if getattr(sa, "q_norm", None) is not None and getattr(sa, "k_norm", None) is not None:
                        q_raw = sa.q_norm(q_raw.view(-1, self.h_q, self.d)).view(q_raw.shape)
                        k_raw = sa.k_norm(k_raw.view(-1, self.h_kv, self.d)).view(k_raw.shape)
                    q_rot_flat, k_rot_flat = sa.rotary_emb(pos_t, q_raw.clone(), k_raw.clone())
                    q_rot_4d = q_rot_flat.view(1, tot_len, self.h_q, self.d).transpose(1, 2)
                    k_rot_4d = k_rot_flat.view(1, tot_len, self.h_kv, self.d).transpose(1, 2)
                    v_4d = v_raw.view(1, tot_len, self.h_kv, self.d).transpose(1, 2)

                    k_win = k_rot_4d[0, :, :t_w, :].float()
                    v_win = v_4d[0, :, :t_w, :].float()
                    q_echo_3d = q_raw[t_w:].view(n_echo, self.h_q, self.d)
                    u_step = max(1, n_echo // 64)
                    my_usk = q_echo_3d[::u_step][:64].permute(1, 0, 2).contiguous()

                    qr1 = _rotate_delta_pytorch(q_echo_3d, probe_p1.float(), self.inv_freq)
                    qr2 = _rotate_delta_pytorch(q_echo_3d, probe_p2.float(), self.inv_freq)
                    qr3 = _rotate_delta_pytorch(q_echo_3d, probe_p3.float(), self.inv_freq)
                    q_list = [qr1.permute(1, 0, 2).float(), qr2.permute(1, 0, 2).float(), qr3.permute(1, 0, 2).float()]
                    if self.unrot_sketches[l_i]:
                        off_u = torch.cat(self.unrot_sketches[l_i], dim=1)
                        n_off = int(off_u.shape[1])
                        po = torch.randint(2, 6144, (n_off,), generator=self.rng_g, device=self.dev, dtype=torch.long) + end_clock
                        qro = _rotate_delta_pytorch(off_u.permute(1, 0, 2), po.float(), self.inv_freq)
                        q_list.append(qro.permute(1, 0, 2).float())

                    q_cat = torch.cat(q_list, dim=1).view(self.h_kv, self.gqa * sum(int(x.shape[1]) for x in q_list), self.d)
                    tot_q = int(q_cat.shape[1])
                    perm = torch.randperm(tot_q, generator=self.rng_g, device=self.dev)
                    n_vl = min(512, max(32, tot_q // 6))
                    n_tr = min(self.max_train_probes, tot_q - n_vl)
                    q_tr_b = q_cat.index_select(1, perm[:n_tr])
                    q_vl_b = q_cat.index_select(1, perm[n_tr : n_tr + n_vl])
                    q_vl_b = q_vl_b + torch.randn(q_vl_b.shape, generator=self.rng_g, device=self.dev, dtype=q_vl_b.dtype) * (
                        0.05 * q_vl_b.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
                    )
                    sk_stack = q_tr_b[:, : min(48, n_tr), :].clone()

                wk_canon, wb_heads, wv_heads, _ = seal_window_layer_batched_omp_fast(
                    k_win,
                    v_win,
                    q_tr_b,
                    q_vl_b,
                    cos_neg_e,
                    sin_neg_e,
                    rel_error_tol=(0.040 if len(self.candidate_ratios) > 1 else 0.0),
                    candidate_ratios=self.candidate_ratios,
                    polish_steps=self.polish_steps,
                )

                with torch.no_grad():
                    qc_3d = q_rot_4d[0, :, :t_w, :].permute(1, 0, 2).contiguous()
                    mu_p_3d, lse_p_2d = comp_mod.forward_fused(qc_3d, pos_c_1d, u_c_1d, has_active_live_tail=False, sm_scale=sa.scaling)
                    mu_prev = mu_p_3d.permute(1, 0, 2).unsqueeze(0).float()
                    ell_prev = lse_p_2d.permute(1, 0).unsqueeze(0).unsqueeze(-1).float()
                    attn_c = combine_neural_field_with_live_kv(
                        q_rot_4d[:, :, :t_w, :], mu_prev, ell_prev, k_rot_4d[:, :, :t_w, :], v_4d[:, :, :t_w, :],
                        is_causal_local=True, scale=sa.scaling,
                    )
                    sl_l = PackedLayerWeightSlice.from_head_lists(
                        1, cur_clock, end_clock, wk_canon, wb_heads, wv_heads, sk_stack, unrot_q_sketch=my_usk
                    )
                    comp_mod.append_packed_window(sl_l)
                    self.per_layer_slices[l_i].append(sl_l)
                    self.unrot_sketches[l_i].append(my_usk)

                    qe_3d = q_rot_4d[0, :, t_w:, :].permute(1, 0, 2).contiguous()
                    mu_n_3d, lse_n_2d = comp_mod.forward_fused(qe_3d, pos_e_1d, u_e_1d, has_active_live_tail=False, sm_scale=sa.scaling)
                    mu_now = mu_n_3d.permute(1, 0, 2).unsqueeze(0).float()
                    ell_now = lse_n_2d.permute(1, 0).unsqueeze(0).unsqueeze(-1).float()
                    attn_e = combine_neural_field_with_live_kv(
                        q_rot_4d[:, :, t_w:, :], mu_now, ell_now, k_rot_4d[:, :, t_w:, :], v_4d[:, :, t_w:, :],
                        is_causal_local=True, scale=sa.scaling,
                    )
                    attn_both = torch.cat([attn_c, attn_e], dim=2).transpose(1, 2).contiguous().reshape(tot_len, self.h_q * self.d)
                    o_all = sa.o_proj(attn_both)
                    norm_m, res_cur = layer.post_attention_layernorm(o_all, res_cur)
                    h_cur = layer.mlp(norm_m)

        if self.dev.type == "cuda":
            torch.cuda.current_stream(self.dev).synchronize()
        dt = _time.perf_counter() - t0
        self.sealed_tokens = end_clock
        self.window_seal_seconds.append(round(dt, 3))
        return dt

    def current_receipt(self) -> WindowedExpFieldReceipt:
        return WindowedExpFieldReceipt(
            num_layers=self.n_layers,
            num_q_heads=self.h_q,
            num_kv_heads=self.h_kv,
            head_dim=self.d,
            logical_tokens=self.sealed_tokens,
            window_size=self.window_size,
            per_layer_sink_k=self.sink_ks,
            per_layer_sink_v=self.sink_vs,
            per_layer_slices=self.per_layer_slices,
        )

    def append_turn_tokens(
        self,
        new_tokens: Sequence[int],
        *,
        echo_bridge_ids: list[int] | None = None,
        generic_q_ids: list[int] | None = None,
        sync_slot: bool = True,
    ) -> dict:
        """Append new turn tokens; seals each completed `window_size` chunk incrementally in O(1) time!"""
        self.live_tail_tokens.extend(int(t) for t in new_tokens)
        if not self.sink_initialized:
            if len(self.live_tail_tokens) < self.sink_tokens + 16:
                return {"newly_sealed_windows": 0, "total_sealed_windows": 0, "live_tail_len": len(self.live_tail_tokens)}
            self._init_sink(self.live_tail_tokens[: self.sink_tokens])
            self.live_tail_tokens = self.live_tail_tokens[self.sink_tokens :]

        sealed_now = 0
        new_times: list[float] = []
        while len(self.live_tail_tokens) >= self.window_size:
            w_chunk = self.live_tail_tokens[: self.window_size]
            self.live_tail_tokens = self.live_tail_tokens[self.window_size :]
            dt = self._seal_one_window(w_chunk, echo_bridge_ids=echo_bridge_ids, generic_q_ids=generic_q_ids)
            sealed_now += 1
            new_times.append(round(dt, 3))

        if sealed_now > 0 and sync_slot and getattr(self.model, "_windowed_exp_field_pools", None):
            load_windowed_receipt_into_slot(self.model, self.slot_id, self.current_receipt())

        return {
            "newly_sealed_windows": sealed_now,
            "new_window_seconds": new_times,
            "total_sealed_windows": len(self.per_layer_slices[0]),
            "sealed_tokens": self.sealed_tokens,
            "live_tail_len": len(self.live_tail_tokens),
        }


__all__ = [
    "ArchivedWindowedWeightEntry",
    "AutoTieredHybridArchiver",
    "CompiledWindowedWeightLayer",
    "HybridLatentAndPureWeightPool",
    "IncrementalWindowedAgentSession",
    "MultiSlotWindowedExpFieldPool",
    "WindowedExpFieldL1EvictionArchiver",
    "WindowedExpFieldReceipt",
    "build_windowed_exp_field_template_fast",
    "compile_paged_l1_kv_to_windowed_exp_field",
    "compile_tokens_to_windowed_exp_field_on_tinyvllm_model",
    "install_hybrid_thin_and_pure_weight_pools",
    "install_windowed_exp_field_pools",
    "load_windowed_receipt_from_l3",
    "load_windowed_receipt_into_slot",
    "save_windowed_receipt_to_l3",
    "seal_window_layer_batched_omp_fast",
    "verify_windowed_receipt_attention_kl",
]
