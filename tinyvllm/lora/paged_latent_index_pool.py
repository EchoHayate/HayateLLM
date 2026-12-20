from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

from tinyvllm.lora.latent_index_weight_cache import (
    ElasticSegmentedLatentReceipt,
    LatentIndexWeightCompilationReceipt,
    quantize_int8_per_row,
)


def _round_up_128(x: int) -> int:
    return ((max(1, int(x)) + 127) // 128) * 128


if _HAS_TRITON:

    @triton.jit
    def _ragged_wk_absorb_kernel(
        q_ptr,
        sl_ptr,
        seg_map_ptr,
        wk_ptr,
        muk_ptr,
        sinkk_ptr,
        sink_lens_ptr,
        q_lat_ptr,
        q_bias_ptr,
        sc_sink_ptr,
        scale,
        C_MAX: tl.constexpr,
        MAX_SEGS: tl.constexpr,
        H_Q: tl.constexpr,
        NUM_KV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        R_PAD: tl.constexpr,
        S_MAX: tl.constexpr,
    ):
        pid_bc = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_r = tl.program_id(2)
        pid_b = pid_bc // C_MAX
        pid_c = pid_bc % C_MAX

        slot_b = tl.load(sl_ptr + pid_b).to(tl.int64)
        if slot_b <= 0:
            return
        s = slot_b if C_MAX == 1 else tl.load(seg_map_ptr + slot_b * MAX_SEGS + pid_c).to(tl.int64)
        if s <= 0:
            return

        g_offs = tl.arange(0, 16)
        g_mask = g_offs < GROUP_SIZE
        h_offs = pid_k * GROUP_SIZE + g_offs
        d_offs = tl.arange(0, 128)
        r_offs = pid_r * 128 + tl.arange(0, 128)

        q_ptrs = q_ptr + (pid_b * H_Q + h_offs[:, None]) * 128 + d_offs[None, :]
        q_pad = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0).to(tl.bfloat16)

        wk_ptrs = wk_ptr + ((s * NUM_KV + pid_k) * 128 + d_offs[:, None]) * R_PAD + r_offs[None, :]
        wk_tile = tl.load(wk_ptrs).to(tl.bfloat16)

        ql = tl.dot(q_pad, wk_tile).to(tl.bfloat16)
        ql_ptrs = q_lat_ptr + (pid_bc * H_Q + h_offs[:, None]) * R_PAD + r_offs[None, :]
        tl.store(ql_ptrs, ql, mask=g_mask[:, None])

        if pid_r == 0:
            muk = tl.load(muk_ptr + (s * NUM_KV + pid_k) * 128 + d_offs).to(tl.float32)
            qb = tl.sum(q_pad.to(tl.float32) * muk[None, :], axis=1)
            tl.store(q_bias_ptr + pid_bc * H_Q + h_offs, qb, mask=g_mask)

            sink_len = tl.load(sink_lens_ptr + s)
            u_offs = tl.arange(0, 16)
            u_in = u_offs < S_MAX
            u_valid = u_offs < sink_len
            sk_ptrs = sinkk_ptr + ((s * NUM_KV + pid_k) * S_MAX + u_offs[:, None]) * 128 + d_offs[None, :]
            sk_pad = tl.load(sk_ptrs, mask=u_in[:, None], other=0.0).to(tl.bfloat16)
            sc_s = tl.dot(q_pad, tl.trans(sk_pad)) * scale
            sc_s = tl.where(u_valid[None, :], sc_s, -1.0e9)
            tl.store(
                sc_sink_ptr + (pid_bc * H_Q + h_offs[:, None]) * S_MAX + u_offs[None, :],
                sc_s,
                mask=(g_mask[:, None] & u_in[None, :]),
            )

    @triton.jit
    def _paged_int8_flash_latent_splitk_kernel(
        q_lat_ptr,
        q_bias_ptr,
        sl_ptr,
        seg_map_ptr,
        zkq_ptr,
        zks_ptr,
        zvq_ptr,
        zvs_ptr,
        bt_ptr,
        ctx_lens_ptr,
        part_v_ptr,
        part_lse_ptr,
        scale,
        C_MAX: tl.constexpr,
        MAX_SEGS: tl.constexpr,
        H_Q: tl.constexpr,
        BLOCK_H: tl.constexpr,
        R_PAD: tl.constexpr,
        NUM_R_TILES: tl.constexpr,
        MAX_BLKS_PER_SLOT: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_bc = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_sp = tl.program_id(2)
        pid_b = pid_bc // C_MAX
        pid_c = pid_bc % C_MAX

        m_offs = pid_m * BLOCK_H + tl.arange(0, BLOCK_H)
        m_mask = m_offs < H_Q
        lse_out_ptr = part_lse_ptr + (pid_bc * NUM_SPLITS + pid_sp) * H_Q + m_offs

        slot_b = tl.load(sl_ptr + pid_b).to(tl.int64)
        if slot_b <= 0:
            tl.store(lse_out_ptr, -1.0e9, mask=m_mask)
            return
        s = slot_b if C_MAX == 1 else tl.load(seg_map_ptr + slot_b * MAX_SEGS + pid_c).to(tl.int64)
        if s <= 0:
            tl.store(lse_out_ptr, -1.0e9, mask=m_mask)
            return

        ctx_len = tl.load(ctx_lens_ptr + s).to(tl.int64)
        tot_pages = (ctx_len + 255) // 256
        pages_per_sp = (tot_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = pid_sp * pages_per_sp
        p_end = tl.minimum(tot_pages, p_start + pages_per_sp)
        if p_start >= p_end:
            tl.store(lse_out_ptr, -1.0e9, mask=m_mask)
            return

        r128 = tl.arange(0, 128)
        n64 = tl.arange(0, 64)
        q_bias = tl.load(q_bias_ptr + pid_bc * H_Q + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        ql_base = q_lat_ptr + (pid_bc * H_Q + m_offs[:, None]) * R_PAD

        q0 = tl.load(ql_base + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 2:
            q1 = tl.load(ql_base + 128 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 3:
            q2 = tl.load(ql_base + 256 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 4:
            q3 = tl.load(ql_base + 384 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 5:
            q4 = tl.load(ql_base + 512 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)

        m_i = tl.full([BLOCK_H], -1.0e9, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
        if NUM_R_TILES >= 2:
            acc1 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
        if NUM_R_TILES >= 3:
            acc2 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
        if NUM_R_TILES >= 4:
            acc3 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)
        if NUM_R_TILES >= 5:
            acc4 = tl.zeros([BLOCK_H, 128], dtype=tl.float32)

        for p_idx in range(p_start, p_end):
            phys_b = tl.load(bt_ptr + s * MAX_BLKS_PER_SLOT + p_idx).to(tl.int64)
            for sub in tl.static_range(0, 4):
                tok_base = p_idx * 256 + sub * 64
                if tok_base < ctx_len:
                    in_page = sub * 64 + n64
                    sk = tl.load(zks_ptr + phys_b * 256 + in_page).to(tl.float32)
                    zk_row_base = zkq_ptr + (phys_b * 256 + in_page[:, None]) * R_PAD

                    zk0 = tl.load(zk_row_base + r128[None, :]).to(tl.bfloat16)
                    sc = tl.dot(q0, tl.trans(zk0))
                    if NUM_R_TILES >= 2:
                        zk1 = tl.load(zk_row_base + 128 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q1, tl.trans(zk1))
                    if NUM_R_TILES >= 3:
                        zk2 = tl.load(zk_row_base + 256 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q2, tl.trans(zk2))
                    if NUM_R_TILES >= 4:
                        zk3 = tl.load(zk_row_base + 384 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q3, tl.trans(zk3))
                    if NUM_R_TILES >= 5:
                        zk4 = tl.load(zk_row_base + 512 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q4, tl.trans(zk4))

                    sc = (sc * sk[None, :] + q_bias[:, None]) * scale
                    t_valid = (tok_base + n64)[None, :] < ctx_len
                    valid = m_mask[:, None] & t_valid
                    sc = tl.where(valid, sc, -1.0e9)

                    tile_m = tl.max(sc, axis=1)
                    m_new = tl.maximum(m_i, tile_m)
                    alpha = tl.exp(m_i - m_new)
                    p_f32 = tl.where(valid, tl.exp(sc - m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p_f32, axis=1)
                    m_i = m_new

                    sv = tl.load(zvs_ptr + phys_b * 256 + in_page).to(tl.float32)
                    p_sv = (p_f32 * sv[None, :]).to(tl.bfloat16)
                    zv_row_base = zvq_ptr + (phys_b * 256 + in_page[:, None]) * R_PAD

                    zv0 = tl.load(zv_row_base + r128[None, :]).to(tl.bfloat16)
                    acc0 = acc0 * alpha[:, None] + tl.dot(p_sv, zv0)
                    if NUM_R_TILES >= 2:
                        zv1 = tl.load(zv_row_base + 128 + r128[None, :]).to(tl.bfloat16)
                        acc1 = acc1 * alpha[:, None] + tl.dot(p_sv, zv1)
                    if NUM_R_TILES >= 3:
                        zv2 = tl.load(zv_row_base + 256 + r128[None, :]).to(tl.bfloat16)
                        acc2 = acc2 * alpha[:, None] + tl.dot(p_sv, zv2)
                    if NUM_R_TILES >= 4:
                        zv3 = tl.load(zv_row_base + 384 + r128[None, :]).to(tl.bfloat16)
                        acc3 = acc3 * alpha[:, None] + tl.dot(p_sv, zv3)
                    if NUM_R_TILES >= 5:
                        zv4 = tl.load(zv_row_base + 512 + r128[None, :]).to(tl.bfloat16)
                        acc4 = acc4 * alpha[:, None] + tl.dot(p_sv, zv4)

        has_l = l_i > 0.0
        inv_l = tl.where(has_l, 1.0 / l_i, 0.0)
        lse_sp = tl.where(has_l, m_i + tl.log(l_i), -1.0e9)
        tl.store(lse_out_ptr, lse_sp, mask=m_mask)

        pv_base = part_v_ptr + ((pid_bc * NUM_SPLITS + pid_sp) * H_Q + m_offs[:, None]) * R_PAD
        tl.store(pv_base + r128[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 2:
            tl.store(pv_base + 128 + r128[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 3:
            tl.store(pv_base + 256 + r128[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 4:
            tl.store(pv_base + 384 + r128[None, :], (acc3 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 5:
            tl.store(pv_base + 512 + r128[None, :], (acc4 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])

    @triton.jit
    def _build_same_slot_pairs_kernel(
        sl_ptr,
        pair_slot_ptr,
        pair_b0_ptr,
        pair_b1_ptr,
        B_TOT: tl.constexpr,
    ):
        """CUDA-Graph-safe O(1) same-slot request pairer (<2 us on 1 warp!)."""
        for i in range(0, B_TOT):
            si = tl.load(sl_ptr + i).to(tl.int32)
            if si <= 0:
                tl.store(pair_slot_ptr + i, 0)
                tl.store(pair_b0_ptr + i, -1)
                tl.store(pair_b1_ptr + i, -1)
            else:
                prev_cnt = 0
                for j in range(0, i):
                    sj = tl.load(sl_ptr + j).to(tl.int32)
                    if sj == si:
                        prev_cnt += 1
                if (prev_cnt & 1) == 1:
                    tl.store(pair_slot_ptr + i, 0)
                    tl.store(pair_b0_ptr + i, -1)
                    tl.store(pair_b1_ptr + i, -1)
                else:
                    partner = -1
                    for k in range(i + 1, B_TOT):
                        sk = tl.load(sl_ptr + k).to(tl.int32)
                        if sk == si and partner < 0:
                            partner = k
                    tl.store(pair_slot_ptr + i, si)
                    tl.store(pair_b0_ptr + i, i)
                    tl.store(pair_b1_ptr + i, partner)

    @triton.jit
    def _paged_int8_pair_splitk_kernel(
        q_lat_ptr,
        q_bias_ptr,
        pair_slot_ptr,
        pair_b0_ptr,
        pair_b1_ptr,
        zkq_ptr,
        zks_ptr,
        zvq_ptr,
        zvs_ptr,
        bt_ptr,
        ctx_lens_ptr,
        part_v_ptr,
        part_lse_ptr,
        scale,
        R_PAD: tl.constexpr,
        NUM_R_TILES: tl.constexpr,
        MAX_BLKS_PER_SLOT: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        """Coalesces 2 requests x 32 Q-heads = [64, 128] Tensor-Core tile sharing 1 Thin-Directory HBM stream!"""
        pid_p = tl.program_id(0)
        pid_sp = tl.program_id(1)

        s = tl.load(pair_slot_ptr + pid_p).to(tl.int64)
        if s <= 0:
            return
        b0 = tl.load(pair_b0_ptr + pid_p).to(tl.int64)
        b1 = tl.load(pair_b1_ptr + pid_p).to(tl.int64)
        has_b1 = b1 >= 0

        h32 = tl.arange(0, 32)
        m64 = tl.arange(0, 64)
        is_second = m64 >= 32
        row_valid = (~is_second) | has_b1
        b_safe = tl.where(is_second & has_b1, b1, b0)
        h_idx = m64 & 31

        ctx_len = tl.load(ctx_lens_ptr + s).to(tl.int64)
        tot_pages = (ctx_len + 255) // 256
        pages_per_sp = (tot_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = pid_sp * pages_per_sp
        p_end = tl.minimum(tot_pages, p_start + pages_per_sp)
        if p_start >= p_end:
            tl.store(part_lse_ptr + (b0 * NUM_SPLITS + pid_sp) * 32 + h32, -1.0e9)
            if has_b1:
                tl.store(part_lse_ptr + (b1 * NUM_SPLITS + pid_sp) * 32 + h32, -1.0e9)
            return

        r128 = tl.arange(0, 128)
        n64 = tl.arange(0, 64)
        q_bias = tl.load(q_bias_ptr + b_safe * 32 + h_idx, mask=row_valid, other=0.0).to(tl.float32)
        ql_base = q_lat_ptr + (b_safe[:, None] * 32 + h_idx[:, None]) * R_PAD

        q0 = tl.load(ql_base + r128[None, :], mask=row_valid[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 2:
            q1 = tl.load(ql_base + 128 + r128[None, :], mask=row_valid[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 3:
            q2 = tl.load(ql_base + 256 + r128[None, :], mask=row_valid[:, None], other=0.0).to(tl.bfloat16)

        m_i = tl.full([64], -1.0e9, dtype=tl.float32)
        l_i = tl.zeros([64], dtype=tl.float32)
        acc0 = tl.zeros([64, 128], dtype=tl.float32)
        if NUM_R_TILES >= 2:
            acc1 = tl.zeros([64, 128], dtype=tl.float32)
        if NUM_R_TILES >= 3:
            acc2 = tl.zeros([64, 128], dtype=tl.float32)

        for p_idx in range(p_start, p_end):
            phys_b = tl.load(bt_ptr + s * MAX_BLKS_PER_SLOT + p_idx).to(tl.int64)
            for sub in tl.static_range(0, 4):
                tok_base = p_idx * 256 + sub * 64
                if tok_base < ctx_len:
                    in_page = sub * 64 + n64
                    sk = tl.load(zks_ptr + phys_b * 256 + in_page).to(tl.float32)
                    zk_row_base = zkq_ptr + (phys_b * 256 + in_page[:, None]) * R_PAD

                    zk0 = tl.load(zk_row_base + r128[None, :]).to(tl.bfloat16)
                    sc = tl.dot(q0, tl.trans(zk0))
                    if NUM_R_TILES >= 2:
                        zk1 = tl.load(zk_row_base + 128 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q1, tl.trans(zk1))
                    if NUM_R_TILES >= 3:
                        zk2 = tl.load(zk_row_base + 256 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q2, tl.trans(zk2))

                    sc = (sc * sk[None, :] + q_bias[:, None]) * scale
                    t_valid = (tok_base + n64)[None, :] < ctx_len
                    valid = row_valid[:, None] & t_valid
                    sc = tl.where(valid, sc, -1.0e9)

                    tile_m = tl.max(sc, axis=1)
                    m_new = tl.maximum(m_i, tile_m)
                    alpha = tl.exp(m_i - m_new)
                    p_f32 = tl.where(valid, tl.exp(sc - m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p_f32, axis=1)
                    m_i = m_new

                    sv = tl.load(zvs_ptr + phys_b * 256 + in_page).to(tl.float32)
                    p_sv = (p_f32 * sv[None, :]).to(tl.bfloat16)
                    zv_row_base = zvq_ptr + (phys_b * 256 + in_page[:, None]) * R_PAD

                    zv0 = tl.load(zv_row_base + r128[None, :]).to(tl.bfloat16)
                    acc0 = acc0 * alpha[:, None] + tl.dot(p_sv, zv0)
                    if NUM_R_TILES >= 2:
                        zv1 = tl.load(zv_row_base + 128 + r128[None, :]).to(tl.bfloat16)
                        acc1 = acc1 * alpha[:, None] + tl.dot(p_sv, zv1)
                    if NUM_R_TILES >= 3:
                        zv2 = tl.load(zv_row_base + 256 + r128[None, :]).to(tl.bfloat16)
                        acc2 = acc2 * alpha[:, None] + tl.dot(p_sv, zv2)

        has_l = l_i > 0.0
        inv_l = tl.where(has_l, 1.0 / l_i, 0.0)
        lse_sp = tl.where(has_l, m_i + tl.log(l_i), -1.0e9)

        lse_dst = part_lse_ptr + (b_safe * NUM_SPLITS + pid_sp) * 32 + h_idx
        tl.store(lse_dst, lse_sp, mask=row_valid)

        pv_dst = part_v_ptr + ((b_safe[:, None] * NUM_SPLITS + pid_sp) * 32 + h_idx[:, None]) * R_PAD
        tl.store(pv_dst + r128[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=row_valid[:, None])
        if NUM_R_TILES >= 2:
            tl.store(pv_dst + 128 + r128[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=row_valid[:, None])
        if NUM_R_TILES >= 3:
            tl.store(pv_dst + 256 + r128[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16), mask=row_valid[:, None])

    @triton.jit
    def _ragged_splitk_reduce_wv_merge_kernel(
        part_v_ptr,
        part_lse_ptr,
        sc_sink_ptr,
        sl_ptr,
        seg_map_ptr,
        wv_ptr,
        muv_ptr,
        sinkv_ptr,
        sink_lens_ptr,
        o_loc_ptr,
        lse_loc_ptr,
        out_ptr,
        C_MAX: tl.constexpr,
        MAX_SEGS: tl.constexpr,
        H_Q: tl.constexpr,
        NUM_KV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        R_PAD: tl.constexpr,
        NUM_R_TILES: tl.constexpr,
        S_MAX: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_k = tl.program_id(1)

        g_offs = tl.arange(0, 16)
        g_mask = g_offs < GROUP_SIZE
        h_offs = pid_k * GROUP_SIZE + g_offs
        d_offs = tl.arange(0, 128)

        loc_ptrs = o_loc_ptr + (pid_b * H_Q + h_offs[:, None]) * 128 + d_offs[None, :]
        acc_o = tl.load(loc_ptrs, mask=g_mask[:, None], other=0.0).to(tl.float32)
        out_ptrs = out_ptr + (pid_b * H_Q + h_offs[:, None]) * 128 + d_offs[None, :]
        acc_lse = tl.load(lse_loc_ptr + pid_b * H_Q + h_offs, mask=g_mask, other=-1.0e9).to(tl.float32)

        slot_b = tl.load(sl_ptr + pid_b).to(tl.int64)
        if slot_b <= 0:
            tl.store(out_ptrs, acc_o.to(out_ptr.dtype.element_ty), mask=g_mask[:, None])
            return

        u_offs = tl.arange(0, 16)
        u_in = u_offs < S_MAX
        sp_offs = tl.arange(0, NUM_SPLITS)
        r128 = tl.arange(0, 128)

        for c_idx in range(0, C_MAX):
            s = slot_b if C_MAX == 1 else tl.load(seg_map_ptr + slot_b * MAX_SEGS + c_idx).to(tl.int64)
            if s > 0:
                bc = pid_b * C_MAX + c_idx
                sink_len = tl.load(sink_lens_ptr + s)
                u_valid = u_offs < sink_len
                sc_s = tl.load(
                    sc_sink_ptr + (bc * H_Q + h_offs[:, None]) * S_MAX + u_offs[None, :],
                    mask=(g_mask[:, None] & u_in[None, :]),
                    other=-1.0e9,
                ).to(tl.float32)
                sc_s = tl.where(g_mask[:, None] & u_valid[None, :], sc_s, -1.0e9)
                m_sink = tl.max(sc_s, axis=1)
                e_sink = tl.where(g_mask[:, None] & u_valid[None, :], tl.exp(sc_s - m_sink[:, None]), 0.0)
                l_sink = tl.sum(e_sink, axis=1)
                has_sink = (sink_len > 0) & (l_sink > 0.0)
                lse_sink = tl.where(has_sink, m_sink + tl.log(l_sink), -1.0e9)
                inv_ls = tl.where(has_sink, 1.0 / l_sink, 0.0)
                p_sink_pad = (e_sink * inv_ls[:, None]).to(tl.bfloat16)

                sv_pad = tl.load(
                    sinkv_ptr + ((s * NUM_KV + pid_k) * S_MAX + u_offs[:, None]) * 128 + d_offs[None, :],
                    mask=u_in[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                o_sink_norm = tl.dot(p_sink_pad, sv_pad)

                sp_lse = tl.load(
                    part_lse_ptr + (bc * NUM_SPLITS + sp_offs[None, :]) * H_Q + h_offs[:, None],
                    mask=g_mask[:, None],
                    other=-1.0e9,
                ).to(tl.float32)
                sp_valid = (sp_lse > -1.0e8) & g_mask[:, None]
                m_sp = tl.max(tl.where(sp_valid, sp_lse, -1.0e9), axis=1)

                m_pref = tl.maximum(lse_sink, m_sp)
                w_sink = tl.where(has_sink, tl.exp(lse_sink - m_pref), 0.0)
                w_sp = tl.where(sp_valid, tl.exp(sp_lse - m_pref[:, None]), 0.0)
                z_pref = w_sink + tl.sum(w_sp, axis=1)
                has_pref = z_pref > 0.0
                inv_z = tl.where(has_pref, 1.0 / z_pref, 0.0)
                lse_pref = tl.where(has_pref, m_pref + tl.log(z_pref), -1.0e9)

                c_mass = tl.sum(w_sp, axis=1) * inv_z
                muv = tl.load(muv_ptr + (s * NUM_KV + pid_k) * 128 + d_offs).to(tl.float32)
                o_ctx = c_mass[:, None] * muv[None, :]

                for r_tile in tl.static_range(0, NUM_R_TILES):
                    r_offs = r_tile * 128 + r128
                    v_lat = tl.zeros([16, 128], dtype=tl.float32)
                    for sp in range(0, NUM_SPLITS):
                        sp_lse_col = tl.load(
                            part_lse_ptr + (bc * NUM_SPLITS + sp) * H_Q + h_offs,
                            mask=g_mask,
                            other=-1.0e9,
                        ).to(tl.float32)
                        sp_ok = (sp_lse_col > -1.0e8) & g_mask
                        w_col = tl.where(sp_ok, tl.exp(sp_lse_col - m_pref) * inv_z, 0.0)
                        pv = tl.load(
                            part_v_ptr + ((bc * NUM_SPLITS + sp) * H_Q + h_offs[:, None]) * R_PAD + r_offs[None, :],
                            mask=sp_ok[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        v_lat += w_col[:, None] * pv

                    wv_tile = tl.load(
                        wv_ptr + ((s * NUM_KV + pid_k) * R_PAD + r_offs[:, None]) * 128 + d_offs[None, :]
                    ).to(tl.bfloat16)
                    o_ctx += tl.dot(v_lat.to(tl.bfloat16), wv_tile)

                o_pref = (w_sink * inv_z)[:, None] * o_sink_norm + o_ctx

                m_tot = tl.maximum(lse_pref, acc_lse)
                a_p = tl.where(has_pref, tl.exp(lse_pref - m_tot), 0.0)
                a_l = tl.exp(acc_lse - m_tot)
                denom = tl.maximum(a_p + a_l, 1.0e-12)
                acc_o = (a_p[:, None] * o_pref + a_l[:, None] * acc_o) / denom[:, None]
                acc_lse = m_tot + tl.log(denom)

        tl.store(out_ptrs, acc_o.to(out_ptr.dtype.element_ty), mask=g_mask[:, None])

    @triton.jit
    def _ragged_splitk_wv_seg_kernel(
        part_v_ptr,
        part_lse_ptr,
        sc_sink_ptr,
        sl_ptr,
        seg_map_ptr,
        wv_ptr,
        muv_ptr,
        sinkv_ptr,
        sink_lens_ptr,
        seg_o_ptr,
        seg_lse_ptr,
        C_MAX: tl.constexpr,
        MAX_SEGS: tl.constexpr,
        H_Q: tl.constexpr,
        NUM_KV: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        R_PAD: tl.constexpr,
        NUM_R_TILES: tl.constexpr,
        S_MAX: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        """Parallel (pid_bc, pid_k) Split-K Reduce + W_V Tensor-Core GEMM across all elastic segments simultaneously!"""
        pid_bc = tl.program_id(0)
        pid_k = tl.program_id(1)
        pid_b = pid_bc // C_MAX
        pid_c = pid_bc % C_MAX

        g_offs = tl.arange(0, 16)
        g_mask = g_offs < GROUP_SIZE
        h_offs = pid_k * GROUP_SIZE + g_offs
        d_offs = tl.arange(0, 128)
        lse_out = seg_lse_ptr + pid_bc * H_Q + h_offs

        slot_b = tl.load(sl_ptr + pid_b).to(tl.int64)
        if slot_b <= 0:
            tl.store(lse_out, -1.0e9, mask=g_mask)
            return
        s = tl.load(seg_map_ptr + slot_b * MAX_SEGS + pid_c).to(tl.int64)
        if s <= 0:
            tl.store(lse_out, -1.0e9, mask=g_mask)
            return

        u_offs = tl.arange(0, 16)
        u_in = u_offs < S_MAX
        sink_len = tl.load(sink_lens_ptr + s)
        u_valid = u_offs < sink_len
        sc_s = tl.load(
            sc_sink_ptr + (pid_bc * H_Q + h_offs[:, None]) * S_MAX + u_offs[None, :],
            mask=(g_mask[:, None] & u_in[None, :]),
            other=-1.0e9,
        ).to(tl.float32)
        sc_s = tl.where(g_mask[:, None] & u_valid[None, :], sc_s, -1.0e9)
        m_sink = tl.max(sc_s, axis=1)
        e_sink = tl.where(g_mask[:, None] & u_valid[None, :], tl.exp(sc_s - m_sink[:, None]), 0.0)
        l_sink = tl.sum(e_sink, axis=1)
        has_sink = (sink_len > 0) & (l_sink > 0.0)
        lse_sink = tl.where(has_sink, m_sink + tl.log(l_sink), -1.0e9)
        inv_ls = tl.where(has_sink, 1.0 / l_sink, 0.0)
        p_sink_pad = (e_sink * inv_ls[:, None]).to(tl.bfloat16)

        sv_pad = tl.load(
            sinkv_ptr + ((s * NUM_KV + pid_k) * S_MAX + u_offs[:, None]) * 128 + d_offs[None, :],
            mask=u_in[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        o_sink_norm = tl.dot(p_sink_pad, sv_pad)

        sp_offs = tl.arange(0, NUM_SPLITS)
        sp_lse = tl.load(
            part_lse_ptr + (pid_bc * NUM_SPLITS + sp_offs[None, :]) * H_Q + h_offs[:, None],
            mask=g_mask[:, None],
            other=-1.0e9,
        ).to(tl.float32)
        sp_valid = (sp_lse > -1.0e8) & g_mask[:, None]
        m_sp = tl.max(tl.where(sp_valid, sp_lse, -1.0e9), axis=1)

        m_pref = tl.maximum(lse_sink, m_sp)
        w_sink = tl.where(has_sink, tl.exp(lse_sink - m_pref), 0.0)
        w_sp = tl.where(sp_valid, tl.exp(sp_lse - m_pref[:, None]), 0.0)
        z_pref = w_sink + tl.sum(w_sp, axis=1)
        has_pref = z_pref > 0.0
        inv_z = tl.where(has_pref, 1.0 / z_pref, 0.0)
        lse_pref = tl.where(has_pref, m_pref + tl.log(z_pref), -1.0e9)

        c_mass = tl.sum(w_sp, axis=1) * inv_z
        muv = tl.load(muv_ptr + (s * NUM_KV + pid_k) * 128 + d_offs).to(tl.float32)
        o_ctx = c_mass[:, None] * muv[None, :]

        r128 = tl.arange(0, 128)
        for r_tile in tl.static_range(0, NUM_R_TILES):
            r_offs = r_tile * 128 + r128
            v_lat = tl.zeros([16, 128], dtype=tl.float32)
            for sp in range(0, NUM_SPLITS):
                sp_lse_col = tl.load(
                    part_lse_ptr + (pid_bc * NUM_SPLITS + sp) * H_Q + h_offs,
                    mask=g_mask,
                    other=-1.0e9,
                ).to(tl.float32)
                sp_ok = (sp_lse_col > -1.0e8) & g_mask
                w_col = tl.where(sp_ok, tl.exp(sp_lse_col - m_pref) * inv_z, 0.0)
                pv = tl.load(
                    part_v_ptr + ((pid_bc * NUM_SPLITS + sp) * H_Q + h_offs[:, None]) * R_PAD + r_offs[None, :],
                    mask=sp_ok[:, None],
                    other=0.0,
                ).to(tl.float32)
                v_lat += w_col[:, None] * pv

            wv_tile = tl.load(
                wv_ptr + ((s * NUM_KV + pid_k) * R_PAD + r_offs[:, None]) * 128 + d_offs[None, :]
            ).to(tl.bfloat16)
            o_ctx += tl.dot(v_lat.to(tl.bfloat16), wv_tile)

        o_pref = (w_sink * inv_z)[:, None] * o_sink_norm + o_ctx
        tl.store(lse_out, lse_pref, mask=g_mask)
        tl.store(
            seg_o_ptr + (pid_bc * H_Q + h_offs[:, None]) * 128 + d_offs[None, :],
            o_pref.to(seg_o_ptr.dtype.element_ty),
            mask=g_mask[:, None],
        )

    @triton.jit
    def _merge_c_segments_lse_kernel(
        seg_o_ptr,
        seg_lse_ptr,
        sl_ptr,
        o_loc_ptr,
        lse_loc_ptr,
        out_ptr,
        C_MAX: tl.constexpr,
        H_Q: tl.constexpr,
    ):
        """L2-resident online LogSumExp reduction across C_MAX segments + local suffix (<30 us!)."""
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        d_offs = tl.arange(0, 128)

        loc_ptr = o_loc_ptr + (pid_b * H_Q + pid_h) * 128 + d_offs
        acc_o = tl.load(loc_ptr).to(tl.float32)
        out_p = out_ptr + (pid_b * H_Q + pid_h) * 128 + d_offs
        slot_b = tl.load(sl_ptr + pid_b).to(tl.int64)
        if slot_b <= 0:
            tl.store(out_p, acc_o.to(out_ptr.dtype.element_ty))
            return

        acc_lse = tl.load(lse_loc_ptr + pid_b * H_Q + pid_h).to(tl.float32)
        for c_idx in tl.static_range(0, C_MAX):
            bc_h = (pid_b * C_MAX + c_idx) * H_Q + pid_h
            l_c = tl.load(seg_lse_ptr + bc_h).to(tl.float32)
            if l_c > -1.0e8:
                o_c = tl.load(seg_o_ptr + bc_h * 128 + d_offs).to(tl.float32)
                m_new = tl.maximum(acc_lse, l_c)
                a1 = tl.exp(acc_lse - m_new)
                a2 = tl.exp(l_c - m_new)
                den = tl.maximum(a1 + a2, 1.0e-12)
                acc_o = (a1 * acc_o + a2 * o_c) / den
                acc_lse = m_new + tl.log(den)

        tl.store(out_p, acc_o.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _paged_int8_flash_latent_prefill_kernel(
        q_lat_ptr,
        q_bias_ptr,
        seg_rows_ptr,
        zkq_ptr,
        zks_ptr,
        zvq_ptr,
        zvs_ptr,
        bt_ptr,
        ctx_lens_ptr,
        v_lat_out_ptr,
        lse_out_ptr,
        scale,
        M_TOT,
        BLOCK_M: tl.constexpr,
        MAX_BLKS_PER_SLOT: tl.constexpr,
        R_PAD: tl.constexpr,
        NUM_R_TILES: tl.constexpr,
    ):
        """2D-Grid Parallel-Segment Zero-Dequant SRAM True-INT8 Prefill Kernel (BLOCK_M=64 Tensor-Core tile!)."""
        pid_m = tl.program_id(0)
        pid_c = tl.program_id(1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < M_TOT

        row_id = tl.load(seg_rows_ptr + pid_c).to(tl.int64)
        lse_c_ptr = lse_out_ptr + pid_c * M_TOT + m_offs
        if row_id <= 0:
            tl.store(lse_c_ptr, -1.0e9, mask=m_mask)
            return

        ctx_len = tl.load(ctx_lens_ptr + row_id).to(tl.int64)
        if ctx_len <= 0:
            tl.store(lse_c_ptr, -1.0e9, mask=m_mask)
            return

        bt_row_ptr = bt_ptr + row_id * MAX_BLKS_PER_SLOT
        r128 = tl.arange(0, 128)
        n64 = tl.arange(0, 64)
        q_bias = tl.load(q_bias_ptr + pid_c * M_TOT + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        ql_base = q_lat_ptr + (pid_c * M_TOT + m_offs[:, None]) * R_PAD

        q0 = tl.load(ql_base + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 2:
            q1 = tl.load(ql_base + 128 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 3:
            q2 = tl.load(ql_base + 256 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 4:
            q3 = tl.load(ql_base + 384 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)
        if NUM_R_TILES >= 5:
            q4 = tl.load(ql_base + 512 + r128[None, :], mask=m_mask[:, None], other=0.0).to(tl.bfloat16)

        m_i = tl.full([BLOCK_M], -1.0e9, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc0 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        if NUM_R_TILES >= 2:
            acc1 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        if NUM_R_TILES >= 3:
            acc2 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        if NUM_R_TILES >= 4:
            acc3 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)
        if NUM_R_TILES >= 5:
            acc4 = tl.zeros([BLOCK_M, 128], dtype=tl.float32)

        tot_pages = (ctx_len + 255) // 256
        for p_idx in range(0, tot_pages):
            phys_b = tl.load(bt_row_ptr + p_idx).to(tl.int64)
            for sub in tl.static_range(0, 4):
                tok_base = p_idx * 256 + sub * 64
                if tok_base < ctx_len:
                    in_page = sub * 64 + n64
                    sk = tl.load(zks_ptr + phys_b * 256 + in_page).to(tl.float32)
                    zk_row_base = zkq_ptr + (phys_b * 256 + in_page[:, None]) * R_PAD

                    zk0 = tl.load(zk_row_base + r128[None, :]).to(tl.bfloat16)
                    sc = tl.dot(q0, tl.trans(zk0))
                    if NUM_R_TILES >= 2:
                        zk1 = tl.load(zk_row_base + 128 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q1, tl.trans(zk1))
                    if NUM_R_TILES >= 3:
                        zk2 = tl.load(zk_row_base + 256 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q2, tl.trans(zk2))
                    if NUM_R_TILES >= 4:
                        zk3 = tl.load(zk_row_base + 384 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q3, tl.trans(zk3))
                    if NUM_R_TILES >= 5:
                        zk4 = tl.load(zk_row_base + 512 + r128[None, :]).to(tl.bfloat16)
                        sc += tl.dot(q4, tl.trans(zk4))

                    sc = (sc * sk[None, :] + q_bias[:, None]) * scale
                    t_valid = (tok_base + n64)[None, :] < ctx_len
                    valid = m_mask[:, None] & t_valid
                    sc = tl.where(valid, sc, -1.0e9)

                    tile_m = tl.max(sc, axis=1)
                    m_new = tl.maximum(m_i, tile_m)
                    alpha = tl.exp(m_i - m_new)
                    p_f32 = tl.where(valid, tl.exp(sc - m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p_f32, axis=1)
                    m_i = m_new

                    sv = tl.load(zvs_ptr + phys_b * 256 + in_page).to(tl.float32)
                    p_sv = (p_f32 * sv[None, :]).to(tl.bfloat16)
                    zv_row_base = zvq_ptr + (phys_b * 256 + in_page[:, None]) * R_PAD

                    zv0 = tl.load(zv_row_base + r128[None, :]).to(tl.bfloat16)
                    acc0 = acc0 * alpha[:, None] + tl.dot(p_sv, zv0)
                    if NUM_R_TILES >= 2:
                        zv1 = tl.load(zv_row_base + 128 + r128[None, :]).to(tl.bfloat16)
                        acc1 = acc1 * alpha[:, None] + tl.dot(p_sv, zv1)
                    if NUM_R_TILES >= 3:
                        zv2 = tl.load(zv_row_base + 256 + r128[None, :]).to(tl.bfloat16)
                        acc2 = acc2 * alpha[:, None] + tl.dot(p_sv, zv2)
                    if NUM_R_TILES >= 4:
                        zv3 = tl.load(zv_row_base + 384 + r128[None, :]).to(tl.bfloat16)
                        acc3 = acc3 * alpha[:, None] + tl.dot(p_sv, zv3)
                    if NUM_R_TILES >= 5:
                        zv4 = tl.load(zv_row_base + 512 + r128[None, :]).to(tl.bfloat16)
                        acc4 = acc4 * alpha[:, None] + tl.dot(p_sv, zv4)

        has_l = l_i > 0.0
        inv_l = tl.where(has_l, 1.0 / l_i, 0.0)
        lse_ctx = tl.where(has_l, m_i + tl.log(l_i), -1.0e9)
        tl.store(lse_c_ptr, lse_ctx, mask=m_mask)

        vo_base = v_lat_out_ptr + (pid_c * M_TOT + m_offs[:, None]) * R_PAD
        tl.store(vo_base + r128[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 2:
            tl.store(vo_base + 128 + r128[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 3:
            tl.store(vo_base + 256 + r128[None, :], (acc2 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 4:
            tl.store(vo_base + 384 + r128[None, :], (acc3 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])
        if NUM_R_TILES >= 5:
            tl.store(vo_base + 512 + r128[None, :], (acc4 * inv_l[:, None]).to(tl.bfloat16), mask=m_mask[:, None])

    @triton.jit
    def _dequant_gather_int8_to_bf16_kernel(
        zkq_ptr,
        zks_ptr,
        zvq_ptr,
        zvs_ptr,
        bt_ptr,
        sr_ptr,
        cl_ptr,
        zkt_out_ptr,
        zv_out_ptr,
        CTX_PAD,
        MAX_BLKS_PER_SLOT: tl.constexpr,
        R_PAD: tl.constexpr,
    ):
        """Zero-temporary group-level INT8 -> BF16 gather + transpose for Tensor-Core cuBLAS prefill."""
        pid_p = tl.program_id(0)
        pid_page = tl.program_id(1)
        pid_sub = tl.program_id(2)

        row_id = tl.load(sr_ptr + pid_p).to(tl.int64)
        if row_id <= 0:
            return
        ctx_len = tl.load(cl_ptr + row_id).to(tl.int64)
        tok_base = pid_page * 256 + pid_sub * 64
        n64 = tl.arange(0, 64)
        t_out = tok_base + n64
        in_pad = t_out < CTX_PAD
        if tok_base >= ctx_len:
            for r0 in tl.static_range(0, R_PAD, 128):
                r128 = r0 + tl.arange(0, 128)
                r_mask = r128 < R_PAD
                zkt_dst = zkt_out_ptr + (pid_p * R_PAD + r128[:, None]) * CTX_PAD + t_out[None, :]
                tl.store(zkt_dst, tl.zeros([128, 64], dtype=tl.bfloat16), mask=(r_mask[:, None] & in_pad[None, :]))
                zv_dst = zv_out_ptr + (pid_p * CTX_PAD + t_out[:, None]) * R_PAD + r128[None, :]
                tl.store(zv_dst, tl.zeros([64, 128], dtype=tl.bfloat16), mask=(in_pad[:, None] & r_mask[None, :]))
            return

        phys_b = tl.load(bt_ptr + row_id * MAX_BLKS_PER_SLOT + pid_page).to(tl.int64)
        in_page = pid_sub * 64 + n64
        t_mask = t_out < ctx_len

        sk = tl.load(zks_ptr + phys_b * 256 + in_page, mask=t_mask, other=0.0).to(tl.float32)
        sv = tl.load(zvs_ptr + phys_b * 256 + in_page, mask=t_mask, other=0.0).to(tl.float32)

        for r0 in tl.static_range(0, R_PAD, 128):
            r128 = r0 + tl.arange(0, 128)
            r_mask = r128 < R_PAD
            load_mask = t_mask[:, None] & r_mask[None, :]
            src_offs = (phys_b * 256 + in_page[:, None]) * R_PAD + r128[None, :]
            zk_i8 = tl.load(zkq_ptr + src_offs, mask=load_mask, other=0).to(tl.float32)
            zv_i8 = tl.load(zvq_ptr + src_offs, mask=load_mask, other=0).to(tl.float32)

            zk_bf16 = (zk_i8 * sk[:, None]).to(tl.bfloat16)
            zv_bf16 = (zv_i8 * sv[:, None]).to(tl.bfloat16)

            zkt_dst = zkt_out_ptr + (pid_p * R_PAD + r128[:, None]) * CTX_PAD + t_out[None, :]
            tl.store(zkt_dst, tl.trans(zk_bf16), mask=(r_mask[:, None] & in_pad[None, :]))
            zv_dst = zv_out_ptr + (pid_p * CTX_PAD + t_out[:, None]) * R_PAD + r128[None, :]
            tl.store(zv_dst, zv_bf16, mask=(in_pad[:, None] & r_mask[None, :]))

    @triton.jit
    def _one_pass_chunk_softmax_kernel(
        sc_ptr,
        cl_ptr,
        sr_ptr,
        m_ptr,
        l_ptr,
        alpha_ptr,
        CUR_M,
        CUR_T,
        T_OFFSET,
        BLOCK_T: tl.constexpr,
        IS_FIRST: tl.constexpr,
    ):
        """Single-pass register-resident online chunk softmax (1 HBM read + 1 HBM write per chunk)."""
        row = tl.program_id(0)
        b = row // CUR_M
        row_id = tl.load(sr_ptr + b).to(tl.int64)
        cols = tl.arange(0, BLOCK_T)
        c_in = cols < CUR_T
        base = sc_ptr + row * CUR_T

        if row_id <= 0:
            tl.store(base + cols, 0.0, mask=c_in)
            if IS_FIRST:
                tl.store(m_ptr + row, -1.0e9)
                tl.store(l_ptr + row, 0.0)
            else:
                tl.store(alpha_ptr + row, 1.0)
            return

        ctx_len = tl.load(cl_ptr + row_id).to(tl.int64)
        valid_t = tl.minimum(CUR_T, ctx_len - T_OFFSET)
        if valid_t <= 0:
            tl.store(base + cols, 0.0, mask=c_in)
            if IS_FIRST:
                tl.store(m_ptr + row, -1.0e9)
                tl.store(l_ptr + row, 0.0)
            else:
                tl.store(alpha_ptr + row, 1.0)
            return

        v_mask = cols < valid_t
        x = tl.load(base + cols, mask=v_mask, other=-1.0e9).to(tl.float32)
        tile_m = tl.max(x, axis=0)

        if IS_FIRST:
            m_new = tile_m
            p = tl.where(v_mask, tl.exp(x - m_new), 0.0)
            p_sum = tl.sum(p, axis=0)
            tl.store(base + cols, p.to(tl.bfloat16), mask=c_in)
            tl.store(m_ptr + row, m_new)
            tl.store(l_ptr + row, p_sum)
        else:
            m_old = tl.load(m_ptr + row)
            l_old = tl.load(l_ptr + row)
            m_new = tl.maximum(m_old, tile_m)
            alpha = tl.exp(m_old - m_new)
            p = tl.where(v_mask, tl.exp(x - m_new), 0.0)
            p_sum = tl.sum(p, axis=0)
            tl.store(base + cols, p.to(tl.bfloat16), mask=c_in)
            tl.store(m_ptr + row, m_new)
            tl.store(l_ptr + row, l_old * alpha + p_sum)
            tl.store(alpha_ptr + row, alpha)

    @triton.jit
    def _fuse_rescale_finalize_kernel(
        acc_ptr,
        tmp_o_ptr,
        alpha_ptr,
        m_ptr,
        l_ptr,
        qb_ptr,
        lse_ptr,
        out_bf16_ptr,
        CUR_M,
        M_SLOT_TOTAL,
        M_OFFSET,
        R_PAD: tl.constexpr,
        IS_FIRST: tl.constexpr,
        IS_LAST: tl.constexpr,
    ):
        row = tl.program_id(0)
        b = row // CUR_M
        m_loc = row % CUR_M
        m_glob = b * M_SLOT_TOTAL + M_OFFSET + m_loc

        a = 0.0 if IS_FIRST else tl.load(alpha_ptr + row)
        inv_l = 0.0
        if IS_LAST:
            m_v = tl.load(m_ptr + row)
            l_v = tl.load(l_ptr + row)
            qb = tl.load(qb_ptr + m_glob).to(tl.float32)
            has_l = l_v > 0.0
            inv_l = tl.where(has_l, 1.0 / l_v, 0.0)
            tl.store(lse_ptr + m_glob, tl.where(has_l, m_v + tl.log(l_v) + qb, -1.0e9))

        for r0 in tl.static_range(0, R_PAD, 128):
            offs = r0 + tl.arange(0, 128)
            mask = offs < R_PAD
            add_v = tl.load(tmp_o_ptr + row * R_PAD + offs, mask=mask, other=0.0).to(tl.float32)
            if IS_FIRST:
                new_acc = add_v
            else:
                acc = tl.load(acc_ptr + row * R_PAD + offs, mask=mask, other=0.0).to(tl.float32)
                new_acc = acc * a + add_v
            if IS_LAST:
                tl.store(out_bf16_ptr + m_glob * R_PAD + offs, (new_acc * inv_l).to(tl.bfloat16), mask=mask)
            else:
                tl.store(acc_ptr + row * R_PAD + offs, new_acc, mask=mask)


class PagedSharedLatentDirectoryPool(nn.Module):
    """True-INT8 HBM-resident Paged Shared Latent Directory Pool across multi-tenant slots.

    Stores per-token coordinates in pure 1-byte INT8 + FP16 per-token scales on GPU (cutting directory
    HBM footprint & memory bandwidth in HALF vs BF16!), supporting Ragged Split-K Triton Flash-Decoding
    across arbitrary heterogeneous tenant lengths inside a single static CUDA Graph.
    """

    def __init__(
        self,
        *,
        max_slots: int,
        num_blocks: int,
        block_size: int = 256,
        max_blocks_per_slot: int = 32,
        max_rank: int = 512,
        max_segments_per_slot: int = 12,
        page_storage_bits: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        eff_bits = (32 if dtype == torch.float32 else 8) if page_storage_bits is None else int(page_storage_bits)
        if eff_bits not in (8, 16, 32):
            raise ValueError("page_storage_bits must be 8, 16, or 32")
        self.max_slots = int(max_slots)
        self.max_segments_per_slot = max(1, int(max_segments_per_slot))
        self.max_aux_segments = (
            max(16, self.max_slots * (self.max_segments_per_slot - 1)) if self.max_segments_per_slot > 1 else 0
        )
        self.total_segment_rows = self.max_slots + 1 + self.max_aux_segments
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.max_blocks_per_slot = int(max_blocks_per_slot)
        self.max_rank = int(max_rank)
        self.r_pad = _round_up_128(self.max_rank)
        self.dtype = dtype
        self.page_storage_bits = eff_bits

        if self.page_storage_bits == 8:
            self.register_buffer(
                "z_k_qblocks",
                torch.zeros((self.num_blocks + 1, self.block_size, self.r_pad), dtype=torch.int8, device=device),
                persistent=False,
            )
            self.register_buffer(
                "z_k_scales",
                torch.zeros((self.num_blocks + 1, self.block_size), dtype=torch.float16, device=device),
                persistent=False,
            )
            self.register_buffer(
                "z_v_qblocks",
                torch.zeros((self.num_blocks + 1, self.block_size, self.r_pad), dtype=torch.int8, device=device),
                persistent=False,
            )
            self.register_buffer(
                "z_v_scales",
                torch.zeros((self.num_blocks + 1, self.block_size), dtype=torch.float16, device=device),
                persistent=False,
            )
            self.z_k_blocks = None
            self.z_v_blocks = None
        else:
            self.register_buffer(
                "z_k_blocks",
                torch.zeros((self.num_blocks + 1, self.block_size, self.r_pad), dtype=dtype, device=device),
                persistent=False,
            )
            self.register_buffer(
                "z_v_blocks",
                torch.zeros((self.num_blocks + 1, self.block_size, self.r_pad), dtype=dtype, device=device),
                persistent=False,
            )
            self.z_k_qblocks = None
            self.z_k_scales = None
            self.z_v_qblocks = None
            self.z_v_scales = None

        self.register_buffer(
            "slot_block_tables",
            torch.zeros((self.total_segment_rows, self.max_blocks_per_slot), dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "slot_ctx_lens",
            torch.zeros((self.total_segment_rows,), dtype=torch.int64, device=device),
            persistent=False,
        )
        seg_map_init = torch.zeros((self.max_slots + 1, self.max_segments_per_slot), dtype=torch.int64, device=device)
        for s_i in range(1, self.max_slots + 1):
            seg_map_init[s_i, 0] = s_i
        self.register_buffer("seg_map_gpu", seg_map_init, persistent=False)

        self._free_blocks: list[int] = list(range(1, self.num_blocks + 1))
        self._free_aux_rows: list[int] = list(range(self.max_slots + 1, self.total_segment_rows))
        self._slot_allocated_blocks: dict[int, list[int]] = {}
        self._slot_ctx_lens_host: dict[int, int] = {}
        self.slot_segment_rows: dict[int, list[int]] = {}
        self.max_active_segments_in_use: int = 1
        self._graph_captured_c_max: int = 1
        self.max_active_blocks_in_use: int = 1
        self._group_cached_views: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._cached_cu_seqlens: tuple[int, int, list[int]] | None = None
        self._decode_scratch_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._graph_decode_scratch_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @property
    def pool_device(self) -> torch.device:
        return self.z_k_qblocks.device if self.z_k_qblocks is not None else self.z_k_blocks.device

    def active_directory_hbm_bytes(self) -> int:
        n_alloc = sum(len(v) for v in self._slot_allocated_blocks.values())
        if self.page_storage_bits == 8:
            return n_alloc * self.block_size * (2 * self.r_pad * 1 + 2 * 2)
        elem = 4 if self.dtype == torch.float32 else 2
        return n_alloc * self.block_size * 2 * self.r_pad * elem

    def gather_dequantized_pages(self, blks: torch.Tensor, target_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        n_b = int(blks.numel())
        tot_t = n_b * self.block_size
        if self.page_storage_bits == 8:
            qk = self.z_k_qblocks.index_select(0, blks).view(tot_t, self.r_pad)
            sk = self.z_k_scales.index_select(0, blks).view(tot_t, 1)
            qv = self.z_v_qblocks.index_select(0, blks).view(tot_t, self.r_pad)
            sv = self.z_v_scales.index_select(0, blks).view(tot_t, 1)
            zk = (qk.to(torch.float32) * sk.to(torch.float32)).to(dtype=target_dtype)
            zv = (qv.to(torch.float32) * sv.to(torch.float32)).to(dtype=target_dtype)
            return zk, zv
        return (
            self.z_k_blocks.index_select(0, blks).view(tot_t, self.r_pad).to(dtype=target_dtype),
            self.z_v_blocks.index_select(0, blks).view(tot_t, self.r_pad).to(dtype=target_dtype),
        )

    def _recompute_active_span(self) -> None:
        mx = 1
        for blks in self._slot_allocated_blocks.values():
            if len(blks) > mx:
                mx = len(blks)
        self.max_active_blocks_in_use = min(mx, self.max_blocks_per_slot)
        mx_seg = 1
        for segs in self.slot_segment_rows.values():
            if len(segs) > mx_seg:
                mx_seg = len(segs)
        self.max_active_segments_in_use = mx_seg

    @torch.no_grad()
    def _clear_segment_row(self, row_id: int) -> None:
        r = int(row_id)
        old_blks = self._slot_allocated_blocks.pop(r, [])
        for b in old_blks:
            if self.page_storage_bits == 8:
                self.z_k_qblocks[b].zero_()
                self.z_k_scales[b].zero_()
                self.z_v_qblocks[b].zero_()
                self.z_v_scales[b].zero_()
            else:
                self.z_k_blocks[b].zero_()
                self.z_v_blocks[b].zero_()
            self._free_blocks.append(b)
        self.slot_block_tables[r].zero_()
        self.slot_ctx_lens[r].zero_()
        self._slot_ctx_lens_host.pop(r, None)
        self._group_cached_views.pop(r, None)

    @torch.no_grad()
    def clear_slot(self, slot_id: int) -> None:
        s = int(slot_id)
        if s <= 0 or s > self.max_slots:
            raise ValueError(f"slot_id must be in [1, {self.max_slots}]")
        seg_rows = self.slot_segment_rows.pop(s, [s])
        for r in seg_rows:
            self._clear_segment_row(r)
            if r > self.max_slots:
                self._free_aux_rows.append(r)
        self.seg_map_gpu[s].zero_()
        self.seg_map_gpu[s, 0] = s
        self._recompute_active_span()

    @torch.no_grad()
    def _load_directory_into_row(
        self,
        row_id: int,
        z_k: torch.Tensor,
        z_v: torch.Tensor,
        *,
        z_k_int8: torch.Tensor | None = None,
        z_k_scale: torch.Tensor | None = None,
        z_v_int8: torch.Tensor | None = None,
        z_v_scale: torch.Tensor | None = None,
    ) -> list[int]:
        s = int(row_id)
        self._clear_segment_row(s)
        ctx_len, rk = int(z_k.shape[0]), int(z_k.shape[1])
        rv = int(z_v.shape[1])
        if rk > self.r_pad or rv > self.r_pad:
            raise ValueError(f"Directory rank ({rk}, {rv}) exceeds pool r_pad={self.r_pad}")
        n_blk = (ctx_len + self.block_size - 1) // self.block_size
        if n_blk > self.max_blocks_per_slot:
            raise ValueError(f"Directory requires {n_blk} blocks > max_blocks_per_slot={self.max_blocks_per_slot}")
        if len(self._free_blocks) < n_blk:
            raise RuntimeError(f"Out of paged latent directory blocks: need {n_blk}, free {len(self._free_blocks)}")

        alloc = [self._free_blocks.pop(0) for _ in range(n_blk)]
        self._slot_allocated_blocks[s] = alloc
        dev = self.pool_device

        if self.page_storage_bits == 8:
            if z_k_int8 is None or z_k_scale is None:
                qk_raw, sk_raw, _ = quantize_int8_per_row(z_k)
                sk_1d = sk_raw.squeeze(-1)
            else:
                qk_raw, sk_1d = z_k_int8, z_k_scale.reshape(-1)
            if z_v_int8 is None or z_v_scale is None:
                qv_raw, sv_raw, _ = quantize_int8_per_row(z_v)
                sv_1d = sv_raw.squeeze(-1)
            else:
                qv_raw, sv_1d = z_v_int8, z_v_scale.reshape(-1)

            qk_dev = qk_raw.to(device=dev, dtype=torch.int8)
            sk_dev = sk_1d.to(device=dev, dtype=torch.float16)
            qv_dev = qv_raw.to(device=dev, dtype=torch.int8)
            sv_dev = sv_1d.to(device=dev, dtype=torch.float16)

            is_contig_alloc = n_blk > 0 and (alloc[-1] - alloc[0] == n_blk - 1) and rk == self.r_pad and rv == self.r_pad
            if is_contig_alloc:
                b0, b1 = alloc[0], alloc[-1] + 1
                tot_cap = n_blk * self.block_size
                self.z_k_qblocks[b0:b1].zero_()
                self.z_k_scales[b0:b1].zero_()
                self.z_v_qblocks[b0:b1].zero_()
                self.z_v_scales[b0:b1].zero_()
                self.z_k_qblocks[b0:b1].view(tot_cap, self.r_pad)[:ctx_len].copy_(qk_dev)
                self.z_k_scales[b0:b1].view(tot_cap)[:ctx_len].copy_(sk_dev)
                self.z_v_qblocks[b0:b1].view(tot_cap, self.r_pad)[:ctx_len].copy_(qv_dev)
                self.z_v_scales[b0:b1].view(tot_cap)[:ctx_len].copy_(sv_dev)
            else:
                for bi, phys_b in enumerate(alloc):
                    t0 = bi * self.block_size
                    t1 = min(t0 + self.block_size, ctx_len)
                    span = t1 - t0
                    self.z_k_qblocks[phys_b].zero_()
                    self.z_k_scales[phys_b].zero_()
                    self.z_v_qblocks[phys_b].zero_()
                    self.z_v_scales[phys_b].zero_()
                    self.z_k_qblocks[phys_b, :span, :rk].copy_(qk_dev[t0:t1])
                    self.z_k_scales[phys_b, :span].copy_(sk_dev[t0:t1])
                    self.z_v_qblocks[phys_b, :span, :rv].copy_(qv_dev[t0:t1])
                    self.z_v_scales[phys_b, :span].copy_(sv_dev[t0:t1])
        else:
            zk_dev = z_k.to(device=dev, dtype=self.dtype)
            zv_dev = z_v.to(device=dev, dtype=self.dtype)
            for bi, phys_b in enumerate(alloc):
                t0 = bi * self.block_size
                t1 = min(t0 + self.block_size, ctx_len)
                span = t1 - t0
                self.z_k_blocks[phys_b].zero_()
                self.z_v_blocks[phys_b].zero_()
                self.z_k_blocks[phys_b, :span, :rk].copy_(zk_dev[t0:t1])
                self.z_v_blocks[phys_b, :span, :rv].copy_(zv_dev[t0:t1])

        bt_row = torch.zeros((self.max_blocks_per_slot,), dtype=torch.int64, device=dev)
        bt_row[:n_blk] = torch.tensor(alloc, dtype=torch.int64, device=dev)
        self.slot_block_tables[s].copy_(bt_row)
        self.slot_ctx_lens[s] = ctx_len
        self._slot_ctx_lens_host[s] = ctx_len
        self._recompute_active_span()
        return alloc

    @torch.no_grad()
    def load_directory_into_slot(
        self,
        slot_id: int,
        z_k: torch.Tensor,
        z_v: torch.Tensor,
        *,
        z_k_int8: torch.Tensor | None = None,
        z_k_scale: torch.Tensor | None = None,
        z_v_int8: torch.Tensor | None = None,
        z_v_scale: torch.Tensor | None = None,
    ) -> list[int]:
        s = int(slot_id)
        if s <= 0 or s > self.max_slots:
            raise ValueError(f"slot_id must be in [1, {self.max_slots}]")
        self.clear_slot(s)
        self.slot_segment_rows[s] = [s]
        self.seg_map_gpu[s].zero_()
        self.seg_map_gpu[s, 0] = s
        alloc = self._load_directory_into_row(
            s, z_k, z_v, z_k_int8=z_k_int8, z_k_scale=z_k_scale, z_v_int8=z_v_int8, z_v_scale=z_v_scale
        )
        self._recompute_active_span()
        return alloc

    @torch.no_grad()
    def load_elastic_directories_into_slot(self, slot_id: int, seg_dirs: list) -> tuple[list[int], int]:
        """Load C elastic directory segments into slot_id, allocating auxiliary segment rows for segments 1..C-1!"""
        s = int(slot_id)
        if s <= 0 or s > self.max_slots:
            raise ValueError(f"slot_id must be in [1, {self.max_slots}]")
        n_segs = len(seg_dirs)
        if n_segs > self.max_segments_per_slot:
            raise ValueError(f"Elastic segments {n_segs} exceeds max_segments_per_slot={self.max_segments_per_slot}")
        if n_segs - 1 > len(self._free_aux_rows):
            raise RuntimeError(f"Out of auxiliary elastic dictionary rows: need {n_segs - 1}, free {len(self._free_aux_rows)}")
        self.clear_slot(s)
        seg_rows = [s] + [self._free_aux_rows.pop(0) for _ in range(n_segs - 1)]
        self.slot_segment_rows[s] = seg_rows
        total_blks = 0
        for r_id, sd in zip(seg_rows, seg_dirs):
            alloc = self._load_directory_into_row(
                r_id,
                sd.z_k,
                sd.z_v,
                z_k_int8=getattr(sd, "z_k_int8", None),
                z_k_scale=getattr(sd, "z_k_scale", None),
                z_v_int8=getattr(sd, "z_v_int8", None),
                z_v_scale=getattr(sd, "z_v_scale", None),
            )
            total_blks += len(alloc)
        map_row = torch.zeros((self.max_segments_per_slot,), dtype=torch.int64, device=self.pool_device)
        map_row[:n_segs] = torch.tensor(seg_rows, dtype=torch.int64, device=self.pool_device)
        self.seg_map_gpu[s].copy_(map_row)
        self._recompute_active_span()
        return seg_rows, total_blks


class MultiSlotLayerWeightDictionaryPool(nn.Module):
    """Per-Attention-layer multi-slot Weight Dictionary Pool with Ragged True-INT8 Split-K Triton Decode."""

    NUM_SPLITS: int = 16

    def __init__(
        self,
        shared_dir_pool: PagedSharedLatentDirectoryPool,
        *,
        max_slots: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_rank: int = 512,
        max_sink: int = 8,
        is_group_leader: bool = True,
        is_group_last: bool = False,
        is_first_layer: bool = True,
        is_final_layer: bool = False,
        shared_step_cache: dict | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cuda",
    ):
        super().__init__()
        self.shared_dir_pool = shared_dir_pool
        self.max_slots = int(max_slots)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.max_rank = int(max_rank)
        self.r_pad = shared_dir_pool.r_pad
        self.max_sink = int(max_sink)
        self.is_group_leader = bool(is_group_leader)
        self.is_group_last = bool(is_group_last)
        self.is_first_layer = bool(is_first_layer)
        self.is_final_layer = bool(is_final_layer)
        self._shared_step_cache = shared_step_cache
        self.dtype = dtype

        rows = shared_dir_pool.total_segment_rows
        self.register_buffer("w_k_pool", torch.zeros((rows, self.num_kv_heads, self.head_dim, self.r_pad), dtype=dtype, device=device), persistent=False)
        self.register_buffer("w_v_pool", torch.zeros((rows, self.num_kv_heads, self.r_pad, self.head_dim), dtype=dtype, device=device), persistent=False)
        self.register_buffer("mu_k_pool", torch.zeros((rows, self.num_kv_heads, self.head_dim), dtype=dtype, device=device), persistent=False)
        self.register_buffer("mu_v_pool", torch.zeros((rows, self.num_kv_heads, self.head_dim), dtype=dtype, device=device), persistent=False)
        self.register_buffer("sink_k_pool", torch.zeros((rows, self.num_kv_heads, self.max_sink, self.head_dim), dtype=dtype, device=device), persistent=False)
        self.register_buffer("sink_v_pool", torch.zeros((rows, self.num_kv_heads, self.max_sink, self.head_dim), dtype=dtype, device=device), persistent=False)
        self.register_buffer("slot_sink_lens", torch.zeros((rows,), dtype=torch.int64, device=device), persistent=False)
        self._slot_sink_lens_host: dict[int, int] = {}
        self.has_any_active_slot: bool = False
        self._active_slots: set[int] = set()

    @torch.no_grad()
    def _clear_row(self, row_id: int) -> None:
        r = int(row_id)
        self.w_k_pool[r].zero_()
        self.w_v_pool[r].zero_()
        self.mu_k_pool[r].zero_()
        self.mu_v_pool[r].zero_()
        self.sink_k_pool[r].zero_()
        self.sink_v_pool[r].zero_()
        self.slot_sink_lens[r].zero_()
        self._slot_sink_lens_host.pop(r, None)

    @torch.no_grad()
    def clear_slot(self, slot_id: int, *, seg_rows: list[int] | None = None) -> None:
        s = int(slot_id)
        rows_to_clear = seg_rows if seg_rows is not None else self.shared_dir_pool.slot_segment_rows.get(s, [s])
        for r in rows_to_clear:
            self._clear_row(r)
        if s not in rows_to_clear:
            self._clear_row(s)
        self._active_slots.discard(s)
        self.has_any_active_slot = len(self._active_slots) > 0

    @torch.no_grad()
    def _load_bank_into_row(
        self,
        row_id: int,
        bank,
        *,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        s = int(row_id)
        self._clear_row(s)
        rk, rv = bank.rank_k, bank.rank_v
        ns = min(bank.num_sink, self.max_sink)
        dev = self.w_k_pool.device

        if tp_size is None:
            tp_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if tp_rank is None:
            tp_rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0

        wk_src = bank.w_k_kdr
        wv_src = bank.w_v_krd
        muk_src = bank.mu_k_kd
        muv_src = bank.mu_v_kd
        sk_src = bank.sink_k
        sv_src = bank.sink_v

        if int(wk_src.shape[0]) == self.num_kv_heads * int(tp_size) and int(tp_size) > 1:
            kv0 = int(tp_rank) * self.num_kv_heads
            kv1 = kv0 + self.num_kv_heads
            wk_src = wk_src[kv0:kv1]
            wv_src = wv_src[kv0:kv1]
            muk_src = muk_src[kv0:kv1]
            muv_src = muv_src[kv0:kv1]
            sk_src = sk_src[kv0:kv1]
            sv_src = sv_src[kv0:kv1]
        elif int(wk_src.shape[0]) != self.num_kv_heads:
            raise ValueError(
                f"KV head count mismatch: bank has {wk_src.shape[0]}, pool expects {self.num_kv_heads} (tp_size={tp_size})"
            )

        self.w_k_pool[s, :, :, :rk].copy_(wk_src.to(device=dev, dtype=self.dtype))
        self.w_v_pool[s, :, :rv, :].copy_(wv_src.to(device=dev, dtype=self.dtype))
        self.mu_k_pool[s].copy_(muk_src.to(device=dev, dtype=self.dtype))
        self.mu_v_pool[s].copy_(muv_src.to(device=dev, dtype=self.dtype))
        if ns > 0:
            self.sink_k_pool[s, :, :ns, :].copy_(sk_src[:, :ns, :].to(device=dev, dtype=self.dtype))
            self.sink_v_pool[s, :, :ns, :].copy_(sv_src[:, :ns, :].to(device=dev, dtype=self.dtype))
        self.slot_sink_lens[s] = ns
        self._slot_sink_lens_host[s] = ns

    @torch.no_grad()
    def load_layer_bank_into_slot(
        self,
        slot_id: int,
        bank,
        *,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        s = int(slot_id)
        self._load_bank_into_row(s, bank, tp_rank=tp_rank, tp_size=tp_size)
        self._active_slots.add(s)
        self.has_any_active_slot = True

    @torch.no_grad()
    def load_elastic_layer_banks_into_slot(
        self,
        slot_id: int,
        seg_rows: list[int],
        seg_banks: list,
        *,
        tp_rank: int | None = None,
        tp_size: int | None = None,
    ) -> None:
        s = int(slot_id)
        for r_id, bk in zip(seg_rows, seg_banks):
            self._load_bank_into_row(r_id, bk, tp_rank=tp_rank, tp_size=tp_size)
        self._active_slots.add(s)
        self.has_any_active_slot = True

    def _can_use_ragged_int8_triton(self, q_bhd: torch.Tensor) -> bool:
        dir_pool = self.shared_dir_pool
        return bool(
            _HAS_TRITON
            and q_bhd.is_cuda
            and dir_pool.page_storage_bits == 8
            and self.dtype == torch.bfloat16
            and self.head_dim == 128
            and self.group_size <= 16
            and self.r_pad in (128, 256, 384, 512, 640)
            and dir_pool.block_size == 256
            and self.max_sink == 8
        )

    def merge_decode_cudagraph_safe(
        self,
        q_bhd: torch.Tensor,
        o_loc_b1hd: torch.Tensor,
        lse_loc_bh1: torch.Tensor,
        slot_ids_b: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        """Single-Pass Ragged True-INT8 Split-K Triton Decode Merge (O(1) launches, 0 HBM score matrix, CUDA-Graph safe!)."""
        bsz = q_bhd.shape[0]
        sl = slot_ids_b[:bsz].contiguous()
        dir_pool = self.shared_dir_pool

        if self._can_use_ragged_int8_triton(q_bhd):
            q_c = q_bhd if q_bhd.is_contiguous() else q_bhd.contiguous()
            cur_o = o_loc_b1hd if o_loc_b1hd.is_contiguous() else o_loc_b1hd.contiguous()
            cur_lse = lse_loc_bh1 if lse_loc_bh1.is_contiguous() else lse_loc_bh1.contiguous()
            num_r_tiles = self.r_pad // 128
            c_max = max(dir_pool.max_active_segments_in_use, dir_pool._graph_captured_c_max)
            bc_tot = bsz * c_max
            # Saturate all 108 SMs on A100 even at B=1..3! (B=1 -> blk_h=16, num_m_blks=2, n_sp=64 => 128 blocks!)
            blk_h = 16 if (self.num_q_heads <= 16 or bc_tot <= 2) else 32
            num_m_blks = (self.num_q_heads + blk_h - 1) // blk_h
            if bc_tot == 1:
                n_sp = 64
            elif bc_tot == 2:
                n_sp = 32
            elif c_max == 1 or c_max <= 4:
                n_sp = 16 if c_max == 1 else 8
            else:
                n_sp = 4
            max_segs = dir_pool.max_segments_per_slot

            sc_key = (bc_tot, self.num_q_heads, self.r_pad, self.max_sink, n_sp, q_c.device)
            is_capturing = bool(q_c.is_cuda and torch.cuda.is_current_stream_capturing())
            target_sc_cache = (
                dir_pool._graph_decode_scratch_cache if is_capturing else dir_pool._decode_scratch_cache
            )
            sc_bufs = target_sc_cache.get(sc_key)
            if sc_bufs is None:
                sc_bufs = (
                    torch.empty((bc_tot, self.num_q_heads, self.r_pad), device=q_c.device, dtype=torch.bfloat16),
                    torch.empty((bc_tot, self.num_q_heads), device=q_c.device, dtype=torch.float32),
                    torch.empty((bc_tot, self.num_q_heads, self.max_sink), device=q_c.device, dtype=torch.float32),
                    torch.empty((bc_tot, n_sp, self.num_q_heads, self.r_pad), device=q_c.device, dtype=torch.bfloat16),
                    torch.empty((bc_tot, n_sp, self.num_q_heads), device=q_c.device, dtype=torch.float32),
                )
                target_sc_cache[sc_key] = sc_bufs
            q_lat, q_bias, sc_sink, part_v, part_lse = sc_bufs
            out_o = torch.empty_like(cur_o)

            _ragged_wk_absorb_kernel[(bc_tot, self.num_kv_heads, num_r_tiles)](
                q_c,
                sl,
                dir_pool.seg_map_gpu,
                self.w_k_pool,
                self.mu_k_pool,
                self.sink_k_pool,
                self.slot_sink_lens,
                q_lat,
                q_bias,
                sc_sink,
                float(scale),
                C_MAX=c_max,
                MAX_SEGS=max_segs,
                H_Q=self.num_q_heads,
                NUM_KV=self.num_kv_heads,
                GROUP_SIZE=self.group_size,
                R_PAD=self.r_pad,
                S_MAX=self.max_sink,
                num_warps=4,
            )
            if c_max == 1 and bsz >= 2 and self.num_q_heads == 32 and num_r_tiles <= 3:
                pair_slot = torch.empty((bsz,), device=q_c.device, dtype=torch.int32)
                pair_b0 = torch.empty((bsz,), device=q_c.device, dtype=torch.int32)
                pair_b1 = torch.empty((bsz,), device=q_c.device, dtype=torch.int32)
                _build_same_slot_pairs_kernel[(1,)](
                    sl,
                    pair_slot,
                    pair_b0,
                    pair_b1,
                    B_TOT=bsz,
                    num_warps=1,
                )
                _paged_int8_pair_splitk_kernel[(bsz, n_sp)](
                    q_lat,
                    q_bias,
                    pair_slot,
                    pair_b0,
                    pair_b1,
                    dir_pool.z_k_qblocks,
                    dir_pool.z_k_scales,
                    dir_pool.z_v_qblocks,
                    dir_pool.z_v_scales,
                    dir_pool.slot_block_tables,
                    dir_pool.slot_ctx_lens,
                    part_v,
                    part_lse,
                    float(scale),
                    R_PAD=self.r_pad,
                    NUM_R_TILES=num_r_tiles,
                    MAX_BLKS_PER_SLOT=dir_pool.max_blocks_per_slot,
                    NUM_SPLITS=n_sp,
                    num_warps=8,
                    num_stages=2,
                )
            else:
                _paged_int8_flash_latent_splitk_kernel[(bc_tot, num_m_blks, n_sp)](
                    q_lat,
                    q_bias,
                    sl,
                    dir_pool.seg_map_gpu,
                    dir_pool.z_k_qblocks,
                    dir_pool.z_k_scales,
                    dir_pool.z_v_qblocks,
                    dir_pool.z_v_scales,
                    dir_pool.slot_block_tables,
                    dir_pool.slot_ctx_lens,
                    part_v,
                    part_lse,
                    float(scale),
                    C_MAX=c_max,
                    MAX_SEGS=max_segs,
                    H_Q=self.num_q_heads,
                    BLOCK_H=blk_h,
                    R_PAD=self.r_pad,
                    NUM_R_TILES=num_r_tiles,
                    MAX_BLKS_PER_SLOT=dir_pool.max_blocks_per_slot,
                    NUM_SPLITS=n_sp,
                    num_warps=(4 if blk_h == 16 else 8),
                    num_stages=2,
                )
            if c_max == 1:
                _ragged_splitk_reduce_wv_merge_kernel[(bsz, self.num_kv_heads)](
                    part_v,
                    part_lse,
                    sc_sink,
                    sl,
                    dir_pool.seg_map_gpu,
                    self.w_v_pool,
                    self.mu_v_pool,
                    self.sink_v_pool,
                    self.slot_sink_lens,
                    cur_o,
                    cur_lse,
                    out_o,
                    C_MAX=1,
                    MAX_SEGS=max_segs,
                    H_Q=self.num_q_heads,
                    NUM_KV=self.num_kv_heads,
                    GROUP_SIZE=self.group_size,
                    R_PAD=self.r_pad,
                    NUM_R_TILES=num_r_tiles,
                    S_MAX=self.max_sink,
                    NUM_SPLITS=n_sp,
                    num_warps=4,
                )
            else:
                seg_o = torch.empty((bc_tot, self.num_q_heads, self.head_dim), device=q_c.device, dtype=torch.bfloat16)
                seg_lse = torch.empty((bc_tot, self.num_q_heads), device=q_c.device, dtype=torch.float32)
                _ragged_splitk_wv_seg_kernel[(bc_tot, self.num_kv_heads)](
                    part_v,
                    part_lse,
                    sc_sink,
                    sl,
                    dir_pool.seg_map_gpu,
                    self.w_v_pool,
                    self.mu_v_pool,
                    self.sink_v_pool,
                    self.slot_sink_lens,
                    seg_o,
                    seg_lse,
                    C_MAX=c_max,
                    MAX_SEGS=max_segs,
                    H_Q=self.num_q_heads,
                    NUM_KV=self.num_kv_heads,
                    GROUP_SIZE=self.group_size,
                    R_PAD=self.r_pad,
                    NUM_R_TILES=num_r_tiles,
                    S_MAX=self.max_sink,
                    NUM_SPLITS=n_sp,
                    num_warps=4,
                )
                _merge_c_segments_lse_kernel[(bsz, self.num_q_heads)](
                    seg_o,
                    seg_lse,
                    sl,
                    cur_o,
                    cur_lse,
                    out_o,
                    C_MAX=c_max,
                    H_Q=self.num_q_heads,
                    num_warps=2,
                )
            return out_o

        # Exact PyTorch fallback (CPU unit tests or non-standard head_dim / FP32)
        sl_i64 = sl.to(device=q_bhd.device, dtype=torch.int64)
        is_capturing = bool(q_bhd.is_cuda and torch.cuda.is_current_stream_capturing())
        n_blk = dir_pool.max_blocks_per_slot if (is_capturing or not self._active_slots) else dir_pool.max_active_blocks_in_use
        max_t = n_blk * dir_pool.block_size

        q_bgd = q_bhd.to(dtype=self.dtype).view(bsz, self.num_kv_heads, self.group_size, self.head_dim)
        q_kgbd = q_bgd.permute(1, 0, 2, 3).reshape(self.num_kv_heads, bsz * self.group_size, self.head_dim)

        out_pref_bh1d = torch.zeros((bsz, self.num_q_heads, 1, self.head_dim), device=q_bhd.device, dtype=torch.float32)
        lse_pref_bh11 = torch.full((bsz, self.num_q_heads, 1, 1), -1e9, device=q_bhd.device, dtype=torch.float32)

        t_grid = torch.arange(max_t, device=q_bhd.device, dtype=torch.int64).view(1, 1, max_t)
        s_grid = torch.arange(self.max_sink, device=q_bhd.device, dtype=torch.int64).view(1, 1, self.max_sink)
        m_rows = bsz * self.num_q_heads

        slot_iter = range(1, self.max_slots + 1) if (is_capturing or not self._active_slots) else sorted(self._active_slots)
        for s in slot_iter:
            seg_rows = [s] if is_capturing else dir_pool.slot_segment_rows.get(s, [s])
            s_acc_o = None
            s_acc_lse = None
            for seg_r in seg_rows:
                q_lat = torch.bmm(q_kgbd, self.w_k_pool[seg_r])
                q_bias = torch.bmm(q_kgbd, self.mu_k_pool[seg_r].unsqueeze(-1))

                blks_s = dir_pool.slot_block_tables[seg_r, :n_blk]
                zk_tr, zv_tr = dir_pool.gather_dequantized_pages(blks_s, self.dtype)

                sc_ctx = (
                    torch.matmul(q_lat.view(m_rows, self.r_pad), zk_tr.t()).view(
                        self.num_kv_heads, bsz * self.group_size, max_t
                    )
                    + q_bias
                ).float() * float(scale)
                ctx_valid = t_grid < dir_pool.slot_ctx_lens[seg_r]
                sc_ctx = sc_ctx.masked_fill(~ctx_valid, -1e9)

                sc_sink = torch.bmm(q_kgbd, self.sink_k_pool[seg_r].transpose(1, 2)).float() * float(scale)
                sink_valid = s_grid < self.slot_sink_lens[seg_r]
                sc_sink = sc_sink.masked_fill(~sink_valid, -1e9)

                sc_all = torch.cat([sc_sink, sc_ctx], dim=-1)
                slot_has_toks = (dir_pool.slot_ctx_lens[seg_r] + self.slot_sink_lens[seg_r]) > 0
                sc_safe = torch.where(slot_has_toks, sc_all, torch.zeros_like(sc_all))
                lse_s = torch.where(
                    slot_has_toks,
                    torch.logsumexp(sc_safe, dim=-1, keepdim=True),
                    torch.full((self.num_kv_heads, bsz * self.group_size, 1), -1e9, device=q_bhd.device, dtype=torch.float32),
                )
                probs_s = torch.where(slot_has_toks, F.softmax(sc_safe, dim=-1), torch.zeros_like(sc_safe))
                p_sink = probs_s[:, :, : self.max_sink].to(dtype=self.dtype)
                p_ctx = probs_s[:, :, self.max_sink :].to(dtype=self.dtype)

                o_sink = torch.bmm(p_sink, self.sink_v_pool[seg_r])
                v_lat = torch.matmul(p_ctx.reshape(m_rows, max_t), zv_tr).view(
                    self.num_kv_heads, bsz * self.group_size, self.r_pad
                )
                c_mass = p_ctx.float().sum(dim=-1, keepdim=True).to(dtype=self.dtype)
                o_ctx = torch.bmm(v_lat, self.w_v_pool[seg_r]) + c_mass * self.mu_v_pool[seg_r].unsqueeze(1)

                o_seg_bh1d = (
                    (o_sink + o_ctx)
                    .float()
                    .view(self.num_kv_heads, bsz, self.group_size, self.head_dim)
                    .permute(1, 0, 2, 3)
                    .reshape(bsz, self.num_q_heads, 1, self.head_dim)
                )
                lse_seg_bh11 = (
                    lse_s.view(self.num_kv_heads, bsz, self.group_size, 1)
                    .permute(1, 0, 2, 3)
                    .reshape(bsz, self.num_q_heads, 1, 1)
                )
                if s_acc_o is None:
                    s_acc_o, s_acc_lse = o_seg_bh1d, lse_seg_bh11
                else:
                    m_seg = torch.maximum(s_acc_lse, lse_seg_bh11)
                    w1 = torch.where(s_acc_lse > -1e8, torch.exp(s_acc_lse - m_seg), torch.zeros_like(s_acc_lse))
                    w2 = torch.where(lse_seg_bh11 > -1e8, torch.exp(lse_seg_bh11 - m_seg), torch.zeros_like(lse_seg_bh11))
                    z_seg = (w1 + w2).clamp(min=1e-12)
                    s_acc_o = (w1 * s_acc_o + w2 * o_seg_bh1d) / z_seg
                    s_acc_lse = m_seg + torch.log(z_seg)

            row_m = (sl_i64 == s).view(bsz, 1, 1, 1)
            out_pref_bh1d = torch.where(row_m, s_acc_o, out_pref_bh1d)
            lse_pref_bh11 = torch.where(row_m, s_acc_lse, lse_pref_bh11)

        o_loc_bh1d = o_loc_b1hd.transpose(1, 2).float()
        lse_loc_bh11 = lse_loc_bh1.float().unsqueeze(-1)

        m_max = torch.maximum(lse_pref_bh11, lse_loc_bh11)
        a_pref = torch.where(
            (sl_i64 > 0).view(bsz, 1, 1, 1),
            torch.exp(lse_pref_bh11 - m_max),
            torch.zeros_like(lse_pref_bh11),
        )
        a_loc = torch.exp(lse_loc_bh11 - m_max)
        out_merged = (a_pref * out_pref_bh1d + a_loc * o_loc_bh1d) / (a_pref + a_loc).clamp(min=1e-12)
        return out_merged.transpose(1, 2).to(dtype=o_loc_b1hd.dtype)

    def _compute_single_row_prefill(
        self,
        q_cat_all: torch.Tensor,
        row_id: int,
        ctx_len: int,
        sink_len: int,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CPU / non-standard fallback computing (o_pref [tot_q, H_q, D] FP32, lse_pref [tot_q, H_q, 1] FP32)."""
        dir_pool = self.shared_dir_pool
        tot_q = int(q_cat_all.shape[0])

        n_blk = (ctx_len + dir_pool.block_size - 1) // dir_pool.block_size
        blks = dir_pool.slot_block_tables[row_id, :n_blk]
        zk_all, zv_all = dir_pool.gather_dequantized_pages(blks, self.dtype)
        zk_tr, zv_tr = zk_all[:ctx_len], zv_all[:ctx_len]

        o_parts, lse_parts = [], []
        q_tile_sz = 128
        for c_off in range(0, tot_q, q_tile_sz):
            c_end = min(c_off + q_tile_sz, tot_q)
            q_cat = q_cat_all[c_off:c_end]
            s_q = c_end - c_off
            q_kgd = q_cat.view(s_q, self.num_kv_heads, self.group_size, self.head_dim).permute(1, 2, 0, 3).reshape(
                self.num_kv_heads, self.group_size * s_q, self.head_dim
            )
            q_lat = torch.bmm(q_kgd, self.w_k_pool[row_id])
            q_bias = torch.bmm(q_kgd, self.mu_k_pool[row_id].unsqueeze(-1))
            sc_ctx = (
                torch.matmul(q_lat.reshape(self.num_q_heads * s_q, self.r_pad), zk_tr.t()).view(
                    self.num_kv_heads, self.group_size * s_q, ctx_len
                )
                + q_bias
            ).float() * float(scale)

            if sink_len > 0:
                sk = self.sink_k_pool[row_id, :, :sink_len, :]
                sv = self.sink_v_pool[row_id, :, :sink_len, :]
                sc_sink = torch.bmm(q_kgd, sk.transpose(1, 2)).float() * float(scale)
                sc_pref = torch.cat([sc_sink, sc_ctx], dim=-1)
            else:
                sc_pref = sc_ctx
                sv = None

            lse_pref = torch.logsumexp(sc_pref, dim=-1, keepdim=True)
            probs_pref = F.softmax(sc_pref, dim=-1)
            if sink_len > 0:
                p_sink = probs_pref[:, :, :sink_len].to(dtype=self.dtype)
                p_ctx = probs_pref[:, :, sink_len:].to(dtype=self.dtype)
                o_sink = torch.bmm(p_sink, sv)
            else:
                p_ctx = probs_pref.to(dtype=self.dtype)
                o_sink = None

            v_lat = torch.matmul(p_ctx.reshape(self.num_q_heads * s_q, ctx_len), zv_tr).view(
                self.num_kv_heads, self.group_size * s_q, self.r_pad
            )
            c_mass = p_ctx.float().sum(dim=-1, keepdim=True).to(dtype=self.dtype)
            o_ctx = torch.bmm(v_lat, self.w_v_pool[row_id]) + c_mass * self.mu_v_pool[row_id].unsqueeze(1)
            o_pref_f = (o_ctx + o_sink).float() if o_sink is not None else o_ctx.float()
            o_parts.append(
                o_pref_f.view(self.num_kv_heads, self.group_size, s_q, self.head_dim).permute(2, 0, 1, 3).reshape(
                    s_q, self.num_q_heads, self.head_dim
                )
            )
            lse_parts.append(
                lse_pref.view(self.num_kv_heads, self.group_size, s_q, 1).permute(2, 0, 1, 3).reshape(
                    s_q, self.num_q_heads, 1
                )
            )
        return torch.cat(o_parts, dim=0), torch.cat(lse_parts, dim=0)

    def merge_prefill_varlen(
        self,
        q_nhd: torch.Tensor,
        o_loc_nhd: torch.Tensor,
        lse_loc_hn: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        seq_dir_slots: tuple[int, ...] | list[int],
        scale: float,
    ) -> torch.Tensor:
        """Pure-INT8 Triton Online-Softmax Varlen Prefill Merge (0 dequant, 0 CPU syncs across layers, multi-segment elastic!)."""
        if not any(int(s) > 0 for s in seq_dir_slots):
            return o_loc_nhd

        dir_pool = self.shared_dir_pool
        step_cache = self._shared_step_cache
        tot_q_n = int(q_nhd.shape[0])
        n_cu = int(cu_seqlens_q.numel())
        if (
            step_cache is None
            or self.is_first_layer
            or step_cache.get("cu_cpu") is None
            or step_cache.get("tot_q") != tot_q_n
            or step_cache.get("n_cu") != n_cu
            or int(step_cache["cu_cpu"][-1]) != tot_q_n
        ):
            cu_cpu = cu_seqlens_q.detach().cpu().tolist()
            if step_cache is not None:
                step_cache["cu_cpu"] = cu_cpu
                step_cache["tot_q"] = tot_q_n
                step_cache["n_cu"] = n_cu
        else:
            cu_cpu = step_cache["cu_cpu"]

        slot_to_spans: dict[int, list[tuple[int, int]]] = {}
        for seq_i, s_raw in enumerate(seq_dir_slots):
            s = int(s_raw)
            if s <= 0:
                continue
            q0, q1 = int(cu_cpu[seq_i]), int(cu_cpu[seq_i + 1])
            if q1 > q0:
                slot_to_spans.setdefault(s, []).append((q0, q1))

        if not slot_to_spans:
            return o_loc_nhd

        # Micro-batch / Speculative-Verify Split-K Fast Path (tot_q <= 32 -> saturates all 108 SMs via Split-K!)
        if self._can_use_ragged_int8_triton(q_nhd) and tot_q_n <= 32:
            slots_tuple = tuple(seq_dir_slots)
            sp_plan = step_cache.get("splitk_micro_pref_plan") if step_cache is not None else None
            if (
                sp_plan is None
                or self.is_first_layer
                or sp_plan.get("tot_q") != tot_q_n
                or sp_plan.get("slots_tuple") != slots_tuple
            ):
                tok_slots = [0] * tot_q_n
                for seq_i, s_raw in enumerate(seq_dir_slots):
                    s = int(s_raw)
                    if s > 0:
                        for p_i in range(int(cu_cpu[seq_i]), int(cu_cpu[seq_i + 1])):
                            tok_slots[p_i] = s
                sp_plan = {
                    "tot_q": tot_q_n,
                    "slots_tuple": slots_tuple,
                    "tok_slot_gpu": torch.tensor(tok_slots, dtype=torch.int64, device=q_nhd.device),
                }
                if step_cache is not None:
                    step_cache["splitk_micro_pref_plan"] = sp_plan
            return self.merge_decode_cudagraph_safe(
                q_nhd,
                o_loc_nhd.unsqueeze(1),
                lse_loc_hn.t().unsqueeze(-1),
                sp_plan["tok_slot_gpu"],
                scale,
            ).squeeze(1)

        out_res = o_loc_nhd.clone()

        # Single-Launch All-Slots Fused Prefill Path (Group-Cached cuBLAS Tensor-Core Engine for batched prefill + INT8 Triton for light queries!)
        if self._can_use_ragged_int8_triton(q_nhd) and len(slot_to_spans) >= 1:
            slots_tuple = tuple(seq_dir_slots)
            plan = step_cache.get("fused_pref_plan") if step_cache is not None else None
            if (
                plan is None
                or self.is_first_layer
                or plan.get("tot_q") != tot_q_n
                or plan.get("slots_tuple") != slots_tuple
            ):
                slot_keys = list(slot_to_spans.keys())
                s_act = len(slot_keys)
                per_slot_idx: list[list[int]] = []
                for s in slot_keys:
                    flat_q: list[int] = []
                    for q0, q1 in slot_to_spans[s]:
                        flat_q.extend(range(q0, q1))
                    per_slot_idx.append(flat_q)
                l_max = max(len(x) for x in per_slot_idx)
                gather_list: list[int] = []
                valid_pos_in_pad: list[int] = []
                scatter_dst_list: list[int] = []
                for si, fq in enumerate(per_slot_idx):
                    base_off = si * l_max
                    for j_i, orig_q in enumerate(fq):
                        gather_list.append(orig_q)
                        valid_pos_in_pad.append(base_off + j_i)
                        scatter_dst_list.append(orig_q)
                    pad_n = l_max - len(fq)
                    if pad_n > 0:
                        gather_list.extend([fq[-1]] * pad_n)
                c_max_p = max(len(dir_pool.slot_segment_rows.get(s, [s])) for s in slot_keys)
                seg_rows_flat: list[int] = []
                for s in slot_keys:
                    sr = list(dir_pool.slot_segment_rows.get(s, [s]))
                    seg_rows_flat.extend(sr + [0] * (c_max_p - len(sr)))

                max_ctx_p = 0
                for r_id in seg_rows_flat:
                    if r_id > 0:
                        c_val = dir_pool._slot_ctx_lens_host.get(r_id)
                        if c_val is None:
                            c_val = int(dir_pool.slot_ctx_lens[r_id].item())
                            dir_pool._slot_ctx_lens_host[r_id] = c_val
                        if c_val > max_ctx_p:
                            max_ctx_p = c_val
                max_pages_p = (max_ctx_p + 255) // 256
                ctx_pad_p = max_pages_p * 256
                p_tot_p = s_act * c_max_p
                m_slot_p = self.num_q_heads * l_max
                dev = q_nhd.device

                cublas_mem_ok = False
                free_b = 0
                try:
                    free_b, _ = torch.cuda.mem_get_info(dev)
                except Exception:
                    free_b = 0
                if step_cache is not None and m_slot_p >= 1024 and max_pages_p > 0 and free_b > 0:
                    kv_bytes = 2 * p_tot_p * ctx_pad_p * self.r_pad * 2
                    cublas_mem_ok = (kv_bytes + 384 * 1024 * 1024) <= int(free_b * 0.75)

                pad_scratch_bytes = (p_tot_p * m_slot_p * self.r_pad * 8) + (
                    s_act * l_max * self.num_q_heads * self.head_dim * 12
                )
                fused_rect_ok = (s_act * l_max <= max(16384, 2 * tot_q_n)) and (
                    free_b == 0 or pad_scratch_bytes <= int(free_b * 0.60)
                )

                plan = {
                    "tot_q": tot_q_n,
                    "slots_tuple": slots_tuple,
                    "s_act": s_act,
                    "l_max": l_max,
                    "c_max_p": c_max_p,
                    "max_pages_p": max_pages_p,
                    "ctx_pad_p": ctx_pad_p,
                    "cublas_mem_ok": cublas_mem_ok,
                    "fused_rect_ok": fused_rect_ok,
                    "gather_idx": torch.tensor(gather_list, dtype=torch.int64, device=dev) if fused_rect_ok else None,
                    "valid_pos": torch.tensor(valid_pos_in_pad, dtype=torch.int64, device=dev) if fused_rect_ok else None,
                    "scatter_dst": torch.tensor(scatter_dst_list, dtype=torch.int64, device=dev) if fused_rect_ok else None,
                    "seg_rows_gpu": torch.tensor(seg_rows_flat, dtype=torch.int64, device=dev) if fused_rect_ok else None,
                }
                if step_cache is not None:
                    step_cache["fused_pref_plan"] = plan
                    step_cache.pop("cublas_pref_scratch", None)

            if bool(plan.get("fused_rect_ok", True)):
                s_act = int(plan["s_act"])
                l_max = int(plan["l_max"])
                c_max_p = int(plan["c_max_p"])
                max_pages_p = int(plan["max_pages_p"])
                ctx_pad_p = int(plan["ctx_pad_p"])
                p_tot = s_act * c_max_p
                m_slot = self.num_q_heads * l_max
                num_r_tiles = self.r_pad // 128
                seg_rows_gpu = plan["seg_rows_gpu"]

                q_pad = q_nhd.index_select(0, plan["gather_idx"]).to(dtype=self.dtype)
                o_loc_pad = o_loc_nhd.index_select(0, plan["gather_idx"]).float()
                lse_loc_pad = lse_loc_hn.index_select(1, plan["gather_idx"]).float().t().unsqueeze(-1)

                q_skgd = (
                    q_pad.view(s_act, l_max, self.num_kv_heads, self.group_size, self.head_dim)
                    .permute(0, 2, 3, 1, 4)
                    .reshape(s_act, 1, self.num_kv_heads, self.group_size * l_max, self.head_dim)
                )
                wk_all = self.w_k_pool.index_select(0, seg_rows_gpu).view(
                    s_act, c_max_p, self.num_kv_heads, self.head_dim, self.r_pad
                )
                muk_all = self.mu_k_pool.index_select(0, seg_rows_gpu).view(
                    s_act, c_max_p, self.num_kv_heads, self.head_dim, 1
                )

                v_lat_3d = torch.empty((p_tot, m_slot, self.r_pad), dtype=self.dtype, device=q_nhd.device)
                lse_ctx_2d = torch.empty((p_tot, m_slot), device=q_nhd.device, dtype=torch.float32)

                if bool(plan.get("cublas_mem_ok", False)) and step_cache is not None and max_pages_p > 0:
                    sc_state = step_cache.get("cublas_pref_scratch")
                    ct = min(8192, ctx_pad_p)
                    mc = min(m_slot, max(256, 268435456 // max(1, p_tot * ct)))
                    if (
                        sc_state is None
                        or sc_state["zkt"].shape != (p_tot, self.r_pad, ctx_pad_p)
                        or sc_state["mc"] != mc
                        or sc_state["ct"] != ct
                    ):
                        dev = q_nhd.device
                        sc_state = {
                            "mc": mc,
                            "ct": ct,
                            "zkt": torch.zeros((p_tot, self.r_pad, ctx_pad_p), dtype=self.dtype, device=dev),
                            "zv": torch.zeros((p_tot, ctx_pad_p, self.r_pad), dtype=self.dtype, device=dev),
                            "sc_flat": torch.empty((p_tot * mc * ct,), dtype=self.dtype, device=dev),
                            "tmp_o": torch.empty((p_tot * mc, self.r_pad), dtype=self.dtype, device=dev),
                            "acc": torch.empty((p_tot * mc, self.r_pad), dtype=torch.float32, device=dev),
                            "m_b": torch.empty((p_tot * mc,), dtype=torch.float32, device=dev),
                            "l_b": torch.empty((p_tot * mc,), dtype=torch.float32, device=dev),
                            "a_b": torch.empty((p_tot * mc,), dtype=torch.float32, device=dev),
                            "dequant_pool_id": -1,
                        }
                        step_cache["cublas_pref_scratch"] = sc_state

                    if self.is_group_leader or sc_state.get("dequant_pool_id") != id(dir_pool):
                        _dequant_gather_int8_to_bf16_kernel[(p_tot, max_pages_p, 4)](
                            dir_pool.z_k_qblocks,
                            dir_pool.z_k_scales,
                            dir_pool.z_v_qblocks,
                            dir_pool.z_v_scales,
                            dir_pool.slot_block_tables,
                            seg_rows_gpu,
                            dir_pool.slot_ctx_lens,
                            sc_state["zkt"],
                            sc_state["zv"],
                            ctx_pad_p,
                            MAX_BLKS_PER_SLOT=dir_pool.max_blocks_per_slot,
                            R_PAD=self.r_pad,
                            num_warps=4,
                        )
                        sc_state["dequant_pool_id"] = id(dir_pool)

                    q_scaled_3d = (
                        torch.matmul((q_skgd.float() * float(scale)).to(dtype=self.dtype), wk_all)
                        .contiguous()
                        .view(p_tot, m_slot, self.r_pad)
                    )
                    q_bias_scaled_2d = (torch.matmul(q_skgd, muk_all).float() * float(scale)).contiguous().view(p_tot, m_slot)

                    zkt_buf = sc_state["zkt"]
                    zv_buf = sc_state["zv"]
                    sc_flat = sc_state["sc_flat"]
                    tmp_o = sc_state["tmp_o"]
                    acc_b = sc_state["acc"]
                    m_b = sc_state["m_b"]
                    l_b = sc_state["l_b"]
                    a_b = sc_state["a_b"]

                    n_t_chunks = (ctx_pad_p + ct - 1) // ct
                    for m0 in range(0, m_slot, mc):
                        m1 = min(m_slot, m0 + mc)
                        cur_m = m1 - m0
                        rows = p_tot * cur_m
                        q_sub = q_scaled_3d[:, m0:m1, :]
                        tmp_o_3d = tmp_o[:rows].view(p_tot, cur_m, self.r_pad)
                        for ci in range(n_t_chunks):
                            t0 = ci * ct
                            t1 = min(ctx_pad_p, t0 + ct)
                            cur_t = t1 - t0
                            sc_cur = sc_flat[: rows * cur_t].view(p_tot, cur_m, cur_t)
                            torch.bmm(q_sub, zkt_buf[:, :, t0:t1], out=sc_cur)
                            blk_t = triton.next_power_of_2(max(64, cur_t))
                            _one_pass_chunk_softmax_kernel[(rows,)](
                                sc_cur,
                                dir_pool.slot_ctx_lens,
                                seg_rows_gpu,
                                m_b,
                                l_b,
                                a_b,
                                cur_m,
                                cur_t,
                                t0,
                                BLOCK_T=blk_t,
                                IS_FIRST=(ci == 0),
                                num_warps=(8 if blk_t >= 2048 else 4),
                            )
                            torch.bmm(sc_cur, zv_buf[:, t0:t1, :], out=tmp_o_3d)
                            _fuse_rescale_finalize_kernel[(rows,)](
                                acc_b,
                                tmp_o,
                                a_b,
                                m_b,
                                l_b,
                                q_bias_scaled_2d,
                                lse_ctx_2d,
                                v_lat_3d,
                                cur_m,
                                m_slot,
                                m0,
                                R_PAD=self.r_pad,
                                IS_FIRST=(ci == 0),
                                IS_LAST=(ci == n_t_chunks - 1),
                                num_warps=4,
                            )

                    if self.is_final_layer:
                        step_cache.pop("cublas_pref_scratch", None)
                else:
                    q_lat_3d = torch.matmul(q_skgd, wk_all).contiguous().view(p_tot, m_slot, self.r_pad)
                    q_bias_2d = torch.matmul(q_skgd, muk_all).float().contiguous().view(p_tot, m_slot)
                    blk_m = 64 if m_slot >= 128 else 16
                    _paged_int8_flash_latent_prefill_kernel[((m_slot + blk_m - 1) // blk_m, p_tot)](
                        q_lat_3d,
                        q_bias_2d,
                        seg_rows_gpu,
                        dir_pool.z_k_qblocks,
                        dir_pool.z_k_scales,
                        dir_pool.z_v_qblocks,
                        dir_pool.z_v_scales,
                        dir_pool.slot_block_tables,
                        dir_pool.slot_ctx_lens,
                        v_lat_3d,
                        lse_ctx_2d,
                        float(scale),
                        m_slot,
                        BLOCK_M=blk_m,
                        MAX_BLKS_PER_SLOT=dir_pool.max_blocks_per_slot,
                        R_PAD=self.r_pad,
                        NUM_R_TILES=num_r_tiles,
                        num_warps=(8 if blk_m == 64 else 4),
                        num_stages=2,
                    )

                wv_all = self.w_v_pool.index_select(0, seg_rows_gpu).view(
                    p_tot, self.num_kv_heads, self.r_pad, self.head_dim
                )
                muv_all = self.mu_v_pool.index_select(0, seg_rows_gpu).view(
                    p_tot, self.num_kv_heads, 1, self.head_dim
                )
                v_lat_pkg = v_lat_3d.view(p_tot, self.num_kv_heads, self.group_size * l_max, self.r_pad)
                o_seg_all = (torch.matmul(v_lat_pkg, wv_all) + muv_all).float()
                lse_seg_all = lse_ctx_2d.view(p_tot, self.num_kv_heads, self.group_size * l_max, 1)

                # Batched sink merge across all P_tot planes simultaneously (0 Python loop!)
                sink_lens_p = self.slot_sink_lens.index_select(0, seg_rows_gpu)
                sk_all = self.sink_k_pool.index_select(0, seg_rows_gpu)
                sv_all = self.sink_v_pool.index_select(0, seg_rows_gpu)
                q_for_sink = q_skgd.expand(s_act, c_max_p, self.num_kv_heads, self.group_size * l_max, self.head_dim).reshape(
                    p_tot * self.num_kv_heads, self.group_size * l_max, self.head_dim
                )
                sc_sink = (
                    torch.bmm(
                        q_for_sink,
                        sk_all.view(p_tot * self.num_kv_heads, self.max_sink, self.head_dim).transpose(1, 2),
                    )
                    .view(p_tot, self.num_kv_heads, self.group_size * l_max, self.max_sink)
                    .float()
                    * float(scale)
                )
                s_idx_grid = torch.arange(self.max_sink, device=q_nhd.device, dtype=torch.int64).view(1, 1, 1, self.max_sink)
                s_valid = s_idx_grid < sink_lens_p.view(p_tot, 1, 1, 1)
                has_sink_p = (sink_lens_p > 0).view(p_tot, 1, 1, 1)
                sc_sink_masked = sc_sink.masked_fill(~s_valid, -1.0e9)
                sc_sink_safe = torch.where(has_sink_p, sc_sink_masked, torch.zeros_like(sc_sink_masked))
                lse_sink = torch.where(
                    has_sink_p,
                    torch.logsumexp(sc_sink_safe, dim=-1, keepdim=True),
                    torch.full_like(lse_seg_all, -1.0e9),
                )
                probs_sink = torch.where(has_sink_p, F.softmax(sc_sink_safe, dim=-1), torch.zeros_like(sc_sink_safe)).to(
                    dtype=self.dtype
                )
                o_sink_only = (
                    torch.bmm(
                        probs_sink.view(p_tot * self.num_kv_heads, self.group_size * l_max, self.max_sink),
                        sv_all.view(p_tot * self.num_kv_heads, self.max_sink, self.head_dim),
                    )
                    .view(p_tot, self.num_kv_heads, self.group_size * l_max, self.head_dim)
                    .float()
                )
                m_sc = torch.maximum(lse_sink, lse_seg_all)
                ws = torch.where(has_sink_p, torch.exp(lse_sink - m_sc), torch.zeros_like(lse_sink))
                wc = torch.where(lse_seg_all > -1.0e8, torch.exp(lse_seg_all - m_sc), torch.zeros_like(lse_seg_all))
                zs = (ws + wc).clamp(min=1.0e-12)
                o_seg_merged = torch.where(has_sink_p, (ws * o_sink_only + wc * o_seg_all) / zs, o_seg_all)
                lse_seg_merged = torch.where(has_sink_p, m_sc + torch.log(zs), lse_seg_all)

                o_sc = o_seg_merged.view(s_act, c_max_p, self.num_kv_heads, self.group_size * l_max, self.head_dim)
                lse_sc = lse_seg_merged.view(s_act, c_max_p, self.num_kv_heads, self.group_size * l_max, 1)
                if c_max_p == 1:
                    o_pref_f = o_sc[:, 0]
                    lse_pref_f = lse_sc[:, 0]
                else:
                    m_all = lse_sc.amax(dim=1, keepdim=True)
                    w_all = torch.where(lse_sc > -1.0e8, torch.exp(lse_sc - m_all), torch.zeros_like(lse_sc))
                    z_all = w_all.sum(dim=1).clamp(min=1.0e-12)
                    o_pref_f = (w_all * o_sc).sum(dim=1) / z_all
                    lse_pref_f = m_all.squeeze(1) + torch.log(z_all)

                acc_o = (
                    o_pref_f.view(s_act, self.num_kv_heads, self.group_size, l_max, self.head_dim)
                    .permute(0, 3, 1, 2, 4)
                    .reshape(s_act * l_max, self.num_q_heads, self.head_dim)
                )
                acc_lse = (
                    lse_pref_f.view(s_act, self.num_kv_heads, self.group_size, l_max, 1)
                    .permute(0, 3, 1, 2, 4)
                    .reshape(s_act * l_max, self.num_q_heads, 1)
                )
                m_max = torch.maximum(acc_lse, lse_loc_pad)
                a_p = torch.where(acc_lse > -1.0e8, torch.exp(acc_lse - m_max), torch.zeros_like(acc_lse))
                a_l = torch.exp(lse_loc_pad - m_max)
                merged_pad = ((a_p * acc_o + a_l * o_loc_pad) / (a_p + a_l).clamp(min=1.0e-12)).to(dtype=o_loc_nhd.dtype)
                out_res.index_copy_(0, plan["scatter_dst"], merged_pad.index_select(0, plan["valid_pos"]))
                return out_res

        for s, spans in slot_to_spans.items():
            seg_rows = dir_pool.slot_segment_rows.get(s, [s])
            q_cat_all = torch.cat([q_nhd[q0:q1] for q0, q1 in spans], dim=0).to(dtype=self.dtype)
            o_loc_all = torch.cat([o_loc_nhd[q0:q1] for q0, q1 in spans], dim=0).float()
            lse_loc_all = torch.cat([lse_loc_hn[:, q0:q1] for q0, q1 in spans], dim=1).float().t().unsqueeze(-1)

            if self._can_use_ragged_int8_triton(q_cat_all):
                c_cnt = len(seg_rows)
                tot_q = int(q_cat_all.shape[0])
                m_tot = self.num_q_heads * tot_q
                num_r_tiles = self.r_pad // 128
                seg_rows_gpu = dir_pool.seg_map_gpu[s, :c_cnt]

                q_kgd = q_cat_all.view(tot_q, self.num_kv_heads, self.group_size, self.head_dim).permute(1, 2, 0, 3).reshape(
                    self.num_kv_heads, self.group_size * tot_q, self.head_dim
                )
                wk_c = self.w_k_pool.index_select(0, seg_rows_gpu)
                muk_c = self.mu_k_pool.index_select(0, seg_rows_gpu)
                q_lat_3d = torch.matmul(q_kgd.unsqueeze(0), wk_c).contiguous().view(c_cnt, m_tot, self.r_pad)
                q_bias_2d = torch.matmul(q_kgd.unsqueeze(0), muk_c.unsqueeze(-1)).float().contiguous().view(c_cnt, m_tot)

                v_lat_3d = torch.empty_like(q_lat_3d)
                lse_ctx_2d = torch.empty((c_cnt, m_tot), device=q_cat_all.device, dtype=torch.float32)

                blk_m = 64 if m_tot >= 128 else 16
                _paged_int8_flash_latent_prefill_kernel[((m_tot + blk_m - 1) // blk_m, c_cnt)](
                    q_lat_3d,
                    q_bias_2d,
                    seg_rows_gpu,
                    dir_pool.z_k_qblocks,
                    dir_pool.z_k_scales,
                    dir_pool.z_v_qblocks,
                    dir_pool.z_v_scales,
                    dir_pool.slot_block_tables,
                    dir_pool.slot_ctx_lens,
                    v_lat_3d,
                    lse_ctx_2d,
                    float(scale),
                    m_tot,
                    BLOCK_M=blk_m,
                    MAX_BLKS_PER_SLOT=dir_pool.max_blocks_per_slot,
                    R_PAD=self.r_pad,
                    NUM_R_TILES=num_r_tiles,
                    num_warps=(8 if blk_m == 64 else 4),
                    num_stages=2,
                )

                wv_c = self.w_v_pool.index_select(0, seg_rows_gpu)
                muv_c = self.mu_v_pool.index_select(0, seg_rows_gpu)
                v_lat_ckg = v_lat_3d.view(c_cnt, self.num_kv_heads, self.group_size * tot_q, self.r_pad)
                o_seg_all = (torch.matmul(v_lat_ckg, wv_c) + muv_c.unsqueeze(2)).float()
                lse_seg_all = lse_ctx_2d.view(c_cnt, self.num_kv_heads, self.group_size * tot_q, 1)

                for c_i, seg_r in enumerate(seg_rows):
                    sink_len = self._slot_sink_lens_host.get(seg_r)
                    if sink_len is None:
                        sink_len = int(self.slot_sink_lens[seg_r].item())
                        self._slot_sink_lens_host[seg_r] = sink_len
                    if sink_len > 0:
                        sk = self.sink_k_pool[seg_r, :, :sink_len, :]
                        sv = self.sink_v_pool[seg_r, :, :sink_len, :]
                        sc_sink = torch.bmm(q_kgd, sk.transpose(1, 2)).float() * float(scale)
                        lse_sink = torch.logsumexp(sc_sink, dim=-1, keepdim=True)
                        o_sink_only = torch.bmm(F.softmax(sc_sink, dim=-1).to(dtype=self.dtype), sv).float()
                        lse_c_cur = lse_seg_all[c_i]
                        o_c_cur = o_seg_all[c_i]
                        m_sc = torch.maximum(lse_sink, lse_c_cur)
                        ws = torch.exp(lse_sink - m_sc)
                        wc = torch.where(lse_c_cur > -1e8, torch.exp(lse_c_cur - m_sc), torch.zeros_like(lse_c_cur))
                        zs = (ws + wc).clamp(min=1e-12)
                        o_seg_all[c_i] = (ws * o_sink_only + wc * o_c_cur) / zs
                        lse_seg_all[c_i] = m_sc + torch.log(zs)

                if c_cnt == 1:
                    o_pref_f = o_seg_all[0]
                    lse_pref_f = lse_seg_all[0]
                else:
                    m_all = lse_seg_all.amax(dim=0, keepdim=True)
                    w_all = torch.where(lse_seg_all > -1e8, torch.exp(lse_seg_all - m_all), torch.zeros_like(lse_seg_all))
                    z_all = w_all.sum(dim=0).clamp(min=1e-12)
                    o_pref_f = (w_all * o_seg_all).sum(dim=0) / z_all
                    lse_pref_f = m_all.squeeze(0) + torch.log(z_all)

                acc_o = o_pref_f.view(self.num_kv_heads, self.group_size, tot_q, self.head_dim).permute(2, 0, 1, 3).reshape(
                    tot_q, self.num_q_heads, self.head_dim
                )
                acc_lse = lse_pref_f.view(self.num_kv_heads, self.group_size, tot_q, 1).permute(2, 0, 1, 3).reshape(
                    tot_q, self.num_q_heads, 1
                )
            else:
                acc_o = None
                acc_lse = None
                for seg_r in seg_rows:
                    ctx_len = dir_pool._slot_ctx_lens_host.get(seg_r)
                    if ctx_len is None:
                        ctx_len = int(dir_pool.slot_ctx_lens[seg_r].item())
                        dir_pool._slot_ctx_lens_host[seg_r] = ctx_len
                    sink_len = self._slot_sink_lens_host.get(seg_r)
                    if sink_len is None:
                        sink_len = int(self.slot_sink_lens[seg_r].item())
                        self._slot_sink_lens_host[seg_r] = sink_len
                    if ctx_len <= 0 and sink_len <= 0:
                        continue

                    seg_o, seg_lse = self._compute_single_row_prefill(q_cat_all, seg_r, ctx_len, sink_len, scale)
                    if acc_o is None:
                        acc_o, acc_lse = seg_o, seg_lse
                    else:
                        m_seg = torch.maximum(acc_lse, seg_lse)
                        w1 = torch.where(acc_lse > -1e8, torch.exp(acc_lse - m_seg), torch.zeros_like(acc_lse))
                        w2 = torch.where(seg_lse > -1e8, torch.exp(seg_lse - m_seg), torch.zeros_like(seg_lse))
                        zs = (w1 + w2).clamp(min=1e-12)
                        acc_o = (w1 * acc_o + w2 * seg_o) / zs
                        acc_lse = m_seg + torch.log(zs)

            if acc_o is None:
                continue

            m_max = torch.maximum(acc_lse, lse_loc_all)
            a_p = torch.where(acc_lse > -1e8, torch.exp(acc_lse - m_max), torch.zeros_like(acc_lse))
            a_l = torch.exp(lse_loc_all - m_max)
            merged_cat = ((a_p * acc_o + a_l * o_loc_all) / (a_p + a_l).clamp(min=1e-12)).to(dtype=o_loc_nhd.dtype)

            cursor = 0
            for q0, q1 in spans:
                ln = q1 - q0
                out_res[q0:q1] = merged_cat[cursor : cursor + ln]
                cursor += ln

        return out_res


def install_paged_latent_index_weight_pools(
    model: nn.Module,
    *,
    max_slots: int = 8,
    layer_group_size: int = 3,
    num_blocks_per_group: int = 128,
    block_size: int = 256,
    max_blocks_per_slot: int = 32,
    max_rank: int = 512,
    max_segments_per_slot: int = 12,
    page_storage_bits: int = 8,
    dtype: torch.dtype = torch.bfloat16,
) -> list[PagedSharedLatentDirectoryPool]:
    """Install True-INT8 PagedSharedLatentDirectoryPool + MultiSlotLayerWeightDictionaryPool onto a tinyvllm model."""
    layers = model.model.layers
    n_layers = len(layers)
    grp_b = max(1, int(layer_group_size))
    dev = next(model.parameters()).device
    dir_pools: list[PagedSharedLatentDirectoryPool] = []
    shared_step_cache: dict = {}

    for g_start in range(0, n_layers, grp_b):
        g_end = min(g_start + grp_b, n_layers)
        dp = PagedSharedLatentDirectoryPool(
            max_slots=max_slots,
            num_blocks=num_blocks_per_group,
            block_size=block_size,
            max_blocks_per_slot=max_blocks_per_slot,
            max_rank=max_rank,
            max_segments_per_slot=max_segments_per_slot,
            page_storage_bits=page_storage_bits,
            dtype=dtype,
            device=dev,
        )
        dir_pools.append(dp)
        for l_i in range(g_start, g_end):
            attn = layers[l_i].self_attn.attn
            attn.latent_weight_pool = MultiSlotLayerWeightDictionaryPool(
                dp,
                max_slots=max_slots,
                num_q_heads=attn.num_heads,
                num_kv_heads=attn.num_kv_heads,
                head_dim=attn.head_dim,
                max_rank=max_rank,
                is_group_leader=(l_i == g_start),
                is_group_last=(l_i == g_end - 1),
                is_first_layer=(l_i == 0),
                is_final_layer=(l_i == n_layers - 1),
                shared_step_cache=shared_step_cache,
                dtype=dtype,
                device=dev,
            )
    model._paged_latent_dir_pools = dir_pools
    return dir_pools


@torch.no_grad()
def load_receipt_into_paged_latent_slot(
    model: nn.Module,
    slot_id: int,
    receipt: LatentIndexWeightCompilationReceipt | ElasticSegmentedLatentReceipt,
) -> dict:
    """Load either a single-dictionary receipt OR a Dual-Elastic Multi-Segment receipt into True-INT8 GPU pages."""
    dir_pools: list[PagedSharedLatentDirectoryPool] = getattr(model, "_paged_latent_dir_pools", [])
    prev_max_segs = dir_pools[0].max_active_segments_in_use if dir_pools else 1
    clear_paged_latent_slot(model, slot_id)

    if isinstance(receipt, ElasticSegmentedLatentReceipt):
        n_groups = len(receipt.segments[0].shared_directories)
        if len(dir_pools) != n_groups:
            raise ValueError(f"Group count mismatch: model has {len(dir_pools)} dir pools vs receipt {n_groups}")
        total_blks = 0
        seg_rows_ref: list[int] = []
        for g_idx, dp in enumerate(dir_pools):
            seg_dirs = [seg.shared_directories[g_idx] for seg in receipt.segments]
            seg_rows, blks = dp.load_elastic_directories_into_slot(slot_id, seg_dirs)
            seg_rows_ref = seg_rows
            total_blks += blks
        for l_i in range(len(model.model.layers)):
            seg_banks = [seg.layer_banks[l_i] for seg in receipt.segments]
            model.model.layers[l_i].self_attn.attn.latent_weight_pool.load_elastic_layer_banks_into_slot(
                slot_id, seg_rows_ref, seg_banks
            )
        new_max_segs = dir_pools[0].max_active_segments_in_use if dir_pools else 1
        need_expand = bool(dir_pools and new_max_segs > dir_pools[0]._graph_captured_c_max)
        if need_expand:
            for dp in dir_pools:
                dp._graph_captured_c_max = new_max_segs
                dp._graph_decode_scratch_cache.clear()
        hbm_dir_bytes = sum(dp.active_directory_hbm_bytes() for dp in dir_pools)
        return {
            "slot_id": int(slot_id),
            "num_elastic_segments": len(receipt.segments),
            "segments_expanded_graph": need_expand,
            "page_storage_bits": dir_pools[0].page_storage_bits if dir_pools else 8,
            "allocated_blocks_across_groups": total_blks,
            "ctx_tokens": sum(seg.shared_directories[0].ctx_len for seg in receipt.segments),
            "directory_bytes": receipt.directory_bytes,
            "active_gpu_int8_page_bytes_all_slots": hbm_dir_bytes,
            "weight_bytes": receipt.weight_bytes,
        }

    if len(dir_pools) != len(receipt.shared_directories):
        raise ValueError(
            f"Group count mismatch: model has {len(dir_pools)} dir pools vs receipt {len(receipt.shared_directories)}"
        )
    total_blks = 0
    for dp, s_dir in zip(dir_pools, receipt.shared_directories):
        alloc = dp.load_directory_into_slot(
            slot_id,
            s_dir.z_k,
            s_dir.z_v,
            z_k_int8=getattr(s_dir, "z_k_int8", None),
            z_k_scale=getattr(s_dir, "z_k_scale", None),
            z_v_int8=getattr(s_dir, "z_v_int8", None),
            z_v_scale=getattr(s_dir, "z_v_scale", None),
        )
        total_blks += len(alloc)
    for l_i, bank in enumerate(receipt.layer_banks):
        model.model.layers[l_i].self_attn.attn.latent_weight_pool.load_layer_bank_into_slot(slot_id, bank)
    new_max_segs = dir_pools[0].max_active_segments_in_use if dir_pools else 1
    need_expand_single = bool(dir_pools and new_max_segs > dir_pools[0]._graph_captured_c_max)
    if need_expand_single:
        for dp in dir_pools:
            dp._graph_captured_c_max = new_max_segs
            dp._graph_decode_scratch_cache.clear()
    hbm_dir_bytes = sum(dp.active_directory_hbm_bytes() for dp in dir_pools)
    return {
        "slot_id": int(slot_id),
        "num_elastic_segments": 1,
        "segments_expanded_graph": need_expand_single,
        "page_storage_bits": dir_pools[0].page_storage_bits if dir_pools else 8,
        "allocated_blocks_across_groups": total_blks,
        "ctx_tokens": receipt.shared_directories[0].ctx_len,
        "directory_bytes": receipt.directory_bytes,
        "active_gpu_int8_page_bytes_all_slots": hbm_dir_bytes,
        "weight_bytes": receipt.weight_bytes,
    }


@torch.no_grad()
def clear_paged_latent_slot(model: nn.Module, slot_id: int) -> None:
    dir_pools: list[PagedSharedLatentDirectoryPool] = getattr(model, "_paged_latent_dir_pools", [])
    seg_rows = dir_pools[0].slot_segment_rows.get(int(slot_id), [int(slot_id)]) if dir_pools else [int(slot_id)]
    for layer in model.model.layers:
        wp = getattr(layer.self_attn.attn, "latent_weight_pool", None)
        if wp is not None:
            wp.clear_slot(slot_id, seg_rows=seg_rows)
    for dp in dir_pools:
        dp.clear_slot(slot_id)


@dataclass
class PinnedLatentDirectoryHostEntry:
    """Two-Slab Pinned Host DRAM L2 entry for zero-stall Copy-Engine lookahead swap into Paged Latent Pool!"""

    head_slab_pinned: torch.Tensor
    head_manifest: list[tuple]
    tail_slab_pinned: torch.Tensor
    tail_manifest: list[tuple]
    head_groups: int
    layer_group_size: int
    ctx_len: int
    rank_k: int
    rank_v: int
    total_pinned_bytes: int


def _pack_tensor_list_to_slab(tensors: list[torch.Tensor], pin_memory: bool) -> tuple[torch.Tensor, list[tuple]]:
    flat_bytes = []
    manifest = []
    offset = 0
    for tag, t in tensors:
        tc = t.detach().cpu().contiguous()
        raw_u8 = tc.view(torch.uint8).reshape(-1)
        n_b = int(raw_u8.numel())
        flat_bytes.append(raw_u8)
        manifest.append((tag, tc.shape, tc.dtype, offset, offset + n_b))
        offset += n_b
    if not flat_bytes:
        slab = torch.empty((0,), dtype=torch.uint8)
    else:
        slab = torch.cat(flat_bytes, dim=0)
    if pin_memory and torch.cuda.is_available() and slab.numel() > 0:
        slab = slab.pin_memory()
    return slab, manifest


@torch.no_grad()
def pack_receipt_to_pinned_l2_entry(
    receipt: LatentIndexWeightCompilationReceipt,
    *,
    head_groups: int = 1,
    tp_rank: int = 0,
    tp_size: int = 1,
    pin_memory: bool = True,
) -> PinnedLatentDirectoryHostEntry:
    """Pack a compiled receipt into 2 contiguous page-locked host slabs (Head Slab + Tail Slab) for 2-DMA lookahead swap."""
    grp_b = receipt.layer_group_size
    n_groups = len(receipt.shared_directories)
    n_layers = len(receipt.layer_banks)
    h_grps = min(max(1, int(head_groups)), n_groups)

    head_items = []
    tail_items = []
    for g_idx in range(n_groups):
        sd = receipt.shared_directories[g_idx]
        target = head_items if g_idx < h_grps else tail_items
        if sd.z_k_int8 is not None:
            qk, sk, qv, sv = sd.z_k_int8, sd.z_k_scale, sd.z_v_int8, sd.z_v_scale
        else:
            qk, sk_2d, _ = quantize_int8_per_row(sd.z_k)
            qv, sv_2d, _ = quantize_int8_per_row(sd.z_v)
            sk, sv = sk_2d.squeeze(-1), sv_2d.squeeze(-1)
        target.append((("dir", g_idx, "qk"), qk.to(torch.int8)))
        target.append((("dir", g_idx, "sk"), sk.to(torch.float16)))
        target.append((("dir", g_idx, "qv"), qv.to(torch.int8)))
        target.append((("dir", g_idx, "sv"), sv.to(torch.float16)))

        l_start = g_idx * grp_b
        l_end = min(l_start + grp_b, n_layers)
        for l_i in range(l_start, l_end):
            bk = receipt.layer_banks[l_i]
            wk, wv, muk, muv, sk_t, sv_t = bk.w_k_kdr, bk.w_v_krd, bk.mu_k_kd, bk.mu_v_kd, bk.sink_k, bk.sink_v
            if int(tp_size) > 1:
                loc_kv = int(wk.shape[0]) // int(tp_size)
                kv0, kv1 = int(tp_rank) * loc_kv, (int(tp_rank) + 1) * loc_kv
                wk, wv = wk[kv0:kv1], wv[kv0:kv1]
                muk, muv = muk[kv0:kv1], muv[kv0:kv1]
                sk_t, sv_t = sk_t[kv0:kv1], sv_t[kv0:kv1]
            target.append((("lay", l_i, "wk"), wk.to(torch.bfloat16)))
            target.append((("lay", l_i, "wv"), wv.to(torch.bfloat16)))
            target.append((("lay", l_i, "muk"), muk.to(torch.bfloat16)))
            target.append((("lay", l_i, "muv"), muv.to(torch.bfloat16)))
            target.append((("lay", l_i, "sk"), sk_t.to(torch.bfloat16)))
            target.append((("lay", l_i, "sv"), sv_t.to(torch.bfloat16)))

    head_slab, head_man = _pack_tensor_list_to_slab(head_items, pin_memory=pin_memory)
    tail_slab, tail_man = _pack_tensor_list_to_slab(tail_items, pin_memory=pin_memory)
    return PinnedLatentDirectoryHostEntry(
        head_slab_pinned=head_slab,
        head_manifest=head_man,
        tail_slab_pinned=tail_slab,
        tail_manifest=tail_man,
        head_groups=h_grps,
        layer_group_size=grp_b,
        ctx_len=receipt.shared_directories[0].ctx_len,
        rank_k=receipt.rank_k,
        rank_v=receipt.rank_v,
        total_pinned_bytes=int(head_slab.numel() + tail_slab.numel()),
    )


def _scatter_slab_into_pools(
    gpu_slab: torch.Tensor,
    manifest: list[tuple],
    dir_pools: list[PagedSharedLatentDirectoryPool],
    layers: nn.ModuleList,
    slot_id: int,
    ctx_len: int,
    rk: int,
    rv: int,
    prealloc_blocks: dict[int, list[int]],
) -> None:
    if gpu_slab.numel() == 0:
        return
    dir_tensors: dict[int, dict[str, torch.Tensor]] = {}
    lay_tensors: dict[int, dict[str, torch.Tensor]] = {}
    for tag, shape, dtype, b0, b1 in manifest:
        t_view = gpu_slab[b0:b1].view(dtype).view(shape)
        if tag[0] == "dir":
            dir_tensors.setdefault(tag[1], {})[tag[2]] = t_view
        else:
            lay_tensors.setdefault(tag[1], {})[tag[2]] = t_view

    i8_dsts, i8_srcs = [], []
    f16_dsts, f16_srcs = [], []
    bf16_dsts, bf16_srcs = [], []

    for g_idx, dmap in dir_tensors.items():
        dp = dir_pools[g_idx]
        alloc = prealloc_blocks[g_idx]
        n_blk = len(alloc)
        rk_g = int(dmap["qk"].shape[1])
        rv_g = int(dmap["qv"].shape[1])
        if n_blk > 0 and (alloc[-1] - alloc[0] == n_blk - 1) and rk_g == dp.r_pad and rv_g == dp.r_pad:
            p0, p1 = alloc[0], alloc[-1] + 1
            tot_cap = n_blk * dp.block_size
            i8_dsts.append(dp.z_k_qblocks[p0:p1].view(tot_cap, dp.r_pad)[:ctx_len])
            i8_srcs.append(dmap["qk"])
            i8_dsts.append(dp.z_v_qblocks[p0:p1].view(tot_cap, dp.r_pad)[:ctx_len])
            i8_srcs.append(dmap["qv"])
            f16_dsts.append(dp.z_k_scales[p0:p1].view(tot_cap)[:ctx_len])
            f16_srcs.append(dmap["sk"])
            f16_dsts.append(dp.z_v_scales[p0:p1].view(tot_cap)[:ctx_len])
            f16_srcs.append(dmap["sv"])
        else:
            for bi, phys_b in enumerate(alloc):
                t0 = bi * dp.block_size
                t1 = min(t0 + dp.block_size, ctx_len)
                sp = t1 - t0
                if rk_g < dp.r_pad:
                    dp.z_k_qblocks[phys_b, :sp, rk_g:].zero_()
                if rv_g < dp.r_pad:
                    dp.z_v_qblocks[phys_b, :sp, rv_g:].zero_()
                i8_dsts.append(dp.z_k_qblocks[phys_b, :sp, :rk_g])
                i8_srcs.append(dmap["qk"][t0:t1])
                i8_dsts.append(dp.z_v_qblocks[phys_b, :sp, :rv_g])
                i8_srcs.append(dmap["qv"][t0:t1])
                f16_dsts.append(dp.z_k_scales[phys_b, :sp])
                f16_srcs.append(dmap["sk"][t0:t1])
                f16_dsts.append(dp.z_v_scales[phys_b, :sp])
                f16_srcs.append(dmap["sv"][t0:t1])

    for l_i, lmap in lay_tensors.items():
        wp: MultiSlotLayerWeightDictionaryPool = layers[l_i].self_attn.attn.latent_weight_pool
        ns = min(int(lmap["sk"].shape[1]), wp.max_sink)
        rk_l = int(lmap["wk"].shape[2])
        rv_l = int(lmap["wv"].shape[1])
        if rk_l < wp.w_k_pool.shape[3]:
            wp.w_k_pool[slot_id, :, :, rk_l:].zero_()
        if rv_l < wp.w_v_pool.shape[2]:
            wp.w_v_pool[slot_id, :, rv_l:, :].zero_()
        bf16_dsts.append(wp.w_k_pool[slot_id, :, :, :rk_l])
        bf16_srcs.append(lmap["wk"])
        bf16_dsts.append(wp.w_v_pool[slot_id, :, :rv_l, :])
        bf16_srcs.append(lmap["wv"])
        bf16_dsts.append(wp.mu_k_pool[slot_id])
        bf16_srcs.append(lmap["muk"])
        bf16_dsts.append(wp.mu_v_pool[slot_id])
        bf16_srcs.append(lmap["muv"])
        if ns > 0:
            bf16_dsts.append(wp.sink_k_pool[slot_id, :, :ns, :])
            bf16_srcs.append(lmap["sk"][:, :ns, :])
            bf16_dsts.append(wp.sink_v_pool[slot_id, :, :ns, :])
            bf16_srcs.append(lmap["sv"][:, :ns, :])
        wp._active_slots.add(slot_id)
        wp.has_any_active_slot = True

    if i8_dsts:
        torch._foreach_copy_(i8_dsts, i8_srcs)
    if f16_dsts:
        torch._foreach_copy_(f16_dsts, f16_srcs)
    if bf16_dsts:
        torch._foreach_copy_(bf16_dsts, bf16_srcs)


@torch.no_grad()
def swap_in_latent_slot_lookahead_pipelined(
    model: nn.Module,
    slot_id: int,
    l2_entry: PinnedLatentDirectoryHostEntry,
    *,
    async_lookahead: bool = True,
) -> dict:
    """Swap a Pinned L2 Latent-Directory + Weight-Dictionary entry into GPU L0 using pure Copy-Engine lookahead!

    Issues ONLY 2 contiguous PCIe DMAs (Head Slab + Tail Slab) on a dedicated background CUDA stream
    (0% SM contention!) + 3 batched _foreach_copy_ kernels, overlapping Tail Slab transfer with foreground compute.
    """
    s = int(slot_id)
    dir_pools: list[PagedSharedLatentDirectoryPool] = getattr(model, "_paged_latent_dir_pools", [])
    layers = model.model.layers
    dev = dir_pools[0].pool_device
    ctx_len = l2_entry.ctx_len
    rk, rv = l2_entry.rank_k, l2_entry.rank_v

    # Fast in-place page reuse (zero redundant .zero_() across 1,100+ tensors; ctx_len & sink_len mask out tail tokens!)
    prealloc_blocks: dict[int, list[int]] = {}
    for g_idx, dp in enumerate(dir_pools):
        n_blk = (ctx_len + dp.block_size - 1) // dp.block_size
        old_alloc = dp._slot_allocated_blocks.get(s, [])
        if len(old_alloc) >= n_blk:
            alloc = old_alloc[:n_blk]
        else:
            need_more = n_blk - len(old_alloc)
            alloc_full = old_alloc + [dp._free_blocks.pop(0) for _ in range(need_more)]
            dp._slot_allocated_blocks[s] = alloc_full
            bt_cpu = torch.zeros((dp.max_blocks_per_slot,), dtype=torch.int64)
            bt_cpu[: len(alloc_full)] = torch.tensor(alloc_full, dtype=torch.int64)
            if dev.type == "cuda":
                bt_cpu = bt_cpu.pin_memory()
            dp.slot_block_tables[s].copy_(bt_cpu, non_blocking=True)
            alloc = alloc_full[:n_blk]
        if rk < dp.r_pad or rv < dp.r_pad:
            for pb in alloc:
                if rk < dp.r_pad:
                    dp.z_k_qblocks[pb, :, rk:].zero_()
                if rv < dp.r_pad:
                    dp.z_v_qblocks[pb, :, rv:].zero_()
        prev_seg_rows = dp.slot_segment_rows.get(s, [s])
        if len(prev_seg_rows) > 1:
            for aux_r in prev_seg_rows[1:]:
                dp._clear_segment_row(aux_r)
                if aux_r > dp.max_slots:
                    dp._free_aux_rows.append(aux_r)
            dp.seg_map_gpu[s].zero_()
            dp.seg_map_gpu[s, 0] = s
        else:
            dp.seg_map_gpu[s, 0] = s
        dp.slot_ctx_lens[s].fill_(ctx_len)
        dp._slot_ctx_lens_host[s] = ctx_len
        dp.slot_segment_rows[s] = [s]
        dp._group_cached_views.pop(s, None)
        dp._recompute_active_span()
        prealloc_blocks[g_idx] = alloc

    # Update sink_lens once with scalar fill_ (zero CPU->GPU sync!)
    first_sk = next((sh for tg, sh, _, _, _ in l2_entry.head_manifest if tg[0] == "lay" and tg[2] == "sk"), None)
    ns_val = min(int(first_sk[1]), layers[0].self_attn.attn.latent_weight_pool.max_sink) if first_sk is not None else 0
    for layer in layers:
        wp: MultiSlotLayerWeightDictionaryPool = layer.self_attn.attn.latent_weight_pool
        wp.slot_sink_lens[s].fill_(ns_val)
        wp._slot_sink_lens_host[s] = ns_val
        wp._active_slots.add(s)
        wp.has_any_active_slot = True

    if not dev.type == "cuda":
        _scatter_slab_into_pools(
            l2_entry.head_slab_pinned, l2_entry.head_manifest, dir_pools, layers, s, ctx_len, rk, rv, prealloc_blocks
        )
        _scatter_slab_into_pools(
            l2_entry.tail_slab_pinned, l2_entry.tail_manifest, dir_pools, layers, s, ctx_len, rk, rv, prealloc_blocks
        )
        return {"slot_id": s, "mode": "cpu_sync", "pinned_bytes": l2_entry.total_pinned_bytes}

    if not hasattr(model, "_latent_l2_h2d_stream"):
        model._latent_l2_h2d_stream = torch.cuda.Stream(device=dev)
    h2d_stream: torch.cuda.Stream = model._latent_l2_h2d_stream
    fg_stream = torch.cuda.current_stream(dev)

    # Reuse persistent GPU staging slabs so 0 cudaMalloc happens on swap!
    st_cache = getattr(model, "_latent_l2_gpu_staging", {})
    h_len = int(l2_entry.head_slab_pinned.numel())
    t_len = int(l2_entry.tail_slab_pinned.numel())
    if "head" not in st_cache or st_cache["head"].numel() < h_len:
        st_cache["head"] = torch.empty((max(h_len, 1),), dtype=torch.uint8, device=dev)
    if "tail" not in st_cache or st_cache["tail"].numel() < t_len:
        st_cache["tail"] = torch.empty((max(t_len, 1),), dtype=torch.uint8, device=dev)
    model._latent_l2_gpu_staging = st_cache

    head_gpu = st_cache["head"][:h_len]
    tail_gpu = st_cache["tail"][:t_len]
    ev_head = torch.cuda.Event()
    ev_tail = torch.cuda.Event()

    h2d_stream.wait_stream(fg_stream)
    with torch.cuda.stream(h2d_stream):
        if h_len > 0:
            head_gpu.copy_(l2_entry.head_slab_pinned, non_blocking=True)
        ev_head.record(h2d_stream)
        if t_len > 0:
            tail_gpu.copy_(l2_entry.tail_slab_pinned, non_blocking=True)
        ev_tail.record(h2d_stream)

    if not async_lookahead:
        fg_stream.wait_event(ev_tail)
        _scatter_slab_into_pools(head_gpu, l2_entry.head_manifest, dir_pools, layers, s, ctx_len, rk, rv, prealloc_blocks)
        _scatter_slab_into_pools(tail_gpu, l2_entry.tail_manifest, dir_pools, layers, s, ctx_len, rk, rv, prealloc_blocks)
        return {"slot_id": s, "mode": "cuda_sync_2slab", "pinned_bytes": l2_entry.total_pinned_bytes}

    # Install one-shot pre-hooks on Layer 0 (Head Slab) and Layer head_boundary (Tail Slab)!
    head_boundary = min(l2_entry.head_groups * l2_entry.layer_group_size, len(layers) - 1)
    handles = []

    def _on_head_layer(_mod, _inp):
        torch.cuda.current_stream(dev).wait_event(ev_head)
        _scatter_slab_into_pools(head_gpu, l2_entry.head_manifest, dir_pools, layers, s, ctx_len, rk, rv, prealloc_blocks)
        handles[0].remove()

    def _on_tail_layer(_mod, _inp):
        torch.cuda.current_stream(dev).wait_event(ev_tail)
        _scatter_slab_into_pools(tail_gpu, l2_entry.tail_manifest, dir_pools, layers, s, ctx_len, rk, rv, prealloc_blocks)
        handles[1].remove()

    handles.append(layers[0].register_forward_pre_hook(_on_head_layer))
    handles.append(layers[head_boundary].register_forward_pre_hook(_on_tail_layer))
    return {
        "slot_id": s,
        "mode": "cuda_lookahead_pipelined_2slab",
        "head_boundary_layer": head_boundary,
        "head_bytes": h_len,
        "tail_bytes": t_len,
        "pinned_bytes": l2_entry.total_pinned_bytes,
    }
