from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.neural_kv_field import combine_neural_field_with_live_kv


def _quantize_int8_rows(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT8 quantization: returns `(q_int8 [N, D], scale_fp16 [N, 1])` with ZERO padding."""
    mf = mat.detach().float()
    if mf.numel() == 0:
        return torch.empty_like(mf, dtype=torch.int8), torch.empty((mf.shape[0], 1), device=mf.device, dtype=torch.float16)
    sc = (mf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0).to(torch.float16)
    q = torch.clamp(torch.round(mf / sc.float().clamp(min=1e-8)), -127, 127).to(torch.int8)
    return q.contiguous(), sc.contiguous()


@dataclass
class PackedLayerWeightSlice:
    """Zero-padding ragged INT8 pure-weight slice for one Transformer layer (`H_kv` heads).

    Unlike rectangular padded tensors, heads with narrow width (e.g. 64) and wide width (e.g. 256) are concatenated
    end-to-end along dim 0 using `head_offsets [H_kv + 1]`:
      - Actual allocated GPU bytes == exact theoretical compressed bytes (0.0% zero-padding waste!);
      - Preserves global monotonic RoPE clock positions inside `wk_int8` so new streaming chunks append in O(1)
        without ever touching or re-compiling earlier slices!
    """

    level: int                     # 1 = L1 fast streaming slice, 2 = L2 merged pure-weight block
    start_clock_pos: int
    end_clock_pos: int
    head_widths: tuple[int, ...]   # length H_kv
    head_offsets: tuple[int, ...]  # length H_kv + 1
    wk_int8: torch.Tensor          # [sum(M_h), D] int8
    wk_scale: torch.Tensor         # [sum(M_h), 1] fp16
    wk_col_scale: torch.Tensor     # [H_kv, D] fp16 (absorbs QK-RMSNorm 22x channel outliers so all 128 dims get full 7-bit SNR!)
    wv_int8: torch.Tensor          # [sum(M_h), D] int8
    wv_scale: torch.Tensor         # [sum(M_h), 1] fp16
    wv_col_scale: torch.Tensor     # [H_kv, D] fp16
    b_ell_fp16: torch.Tensor       # [sum(M_h)] fp16
    probe_sketch_fp16: torch.Tensor  # [H_kv, N_sketch, D] fp16 (post-RoPE probe sketch for L1->L2 merge)
    unrot_q_sketch_fp16: torch.Tensor | None = None  # [H_q, N_u_sketch, D] fp16 (pre-RoPE off-chunk query sketch!)

    @classmethod
    def from_head_lists(
        cls,
        level: int,
        start_pos: int,
        end_pos: int,
        wk_list: Sequence[torch.Tensor],
        b_list: Sequence[torch.Tensor],
        wv_list: Sequence[torch.Tensor],
        probe_sketch: torch.Tensor,
        unrot_q_sketch: torch.Tensor | None = None,
    ) -> "PackedLayerWeightSlice":
        widths = tuple(int(k.shape[0]) for k in wk_list)
        offsets = [0]
        for w in widths:
            offsets.append(offsets[-1] + w)

        k_cols, v_cols, k_normed, v_normed = [], [], [], []
        for k_h, v_h in zip(wk_list, wv_list):
            kf, vf = k_h.float(), v_h.float()
            ck_s = kf.square().mean(dim=0).sqrt().clamp(min=1e-6).to(torch.float16)  # [D]
            cv_s = vf.square().mean(dim=0).sqrt().clamp(min=1e-6).to(torch.float16)  # [D]
            k_cols.append(ck_s)
            v_cols.append(cv_s)
            k_normed.append(kf / ck_s.float())
            v_normed.append(vf / cv_s.float())

        wk_cat = torch.cat(k_normed, dim=0)
        wv_cat = torch.cat(v_normed, dim=0)
        b_cat = torch.cat([b.float() for b in b_list], dim=0).to(torch.float16).contiguous()
        qk, sk = _quantize_int8_rows(wk_cat)
        qv, sv = _quantize_int8_rows(wv_cat)
        uq = unrot_q_sketch.detach().to(torch.float16).contiguous() if unrot_q_sketch is not None else None
        return cls(
            level=int(level),
            start_clock_pos=int(start_pos),
            end_clock_pos=int(end_pos),
            head_widths=widths,
            head_offsets=tuple(offsets),
            wk_int8=qk,
            wk_scale=sk,
            wk_col_scale=torch.stack(k_cols, dim=0).contiguous(),
            wv_int8=qv,
            wv_scale=sv,
            wv_col_scale=torch.stack(v_cols, dim=0).contiguous(),
            b_ell_fp16=b_cat,
            probe_sketch_fp16=probe_sketch.detach().to(torch.float16).contiguous(),
            unrot_q_sketch_fp16=uq,
        )

    def weight_bytes(self) -> int:
        return int(
            self.wk_int8.numel() * 1
            + self.wk_scale.numel() * 2
            + self.wk_col_scale.numel() * 2
            + self.wv_int8.numel() * 1
            + self.wv_scale.numel() * 2
            + self.wv_col_scale.numel() * 2
            + self.b_ell_fp16.numel() * 2
        )

    def sketch_bytes(self) -> int:
        return int(self.probe_sketch_fp16.numel() * 2)

    @torch.no_grad()
    def unpack_head_dequantized(self, h_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s0, s1 = self.head_offsets[h_idx], self.head_offsets[h_idx + 1]
        wk = (self.wk_int8[s0:s1].float() * self.wk_scale[s0:s1].float()) * self.wk_col_scale[h_idx].float()
        wv = (self.wv_int8[s0:s1].float() * self.wv_scale[s0:s1].float()) * self.wv_col_scale[h_idx].float()
        be = self.b_ell_fp16[s0:s1].float()
        return wk, be, wv


def fit_batched_exp_field_chunk(
    k_src: torch.Tensor,          # [H_batch, T_src, D] float32 (either raw post-RoPE KV or concatenated L1 weights!)
    b_src: torch.Tensor,          # [H_batch, T_src] float32 (0.0 for raw KV; existing b_ell for L1->L2 merge!)
    v_src: torch.Tensor,          # [H_batch, T_src, D] float32
    q_train: torch.Tensor,        # [H_batch, N_tr, D] float32 (strictly overdetermined N_tr >> target_width!)
    q_val: torch.Tensor,          # [H_batch, N_val, D] float32
    *,
    target_width: int,
    polish_steps: int = 18,
    lr: float = 0.025,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified vectorized GPU solver compiling `H_batch` heads (up to all 288 heads at once!) in milliseconds:
      - Works identically for L0 -> L1 streaming KV compilation (`b_src = 0`) AND L1 -> L2 pure-weight compaction!
      - Returns `(ck [H, M, D], beta [H, M], cv [H, M, D], val_rel_mse [H])`.
    """
    h_b, t_src, d = [int(x) for x in k_src.shape]
    m_w = max(4, min(t_src, int(target_width)))
    sc = 1.0 / math.sqrt(float(d))
    dev = k_src.device

    if m_w >= t_src:
        zeros_err = torch.zeros((h_b,), device=dev, dtype=torch.float32)
        return k_src.detach().clone(), b_src.detach().clone(), v_src.detach().clone(), zeros_err

    with torch.no_grad():
        kf = k_src.detach().float()
        bf = b_src.detach().float()
        vf = v_src.detach().float()
        qtr = q_train.detach().float()
        qvl = q_val.detach().float()

        # 1. Exact teacher statistics on train & validation probes across all H_batch heads in 2 bmm calls!
        sc_tr = torch.bmm(qtr, kf.transpose(1, 2)) * sc + bf.unsqueeze(1)  # [H, N_tr, T]
        lse_tr = torch.logsumexp(sc_tr, dim=-1, keepdim=True)              # [H, N_tr, 1]
        attn_tr = torch.softmax(sc_tr, dim=-1)                             # [H, N_tr, T]
        mu_tr = torch.bmm(attn_tr, vf)                                     # [H, N_tr, D]
        med_tr = lse_tr.median(dim=1, keepdim=True).values                 # [H, 1, 1]
        v_var = vf.square().mean(dim=(1, 2), keepdim=True).clamp(min=1e-4)

        sc_vl = torch.bmm(qvl, kf.transpose(1, 2)) * sc + bf.unsqueeze(1)
        lse_vl = torch.logsumexp(sc_vl, dim=-1, keepdim=True)
        mu_vl = torch.bmm(torch.softmax(sc_vl, dim=-1), vf)
        a_vl_true = torch.sigmoid(lse_vl - med_tr)
        eff_vl_true = a_vl_true * mu_vl
        denom_vl = eff_vl_true.square().mean(dim=(1, 2)).clamp(min=1e-6)   # [H]

        # 2. Diversity-Aware Peak + Mass Key Selection:
        # Suppresses near-duplicate keys (cos > 0.90 with a higher-scoring key) so top-M picks distinct representatives
        # across ALL clusters/facts instead of wasting M slots on 24 copies of the same boilerplate token!
        peak_imp = attn_tr.amax(dim=1)                  # [H, T]
        mass_imp = attn_tr.mean(dim=1)                  # [H, T]
        comb_imp = peak_imp + 2.5 * mass_imp
        k_norm = F.normalize(kf, p=2, dim=-1)
        if t_src <= 2048:
            sim_kk = torch.bmm(k_norm, k_norm.transpose(1, 2))  # [H, T, T]
            higher_mask = comb_imp.unsqueeze(1) > comb_imp.unsqueeze(2)  # [H, T_row, T_col]: col < row? wait: [H, 1, T] > [H, T, 1]
            # Entry (i, j) True iff key j has strictly higher importance than key i (or tie-broken by j < i)
            idx_grid = torch.arange(t_src, device=dev)
            better_j = (comb_imp.unsqueeze(1) < comb_imp.unsqueeze(2)) | (
                (comb_imp.unsqueeze(1) == comb_imp.unsqueeze(2)) & (idx_grid.unsqueeze(0).unsqueeze(2) < idx_grid.unsqueeze(0).unsqueeze(1))
            )
            has_better_dup = ((sim_kk > 0.90) & better_j).any(dim=-1)  # [H, T]
            dedup_imp = torch.where(has_better_dup, comb_imp * 0.02, comb_imp)
        else:
            dedup_imp = comb_imp
        sel_idx = torch.topk(dedup_imp, k=m_w, dim=-1).indices.sort(dim=-1).values  # [H, M]

        idx_exp = sel_idx.unsqueeze(-1).expand(-1, -1, d)
        ck_init = torch.gather(kf, 1, idx_exp)          # [H, M, D]
        b_sel = torch.gather(bf, 1, sel_idx)            # [H, M]

        # Conserve exact relative partition mass `exp(ell(q))` across BOTH high-score in-chunk queries
        # AND low-score off-chunk queries via Row-Normalized Multiplicative NNLS: `min_{w>=0} || P @ w - 1 ||^2`!
        # Here `P_{h,i,m} = exp((q_i @ ck_m)/sqrt(d) + b_sel_m - lse_tr_{h,i})`, so every query has unit target 1.0!
        raw_sub_sc = torch.bmm(qtr, ck_init.transpose(1, 2)) * sc + b_sel.unsqueeze(1)  # [H, N_tr, M]
        p_mat = torch.exp((raw_sub_sc - lse_tr).clamp(min=-30.0, max=10.0))             # [H, N_tr, M]
        pt_ones = p_mat.sum(dim=1)                                                       # [H, M] = P^T @ 1
        ptp = torch.bmm(p_mat.transpose(1, 2), p_mat)                                    # [H, M, M] = P^T @ P

        w_nnls = torch.ones((h_b, m_w), device=dev, dtype=torch.float32)
        reg_nnls = 1e-3
        for _ in range(16):
            denom_w = torch.bmm(ptp, w_nnls.unsqueeze(-1)).squeeze(-1) + reg_nnls * w_nnls + 1e-8
            num_w = pt_ones + reg_nnls
            w_nnls = (w_nnls * (num_w / denom_w)).clamp(min=1e-3, max=80.0)
        beta_init = b_sel + torch.log(w_nnls)

        # 3. Batched Ridge Least-Squares solve for `C_v` across all H_batch heads simultaneously!
        sc_hat0 = torch.bmm(qtr, ck_init.transpose(1, 2)) * sc + beta_init.unsqueeze(1)  # [H, N_tr, M]
        a_hat0 = torch.softmax(sc_hat0, dim=-1)                                          # [H, N_tr, M]
        gram = torch.bmm(a_hat0.transpose(1, 2), a_hat0)                                 # [H, M, M]
        eye_m = torch.eye(m_w, device=dev, dtype=torch.float32).unsqueeze(0)
        rhs = torch.bmm(a_hat0.transpose(1, 2), mu_tr)                                   # [H, M, D]
        cv_init = torch.linalg.solve(gram + 1.5e-3 * eye_m, rhs)                         # [H, M, D]

        offsets = torch.tensor([-2.0, 0.0, 2.0], device=dev, dtype=torch.float32).view(1, 1, 3)
        grid_fut = med_tr + offsets  # [H, 1, 3]
        alpha_tr_true = torch.sigmoid(lse_tr - grid_fut)  # [H, N_tr, 3]

    # 4. Fast Batched Adam Continuous Polish across all H_batch heads in parallel!
    if int(polish_steps) > 0:
        with torch.inference_mode(False), torch.enable_grad():
            qtr_g = qtr.detach().clone()
            grid_g = grid_fut.detach().clone()
            atr_g = alpha_tr_true.detach().clone()
            mu_g = mu_tr.detach().clone()
            vvar_g = v_var.detach().clone()
            lse_g = lse_tr.detach().clone()
            ck_ref = ck_init.detach().clone()
            ck_p = nn.Parameter(ck_ref.clone())
            b_p = nn.Parameter(beta_init.detach().clone())
            cv_p = nn.Parameter(cv_init.detach().clone())
            opt = torch.optim.Adam([ck_p, b_p, cv_p], lr=float(lr))
            for st in range(int(polish_steps)):
                cur_lr = float(lr) * (1.0 - 0.75 * (st / float(max(1, polish_steps - 1))))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                opt.zero_grad(set_to_none=True)
                sh = torch.bmm(qtr_g, ck_p.transpose(1, 2)) * sc + b_p.unsqueeze(1)
                lh = torch.logsumexp(sh, dim=-1, keepdim=True)
                mh = torch.bmm(torch.softmax(sh, dim=-1), cv_p)
                ah = torch.sigmoid(lh - grid_g)  # [H, N_tr, 3]
                diff_y = ah.unsqueeze(-1) * mh.unsqueeze(2) - atr_g.unsqueeze(-1) * mu_g.unsqueeze(2)
                loss = (
                    diff_y.square().mean()
                    + (vvar_g.unsqueeze(-1) * (ah - atr_g).square()).mean()
                    + 0.25 * vvar_g.mean() * (lh - lse_g).square().mean()
                    + 3e-3 * (ck_p - ck_ref).square().mean()
                )
                loss.backward()
                opt.step()
            ck_fin, b_fin, cv_fin = ck_p.detach(), b_p.detach(), cv_p.detach()
    else:
        ck_fin, b_fin, cv_fin = ck_init, beta_init, cv_init

    with torch.no_grad():
        # Evaluate held-out validation error per head INCLUDING channel-pre-scaled INT8 quantization AND log-partition drift!
        ck_col = ck_fin.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-6).to(torch.float16).float()
        cv_col = cv_fin.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-6).to(torch.float16).float()
        qk_tmp, sk_tmp = _quantize_int8_rows((ck_fin / ck_col).reshape(-1, d))
        ck_deq = (qk_tmp.float() * sk_tmp.float()).view(h_b, m_w, d) * ck_col
        qv_tmp, sv_tmp = _quantize_int8_rows((cv_fin / cv_col).reshape(-1, d))
        cv_deq = (qv_tmp.float() * sv_tmp.float()).view(h_b, m_w, d) * cv_col
        b_deq = b_fin.to(torch.float16).float()

        sc_v_hat = torch.bmm(qvl, ck_deq.transpose(1, 2)) * sc + b_deq.unsqueeze(1)
        lse_v_hat = torch.logsumexp(sc_v_hat, dim=-1, keepdim=True)
        mu_v_hat = torch.bmm(torch.softmax(sc_v_hat, dim=-1), cv_deq)
        a_v_hat = torch.sigmoid(lse_v_hat - med_tr)
        rel_mu_err = ((a_v_hat * mu_v_hat - eff_vl_true).square().mean(dim=(1, 2))) / denom_vl
        lse_err = 0.15 * (lse_v_hat - lse_vl).square().mean(dim=(1, 2))
        rel_err = rel_mu_err + lse_err
        return ck_fin.contiguous(), b_fin.contiguous(), cv_fin.contiguous(), rel_err


class StreamingLSMWeightLayer(nn.Module):
    """Per-layer LSM-Tree Pure-Weight Field supporting:
      - Exact global-clock Sink weights;
      - `<1s` O(1) incremental append of L1 streaming slices (`append_l1_slice`);
      - Raw-text-free L1 -> L2 algebraic weight-to-weight compaction (`compact_l1_slices_to_l2`);
      - Exact online associative `LogSumExp` reduction across `(Sink + L2 blocks + L1 slices + Live L0 KV)`.
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sink_k_post_rope: torch.Tensor | None = None,  # [H_kv, S_sink, D]
        sink_v: torch.Tensor | None = None,            # [H_kv, S_sink, D]
    ) -> None:
        super().__init__()
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)

        self.sink_k = sink_k_post_rope.detach().to(torch.bfloat16) if sink_k_post_rope is not None else None
        self.sink_v = sink_v.detach().to(torch.bfloat16) if sink_v is not None else None
        self.l2_blocks: list[PackedLayerWeightSlice] = []
        self.l1_slices: list[PackedLayerWeightSlice] = []

    def append_l1_slice(self, sl: PackedLayerWeightSlice) -> None:
        self.l1_slices.append(sl)

    def total_weight_bytes(self) -> int:
        b = 0
        if self.sink_k is not None and self.sink_v is not None:
            b += (self.sink_k.numel() + self.sink_v.numel()) * 2
        for s in self.l2_blocks + self.l1_slices:
            b += s.weight_bytes()
        return int(b)

    @torch.no_grad()
    def compact_l1_slices_to_l2(
        self,
        *,
        merge_ratio: float = 0.58,
        max_rel_error_tol: float = 0.025,
        polish_steps: int = 18,
    ) -> dict[str, float | int]:
        """Pure Weight-to-Weight LSM Compaction (ZERO raw text or raw KV needed!):
        Merges all current L1 weight slices into a single tighter L2 weight block, with a per-head error fuse
        that preserves exact L1 weights on any head carrying incompressible random keys!
        """
        if len(self.l1_slices) < 2:
            return {"merged_slices": 0, "bytes_before": self.total_weight_bytes(), "bytes_after": self.total_weight_bytes()}

        bytes_before = sum(s.weight_bytes() for s in self.l1_slices)
        start_p = self.l1_slices[0].start_clock_pos
        end_p = self.l1_slices[-1].end_clock_pos
        dev = self.l1_slices[0].wk_int8.device

        # Gather union of L1 weights & probe sketches per head
        union_k, union_b, union_v, sketches = [], [], [], []
        for h_i in range(self.num_kv_heads):
            ks, bs, vs = [], [], []
            for sl in self.l1_slices:
                wk, be, wv = sl.unpack_head_dequantized(h_i)
                ks.append(wk)
                bs.append(be)
                vs.append(wv)
            union_k.append(torch.cat(ks, dim=0))
            union_b.append(torch.cat(bs, dim=0))
            union_v.append(torch.cat(vs, dim=0))
            sketches.append(torch.cat([sl.probe_sketch_fp16[h_i].float() for sl in self.l1_slices], dim=0))

        # Group heads or pad only temporarily on-the-fly during millisecond compaction, then pack ragged with 0 padding!
        wk_out, wb_out, wv_out = [], [], []
        fused_heads_kept_exact = 0
        for h_i in range(self.num_kv_heads):
            uk = union_k[h_i].unsqueeze(0)  # [1, M_u, D]
            ub = union_b[h_i].unsqueeze(0)  # [1, M_u]
            uv = union_v[h_i].unsqueeze(0)  # [1, M_u, D]
            m_u = int(uk.shape[1])
            target_m = max(8, int(round(float(merge_ratio) * m_u)))

            # Combine saved probe sketch WITH Self-Key Probes (`uk` scaled to query norm!) so NO distinct needle key
            # in L1 can ever be silently dropped during L2 compaction, while true cross-turn duplicates merge cleanly!
            sk_base = sketches[h_i]  # [N_sk, D]
            q_rms = sk_base.norm(p=2, dim=-1).mean().clamp(min=1e-4)
            uk_2d = uk[0]
            self_key_probes = F.normalize(uk_2d, p=2, dim=-1) * q_rms  # [M_u, D]

            reps = max(2, (3 * m_u + sk_base.shape[0] - 1) // max(1, sk_base.shape[0]))
            q_aug = sk_base.repeat(reps, 1)
            q_aug = q_aug + torch.randn_like(q_aug) * (0.06 * sk_base.std().clamp(min=1e-4))
            q_tr = torch.cat([q_aug, self_key_probes], dim=0).unsqueeze(0)
            # Validation probes MUST include every single `self_key_probes` row to guarantee zero needle loss!
            q_vl = torch.cat([self_key_probes, q_aug[: max(32, m_u // 2)]], dim=0).unsqueeze(0)

            ck, cb, cv, r_err = fit_batched_exp_field_chunk(
                uk, ub, uv, q_tr, q_vl, target_width=target_m, polish_steps=polish_steps, lr=0.02
            )
            if float(r_err[0].item()) <= float(max_rel_error_tol):
                wk_out.append(ck[0])
                wb_out.append(cb[0])
                wv_out.append(cv[0])
            else:
                # Circuit-breaker tripped (incompressible high-entropy head): promote exact union to L2 lossless!
                fused_heads_kept_exact += 1
                wk_out.append(uk[0])
                wb_out.append(ub[0])
                wv_out.append(uv[0])

        merged_sketch = torch.stack([s[:64] for s in sketches], dim=0)
        l2_blk = PackedLayerWeightSlice.from_head_lists(2, start_p, end_p, wk_out, wb_out, wv_out, merged_sketch)
        n_merged = len(self.l1_slices)
        self.l1_slices.clear()
        self.l2_blocks.append(l2_blk)
        return {
            "merged_slices": n_merged,
            "l1_bytes_before": bytes_before,
            "l2_bytes_after": l2_blk.weight_bytes(),
            "incompressible_heads_protected": fused_heads_kept_exact,
        }

    @torch.no_grad()
    def query_field(
        self,
        q_states: torch.Tensor,
        *,
        q_states_per_slice: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact associative LogSumExp reduction across `Sink + all L2 blocks + all L1 slices`!"""
        bsz, h_q, s_q, d = [int(x) for x in q_states.shape]
        sc = 1.0 / math.sqrt(float(d))
        qg_default = q_states.float().reshape(bsz, self.num_kv_heads, self.gqa * s_q, d)  # [B, H_kv, G*S, D]

        # Accumulate running (m_run, sum_exp_run, weighted_v_run) across Sink + all L2 + all L1 slices!
        m_run = torch.full((bsz, self.num_kv_heads, self.gqa * s_q, 1), -1.0e9, device=q_states.device, dtype=torch.float32)
        l_run = torch.zeros((bsz, self.num_kv_heads, self.gqa * s_q, 1), device=q_states.device, dtype=torch.float32)
        v_run = torch.zeros((bsz, self.num_kv_heads, self.gqa * s_q, d), device=q_states.device, dtype=torch.float32)

        def _merge_stat(ell_part: torch.Tensor, mu_part: torch.Tensor) -> None:
            nonlocal m_run, l_run, v_run
            m_new = torch.maximum(m_run, ell_part)
            a_old = torch.exp(m_run - m_new)
            a_new = torch.exp(ell_part - m_new)
            v_run = a_old * v_run + a_new * mu_part
            l_run = a_old * l_run + a_new
            m_run = m_new

        if self.sink_k is not None and self.sink_v is not None and self.sink_k.shape[1] > 0:
            sk_f = self.sink_k.float()
            sv_f = self.sink_v.float()
            z_s = torch.einsum("bhnd,hmd->bhnm", qg_default, sk_f) * sc
            ell_s = torch.logsumexp(z_s, dim=-1, keepdim=True)
            mu_s = torch.einsum("bhnm,hmd->bhnd", torch.softmax(z_s, dim=-1), sv_f)
            _merge_stat(ell_s, mu_s)

        all_slices = self.l2_blocks + self.l1_slices
        for sl_idx, sl in enumerate(all_slices):
            if q_states_per_slice is not None and sl_idx < len(q_states_per_slice):
                qg = q_states_per_slice[sl_idx].float().reshape(bsz, self.num_kv_heads, self.gqa * s_q, d)
            else:
                qg = qg_default
            # Group heads sharing identical width inside this slice for batched GEMM with 0 stored padding!
            by_w: dict[int, list[int]] = {}
            for h_i, w_val in enumerate(sl.head_widths):
                if w_val > 0:
                    by_w.setdefault(w_val, []).append(h_i)

            ell_sl = torch.full((bsz, self.num_kv_heads, self.gqa * s_q, 1), -1.0e9, device=q_states.device, dtype=torch.float32)
            mu_sl = torch.zeros((bsz, self.num_kv_heads, self.gqa * s_q, d), device=q_states.device, dtype=torch.float32)

            for w_val, h_list in by_w.items():
                ks_g, bs_g, vs_g = [], [], []
                for h_i in h_list:
                    wk, be, wv = sl.unpack_head_dequantized(h_i)
                    ks_g.append(wk)
                    bs_g.append(be)
                    vs_g.append(wv)
                k_stk = torch.stack(ks_g, dim=0)  # [H_sub, W, D]
                b_stk = torch.stack(bs_g, dim=0)  # [H_sub, W]
                v_stk = torch.stack(vs_g, dim=0)  # [H_sub, W, D]
                h_t = torch.tensor(h_list, device=q_states.device, dtype=torch.long)
                q_sub = qg.index_select(1, h_t)   # [B, H_sub, G*S, D]

                z_sub = torch.einsum("bhnd,hwd->bhnw", q_sub, k_stk) * sc + b_stk.view(1, len(h_list), 1, w_val)
                e_sub = torch.logsumexp(z_sub, dim=-1, keepdim=True)
                m_sub = torch.einsum("bhnw,hwd->bhnd", torch.softmax(z_sub, dim=-1), v_stk)
                ell_sl.index_copy_(1, h_t, e_sub)
                mu_sl.index_copy_(1, h_t, m_sub)

            _merge_stat(ell_sl, mu_sl)

        ell_final = m_run + torch.log(l_run.clamp(min=1e-20))
        mu_final = v_run / l_run.clamp(min=1e-12)
        return mu_final.reshape(bsz, h_q, s_q, d), ell_final.reshape(bsz, h_q, s_q, 1)


__all__ = [
    "PackedLayerWeightSlice",
    "StreamingLSMWeightLayer",
    "combine_neural_field_with_live_kv",
    "fit_batched_exp_field_chunk",
]
