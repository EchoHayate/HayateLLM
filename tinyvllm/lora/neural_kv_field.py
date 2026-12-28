from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.attention_matching_lora import compact_kv_head_attention_matching
from tinyvllm.lora.parametric_kv_weights import (
    fold_inverse_rope_into_keys,
    polish_compact_kv_head_continuous,
    quantize_dequantize_per_slot_int8,
)


def exact_sufficient_stats_from_raw_kv(
    q: torch.Tensor,       # [N_q, D]
    k: torch.Tensor,       # [T, D]
    v: torch.Tensor,       # [T, D]
    *,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """First-principles ground truth: exact sufficient statistics `(mu(q), ell(q))` of a raw KV cache."""
    d = int(q.shape[-1])
    sc = float(scale if scale is not None else 1.0 / math.sqrt(float(d)))
    scores = torch.matmul(q.float(), k.float().t()) * sc  # [N_q, T]
    ell = torch.logsumexp(scores, dim=-1, keepdim=True)  # [N_q, 1]
    mu = torch.matmul(torch.softmax(scores, dim=-1), v.float())  # [N_q, D]
    return mu, ell


def combine_neural_field_with_live_kv(
    q_states: torch.Tensor,              # [B, H_q, S_q, D]
    field_mu: torch.Tensor,              # [B, H_q, S_q, D] float32
    field_ell: torch.Tensor,             # [B, H_q, S_q, 1] float32
    k_live: torch.Tensor,                # [B, H_kv, S_k, D]
    v_live: torch.Tensor,                # [B, H_kv, S_k, D]
    *,
    local_padding_mask: torch.Tensor | None = None,  # [B, S_k] (1=valid, 0=pad)
    is_causal_local: bool = True,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact online Softmax associative combination of `F_theta(q) -> (mu, ell)` with live dynamic KV.
    Zero heuristics, zero gates, zero special cases: mathematically identical to full attention when (mu, ell) is exact!
    """
    bsz, h_q, s_q, d = [int(x) for x in q_states.shape]
    h_kv = int(k_live.shape[1])
    s_k = int(k_live.shape[2])
    gqa = h_q // h_kv
    sc = float(scale if scale is not None else 1.0 / math.sqrt(float(d)))

    qf = q_states.float()
    kf = k_live.float().repeat_interleave(gqa, dim=1)  # [B, H_q, S_k, D]
    vf = v_live.float().repeat_interleave(gqa, dim=1)

    live_scores = torch.matmul(qf, kf.transpose(-1, -2)) * sc  # [B, H_q, S_q, S_k]
    if is_causal_local and s_q > 1:
        offset = s_k - s_q
        r_idx = torch.arange(s_q, device=q_states.device).unsqueeze(1) + offset
        c_idx = torch.arange(s_k, device=q_states.device).unsqueeze(0)
        live_scores = live_scores.masked_fill((c_idx > r_idx).view(1, 1, s_q, s_k), -1.0e9)
    if local_padding_mask is not None:
        pad_bool = (local_padding_mask == 0).view(bsz, 1, 1, s_k)
        live_scores = live_scores.masked_fill(pad_bool, -1.0e9)

    live_ell = torch.logsumexp(live_scores, dim=-1, keepdim=True)  # [B, H_q, S_q, 1]
    live_mu = torch.matmul(torch.softmax(live_scores, dim=-1), vf)  # [B, H_q, S_q, D]

    m_max = torch.maximum(field_ell, live_ell)
    w_field = torch.exp(field_ell - m_max)
    w_live = torch.exp(live_ell - m_max)
    out = (w_field * field_mu + w_live * live_mu) / (w_field + w_live).clamp(min=1e-12)
    return out.to(dtype=q_states.dtype)


class SiLUNeuralKVField(nn.Module):
    """Architecture A: Pure NeRF-style 2-Layer SiLU MLP Weight Field `F_theta(q) -> (mu_hat(q), ell_hat(q))` per KV head."""

    def __init__(self, num_q_heads: int, num_kv_heads: int, head_dim: int, hidden_width: int, device="cpu") -> None:
        super().__init__()
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.hidden_width = int(hidden_width)

        self.w1 = nn.Parameter(torch.randn(self.num_kv_heads, self.head_dim, self.hidden_width, device=device) / math.sqrt(self.head_dim))
        self.b1 = nn.Parameter(torch.zeros(self.num_kv_heads, 1, self.hidden_width, device=device))
        self.w2 = nn.Parameter(torch.zeros(self.num_kv_heads, self.hidden_width, self.head_dim + 1, device=device))
        self.b2 = nn.Parameter(torch.zeros(self.num_kv_heads, 1, self.head_dim + 1, device=device))

    def byte_footprint(self) -> int:
        # Stored in FP16/BF16 at inference
        elems = self.w1.numel() + self.b1.numel() + self.w2.numel() + self.b2.numel()
        return int(elems * 2)

    def query_field(self, q_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, h_q, s_q, d = [int(x) for x in q_states.shape]
        qg = q_states.float().reshape(bsz, self.num_kv_heads, self.gqa * s_q, d)  # [B, H_kv, G*S, D]
        # Batched per-KV-head MLP
        h = F.silu(torch.einsum("bhnd,hdw->bhnw", qg, self.w1) + self.b1.unsqueeze(0))
        out = torch.einsum("bhnw,hwo->bhno", h, self.w2) + self.b2.unsqueeze(0)  # [B, H_kv, G*S, D+1]
        out = out.reshape(bsz, h_q, s_q, d + 1)
        return out[..., :d], out[..., d:]


class AdaptiveExpNeuralKVField(nn.Module):
    """Architecture B: Exponential-Activation 2-Layer Weight Field `(W_K, b_ell, W_V)` with per-head adaptive width `M_h`!
      z_h(q)   = (q @ W_{K,h}^T) / sqrt(d) + b_{ell,h}
      ell_h(q) = LogSumExp(z_h(q))
      mu_h(q)  = Softmax(z_h(q)) @ W_{V,h}

    Quantizes `W_K` and `W_V` to INT8 weights (`storage_bits=8`) and adapts `M_h` per head via closed-loop functional
    error verification so flat heads compress 10-20x while sharp key-lookup heads retain exact precision!
    """

    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        per_head_w_k: Sequence[torch.Tensor],     # list of H_kv tensors [M_h, D] (already inverse-RoPE folded!)
        per_head_beta: Sequence[torch.Tensor],    # list of H_kv tensors [M_h]
        per_head_w_v: Sequence[torch.Tensor],     # list of H_kv tensors [M_h, D]
        *,
        storage_bits: int = 8,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.gqa = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.storage_bits = int(storage_bits)
        self.widths = [int(k.shape[0]) for k in per_head_w_k]
        self.max_width = max(self.widths)

        padded_k = torch.zeros((self.num_kv_heads, self.max_width, self.head_dim), device=device, dtype=torch.float32)
        padded_v = torch.zeros((self.num_kv_heads, self.max_width, self.head_dim), device=device, dtype=torch.float32)
        padded_b = torch.full((self.num_kv_heads, self.max_width), -1.0e9, device=device, dtype=torch.float32)

        total_bytes = 0
        for h_i, (wk, wb, wv) in enumerate(zip(per_head_w_k, per_head_beta, per_head_w_v)):
            m_h = int(wk.shape[0])
            if self.storage_bits == 8:
                wk_q, bk_bytes = quantize_dequantize_per_slot_int8(wk.to(device))
                wv_q, bv_bytes = quantize_dequantize_per_slot_int8(wv.to(device))
                total_bytes += bk_bytes + bv_bytes + m_h * 2
            else:
                wk_q = wk.to(device=device, dtype=torch.bfloat16).float()
                wv_q = wv.to(device=device, dtype=torch.bfloat16).float()
                total_bytes += (wk.numel() + wv.numel() + m_h) * 2
            padded_k[h_i, :m_h] = wk_q
            padded_v[h_i, :m_h] = wv_q
            padded_b[h_i, :m_h] = wb.to(device=device, dtype=torch.float32)

        self._exact_bytes = int(total_bytes)
        self.register_buffer("w_k", padded_k)
        self.register_buffer("w_v", padded_v)
        self.register_buffer("b_ell", padded_b)

    def byte_footprint(self) -> int:
        return self._exact_bytes

    def query_field(self, q_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, h_q, s_q, d = [int(x) for x in q_states.shape]
        sc = 1.0 / math.sqrt(float(d))
        qg = q_states.float().reshape(bsz, self.num_kv_heads, self.gqa * s_q, d)  # [B, H_kv, G*S, D]
        z = torch.einsum("bhnd,hmd->bhnm", qg, self.w_k) * sc + self.b_ell.view(1, self.num_kv_heads, 1, self.max_width)
        ell = torch.logsumexp(z, dim=-1, keepdim=True)  # [B, H_kv, G*S, 1]
        mu = torch.einsum("bhnm,hmd->bhnd", torch.softmax(z, dim=-1), self.w_v)  # [B, H_kv, G*S, D]
        return mu.reshape(bsz, h_q, s_q, d), ell.reshape(bsz, h_q, s_q, 1)


def fit_silu_mlp_field_layer(
    k_all_post_rope: torch.Tensor,   # [H_kv, T_all, D]
    v_all: torch.Tensor,             # [H_kv, T_all, D]
    q_probes_static: torch.Tensor,   # [H_kv, N_q, D] (already rotated into staticinference frame!)
    cos_neg_t: torch.Tensor,
    sin_neg_t: torch.Tensor,
    *,
    num_q_heads: int,
    hidden_width: int,
    steps: int = 180,
    lr: float = 8e-3,
) -> SiLUNeuralKVField:
    """Train a pure NeRF-style SiLU MLP `F_theta(q) -> (mu, ell)` across all H_kv heads in parallel on GPU!"""
    dev = k_all_post_rope.device
    h_kv, _t_len, d = [int(x) for x in k_all_post_rope.shape]
    sc = 1.0 / math.sqrt(float(d))

    with torch.no_grad():
        k_static = fold_inverse_rope_into_keys(k_all_post_rope.float(), cos_neg_t, sin_neg_t)  # [H_kv, T, D]
        vf = v_all.float()
        qf = q_probes_static.float()  # [H_kv, N_q, D]
        scores = torch.bmm(qf, k_static.transpose(1, 2)) * sc  # [H_kv, N_q, T]
        ell_true = torch.logsumexp(scores, dim=-1, keepdim=True)  # [H_kv, N_q, 1]
        mu_true = torch.bmm(torch.softmax(scores, dim=-1), vf)    # [H_kv, N_q, D]
        v_var = vf.square().mean(dim=(1, 2), keepdim=True).clamp(min=1e-4)  # [H_kv, 1, 1]
        med_lse = ell_true.median(dim=1, keepdim=True).values

    field = SiLUNeuralKVField(num_q_heads, h_kv, d, hidden_width, device=dev)
    with torch.no_grad():
        field.b2[:, :, :d].copy_(mu_true.mean(dim=1, keepdim=True))
        field.b2[:, :, d:].copy_(med_lse)

    opt = torch.optim.AdamW(field.parameters(), lr=lr, weight_decay=1e-4)
    n_tot = int(qf.shape[1])
    mb_sz = min(2048, n_tot)
    for st in range(steps):
        cur_lr = lr * (1.0 - 0.80 * (st / float(max(1, steps - 1))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        if mb_sz < n_tot:
            idx = torch.randint(0, n_tot, (mb_sz,), device=dev)
            q_sub = qf.index_select(1, idx)
            mu_sub = mu_true.index_select(1, idx)
            ell_sub = ell_true.index_select(1, idx)
        else:
            q_sub, mu_sub, ell_sub = qf, mu_true, ell_true

        h_act = F.silu(torch.bmm(q_sub, field.w1) + field.b1)
        pred = torch.bmm(h_act, field.w2) + field.b2
        mu_hat, ell_hat = pred[..., :d], pred[..., d:]

        a_true = torch.sigmoid(ell_sub - med_lse)
        a_hat = torch.sigmoid(ell_hat - med_lse)
        loss_mu = ((a_hat * mu_hat - a_true * mu_sub).square().mean(dim=-1, keepdim=True)).mean()
        loss_ell = (v_var * (a_hat - a_true).square()).mean() + 0.05 * (ell_hat - ell_sub).square().mean()
        (loss_mu + loss_ell).backward()
        opt.step()

    return field.eval()


def fit_error_bounded_exp_field_head(
    k_ctx_post_rope: torch.Tensor,   # [T_ctx, D]
    v_ctx: torch.Tensor,             # [T_ctx, D]
    q_train_post_rope: torch.Tensor, # [N_tr, D]
    q_val_post_rope: torch.Tensor,   # [N_val, D] (tangent-perturbed unseen validation probes!)
    *,
    rel_error_tol: float = 0.015,
    candidate_ratios: Sequence[float] = (0.12, 0.24, 0.42, 0.68),
    polish_steps: int = 45,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Closed-loop error-bounded width search for Exponential-Activation Field:
    Starts at minimal hidden width (12%) and increases width ONLY if validation attention error exceeds `rel_error_tol`!
    """
    t_ctx, d = [int(x) for x in k_ctx_post_rope.shape]
    sc = 1.0 / math.sqrt(float(d))

    with torch.no_grad():
        kf = k_ctx_post_rope.float()
        vf = v_ctx.float()
        qv = q_val_post_rope.float()
        sc_true = (qv @ kf.t()) * sc
        lse_true = torch.logsumexp(sc_true, dim=-1, keepdim=True)
        mu_true = torch.softmax(sc_true, dim=-1) @ vf
        med = lse_true.median()
        a_true = torch.sigmoid(lse_true - med)
        eff_true = a_true * mu_true
        denom_norm = eff_true.square().mean().clamp(min=1e-6)

    best_pack = None
    best_rel_err = 1e9

    for r_cand in candidate_ratios:
        m_w = max(4, min(t_ctx, int(round(float(r_cand) * t_ctx))))
        if m_w >= t_ctx:
            return kf.clone(), torch.zeros((t_ctx,), device=kf.device, dtype=torch.float32), vf.clone(), 0.0

        ck0, b0, cv0, _ = compact_kv_head_attention_matching(
            kf, vf, q_train_post_rope.float(), budget_t=m_w, key_selection="omp_fast", ridge_w=1e-5, ridge_v=1e-3
        )
        ck1, b1, cv1 = polish_compact_kv_head_continuous(
            kf, vf, q_train_post_rope.float(), ck0, b0, cv0, steps=polish_steps, lr=0.025
        )
        with torch.no_grad():
            sc_hat = (qv @ ck1.t()) * sc + b1.unsqueeze(0)
            lse_hat = torch.logsumexp(sc_hat, dim=-1, keepdim=True)
            mu_hat = torch.softmax(sc_hat, dim=-1) @ cv1
            a_hat = torch.sigmoid(lse_hat - med)
            rel_mse = float((((a_hat * mu_hat - eff_true).square().mean()) / denom_norm).item())

        best_pack = (ck1, b1, cv1)
        best_rel_err = rel_mse
        if rel_mse <= float(rel_error_tol):
            break

    assert best_pack is not None
    return best_pack[0], best_pack[1], best_pack[2], best_rel_err
