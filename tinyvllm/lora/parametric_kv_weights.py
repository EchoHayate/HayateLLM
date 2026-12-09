from __future__ import annotations

import math
from typing import Sequence
import torch
from torch import nn
import torch.nn.functional as F


def fold_inverse_rope_into_keys(
    keys_post_rope: torch.Tensor,
    cos_neg_prefix_len: torch.Tensor,
    sin_neg_prefix_len: torch.Tensor,
) -> torch.Tensor:
    kf = keys_post_rope.float()
    half = kf.shape[-1] // 2
    rot = torch.cat([-kf[..., half:], kf[..., :half]], dim=-1)
    c = cos_neg_prefix_len.to(device=kf.device, dtype=torch.float32)
    s = sin_neg_prefix_len.to(device=kf.device, dtype=torch.float32)
    while c.ndim < kf.ndim:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    return (kf * c + rot * s).contiguous()


@torch.no_grad()
def quantize_dequantize_per_slot_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, int]:
    # Per-slot symmetric INT8 quantization along last dim (head_dim): 1 byte/elem + 2 bytes FP16 scale per slot!
    tf = tensor.detach().float()
    max_abs = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales_fp16 = (max_abs / 127.0).to(dtype=torch.float16)
    scales_f32 = scales_fp16.float().clamp(min=1e-8)
    q_int8 = torch.clamp(torch.round(tf / scales_f32), -127, 127).to(torch.int8)
    deq = (q_int8.float() * scales_fp16.float()).contiguous()
    num_slots = int(tf.numel() // max(int(tf.shape[-1]), 1))
    packed_bytes = int(q_int8.numel()) + num_slots * 2
    return deq, packed_bytes


@torch.no_grad()
def allocate_nonuniform_head_budgets(
    sensitivities: torch.Tensor,
    *,
    total_slots: int,
    min_slots: int,
    max_slots: int,
) -> torch.Tensor:
    orig_shape = sensitivities.shape
    w = sensitivities.detach().cpu().float().reshape(-1).clamp(min=1e-8)
    n_heads = int(w.numel())
    lo = int(min_slots)
    hi = int(max_slots)
    tot = int(total_slots)

    if tot < n_heads * lo or tot > n_heads * hi:
        raise ValueError(f"total_slots={tot} outside feasible range [{n_heads * lo}, {n_heads * hi}]")

    alloc_float = torch.full((n_heads,), float(lo), dtype=torch.float64)
    capped = torch.zeros((n_heads,), dtype=torch.bool)
    rem = float(tot - n_heads * lo)
    w64 = w.to(torch.float64)

    for _ in range(n_heads + 2):
        if rem <= 1e-7 or bool(capped.all()):
            break
        active = ~capped
        w_sum = float(w64[active].sum().item())
        if w_sum <= 1e-12:
            share = torch.full_like(w64[active], rem / float(int(active.sum().item())))
        else:
            share = rem * (w64[active] / w_sum)
        cand = alloc_float[active] + share
        over = cand >= float(hi) - 1e-9
        if bool(over.any()):
            act_idx = torch.nonzero(active, as_tuple=False).view(-1)
            over_idx = act_idx[over]
            spent = float((float(hi) - alloc_float[over_idx]).sum().item())
            alloc_float[over_idx] = float(hi)
            capped[over_idx] = True
            rem = max(0.0, rem - spent)
        else:
            alloc_float[active] = cand
            rem = 0.0
            break

    base_int = torch.floor(alloc_float + 1e-9).to(torch.long).clamp(min=lo, max=hi)
    deficit = tot - int(base_int.sum().item())
    if deficit > 0:
        frac = alloc_float - base_int.to(torch.float64)
        frac = torch.where(base_int < hi, frac, torch.full_like(frac, -1e9))
        top_i = torch.topk(frac, k=deficit, largest=True).indices
        base_int[top_i] += 1
    elif deficit < 0:
        frac = alloc_float - base_int.to(torch.float64)
        frac = torch.where(base_int > lo, frac, torch.full_like(frac, 1e9))
        bot_i = torch.topk(frac, k=-deficit, largest=False).indices
        base_int[bot_i] -= 1

    return base_int.view(orig_shape).to(device=sensitivities.device)


def polish_compact_kv_head_continuous(
    k_orig: torch.Tensor,
    v_orig: torch.Tensor,
    q_ref: torch.Tensor,
    c_k_init: torch.Tensor,
    beta_init: torch.Tensor,
    c_v_init: torch.Tensor,
    *,
    steps: int = 50,
    lr: float = 0.025,
    prox_weight: float = 0.005,
    ridge_v: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = k_orig.device
    head_dim = int(k_orig.shape[1])
    t_keep = int(c_k_init.shape[0])
    scale = 1.0 / math.sqrt(float(head_dim))

    if int(steps) <= 0 or t_keep >= int(k_orig.shape[0]):
        return c_k_init.detach().float().clone(), beta_init.detach().float().clone(), c_v_init.detach().float().clone()

    with torch.no_grad():
        kf = k_orig.detach().float()
        vf = v_orig.detach().float()
        qf = q_ref.detach().float()
        sc_orig = (qf @ kf.t()) * scale
        lse_orig = torch.logsumexp(sc_orig, dim=-1, keepdim=True)  # [n_q, 1]
        y_target = F.softmax(sc_orig, dim=-1) @ vf                # [n_q, d_h]
        v_var = vf.square().mean().clamp(min=1e-4)

        # 5 future log-mass anchor levels spanning [0.05..0.95] prefix attention share
        med_lse = lse_orig.median()
        offsets = torch.tensor([-2.5, -1.0, 0.0, 1.0, 2.5], device=dev, dtype=torch.float32).view(1, 5)
        lse_fut_grid = med_lse + offsets                          # [1, 5]
        alpha_true = torch.sigmoid(lse_orig - lse_fut_grid)       # [n_q, 5]

        def _expected_concat_loss(ck_t: torch.Tensor, b_t: torch.Tensor, cv_t: torch.Tensor) -> torch.Tensor:
            sc = (qf @ ck_t.t()) * scale + b_t.unsqueeze(0)
            lse_hat = torch.logsumexp(sc, dim=-1, keepdim=True)   # [n_q, 1]
            y_hat = F.softmax(sc, dim=-1) @ cv_t                  # [n_q, d_h]
            alpha_hat = torch.sigmoid(lse_hat - lse_fut_grid)     # [n_q, 5]

            # Exact E_{O_fut}[|| alpha_hat * y_hat + (1-alpha_hat)*O_fut - (alpha*y + (1-alpha)*O_fut) ||^2]
            diff_y = (alpha_hat.unsqueeze(-1) * y_hat.unsqueeze(1)) - (alpha_true.unsqueeze(-1) * y_target.unsqueeze(1))
            term_out = diff_y.square().mean()
            term_mass = v_var * (alpha_hat - alpha_true).square().mean()
            return term_out + term_mass

        best_loss = float(_expected_concat_loss(c_k_init.float(), beta_init.float(), c_v_init.float()).item())
        best_state = (
            c_k_init.detach().float().clone(),
            beta_init.detach().float().clone(),
            c_v_init.detach().float().clone(),
        )

    with torch.enable_grad():
        ck_ref = c_k_init.detach().float()
        ck_p = nn.Parameter(ck_ref.clone())
        b_p = nn.Parameter(beta_init.detach().float().clone())
        cv_p = nn.Parameter(c_v_init.detach().float().clone())
        opt = torch.optim.Adam([ck_p, b_p, cv_p], lr=float(lr))

        for st in range(int(steps)):
            cur_lr = float(lr) * (1.0 - 0.75 * (st / float(max(int(steps) - 1, 1))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            sc = (qf @ ck_p.t()) * scale + b_p.unsqueeze(0)
            lse_hat = torch.logsumexp(sc, dim=-1, keepdim=True)
            y_hat = F.softmax(sc, dim=-1) @ cv_p
            alpha_hat = torch.sigmoid(lse_hat - lse_fut_grid)
            diff_y = (alpha_hat.unsqueeze(-1) * y_hat.unsqueeze(1)) - (alpha_true.unsqueeze(-1) * y_target.unsqueeze(1))
            prox = float(prox_weight) * (ck_p - ck_ref).square().mean()
            loss = diff_y.square().mean() + v_var * (alpha_hat - alpha_true).square().mean() + prox
            loss.backward()
            opt.step()

    with torch.no_grad():
        cand_loss = float(_expected_concat_loss(ck_p.detach(), b_p.detach(), cv_p.detach()).item())
        if cand_loss < best_loss:
            return ck_p.detach().contiguous(), b_p.detach().contiguous(), cv_p.detach().contiguous()
        return best_state


class ParametricSoftmaxKVBank(nn.Module):
    def __init__(
        self,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rank_slots: int,
        *,
        init_w_k: torch.Tensor | None = None,
        init_beta: torch.Tensor | None = None,
        init_w_v: torch.Tensor | None = None,
        active_counts: Sequence[int] | None = None,
        storage_bits: int = 16,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if int(storage_bits) not in (8, 16):
            raise ValueError("storage_bits must be 8 or 16")
        self.storage_bits = int(storage_bits)
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.rank_slots = int(rank_slots)

        if active_counts is not None:
            ac = [min(max(int(x), 1), self.rank_slots) for x in active_counts]
            if len(ac) != self.num_kv_heads:
                raise ValueError("active_counts length must equal num_kv_heads")
            self.active_counts = tuple(ac)
        else:
            self.active_counts = tuple(self.rank_slots for _ in range(self.num_kv_heads))

        active_mask = torch.zeros((self.num_kv_heads, self.rank_slots), device=device, dtype=torch.bool)
        for h_i, cnt in enumerate(self.active_counts):
            active_mask[h_i, :cnt] = True
        self.register_buffer("active_slot_mask", active_mask, persistent=False)

        self.weight_k = nn.Parameter(
            torch.empty(self.num_kv_heads, self.rank_slots, self.head_dim, device=device, dtype=torch.float32)
        )
        self.weight_beta = nn.Parameter(
            torch.zeros(self.num_kv_heads, self.rank_slots, device=device, dtype=torch.float32)
        )
        self.weight_v = nn.Parameter(
            torch.empty(self.num_kv_heads, self.rank_slots, self.head_dim, device=device, dtype=torch.float32)
        )

        with torch.no_grad():
            if init_w_k is not None:
                wk_src = init_w_k.to(device=device, dtype=torch.float32)
                if self.storage_bits == 8:
                    wk_src, _ = quantize_dequantize_per_slot_int8(wk_src)
                self.weight_k.copy_(wk_src)
            else:
                nn.init.normal_(self.weight_k, mean=0.0, std=1.0 / math.sqrt(self.head_dim))

            if init_beta is not None:
                self.weight_beta.copy_(init_beta.to(device=device, dtype=torch.float32))

            if init_w_v is not None:
                wv_src = init_w_v.to(device=device, dtype=torch.float32)
                if self.storage_bits == 8:
                    wv_src, _ = quantize_dequantize_per_slot_int8(wv_src)
                self.weight_v.copy_(wv_src)
            else:
                nn.init.normal_(self.weight_v, mean=0.0, std=0.02)

            self.weight_beta.masked_fill_(~self.active_slot_mask, -1e9)

    def byte_footprint(self) -> int:
        tot_active = sum(self.active_counts)
        if self.storage_bits == 8:
            # Per active slot: K (head_dim * 1B + 2B fp16 scale) + V (head_dim * 1B + 2B fp16 scale) + beta (2B fp16)
            return tot_active * ((self.head_dim + 2) * 2 + 2)
        return tot_active * self.head_dim * 2 * 2 + tot_active * 4

    def forward_fused_attention(
        self,
        q_local: torch.Tensor,
        k_local: torch.Tensor,
        v_local: torch.Tensor,
        *,
        local_padding_mask: torch.Tensor | None = None,
        is_causal_local: bool = True,
        scale: float | None = None,
    ) -> torch.Tensor:
        orig_dtype = q_local.dtype
        bsz, _, s_q, _ = q_local.shape
        s_k = k_local.shape[2]
        eff_scale = float(scale if scale is not None else (1.0 / math.sqrt(float(self.head_dim))))

        qf = q_local.float().view(bsz, self.num_kv_heads, self.group_size, s_q, self.head_dim)
        kf = k_local.float()
        vf = v_local.float()

        scores_w = torch.einsum("bkgsd,krd->bkgsr", qf, self.weight_k) * eff_scale
        eff_beta = torch.where(self.active_slot_mask, self.weight_beta, torch.full_like(self.weight_beta, -1e9))
        scores_w = scores_w + eff_beta.view(1, self.num_kv_heads, 1, 1, self.rank_slots)
        lse_w = torch.logsumexp(scores_w, dim=-1, keepdim=True)
        probs_w = F.softmax(scores_w, dim=-1)
        out_w = torch.einsum("bkgsr,krd->bkgsd", probs_w, self.weight_v)

        scores_loc = torch.einsum("bkgsd,bktd->bkgst", qf, kf) * eff_scale
        valid_mask = torch.ones((bsz, 1, 1, s_q, s_k), device=q_local.device, dtype=torch.bool)
        if is_causal_local and s_q > 1:
            offset = s_k - s_q
            q_idx = torch.arange(s_q, device=q_local.device).unsqueeze(1) + offset
            k_idx = torch.arange(s_k, device=q_local.device).unsqueeze(0)
            valid_mask = valid_mask & (k_idx <= q_idx).view(1, 1, 1, s_q, s_k)
        if local_padding_mask is not None:
            valid_k = local_padding_mask.to(device=q_local.device, dtype=torch.bool).view(bsz, 1, 1, 1, s_k)
            valid_mask = valid_mask & valid_k

        has_any_loc = valid_mask.any(dim=-1, keepdim=True)
        scores_loc_masked = scores_loc.masked_fill(~valid_mask, -1e9)
        scores_loc_safe = torch.where(has_any_loc, scores_loc_masked, torch.zeros_like(scores_loc_masked))

        raw_lse_loc = torch.logsumexp(scores_loc_safe, dim=-1, keepdim=True)
        lse_loc = torch.where(has_any_loc, raw_lse_loc, torch.full_like(raw_lse_loc, -1e9))
        probs_loc = torch.where(has_any_loc, F.softmax(scores_loc_safe, dim=-1), torch.zeros_like(scores_loc_safe))
        out_loc = torch.einsum("bkgst,bktd->bkgsd", probs_loc, vf)

        m_max = torch.maximum(lse_w, lse_loc)
        alpha_w = torch.exp(lse_w - m_max)
        alpha_loc = torch.where(has_any_loc, torch.exp(lse_loc - m_max), torch.zeros_like(lse_loc))
        denom = (alpha_w + alpha_loc).clamp(min=1e-12)
        out_fused = (alpha_w * out_w + alpha_loc * out_loc) / denom

        return out_fused.reshape(bsz, self.num_q_heads, s_q, self.head_dim).to(dtype=orig_dtype)
