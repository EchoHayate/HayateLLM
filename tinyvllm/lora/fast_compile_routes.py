from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PiggybackTrajectory:
    short_prompt_ids: tuple[int, ...]
    response_ids: tuple[int, ...]
    topk_indices: torch.Tensor
    topk_logprobs: torch.Tensor


@torch.no_grad()
def compress_topk_teacher_logits(
    teacher_logits: torch.Tensor,
    top_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    if teacher_logits.ndim != 2:
        raise ValueError("teacher_logits must have shape [num_tokens, vocab_size]")
    k_eff = min(int(top_k), int(teacher_logits.shape[-1]))
    logp = F.log_softmax(teacher_logits.float(), dim=-1)
    vals, idx = torch.topk(logp, k=k_eff, dim=-1)
    return idx.to(dtype=torch.int32).cpu().contiguous(), vals.to(dtype=torch.float16).cpu().contiguous()


def sparse_topk_kl_loss(
    student_logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_logprobs: torch.Tensor,
) -> torch.Tensor:
    stu_logp = F.log_softmax(student_logits.float(), dim=-1)
    idx_dev = topk_indices.to(device=stu_logp.device, dtype=torch.long)
    tea_lp = topk_logprobs.to(device=stu_logp.device, dtype=torch.float32)

    stu_lp_k = stu_logp.gather(dim=-1, index=idx_dev)
    tea_p_k = tea_lp.exp()
    kl_head = (tea_p_k * (tea_lp - stu_lp_k)).sum(dim=-1)

    p_tail = (1.0 - tea_p_k.sum(dim=-1)).clamp(min=0.0)
    q_tail = (1.0 - stu_lp_k.exp().sum(dim=-1)).clamp(min=1e-7)
    kl_tail = torch.where(
        p_tail > 1e-6,
        p_tail * (torch.log(p_tail.clamp(min=1e-7)) - torch.log(q_tail)),
        torch.zeros_like(p_tail),
    )
    return (kl_head + kl_tail).clamp(min=0.0).mean()


class PiggybackTrafficBuffer:
    def __init__(self, promote_after_queries: int = 8, top_k: int = 64):
        if int(promote_after_queries) < 1:
            raise ValueError("promote_after_queries must be >= 1")
        self.promote_after_queries = int(promote_after_queries)
        self.top_k = int(top_k)
        self.entries: list[PiggybackTrajectory] = []
        self.is_promoted: bool = False

    def l0_hit_rate_at_query(self, one_based_query_idx: int) -> float:
        return 1.0 if (self.is_promoted and int(one_based_query_idx) > self.promote_after_queries) else 0.0

    def record_l1_served_trajectory(
        self,
        short_prompt_ids: list[int],
        response_ids: list[int],
        teacher_step_logits: torch.Tensor,
    ) -> bool:
        if self.is_promoted:
            return True
        idx_k, lp_k = compress_topk_teacher_logits(teacher_step_logits, top_k=self.top_k)
        self.entries.append(
            PiggybackTrajectory(
                short_prompt_ids=tuple(int(x) for x in short_prompt_ids),
                response_ids=tuple(int(x) for x in response_ids),
                topk_indices=idx_k,
                topk_logprobs=lp_k,
            )
        )
        if len(self.entries) >= self.promote_after_queries:
            self.is_promoted = True
        return self.is_promoted


@torch.no_grad()
def solve_reduced_rank_ridge_lora(
    x_fg: torch.Tensor,
    delta_y_fg: torch.Tensor,
    *,
    rank: int,
    alpha: float | None = None,
    ridge_lambda: float = 1e-2,
    x_bg: torch.Tensor | None = None,
    bg_weight: float = 1.0,
    damping: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if x_fg.ndim != 2 or delta_y_fg.ndim != 2 or x_fg.shape[0] != delta_y_fg.shape[0]:
        raise ValueError("x_fg and delta_y_fg must be 2D tensors with matching row count")
    r_target = int(rank)
    d_in = int(x_fg.shape[1])
    d_out = int(delta_y_fg.shape[1])
    eff_alpha = float(alpha if alpha is not None else 2.0 * r_target)
    scale = eff_alpha / float(r_target)

    dev = x_fg.device
    xf = x_fg.detach().to(dtype=torch.float32)
    yf = delta_y_fg.detach().to(dtype=torch.float32)

    if x_bg is not None and x_bg.numel() > 0 and float(bg_weight) > 0.0:
        xb = x_bg.detach().to(device=dev, dtype=torch.float32) * math.sqrt(float(bg_weight))
        yb = torch.zeros((xb.shape[0], d_out), device=dev, dtype=torch.float32)
        x_aug = torch.cat([xf, xb], dim=0)
        y_aug = torch.cat([yf, yb], dim=0)
    else:
        x_aug = xf
        y_aug = yf

    u_mat, s_vec, vh_mat = torch.linalg.svd(x_aug, full_matrices=False)
    reg_denom = torch.sqrt(s_vec.square() + float(max(ridge_lambda, 1e-8)))
    whitened_proj = ((s_vec / reg_denom).unsqueeze(-1)) * (u_mat.t() @ y_aug)

    p_mat, top_s, qh_mat = torch.linalg.svd(whitened_proj, full_matrices=False)
    r_used = min(r_target, int(top_s.shape[0]))

    p_r = p_mat[:, :r_used]
    s_r = top_s[:r_used].clamp(min=0.0)
    q_r = qh_mat[:r_used, :].t()
    sqrt_s = torch.sqrt(s_r)

    inv_scale_sqrt = 1.0 / math.sqrt(max(scale, 1e-8))
    a_used = inv_scale_sqrt * (sqrt_s.unsqueeze(-1) * (p_r.t() @ ((1.0 / reg_denom).unsqueeze(-1) * vh_mat)))
    b_used = (float(damping) * inv_scale_sqrt) * (q_r * sqrt_s.unsqueeze(0))

    if r_used < r_target:
        a_pad = torch.zeros((r_target, d_in), device=dev, dtype=torch.float32)
        b_pad = torch.zeros((d_out, r_target), device=dev, dtype=torch.float32)
        a_pad[:r_used] = a_used
        b_pad[:, :r_used] = b_used
        return a_pad.contiguous(), b_pad.contiguous()
    return a_used.contiguous(), b_used.contiguous()


@torch.no_grad()
def project_prefix_kv_spectral_lora(
    prefix_hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    rank: int,
    alpha: float | None = None,
    gain: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    h_f = prefix_hidden_states.detach().float()
    if h_f.ndim == 3:
        h_f = h_f.reshape(-1, h_f.shape[-1])
    d_model = int(h_f.shape[-1])
    r_target = int(rank)
    eff_alpha = float(alpha if alpha is not None else 2.0 * r_target)
    scale = eff_alpha / float(r_target)

    wq_f = w_q.detach().float()
    wk_f = w_k.detach().float()
    wv_f = w_v.detach().float()
    wo_f = w_o.detach().float()

    head_dim = wk_f.shape[0] // int(num_kv_heads)
    group_size = int(num_q_heads) // int(num_kv_heads)

    k_raw = (h_f @ wk_f.t()).view(-1, int(num_kv_heads), head_dim)
    v_raw = (h_f @ wv_f.t()).view(-1, int(num_kv_heads), head_dim)
    k_centered = F.normalize(k_raw - k_raw.mean(dim=0, keepdim=True), p=2, dim=-1)
    v_centered = v_raw - v_raw.mean(dim=0, keepdim=True)

    # Expand KV heads across GQA groups to [T_pref, num_q_heads * head_dim]
    k_exp = k_centered.repeat_interleave(group_size, dim=1).reshape(h_f.shape[0], int(num_q_heads) * head_dim)
    v_exp = v_centered.repeat_interleave(group_size, dim=1).reshape(h_f.shape[0], int(num_q_heads) * head_dim)

    # Form low-rank associative operator M = (V_exp^T K_exp) / (sqrt(d_h) * T_pref) via thin SVD
    norm_factor = float(gain) / (math.sqrt(float(head_dim)) * float(max(h_f.shape[0], 1)))
    u_k, s_k, vh_k = torch.linalg.svd(k_exp, full_matrices=False)
    assoc_core = norm_factor * ((v_exp.t() @ u_k) * s_k.unsqueeze(0))
    u_m, s_m, vh_m = torch.linalg.svd(assoc_core, full_matrices=False)

    r_used = min(r_target, int(s_m.shape[0]))
    sqrt_sm = torch.sqrt(s_m[:r_used].clamp(min=0.0))
    inv_scale_sqrt = 1.0 / math.sqrt(max(scale, 1e-8))

    # Map into residual space: delta_y = W_O @ assoc_core @ vh_k @ W_Q @ x
    left_o = wo_f @ (u_m[:, :r_used] * sqrt_sm.unsqueeze(0))
    right_q = (sqrt_sm.unsqueeze(-1) * (vh_m[:r_used, :] @ vh_k)) @ wq_f

    adapter_a = torch.zeros((r_target, d_model), device=h_f.device, dtype=torch.float32)
    adapter_b = torch.zeros((wo_f.shape[0], r_target), device=h_f.device, dtype=torch.float32)
    adapter_a[:r_used] = inv_scale_sqrt * right_q
    adapter_b[:, :r_used] = inv_scale_sqrt * left_o
    return adapter_a.contiguous(), adapter_b.contiguous()


class CrossLayerHyperLoRAProjector(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        d_in: int,
        d_out: int,
        num_layers: int,
        rank: int = 8,
        bottleneck_dim: int = 192,
        alpha: float | None = None,
    ):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.num_layers = int(num_layers)
        self.rank = int(rank)
        self.bottleneck_dim = int(bottleneck_dim)
        self.alpha = float(alpha if alpha is not None else 2.0 * rank)
        self.scale = self.alpha / float(self.rank)

        self.in_norm = nn.LayerNorm(self.hidden_size)
        self.k_proj = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.bottleneck_dim, bias=False)

        self.slot_queries = nn.Parameter(torch.randn(self.rank, self.bottleneck_dim) * 0.02)
        self.layer_emb = nn.Embedding(self.num_layers, self.bottleneck_dim)
        nn.init.normal_(self.layer_emb.weight, mean=0.0, std=0.02)

        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(self.bottleneck_dim),
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim),
            nn.SiLU(),
        )
        self.proj_a = nn.Linear(self.bottleneck_dim, self.d_in, bias=False)
        self.proj_b = nn.Linear(self.bottleneck_dim, self.d_out, bias=False)
        nn.init.normal_(self.proj_a.weight, mean=0.0, std=1.0 / math.sqrt(self.d_in))
        nn.init.zeros_(self.proj_b.weight)

    def forward(
        self,
        prefix_hidden_states: torch.Tensor,
        layer_idx: int,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze_batch = False
        if prefix_hidden_states.ndim == 2:
            prefix_hidden_states = prefix_hidden_states.unsqueeze(0)
            squeeze_batch = True
            if attention_mask is not None and attention_mask.ndim == 1:
                attention_mask = attention_mask.unsqueeze(0)

        h_norm = self.in_norm(prefix_hidden_states.float())
        bsz = h_norm.shape[0]
        k_tok = self.k_proj(h_norm)
        v_tok = self.v_proj(h_norm)

        l_vec = self.layer_emb(torch.tensor(int(layer_idx), device=h_norm.device, dtype=torch.long))
        q_slots = (self.slot_queries + l_vec.unsqueeze(0)).unsqueeze(0).expand(bsz, -1, -1)

        scores = torch.matmul(q_slots, k_tok.transpose(-1, -2)) / math.sqrt(float(self.bottleneck_dim))
        if attention_mask is not None:
            valid = attention_mask.to(device=scores.device, dtype=torch.bool).unsqueeze(1)
            scores = scores.masked_fill(~valid, -1e9)
        attn = torch.softmax(scores, dim=-1)
        pooled = self.slot_mlp(torch.matmul(attn, v_tok) + q_slots)

        a_raw = F.normalize(self.proj_a(pooled), p=2, dim=-1)
        b_raw = self.proj_b(pooled).transpose(-1, -2).contiguous()
        if squeeze_batch:
            return a_raw.squeeze(0), b_raw.squeeze(0)
        return a_raw, b_raw

    def apply_batched_lora(
        self,
        x: torch.Tensor,
        adapter_a: torch.Tensor,
        adapter_b: torch.Tensor,
    ) -> torch.Tensor:
        xf = x.float()
        mid = torch.matmul(xf, adapter_a.transpose(-1, -2))
        out = self.scale * torch.matmul(mid, adapter_b.transpose(-1, -2))
        return out.to(dtype=x.dtype)
