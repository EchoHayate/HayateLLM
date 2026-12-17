from __future__ import annotations

from typing import Sequence
import torch
import torch.nn.functional as F


def compute_token_overlap_ratio(
    student_token_ids: Sequence[int],
    teacher_top1_ids: Sequence[int],
) -> float:
    n = min(len(student_token_ids), len(teacher_top1_ids))
    if n <= 0:
        return 0.0
    matches = sum(1 for a, b in zip(student_token_ids[:n], teacher_top1_ids[:n]) if int(a) == int(b))
    return float(matches) / float(n)


@torch.no_grad()
def compute_pivotal_token_weights(
    student_token_ids: Sequence[int],
    teacher_logits: torch.Tensor,
    *,
    nll_threshold: float = 2.0,
    pivot_boost: float = 2.5,
    post_pivot_window: int = 4,
    far_post_decay: float = 0.40,
) -> tuple[torch.Tensor, int]:
    """Identify the first pivotal mistake on a student rollout (PivotOPD, arXiv:2609.40285).

    Boosts gradient weight around the pivotal mistake [pivot .. pivot + window] where the
    teacher directly corrects the student's error, while decaying corrupted far-post-pivot tokens.
    """
    seq_len = min(len(student_token_ids), int(teacher_logits.shape[0]))
    dev = teacher_logits.device
    if seq_len <= 0:
        return torch.empty((0,), device=dev, dtype=torch.float32), -1

    logp_tea = F.log_softmax(teacher_logits[:seq_len].float(), dim=-1)
    top1_tea = torch.argmax(logp_tea, dim=-1)
    stu_t = torch.tensor([int(x) for x in student_token_ids[:seq_len]], device=dev, dtype=torch.long)
    stu_nll = -logp_tea.gather(dim=-1, index=stu_t.unsqueeze(-1)).squeeze(-1)

    disagree = (stu_t != top1_tea) & (stu_nll >= float(nll_threshold))
    disagree_indices = torch.nonzero(disagree, as_tuple=False).view(-1)

    weights = torch.ones((seq_len,), device=dev, dtype=torch.float32)
    if disagree_indices.numel() == 0:
        return weights, -1

    pivot_idx = int(disagree_indices[0].item())
    win_end = min(seq_len, pivot_idx + 1 + int(max(post_pivot_window, 0)))
    weights[pivot_idx:win_end] = float(pivot_boost)
    if win_end < seq_len:
        weights[win_end:] = float(far_post_decay)
    return weights, pivot_idx


def semi_opd_weighted_kl_loss(
    student_logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_logprobs: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
    reverse_kl_ratio: float = 0.5,
) -> torch.Tensor:
    """Compute token-weighted hybrid Forward + Reverse KL over sparse top-K teacher support.

    Reverse KL (KL(p_stu || p_tea)) corresponds to the exact RL objective of On-Policy Distillation
    (arXiv:2609.35505, arXiv:2610.11291), encouraging mode-seeking precision on teacher-approved tokens.
    """
    stu_logp = F.log_softmax(student_logits.float(), dim=-1)
    idx_dev = topk_indices.to(device=stu_logp.device, dtype=torch.long)
    tea_lp = topk_logprobs.to(device=stu_logp.device, dtype=torch.float32)

    stu_lp_k = stu_logp.gather(dim=-1, index=idx_dev)
    tea_p_k = tea_lp.exp()
    stu_p_k = stu_lp_k.exp()

    # Forward KL: sum p_tea * (log p_tea - log p_stu) + tail
    p_tail_t = (1.0 - tea_p_k.sum(dim=-1)).clamp(min=0.0)
    p_tail_s = (1.0 - stu_p_k.sum(dim=-1)).clamp(min=1e-7)

    fkl_head = (tea_p_k * (tea_lp - stu_lp_k)).sum(dim=-1)
    fkl_tail = torch.where(
        p_tail_t > 1e-6,
        p_tail_t * (torch.log(p_tail_t.clamp(min=1e-7)) - torch.log(p_tail_s)),
        torch.zeros_like(p_tail_t),
    )
    fkl = (fkl_head + fkl_tail).clamp(min=0.0)

    # Reverse KL: sum p_stu * (log p_stu - log p_tea) + tail (penalizes student mass outside teacher top-K!)
    rkl_head = (stu_p_k * (stu_lp_k - tea_lp)).sum(dim=-1)
    safe_tail_t = p_tail_t.clamp(min=1e-6)
    rkl_tail = p_tail_s * (torch.log(p_tail_s) - torch.log(safe_tail_t))
    rkl = (rkl_head + rkl_tail).clamp(min=0.0)

    r_w = float(min(max(reverse_kl_ratio, 0.0), 1.0))
    per_tok = (1.0 - r_w) * fkl + r_w * rkl

    if token_weights is not None:
        w = token_weights.to(device=per_tok.device, dtype=torch.float32)[: per_tok.shape[0]]
        return (per_tok * w).sum() / w.sum().clamp(min=1e-6)
    return per_tok.mean()
