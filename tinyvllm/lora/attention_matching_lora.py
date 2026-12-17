from __future__ import annotations

import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def solve_nnls_fista(
    gram_matrix: torch.Tensor,
    rhs_vec: torch.Tensor,
    *,
    num_iters: int = 50,
    min_val: float = 1e-4,
) -> torch.Tensor:
    t_dim = int(gram_matrix.shape[0])
    if t_dim == 0:
        return torch.empty((0,), device=gram_matrix.device, dtype=torch.float32)

    # Tight spectral norm estimate via 5 power iterations
    v = torch.ones((t_dim, 1), device=gram_matrix.device, dtype=torch.float32)
    v = v / torch.norm(v).clamp(min=1e-8)
    for _ in range(5):
        gv = gram_matrix @ v
        nrm = torch.norm(gv)
        if float(nrm.item()) > 1e-12:
            v = gv / nrm
    lip = float((v.t() @ gram_matrix @ v).item())
    inv_lip = 1.0 / max(lip, 1e-6)

    w = torch.full((t_dim,), 1.0, device=gram_matrix.device, dtype=torch.float32)
    y = w.clone()
    tau = 1.0
    for _ in range(int(num_iters)):
        grad = (gram_matrix @ y) - rhs_vec
        w_next = (y - inv_lip * grad).clamp(min=float(min_val))
        tau_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * tau * tau))
        y = w_next + ((tau - 1.0) / tau_next) * (w_next - w)
        w = w_next
        tau = tau_next
    return w


@torch.no_grad()
def compact_kv_head_attention_matching(
    k_orig: torch.Tensor,
    v_orig: torch.Tensor,
    q_ref: torch.Tensor,
    *,
    budget_t: int,
    key_selection: str = "omp_fast",
    omp_Batch_k: int | None = None,
    ridge_w: float = 1e-5,
    ridge_v: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    if k_orig.ndim != 2 or v_orig.ndim != 2 or q_ref.ndim != 2:
        raise ValueError("k_orig, v_orig, and q_ref must all be 2D [seq, head_dim] tensors")
    total_len, head_dim = int(k_orig.shape[0]), int(k_orig.shape[1])
    t_keep = min(max(int(budget_t), 1), total_len)

    kf = k_orig.detach().float()
    vf = v_orig.detach().float()
    qf = q_ref.detach().float()
    dev = kf.device

    if t_keep == total_len:
        zero_b = torch.zeros((total_len,), device=dev, dtype=torch.float32)
        return kf.clone(), zero_b, vf.clone(), list(range(total_len))

    scale = 1.0 / math.sqrt(float(head_dim))
    scores_orig = (qf @ kf.t()) * scale  # [n_q, T]
    log_mass = torch.logsumexp(scores_orig, dim=-1, keepdim=True)  # [n_q, 1]
    # Row-normalized mass feature matrix in (0, 1], completely free of exp overflow!
    phi_norm = torch.exp(scores_orig - log_mass)  # [n_q, T], target vector = ones(n_q)
    target_ones = torch.ones((qf.shape[0],), device=dev, dtype=torch.float32)

    if key_selection == "rms":
        rms_scores = torch.sqrt((phi_norm.square()).mean(dim=0))
        top_idx = torch.topk(rms_scores, k=t_keep, largest=True).indices.tolist()
        sel_indices = sorted(int(i) for i in top_idx)
    elif key_selection == "omp_fast":
        step_k = int(omp_Batch_k) if omp_Batch_k is not None else max(1, t_keep // 16)
        chosen: list[int] = []
        chosen_mask = torch.zeros((total_len,), device=dev, dtype=torch.bool)
        residual = target_ones.clone()

        while len(chosen) < t_keep:
            need = min(step_k, t_keep - len(chosen))
            corr = phi_norm.t() @ residual  # [T]
            corr = corr.masked_fill(chosen_mask, float("-inf"))
            new_idx = torch.topk(corr, k=need, largest=True).indices.tolist()
            for idx_val in new_idx:
                chosen.append(int(idx_val))
                chosen_mask[int(idx_val)] = True

            phi_sub = phi_norm[:, chosen]
            gram_sub = (phi_sub.t() @ phi_sub) + float(ridge_w) * torch.eye(len(chosen), device=dev, dtype=torch.float32)
            rhs_sub = phi_sub.t() @ target_ones
            w_cur = solve_nnls_fista(gram_sub, rhs_sub, num_iters=35, min_val=1e-4)
            residual = target_ones - (phi_sub @ w_cur)

        sel_indices = sorted(chosen)
    else:
        raise ValueError(f"Unsupported key_selection: {key_selection}")

    c_k = kf[sel_indices].contiguous()
    phi_sel = phi_norm[:, sel_indices]  # [n_q, t_keep]
    gram_w = (phi_sel.t() @ phi_sel) + float(ridge_w) * torch.eye(t_keep, device=dev, dtype=torch.float32)
    rhs_w = phi_sel.t() @ target_ones
    w_star = solve_nnls_fista(gram_w, rhs_w, num_iters=60, min_val=1e-4)
    beta = torch.log(w_star.clamp(min=1e-4)).contiguous()

    # Closed-form Ordinary/Ridge Least Squares for compacted values C_v (Eq. 3-4 of arXiv:2602.16284)
    y_target = phi_norm @ vf  # [n_q, head_dim]
    x_design = F.softmax((qf @ c_k.t()) * scale + beta.unsqueeze(0), dim=-1)  # [n_q, t_keep]
    gram_v = (x_design.t() @ x_design) + float(ridge_v) * torch.eye(t_keep, device=dev, dtype=torch.float32)
    rhs_v = x_design.t() @ y_target
    c_v = torch.linalg.solve(gram_v, rhs_v).contiguous()

    return c_k, beta, c_v, sel_indices


def build_repeat_prefill_sequence(
    *,
    sink_ids: list[int],
    context_ids: list[int],
    repeat_bridge_ids: list[int],
) -> tuple[list[int], dict[str, int]]:
    s_end = len(sink_ids)
    c_start = s_end
    c_end = c_start + len(context_ids)
    r_start = c_end + len(repeat_bridge_ids)
    r_end = r_start + len(context_ids)
    seq = list(sink_ids) + list(context_ids) + list(repeat_bridge_ids) + list(context_ids)
    spans = {
        "sink_end": s_end,
        "ctx_start": c_start,
        "ctx_end": c_end,
        "rep_start": r_start,
        "rep_end": r_end,
        "logical_prefix_len": c_end,
    }
    return seq, spans


def build_am_4d_causal_bias_mask(
    *,
    beta_per_kv_head: torch.Tensor,
    num_sink_tokens: int,
    num_q_heads: int,
    query_padding_mask: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    if beta_per_kv_head.ndim != 2:
        raise ValueError("beta_per_kv_head must have shape [num_kv_heads, compact_t]")
    dev = beta_per_kv_head.device
    num_kv_heads, compact_t = int(beta_per_kv_head.shape[0]), int(beta_per_kv_head.shape[1])
    group_size = int(num_q_heads) // num_kv_heads
    bsz, q_len = int(query_padding_mask.shape[0]), int(query_padding_mask.shape[1])

    prefix_phys_len = int(num_sink_tokens) + compact_t
    total_kv_len = prefix_phys_len + q_len
    neg_inf = -1e9 if dtype == torch.float32 else -3.0e4

    mask4d = torch.zeros((bsz, int(num_q_heads), q_len, total_kv_len), device=dev, dtype=dtype)

    if compact_t > 0:
        beta_q = beta_per_kv_head.to(dtype=dtype).repeat_interleave(group_size, dim=0)  # [num_q_heads, compact_t]
        mask4d[:, :, :, int(num_sink_tokens) : prefix_phys_len] = beta_q.unsqueeze(0).unsqueeze(2)

    if q_len > 1:
        causal_future = torch.triu(
            torch.ones((q_len, q_len), device=dev, dtype=torch.bool),
            diagonal=1,
        )
        mask4d[:, :, :, prefix_phys_len:] = mask4d[:, :, :, prefix_phys_len:].masked_fill(
            causal_future.unsqueeze(0).unsqueeze(0),
            neg_inf,
        )

    invalid_q = ~(query_padding_mask.to(device=dev, dtype=torch.bool))  # [bsz, q_len]
    if bool(invalid_q.any()):
        mask4d[:, :, :, prefix_phys_len:] = mask4d[:, :, :, prefix_phys_len:].masked_fill(
            invalid_q.unsqueeze(1).unsqueeze(2),
            neg_inf,
        )

    return mask4d
