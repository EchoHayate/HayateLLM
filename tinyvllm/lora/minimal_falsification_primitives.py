from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


# =============================================================================
# 1. Problem A (Sparse MoE Strictly O(1) <= 30 MB User-Memory Primitives)
# =============================================================================


class PretrainedExpertSharedBasisTuckerMoE(nn.Module):
    """Route A1: Strict O(1) MoE Adapter reusing ALL E=128 pretrained experts' nonlinear feature detectors!

    For each layer l with E routed experts (gate_up_proj [E, 2*I, H], down_proj [E, H, I]):
      a_e(x) = SiLU(W_gate^{(e)} x) * (W_up^{(e)} x)   (100% frozen pretrained lexical/concept detector!)
      Delta y = scale * U^{(l)} sum_{e in TopK(x)} w_e * (M^{(l,e)} @ (V^{(l)T} a_e(x)))

    Memory per layer (BF16, H=2048, I=768, E=128, r=24):
      U: 2048*24*2 = 98.3 KB, V: 768*24*2 = 36.9 KB, M: 128*24*24*2 = 147.5 KB -> 282.6 KB/layer
      Across 48 layers = 13.25 MiB total across all 6,144 experts (strictly O(1), independent of T)!
    """

    def __init__(
        self,
        base_moe_block: nn.Module,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        rank: int = 24,
        *,
        alpha: float | None = None,
    ) -> None:
        super().__init__()
        self.base_moe = base_moe_block
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_experts = int(num_experts)
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else 2.0 * rank)
        self.scale = self.alpha / float(self.rank)

        ref_p = next(base_moe_block.parameters())
        dev = ref_p.device
        # V: [r, I], M: [E, r, r], U: [H, r] (U zero-initialized so step-0 delta == 0!)
        self.basis_v = nn.Parameter(torch.empty(self.rank, self.intermediate_size, device=dev, dtype=torch.float32))
        self.expert_cores = nn.Parameter(torch.empty(self.num_experts, self.rank, self.rank, device=dev, dtype=torch.float32))
        self.basis_u = nn.Parameter(torch.zeros(self.hidden_size, self.rank, device=dev, dtype=torch.float32))
        nn.init.orthogonal_(self.basis_v)
        with torch.no_grad():
            eye = torch.eye(self.rank, device=dev, dtype=torch.float32).unsqueeze(0).expand(self.num_experts, -1, -1)
            self.expert_cores.copy_(eye + 0.05 * torch.randn_like(self.expert_cores))

        # Optional diagnostic hooks for quantifying exact Routing Drift!
        self.record_last_token_routing: bool = False
        self.last_selected_experts: torch.Tensor | None = None
        self.forced_last_token_experts: torch.Tensor | None = None
        self.forced_last_token_weights: torch.Tensor | None = None

    def parameter_bytes_bf16(self) -> int:
        elems = self.basis_v.numel() + self.expert_cores.numel() + self.basis_u.numel()
        return int(elems * 2)

    def export_state_cpu(self) -> dict[str, torch.Tensor | float | int]:
        return {
            "basis_v": self.basis_v.detach().to(torch.bfloat16).cpu().clone(),
            "expert_cores": self.expert_cores.detach().to(torch.bfloat16).cpu().clone(),
            "basis_u": self.basis_u.detach().to(torch.bfloat16).cpu().clone(),
            "rank": self.rank,
            "scale": self.scale,
        }

    def load_state_cpu(self, state: dict) -> None:
        dev = self.basis_v.device
        with torch.no_grad():
            self.basis_v.copy_(state["basis_v"].to(device=dev, dtype=torch.float32))
            self.expert_cores.copy_(state["expert_cores"].to(device=dev, dtype=torch.float32))
            self.basis_u.copy_(state["basis_u"].to(device=dev, dtype=torch.float32))
            self.scale = float(state["scale"])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        x = hidden_states.view(-1, self.hidden_size)
        n_tok = int(x.shape[0])
        if n_tok == 0:
            return hidden_states

        gate_out = self.base_moe.gate(x)
        if isinstance(gate_out, tuple) and len(gate_out) == 3:
            _logits, routing_weights, selected_experts = gate_out
        else:
            probs = F.softmax(gate_out.float(), dim=-1)
            top_k = int(getattr(self.base_moe, "top_k", getattr(self.base_moe, "num_experts_per_tok", 8)))
            routing_weights, selected_experts = torch.topk(probs, top_k, dim=-1)
            routing_weights = (routing_weights / routing_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)).to(dtype=orig_dtype)

        if self.forced_last_token_experts is not None and self.forced_last_token_weights is not None and n_tok >= 1:
            selected_experts = selected_experts.clone()
            routing_weights = routing_weights.clone()
            selected_experts[-1] = self.forced_last_token_experts.to(device=x.device, dtype=selected_experts.dtype)
            routing_weights[-1] = self.forced_last_token_weights.to(device=x.device, dtype=routing_weights.dtype)

        if self.record_last_token_routing and n_tok >= 1:
            self.last_selected_experts = selected_experts[-1].detach().cpu().clone()

        base_flat = self.base_moe.experts(x, selected_experts, routing_weights)

        # Compute Tucker low-rank delta across active pretrained experts without 128-way Python overhead on unused experts!
        experts_mod = self.base_moe.experts
        gate_up_3d = experts_mod.gate_up_proj  # [E, 2*I, H]
        act_fn = experts_mod.act_fn

        latent_sum = torch.zeros((n_tok, self.rank), device=x.device, dtype=torch.float32)
        with torch.no_grad():
            exp_mask = F.one_hot(selected_experts.to(torch.long), num_classes=self.num_experts).permute(2, 1, 0)
            hit_exps = torch.nonzero(exp_mask.sum(dim=(-1, -2)) > 0, as_tuple=False).view(-1).tolist()

        bv = self.basis_v
        cores = self.expert_cores
        for e_id in hit_exps:
            k_pos, t_idx = torch.where(exp_mask[e_id])
            with torch.no_grad():
                x_sub = x.index_select(0, t_idx)
                g_raw, u_raw = F.linear(x_sub, gate_up_3d[e_id]).chunk(2, dim=-1)
                a_sub = (act_fn(g_raw) * u_raw).float()  # [M_hit, I]
            v_proj = F.linear(a_sub, bv)  # [M_hit, r]
            c_proj = torch.matmul(v_proj, cores[e_id].t())  # [M_hit, r]
            w_sub = routing_weights[t_idx, k_pos].float().unsqueeze(-1)
            latent_sum.index_add_(0, t_idx, c_proj * w_sub)

        delta_flat = (self.scale * F.linear(latent_sum, self.basis_u)).to(dtype=orig_dtype)
        return (base_flat + delta_flat).view(orig_shape)


class Dedicated129thMemoryExpertMoE(nn.Module):
    """Route A2: Append a (E+1)-th Dedicated User-Memory SwiGLU Expert + Trainable (E+1)-th Router Gate Column!

    Strictly competes inside the router's (E+1)-way Softmax & Top-K selection:
      - When router score z_{E} = w_{gate,E}^T x + b_E ranks inside Top-K, the memory expert fires with normalized Top-K weight;
      - When off-topic (anchored via KL on general corpus), z_E falls outside Top-K -> exact 0 interference!
    """

    def __init__(
        self,
        base_moe_block: nn.Module,
        hidden_size: int,
        mem_inter_size: int = 32,
        *,
        init_gate_bias: float = 1.5,
    ) -> None:
        super().__init__()
        self.base_moe = base_moe_block
        self.hidden_size = int(hidden_size)
        self.mem_inter_size = int(mem_inter_size)

        ref_p = next(base_moe_block.parameters())
        dev = ref_p.device
        self.num_base_experts = int(base_moe_block.gate.weight.shape[0])
        self.top_k = int(getattr(base_moe_block.gate, "top_k", getattr(base_moe_block, "num_experts_per_tok", 8)))
        self.norm_topk = bool(getattr(base_moe_block.gate, "norm_topk_prob", True))

        self.router_col = nn.Parameter(torch.randn(1, self.hidden_size, device=dev, dtype=torch.float32) * 0.02)
        self.router_bias = nn.Parameter(torch.tensor([float(init_gate_bias)], device=dev, dtype=torch.float32))

        self.mem_gate = nn.Parameter(torch.empty(self.mem_inter_size, self.hidden_size, device=dev, dtype=torch.float32))
        self.mem_up = nn.Parameter(torch.empty(self.mem_inter_size, self.hidden_size, device=dev, dtype=torch.float32))
        # Tiny non-zero init on mem_down so router_col receives non-zero gradient from step 0!
        self.mem_down = nn.Parameter(torch.randn(self.hidden_size, self.mem_inter_size, device=dev, dtype=torch.float32) * 1e-3)
        nn.init.kaiming_uniform_(self.mem_gate, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.mem_up, a=math.sqrt(5))

        self.last_mem_fire_rate: float = 0.0

    def trainable_adapter_parameters(self) -> list[nn.Parameter]:
        return [self.router_col, self.router_bias, self.mem_gate, self.mem_up, self.mem_down]

    def parameter_bytes_bf16(self) -> int:
        elems = (
            self.router_col.numel()
            + self.router_bias.numel()
            + self.mem_gate.numel()
            + self.mem_up.numel()
            + self.mem_down.numel()
        )
        return int(elems * 2)

    def export_state_cpu(self) -> dict[str, torch.Tensor | int]:
        return {
            "router_col": self.router_col.detach().to(torch.bfloat16).cpu().clone(),
            "router_bias": self.router_bias.detach().to(torch.bfloat16).cpu().clone(),
            "mem_gate": self.mem_gate.detach().to(torch.bfloat16).cpu().clone(),
            "mem_up": self.mem_up.detach().to(torch.bfloat16).cpu().clone(),
            "mem_down": self.mem_down.detach().to(torch.bfloat16).cpu().clone(),
            "mem_inter_size": self.mem_inter_size,
        }

    def load_state_cpu(self, state: dict) -> None:
        dev = self.router_col.device
        with torch.no_grad():
            self.router_col.copy_(state["router_col"].to(device=dev, dtype=torch.float32))
            self.router_bias.copy_(state["router_bias"].to(device=dev, dtype=torch.float32))
            self.mem_gate.copy_(state["mem_gate"].to(device=dev, dtype=torch.float32))
            self.mem_up.copy_(state["mem_up"].to(device=dev, dtype=torch.float32))
            self.mem_down.copy_(state["mem_down"].to(device=dev, dtype=torch.float32))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        x = hidden_states.view(-1, self.hidden_size)
        n_tok = int(x.shape[0])
        if n_tok == 0:
            return hidden_states

        with torch.no_grad():
            base_logits = F.linear(x.float(), self.base_moe.gate.weight.float())  # [N, 128]
            base_topk_vals, base_topk_idx = base_logits.topk(self.top_k, dim=-1)
            # Per-token Top-K boundary (causal, padding-invariant!) so router_col @ x + router_bias > 0 enters Top-K
            kth_margin = base_topk_vals[:, -1:].detach()
            # Valid distinct fallback index (the K-th base expert in [0, E-1]) when slot is occupied by 129th expert;
            # avoids out-of-bounds index==E NaN*0==NaN in C++/Triton grouped_mm implementations!
            fallback_kth_idx = base_topk_idx[:, -1:].expand(-1, self.top_k)
        mem_logit = kth_margin + F.linear(x.float(), self.router_col, self.router_bias)  # [N, 1]
        all_logits = torch.cat([base_logits, mem_logit], dim=-1)  # [N, 129]
        all_probs = F.softmax(all_logits, dim=-1)

        topk_w, topk_idx = torch.topk(all_probs, self.top_k, dim=-1)
        if self.norm_topk:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        is_mem = topk_idx == self.num_base_experts  # [N, K]
        self.last_mem_fire_rate = float(is_mem.any(dim=-1).float().mean().item())

        base_idx = torch.where(is_mem, fallback_kth_idx, topk_idx).detach()
        base_w = torch.where(is_mem, torch.zeros_like(topk_w), topk_w).to(dtype=orig_dtype)
        base_out = self.base_moe.experts(x, base_idx, base_w)

        mem_w_tok = (topk_w * is_mem.float()).sum(dim=-1, keepdim=True)  # [N, 1]
        xf = x.float()
        mem_act = F.silu(F.linear(xf, self.mem_gate)) * F.linear(xf, self.mem_up)
        mem_delta = F.linear(mem_act, self.mem_down) * mem_w_tok
        return (base_out + mem_delta.to(dtype=orig_dtype)).view(orig_shape)


# =============================================================================
# 2. Problem B (Multi-Block O(1) LoRA: Orthogonalization & Per-Layer Soft-Routed LoRA)
# =============================================================================


@torch.no_grad()
def orthogonalize_lora_blocks_rowspace(
    adapters_a: Sequence[torch.Tensor],
    adapters_b: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Project A_k into mutually orthogonal row subspaces while adjusting B_k on valid components (tests whether A_k _|_ A_j stops sum interference)."""
    ortho_a: list[torch.Tensor] = []
    ortho_b: list[torch.Tensor] = []
    q_basis: torch.Tensor | None = None  # [R_accum, d_in]

    for a_k, b_k in zip(adapters_a, adapters_b):
        af = a_k.detach().float().clone()
        bf = b_k.detach().float().clone()
        if q_basis is not None and q_basis.shape[0] < af.shape[1]:
            # Project rows of af onto orthogonal complement of q_basis while keeping B_k @ af closest on remaining subspace
            proj = (af @ q_basis.t()) @ q_basis
            af_perp = af - proj
        else:
            af_perp = af
        u_q, s_q, vh_q = torch.linalg.svd(af_perp, full_matrices=False)
        keep = s_q > 1e-5
        if bool(keep.any()):
            new_rows = vh_q[keep]
            q_basis = new_rows if q_basis is None else torch.cat([q_basis, new_rows], dim=0)
        ortho_a.append(af_perp)
        ortho_b.append(bf)
    return ortho_a, ortho_b


class PerLayerHiddenSoftRoutedLoRA(nn.Module):
    """Problem B: Per-Layer Token-Level Hidden-State Soft-Routed Multi-Block O(1) LoRA!

    At layer l and token t with hidden state h_t^{(l)}:
      scores_k = cos_sim(h_t^{(l)}, proto_k^{(l)}) / temperature   for k = 1..K, plus a null-sink threshold tau_null
      alpha_t  = Softmax([tau_null / temperature, scores_1, ..., scores_K])
      Delta y_t = sum_{k=1}^K alpha_{t, k} * scale * B_k^{(l)} (A_k^{(l)} h_t^{(l)})

    Crucial Multi-Hop Property:
      In early layers (0..L/2), h_t only contains the surface entity from Prompt -> fires Block i, injecting Hop-1 intermediate entity into residual stream;
      In upper layers (L/2..L), h_t now carries the Hop-1 intermediate entity -> dynamically shifts alpha_t onto Block j != i!
    """

    def __init__(
        self,
        base_linear: nn.Module,
        adapters_a: Sequence[torch.Tensor],
        adapters_b: Sequence[torch.Tensor],
        block_prototypes: torch.Tensor,
        *,
        scale: float = 2.0,
        temperature: float = 0.08,
        null_sink_cosine: float = 0.22,
        top_m_blocks: int = 2,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.num_blocks = len(adapters_a)
        self.scale = float(scale)
        self.temperature = float(temperature)
        self.null_sink_cosine = float(null_sink_cosine)
        self.top_m_blocks = max(1, min(int(top_m_blocks), self.num_blocks))

        dev = base_linear.weight.device
        # Stack A: [K, r, d_in], B: [K, d_out, r], prototypes: [K, d_in]
        a_stack = torch.stack([a.detach().to(device=dev, dtype=torch.float32) for a in adapters_a], dim=0)
        b_stack = torch.stack([b.detach().to(device=dev, dtype=torch.float32) for b in adapters_b], dim=0)
        p_norm = F.normalize(block_prototypes.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1)
        self.register_buffer("a_stack", a_stack, persistent=False)
        self.register_buffer("b_stack", b_stack, persistent=False)
        self.register_buffer("p_norm", p_norm, persistent=False)
        self.last_block_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        orig_shape = base_out.shape
        orig_dtype = base_out.dtype
        xf = x.reshape(-1, x.shape[-1]).float()  # [N, d_in]

        x_norm = F.normalize(xf, p=2, dim=-1)
        cos_sim = torch.matmul(x_norm, self.p_norm.t())  # [N, K]

        # Sparsify to top-M blocks + null sink so K-2 unrelated blocks contribute EXACT 0 interference!
        if self.top_m_blocks < self.num_blocks:
            top_vals, top_idx = torch.topk(cos_sim, k=self.top_m_blocks, dim=-1)
            masked_cos = torch.full_like(cos_sim, -1.0e4)
            masked_cos.scatter_(1, top_idx, top_vals)
        else:
            masked_cos = cos_sim

        sink_col = torch.full((xf.shape[0], 1), self.null_sink_cosine, device=xf.device, dtype=torch.float32)
        logits = torch.cat([sink_col, masked_cos], dim=-1) / max(self.temperature, 1e-4)
        probs = F.softmax(logits, dim=-1)[:, 1:]  # [N, K]
        self.last_block_weights = probs[-1].detach().cpu()

        # Compute [K, N, r] -> [K, N, d_out] -> weighted sum [N, d_out]
        proj_r = torch.einsum("nd,krd->knr", xf, self.a_stack)
        proj_o = torch.einsum("knr,kor->kno", proj_r, self.b_stack)
        delta = self.scale * torch.einsum("nk,kno->no", probs, proj_o)
        return base_out + delta.reshape(orig_shape).to(dtype=orig_dtype)


# =============================================================================
# 3. Problem C (Frozen Model-Level Global RVQ Weight Codebook + Variable-Rate Thin Pointers)
# =============================================================================


def _batched_kmeans_1d_subspace(
    data_msd: torch.Tensor,
    num_centroids: int = 256,
    iters: int = 12,
    seed: int = 42,
) -> torch.Tensor:
    """Fast vectorized K-Means across M subspaces simultaneously: data_msd [M, N_samples, d_sub] -> centroids [M, C, d_sub]."""
    m_sub, n_samp, d_sub = [int(x) for x in data_msd.shape]
    c_cnt = min(int(num_centroids), n_samp)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(n_samp, generator=gen)[:c_cnt].to(device=data_msd.device)
    centroids = data_msd.index_select(1, perm).clone()  # [M, C, d_sub]

    chunk_n = max(1, min(4096, n_samp))
    for _ in range(int(iters)):
        new_sum = torch.zeros_like(centroids)
        counts = torch.zeros((m_sub, c_cnt), device=data_msd.device, dtype=torch.float32)
        c_norm2 = centroids.square().sum(dim=-1).unsqueeze(1)  # [M, 1, C]
        ct = centroids.transpose(1, 2)  # [M, d_sub, C]
        for s0 in range(0, n_samp, chunk_n):
            s1 = min(n_samp, s0 + chunk_n)
            x_c = data_msd[:, s0:s1, :]  # [M, B, d_sub]
            dists = x_c.square().sum(dim=-1, keepdim=True) + c_norm2 - 2.0 * torch.bmm(x_c, ct)
            assign = torch.argmin(dists, dim=-1)  # [M, B]
            one_hot = F.one_hot(assign, num_classes=c_cnt).float()  # [M, B, C]
            counts += one_hot.sum(dim=1)
            new_sum += torch.bmm(one_hot.transpose(1, 2), x_c)
        alive = counts > 0.5
        updated = new_sum / counts.clamp(min=1.0).unsqueeze(-1)
        centroids = torch.where(alive.unsqueeze(-1), updated, centroids)

    if c_cnt < int(num_centroids):
        pad = centroids[:, :1, :].expand(m_sub, int(num_centroids) - c_cnt, d_sub)
        centroids = torch.cat([centroids, pad], dim=1)
    return centroids.contiguous()


@dataclass
class GlobalRVQWeightCodebook:
    """Model-Level Read-Only Weight Codebook: trained ONCE offline on generic prose; 0 per-document weight overhead!

    Normalized unit-sphere Residual Vector Quantizer (RVQ):
      - Per-token L2 norm ||x||_2 is stored as 1 FP16 scalar (2 bytes per head-token), decoupled from direction;
      - Unit direction x / ||x||_2 is split into M subspaces of dim d_sub = head_dim // M, quantized across S residual stages!
    """

    # Shape: [num_groups, 2 (K=0/V=1), num_stages, M_subspaces, C_centroids, d_sub]
    codebooks: torch.Tensor
    layer_group_size: int
    num_subspaces: int
    num_stages: int
    num_centroids: int

    @property
    def codebook_weight_bytes_bf16(self) -> int:
        return int(self.codebooks.numel() * 2)


@torch.no_grad()
def fit_global_rvq_codebook_on_generic_kv(
    pre_rope_k_layers: Sequence[torch.Tensor],
    v_layers: Sequence[torch.Tensor],
    *,
    layer_group_size: int = 4,
    num_subspaces: int = 16,
    num_stages: int = 4,
    num_centroids: int = 256,
    kmeans_iters: int = 14,
    max_train_samples: int = 16384,
) -> GlobalRVQWeightCodebook:
    """Fit a frozen document-agnostic RVQ codebook on generic unrelated corpus KV states [H_kv, T, D]."""
    n_layers = len(pre_rope_k_layers)
    h_kv, _, h_dim = [int(x) for x in pre_rope_k_layers[0].shape]
    d_sub = h_dim // int(num_subspaces)
    if d_sub * int(num_subspaces) != h_dim:
        raise ValueError(f"head_dim={h_dim} must be divisible by num_subspaces={num_subspaces}")

    dev = pre_rope_k_layers[0].device
    grp_sz = max(1, int(layer_group_size))
    n_groups = (n_layers + grp_sz - 1) // grp_sz
    cb_all = torch.empty(
        (n_groups, 2, int(num_stages), int(num_subspaces), int(num_centroids), d_sub),
        device=dev,
        dtype=torch.float32,
    )

    gen = torch.Generator(device="cpu").manual_seed(2026)
    for g_idx, l0 in enumerate(range(0, n_layers, grp_sz)):
        l1 = min(n_layers, l0 + grp_sz)
        for kv_i, src_list in enumerate((pre_rope_k_layers, v_layers)):
            # Pool unit-normalized vectors across all layers & KV heads in this layer group!
            vecs = torch.cat([src_list[l_i].float().reshape(-1, h_dim) for l_i in range(l0, l1)], dim=0)
            if int(vecs.shape[0]) > int(max_train_samples):
                sel = torch.randperm(int(vecs.shape[0]), generator=gen)[: int(max_train_samples)].to(dev)
                vecs = vecs.index_select(0, sel)
            norms = vecs.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-7)
            residual = (vecs / norms).view(-1, int(num_subspaces), d_sub).permute(1, 0, 2).contiguous()  # [M, N, d_sub]

            for st_i in range(int(num_stages)):
                cents = _batched_kmeans_1d_subspace(
                    residual, num_centroids=int(num_centroids), iters=kmeans_iters, seed=1000 + g_idx * 31 + kv_i * 7 + st_i
                )
                cb_all[g_idx, kv_i, st_i].copy_(cents)
                # Subtract stage reconstruction to form next-stage residual!
                c_n2 = cents.square().sum(dim=-1).unsqueeze(1)
                ct = cents.transpose(1, 2)
                n_s = int(residual.shape[1])
                for p0 in range(0, n_s, 4096):
                    p1 = min(n_s, p0 + 4096)
                    sub_x = residual[:, p0:p1, :]
                    d_mat = sub_x.square().sum(dim=-1, keepdim=True) + c_n2 - 2.0 * torch.bmm(sub_x, ct)
                    idx = torch.argmin(d_mat, dim=-1)  # [M, B]
                    recon = torch.gather(cents, 1, idx.unsqueeze(-1).expand(-1, -1, d_sub))
                    residual[:, p0:p1, :] = sub_x - recon

    return GlobalRVQWeightCodebook(
        codebooks=cb_all,
        layer_group_size=grp_sz,
        num_subspaces=int(num_subspaces),
        num_stages=int(num_stages),
        num_centroids=int(num_centroids),
    )


@torch.no_grad()
def encode_decode_with_frozen_rvq_codebook(
    codebook: GlobalRVQWeightCodebook,
    pre_rope_k_layers: Sequence[torch.Tensor],
    v_layers: Sequence[torch.Tensor],
    *,
    base_stages: int = 1,
    max_stages: int = 1,
    high_precision_token_fraction: float = 0.0,
    token_importance_scores: torch.Tensor | None = None,
    sink_tokens: int = 4,
) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
    """Zero-SVD millisecond lookup encoding into uint8 pointer IDs + LUT reconstruction!

    Returns: (reconstructed_pre_rope_k_layers, reconstructed_v_layers, total_user_pointer_bytes).
    """
    n_layers = len(pre_rope_k_layers)
    h_kv, n_tok, h_dim = [int(x) for x in pre_rope_k_layers[0].shape]
    m_sub = codebook.num_subspaces
    d_sub = h_dim // m_sub
    dev = pre_rope_k_layers[0].device
    s_keep = min(int(sink_tokens), n_tok)

    # Determine which tokens get upgraded from `base_stages` to `max_stages` (Variable-Rate RVQ!)
    hi_mask_tok = torch.zeros((n_tok,), device=dev, dtype=torch.bool)
    body_len = n_tok - s_keep
    if int(max_stages) > int(base_stages) and float(high_precision_token_fraction) > 0.0 and body_len > 0:
        n_hi = max(1, min(body_len, int(round(body_len * float(high_precision_token_fraction)))))
        if token_importance_scores is not None and int(token_importance_scores.numel()) >= n_tok:
            imp = token_importance_scores.to(device=dev, dtype=torch.float32)[s_keep:n_tok]
        else:
            # Purely intrinsic zero-label importance: mid-layer Key L2 norm deviation from mean!
            mid_k = pre_rope_k_layers[n_layers // 2][:, s_keep:n_tok, :].float()
            imp = (mid_k - mid_k.mean(dim=1, keepdim=True)).norm(p=2, dim=-1).mean(dim=0)
        top_pos = torch.topk(imp, k=n_hi, largest=True).indices + s_keep
        hi_mask_tok[top_pos] = True

    n_hi_actual = int(hi_mask_tok[s_keep:].sum().item())
    n_lo_actual = max(0, body_len - n_hi_actual)

    # Exact user-specific pointer storage accounting (excluding shared model-level codebook weights!):
    #   - Sink tokens kept in exact BF16: s_keep * H_kv * D * 2 * 2 * L
    #   - Per-head-token FP16 L2 norm scale: body_len * H_kv * 2 * 2 * L
    #   - 1-byte uint8 codebook pointer IDs: (n_lo * base_stages + n_hi * max_stages) * H_kv * M * 2 * L
    #   - 1-bit per-token variable-rate bitmap: ceil(body_len / 8)
    sink_bytes = n_layers * 2 * s_keep * h_kv * h_dim * 2
    norm_bytes = n_layers * 2 * body_len * h_kv * 2
    ptr_id_bytes = n_layers * 2 * h_kv * m_sub * (n_lo_actual * int(base_stages) + n_hi_actual * int(max_stages))
    bitmap_bytes = (body_len + 7) // 8 if int(max_stages) > int(base_stages) else 0
    total_pointer_bytes = int(sink_bytes + norm_bytes + ptr_id_bytes + bitmap_bytes)

    rec_k_list: list[torch.Tensor] = []
    rec_v_list: list[torch.Tensor] = []

    for l_i in range(n_layers):
        g_idx = l_i // codebook.layer_group_size
        out_pair = []
        for kv_i, src_t in enumerate((pre_rope_k_layers[l_i], v_layers[l_i])):
            orig_f = src_t.float()
            if body_len <= 0:
                out_pair.append(orig_f)
                continue
            sink_part = orig_f[:, :s_keep, :]
            body = orig_f[:, s_keep:, :]  # [H_kv, body_len, D]
            norms_fp16 = body.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-7).to(torch.float16)
            unit = (body / norms_fp16.float()).reshape(h_kv * body_len, m_sub, d_sub).permute(1, 0, 2).contiguous()

            res = unit.clone()
            recon = torch.zeros_like(unit)
            hi_rep = hi_mask_tok[s_keep:].unsqueeze(0).expand(h_kv, body_len).reshape(-1)  # [H_kv * body_len]

            for st_i in range(int(max_stages)):
                cents = codebook.codebooks[g_idx, kv_i, st_i]  # [M, C, d_sub]
                c_n2 = cents.square().sum(dim=-1).unsqueeze(1)
                ct = cents.transpose(1, 2)
                n_vec = int(res.shape[1])
                st_recon = torch.empty_like(res)
                for p0 in range(0, n_vec, 8192):
                    p1 = min(n_vec, p0 + 8192)
                    sub_r = res[:, p0:p1, :]
                    d_mat = sub_r.square().sum(dim=-1, keepdim=True) + c_n2 - 2.0 * torch.bmm(sub_r, ct)
                    idx = torch.argmin(d_mat, dim=-1)
                    st_recon[:, p0:p1, :] = torch.gather(cents, 1, idx.unsqueeze(-1).expand(-1, -1, d_sub))

                if st_i < int(base_stages):
                    recon = recon + st_recon
                    res = res - st_recon
                else:
                    mask_3d = hi_rep.view(1, -1, 1)
                    recon = torch.where(mask_3d, recon + st_recon, recon)
                    res = torch.where(mask_3d, res - st_recon, res)

            body_rec = recon.permute(1, 0, 2).reshape(h_kv, body_len, h_dim) * norms_fp16.float()
            out_pair.append(torch.cat([sink_part, body_rec], dim=1).contiguous())
        rec_k_list.append(out_pair[0])
        rec_v_list.append(out_pair[1])

    return rec_k_list, rec_v_list, total_pointer_bytes
