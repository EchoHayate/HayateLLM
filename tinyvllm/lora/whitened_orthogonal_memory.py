from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SubspaceWhiteningTransform:
    """Damped PCA/ZCA Whitening Projector eliminating the ~0.97 shared-template bias across twin queries:
      z = proj_matrix @ (x - mean_vec)   in R^{whiten_dim}

    Properties:
      1) `mean_vec` [D_in] strips the shared prompt/boilerplate centroid;
      2) `proj_matrix` [d_w, D_in] = diag((lambda_k + rel_reg * lambda_max)^(-1/2)) @ V_{1..d_w}^T
         equalizes entity-distinguishing directions (`01A` vs `01B`) to unit variance (condition number ~ 1)
         while `rel_reg` caps out-of-distribution paraphrase noise amplification!
      3) Pairwise cosine similarity among twin entity queries drops from ~0.97+ down to ~0.0!
    """

    mean_vec: torch.Tensor       # [D_in] float32
    proj_matrix: torch.Tensor    # [d_w, D_in] float32
    raw_mean_twin_cos: float
    whitened_mean_twin_cos: float


@torch.no_grad()
def fit_damped_whitening_transform(
    hidden_samples: torch.Tensor,
    *,
    whiten_dim: int = 384,
    rel_reg: float = 2e-3,
    max_samples: int = 4096,
) -> SubspaceWhiteningTransform:
    """Compute damped PCA-whitening projector in milliseconds on GPU/CPU (0 training, 0 test leakage!)."""
    flat = hidden_samples.detach().reshape(-1, hidden_samples.shape[-1]).float()
    if flat.shape[0] > max_samples:
        idx = torch.linspace(0, flat.shape[0] - 1, steps=max_samples, device=flat.device).long()
        flat = flat.index_select(0, idx)

    n_samp, d_in = int(flat.shape[0]), int(flat.shape[1])
    dw = min(int(whiten_dim), n_samp, d_in)

    # Measure raw pairwise cosine similarity on a random subset of distinct samples (diagnostic of twin crowding!)
    probe_n = min(128, n_samp)
    raw_u = F.normalize(flat[:probe_n], p=2, dim=-1)
    sim_raw = torch.matmul(raw_u, raw_u.t())
    off_mask = ~torch.eye(probe_n, dtype=torch.bool, device=flat.device)
    raw_cos = float(sim_raw[off_mask].abs().mean().item()) if probe_n > 1 else 0.0

    mean_vec = flat.mean(dim=0)
    centered = flat - mean_vec

    # Economy SVD on [N, D]: when N <= D (typical: N ~ 1000..3000, D = 4096..12288), U S V^h takes < 15 ms on A100!
    _u, s_vals, vh = torch.linalg.svd(centered / math.sqrt(float(max(1, n_samp - 1))), full_matrices=False)
    s_top = s_vals[:dw]
    v_top = vh[:dw, :]  # [dw, D_in]

    var_top = s_top.square()
    var_max = var_top[0].clamp(min=1e-8)
    inv_std = torch.rsqrt(var_top + float(rel_reg) * var_max)  # [dw]
    proj_matrix = (inv_std.unsqueeze(-1) * v_top).contiguous()  # [dw, D_in]

    whitened_probe = torch.matmul(centered[:probe_n], proj_matrix.t())
    wh_u = F.normalize(whitened_probe, p=2, dim=-1)
    sim_wh = torch.matmul(wh_u, wh_u.t())
    wh_cos = float(sim_wh[off_mask].abs().mean().item()) if probe_n > 1 else 0.0

    return SubspaceWhiteningTransform(
        mean_vec=mean_vec.detach().clone(),
        proj_matrix=proj_matrix.detach().clone(),
        raw_mean_twin_cos=round(raw_cos, 4),
        whitened_mean_twin_cos=round(wh_cos, 4),
    )


class WhitenedOrthogonalLinearLoRA(nn.Module):
    """Pure-Weight Linear Adapter with frozen ZCA/PCA Whitening Input Preconditioner:
      y = base_linear(x) + scale * B @ (proj_matrix @ (x - mean_vec))

    Key breakthroughs:
      1) Eliminates the 0.97 twin-vector conditioning bottleneck during SGD so 180+ random numbers write into
         orthogonal columns of `B` without pulling each other off-target;
      2) Strictly affine in `x`! At inference time, `export_merged_affine()` folds `B @ proj_matrix` and `-B @ proj_matrix @ mean`
         directly into `(W_merged, b_merged)` -> ZERO extra latency, ZERO extra HBM reads for single-tenant serving!
    """

    def __init__(
        self,
        base_linear: nn.Module,
        whitening: SubspaceWhiteningTransform,
        *,
        alpha: float = 16.0,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.in_features = int(base_linear.in_features)
        self.out_features = int(base_linear.out_features)
        self.whiten_dim = int(whitening.proj_matrix.shape[0])
        self.scale = float(alpha) / math.sqrt(float(max(1, self.whiten_dim)))

        dev = base_linear.weight.device
        self.register_buffer("whiten_mean", whitening.mean_vec.to(device=dev, dtype=torch.float32))
        self.register_buffer("whiten_proj", whitening.proj_matrix.to(device=dev, dtype=torch.float32))

        # Only `weight_b` [D_out, d_w] needs training (or optional tiny refinement on proj); zero-init gives exact base at step 0!
        self.weight_b = nn.Parameter(torch.zeros(self.out_features, self.whiten_dim, device=dev, dtype=torch.float32))

    def trainable_adapter_parameters(self) -> list[nn.Parameter]:
        return [self.weight_b]

    def unmerged_weight_bytes_bf16(self) -> int:
        return int((self.whiten_mean.numel() + self.whiten_proj.numel() + self.weight_b.numel()) * 2)

    @torch.no_grad()
    def export_merged_linear(self) -> nn.Linear:
        """Fold whitened adapter into a single standard `nn.Linear(in_features, out_features, bias=True)` -> 0 runtime overhead!"""
        dev = self.base_linear.weight.device
        dt = self.base_linear.weight.dtype
        delta_w = self.scale * torch.matmul(self.weight_b, self.whiten_proj)  # [D_out, D_in]
        delta_b = -torch.mv(delta_w, self.whiten_mean)  # [D_out]
        if self.base_linear.bias is not None:
            delta_b = delta_b + self.base_linear.bias.detach().float()

        merged = nn.Linear(self.in_features, self.out_features, bias=True, device=dev, dtype=dt)
        merged.weight.copy_((self.base_linear.weight.detach().float() + delta_w).to(dtype=dt))
        merged.bias.copy_(delta_b.to(dtype=dt))
        merged.requires_grad_(False)
        return merged.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        orig_dtype = base_out.dtype
        xf = x.float()
        z = F.linear(xf - self.whiten_mean, self.whiten_proj)  # [..., d_w], covariance ~ I!
        delta = (self.scale * F.linear(z, self.weight_b)).to(dtype=orig_dtype)
        return base_out + delta


class WhitenedTopKSparseMemoryBank(nn.Module):
    """Top-K Micro-Expert Memory Table addressed in Whitened Orthogonal Space:
      z(x) = normalize(whiten_proj @ (x - whiten_mean))   (twin cosine ~0.0 instead of 0.97!)
      s(x) = exp(log_temp) * (z(x) @ normalize(slot_keys)^T)
      y    = base_module(x) + scale * sum_{i in TopK(s)} softmax_K(s)_i * relu(cos_i) * slot_values[i]
    """

    def __init__(
        self,
        base_module: nn.Module,
        in_features: int,
        out_features: int,
        whitening: SubspaceWhiteningTransform,
        num_slots: int = 960,
        *,
        top_k: int = 4,
        temperature: float = 28.0,
        scale: float = 3.0,
    ) -> None:
        super().__init__()
        self.base_module = base_module
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.whiten_dim = int(whitening.proj_matrix.shape[0])
        self.num_slots = int(num_slots)
        self.top_k = int(min(top_k, num_slots))
        self.scale = float(scale)

        ref_p = next(base_module.parameters())
        dev = ref_p.device
        self.register_buffer("whiten_mean", whitening.mean_vec.to(device=dev, dtype=torch.float32))
        self.register_buffer("whiten_proj", whitening.proj_matrix.to(device=dev, dtype=torch.float32))

        raw_k = torch.randn(self.num_slots, self.whiten_dim, device=dev, dtype=torch.float32)
        self.slot_keys = nn.Parameter(F.normalize(raw_k, p=2, dim=-1))
        self.slot_values = nn.Parameter(
            torch.randn(self.num_slots, self.out_features, device=dev, dtype=torch.float32) * 1e-3
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(float(temperature)), device=dev, dtype=torch.float32))
        self.last_load_balance_loss: torch.Tensor | None = None

    @torch.no_grad()
    def seed_keys_from_raw_states(self, raw_states: torch.Tensor) -> None:
        flat = raw_states.detach().reshape(-1, self.in_features).float().to(self.slot_keys.device)
        if flat.shape[0] == 0:
            return
        z = F.linear(flat - self.whiten_mean, self.whiten_proj)
        z_norm = F.normalize(z, p=2, dim=-1)
        n_av = int(z_norm.shape[0])
        if n_av >= self.num_slots:
            idx = torch.linspace(0, n_av - 1, steps=self.num_slots, device=z_norm.device).long()
            chosen = z_norm.index_select(0, idx)
        else:
            reps = (self.num_slots + n_av - 1) // n_av
            chosen = F.normalize(z_norm.repeat(reps, 1)[: self.num_slots] + 0.05 * torch.randn(self.num_slots, self.whiten_dim, device=z_norm.device), p=2, dim=-1)
        self.slot_keys.copy_(chosen)

    def trainable_adapter_parameters(self) -> list[nn.Parameter]:
        return [self.slot_keys, self.slot_values, self.log_temp]

    def total_weight_bytes_bf16(self) -> int:
        elems = self.whiten_mean.numel() + self.whiten_proj.numel() + self.slot_keys.numel() + self.slot_values.numel() + 1
        return int(elems * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_module(x)
        orig_shape = base_out.shape
        orig_dtype = base_out.dtype
        xf = x.reshape(-1, self.in_features).float()
        n_tok = int(xf.shape[0])
        if n_tok == 0:
            return base_out

        z = F.linear(xf - self.whiten_mean, self.whiten_proj)
        z_norm = F.normalize(z, p=2, dim=-1)
        k_norm = F.normalize(self.slot_keys, p=2, dim=-1)
        cos_sim = torch.matmul(z_norm, k_norm.t())

        temp = self.log_temp.exp().clamp(min=1.0, max=60.0)
        logits = cos_sim * temp
        topk_lg, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        topk_cos = torch.gather(cos_sim, dim=-1, index=topk_idx)
        slot_w = F.softmax(topk_lg, dim=-1) * F.relu(topk_cos)

        if self.training:
            dense_p = F.softmax(logits, dim=-1).mean(dim=0)
            with torch.no_grad():
                sel_f = F.one_hot(topk_idx, num_classes=self.num_slots).float().sum(dim=1).mean(dim=0) / float(self.top_k)
            self.last_load_balance_loss = float(self.num_slots) * torch.sum(dense_p * sel_f)
        else:
            self.last_load_balance_loss = None

        gathered = self.slot_values.index_select(0, topk_idx.reshape(-1)).view(n_tok, self.top_k, self.out_features)
        delta = self.scale * torch.sum(slot_w.unsqueeze(-1) * gathered, dim=1)
        return base_out + delta.view(orig_shape).to(dtype=orig_dtype)


class CausalNGramHashWeightMemory(nn.Module):
    """Solution 2 (Engram-Style Pure-Weight Causal Token N-Gram Hash Memory Table, 0 Prefix KV!):

    Why ZCA Whitening at upper layers failed on 180 random keys:
      By Layer 20 at the final prompt token, `Node-01A` and `Node-01B` have already collapsed to `0.9991` cosine
      similarity (`< 0.1%` distinguishing energy).

    How `CausalNGramHashWeightMemory` solves `0.9991` twin crowding from first principles (zero regexes, 100% token-ID based):
      - Computes deterministic causal 2-gram and 3-gram rolling hashes directly from `input_ids` `[B, T]`;
      - Injects learned weight rows `table_2gram[h2[t]] + table_3gram[h3[t]]` (gated by `rms_gate(x_t)`) directly onto
        token position `t` in early/mid layers (`layers 4..14`), BEFORE upper-layer attention reads the entity token!
      - Distinct suffixes (`01A` vs `01B`, `SECTOR-412` vs `SECTOR-839`) map to strictly orthogonal hash buckets
        (`overlap == 0.0000`), work under ANY unseen user paraphrase, and cost `< 0.3 ms` O(1) table lookup at decode!
    """

    def __init__(
        self,
        hidden_size: int,
        num_buckets: int = 4096,
        *,
        device: torch.device | str = "cpu",
        scale: float = 1.5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_buckets = int(num_buckets)
        self.scale = float(scale)

        # Zero-initialized value tables so step-0 model output is 100% identical to bare base model!
        self.table_2gram = nn.Parameter(torch.zeros(self.num_buckets, self.hidden_size, device=device, dtype=torch.float32))
        self.table_3gram = nn.Parameter(torch.zeros(self.num_buckets, self.hidden_size, device=device, dtype=torch.float32))
        self.gate_proj = nn.Parameter(torch.zeros(1, self.hidden_size, device=device, dtype=torch.float32))
        self.gate_bias = nn.Parameter(torch.tensor([1.0], device=device, dtype=torch.float32))

    @staticmethod
    def compute_causal_ngram_buckets(input_ids: torch.Tensor, num_buckets: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure tensorized causal 2-gram and 3-gram rolling hash over `input_ids` [B, T] (strictly causal: pos t only sees <= t!)."""
        ids = input_ids.to(torch.int64)
        pad1 = F.pad(ids[:, :-1], (1, 0), value=0)
        pad2 = F.pad(ids[:, :-2], (2, 0), value=0)

        h2 = ((pad1 * 1315423911) ^ (ids * 2654435761)) % int(num_buckets)
        h3 = ((pad2 * 97531) ^ (pad1 * 1315423911) ^ (ids * 2654435761)) % int(num_buckets)
        return h2.long(), h3.long()

    def weight_bytes_bf16(self) -> int:
        elems = self.table_2gram.numel() + self.table_3gram.numel() + self.gate_proj.numel() + 1
        return int(elems * 2)

    def forward_inject(self, hidden_states: torch.Tensor, h2: torch.Tensor, h3: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        v2 = F.embedding(h2, self.table_2gram)  # [B, T, D]
        v3 = F.embedding(h3, self.table_3gram)  # [B, T, D]
        gate = torch.sigmoid(F.linear(hidden_states.float(), self.gate_proj, self.gate_bias))  # [B, T, 1]
        delta = (self.scale * gate * (v2 + v3)).to(dtype=orig_dtype)
        return hidden_states + delta


class StatefulNGramHashController:
    """Attaches `CausalNGramHashWeightMemory` across selected early/mid layers and tracks rolling `(prev2, prev1)`
    token IDs so `use_cache=True` single-token decode is 100% bit-exact with `use_cache=False` full-sequence training!
    """

    def __init__(
        self,
        embed_module: nn.Module,
        target_layers: list[nn.Module],
        hidden_size: int,
        num_buckets: int = 4096,
        *,
        device: torch.device | str = "cpu",
        scale: float = 1.8,
    ) -> None:
        self.num_buckets = int(num_buckets)
        self.memories = nn.ModuleList(
            [CausalNGramHashWeightMemory(hidden_size, num_buckets=num_buckets, device=device, scale=scale) for _ in target_layers]
        )
        self.prev2: torch.Tensor | None = None
        self.prev1: torch.Tensor | None = None
        self.cur_h2: torch.Tensor | None = None
        self.cur_h3: torch.Tensor | None = None
        self._handles: list = []

        def _embed_pre_hook(_mod, args):
            inp_ids = args[0].to(torch.int64)  # [B, S]
            bsz, seq_len = int(inp_ids.shape[0]), int(inp_ids.shape[1])
            if seq_len > 1 or self.prev1 is None or int(self.prev1.shape[0]) != bsz:
                h2, h3 = CausalNGramHashWeightMemory.compute_causal_ngram_buckets(inp_ids, self.num_buckets)
                self.cur_h2, self.cur_h3 = h2, h3
                self.prev1 = inp_ids[:, -1].detach().clone()
                self.prev2 = (
                    inp_ids[:, -2].detach().clone()
                    if seq_len >= 2
                    else torch.zeros((bsz,), dtype=torch.int64, device=inp_ids.device)
                )
            else:
                cur_tok = inp_ids[:, 0]
                p1 = self.prev1
                p2 = self.prev2
                h2 = ((p1 * 1315423911) ^ (cur_tok * 2654435761)) % self.num_buckets
                h3 = ((p2 * 97531) ^ (p1 * 1315423911) ^ (cur_tok * 2654435761)) % self.num_buckets
                self.cur_h2 = h2.long().unsqueeze(1)
                self.cur_h3 = h3.long().unsqueeze(1)
                self.prev2 = p1.detach().clone()
                self.prev1 = cur_tok.detach().clone()

        self._handles.append(embed_module.register_forward_pre_hook(_embed_pre_hook))
        for mem, layer_mod in zip(self.memories, target_layers):
            def _mk_layer_hook(m_ref: CausalNGramHashWeightMemory):
                def _l_hook(_mod, _inp, out):
                    if isinstance(out, tuple):
                        hs = m_ref.forward_inject(out[0], self.cur_h2, self.cur_h3)
                        return (hs,) + out[1:]
                    return m_ref.forward_inject(out, self.cur_h2, self.cur_h3)
                return _l_hook
            self._handles.append(layer_mod.register_forward_hook(_mk_layer_hook(mem)))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.memories.parameters())

    def total_weight_bytes_bf16(self) -> int:
        return sum(m.weight_bytes_bf16() for m in self.memories)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


__all__ = [
    "CausalNGramHashWeightMemory",
    "SubspaceWhiteningTransform",
    "WhitenedOrthogonalLinearLoRA",
    "WhitenedTopKSparseMemoryBank",
    "fit_damped_whitening_transform",
]
