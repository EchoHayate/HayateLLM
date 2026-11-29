from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F


DEFAULT_LORA_MAX_POS = 2147483647


def sinusoidal_turn_encoding(
    turn_positions: Sequence[int] | torch.Tensor,
    dim: int = 64,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if dim < 8 or dim % 2 != 0:
        raise ValueError("dim must be an even integer >= 8")
    pos = torch.as_tensor(turn_positions, dtype=torch.float32, device=device).view(-1, 1)
    num_pos = pos.shape[0]
    if num_pos == 0:
        raise ValueError("turn_positions must be non-empty")

    wave_pairs = (dim - 4) // 2
    freq_idx = torch.arange(wave_pairs, dtype=torch.float32, device=device).view(1, -1)
    div_term = torch.exp(freq_idx * (-math.log(1000.0) / max(wave_pairs, 1)))
    angles = pos * div_term

    t_min = pos.min()
    t_max = pos.max()
    span = torch.clamp(t_max - t_min, min=1.0)
    norm_prog = (pos - t_min) / span
    rel_max = pos / torch.clamp(t_max, min=1.0)
    is_earliest = (pos == t_min).float()
    is_latest = (pos == t_max).float()

    enc = torch.cat(
        [torch.sin(angles), torch.cos(angles), norm_prog, rel_max, is_earliest, is_latest],
        dim=-1,
    )
    return enc.to(dtype=dtype)


class TemporalPositionalSliceRouter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        slice_positions: Sequence[int],
        *,
        proj_dim: int = 128,
        pe_dim: int = 64,
    ):
        super().__init__()
        pos_list = [int(p) for p in slice_positions]
        if not pos_list or sorted(pos_list) != pos_list or len(set(pos_list)) != len(pos_list):
            raise ValueError("slice_positions must be strictly increasing positive integers")
        if any(p <= 0 for p in pos_list):
            raise ValueError("slice_positions must be positive integers")

        self.hidden_size = int(hidden_size)
        self.proj_dim = int(proj_dim)
        self.pe_dim = int(pe_dim)
        self.num_slices = len(pos_list)

        self.register_buffer(
            "slice_positions",
            torch.tensor(pos_list, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "slice_pe",
            sinusoidal_turn_encoding(pos_list, dim=self.pe_dim, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "slice_desc_anchors",
            torch.zeros(self.num_slices, self.hidden_size, dtype=torch.float32),
            persistent=True,
        )

        self.query_in = nn.Linear(self.hidden_size, self.proj_dim)
        self.ngram_conv = nn.Conv1d(self.proj_dim, self.proj_dim, kernel_size=3, padding=1)
        self.token_gate = nn.Linear(self.proj_dim, 1)
        self.query_proj = nn.Linear(self.proj_dim, self.proj_dim)

        self.anchor_proj = nn.Linear(self.hidden_size, self.proj_dim)
        self.key_proj = nn.Linear(self.pe_dim + self.proj_dim, self.proj_dim)
        self.slice_bias = nn.Parameter(torch.zeros(self.num_slices, dtype=torch.float32))

    @torch.no_grad()
    def set_slice_descriptor_anchors(self, anchors: torch.Tensor) -> None:
        if tuple(anchors.shape) != (self.num_slices, self.hidden_size):
            raise ValueError("anchors shape must be (num_slices, hidden_size)")
        self.slice_desc_anchors.copy_(anchors.to(device=self.slice_desc_anchors.device, dtype=torch.float32))

    def forward_logits(
        self,
        token_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = token_embeds.to(dtype=torch.float32)
        if x.dim() == 2:
            x = x.unsqueeze(0)
        bsz, seq_len, _ = x.shape

        seq_pe = sinusoidal_turn_encoding(
            torch.arange(1, seq_len + 1, device=x.device),
            dim=min(self.proj_dim, 64),
            device=x.device,
            dtype=torch.float32,
        )
        h = F.gelu(self.query_in(x))
        h[:, :, : seq_pe.shape[1]] = h[:, :, : seq_pe.shape[1]] + 0.15 * seq_pe.unsqueeze(0)
        h_conv = F.gelu(self.ngram_conv(h.transpose(1, 2)).transpose(1, 2))
        h = h + h_conv

        tok_scores = self.token_gate(h).squeeze(-1)
        if attention_mask is not None:
            mask_bool = attention_mask.to(device=x.device).bool()
            tok_scores = tok_scores.masked_fill(~mask_bool, -1e9)
        tok_weights = torch.softmax(tok_scores, dim=-1).unsqueeze(-1)
        pooled = (h * tok_weights).sum(dim=1)
        q_vec = self.query_proj(pooled)

        anc = F.gelu(self.anchor_proj(self.slice_desc_anchors))
        key_in = torch.cat([self.slice_pe, anc], dim=-1)
        k_mat = self.key_proj(key_in)

        scale = 1.0 / math.sqrt(float(self.proj_dim))
        return torch.matmul(q_vec, k_mat.transpose(0, 1)) * scale + self.slice_bias.unsqueeze(0)

    @torch.no_grad()
    def predict_max_pos_from_token_ids(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        embed_weight: torch.Tensor,
    ) -> tuple[int, list[float]]:
        self.eval()
        dev = next(self.parameters()).device
        ids_t = torch.as_tensor(list(token_ids), dtype=torch.long, device=embed_weight.device).unsqueeze(0)
        emb = F.embedding(ids_t, embed_weight).to(device=dev, dtype=torch.float32)
        logits = self.forward_logits(emb)
        probs = torch.softmax(logits[0], dim=-1)
        best_idx = int(torch.argmax(probs).item())
        pred_pos = int(self.slice_positions[best_idx].item())
        return pred_pos, [round(float(v), 4) for v in probs.tolist()]

    def export_state(self) -> dict:
        return {
            "hidden_size": int(self.hidden_size),
            "proj_dim": int(self.proj_dim),
            "pe_dim": int(self.pe_dim),
            "slice_positions": [int(v) for v in self.slice_positions.detach().cpu().tolist()],
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_exported_state(
        cls,
        payload: dict,
        *,
        device: torch.device | str = "cpu",
    ) -> "TemporalPositionalSliceRouter":
        router = cls(
            hidden_size=int(payload["hidden_size"]),
            slice_positions=[int(v) for v in payload["slice_positions"]],
            proj_dim=int(payload["proj_dim"]),
            pe_dim=int(payload["pe_dim"]),
        )
        router.load_state_dict(payload["state_dict"], strict=True)
        router.to(device=device)
        router.eval()
        return router
