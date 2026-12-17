from functools import lru_cache
import math
import torch
from torch import nn
from tinyvllm.utils.torch_compile import compile_if_enabled


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    cos = cos.unsqueeze(-2)
    sin = sin.unsqueeze(-2)
    x1, x2 = torch.chunk(x.to(torch.float32), 2, dim=-1)
    y1 = cos * x1 - sin * x2
    y2 = cos * x2 + sin * x1
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


def _compute_inv_freq(
    rotary_dim: int,
    base: float,
    rope_scaling: dict | None = None,
) -> torch.Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim)))
    if not rope_scaling:
        return inv_freq
    rope_type = str(rope_scaling.get("rope_type", rope_scaling.get("type", "default"))).lower()
    if rope_type in ("default", "none", ""):
        return inv_freq
    if rope_type == "linear":
        factor = float(rope_scaling.get("factor", 1.0))
        return inv_freq / max(factor, 1e-6)
    if rope_type == "llama3":
        factor = float(rope_scaling.get("factor", 8.0))
        low_freq_factor = float(rope_scaling.get("low_freq_factor", 1.0))
        high_freq_factor = float(rope_scaling.get("high_freq_factor", 4.0))
        old_context_len = float(rope_scaling.get("original_max_position_embeddings", 8192))

        low_freq_wavelen = old_context_len / low_freq_factor
        high_freq_wavelen = old_context_len / high_freq_factor
        wavelen = 2.0 * math.pi / inv_freq

        inv_freq_llama = torch.where(wavelen > low_freq_wavelen, inv_freq / factor, inv_freq)
        smooth_factor = (old_context_len / wavelen - low_freq_factor) / max(high_freq_factor - low_freq_factor, 1e-6)
        smoothed_inv_freq = (1.0 - smooth_factor) * (inv_freq / factor) + smooth_factor * inv_freq
        is_medium_freq = (wavelen >= high_freq_wavelen) & (wavelen <= low_freq_wavelen)
        return torch.where(is_medium_freq, smoothed_inv_freq, inv_freq_llama)
    return inv_freq


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embedding: int,
        base: float,
        rope_scaling: dict | None = None,
    ):
        super().__init__()
        self.head_size = head_size
        assert rotary_dim == head_size
        inv_freq = _compute_inv_freq(rotary_dim, float(base), rope_scaling)
        t = torch.arange(max_position_embedding, dtype=torch.float32)
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1)
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    @compile_if_enabled(dynamic=True)
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = positions.size(0)
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, -1)
        query_shape = query.shape
        query = query.view(num_tokens, -1, self.head_size)
        query = apply_rotary_emb(query, cos, sin).view(query_shape)

        key_shape = key.shape
        key = key.view(num_tokens, -1, self.head_size)
        key = apply_rotary_emb(key, cos, sin).view(key_shape)
        return query, key


@lru_cache(8)
def _get_rope_cached(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling_items: tuple | None,
) -> RotaryEmbedding:
    rs_dict = dict(rope_scaling_items) if rope_scaling_items is not None else None
    return RotaryEmbedding(head_size, rotary_dim, max_position, base, rope_scaling=rs_dict)


def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict | tuple | None = None,
) -> RotaryEmbedding:
    if isinstance(rope_scaling, dict):
        rt = str(rope_scaling.get("rope_type", rope_scaling.get("type", "default"))).lower()
        rs_key = None if rt in ("default", "none", "") else tuple(sorted((str(k), v) for k, v in rope_scaling.items()))
    elif isinstance(rope_scaling, tuple):
        rs_key = rope_scaling
    else:
        rs_key = None
    return _get_rope_cached(head_size, rotary_dim, max_position, float(base), rs_key)
