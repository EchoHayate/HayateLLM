from __future__ import annotations

import math
import time
from typing import Callable

import torch
from torch import nn
import torch.nn.functional as F


def _diff_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps)).to(dtype=x.dtype) * weight


def _diff_apply_rope(x_bh: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x_bh.float().chunk(2, dim=-1)
    y1 = cos * x1 - sin * x2
    y2 = cos * x2 + sin * x1
    return torch.cat((y1, y2), dim=-1).to(dtype=x_bh.dtype)


class SharedWeightQwen3CoDistiller(nn.Module):
    def __init__(
        self,
        tinyvllm_qwen3_model: nn.Module,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__()
        self.base_root = tinyvllm_qwen3_model
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(rank)
        self.eps = float(rms_norm_eps)

        layers = self.base_root.model.layers
        self.num_layers = len(layers)
        dev = self.base_root.model.embed_tokens.weight.device
        h_dim = int(self.base_root.model.embed_tokens.weight.shape[1])
        q_dim = int(layers[0].self_attn.q_size)
        kv_dim = int(layers[0].self_attn.kv_size)
        inter_dim = int(layers[0].mlp.down_proj.weight.shape[1])

        self.a_q = nn.ParameterList()
        self.b_q = nn.ParameterList()
        self.a_v = nn.ParameterList()
        self.b_v = nn.ParameterList()
        self.a_d = nn.ParameterList()
        self.b_d = nn.ParameterList()

        bound_h = 1.0 / math.sqrt(float(h_dim))
        bound_m = 1.0 / math.sqrt(float(inter_dim))
        for _ in range(self.num_layers):
            aq = nn.Parameter(torch.empty(self.rank, h_dim, dtype=torch.float32, device=dev))
            av = nn.Parameter(torch.empty(self.rank, h_dim, dtype=torch.float32, device=dev))
            ad = nn.Parameter(torch.empty(self.rank, inter_dim, dtype=torch.float32, device=dev))
            nn.init.uniform_(aq, -bound_h, bound_h)
            nn.init.uniform_(av, -bound_h, bound_h)
            nn.init.uniform_(ad, -bound_m, bound_m)
            self.a_q.append(aq)
            self.b_q.append(nn.Parameter(torch.zeros(q_dim, self.rank, dtype=torch.float32, device=dev)))
            self.a_v.append(av)
            self.b_v.append(nn.Parameter(torch.zeros(kv_dim, self.rank, dtype=torch.float32, device=dev)))
            self.a_d.append(ad)
            self.b_d.append(nn.Parameter(torch.zeros(h_dim, self.rank, dtype=torch.float32, device=dev)))

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        *,
        use_lora: bool = True,
        last_n_positions: int | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        dev = input_ids.device
        h = F.embedding(input_ids, self.base_root.model.embed_tokens.weight.detach())
        pos = torch.arange(seq_len, device=dev, dtype=torch.long)

        for idx, layer in enumerate(self.base_root.model.layers):
            normed = _diff_rms_norm(h, layer.input_layernorm.weight.detach(), self.eps)
            attn = layer.self_attn
            qkv_b = attn.qkv_proj.bias.detach() if getattr(attn.qkv_proj, "bias", None) is not None else None
            qkv = F.linear(normed, attn.qkv_proj.weight.detach(), qkv_b)
            q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)

            if use_lora:
                nf = normed.float()
                q = q + (self.scale * F.linear(F.linear(nf, self.a_q[idx]), self.b_q[idx])).to(dtype=q.dtype)
                v = v + (self.scale * F.linear(F.linear(nf, self.a_v[idx]), self.b_v[idx])).to(dtype=v.dtype)

            qh = _diff_rms_norm(q.view(bsz, seq_len, attn.num_heads, attn.head_dim), attn.q_norm.weight.detach(), self.eps)
            kh = _diff_rms_norm(k.view(bsz, seq_len, attn.num_kv_heads, attn.head_dim), attn.k_norm.weight.detach(), self.eps)

            cos_sin = attn.rotary_emb.cos_sin_cache[pos]
            cos, sin = cos_sin.chunk(2, dim=-1)
            cos = cos.view(1, seq_len, 1, -1)
            sin = sin.view(1, seq_len, 1, -1)
            qr = _diff_apply_rope(qh, cos, sin).transpose(1, 2)
            kr = _diff_apply_rope(kh, cos, sin).transpose(1, 2)
            vr = v.view(bsz, seq_len, attn.num_kv_heads, attn.head_dim).transpose(1, 2)

            groups = attn.num_heads // attn.num_kv_heads
            if groups > 1:
                kr = kr.repeat_interleave(groups, dim=1)
                vr = vr.repeat_interleave(groups, dim=1)

            ao = F.scaled_dot_product_attention(qr, kr, vr, is_causal=True).transpose(1, 2).contiguous().view(bsz, seq_len, attn.q_size)
            h = h + F.linear(ao, attn.o_proj.weight.detach())

            m_in = _diff_rms_norm(h, layer.post_attention_layernorm.weight.detach(), self.eps)
            gu = F.linear(m_in, layer.mlp.gate_up_proj.weight.detach())
            gate, up = gu.chunk(2, dim=-1)
            act = F.silu(gate) * up
            m_out = F.linear(act, layer.mlp.down_proj.weight.detach())
            if use_lora:
                m_out = m_out + (self.scale * F.linear(F.linear(act.float(), self.a_d[idx]), self.b_d[idx])).to(dtype=m_out.dtype)
            h = h + m_out

        if last_n_positions is not None:
            h = h[:, -last_n_positions:, :]
        hf = _diff_rms_norm(h, self.base_root.model.norm.weight.detach(), self.eps)
        return F.linear(hf, self.base_root.lm_head.weight.detach())

    @torch.no_grad()
    def export_hf_adapter_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for idx in range(self.num_layers):
            out[f"model.layers.{idx}.self_attn.q_proj.adapter_a"] = self.a_q[idx].detach().to(torch.bfloat16).cpu().clone()
            out[f"model.layers.{idx}.self_attn.q_proj.adapter_b"] = self.b_q[idx].detach().to(torch.bfloat16).cpu().clone()
            out[f"model.layers.{idx}.self_attn.v_proj.adapter_a"] = self.a_v[idx].detach().to(torch.bfloat16).cpu().clone()
            out[f"model.layers.{idx}.self_attn.v_proj.adapter_b"] = self.b_v[idx].detach().to(torch.bfloat16).cpu().clone()
            out[f"model.layers.{idx}.mlp.down_proj.adapter_a"] = self.a_d[idx].detach().to(torch.bfloat16).cpu().clone()
            out[f"model.layers.{idx}.mlp.down_proj.adapter_b"] = self.b_d[idx].detach().to(torch.bfloat16).cpu().clone()
        return out


class SlackBoundedCoServingDistiller:
    def __init__(
        self,
        *,
        total_steps: int,
        step_fn: Callable[[int], float],
        export_fn: Callable[[], dict[str, torch.Tensor]],
        rank: int,
        alpha: float,
        device: torch.device | str = "cuda:0",
    ):
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        self.total_steps = int(total_steps)
        self._step_fn = step_fn
        self._export_fn = export_fn
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.device = torch.device(device)
        self.completed_steps = 0
        self.cumulative_distill_ms = 0.0
        self.last_loss = 0.0
        self._exported_adapter: dict[str, torch.Tensor] | None = None
        self._bg_stream = (
            torch.cuda.Stream(device=self.device, priority=0)
            if self.device.type == "cuda" and torch.cuda.is_available()
            else None
        )

    @property
    def is_ready(self) -> bool:
        return self.completed_steps >= self.total_steps

    def run_slack_microsteps(self, max_microsteps: int = 1, max_slack_ms: float = 40.0) -> dict:
        if max_microsteps <= 0 or self.is_ready:
            return {"steps_executed": 0, "elapsed_ms": 0.0, "just_finished": False}

        t0 = time.perf_counter()
        ran = 0
        while ran < max_microsteps and not self.is_ready:
            if ran > 0 and (time.perf_counter() - t0) * 1000.0 >= max_slack_ms:
                break
            if self._bg_stream is not None:
                with torch.cuda.stream(self._bg_stream):
                    self.last_loss = float(self._step_fn(self.completed_steps))
                self._bg_stream.synchronize()
            else:
                self.last_loss = float(self._step_fn(self.completed_steps))
            self.completed_steps += 1
            ran += 1

        just_done = False
        if self.is_ready and self._exported_adapter is None:
            self._exported_adapter = self._export_fn()
            just_done = True

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.cumulative_distill_ms += dt_ms
        return {
            "steps_executed": ran,
            "elapsed_ms": round(dt_ms, 3),
            "completed_steps": self.completed_steps,
            "total_steps": self.total_steps,
            "just_finished": just_done,
        }

    def run_blocking_all(self) -> dict:
        return self.run_slack_microsteps(
            max_microsteps=self.total_steps - self.completed_steps,
            max_slack_ms=1e9,
        )

    def get_exported_adapter(self) -> dict[str, torch.Tensor]:
        if self._exported_adapter is None:
            raise RuntimeError("Adapter distillation is not yet complete")
        return self._exported_adapter
