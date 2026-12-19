"""Native Qwen3-MoE / Qwen2-MoE Sparse Mixture-of-Experts Architecture for HayateLLM.

Supports:
  - Tensor-parallel (TP=1/2/4/8) sharding across routed experts + optional shared expert;
  - Static-shape CUDA Graph safe batched 3D `index_select + bmm` routing at decode / small batches,
    and expert-grouped GEMM at large varlen prefill batches;
  - Full compatibility with PagedSharedLatentDirectoryPool (Modality B) and Multi-Slot LoRA (Modality A).
"""

from __future__ import annotations

import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

from tinyvllm.layers.activation import SiluAndMul
from tinyvllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from tinyvllm.layers.layernorm import RMSNorm
from tinyvllm.layers.linear import ReplicatedLinear
from tinyvllm.models.qwen3 import QWen3Attention, Qwen3MLP


def _tp_rank_and_size() -> tuple[int, int]:
    try:
        return int(dist.get_rank()), int(dist.get_world_size())
    except Exception:
        return 0, 1


class Qwen3SparseMoeBlock(nn.Module):
    """TP-sharded, CUDA-Graph-safe Sparse MoE FFN block for Qwen3-MoE / Qwen2-MoE."""

    def __init__(self, config) -> None:
        super().__init__()
        self.tp_rank, self.tp_size = _tp_rank_and_size()
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(getattr(config, "num_experts", 128))
        self.top_k = int(getattr(config, "num_experts_per_tok", 8))
        self.norm_topk_prob = bool(getattr(config, "norm_topk_prob", True))
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        if self.moe_intermediate_size % self.tp_size != 0:
            raise ValueError(
                f"moe_intermediate_size ({self.moe_intermediate_size}) must be divisible by tp_size ({self.tp_size})"
            )
        self.inter_per_tp = self.moe_intermediate_size // self.tp_size

        self.gate = ReplicatedLinear(self.hidden_size, self.num_experts, bias=False)
        self.act_fn = SiluAndMul()

        # Packed 3D expert weights:
        #   w_gate_up: [E, 2 * inter_per_tp, hidden_size]
        #   w_down:    [E, hidden_size, inter_per_tp]
        self.w_gate_up = nn.Parameter(
            torch.empty(self.num_experts, 2 * self.inter_per_tp, self.hidden_size)
        )
        self.w_down = nn.Parameter(
            torch.empty(self.num_experts, self.hidden_size, self.inter_per_tp)
        )
        self.w_gate_up.weight_loader = self._load_expert_gate_up
        self.w_down.weight_loader = self._load_expert_down

        shared_inter = int(getattr(config, "shared_expert_intermediate_size", 0) or 0)
        if shared_inter > 0:
            self.shared_expert = Qwen3MLP(
                hidden_size=self.hidden_size,
                intermediate_size=shared_inter,
                hidden_act=getattr(config, "hidden_act", "silu"),
            )
            self.shared_expert_gate = ReplicatedLinear(self.hidden_size, 1, bias=False)
        else:
            self.shared_expert = None
            self.shared_expert_gate = None

    def _load_expert_gate_up(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int,
        shard_id: int,
    ) -> None:
        # shard_id: 0 -> gate_proj, 1 -> up_proj
        start = self.tp_rank * self.inter_per_tp
        w_slice = loaded_weight.narrow(0, start, self.inter_per_tp)
        dst = param.data[int(expert_id)].narrow(0, int(shard_id) * self.inter_per_tp, self.inter_per_tp)
        dst.copy_(w_slice.to(dtype=param.dtype, device=param.device))

    def _load_expert_down(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int,
    ) -> None:
        start = self.tp_rank * self.inter_per_tp
        w_slice = loaded_weight.narrow(1, start, self.inter_per_tp)
        param.data[int(expert_id)].copy_(w_slice.to(dtype=param.dtype, device=param.device))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, self.hidden_size)
        num_tokens = int(x.shape[0])
        if num_tokens == 0:
            return hidden_states

        router_logits = self.gate(x)
        routing_weights = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)
        if self.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        routing_weights = routing_weights.to(dtype=x.dtype)

        # Static-shape branchless path for CUDA Graphs & small/medium decode batches (0 host-device sync!)
        is_capturing = bool(x.is_cuda and torch.cuda.is_current_stream_capturing())
        if is_capturing or num_tokens <= 128:
            flat_exp = selected_experts.reshape(-1)  # [N * K]
            x_rep = x.unsqueeze(1).expand(num_tokens, self.top_k, self.hidden_size).reshape(-1, self.hidden_size, 1)
            w_gu = self.w_gate_up.index_select(0, flat_exp)  # [N*K, 2*I, H]
            gu = torch.bmm(w_gu, x_rep).squeeze(-1)  # [N*K, 2*I]
            act = self.act_fn(gu).unsqueeze(-1)  # [N*K, I, 1]
            w_dn = self.w_down.index_select(0, flat_exp)  # [N*K, H, I]
            exp_out = torch.bmm(w_dn, act).squeeze(-1).view(num_tokens, self.top_k, self.hidden_size)
            out = (exp_out * routing_weights.unsqueeze(-1)).sum(dim=1)
        else:
            # Expert-grouped prefill path: touches each active expert weight matrix at most once
            out = torch.zeros_like(x)
            flat_exp = selected_experts.reshape(-1)
            flat_w = routing_weights.reshape(-1, 1)
            tok_idx = torch.arange(num_tokens, device=x.device).unsqueeze(1).expand(-1, self.top_k).reshape(-1)
            counts = torch.bincount(flat_exp, minlength=self.num_experts).tolist()
            order = torch.argsort(flat_exp)
            sorted_tok = tok_idx.index_select(0, order)
            sorted_w = flat_w.index_select(0, order)
            cursor = 0
            for exp_id, cnt in enumerate(counts):
                if cnt == 0:
                    continue
                sub_tok = sorted_tok[cursor : cursor + cnt]
                sub_w = sorted_w[cursor : cursor + cnt]
                cursor += cnt
                x_e = x.index_select(0, sub_tok)
                gu_e = F.linear(x_e, self.w_gate_up[exp_id])
                act_e = self.act_fn(gu_e)
                y_e = F.linear(act_e, self.w_down[exp_id]) * sub_w
                out.index_add_(0, sub_tok, y_e)

        if self.tp_size > 1:
            dist.all_reduce(out)

        if self.shared_expert is not None and self.shared_expert_gate is not None:
            sh_gate = torch.sigmoid(self.shared_expert_gate(x))
            out = out + sh_gate * self.shared_expert(x)

        return out.view(orig_shape)


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        m_type = str(getattr(config, "model_type", "qwen3_moe")).lower()
        is_qwen2_moe = m_type == "qwen2_moe"
        qkv_bias_cfg = bool(getattr(config, "attention_bias", True if is_qwen2_moe else False))
        self.self_attn = QWen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=qkv_bias_cfg,
            head_dim=getattr(config, "head_dim", None),
            rope_theta=getattr(config, "rope_theta", None)
            or (getattr(config, "rope_scaling", None) or {}).get("rope_theta", 1000000.0),
            rope_scaling=getattr(config, "rope_scaling", None),
            use_qk_norm=(not is_qwen2_moe),
        )
        mlp_only_layers = set(getattr(config, "mlp_only_layers", None) or ())
        sparse_step = max(1, int(getattr(config, "decoder_sparse_step", 1) or 1))
        num_experts = int(getattr(config, "num_experts", 0) or 0)
        if (layer_idx not in mlp_only_layers) and num_experts > 0 and ((layer_idx + 1) % sparse_step == 0):
            self.mlp = Qwen3SparseMoeBlock(config)
        else:
            self.mlp = Qwen3MLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=getattr(config, "hidden_act", "silu"),
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3MoeModel(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3MoeDecoderLayer(config, idx) for idx in range(int(config.num_hidden_layers))]
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3MoeForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config) -> None:
        super().__init__()
        self.model = Qwen3MoeModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if getattr(config, "tie_word_embeddings", False):
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.model(input_ids, positions, input_embeds=input_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
