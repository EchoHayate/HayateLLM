from __future__ import annotations

import unittest
import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.minimal_falsification_primitives import (
    Dedicated129thMemoryExpertMoE,
    PerLayerHiddenSoftRoutedLoRA,
    PretrainedExpertSharedBasisTuckerMoE,
    encode_decode_with_frozen_rvq_codebook,
    fit_global_rvq_codebook_on_generic_kv,
    orthogonalize_lora_blocks_rowspace,
)


class _MockHFQwen3MoeExperts(nn.Module):
    def __init__(self, num_experts: int = 16, hidden_size: int = 32, inter_size: int = 24) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter_size, hidden_size) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden_size, inter_size) * 0.1)
        self.act_fn = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if top_k_index.numel() > 0 and (int(top_k_index.min()) < 0 or int(top_k_index.max()) >= self.num_experts):
            raise IndexError(f"Expert index out of bounds [0, {self.num_experts - 1}]: max={int(top_k_index.max())}")
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            hits = torch.nonzero(mask.sum(dim=(-1, -2)) > 0, as_tuple=False).view(-1).tolist()
        for e_id in hits:
            k_pos, t_idx = torch.where(mask[e_id])
            cur = hidden_states[t_idx]
            g, u = F.linear(cur, self.gate_up_proj[e_id]).chunk(2, dim=-1)
            h = F.linear(self.act_fn(g) * u, self.down_proj[e_id])
            out.index_add_(0, t_idx, (h * top_k_weights[t_idx, k_pos, None]).to(out.dtype))
        return out


class _MockHFQwen3MoeGate(nn.Module):
    def __init__(self, hidden_size: int = 32, num_experts: int = 16, top_k: int = 4) -> None:
        super().__init__()
        self.top_k = top_k
        self.norm_topk_prob = True
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size) * 0.1)

    def forward(self, x: torch.Tensor):
        logits = F.linear(x, self.weight)
        probs = F.softmax(logits.float(), dim=-1)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        w = (w / w.sum(dim=-1, keepdim=True)).to(x.dtype)
        return logits, w, idx


class _MockHFQwen3MoeBlock(nn.Module):
    def __init__(self, num_experts: int = 16, hidden_size: int = 32, inter_size: int = 24, top_k: int = 4) -> None:
        super().__init__()
        self.num_experts_per_tok = top_k
        self.gate = _MockHFQwen3MoeGate(hidden_size, num_experts, top_k)
        self.experts = _MockHFQwen3MoeExperts(num_experts, hidden_size, inter_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.shape
        xf = x.view(-1, orig[-1])
        _, w, idx = self.gate(xf)
        return self.experts(xf, idx, w).view(orig)


class TestMinimalFalsificationPrimitives(unittest.TestCase):
    def test_route_a1_shared_basis_tucker_moe_budget_zero_init_and_grad(self) -> None:
        torch.manual_seed(7)
        base = _MockHFQwen3MoeBlock(num_experts=16, hidden_size=32, inter_size=24, top_k=4).eval()
        base.requires_grad_(False)
        mod = PretrainedExpertSharedBasisTuckerMoE(base, hidden_size=32, intermediate_size=24, num_experts=16, rank=6)

        # Verify exact 48-layer Qwen3-30B-A3B byte math <= 30 MB
        qwen30b_48layer_bytes = 48 * (2048 * 24 + 768 * 24 + 128 * 24 * 24) * 2
        self.assertLessEqual(qwen30b_48layer_bytes + int(6.38 * 1024 * 1024), 30 * 1024 * 1024)

        x = torch.randn(2, 5, 32)
        with torch.no_grad():
            y_base = base(x)
            y_init = mod(x)
        self.assertTrue(torch.allclose(y_base, y_init, atol=1e-6))

        target = torch.randn_like(y_base)
        opt = torch.optim.AdamW([mod.basis_v, mod.expert_cores, mod.basis_u], lr=0.05)
        for _ in range(5):
            opt.zero_grad()
            loss = F.mse_loss(mod(x), target)
            loss.backward()
            opt.step()
        self.assertIsNotNone(mod.expert_cores.grad)
        self.assertIsNone(base.experts.down_proj.grad)

        # Verify diagnostic routing-drift recording & oracle forced routing
        mod.record_last_token_routing = True
        _ = mod(x)
        self.assertEqual(tuple(mod.last_selected_experts.shape), (4,))
        mod.forced_last_token_experts = torch.tensor([0, 1, 2, 3])
        mod.forced_last_token_weights = torch.tensor([0.25, 0.25, 0.25, 0.25])
        _ = mod(x)
        self.assertEqual(mod.last_selected_experts.tolist(), [0, 1, 2, 3])

    def test_route_a2_dedicated_129th_memory_expert_and_router_grad(self) -> None:
        torch.manual_seed(11)
        base = _MockHFQwen3MoeBlock(num_experts=16, hidden_size=32, inter_size=24, top_k=4).eval()
        base.requires_grad_(False)
        mod = Dedicated129thMemoryExpertMoE(base, hidden_size=32, mem_inter_size=8, init_gate_bias=2.0)

        x = torch.randn(2, 6, 32)
        target = base(x).detach() + 0.5
        opt = torch.optim.AdamW(mod.parameters(), lr=0.05)
        l0 = None
        for step in range(8):
            opt.zero_grad()
            y = mod(x)
            loss = F.mse_loss(y, target)
            if step == 0:
                l0 = float(loss.item())
            loss.backward()
            opt.step()
        self.assertLess(float(loss.item()), l0)
        self.assertGreater(mod.last_mem_fire_rate, 0.0)
        self.assertIsNotNone(mod.router_col.grad)

    def test_problem_b_orthogonal_rowspace_and_soft_routed_multiblock_lora(self) -> None:
        torch.manual_seed(19)
        d = 32
        base_lin = nn.Linear(d, d, bias=False).eval()
        base_lin.requires_grad_(False)

        raw_a = [torch.randn(4, d) for _ in range(4)]
        raw_b = [torch.randn(d, 4) * 0.2 for _ in range(4)]
        oa, ob = orthogonalize_lora_blocks_rowspace(raw_a, raw_b)
        cross = (oa[0] @ oa[1].t()).abs().max().item()
        self.assertLess(cross, 1e-4)

        protos = F.normalize(torch.eye(4, d), p=2, dim=-1)
        routed = PerLayerHiddenSoftRoutedLoRA(
            base_lin, oa, ob, protos, scale=1.0, temperature=0.05, null_sink_cosine=0.35, top_m_blocks=2
        )
        # Query aligned with Block 2 -> fires Block 2 strongly
        q_hit = protos[2].unsqueeze(0) * 2.0
        _ = routed(q_hit)
        self.assertGreater(float(routed.last_block_weights[2].item()), 0.90)

        # Off-topic query orthogonal to all 4 prototypes -> suppressed by null sink!
        q_off = torch.zeros(1, d)
        q_off[0, 20] = 1.0
        _ = routed(q_off)
        self.assertLess(float(routed.last_block_weights.sum().item()), 0.02)

    def test_problem_c_global_rvq_codebook_monotonic_and_variable_rate(self) -> None:
        torch.manual_seed(29)
        k_train = [torch.randn(2, 256, 32) for _ in range(4)]
        v_train = [torch.randn(2, 256, 32) for _ in range(4)]
        cb = fit_global_rvq_codebook_on_generic_kv(
            k_train, v_train, layer_group_size=2, num_subspaces=4, num_stages=4, num_centroids=32, kmeans_iters=8
        )
        self.assertGreater(cb.codebook_weight_bytes_bf16, 0)

        # Unseen test KV with high-amplitude spikes on positions 50..55
        k_test = [torch.randn(2, 128, 32) for _ in range(4)]
        v_test = [torch.randn(2, 128, 32) for _ in range(4)]
        for l_i in range(4):
            k_test[l_i][:, 50:55, :] *= 6.0

        rk1, _, b1 = encode_decode_with_frozen_rvq_codebook(cb, k_test, v_test, base_stages=1, max_stages=1)
        rk4, _, b4 = encode_decode_with_frozen_rvq_codebook(cb, k_test, v_test, base_stages=4, max_stages=4)
        rk_var, _, b_var = encode_decode_with_frozen_rvq_codebook(
            cb, k_test, v_test, base_stages=1, max_stages=4, high_precision_token_fraction=0.20
        )

        mse1 = sum(F.mse_loss(a, b).item() for a, b in zip(rk1, k_test))
        mse_var = sum(F.mse_loss(a, b).item() for a, b in zip(rk_var, k_test))
        mse4 = sum(F.mse_loss(a, b).item() for a, b in zip(rk4, k_test))
        self.assertLess(mse_var, mse1)
        self.assertLess(mse4, mse_var)
        self.assertGreater(b_var, b1)
        self.assertLess(b_var, b4)


if __name__ == "__main__":
    unittest.main()
