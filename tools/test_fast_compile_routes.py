from __future__ import annotations

import os
import sys
import types
import unittest
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if "tinyvllm" not in sys.modules:
    _pkg = types.ModuleType("tinyvllm")
    _pkg.__path__ = [os.path.join(_REPO_ROOT, "tinyvllm")]
    sys.modules["tinyvllm"] = _pkg


class FastCompileRoutesTests(unittest.TestCase):
    def test_route1_sparse_topk_kl_and_piggyback_buffer(self):
        from tinyvllm.lora.fast_compile_routes import (
            PiggybackTrafficBuffer,
            compress_topk_teacher_logits,
            sparse_topk_kl_loss,
        )

        torch.manual_seed(7)
        teacher_logits = torch.randn(5, 128) * 2.5
        idx_k, logp_k = compress_topk_teacher_logits(teacher_logits, top_k=16)
        self.assertEqual(tuple(idx_k.shape), (5, 16))
        self.assertEqual(tuple(logp_k.shape), (5, 16))

        loss_same = sparse_topk_kl_loss(teacher_logits.clone().requires_grad_(True), idx_k, logp_k)
        other_logits = (torch.randn(5, 128) * 2.5).requires_grad_(True)
        loss_diff = sparse_topk_kl_loss(other_logits, idx_k, logp_k)
        self.assertLess(float(loss_same.item()), 1e-4)
        self.assertGreater(float(loss_diff.item()), float(loss_same.item()) + 0.2)
        loss_diff.backward()
        self.assertIsNotNone(other_logits.grad)

        buf = PiggybackTrafficBuffer(promote_after_queries=3, top_k=8)
        for q_i in range(1, 6):
            if not buf.is_promoted:
                self.assertEqual(buf.l0_hit_rate_at_query(q_i), 0.0)
                buf.record_l1_served_trajectory([1, 2, q_i], [10, 11], torch.randn(2, 64))
            else:
                self.assertEqual(buf.l0_hit_rate_at_query(q_i), 1.0)
        self.assertTrue(buf.is_promoted)
        self.assertEqual(len(buf.entries), 3)

    def test_route2_closed_form_reduced_rank_ridge_lora_and_nullspace(self):
        from tinyvllm.lora.fast_compile_routes import solve_reduced_rank_ridge_lora

        torch.manual_seed(42)
        d_in, d_out, true_r = 32, 24, 4
        true_a = torch.randn(true_r, d_in) * 0.3
        true_b = torch.randn(d_out, true_r) * 0.3
        x_fg = torch.randn(48, d_in)
        x_bg = torch.randn(40, d_in)
        # Project x_fg orthogonal to a 6-D background subspace so both goals are realizable
        bg_basis = torch.linalg.qr(torch.randn(d_in, 6))[0]
        x_bg = torch.randn(40, 6) @ bg_basis.t()
        x_fg_clean = x_fg - (x_fg @ bg_basis) @ bg_basis.t()
        delta_y = (x_fg_clean @ true_a.t()) @ true_b.t()

        adapter_a, adapter_b = solve_reduced_rank_ridge_lora(
            x_fg_clean,
            delta_y,
            rank=true_r,
            alpha=8.0,
            ridge_lambda=1e-4,
            x_bg=x_bg,
            bg_weight=20.0,
            damping=1.0,
        )
        self.assertFalse(adapter_a.requires_grad)
        self.assertFalse(adapter_b.requires_grad)
        self.assertEqual(tuple(adapter_a.shape), (true_r, d_in))
        self.assertEqual(tuple(adapter_b.shape), (d_out, true_r))

        scale = 8.0 / float(true_r)
        pred_fg = scale * ((x_fg_clean @ adapter_a.t()) @ adapter_b.t())
        pred_bg = scale * ((x_bg @ adapter_a.t()) @ adapter_b.t())
        rel_err = torch.norm(pred_fg - delta_y) / torch.norm(delta_y)
        bg_leak = torch.norm(pred_bg) / torch.norm(delta_y)
        self.assertLess(float(rel_err.item()), 1e-3)
        self.assertLess(float(bg_leak.item()), 1e-3)

    def test_route3_hyper_projector_and_spectral_kv_sketch(self):
        from tinyvllm.lora.fast_compile_routes import (
            CrossLayerHyperLoRAProjector,
            project_prefix_kv_spectral_lora,
        )

        torch.manual_seed(99)
        proj = CrossLayerHyperLoRAProjector(
            hidden_size=64,
            d_in=64,
            d_out=48,
            num_layers=4,
            rank=6,
            bottleneck_dim=32,
        )
        prefix_h = torch.randn(2, 18, 64)
        mask = torch.ones(2, 18, dtype=torch.bool)
        a_out, b_out = proj(prefix_h, layer_idx=2, attention_mask=mask)
        self.assertEqual(tuple(a_out.shape), (2, 6, 64))
        self.assertEqual(tuple(b_out.shape), (2, 48, 6))
        # Zero-initialized output gate ensures safe near-zero initial delta before meta-training
        self.assertLess(float(b_out.abs().max().item()), 1e-6)

        # Verify gradients flow cleanly when meta-training the hyper-projector
        x_q = torch.randn(2, 5, 64)
        delta_pred = proj.apply_batched_lora(x_q, a_out, b_out)
        target = torch.randn_like(delta_pred)
        loss = torch.nn.functional.mse_loss(delta_pred, target)
        loss.backward()
        grad_norms = [p.grad.norm().item() for p in proj.parameters() if p.grad is not None]
        self.assertTrue(any(g > 0.0 for g in grad_norms))

        # Test Route 3A training-free spectral KV sketch shapes & finite outputs
        w_q = torch.randn(64, 64) * 0.1
        w_k = torch.randn(16, 64) * 0.1
        w_v = torch.randn(16, 64) * 0.1
        w_o = torch.randn(64, 64) * 0.1
        h_pref = torch.randn(30, 64)
        sa, sb = project_prefix_kv_spectral_lora(
            h_pref, w_q, w_k, w_v, w_o, num_q_heads=8, num_kv_heads=2, rank=4, alpha=8.0, gain=0.25
        )
        self.assertEqual(tuple(sa.shape), (4, 64))
        self.assertEqual(tuple(sb.shape), (64, 4))
        self.assertTrue(torch.isfinite(sa).all() and torch.isfinite(sb).all())


if __name__ == "__main__":
    unittest.main()
