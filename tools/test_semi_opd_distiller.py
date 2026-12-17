from __future__ import annotations

import os
import sys
import types
import unittest
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if "tinyvllm" not in sys.modules:
    _pkg = types.ModuleType("tinyvllm")
    _pkg.__path__ = [os.path.join(_REPO_ROOT, "tinyvllm")]
    sys.modules["tinyvllm"] = _pkg


class SemiOPDDistillerTests(unittest.TestCase):
    def test_overlap_ratio_and_pivotal_mistake_token_weighting(self):
        from tinyvllm.lora.semi_opd_distiller import (
            compute_pivotal_token_weights,
            compute_token_overlap_ratio,
        )

        stu_ids = [10, 20, 99, 40, 50, 60]
        tea_top1 = [10, 20, 30, 40, 55, 60]
        overlap = compute_token_overlap_ratio(stu_ids, tea_top1)
        self.assertAlmostEqual(overlap, 4.0 / 6.0, places=5)

        # Construct teacher logits where token 0,1 agree strongly, token 2 (stu=99 vs tea=30) is a sharp pivotal mistake!
        tea_logits = torch.full((6, 128), -5.0)
        for pos, tid in enumerate(tea_top1):
            tea_logits[pos, tid] = 8.0

        weights, pivot_idx = compute_pivotal_token_weights(
            stu_ids,
            tea_logits,
            nll_threshold=2.0,
            pivot_boost=3.0,
            post_pivot_window=1,
            far_post_decay=0.35,
        )
        self.assertEqual(pivot_idx, 2)
        self.assertEqual(tuple(weights.shape), (6,))
        # Pivot position 2 gets boosted weight > pre-pivot position 0
        self.assertGreater(float(weights[2].item()), float(weights[0].item()) * 2.0)
        # Far post-pivot corrupted positions (4, 5) get decayed weight < pre-pivot position 0
        self.assertLess(float(weights[5].item()), float(weights[0].item()) * 0.6)

    def test_semi_opd_reverse_kl_loss_gradients_and_zero_at_match(self):
        from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits
        from tinyvllm.lora.semi_opd_distiller import semi_opd_weighted_kl_loss

        torch.manual_seed(42)
        tea_logits = torch.randn(5, 64) * 2.0
        idx_k, lp_k = compress_topk_teacher_logits(tea_logits, top_k=16)
        w = torch.tensor([1.0, 1.0, 2.5, 0.5, 0.5])

        same_stu = tea_logits.clone().requires_grad_(True)
        loss_zero = semi_opd_weighted_kl_loss(same_stu, idx_k, lp_k, token_weights=w, reverse_kl_ratio=0.5)
        self.assertLess(float(loss_zero.item()), 1e-4)

        diff_stu = (torch.randn(5, 64) * 2.0).requires_grad_(True)
        loss_pos = semi_opd_weighted_kl_loss(diff_stu, idx_k, lp_k, token_weights=w, reverse_kl_ratio=0.5)
        self.assertGreater(float(loss_pos.item()), 0.2)
        loss_pos.backward()
        self.assertIsNotNone(diff_stu.grad)


if __name__ == "__main__":
    unittest.main()
