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


class SliceCompactionAndDeltaTests(unittest.TestCase):
    def test_qr_svd_compaction_achieves_eckart_young_optimum_and_preserves_hot_slice(self):
        from tinyvllm.lora.slice_compaction_and_delta import compact_oldest_slices_qr_svd

        torch.manual_seed(123)
        r_total = 12
        alpha = 24.0
        scale = alpha / r_total
        a_mat = torch.randn(r_total, 48)
        b_mat = torch.randn(32, r_total)
        positions = [1] * 4 + [2] * 4 + [3] * 4

        ad = {
            "model.layers.0.self_attn.q_proj.adapter_a": a_mat,
            "model.layers.0.self_attn.q_proj.adapter_b": b_mat,
        }

        exact_same = compact_oldest_slices_qr_svd(
            ad, alpha=alpha, rank=r_total, rank_positions=positions, compact_up_to_pos=2, target_old_rank=8
        )
        dw_orig_old = scale * (b_mat[:, :8] @ a_mat[:8, :])
        s_new = exact_same["alpha"] / exact_same["rank"]
        dw_rebuilt_old = s_new * (
            exact_same["adapter"]["model.layers.0.self_attn.q_proj.adapter_b"][:, :8]
            @ exact_same["adapter"]["model.layers.0.self_attn.q_proj.adapter_a"][:8, :]
        )
        self.assertTrue(torch.allclose(dw_orig_old, dw_rebuilt_old, atol=1e-4))

        comp_r4 = compact_oldest_slices_qr_svd(
            ad, alpha=alpha, rank=r_total, rank_positions=positions, compact_up_to_pos=2, target_old_rank=4
        )
        self.assertEqual(comp_r4["rank"], 8)
        self.assertEqual(comp_r4["rank_positions"], [2, 2, 2, 2, 3, 3, 3, 3])

        s_c4 = comp_r4["alpha"] / comp_r4["rank"]
        a_c4 = comp_r4["adapter"]["model.layers.0.self_attn.q_proj.adapter_a"]
        b_c4 = comp_r4["adapter"]["model.layers.0.self_attn.q_proj.adapter_b"]

        dw_svd_old = s_c4 * (b_c4[:, :4] @ a_c4[:4, :])
        err_svd = torch.linalg.norm(dw_orig_old - dw_svd_old).item()

        _u, sigmas, _vh = torch.linalg.svd(dw_orig_old, full_matrices=False)
        theoretical_min_err = torch.sqrt((sigmas[4:] ** 2).sum()).item()
        self.assertAlmostEqual(err_svd, theoretical_min_err, places=4)

        naive_trunc_old = scale * (b_mat[:, :4] @ a_mat[:4, :])
        err_naive = torch.linalg.norm(dw_orig_old - naive_trunc_old).item()
        self.assertLess(err_svd, err_naive)

        dw_orig_hot = scale * (b_mat[:, 8:] @ a_mat[8:, :])
        dw_kept_hot = s_c4 * (b_c4[:, 4:] @ a_c4[4:, :])
        self.assertTrue(torch.allclose(dw_orig_hot, dw_kept_hot, atol=1e-5))

    def test_comparative_delta_intent_detection_and_prompt_builder(self):
        from tinyvllm.lora.slice_compaction_and_delta import (
            build_dual_horizon_probe_and_synthesis_prompts,
            detect_comparative_delta_intent,
            format_dual_horizon_synthesis_prompt,
        )

        self.assertTrue(detect_comparative_delta_intent("How much faster was my 5K time from Session 1 to now?"))
        self.assertTrue(detect_comparative_delta_intent("What changed in the Redis pool cap between Day 1 and Day 2?"))
        self.assertFalse(detect_comparative_delta_intent("What is my current 5K personal best time?"))
        self.assertFalse(detect_comparative_delta_intent("Thinking back to our first chat, what was my 5K time?"))

        probes = build_dual_horizon_probe_and_synthesis_prompts("How much did my 5K time change from Session 1 to now?")
        self.assertIn("STATE_VALUE:", probes["early_probe"])
        self.assertIn("STATE_VALUE:", probes["latest_probe"])
        syn = format_dual_horizon_synthesis_prompt("How much faster?", "27:15", "25:50")
        self.assertIn("27:15", syn)
        self.assertIn("25:50", syn)


if __name__ == "__main__":
    unittest.main()
