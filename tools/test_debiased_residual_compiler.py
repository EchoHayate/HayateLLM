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


class DebiasedResidualCompilerTests(unittest.TestCase):
    def test_orthogonal_row_projection_eliminates_overlap_with_primary_slice(self):
        from tinyvllm.lora.debiased_residual_compiler import (
            compute_orthonormal_row_basis,
            project_adapter_a_orthogonal,
        )

        torch.manual_seed(42)
        base_adapter = {
            "model.layers.0.self_attn.q_proj.adapter_a": torch.randn(8, 32),
            "model.layers.0.self_attn.q_proj.adapter_b": torch.randn(24, 8),
            "model.layers.0.mlp.down_proj.adapter_a": torch.randn(8, 64),
            "model.layers.0.mlp.down_proj.adapter_b": torch.randn(32, 8),
        }
        bases = compute_orthonormal_row_basis(base_adapter)
        err_a_q = torch.randn(4, 32)
        err_a_m = torch.randn(4, 64)

        proj_q = project_adapter_a_orthogonal(err_a_q, bases["model.layers.0.self_attn.q_proj"])
        proj_m = project_adapter_a_orthogonal(err_a_m, bases["model.layers.0.mlp.down_proj"])

        dot_q = proj_q @ base_adapter["model.layers.0.self_attn.q_proj.adapter_a"].t()
        dot_m = proj_m @ base_adapter["model.layers.0.mlp.down_proj.adapter_a"].t()
        self.assertLess(float(dot_q.abs().max().item()), 1e-5)
        self.assertLess(float(dot_m.abs().max().item()), 1e-5)
        self.assertGreater(float(proj_q.norm().item()), 0.1)

    def test_prior_logit_drift_and_inplace_debiasing_cancel_unconditional_shift(self):
        from tinyvllm.lora.debiased_residual_compiler import (
            apply_logit_debiasing,
            compute_prior_logit_drift,
        )

        base_shell_logits = torch.tensor([[1.0, 2.0, 0.5, -1.0], [0.5, 1.5, 0.0, -0.5]])
        constant_bias = torch.tensor([0.0, 3.5, -1.2, 0.4])
        adapted_shell_logits = base_shell_logits + constant_bias.unsqueeze(0)

        drift = compute_prior_logit_drift(base_shell_logits, adapted_shell_logits)
        self.assertTrue(torch.allclose(drift, constant_bias, atol=1e-6))

        query_logits = torch.tensor([[2.0, 5.5, -0.2, 0.4]])
        calibrated = apply_logit_debiasing(query_logits, drift, beta=1.0)
        expected = torch.tensor([[2.0, 2.0, 1.0, 0.0]])
        self.assertTrue(torch.allclose(calibrated, expected, atol=1e-6))

    def test_blind_errata_micro_index_stores_only_failed_probes_and_retrieves_topk(self):
        from tinyvllm.lora.debiased_residual_compiler import BlindErrataMicroIndex

        probes = [
            {
                "question": "When did Melanie run the charity race?",
                "teacher_answer": "May 21, 2023",
                "student_correct": True,
                "errata_line": "[2023-05-21] Melanie ran the charity race on May 21, 2023.",
            },
            {
                "question": "Where did Caroline go camping in June?",
                "teacher_answer": "Blue Ridge Park",
                "student_correct": False,
                "errata_line": "[2023-06-14] Caroline went camping at Blue Ridge Park.",
            },
            {
                "question": "What instrument did Melanie buy on July 8?",
                "teacher_answer": "acoustic guitar",
                "student_correct": False,
                "errata_line": "[2023-07-08] Melanie bought an acoustic guitar.",
            },
        ]
        embs = torch.tensor([
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ])
        idx = BlindErrataMicroIndex.from_self_audit_records(probes, embs)
        self.assertEqual(idx.total_probes, 3)
        self.assertEqual(idx.mastered_dropped_count, 1)
        self.assertEqual(len(idx.errata_lines), 2)
        self.assertNotIn("charity race", " ".join(idx.errata_lines))

        hits = idx.retrieve_topk(torch.tensor([0.05, 0.98, 0.02]), top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertIn("Blue Ridge Park", hits[0])


if __name__ == "__main__":
    unittest.main()
