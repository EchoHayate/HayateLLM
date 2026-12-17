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


class SurpriseNeedleHybridTests(unittest.TestCase):
    def test_surprise_selector_retains_high_entropy_needle_and_section_header_within_budget(self):
        from tinyvllm.lora.surprise_needle_hybrid import select_surprise_needle_lines_from_scores

        lines = [
            "[Session 4 | Date: 19 July 2023]",
            "Caroline: Hey how has your week been going so far?",
            "Melanie: Pretty normal week, just doing routine errands around town.",
            "Caroline: I adopted a rescue greyhound named Zephyr742 for $485!",
            "Melanie: Oh wow that is wonderful news, congratulations to you both!",
            "Caroline: Yeah we walked around the neighborhood all afternoon.",
            "Melanie: Let us catch up again soon whenever you have free time.",
            "Caroline: Sounds great talk to you later this weekend!",
        ]
        tids = [[i] * 8 for i in range(len(lines))]
        surps = [
            torch.tensor([1.2] * 8),
            torch.tensor([0.3] * 8),
            torch.tensor([0.4] * 8),
            torch.tensor([0.5, 0.6, 8.9, 9.4, 7.8, 8.2, 6.5, 0.4]),
            torch.tensor([0.3] * 8),
            torch.tensor([0.4] * 8),
            torch.tensor([0.3] * 8),
            torch.tensor([0.3] * 8),
        ]
        sel = select_surprise_needle_lines_from_scores(lines, tids, surps, budget_ratio=0.30, peak_k=4)
        self.assertEqual(sel.retained_line_indices, (0, 3))
        self.assertIn("19 July 2023", sel.retained_text)
        self.assertIn("Zephyr742", sel.retained_text)
        self.assertLessEqual(sel.token_keep_ratio, 0.30)

    def test_self_information_nats_assigns_higher_surprise_to_improbable_token(self):
        from tinyvllm.lora.surprise_needle_hybrid import compute_token_self_information_nats

        logits = torch.tensor([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
        labels = torch.tensor([0, 2])
        surp = compute_token_self_information_nats(logits, labels)
        self.assertEqual(tuple(surp.shape), (3,))
        self.assertEqual(float(surp[0].item()), 0.0)
        self.assertLess(float(surp[1].item()), 0.01)
        self.assertGreater(float(surp[2].item()), 9.0)


if __name__ == "__main__":
    unittest.main()
