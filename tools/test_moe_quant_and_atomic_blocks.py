from __future__ import annotations

import os
import sys
import types
import unittest
import torch
from torch import nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if "tinyvllm" not in sys.modules:
    _pkg = types.ModuleType("tinyvllm")
    _pkg.__path__ = [os.path.join(_REPO_ROOT, "tinyvllm")]
    sys.modules["tinyvllm"] = _pkg


class MoeQuantAndAtomicBlocksTests(unittest.TestCase):
    def test_shared_swiglu_moe_bypass_zero_init_and_causal_slice_concat_exactness(self):
        from tinyvllm.lora import SharedSwiGLUMoEBypass, concat_moe_swiglu_slices

        torch.manual_seed(11)
        base_moe = nn.Linear(16, 16, bias=False)
        x = torch.randn(3, 4, 16)

        w0 = SharedSwiGLUMoEBypass(base_moe, hidden_size=16, rank=4)
        self.assertTrue(torch.equal(w0(x), base_moe(x)))

        nn.init.normal_(w0.w_down, std=0.1)
        s1 = w0.export_slice_state()
        out_s1_direct = w0(x)

        w2 = SharedSwiGLUMoEBypass(base_moe, hidden_size=16, rank=4, frozen_parent_state=s1)
        nn.init.normal_(w2.w_down, std=0.1)
        s2 = w2.export_slice_state()
        out_s12_direct = w2(x)

        merged = concat_moe_swiglu_slices(s1, [1] * 4, s2, [2] * 4)
        w_m1 = SharedSwiGLUMoEBypass(
            base_moe, hidden_size=16, rank=8, alpha=16.0, active_max_pos=1, rank_positions=merged["rank_positions"]
        )
        w_m2 = SharedSwiGLUMoEBypass(
            base_moe, hidden_size=16, rank=8, alpha=16.0, active_max_pos=2, rank_positions=merged["rank_positions"]
        )
        with torch.no_grad():
            for wm in (w_m1, w_m2):
                wm.w_gate.copy_(merged["w_gate"])
                wm.w_up.copy_(merged["w_up"])
                wm.w_down.copy_(merged["w_down"])

        self.assertTrue(torch.allclose(w_m1(x), out_s1_direct, atol=1e-5))
        self.assertTrue(torch.allclose(w_m2(x), out_s12_direct, atol=1e-5))

    def test_atomic_block_selector_preserves_entire_markdown_table_intact(self):
        from tinyvllm.lora import select_atomic_blocks_from_surprises, split_document_into_atomic_blocks

        doc = (
            "SECTION 1. GENERAL INTRO\nThis policy applies to all routine vendor workflows across departments.\n\n"
            "  Regimen | R1 | R2 | R3 | R4\n"
            "  --------|----|----|----|---\n"
            "  CEFEPIME | 2000 | 1000 | 500 | 250\n"
            "  PIPTAZO  | 4500 | 3375 | 2250 | 1125\n"
            "  DAPTO    | 700  | 500  | 350  | 250\n\n"
            "SECTION 3. BOILERPLATE CLOSING\nAll reviewers should sign and archive records promptly."
        )
        blks = split_document_into_atomic_blocks(doc)
        self.assertEqual(len(blks), 3)
        tids = [[1] * 20, [2] * 30, [3] * 20]
        surps = [torch.tensor([0.5] * 20), torch.tensor([7.5] * 10 + [1.2] * 20), torch.tensor([0.4] * 20)]
        sel = select_atomic_blocks_from_surprises(blks, tids, surps, budget_ratio=0.50, peak_k=6)
        self.assertEqual(sel.retained_block_indices, (1,))
        self.assertIn("CEFEPIME", sel.retained_text)
        self.assertIn("PIPTAZO", sel.retained_text)
        self.assertIn("DAPTO", sel.retained_text)

    def test_w8a16_per_channel_quantization_halves_bytes_with_high_snr(self):
        from tinyvllm.lora import quantize_linear_weight_w8a16_per_channel

        torch.manual_seed(99)
        w = (torch.randn(64, 128) * 0.05).to(torch.bfloat16)
        w_q, q_bytes = quantize_linear_weight_w8a16_per_channel(w)
        bf16_bytes = w.numel() * 2
        self.assertLess(q_bytes, bf16_bytes * 0.55)
        rel_err = (w.float() - w_q.float()).norm() / w.float().norm()
        self.assertLess(float(rel_err.item()), 0.02)


if __name__ == "__main__":
    unittest.main()
