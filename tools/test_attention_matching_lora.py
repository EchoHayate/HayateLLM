from __future__ import annotations

import math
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


class AttentionMatchingLoRATests(unittest.TestCase):
    def test_attention_matching_preserves_concatenated_mass_and_beats_naive_eviction(self):
        from tinyvllm.lora.attention_matching_lora import compact_kv_head_attention_matching

        torch.manual_seed(123)
        head_dim = 32
        num_clusters = 6
        tokens_per_cluster = 12
        total_t = num_clusters * tokens_per_cluster

        # Construct clustered keys/values (realistic redundant long-context KV structure)
        centers_k = torch.randn(num_clusters, head_dim) * 1.4
        centers_v = torch.randn(num_clusters, head_dim) * 1.2
        k_orig = centers_k.repeat_interleave(tokens_per_cluster, dim=0) + torch.randn(total_t, head_dim) * 0.12
        v_orig = centers_v.repeat_interleave(tokens_per_cluster, dim=0) + torch.randn(total_t, head_dim) * 0.12

        q_train = torch.randn(96, head_dim)
        q_test = torch.randn(48, head_dim)
        k_future = torch.randn(10, head_dim)
        v_future = torch.randn(10, head_dim)

        c_k, beta, c_v, sel_idx = compact_kv_head_attention_matching(
            k_orig,
            v_orig,
            q_train,
            budget_t=8,
            ridge_v=1e-3,
        )
        self.assertEqual(tuple(c_k.shape), (8, head_dim))
        self.assertEqual(tuple(beta.shape), (8,))
        self.assertEqual(tuple(c_v.shape), (8, head_dim))
        self.assertEqual(len(sel_idx), 8)

        scale = 1.0 / math.sqrt(head_dim)
        # Ground-truth full KV concatenated with future uncompacted KV
        scores_full = (q_test @ torch.cat([k_orig, k_future], dim=0).t()) * scale
        out_full = F.softmax(scores_full, dim=-1) @ torch.cat([v_orig, v_future], dim=0)

        # Naive top-t eviction (beta = 0, original V_S — i.e. SnapKV/H2O without AM mass/value fitting)
        scores_naive = (q_test @ torch.cat([k_orig[sel_idx], k_future], dim=0).t()) * scale
        out_naive = F.softmax(scores_naive, dim=-1) @ torch.cat([v_orig[sel_idx], v_future], dim=0)

        # Attention Matching (with learned scalar mass bias beta + OLS-fitted C_v)
        bias_cat = torch.cat([beta, torch.zeros(k_future.shape[0])], dim=0).unsqueeze(0)
        scores_am = (q_test @ torch.cat([c_k, k_future], dim=0).t()) * scale + bias_cat
        out_am = F.softmax(scores_am, dim=-1) @ torch.cat([c_v, v_future], dim=0)

        err_naive = torch.norm(out_naive - out_full) / torch.norm(out_full)
        err_am = torch.norm(out_am - out_full) / torch.norm(out_full)
        self.assertLess(float(err_am.item()), float(err_naive.item()) * 0.35)

    def test_repeat_prefill_spans_and_4d_gqa_bias_mask(self):
        from tinyvllm.lora.attention_matching_lora import (
            build_am_4d_causal_bias_mask,
            build_repeat_prefill_sequence,
        )

        seq, spans = build_repeat_prefill_sequence(
            sink_ids=[151644, 872, 198],
            context_ids=[10, 20, 30, 40, 50],
            repeat_bridge_ids=[99, 100],
        )
        s0, c0, c1, r0, r1 = (
            spans["sink_end"],
            spans["ctx_start"],
            spans["ctx_end"],
            spans["rep_start"],
            spans["rep_end"],
        )
        self.assertEqual(seq[:s0], [151644, 872, 198])
        self.assertEqual(seq[c0:c1], [10, 20, 30, 40, 50])
        self.assertEqual(seq[r0:r1], [10, 20, 30, 40, 50])
        self.assertEqual(spans["logical_prefix_len"], 8)

        # GQA: num_kv_heads=2, num_q_heads=8 (group=4), sink=3, compact_t=4, new_q=5
        beta_kv = torch.tensor([[1.2, 0.5, 0.8, 1.5], [0.3, 2.0, 0.7, 1.1]])
        pad_mask = torch.tensor([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
        mask4d = build_am_4d_causal_bias_mask(
            beta_per_kv_head=beta_kv,
            num_sink_tokens=3,
            num_q_heads=8,
            query_padding_mask=pad_mask,
            dtype=torch.float32,
        )
        self.assertEqual(tuple(mask4d.shape), (2, 8, 5, 3 + 4 + 5))
        # Sink columns have 0 bias
        self.assertAlmostEqual(float(mask4d[1, 0, 0, 0].item()), 0.0, places=5)
        # Compacted columns have exact GQA-expanded beta
        self.assertAlmostEqual(float(mask4d[1, 0, 0, 3].item()), 1.2, places=5)
        self.assertAlmostEqual(float(mask4d[1, 3, 0, 3].item()), 1.2, places=5)
        self.assertAlmostEqual(float(mask4d[1, 4, 0, 4].item()), 2.0, places=5)
        # Batch 0 first query token is left-padded (pad_mask[0, 0] == 0), so future queries must mask column 3+4+0
        self.assertTrue(mask4d[0, 0, 2, 7] < -1e4)
        # Causal future mask: query pos 1 cannot attend to query pos 3 (col 7 + 3 = 10)
        self.assertTrue(mask4d[1, 0, 1, 10] < -1e4)


if __name__ == "__main__":
    unittest.main()
