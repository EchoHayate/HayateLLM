from __future__ import annotations

import math
import unittest
import torch

from tinyvllm.lora.neural_kv_field import exact_sufficient_stats_from_raw_kv
from tinyvllm.lora.streaming_lsm_kv_field import (
    PackedLayerWeightSlice,
    StreamingLSMWeightLayer,
    fit_batched_exp_field_chunk,
)


class TestStreamingLSMKVField(unittest.TestCase):
    def test_zero_padding_ragged_bytes_and_multi_slice_associativity(self) -> None:
        torch.manual_seed(17)
        d = 32
        # Mixed widths: Head 0 has width 8, Head 1 has width 64 -> zero padding waste!
        k0, b0, v0 = torch.randn(8, d), torch.zeros(8), torch.randn(8, d)
        k1, b1, v1 = torch.randn(64, d), torch.zeros(64), torch.randn(64, d)
        sketch = torch.randn(2, 16, d)
        sl = PackedLayerWeightSlice.from_head_lists(1, 0, 72, [k0, k1], [b0, b1], [v0, v1], sketch)
        expected_bytes = (8 + 64) * (d * 1 + 2 + d * 1 + 2 + 2) + 2 * 2 * d * 2
        self.assertEqual(sl.weight_bytes(), expected_bytes)

        # Verify multi-slice streaming associativity against monolithic KV (up to INT8 quantization ~1e-2)
        sink_k, sink_v = torch.randn(2, 4, d) * 0.5, torch.randn(2, 4, d) * 0.5
        c1_k, c1_v = torch.randn(2, 20, d) * 0.5, torch.randn(2, 20, d) * 0.5
        c2_k, c2_v = torch.randn(2, 24, d) * 0.5, torch.randn(2, 24, d) * 0.5

        layer_lsm = StreamingLSMWeightLayer(4, 2, d, sink_k, sink_v)
        s1 = PackedLayerWeightSlice.from_head_lists(1, 4, 24, [c1_k[0], c1_k[1]], [torch.zeros(20), torch.zeros(20)], [c1_v[0], c1_v[1]], sketch)
        s2 = PackedLayerWeightSlice.from_head_lists(1, 24, 48, [c2_k[0], c2_k[1]], [torch.zeros(24), torch.zeros(24)], [c2_v[0], c2_v[1]], sketch)
        layer_lsm.append_l1_slice(s1)
        layer_lsm.append_l1_slice(s2)

        q = torch.randn(2, 4, 5, d) * 0.5
        mu_lsm, ell_lsm = layer_lsm.query_field(q)

        k_mono = torch.cat([sink_k, c1_k, c2_k], dim=1)
        v_mono = torch.cat([sink_v, c1_v, c2_v], dim=1)
        mu_ref0, ell_ref0 = exact_sufficient_stats_from_raw_kv(q[0, 0], k_mono[0], v_mono[0])
        self.assertTrue(torch.allclose(mu_lsm[0, 0], mu_ref0, atol=2e-2))
        self.assertTrue(torch.allclose(ell_lsm[0, 0], ell_ref0, atol=2e-2))

    def test_l1_to_l2_weight_to_weight_compaction_and_error_circuit_breaker(self) -> None:
        torch.manual_seed(29)
        d = 32
        # Head 0: highly redundant repeated 3-cluster data across 3 streaming L1 slices!
        # Head 1: sharp incompressible orthogonal spikes across 3 streaming L1 slices!
        centers_k = torch.randn(3, d) * 1.2
        centers_v = torch.randn(3, d) * 1.2
        q_probe = torch.randn(2, 48, d)

        layer_lsm = StreamingLSMWeightLayer(4, 2, d)
        for s_i in range(3):
            k_easy = centers_k.repeat(8, 1) + 0.01 * torch.randn(24, d)
            v_easy = centers_v.repeat(8, 1) + 0.01 * torch.randn(24, d)
            k_hard = torch.randn(24, d) * 3.0
            v_hard = torch.randn(24, d) * 3.0
            sl = PackedLayerWeightSlice.from_head_lists(
                1, s_i * 24, (s_i + 1) * 24, [k_easy, k_hard], [torch.zeros(24), torch.zeros(24)], [v_easy, v_hard], q_probe
            )
            layer_lsm.append_l1_slice(sl)

        q_eval = q_probe[:, :8, :].repeat(1, 2, 1).unsqueeze(0)  # [1, 4, 8, d] -> reshape [1, 4, 8, d]
        q_eval = torch.randn(1, 4, 6, d)
        mu_before, _ = layer_lsm.query_field(q_eval)
        bytes_before = layer_lsm.total_weight_bytes()

        receipt = layer_lsm.compact_l1_slices_to_l2(merge_ratio=0.45, max_rel_error_tol=0.03, polish_steps=20)
        bytes_after = layer_lsm.total_weight_bytes()
        mu_after, _ = layer_lsm.query_field(q_eval)

        self.assertEqual(receipt["merged_slices"], 3)
        # Head 0 compresses cleanly while Head 1 triggers circuit-breaker protection!
        self.assertLess(bytes_after, bytes_before)
        self.assertGreaterEqual(int(receipt["incompressible_heads_protected"]), 1)
        self.assertTrue(torch.allclose(mu_before, mu_after, atol=8e-2))

    def test_per_window_canonical_rope_folding_invariance(self) -> None:
        from tinyvllm.lora.parametric_kv_weights import fold_inverse_rope_into_keys

        torch.manual_seed(43)
        d = 32
        half = d // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))

        def _rope_cs(pos_1d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ang = torch.outer(pos_1d.float(), inv_freq)
            emb = torch.cat([ang, ang], dim=-1)
            return emb.cos(), emb.sin()

        def _apply_rope(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
            rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
            return x * c + rot * s

        # Window at huge absolute clock E_w = 150,000
        e_w = 150000
        k_unrot = torch.randn(2, 16, d) * 0.6
        v_raw = torch.randn(2, 16, d) * 0.6
        pos_k = torch.arange(e_w - 16, e_w)
        ck, sk = _rope_cs(pos_k)
        k_rot = _apply_rope(k_unrot, ck.unsqueeze(0), sk.unsqueeze(0))

        # Fold R(-E_w) into W_K so stored weights are 100% invariant to E_w!
        c_neg, s_neg = _rope_cs(torch.tensor([-e_w]))
        k_canon = fold_inverse_rope_into_keys(k_rot, c_neg[0], s_neg[0])

        q_unrot = torch.randn(1, 4, 5, d) * 0.6
        tau = torch.arange(64, 69)  # bounded lag=64 + u
        cq_abs, sq_abs = _rope_cs(tau + e_w)
        cq_rel, sq_rel = _rope_cs(tau)
        q_abs = _apply_rope(q_unrot, cq_abs.view(1, 1, 5, d), sq_abs.view(1, 1, 5, d))
        q_rel = _apply_rope(q_unrot, cq_rel.view(1, 1, 5, d), sq_rel.view(1, 1, 5, d))

        sketch = torch.randn(2, 16, d)
        l_abs = StreamingLSMWeightLayer(4, 2, d)
        l_abs.append_l1_slice(PackedLayerWeightSlice.from_head_lists(1, e_w - 16, e_w, [k_rot[0], k_rot[1]], [torch.zeros(16), torch.zeros(16)], [v_raw[0], v_raw[1]], sketch))
        l_rel = StreamingLSMWeightLayer(4, 2, d)
        l_rel.append_l1_slice(PackedLayerWeightSlice.from_head_lists(1, 0, 16, [k_canon[0], k_canon[1]], [torch.zeros(16), torch.zeros(16)], [v_raw[0], v_raw[1]], sketch))

        mu_abs, ell_abs = l_abs.query_field(q_abs)
        mu_rel, ell_rel = l_rel.query_field(q_abs, q_states_per_slice=[q_rel])
        self.assertTrue(torch.allclose(mu_abs, mu_rel, atol=2.5e-2))
        self.assertTrue(torch.allclose(ell_abs, ell_rel, atol=2.5e-2))


if __name__ == "__main__":
    unittest.main()
