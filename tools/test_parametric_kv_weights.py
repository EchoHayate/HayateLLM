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


def _toy_rope_cos_sin(positions: torch.Tensor, head_dim: int, rope_theta: float = 1000000.0):
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim))
    freqs = torch.outer(positions.float().reshape(-1), inv_freq).view(*positions.shape, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return (x * cos) + (rot * sin)


class ParametricKVWeightsTests(unittest.TestCase):
    def test_zero_prefix_kv_pure_weights_exact_equivalence_with_local_zero_positions(self):
        from tinyvllm.lora.parametric_kv_weights import (
            ParametricSoftmaxKVBank,
            fold_inverse_rope_into_keys,
        )

        torch.manual_seed(2026)
        bsz, num_q_heads, num_kv_heads, head_dim = 2, 8, 2, 32
        group_size = num_q_heads // num_kv_heads
        pref_len, suf_len = 20, 6
        scale = 1.0 / math.sqrt(head_dim)

        # Unrotated raw Q, K, V for shared prefix (batch-broadcast) and per-item suffix
        k_pref_raw = torch.randn(1, num_kv_heads, pref_len, head_dim)
        v_pref = torch.randn(1, num_kv_heads, pref_len, head_dim)

        q_suf_raw = torch.randn(bsz, num_q_heads, suf_len, head_dim)
        k_suf_raw = torch.randn(bsz, num_kv_heads, suf_len, head_dim)
        v_suf = torch.randn(bsz, num_kv_heads, suf_len, head_dim)

        # Ground-truth Full KV Cache: prefix at pos 0..19, suffix at pos 20..25
        pos_pref = torch.arange(pref_len).view(1, 1, pref_len)
        cos_p, sin_p = _toy_rope_cos_sin(pos_pref, head_dim)
        k_pref_rot = _apply_rope(k_pref_raw, cos_p, sin_p)

        pos_suf_global = torch.arange(pref_len, pref_len + suf_len).view(1, 1, suf_len)
        cos_sg, sin_sg = _toy_rope_cos_sin(pos_suf_global, head_dim)
        q_suf_global = _apply_rope(q_suf_raw, cos_sg, sin_sg)
        k_suf_global = _apply_rope(k_suf_raw, cos_sg, sin_sg)

        k_full = torch.cat([k_pref_rot.expand(bsz, -1, -1, -1), k_suf_global], dim=2).repeat_interleave(group_size, dim=1)
        v_full = torch.cat([v_pref.expand(bsz, -1, -1, -1), v_suf], dim=2).repeat_interleave(group_size, dim=1)
        scores_full = torch.matmul(q_suf_global, k_full.transpose(-1, -2)) * scale
        causal_suf = torch.triu(torch.ones(suf_len, suf_len, dtype=torch.bool), diagonal=1)
        scores_full[:, :, :, pref_len:] = scores_full[:, :, :, pref_len:].masked_fill(causal_suf, float("-inf"))
        out_full_ref = torch.matmul(F.softmax(scores_full, dim=-1), v_full)

        # Pure-Weight Way: 0 prefix KV tokens! Suffix uses LOCAL positions 0, 1, 2, 3, 4, 5!
        cos_neg_t, sin_neg_t = _toy_rope_cos_sin(torch.tensor([-pref_len]), head_dim)
        w_k_folded = fold_inverse_rope_into_keys(k_pref_rot[0], cos_neg_t[0], sin_neg_t[0])
        w_beta = torch.zeros(num_kv_heads, pref_len)
        bank = ParametricSoftmaxKVBank(
            num_q_heads=num_q_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rank_slots=pref_len,
            init_w_k=w_k_folded,
            init_beta=w_beta,
            init_w_v=v_pref[0],
        )

        pos_suf_local = torch.arange(0, suf_len).view(1, 1, suf_len)
        cos_sl, sin_sl = _toy_rope_cos_sin(pos_suf_local, head_dim)
        q_suf_local = _apply_rope(q_suf_raw, cos_sl, sin_sl)
        k_suf_local = _apply_rope(k_suf_raw, cos_sl, sin_sl)

        pad_mask = torch.ones(bsz, suf_len, dtype=torch.long)
        out_pure_weight = bank.forward_fused_attention(
            q_suf_local,
            k_suf_local,
            v_suf,
            local_padding_mask=pad_mask,
            is_causal_local=True,
            scale=scale,
        )
        self.assertTrue(torch.allclose(out_pure_weight, out_full_ref, atol=1e-5, rtol=1e-4))

    def test_parametric_softmax_kv_bank_end_to_end_gradients(self):
        from tinyvllm.lora.parametric_kv_weights import ParametricSoftmaxKVBank

        torch.manual_seed(77)
        bank = ParametricSoftmaxKVBank(num_q_heads=8, num_kv_heads=2, head_dim=16, rank_slots=6)
        q = torch.randn(2, 8, 4, 16, requires_grad=True)
        kl = torch.randn(2, 2, 4, 16)
        vl = torch.randn(2, 2, 4, 16)
        pm = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], dtype=torch.long)

        out = bank.forward_fused_attention(q, kl, vl, local_padding_mask=pm, is_causal_local=True, scale=0.25)
        loss = (out.square()).mean()
        loss.backward()

        self.assertIsNotNone(bank.weight_k.grad)
        self.assertIsNotNone(bank.weight_beta.grad)
        self.assertIsNotNone(bank.weight_v.grad)
        self.assertGreater(float(bank.weight_k.grad.norm().item()), 0.0)
        self.assertGreater(float(bank.weight_beta.grad.norm().item()), 0.0)
        self.assertGreater(float(bank.weight_v.grad.norm().item()), 0.0)

    def test_nonuniform_head_allocator_and_continuous_key_polish_strictly_improve(self):
        from tinyvllm.lora.attention_matching_lora import compact_kv_head_attention_matching
        from tinyvllm.lora.parametric_kv_weights import (
            ParametricSoftmaxKVBank,
            allocate_nonuniform_head_budgets,
            polish_compact_kv_head_continuous,
        )

        # 1. Exact sum preservation and monotonicity of nonuniform head budget allocator
        sens = torch.tensor([[0.05, 0.10], [2.50, 0.80], [0.02, 1.90]], dtype=torch.float32)
        alloc = allocate_nonuniform_head_budgets(sens, total_slots=120, min_slots=4, max_slots=50)
        self.assertEqual(tuple(alloc.shape), (3, 2))
        self.assertEqual(int(alloc.sum().item()), 120)
        self.assertTrue((alloc >= 4).all() and (alloc <= 50).all())
        self.assertGreater(int(alloc[1, 0].item()), int(alloc[0, 0].item()) * 3)
        self.assertGreater(int(alloc[2, 1].item()), int(alloc[2, 0].item()) * 3)

        # 2. Continuous subspace polish strictly reduces out-of-sample concatenated attention error vs discrete OMP
        torch.manual_seed(314)
        head_dim = 32
        centers_k = torch.randn(12, head_dim) * 1.3
        centers_v = torch.randn(12, head_dim) * 1.1
        k_orig = centers_k.repeat_interleave(6, dim=0) + torch.randn(72, head_dim) * 0.25
        v_orig = centers_v.repeat_interleave(6, dim=0) + torch.randn(72, head_dim) * 0.25
        q_subspace = torch.randn(8, head_dim)
        q_ref = (torch.randn(256, 8) @ q_subspace) / math.sqrt(8)
        q_eval = (torch.randn(128, 8) @ q_subspace) / math.sqrt(8)
        k_fut = torch.randn(8, head_dim)
        v_fut = torch.randn(8, head_dim)

        ck_0, b_0, cv_0, _ = compact_kv_head_attention_matching(k_orig, v_orig, q_ref, budget_t=8)
        ck_p, b_p, cv_p = polish_compact_kv_head_continuous(
            k_orig, v_orig, q_ref, ck_0, b_0, cv_0, steps=50, lr=0.025
        )

        scale = 1.0 / math.sqrt(head_dim)
        sc_full = (q_eval @ torch.cat([k_orig, k_fut], dim=0).t()) * scale
        out_full = F.softmax(sc_full, dim=-1) @ torch.cat([v_orig, v_fut], dim=0)

        sc_0 = (q_eval @ torch.cat([ck_0, k_fut], dim=0).t()) * scale + torch.cat([b_0, torch.zeros(8)]).unsqueeze(0)
        out_0 = F.softmax(sc_0, dim=-1) @ torch.cat([cv_0, v_fut], dim=0)

        sc_p = (q_eval @ torch.cat([ck_p, k_fut], dim=0).t()) * scale + torch.cat([b_p, torch.zeros(8)]).unsqueeze(0)
        out_p = F.softmax(sc_p, dim=-1) @ torch.cat([cv_p, v_fut], dim=0)

        err_0 = float((torch.norm(out_0 - out_full) / torch.norm(out_full)).item())
        err_p = float((torch.norm(out_p - out_full) / torch.norm(out_full)).item())
        self.assertLess(err_p, err_0 * 0.85)

        # 3. Nonuniform active_counts inside ParametricSoftmaxKVBank
        bank_nu = ParametricSoftmaxKVBank(
            num_q_heads=8, num_kv_heads=2, head_dim=16, rank_slots=10, active_counts=[4, 10]
        )
        # Only 4 + 10 = 14 active slots counted in serialized footprint!
        expected_bytes = 14 * 16 * 2 * 2 + 14 * 4
        self.assertEqual(bank_nu.byte_footprint(), expected_bytes)

    def test_int8_per_slot_storage_halves_bytes_with_near_zero_attention_drift(self):
        from tinyvllm.lora.parametric_kv_weights import ParametricSoftmaxKVBank

        torch.manual_seed(808)
        wk = torch.randn(2, 24, 64) * 0.8
        wb = torch.randn(2, 24) * 0.5
        wv = torch.randn(2, 24, 64) * 0.8

        b16 = ParametricSoftmaxKVBank(8, 2, 64, 24, init_w_k=wk, init_beta=wb, init_w_v=wv, storage_bits=16)
        b8 = ParametricSoftmaxKVBank(8, 2, 64, 24, init_w_k=wk, init_beta=wb, init_w_v=wv, storage_bits=8)

        self.assertLess(b8.byte_footprint(), int(b16.byte_footprint() * 0.53))
        q = torch.randn(2, 8, 5, 64)
        kl = torch.randn(2, 2, 5, 64)
        vl = torch.randn(2, 2, 5, 64)
        o16 = b16.forward_fused_attention(q, kl, vl)
        o8 = b8.forward_fused_attention(q, kl, vl)
        rel_diff = float((torch.norm(o16 - o8) / torch.norm(o16)).item())
        self.assertLess(rel_diff, 0.008)


if __name__ == "__main__":
    unittest.main()
