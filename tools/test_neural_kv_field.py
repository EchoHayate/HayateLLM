from __future__ import annotations

import math
import unittest
import torch
import torch.nn.functional as F

from tinyvllm.lora.neural_kv_field import (
    AdaptiveExpNeuralKVField,
    combine_neural_field_with_live_kv,
    exact_sufficient_stats_from_raw_kv,
    fit_error_bounded_exp_field_head,
    fit_silu_mlp_field_layer,
)


class TestNeuralKVField(unittest.TestCase):
    def test_exact_associative_sufficient_statistic_identity(self) -> None:
        torch.manual_seed(7)
        bsz, h_q, h_kv, t_pref, s_live, d = 2, 8, 2, 40, 6, 32
        gqa = h_q // h_kv
        sc = 1.0 / math.sqrt(d)

        q = torch.randn(bsz, h_q, s_live, d)
        k_pref = torch.randn(h_kv, t_pref, d)
        v_pref = torch.randn(h_kv, t_pref, d)
        k_live = torch.randn(bsz, h_kv, s_live, d)
        v_live = torch.randn(bsz, h_kv, s_live, d)

        # Compute exact sufficient stats (mu, ell) per head
        mus, ells = [], []
        for b in range(bsz):
            b_m, b_l = [], []
            for hq in range(h_q):
                hkv = hq // gqa
                m_t, l_t = exact_sufficient_stats_from_raw_kv(q[b, hq], k_pref[hkv], v_pref[hkv], scale=sc)
                b_m.append(m_t)
                b_l.append(l_t)
            mus.append(torch.stack(b_m, dim=0))
            ells.append(torch.stack(b_l, dim=0))
        field_mu = torch.stack(mus, dim=0)
        field_ell = torch.stack(ells, dim=0)

        out_assoc = combine_neural_field_with_live_kv(
            q, field_mu, field_ell, k_live, v_live, is_causal_local=True, scale=sc
        )

        # Reference full concatenated causal attention [K_pref; K_live]
        kp_exp = k_pref.unsqueeze(0).expand(bsz, -1, -1, -1).repeat_interleave(gqa, dim=1)
        vp_exp = v_pref.unsqueeze(0).expand(bsz, -1, -1, -1).repeat_interleave(gqa, dim=1)
        kl_exp = k_live.repeat_interleave(gqa, dim=1)
        vl_exp = v_live.repeat_interleave(gqa, dim=1)
        k_full = torch.cat([kp_exp, kl_exp], dim=2)  # [B, H_q, T+S, D]
        v_full = torch.cat([vp_exp, vl_exp], dim=2)
        scores = torch.matmul(q, k_full.transpose(-1, -2)) * sc
        # Causal mask on the last s_live columns
        for r in range(s_live):
            scores[:, :, r, t_pref + r + 1 :] = -1.0e9
        out_ref = torch.matmul(torch.softmax(scores, dim=-1), v_full)

        self.assertTrue(torch.allclose(out_assoc, out_ref, atol=1e-5))

    def test_silu_mlp_field_and_error_bounded_adaptive_exp_field(self) -> None:
        torch.manual_seed(19)
        d = 32
        # Head 0: redundant clustered KV (4 clusters repeated -> 64 tokens)
        centers_k = torch.randn(4, d) * 1.5
        centers_v = torch.randn(4, d) * 1.5
        k_easy = centers_k.repeat(16, 1) + 0.02 * torch.randn(64, d)
        v_easy = centers_v.repeat(16, 1) + 0.02 * torch.randn(64, d)

        # Head 1: sharp random orthogonal spikes (64 independent random keys/values!)
        k_hard = torch.randn(64, d) * 2.2
        v_hard = torch.randn(64, d) * 2.0

        q_tr = torch.randn(96, d)
        q_val = torch.randn(48, d)

        ck_e, b_e, cv_e, err_e = fit_error_bounded_exp_field_head(
            k_easy, v_easy, q_tr, q_val, rel_error_tol=0.02, candidate_ratios=(0.12, 0.25, 0.50, 0.75), polish_steps=20
        )
        ck_h, b_h, cv_h, err_h = fit_error_bounded_exp_field_head(
            k_hard, v_hard, q_tr, q_val, rel_error_tol=0.02, candidate_ratios=(0.12, 0.25, 0.50, 0.75), polish_steps=20
        )
        # Easy head stops at minimal 12% width; hard head automatically widens to meet tolerance!
        self.assertLess(ck_e.shape[0], ck_h.shape[0])

        exp_field = AdaptiveExpNeuralKVField(4, 2, d, [ck_e, ck_h], [b_e, b_h], [cv_e, cv_h], storage_bits=8)
        q_test = torch.randn(2, 4, 3, d)
        mu_e, ell_e = exp_field.query_field(q_test)
        self.assertEqual(tuple(mu_e.shape), (2, 4, 3, d))
        self.assertEqual(tuple(ell_e.shape), (2, 4, 3, 1))

        # Also verify pure SiLU MLP field fits cleanly
        cos0 = torch.ones(d)
        sin0 = torch.zeros(d)
        k_pair = torch.stack([k_easy, k_hard], dim=0)
        v_pair = torch.stack([v_easy, v_hard], dim=0)
        q_pair = torch.stack([q_tr, q_tr], dim=0)
        mlp_field = fit_silu_mlp_field_layer(
            k_pair, v_pair, q_pair, cos0, sin0, num_q_heads=4, hidden_width=64, steps=60, lr=1e-2
        )
        mu_m, ell_m = mlp_field.query_field(q_test)
        self.assertEqual(tuple(mu_m.shape), (2, 4, 3, d))
        self.assertFalse(bool(torch.isnan(mu_m).any()))


if __name__ == "__main__":
    unittest.main()
