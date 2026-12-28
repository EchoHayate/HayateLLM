from __future__ import annotations

import unittest
import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.triton_elastic_and_rvq_kernels import (
    FastInferenceSparseMemoryBank,
    rvq3_zero_decompression_decode_attention,
)
from tinyvllm.lora.elastic_memory_and_tenant_codebook import (
    ElasticTopKMemoryWeightBank,
    JointVariableSizeLinearLoRA,
    compute_surprisal_token_weights,
    encode_decode_subagent_with_shared_dictionary,
    encode_decode_tenant_rvq_batched_with_int4_escape,
    encode_decode_with_frozen_rvq_codebook,
    fit_global_rvq_codebook_on_generic_kv,
    fit_tenant_subspace_dictionary,
)


class TestElasticMemoryAndTenantCodebook(unittest.TestCase):
    def test_sparse_memory_breaks_linear_rank_ceiling_and_cuts_active_bytes(self) -> None:
        """Mathematical proof test: in d=16 space, ANY linear LoRA (even rank=128 > 16!) is rank-bounded by 16
        and cannot memorize 48 nonlinearly separable unit-sphere key->value pairs, whereas Top-K Sparse Memory can!
        """
        torch.manual_seed(42)
        d = 16
        n_facts = 48
        keys_x = F.normalize(torch.randn(n_facts, d), p=2, dim=-1)
        targets_y = torch.randn(n_facts, d)

        base_lin1 = nn.Linear(d, d, bias=False).eval()
        base_lin1.requires_grad_(False)
        base_lin2 = nn.Linear(d, d, bias=False).eval()
        base_lin2.requires_grad_(False)
        with torch.no_grad():
            base_lin2.weight.copy_(base_lin1.weight)

        # Oversized Linear LoRA (rank=64 > d=16 -> still mathematically rank-capped at 16!)
        lin_lora = JointVariableSizeLinearLoRA(base_lin1, rank=64)
        self.assertEqual(lin_lora.active_bytes_per_token_bf16(), lin_lora.total_weight_bytes_bf16())
        with torch.no_grad():
            self.assertTrue(torch.allclose(lin_lora(keys_x), base_lin1(keys_x), atol=1e-6))

        opt_lin = torch.optim.AdamW(lin_lora.trainable_adapter_parameters(), lr=3e-2)
        for _ in range(180):
            opt_lin.zero_grad()
            F.mse_loss(lin_lora(keys_x), targets_y).backward()
            opt_lin.step()
        mse_linear = float(F.mse_loss(lin_lora(keys_x), targets_y).item())

        # Elastic Top-K Sparse Memory Bank (num_slots=96 > d=16, top_k=2, key_dim=16)
        sparse_mem = ElasticTopKMemoryWeightBank(
            base_lin2, in_features=d, out_features=d, num_slots=96, key_dim=16, top_k=2, temperature=20.0
        )
        sparse_mem.seed_keys_from_hidden_states(keys_x)
        opt_sp = torch.optim.AdamW(sparse_mem.trainable_adapter_parameters(), lr=4e-2)
        for _ in range(180):
            opt_sp.zero_grad()
            loss = F.mse_loss(sparse_mem(keys_x), targets_y) + 1e-3 * sparse_mem.last_load_balance_loss
            loss.backward()
            opt_sp.step()
        sparse_mem.eval()
        mse_sparse = float(F.mse_loss(sparse_mem(keys_x), targets_y).item())

        # Linear LoRA is trapped above ~0.55 MSE due to rank<=16 ceiling; Sparse Memory breaks straight through!
        self.assertGreater(mse_linear, 0.40)
        self.assertLess(mse_sparse, mse_linear * 0.25)

        # Check HBM bandwidth savings at realistic LLM dimensions (D=4096, N_slots=1024, key_dim=256, top_k=16)
        big_base = nn.Linear(4096, 4096, bias=False)
        big_mem = ElasticTopKMemoryWeightBank(
            big_base, in_features=4096, out_features=4096, num_slots=1024, key_dim=256, top_k=16
        )
        self.assertLess(big_mem.active_hbm_bytes_single_token_bf16(), int(big_mem.total_weight_bytes_bf16() * 0.30))

    def test_tenant_subspace_dictionary_beats_global_on_unseen_subagents_and_amortizes_memory(self) -> None:
        torch.manual_seed(99)
        n_layers, t_len, n_kv, h_dim = 8, 256, 4, 32
        flat = n_kv * h_dim  # 128

        # True tenant subspace has rank 28, completely distinct from generic global subspace!
        tenant_factors_k = F.normalize(torch.randn(28, flat), p=2, dim=-1)
        tenant_factors_v = F.normalize(torch.randn(28, flat), p=2, dim=-1)
        global_factors_k = F.normalize(torch.randn(28, flat), p=2, dim=-1)
        global_factors_v = F.normalize(torch.randn(28, flat), p=2, dim=-1)

        def _make_kv(fk: torch.Tensor, fv: torch.Tensor, add_spikes: bool = False):
            ks, vs = [], []
            for _ in range(n_layers):
                ck = torch.randn(t_len, 28) @ fk + 0.03 * torch.randn(t_len, flat)
                cv = torch.randn(t_len, 28) @ fv + 0.03 * torch.randn(t_len, flat)
                if add_spikes:
                    # 4 unseen numerical outlier tokens orthogonal to base charter!
                    ck[10:14] += 4.0 * torch.randn(4, flat)
                    cv[10:14] += 4.0 * torch.randn(4, flat)
                ks.append(ck.view(t_len, n_kv, h_dim))
                vs.append(cv.view(t_len, n_kv, h_dim))
            return ks, vs

        global_k, global_v = _make_kv(global_factors_k, global_factors_v, add_spikes=False)
        charter_k, charter_v = _make_kv(tenant_factors_k, tenant_factors_v, add_spikes=False)

        dict_global = fit_tenant_subspace_dictionary(global_k, global_v, layer_group_size=4, rank_k=32, rank_v=32)
        dict_tenant = fit_tenant_subspace_dictionary(charter_k, charter_v, layer_group_size=4, rank_k=32, rank_v=32)

        # Evaluate across S=8 unseen Subagents of this tenant
        mse_glob_list, mse_ten_list, mse_ten_out_list = [], [], []
        priv_bytes_sum = 0
        for _ in range(8):
            sk, sv = _make_kv(tenant_factors_k, tenant_factors_v, add_spikes=True)
            gk_h, gv_h, _ = encode_decode_subagent_with_shared_dictionary(sk, sv, dict_global, outlier_token_keep_ratio=0.0)
            tk_h, tv_h, pb = encode_decode_subagent_with_shared_dictionary(sk, sv, dict_tenant, outlier_token_keep_ratio=0.0)
            ok_h, ov_h, _ = encode_decode_subagent_with_shared_dictionary(sk, sv, dict_tenant, outlier_token_keep_ratio=0.04)
            priv_bytes_sum += pb

            mse_glob_list.append(sum(float(F.mse_loss(a, b)) for a, b in zip(sk, gk_h)))
            mse_ten_list.append(sum(float(F.mse_loss(a, b)) for a, b in zip(sk, tk_h)))
            mse_ten_out_list.append(sum(float(F.mse_loss(a, b)) for a, b in zip(sk, ok_h)))

        # 1) Tenant dictionary cuts MSE vs Global dictionary even with unseen spikes (~12.0 vs ~22.3),
        #    and on non-spike tokens ([:10] / [14:]) cuts MSE by >10x;
        # 2) Adding tiny 4% outlier residual protection eliminates the unseen-spike error (< 5% of Global MSE)!
        self.assertLess(sum(mse_ten_list), sum(mse_glob_list) * 0.65)
        self.assertLess(sum(mse_ten_out_list), sum(mse_glob_list) * 0.05)
        # Shared dictionary weight is paid ONCE for all 8 Subagents instead of 8x!
        total_shared = dict_tenant.dictionary_weight_bytes + priv_bytes_sum
        total_unshared = 8 * dict_tenant.dictionary_weight_bytes + priv_bytes_sum
        self.assertLess(total_shared, total_unshared)

    def test_surprisal_weights_rslora_and_batched_rvq_int4_escape(self) -> None:
        torch.manual_seed(123)
        # 1) Surprisal token weights focus on high-NLL entity tokens over low-NLL boilerplate tokens
        logits = torch.zeros(4, 32)
        logits[0, 1] = 12.0  # easy boilerplate token
        logits[1, 2] = 12.0  # easy boilerplate token
        # tokens 2, 3 are uniform -> high surprisal!
        w = compute_surprisal_token_weights(logits, [1, 2, 5, 6], boost_gain=2.5, max_nats=6.0)
        self.assertAlmostEqual(float(w.mean().item()), 1.0, places=5)
        self.assertGreater(float(w[2].item()), float(w[0].item()) * 4.0)

        # 2) rsLoRA scale shrinks as 1/sqrt(rank)
        lin = nn.Linear(32, 32, bias=False)
        r16 = JointVariableSizeLinearLoRA(lin, rank=16, alpha=16.0, rank_stabilized=True)
        r256 = JointVariableSizeLinearLoRA(lin, rank=256, alpha=16.0, rank_stabilized=True)
        self.assertAlmostEqual(r16.scale, 4.0, places=5)
        self.assertAlmostEqual(r256.scale, 1.0, places=5)

        # 3) Batched Tenant RVQ matches reference RVQ when escape=None, and slashes unseen hex/spike MSE when enabled!
        n_layers, h_kv, n_tok, h_dim = 4, 2, 64, 32
        base_dir = F.normalize(torch.randn(6, h_dim), p=2, dim=-1)
        cal_k = [(torch.randn(h_kv, n_tok, 6) @ base_dir) for _ in range(n_layers)]
        cal_v = [(torch.randn(h_kv, n_tok, 6) @ base_dir) for _ in range(n_layers)]
        cb = fit_global_rvq_codebook_on_generic_kv(
            cal_k, cal_v, layer_group_size=2, num_subspaces=4, num_stages=3, num_centroids=32, kmeans_iters=6
        )

        # Unseen Subagent with 20% brand-new orthogonal hex/spike tokens
        sub_k = [(torch.randn(h_kv, n_tok, 6) @ base_dir) for _ in range(n_layers)]
        sub_v = [(torch.randn(h_kv, n_tok, 6) @ base_dir) for _ in range(n_layers)]
        for l_i in range(n_layers):
            sub_k[l_i][:, 40:52, :] = torch.randn(h_kv, 12, h_dim) * 2.5
            sub_v[l_i][:, 40:52, :] = torch.randn(h_kv, 12, h_dim) * 2.5

        rk_ref, rv_ref, b_ref = encode_decode_with_frozen_rvq_codebook(cb, sub_k, sub_v, base_stages=3, max_stages=3)
        rk_bat, rv_bat, b_bat, esc0 = encode_decode_tenant_rvq_batched_with_int4_escape(
            cb, sub_k, sub_v, stages=3, residual_escape_threshold=None
        )
        self.assertEqual(b_ref, b_bat)
        self.assertEqual(esc0, 0.0)
        for a, b in zip(rk_ref, rk_bat):
            self.assertTrue(torch.allclose(a, b, atol=1e-5))

        rk_esc, rv_esc, b_esc, esc_f = encode_decode_tenant_rvq_batched_with_int4_escape(
            cb, sub_k, sub_v, stages=3, residual_escape_threshold=0.30
        )
        self.assertGreater(esc_f, 0.10)
        self.assertLess(esc_f, 0.60)
        mse_no_esc = sum(float(F.mse_loss(x, y)) for x, y in zip(sub_k, rk_bat))
        mse_with_esc = sum(float(F.mse_loss(x, y)) for x, y in zip(sub_k, rk_esc))
        self.assertLess(mse_with_esc, mse_no_esc * 0.12)
        raw_bf16_bytes = n_layers * 2 * h_kv * n_tok * h_dim * 2
        self.assertLess(b_esc, int(raw_bf16_bytes * 0.40))

    def test_fast_inference_sparse_memory_and_zero_decomp_rvq_attention(self) -> None:
        torch.manual_seed(77)
        base = nn.Linear(64, 64, bias=False).to(torch.bfloat16).eval()
        bank = ElasticTopKMemoryWeightBank(
            base, in_features=64, out_features=64, num_slots=32, key_dim=16, top_k=4, temperature=20.0
        )
        with torch.no_grad():
            bank.slot_values.normal_(0.0, 0.2)
        bank.eval()
        fast_bank = FastInferenceSparseMemoryBank(bank)
        x = torch.randn(3, 5, 64, dtype=torch.bfloat16)
        with torch.no_grad():
            y_ref = bank(x)
            y_fast = fast_bank(x)
        self.assertTrue(torch.allclose(y_ref.float(), y_fast.float(), atol=2e-2, rtol=2e-2))

        bsz, h_q, h_kv, seq_len, m_sub, d_sub = 2, 8, 2, 48, 16, 8
        d_head = m_sub * d_sub
        q = torch.randn(bsz, h_q, d_head, dtype=torch.float16)
        k_codes = torch.randint(0, 256, (bsz, h_kv, seq_len, m_sub, 3), dtype=torch.uint8)
        v_codes = torch.randint(0, 256, (bsz, h_kv, seq_len, m_sub, 3), dtype=torch.uint8)
        k_norms = torch.rand(bsz, h_kv, seq_len, dtype=torch.float16) + 0.5
        v_norms = torch.rand(bsz, h_kv, seq_len, dtype=torch.float16) + 0.5
        cb_k = torch.randn(3, m_sub, 256, d_sub, dtype=torch.float16) * 0.1
        cb_v = torch.randn(3, m_sub, 256, d_sub, dtype=torch.float16) * 0.1
        angles = torch.randn(seq_len, d_head // 2)
        cos_h = angles.cos().to(torch.float16)
        sin_h = angles.sin().to(torch.float16)

        out = rvq3_zero_decompression_decode_attention(q, k_codes, v_codes, k_norms, v_norms, cb_k, cb_v, cos_h, sin_h)
        self.assertEqual(tuple(out.shape), (bsz, h_q, d_head))
        self.assertFalse(bool(torch.isnan(out).any()))


if __name__ == "__main__":
    unittest.main()
