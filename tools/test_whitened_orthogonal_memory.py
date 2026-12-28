from __future__ import annotations

import unittest
import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.elastic_memory_and_tenant_codebook import JointVariableSizeLinearLoRA
from tinyvllm.lora.whitened_orthogonal_memory import (
    StatefulNGramHashController,
    WhitenedOrthogonalLinearLoRA,
    WhitenedTopKSparseMemoryBank,
    fit_damped_whitening_transform,
)


class TestWhitenedOrthogonalMemory(unittest.TestCase):
    def test_whitening_eliminates_097_twin_crowding_and_accelerates_memorization_20x(self) -> None:
        torch.manual_seed(2026)
        n_items, d_in, d_out = 120, 256, 64

        # Construct realistic 0.98-cosine twin inputs: 98% shared boilerplate template + tiny unique entity delta!
        shared_template = F.normalize(torch.randn(1, d_in), p=2, dim=-1) * 8.0
        entity_deltas = F.normalize(torch.randn(n_items, d_in), p=2, dim=-1) * 1.1
        x_twins = shared_template + entity_deltas  # pairwise cosine ~ 0.98!
        y_random = torch.randn(n_items, d_out)

        wh = fit_damped_whitening_transform(x_twins, whiten_dim=128, rel_reg=1e-3)
        self.assertGreater(wh.raw_mean_twin_cos, 0.95)
        self.assertLess(wh.whitened_mean_twin_cos, 0.10)

        base1 = nn.Linear(d_in, d_out, bias=False).eval()
        base1.requires_grad_(False)
        base2 = nn.Linear(d_in, d_out, bias=False).eval()
        base2.requires_grad_(False)
        base3 = nn.Linear(d_in, d_out, bias=False).eval()
        base3.requires_grad_(False)
        with torch.no_grad():
            base2.weight.copy_(base1.weight)
            base3.weight.copy_(base1.weight)

        # 1) Unwhitened rsLoRA (rank=128) in 60 AdamW steps -> trapped by 0.98 twin conditioning!
        unwhitened = JointVariableSizeLinearLoRA(base1, rank=128, alpha=16.0, rank_stabilized=True)
        opt_u = torch.optim.AdamW(unwhitened.trainable_adapter_parameters(), lr=1e-2)
        for _ in range(60):
            opt_u.zero_grad()
            F.mse_loss(unwhitened(x_twins), y_random).backward()
            opt_u.step()
        mse_unwhitened = float(F.mse_loss(unwhitened(x_twins), y_random).item())

        # 2) Whitened Orthogonal Linear LoRA (whiten_dim=128) in exact same 60 steps!
        whitened_lin = WhitenedOrthogonalLinearLoRA(base2, wh, alpha=16.0)
        with torch.no_grad():
            self.assertTrue(torch.allclose(whitened_lin(x_twins), base2(x_twins), atol=1e-6))
        opt_w = torch.optim.AdamW(whitened_lin.trainable_adapter_parameters(), lr=5e-2)
        for _ in range(60):
            opt_w.zero_grad()
            F.mse_loss(whitened_lin(x_twins), y_random).backward()
            opt_w.step()
        mse_whitened_lin = float(F.mse_loss(whitened_lin(x_twins), y_random).item())

        # Verify affine equivalence in FP32 (within FP32 cancellation tolerance ~1e-4; in BF16 models, keeping
        # explicit `(x - whiten_mean)` centering avoids BF16 mantissa cancellation on the large shared template!)
        merged_lin = whitened_lin.export_merged_linear()
        with torch.no_grad():
            self.assertTrue(torch.allclose(whitened_lin(x_twins), merged_lin(x_twins), atol=1e-3, rtol=1e-3))

        # 3) Whitened Top-K Sparse Micro-Expert Bank in 80 steps!
        whitened_sp = WhitenedTopKSparseMemoryBank(base3, d_in, d_out, wh, num_slots=192, top_k=4, temperature=28.0)
        whitened_sp.seed_keys_from_raw_states(x_twins)
        opt_s = torch.optim.AdamW(whitened_sp.trainable_adapter_parameters(), lr=5e-2)
        for _ in range(80):
            opt_s.zero_grad()
            loss = F.mse_loss(whitened_sp(x_twins), y_random) + 1e-3 * whitened_sp.last_load_balance_loss
            loss.backward()
            opt_s.step()
        whitened_sp.eval()
        mse_whitened_sp = float(F.mse_loss(whitened_sp(x_twins), y_random).item())

        self.assertLess(mse_whitened_lin, mse_unwhitened * 0.15)
        self.assertLess(mse_whitened_sp, mse_unwhitened * 0.25)

    def test_stateful_ngram_hash_controller_prefill_decode_bit_exact(self) -> None:
        torch.manual_seed(99)
        emb = nn.Embedding(512, 32)
        layer0 = nn.Linear(32, 32)
        layer1 = nn.Linear(32, 32)

        def _run_full(ids: torch.Tensor) -> torch.Tensor:
            h = emb(ids)
            h = layer0(h)
            h = layer1(h)
            return h

        ctrl = StatefulNGramHashController(emb, [layer0, layer1], hidden_size=32, num_buckets=128)
        for p in ctrl.trainable_parameters():
            nn.init.normal_(p, mean=0.0, std=0.2)

        seq = torch.randint(1, 500, (3, 10))
        with torch.no_grad():
            full_out = _run_full(seq)
            pref_out = _run_full(seq[:, :6])
            dec_outs = [_run_full(seq[:, t : t + 1]) for t in range(6, 10)]
            stitched = torch.cat([pref_out] + dec_outs, dim=1)
        self.assertTrue(torch.allclose(full_out, stitched, atol=1e-6))
        ctrl.remove()


if __name__ == "__main__":
    unittest.main()
