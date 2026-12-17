from __future__ import annotations

import pathlib
import sys
import types
import unittest
import torch
from torch import nn

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if "tinyvllm" not in sys.modules:
    stub = types.ModuleType("tinyvllm")
    stub.__path__ = [str(REPO_ROOT / "tinyvllm")]
    sys.modules["tinyvllm"] = stub

from tinyvllm.lora.l1_eviction_archiver import compute_inverse_rope_cos_sin
from tinyvllm.lora.outlier_svd_latent_cache import (
    compile_outlier_aware_paged_l1_kv,
    extract_rope_invariant_query_importance,
    reconstruct_kv_with_sparse_outlier_bypass,
)
from tinyvllm.lora.paged_latent_index_pool import (
    install_paged_latent_index_weight_pools,
    load_receipt_into_paged_latent_slot,
)


class _DummyAttn(nn.Module):
    def __init__(self, hidden: int, n_q: int, n_kv: int, h_dim: int):
        super().__init__()
        self.qkv_proj = nn.Linear(hidden, (n_q + 2 * n_kv) * h_dim, bias=False)
        self.q_norm = nn.RMSNorm(h_dim)
        with torch.no_grad():
            self.q_norm.weight[: h_dim // 4] = 4.0


class _DummyLayer(nn.Module):
    def __init__(self, hidden: int, n_q: int, n_kv: int, h_dim: int):
        super().__init__()
        self.self_attn = _DummyAttn(hidden, n_q, n_kv, h_dim)


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int = 4, hidden: int = 128, n_q: int = 8, n_kv: int = 4, h_dim: int = 32):
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer(hidden, n_q, n_kv, h_dim) for _ in range(n_layers)])


class TestOutlierSVDLatentCache(unittest.TestCase):
    def test_unit_variance_sigma_absorption_and_query_importance(self) -> None:
        torch.manual_seed(11)
        n_layers, n_blks, bs, n_kv, h_dim = 4, 10, 256, 4, 32
        n_tok = 1024
        blk_ids = [0, 1, 2, 3]
        cos_neg, sin_neg = compute_inverse_rope_cos_sin(n_tok, h_dim)

        model = _DummyModel(n_layers=n_layers, n_q=8, n_kv=n_kv, h_dim=h_dim)
        qw = extract_rope_invariant_query_importance(model, n_layers, n_kv, h_dim)
        self.assertEqual(len(qw), n_layers)
        self.assertEqual(tuple(qw[0].shape), (n_kv, h_dim))
        # High-gain channels should receive higher importance than baseline channels
        self.assertGreater(float(qw[0][0, 0].item()), float(qw[0][0, h_dim // 4 + 2].item()))

        # Construct realistic low-rank KV background + scattered sharp outlier spikes!
        kv_cache = torch.randn((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16) * 0.03
        u_bg = torch.randn((n_tok, 24))
        for kv_i in range(2):
            for l_i in range(n_layers):
                bg = (u_bg @ torch.randn((24, n_kv * h_dim))).reshape(4, bs, n_kv, h_dim).to(torch.bfloat16)
                kv_cache[kv_i, l_i, :4] += bg
        # Inject 60 orthogonal scattered spikes across distinct (token, head, dim) coordinates
        # (Rank-64 SVD across 256-dim 2-layer group CANNOT capture all scattered spikes, whereas 2% L+S rescues them!)
        for idx_s in range(60):
            b_s = 1 + (idx_s // 32)
            t_s = (idx_s * 7) % 256
            h_s = idx_s % n_kv
            d_s = (idx_s * 5) % h_dim
            kv_cache[0, idx_s % n_layers, b_s, t_s, h_s, d_s] = 12.0
            kv_cache[1, idx_s % n_layers, b_s, t_s, h_s, d_s] = -9.5
        kv_cache[0, 0, 1, 42, 0, 0] = 12.0

        rec_old = compile_outlier_aware_paged_l1_kv(
            kv_cache,
            blk_ids,
            n_tok,
            num_q_heads=8,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            layer_group_size=2,
            rank_k=64,
            rank_v=64,
            absorb_sigma_in_weights=False,
            query_importance_weights=None,
        )
        rec_new = compile_outlier_aware_paged_l1_kv(
            kv_cache,
            blk_ids,
            n_tok,
            num_q_heads=8,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            layer_group_size=2,
            rank_k=64,
            rank_v=64,
            absorb_sigma_in_weights=True,
            query_importance_weights=qw,
        )
        self.assertEqual(rec_old.total_bytes, rec_new.total_bytes)

        # Test L + S sparse outlier bypass reconstruction reduces residual energy substantially!
        kv_ls, stats = reconstruct_kv_with_sparse_outlier_bypass(
            kv_cache,
            blk_ids,
            n_tok,
            rec_new,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            sparse_outlier_fraction=0.02,
        )
        self.assertEqual(kv_ls.shape, kv_cache.shape)
        self.assertLess(stats.k_residual_energy_after, stats.k_residual_energy_before * 0.65)
        self.assertLess(stats.v_residual_energy_after, stats.v_residual_energy_before * 0.65)
        # Verify sharp spike at (block=1, off=42, head=0, dim=0) is faithfully preserved!
        orig_spike = float(kv_cache[0, 0, 1, 42, 0, 0].item())
        rec_spike = float(kv_ls[0, 0, 1, 42, 0, 0].item())
        self.assertAlmostEqual(orig_spike, rec_spike, delta=0.5)

    def test_outlier_token_pinning_loads_into_paged_pool(self) -> None:
        torch.manual_seed(21)
        n_layers, n_blks, bs, n_kv, h_dim = 4, 8, 256, 4, 32
        n_tok = 512
        blk_ids = [0, 1]
        cos_neg, sin_neg = compute_inverse_rope_cos_sin(n_tok, h_dim)
        kv_cache = torch.randn((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16)
        kv_cache[0, :, 0, 100, :, :] *= 25.0  # Massive outlier token at t=100

        rec_pin = compile_outlier_aware_paged_l1_kv(
            kv_cache,
            blk_ids,
            n_tok,
            num_q_heads=8,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            layer_group_size=2,
            rank_k=32,
            rank_v=32,
            sink_tokens=4,
            pin_worst_residual_tokens=4,
        )
        self.assertEqual(int(rec_pin.layer_banks[0].sink_k.shape[1]), 8)
        self.assertEqual(rec_pin.shared_directories[0].ctx_len, n_tok - 8)


if __name__ == "__main__":
    unittest.main()
