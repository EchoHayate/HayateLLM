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


class PagedAMBiasAttentionTests(unittest.TestCase):
    def test_paged_decode_and_prefill_with_per_slot_beta_match_dense_reference(self):
        from tinyvllm.lora.paged_am_triton import (
            paged_decode_attention_with_beta,
            paged_prefill_attention_with_beta,
            write_compacted_am_blocks,
        )

        torch.manual_seed(2026)
        num_blocks, block_size = 12, 4
        num_q_heads, num_kv_heads, head_dim = 8, 2, 16
        group_size = num_q_heads // num_kv_heads
        scale = 1.0 / math.sqrt(head_dim)

        k_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32)
        v_cache = torch.zeros(num_blocks, block_size, num_kv_heads, head_dim, dtype=torch.float32)
        beta_cache = torch.zeros(num_blocks, block_size, num_kv_heads, dtype=torch.float32)

        # Row 0: 5 compacted AM tokens (non-zero beta) + 2 newly appended tokens (beta = 0) -> total len = 7
        c_k0 = torch.randn(num_kv_heads, 5, head_dim)
        c_v0 = torch.randn(num_kv_heads, 5, head_dim)
        beta0 = torch.randn(num_kv_heads, 5) * 1.3
        write_compacted_am_blocks(k_cache, v_cache, beta_cache, block_ids=[3, 1], c_k=c_k0, c_v=c_v0, beta=beta0)

        new_k0 = torch.randn(2, num_kv_heads, head_dim)
        new_v0 = torch.randn(2, num_kv_heads, head_dim)
        # Slots 5 and 6 inside block 1 (indices 1 and 2 of block 1)
        k_cache[1, 1:3] = new_k0
        v_cache[1, 1:3] = new_v0
        beta_cache[1, 1:3] = 0.0

        # Row 1: 3 compacted AM tokens in block 5 -> total len = 3
        c_k1 = torch.randn(num_kv_heads, 3, head_dim)
        c_v1 = torch.randn(num_kv_heads, 3, head_dim)
        beta1 = torch.randn(num_kv_heads, 3) * 0.9
        write_compacted_am_blocks(k_cache, v_cache, beta_cache, block_ids=[5], c_k=c_k1, c_v=c_v1, beta=beta1)

        block_tables = torch.tensor([[3, 1], [5, -1]], dtype=torch.int32)
        context_lens = torch.tensor([7, 3], dtype=torch.int32)
        q_dec = torch.randn(2, num_q_heads, head_dim)

        out_paged = paged_decode_attention_with_beta(
            q_dec, k_cache, v_cache, beta_cache, block_tables, context_lens, scale=scale
        )

        # Exact dense reference for Row 0 and Row 1
        k_seq0 = torch.cat([c_k0.permute(1, 0, 2), new_k0], dim=0).repeat_interleave(group_size, dim=1)  # [7, 8, 16]
        v_seq0 = torch.cat([c_v0.permute(1, 0, 2), new_v0], dim=0).repeat_interleave(group_size, dim=1)
        b_seq0 = torch.cat([beta0.permute(1, 0), torch.zeros(2, num_kv_heads)], dim=0).repeat_interleave(group_size, dim=1)  # [7, 8]
        sc0 = torch.einsum("hd,thd->ht", q_dec[0], k_seq0) * scale + b_seq0.t()
        ref0 = torch.einsum("ht,thd->hd", F.softmax(sc0, dim=-1), v_seq0)

        k_seq1 = c_k1.permute(1, 0, 2).repeat_interleave(group_size, dim=1)
        v_seq1 = c_v1.permute(1, 0, 2).repeat_interleave(group_size, dim=1)
        b_seq1 = beta1.permute(1, 0).repeat_interleave(group_size, dim=1)
        sc1 = torch.einsum("hd,thd->ht", q_dec[1], k_seq1) * scale + b_seq1.t()
        ref1 = torch.einsum("ht,thd->hd", F.softmax(sc1, dim=-1), v_seq1)

        self.assertTrue(torch.allclose(out_paged[0], ref0, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(out_paged[1], ref1, atol=1e-5, rtol=1e-4))

        # Prefill suffix query test: Row 0 has 5 compacted prefix tokens + 2 suffix query tokens (total K = 7, Q = 2)
        q_pref = torch.randn(2 + 1, num_q_heads, head_dim)
        cu_q = torch.tensor([0, 2, 3], dtype=torch.int32)
        cu_k = torch.tensor([0, 7, 10], dtype=torch.int32)
        out_pref = paged_prefill_attention_with_beta(
            q_pref, k_cache, v_cache, beta_cache, block_tables, cu_q, cu_k, scale=scale
        )
        # Check last suffix query token of Row 0 matches causal full prefix+suffix
        sc_p = torch.einsum("hd,thd->ht", q_pref[1], k_seq0) * scale + b_seq0.t()
        ref_p = torch.einsum("ht,thd->hd", F.softmax(sc_p, dim=-1), v_seq0)
        self.assertTrue(torch.allclose(out_pref[1], ref_p, atol=1e-5, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
