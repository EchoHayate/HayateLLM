from __future__ import annotations

import math
import os
import sys
import types
import unittest
import torch
from torch import nn
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if "tinyvllm" not in sys.modules:
    _pkg = types.ModuleType("tinyvllm")
    _pkg.__path__ = [os.path.join(_REPO_ROOT, "tinyvllm")]
    sys.modules["tinyvllm"] = _pkg

from tinyvllm.engine.cpp_fast_scheduler import (
    _build_graph_bs_buckets,
    load_hayate_cpp_scheduler_ext,
)
from tinyvllm.lora.l1_eviction_archiver import (
    L1EvictionLatentArchiver,
    compile_paged_l1_kv_zero_forward,
    compute_inverse_rope_cos_sin,
    extract_post_rope_kv_from_paged_cache,
)
from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools


def _apply_tinyvllm_rope_pure(x: torch.Tensor, positions: torch.Tensor, head_dim: int, base: float = 1000000.0) -> torch.Tensor:
    """Exact match to tinyvllm/layers/rotary_embedding.py without requiring flash_attn import on CPU."""
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=x.device) / float(head_dim)))
    freqs = torch.einsum("i,j->ij", positions.float(), inv_freq)
    cos = freqs.cos().unsqueeze(1)
    sin = freqs.sin().unsqueeze(1)
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    y1 = cos * x1 - sin * x2
    y2 = cos * x2 + sin * x1
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


class _DummyInnerAttn(nn.Module):
    def __init__(self, num_q_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.num_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim


class _DummySelfAttn(nn.Module):
    def __init__(self, num_q_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.attn = _DummyInnerAttn(num_q_heads, num_kv_heads, head_dim)


class _DummyDecoderLayer(nn.Module):
    def __init__(self, num_q_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.self_attn = _DummySelfAttn(num_q_heads, num_kv_heads, head_dim)


class _DummyBackbone(nn.Module):
    def __init__(self, num_layers: int, num_q_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [_DummyDecoderLayer(num_q_heads, num_kv_heads, head_dim) for _ in range(num_layers)]
        )


class _DummyCausalModel(nn.Module):
    def __init__(self, num_layers: int, num_q_heads: int = 8, num_kv_heads: int = 2, head_dim: int = 128):
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))
        self.model = _DummyBackbone(num_layers, num_q_heads, num_kv_heads, head_dim)


class CppSchedulerAndL1ArchiverTests(unittest.TestCase):
    def test_cpp17_extension_compiles_and_packs_arenas_with_overlap(self) -> None:
        ext = load_hayate_cpp_scheduler_ext()
        block_size = 256
        max_bs = 8
        max_blocks_per_seq = 6
        eos_id = 9999
        core = ext.HayateFastSchedulerCore(
            max_bs,
            4096,
            32,
            block_size,
            eos_id,
            max_blocks_per_seq,
        )

        # Register latent prefix rule on slot 3 and verify longest-match stripping in C++
        long_pref = [100 + (i % 50) for i in range(512)]
        core.register_latent_prefix(3, long_pref, [77])
        s0 = core.add_request(long_pref + [201, 202, 203], 0.0, 4, False, 0, 0, 2147483647, 0)
        # Second request crossing 256-token boundary during decode (255 prompt tokens)
        raw_255 = [300 + (i % 40) for i in range(255)]
        s1 = core.add_request(raw_255, 0.0, 5, False, 0, 0, 2147483647, 0)
        self.assertEqual((s0, s1), (0, 1))
        self.assertTrue(core.should_schedule_prefill())

        pref_i64 = torch.zeros((2, 4096), dtype=torch.int64)
        pref_cu = torch.zeros((2, max_bs + 1), dtype=torch.int32)
        pref_slot = torch.zeros((4096,), dtype=torch.int32)
        pref_bt = torch.zeros((max_bs, max_blocks_per_seq), dtype=torch.int32)

        meta = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        self.assertEqual(meta["bsz"], 2)
        # s0 was rewritten to [77, 201, 202, 203] (4 tokens, slot 3); s1 has 255 tokens (slot 0)
        self.assertEqual(meta["total_q"], 4 + 255)
        self.assertEqual(list(meta["latent_seq_slots"]), [3, 0])

        sampled = torch.tensor([501, 601], dtype=torch.int64)
        core.commit_prefill_tokens(sampled)
        self.assertEqual(core.num_running(), 2)

        i64_a = [torch.zeros((6, max_bs), dtype=torch.int64) for _ in range(2)]
        i32_len = 2 * max_bs + max_bs * max_blocks_per_seq
        i32_a = [torch.zeros((i32_len,), dtype=torch.int32) for _ in range(2)]
        temps = torch.zeros((max_bs,), dtype=torch.float32)
        buckets = _build_graph_bs_buckets(max_bs)

        # Decode step 1: s1 is now at length 256 (rem == 0 seals block hash!)
        active_bs, g_bs, all_greedy, any_lat = core.pack_decode_step(i64_a[0], i32_a[0], temps, buckets)
        self.assertEqual((active_bs, g_bs, all_greedy, any_lat), (2, 2, True, True))
        self.assertEqual(i64_a[0][0, :2].tolist(), [501, 601])
        self.assertEqual(i64_a[0][2, :2].tolist(), [3, 0])

        # Next step s1 would be length 257 (rem == 1 -> needs new block!), so readonly prepack must decline safely
        self.assertFalse(core.try_prepack_next_decode_readonly(i64_a[1], i32_a[1], g_bs))
        sampled_step1 = torch.tensor([502, 602], dtype=torch.int64)
        fast_ok, new_act, *_ = core.commit_decode_tokens_fast(sampled_step1, i64_a[1])
        self.assertFalse(fast_ok)
        self.assertEqual(new_act, 2)

        # Decode step 2: allocates fresh block 2 for s1; after this, both s0 (len 6) and s1 (len 257) are non-boundary!
        active_bs, g_bs, _, _ = core.pack_decode_step(i64_a[0], i32_a[0], temps, buckets)
        self.assertTrue(core.try_prepack_next_decode_readonly(i64_a[1], i32_a[1], g_bs))
        sampled_step2 = torch.tensor([503, 603], dtype=torch.int64)
        fast_ok, new_act, g_bs2, _, _ = core.commit_decode_tokens_fast(sampled_step2, i64_a[1])
        self.assertTrue(fast_ok)
        self.assertEqual((new_act, g_bs2), (2, 2))
        self.assertEqual(i64_a[1][0, :2].tolist(), [503, 603])

        # Finish remaining steps (s0 hits max_tokens=4 on step 3; s1 hits EOS on step 4)
        sampled_step3 = torch.tensor([504, eos_id], dtype=torch.int64)
        fast_ok, new_act, *_ = core.commit_decode_tokens_fast(sampled_step3, i64_a[0])
        self.assertFalse(fast_ok)
        self.assertEqual(new_act, 0)
        self.assertTrue(core.is_finished())

        outs = core.collect_finished_completions()
        self.assertEqual(len(outs), 2)
        self.assertEqual(outs[0], (0, [501, 502, 503, 504]))
        self.assertEqual(outs[1], (1, [601, 602, 603, eos_id]))

    def test_zero_forward_l1_kv_extraction_matches_full_rope_attention(self) -> None:
        torch.manual_seed(2026)
        num_layers = 4
        block_size = 64
        num_blocks = 8
        n_q = 8
        n_kv = 2
        g_sz = n_q // n_kv
        h_dim = 32
        p_len = 128
        q_len = 6
        tot_len = p_len + q_len
        rope_theta = 1000000.0

        kv_cache = torch.zeros((2, num_layers, num_blocks, block_size, n_kv, h_dim), dtype=torch.float32)
        block_ids = [5, 2]  # Non-contiguous physical blocks!

        q_raw_layers = [torch.randn((q_len, n_q, h_dim), dtype=torch.float32) for _ in range(num_layers)]
        k_raw_layers = [torch.randn((tot_len, n_kv, h_dim), dtype=torch.float32) for _ in range(num_layers)]
        v_raw_layers = [torch.randn((tot_len, n_kv, h_dim), dtype=torch.float32) for _ in range(num_layers)]

        pos_full = torch.arange(tot_len, dtype=torch.int64)
        pos_q_true = torch.arange(p_len, tot_len, dtype=torch.int64)
        pos_q_local = torch.arange(0, q_len, dtype=torch.int64)

        # Populate paged kv_cache with post-RoPE prefix K and V in blocks [5, 2]
        for l_i in range(num_layers):
            k_post_full = _apply_tinyvllm_rope_pure(k_raw_layers[l_i], pos_full, h_dim, rope_theta)
            for bi, phys_b in enumerate(block_ids):
                t0, t1 = bi * block_size, (bi + 1) * block_size
                kv_cache[0, l_i, phys_b].copy_(k_post_full[t0:t1])
                kv_cache[1, l_i, phys_b].copy_(v_raw_layers[l_i][t0:t1])

        cos_neg, sin_neg = compute_inverse_rope_cos_sin(p_len, h_dim, rope_theta=rope_theta)
        k_ext, v_ext = extract_post_rope_kv_from_paged_cache(kv_cache, block_ids, p_len, block_size=block_size)
        self.assertEqual(len(k_ext), num_layers)
        self.assertEqual(tuple(k_ext[0].shape), (n_kv, p_len, h_dim))

        # Compile with unquantized full rank to check exact RoPE mathematical equivalence!
        rec = compile_paged_l1_kv_zero_forward(
            kv_cache,
            block_ids,
            p_len,
            num_q_heads=n_q,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            layer_group_size=2,
            rank_k=2 * n_kv * h_dim,
            rank_v=2 * n_kv * h_dim,
            sink_tokens=4,
            directory_bits=32,
            weight_bits=32,
            compute_dtype=torch.float32,
        )

        scale = 1.0 / math.sqrt(h_dim)
        for l_i in range(num_layers):
            # Ground-truth full L1 KV attention at true global positions [p_len .. p_len + q_len - 1]
            q_true = _apply_tinyvllm_rope_pure(q_raw_layers[l_i], pos_q_true, h_dim, rope_theta)
            k_true = _apply_tinyvllm_rope_pure(k_raw_layers[l_i], pos_full, h_dim, rope_theta)
            v_true = v_raw_layers[l_i]

            k_exp = k_true.repeat_interleave(g_sz, dim=1).permute(1, 0, 2)  # [n_q, tot_len, d]
            v_exp = v_true.repeat_interleave(g_sz, dim=1).permute(1, 0, 2)
            q_nhd = q_true.permute(1, 0, 2)  # [n_q, q_len, d]

            scores = torch.matmul(q_nhd, k_exp.transpose(-1, -2)) * scale
            causal = torch.arange(tot_len).unsqueeze(0) <= (p_len + torch.arange(q_len).unsqueeze(1))
            scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
            out_ref = torch.matmul(F.softmax(scores, dim=-1), v_exp).permute(1, 0, 2)  # [q_len, n_q, d]

            # Stripped-prefix L0 attention at local positions [0 .. q_len - 1]
            q_loc = _apply_tinyvllm_rope_pure(q_raw_layers[l_i], pos_q_local, h_dim, rope_theta).unsqueeze(0).permute(0, 2, 1, 3)
            k_loc = _apply_tinyvllm_rope_pure(k_raw_layers[l_i][p_len:], pos_q_local, h_dim, rope_theta).unsqueeze(0).permute(0, 2, 1, 3)
            v_loc = v_raw_layers[l_i][p_len:].unsqueeze(0).permute(0, 2, 1, 3)
            out_lat = rec.layer_banks[l_i].forward_fused_attention(q_loc, k_loc, v_loc).squeeze(0).permute(1, 0, 2)

            cos_sim = F.cosine_similarity(out_ref.reshape(-1), out_lat.reshape(-1), dim=0).item()
            self.assertGreater(cos_sim, 0.999999)

    def test_automatic_a_b_c_a_eviction_to_l2_and_wakeup_to_l0(self) -> None:
        ext = load_hayate_cpp_scheduler_ext()
        block_size = 256
        num_layers = 4
        num_kv_blocks = 5  # Can hold ONE 512-token topic + tail (3 blocks), NOT two topics simultaneously!
        n_q, n_kv, h_dim = 8, 2, 128

        dummy_model = _DummyCausalModel(num_layers, n_q, n_kv, h_dim)
        dummy_model._paged_latent_dir_pools = install_paged_latent_index_weight_pools(
            dummy_model,
            max_slots=2,
            layer_group_size=2,
            num_blocks_per_group=16,
            max_blocks_per_slot=4,
            block_size=block_size,
            max_rank=128,
            dtype=torch.bfloat16,
        )
        kv_cache = torch.randn((2, num_layers, num_kv_blocks, block_size, n_kv, h_dim), dtype=torch.bfloat16)

        core = ext.HayateFastSchedulerCore(8, 2048, num_kv_blocks, block_size, 9999, 6)
        archiver = L1EvictionLatentArchiver(
            max_l0_slots=2,
            max_l2_entries=8,
            min_archive_tokens=512,
            keep_tail_tokens=16,
            layer_group_size=2,
            rank_k=64,
            rank_v=64,
            pin_memory=False,
        )
        core.set_auto_archive_policy(True, 512, 16)

        pref_i64 = torch.zeros((2, 2048), dtype=torch.int64)
        pref_cu = torch.zeros((2, 9), dtype=torch.int32)
        pref_slot = torch.zeros((2048,), dtype=torch.int32)
        pref_bt = torch.zeros((8, 6), dtype=torch.int32)

        topic_a = [1000 + (i % 97) for i in range(512)]
        topic_b = [2000 + (i % 89) for i in range(512)]
        topic_c = [3000 + (i % 83) for i in range(512)]

        # 1) Turn 1: Cold Topic A arrives -> runs native L1 KV (0 archives!)
        core.add_request(topic_a + [11] * 20, 0.0, 1, True, 0, 0, 2147483647, 0)
        self.assertEqual(len(core.peek_eviction_victims_before_prefill()), 0)
        m1 = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        self.assertEqual(m1["total_q"], 532)
        core.commit_prefill_tokens(torch.tensor([50], dtype=torch.int64))
        _ = core.collect_finished_completions()
        self.assertEqual(archiver.stats["l1_eviction_archives"], 0)

        # 2) Turn 2: Immediate follow-up on Topic A while still hot in L1 -> hits L1 Prefix Cache directly!
        rew_a2, sl_a2 = archiver.match_and_promote_if_needed(
            topic_a + [22] * 20, model=dummy_model, has_live_l1_fn=core.has_live_l1_prefix
        )
        self.assertEqual(sl_a2, 0)
        core.add_request(rew_a2, 0.0, 1, True, 0, 0, 2147483647, sl_a2)
        m2 = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        self.assertEqual(m2["total_q"], 20)  # 512 prefix tokens served from L1 KV cache!
        core.commit_prefill_tokens(torch.tensor([51], dtype=torch.int64))
        _ = core.collect_finished_completions()

        # 3) Turn 3: Switch to Topic B -> recycles unhashed tail blocks [4, 2, 3] first, keeping A alive!
        core.add_request(topic_b + [33] * 20, 0.0, 1, True, 0, 0, 2147483647, 0)
        self.assertEqual(len(core.peek_eviction_victims_before_prefill()), 0)
        _ = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        core.commit_prefill_tokens(torch.tensor([52], dtype=torch.int64))
        _ = core.collect_finished_completions()
        self.assertTrue(core.has_live_l1_prefix(topic_a))

        # 4) Turn 4: Switch to Topic C (A -> B -> C) -> L1 is full, MUST evict Topic A's prefix blocks [1, 0]!
        # Pre-eviction hook catches Topic A BEFORE overwriting its blocks and archives zero-forward into L2!
        core.add_request(topic_c + [37] * 20, 0.0, 1, True, 0, 0, 2147483647, 0)
        victims = core.peek_eviction_victims_before_prefill()
        self.assertEqual(len(victims), 1)
        self.assertEqual(int(victims[0]["num_tokens"]), 512)
        for vic in victims:
            archiver.archive_victim_from_kv_cache(
                key=str(vic["key"]),
                prefix_tokens=list(vic["prefix_tokens"]),
                block_ids=list(vic["block_ids"]),
                num_tokens=int(vic["num_tokens"]),
                kv_cache=kv_cache,
                model=dummy_model,
                num_q_heads=n_q,
            )
        self.assertEqual(archiver.stats["l1_eviction_archives"], 1)
        _ = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        core.commit_prefill_tokens(torch.tensor([53], dtype=torch.int64))
        _ = core.collect_finished_completions()
        self.assertFalse(core.has_live_l1_prefix(topic_a))

        # 5) Turn 5: Return to Topic A (A -> B -> C -> A) -> automatically swaps L2 -> L0 slot 1 and strips prefix!
        rew_a3, sl_a3 = archiver.match_and_promote_if_needed(
            topic_a + [44] * 24, model=dummy_model, has_live_l1_fn=core.has_live_l1_prefix
        )
        self.assertEqual(sl_a3, 1)
        self.assertEqual(len(rew_a3), 24)
        self.assertEqual(archiver.stats["l2_to_l0_wakeups"], 1)


if __name__ == "__main__":
    unittest.main()
