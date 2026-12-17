from __future__ import annotations

import math
import os
import pickle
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

from tinyvllm.engine.sequence import Sequence
from tinyvllm.lora.latent_index_weight_cache import (
    append_streaming_chunk_incremental_svd,
    append_streaming_segment_elastic_dictionary,
    classify_context_compression_route,
    compile_block_shared_latent_index_and_weights,
    compile_elastic_segmented_latent_cache,
)
from tinyvllm.lora.paged_latent_index_pool import (
    MultiSlotLayerWeightDictionaryPool,
    PagedSharedLatentDirectoryPool,
    clear_paged_latent_slot,
    install_paged_latent_index_weight_pools,
    load_receipt_into_paged_latent_slot,
    pack_receipt_to_pinned_l2_entry,
    swap_in_latent_slot_lookahead_pipelined,
)
from tinyvllm.sampling_params import SamplingParams


def _apply_rope_simple(x: torch.Tensor, positions: torch.Tensor, theta: float = 10000.0) -> torch.Tensor:
    # x: [..., seq_len, head_dim], positions: [seq_len]
    d = x.shape[-1]
    half = d // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / float(half)))
    ang = positions.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rot * sin


class LatentIndexWeightCacheUnitTests(unittest.TestCase):
    def test_full_rank_matrix_absorbed_attention_matches_exact_full_kv_post_rope(self):
        torch.manual_seed(2026)
        n_layers = 4
        n_q, n_kv, d = 8, 2, 16
        group_sz = n_q // n_kv
        prefix_T = 48
        suffix_S = 6
        bsz = 2

        pos_pref = torch.arange(prefix_T, dtype=torch.long)
        pos_neg_T = torch.tensor([-prefix_T], dtype=torch.long)
        half = d // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
        ang_neg = pos_neg_T.float().unsqueeze(-1) * inv_freq.unsqueeze(0)
        cos_neg = torch.cat([ang_neg.cos(), ang_neg.cos()], dim=-1)[0]
        sin_neg = torch.cat([ang_neg.sin(), ang_neg.sin()], dim=-1)[0]

        layer_k_post = []
        layer_v = []
        layer_q_ref = []
        for _ in range(n_layers):
            k_raw = torch.randn(n_kv, prefix_T, d, dtype=torch.float32)
            k_post = _apply_rope_simple(k_raw, pos_pref)
            v_raw = torch.randn(n_kv, prefix_T, d, dtype=torch.float32)
            q_ref = torch.randn(n_kv, 64, d, dtype=torch.float32)
            layer_k_post.append(k_post)
            layer_v.append(v_raw)
            layer_q_ref.append(q_ref)

        # Full rank across group of B=2 layers: max_feat = 2 * 2 * 16 = 64 (and ctx_len = 48 - 4 = 44)
        receipt = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=layer_k_post,
            layer_values=layer_v,
            layer_ref_queries=layer_q_ref,
            cos_neg_total_len=cos_neg,
            sin_neg_total_len=sin_neg,
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=2,
            rank_k=64,
            rank_v=64,
            index_bits=32,
            weight_bits=32,
            use_query_whitening=True,
            compute_dtype=torch.float32,
        )
        self.assertEqual(len(receipt.shared_directories), 2)
        self.assertEqual(len(receipt.layer_banks), 4)

        # Compare each layer's matrix-absorbed output against true Full KV attention at global positions [T .. T + S - 1]
        q_raw_suf = torch.randn(bsz, n_q, suffix_S, d, dtype=torch.float32)
        k_raw_suf = torch.randn(bsz, n_kv, suffix_S, d, dtype=torch.float32)
        v_raw_suf = torch.randn(bsz, n_kv, suffix_S, d, dtype=torch.float32)

        pos_local = torch.arange(suffix_S, dtype=torch.long)
        pos_global = torch.arange(prefix_T, prefix_T + suffix_S, dtype=torch.long)

        q_rot_local = _apply_rope_simple(q_raw_suf, pos_local)
        k_rot_local = _apply_rope_simple(k_raw_suf, pos_local)

        q_rot_global = _apply_rope_simple(q_raw_suf, pos_global)
        k_rot_global = _apply_rope_simple(k_raw_suf, pos_global)

        scale = 1.0 / math.sqrt(float(d))
        for l_i in range(n_layers):
            out_absorbed = receipt.layer_banks[l_i].forward_fused_attention(
                q_rot_local,
                k_rot_local,
                v_raw_suf,
                is_causal_local=True,
                scale=scale,
            )

            # Ground-truth Full KV attention with prefix [0..T-1] + causal suffix [T..T+S-1]
            k_full = torch.cat([layer_k_post[l_i].unsqueeze(0).expand(bsz, -1, -1, -1), k_rot_global], dim=2)
            v_full = torch.cat([layer_v[l_i].unsqueeze(0).expand(bsz, -1, -1, -1), v_raw_suf], dim=2)
            k_full_rep = k_full.repeat_interleave(group_sz, dim=1)
            v_full_rep = v_full.repeat_interleave(group_sz, dim=1)

            scores_gt = torch.matmul(q_rot_global, k_full_rep.transpose(-1, -2)) * scale
            causal_suf = torch.triu(torch.ones(suffix_S, suffix_S, dtype=torch.bool), diagonal=1)
            full_mask = torch.zeros(suffix_S, prefix_T + suffix_S, dtype=torch.bool)
            full_mask[:, prefix_T:] = causal_suf
            scores_gt = scores_gt.masked_fill(full_mask.view(1, 1, suffix_S, prefix_T + suffix_S), -1e9)
            out_gt = torch.matmul(F.softmax(scores_gt, dim=-1), v_full_rep)

            max_diff = float((out_absorbed - out_gt).abs().max().item())
            self.assertLess(max_diff, 1e-4)

    def test_query_whitened_svd_beats_unweighted_svd_and_weight_bulk_accounting(self):
        torch.manual_seed(99)
        n_q, n_kv, d = 8, 2, 32
        prefix_T = 64

        # Construct keys with huge noise in dimensions 4..31, while true queries ONLY query dimensions 0..3!
        k_sig = torch.randn(n_kv, prefix_T, 4) * 1.0
        k_noise = torch.randn(n_kv, prefix_T, 28) * 12.0
        k_post = torch.cat([k_sig, k_noise], dim=-1)
        v_raw = torch.randn(n_kv, prefix_T, d)

        q_ref = torch.zeros(n_kv, 120, d)
        q_ref[:, :, :4] = torch.randn(n_kv, 120, 4) * 2.0
        q_ref[:, :, 4:] = torch.randn(n_kv, 120, 28) * 0.01

        cos_zero = torch.ones(d)
        sin_zero = torch.zeros(d)

        rec_unw = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[k_post, k_post * 0.9],
            layer_values=[v_raw, v_raw * 1.1],
            layer_ref_queries=[q_ref, q_ref],
            cos_neg_total_len=cos_zero,
            sin_neg_total_len=sin_zero,
            num_q_heads=n_q,
            sink_tokens=2,
            layer_group_size=2,
            rank_k=8,
            rank_v=32,
            index_bits=8,
            weight_bits=16,
            use_query_whitening=False,
            compute_dtype=torch.float32,
        )
        rec_wht = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[k_post, k_post * 0.9],
            layer_values=[v_raw, v_raw * 1.1],
            layer_ref_queries=[q_ref, q_ref],
            cos_neg_total_len=cos_zero,
            sin_neg_total_len=sin_zero,
            num_q_heads=n_q,
            sink_tokens=2,
            layer_group_size=2,
            rank_k=8,
            rank_v=32,
            index_bits=8,
            weight_bits=16,
            use_query_whitening=True,
            compute_dtype=torch.float32,
        )

        # Verify weight dictionary bulk > thin INT8 directory footprint on short/medium prefix
        self.assertGreater(rec_wht.weight_bytes, rec_wht.directory_bytes)
        self.assertEqual(rec_wht.total_bytes, rec_wht.directory_bytes + rec_wht.weight_bytes)

        # Test query in the true active query subspace (dims 0..3)
        q_test = torch.zeros(1, n_q, 1, d)
        q_test[:, :, :, :4] = torch.randn(1, n_q, 1, 4) * 2.0
        k_loc = torch.zeros(1, n_kv, 1, d)
        v_loc = torch.zeros(1, n_kv, 1, d)

        # Exact reference
        k_all = torch.cat([k_post.unsqueeze(0), k_loc], dim=2).repeat_interleave(n_q // n_kv, dim=1)
        v_all = torch.cat([v_raw.unsqueeze(0), v_loc], dim=2).repeat_interleave(n_q // n_kv, dim=1)
        gt = torch.matmul(F.softmax(torch.matmul(q_test, k_all.transpose(-1, -2)) / math.sqrt(d), dim=-1), v_all)

        err_unw = float((rec_unw.layer_banks[0].forward_fused_attention(q_test, k_loc, v_loc) - gt).abs().mean().item())
        err_wht = float((rec_wht.layer_banks[0].forward_fused_attention(q_test, k_loc, v_loc) - gt).abs().mean().item())
        self.assertLess(err_wht * 3.0, err_unw)

    def test_streaming_incremental_svd_matches_oneshot_compilation_across_three_chunks(self):
        torch.manual_seed(777)
        n_layers = 4
        n_q, n_kv, d = 8, 2, 16
        t0, dt1, dt2 = 24, 14, 10
        total_t = t0 + dt1 + dt2
        half = d // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / float(half)))

        def _cos_sin_shift(neg_len: int):
            ang = torch.tensor([-neg_len], dtype=torch.float32).unsqueeze(-1) * inv_freq.unsqueeze(0)
            return torch.cat([ang.cos(), ang.cos()], dim=-1)[0], torch.cat([ang.sin(), ang.sin()], dim=-1)[0]

        k_raw_all = [torch.randn(n_kv, total_t, d, dtype=torch.float32) for _ in range(n_layers)]
        v_raw_all = [torch.randn(n_kv, total_t, d, dtype=torch.float32) for _ in range(n_layers)]

        # 1) One-shot compilation over [0 .. total_t - 1]
        pos_full = torch.arange(total_t, dtype=torch.long)
        k_post_full = [_apply_rope_simple(k_raw_all[i], pos_full) for i in range(n_layers)]
        c_full, s_full = _cos_sin_shift(total_t)
        rec_oneshot = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=k_post_full,
            layer_values=v_raw_all,
            layer_ref_queries=None,
            cos_neg_total_len=c_full,
            sin_neg_total_len=s_full,
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=2,
            rank_k=64,
            rank_v=64,
            index_bits=32,
            weight_bits=32,
            use_query_whitening=False,
            compute_dtype=torch.float32,
        )

        # 2) Streaming chunk-0 -> chunk-1 (global positions) -> chunk-2 (local 0..dt2-1 positions!)
        c_0, s_0 = _cos_sin_shift(t0)
        rec_stream = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[_apply_rope_simple(k_raw_all[i][:, :t0, :], torch.arange(t0)) for i in range(n_layers)],
            layer_values=[v_raw_all[i][:, :t0, :] for i in range(n_layers)],
            layer_ref_queries=None,
            cos_neg_total_len=c_0,
            sin_neg_total_len=s_0,
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=2,
            rank_k=64,
            rank_v=64,
            index_bits=32,
            weight_bits=32,
            use_query_whitening=False,
            compute_dtype=torch.float32,
        )
        c_dt1, s_dt1 = _cos_sin_shift(dt1)
        c_t1, s_t1 = _cos_sin_shift(t0 + dt1)
        rec_stream = append_streaming_chunk_incremental_svd(
            rec_stream,
            delta_layer_keys_post_rope=[
                _apply_rope_simple(k_raw_all[i][:, t0 : t0 + dt1, :], torch.arange(t0, t0 + dt1))
                for i in range(n_layers)
            ],
            delta_layer_values=[v_raw_all[i][:, t0 : t0 + dt1, :] for i in range(n_layers)],
            cos_neg_delta_len=c_dt1,
            sin_neg_delta_len=s_dt1,
            cos_neg_new_total_len=c_t1,
            sin_neg_new_total_len=s_t1,
            delta_keys_global_positions=True,
            index_bits=32,
            weight_bits=32,
            compute_dtype=torch.float32,
        )
        c_dt2, s_dt2 = _cos_sin_shift(dt2)
        rec_stream = append_streaming_chunk_incremental_svd(
            rec_stream,
            delta_layer_keys_post_rope=[
                _apply_rope_simple(k_raw_all[i][:, t0 + dt1 :, :], torch.arange(dt2))
                for i in range(n_layers)
            ],
            delta_layer_values=[v_raw_all[i][:, t0 + dt1 :, :] for i in range(n_layers)],
            cos_neg_delta_len=c_dt2,
            sin_neg_delta_len=s_dt2,
            delta_keys_global_positions=False,
            index_bits=32,
            weight_bits=32,
            compute_dtype=torch.float32,
        )
        self.assertEqual(rec_stream.shared_directories[0].ctx_len, total_t - 4)

        q_loc = _apply_rope_simple(torch.randn(2, n_q, 5, d), torch.arange(5))
        k_loc = _apply_rope_simple(torch.randn(2, n_kv, 5, d), torch.arange(5))
        v_loc = torch.randn(2, n_kv, 5, d)
        for l_i in range(n_layers):
            out_one = rec_oneshot.layer_banks[l_i].forward_fused_attention(q_loc, k_loc, v_loc)
            out_str = rec_stream.layer_banks[l_i].forward_fused_attention(q_loc, k_loc, v_loc)
            self.assertLess(float((out_one - out_str).abs().max().item()), 1e-4)

    def test_paged_multi_slot_pool_mixed_batch_decode_and_varlen_prefill_isolation(self):
        torch.manual_seed(314)
        n_q, n_kv, d = 8, 2, 16
        scale = 1.0 / math.sqrt(float(d))

        # Tenant 1: 300 prefix tokens (ctx_len=296 -> 2 blocks of 256); Tenant 2: 580 prefix tokens (ctx_len=576 -> 3 blocks)
        rec1 = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[torch.randn(n_kv, 300, d)],
            layer_values=[torch.randn(n_kv, 300, d)],
            layer_ref_queries=None,
            cos_neg_total_len=torch.ones(d),
            sin_neg_total_len=torch.zeros(d),
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=1,
            rank_k=32,
            rank_v=32,
            index_bits=16,
            weight_bits=32,
            use_query_whitening=False,
            compute_dtype=torch.float32,
        )
        rec2 = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[torch.randn(n_kv, 580, d)],
            layer_values=[torch.randn(n_kv, 580, d)],
            layer_ref_queries=None,
            cos_neg_total_len=torch.ones(d),
            sin_neg_total_len=torch.zeros(d),
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=1,
            rank_k=32,
            rank_v=32,
            index_bits=16,
            weight_bits=32,
            use_query_whitening=False,
            compute_dtype=torch.float32,
        )

        dir_pool = PagedSharedLatentDirectoryPool(
            max_slots=4,
            num_blocks=16,
            block_size=256,
            max_blocks_per_slot=8,
            max_rank=32,
            dtype=torch.float32,
            device="cpu",
        )
        w_pool = MultiSlotLayerWeightDictionaryPool(
            dir_pool,
            max_slots=4,
            num_q_heads=n_q,
            num_kv_heads=n_kv,
            head_dim=d,
            max_rank=32,
            dtype=torch.float32,
            device="cpu",
        )
        b1 = dir_pool.load_directory_into_slot(1, rec1.shared_directories[0].z_k, rec1.shared_directories[0].z_v)
        b2 = dir_pool.load_directory_into_slot(2, rec2.shared_directories[0].z_k, rec2.shared_directories[0].z_v)
        self.assertEqual(len(b1), 2)
        self.assertEqual(len(b2), 3)
        w_pool.load_layer_bank_into_slot(1, rec1.layer_banks[0])
        w_pool.load_layer_bank_into_slot(2, rec2.layer_banks[0])

        # Mixed decode batch of 3 requests: [slot 1, slot 0 (unadapted L1!), slot 2]
        q_bhd = torch.randn(3, n_q, d, dtype=torch.float32)
        k_loc = torch.randn(3, n_kv, 6, d, dtype=torch.float32)
        v_loc = torch.randn(3, n_kv, 6, d, dtype=torch.float32)

        # Compute exact local o_loc & lse_loc per row
        k_rep = k_loc.repeat_interleave(n_q // n_kv, dim=1)
        v_rep = v_loc.repeat_interleave(n_q // n_kv, dim=1)
        sc_loc = torch.matmul(q_bhd.unsqueeze(2), k_rep.transpose(-1, -2)) * scale  # [3, H, 1, 6]
        lse_loc_bh1 = torch.logsumexp(sc_loc, dim=-1)  # [3, H, 1]
        o_loc_b1hd = torch.matmul(F.softmax(sc_loc, dim=-1), v_rep).transpose(1, 2)  # [3, 1, H, D]

        slots = torch.tensor([1, 0, 2], dtype=torch.int64)
        merged_dec = w_pool.merge_decode_cudagraph_safe(q_bhd, o_loc_b1hd, lse_loc_bh1, slots, scale)

        ref_row0 = rec1.layer_banks[0].forward_fused_attention(
            q_bhd[0:1].unsqueeze(2), k_loc[0:1], v_loc[0:1], is_causal_local=False, scale=scale
        ).transpose(1, 2)
        ref_row1 = o_loc_b1hd[1:2]  # slot 0 MUST stay 100% untouched!
        ref_row2 = rec2.layer_banks[0].forward_fused_attention(
            q_bhd[2:3].unsqueeze(2), k_loc[2:3], v_loc[2:3], is_causal_local=False, scale=scale
        ).transpose(1, 2)

        self.assertLess(float((merged_dec[0:1] - ref_row0).abs().max().item()), 1e-5)
        self.assertLess(float((merged_dec[1:2] - ref_row1).abs().max().item()), 1e-6)
        self.assertLess(float((merged_dec[2:3] - ref_row2).abs().max().item()), 1e-5)

        # Also test varlen prefill merge across [slot 1 (len 3), slot 0 (len 2), slot 2 (len 4)]
        lens = [3, 2, 4]
        cu_q = torch.tensor([0, 3, 5, 9], dtype=torch.int32)
        q_nhd = torch.randn(9, n_q, d, dtype=torch.float32)
        o_loc_parts, lse_loc_parts, ref_pref_parts = [], [], []
        for idx, (ln, s_id) in enumerate(zip(lens, [1, 0, 2])):
            q_s = q_nhd[cu_q[idx] : cu_q[idx + 1]].permute(1, 0, 2).unsqueeze(0)  # [1, H, ln, D]
            kl_s = torch.randn(1, n_kv, ln, d)
            vl_s = torch.randn(1, n_kv, ln, d)
            kl_r = kl_s.repeat_interleave(n_q // n_kv, dim=1)
            vl_r = vl_s.repeat_interleave(n_q // n_kv, dim=1)
            cmask = torch.triu(torch.ones(ln, ln, dtype=torch.bool), diagonal=1).view(1, 1, ln, ln)
            sc_s = (torch.matmul(q_s, kl_r.transpose(-1, -2)) * scale).masked_fill(cmask, -1e9)
            lse_s = torch.logsumexp(sc_s, dim=-1)[0]  # [H, ln]
            o_s = torch.matmul(F.softmax(sc_s, dim=-1), vl_r)[0].permute(1, 0, 2)  # [ln, H, D]
            o_loc_parts.append(o_s)
            lse_loc_parts.append(lse_s)
            if s_id == 0:
                ref_pref_parts.append(o_s)
            else:
                rb = rec1.layer_banks[0] if s_id == 1 else rec2.layer_banks[0]
                ref_o = rb.forward_fused_attention(q_s, kl_s, vl_s, is_causal_local=True, scale=scale)[0].permute(1, 0, 2)
                ref_pref_parts.append(ref_o)

        o_loc_nhd = torch.cat(o_loc_parts, dim=0)
        lse_loc_hn = torch.cat(lse_loc_parts, dim=1)
        ref_pref_nhd = torch.cat(ref_pref_parts, dim=0)
        merged_pref = w_pool.merge_prefill_varlen(q_nhd, o_loc_nhd, lse_loc_hn, cu_q, (1, 0, 2), scale)
        self.assertLess(float((merged_pref - ref_pref_nhd).abs().max().item()), 1e-5)

        # Verify block recycling on clear_slot
        free_before = len(dir_pool._free_blocks)
        dir_pool.clear_slot(1)
        self.assertEqual(len(dir_pool._free_blocks), free_before + 2)

    def test_auto_context_route_classifier_and_sequence_pickle_roundtrip(self):
        med_text = "Meropenem IV dosing: CrCl >= 50 mL/min -> 1000 mg q8h; CrCl 26-49 mL/min -> 1000 mg q12h; CrCl 10-25 -> 500 mg q12h."
        chat_text = "User: Remember that I prefer concise Python functions with type annotations and clean docstrings.\nAssistant: Understood, I will follow that style."
        r_med = classify_context_compression_route(med_text)
        r_chat = classify_context_compression_route(chat_text)
        self.assertEqual(r_med["recommended_route"], "latent_index_weight")
        self.assertEqual(r_chat["recommended_route"], "temporal_lora")

        seq = Sequence([10, 20, 30], SamplingParams(temperature=0.0, max_tokens=16, latent_dir_slot_id=3))
        restored = pickle.loads(pickle.dumps(seq))
        self.assertEqual(restored.latent_dir_slot_id, 3)
        self.assertEqual(restored.lora_slot_id, 0)
        self.assertEqual(restored.token_ids, [10, 20, 30])

    def test_true_int8_page_pool_halves_hbm_and_preserves_accuracy(self):
        torch.manual_seed(2027)
        n_q, n_kv, d = 8, 2, 128
        scale = 1.0 / math.sqrt(float(d))
        rec_i8 = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[torch.randn(n_kv, 520, d)],
            layer_values=[torch.randn(n_kv, 520, d)],
            layer_ref_queries=None,
            cos_neg_total_len=torch.ones(d),
            sin_neg_total_len=torch.zeros(d),
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=1,
            rank_k=128,
            rank_v=128,
            index_bits=8,
            weight_bits=16,
            use_query_whitening=False,
            compute_dtype=torch.bfloat16,
        )
        s_dir = rec_i8.shared_directories[0]
        self.assertEqual(s_dir.z_k_int8.dtype, torch.int8)

        pool_bf16 = PagedSharedLatentDirectoryPool(
            max_slots=2, num_blocks=8, block_size=256, max_blocks_per_slot=4, max_rank=128, page_storage_bits=16, dtype=torch.bfloat16, device="cpu"
        )
        pool_int8 = PagedSharedLatentDirectoryPool(
            max_slots=2, num_blocks=8, block_size=256, max_blocks_per_slot=4, max_rank=128, page_storage_bits=8, dtype=torch.bfloat16, device="cpu"
        )
        self.assertIsNone(pool_int8.z_k_blocks)
        self.assertEqual(pool_int8.z_k_qblocks.dtype, torch.int8)

        pool_bf16.load_directory_into_slot(1, s_dir.z_k, s_dir.z_v)
        pool_int8.load_directory_into_slot(
            1, s_dir.z_k, s_dir.z_v, z_k_int8=s_dir.z_k_int8, z_k_scale=s_dir.z_k_scale, z_v_int8=s_dir.z_v_int8, z_v_scale=s_dir.z_v_scale
        )
        # Active INT8 page footprint is ~50.8% of BF16 page footprint!
        self.assertLess(pool_int8.active_directory_hbm_bytes(), int(pool_bf16.active_directory_hbm_bytes() * 0.52))

        wp_bf16 = MultiSlotLayerWeightDictionaryPool(
            pool_bf16, max_slots=2, num_q_heads=n_q, num_kv_heads=n_kv, head_dim=d, max_rank=128, dtype=torch.bfloat16, device="cpu"
        )
        wp_int8 = MultiSlotLayerWeightDictionaryPool(
            pool_int8, max_slots=2, num_q_heads=n_q, num_kv_heads=n_kv, head_dim=d, max_rank=128, dtype=torch.bfloat16, device="cpu"
        )
        wp_bf16.load_layer_bank_into_slot(1, rec_i8.layer_banks[0])
        wp_int8.load_layer_bank_into_slot(1, rec_i8.layer_banks[0])

        q = torch.randn(2, n_q, d, dtype=torch.bfloat16)
        o_loc = torch.randn(2, 1, n_q, d, dtype=torch.bfloat16)
        lse_loc = torch.randn(2, n_q, 1, dtype=torch.float32)
        slots = torch.tensor([1, 0], dtype=torch.int64)

        out_16 = wp_bf16.merge_decode_cudagraph_safe(q, o_loc, lse_loc, slots, scale)
        out_8 = wp_int8.merge_decode_cudagraph_safe(q, o_loc, lse_loc, slots, scale)
        # Since s_dir was already quantized at index_bits=8, True-INT8 page pool matches BF16-expanded pool bit-nearly-identically!
        self.assertLess(float((out_16 - out_8).float().abs().max().item()), 1e-2)
        self.assertEqual(float((out_8[1] - o_loc[1]).float().abs().max().item()), 0.0)

    def test_randomized_svd_tp4_sharding_and_two_slab_l2_swap_equivalence(self):
        torch.manual_seed(4096)
        n_q, n_kv, d = 16, 8, 32
        scale = 1.0 / math.sqrt(float(d))

        # 1) Verify Randomized Subspace SVD matches Exact SVD on low-rank + noise data
        u_true = torch.randn(320, 24)
        v_true = torch.randn(24, n_kv * d)
        k_lowrank = (u_true @ v_true).view(320, n_kv, d).permute(1, 0, 2).contiguous()
        v_lowrank = (torch.randn(320, 24) @ torch.randn(24, n_kv * d)).view(320, n_kv, d).permute(1, 0, 2).contiguous()

        rec_exact = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[k_lowrank, k_lowrank * 0.8],
            layer_values=[v_lowrank, v_lowrank * 1.1],
            layer_ref_queries=None,
            cos_neg_total_len=torch.ones(d),
            sin_neg_total_len=torch.zeros(d),
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=1,
            rank_k=32,
            rank_v=32,
            index_bits=8,
            weight_bits=16,
            use_query_whitening=False,
            use_randomized_svd=False,
            compute_dtype=torch.bfloat16,
        )
        rec_rand = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[k_lowrank, k_lowrank * 0.8],
            layer_values=[v_lowrank, v_lowrank * 1.1],
            layer_ref_queries=None,
            cos_neg_total_len=torch.ones(d),
            sin_neg_total_len=torch.zeros(d),
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=1,
            rank_k=32,
            rank_v=32,
            index_bits=8,
            weight_bits=16,
            use_query_whitening=False,
            use_randomized_svd=True,
            compute_dtype=torch.bfloat16,
        )
        q_chk = torch.randn(2, n_q, 3, d, dtype=torch.bfloat16)
        k_chk = torch.randn(2, n_kv, 3, d, dtype=torch.bfloat16)
        v_chk = torch.randn(2, n_kv, 3, d, dtype=torch.bfloat16)
        o_ex = rec_exact.layer_banks[0].forward_fused_attention(q_chk, k_chk, v_chk)
        o_rn = rec_rand.layer_banks[0].forward_fused_attention(q_chk, k_chk, v_chk)
        self.assertLess(float((o_ex - o_rn).float().abs().mean().item()), 1.5e-2)

        # 2) Verify TP=4 KV-Head Sharding: concatenating 4 TP ranks matches TP=1 output!
        dp_tp1 = PagedSharedLatentDirectoryPool(
            max_slots=2, num_blocks=8, block_size=256, max_blocks_per_slot=4, max_rank=128, page_storage_bits=8, dtype=torch.bfloat16, device="cpu"
        )
        sd0 = rec_exact.shared_directories[0]
        dp_tp1.load_directory_into_slot(1, sd0.z_k, sd0.z_v, z_k_int8=sd0.z_k_int8, z_k_scale=sd0.z_k_scale, z_v_int8=sd0.z_v_int8, z_v_scale=sd0.z_v_scale)
        wp_tp1 = MultiSlotLayerWeightDictionaryPool(
            dp_tp1, max_slots=2, num_q_heads=n_q, num_kv_heads=n_kv, head_dim=d, max_rank=128, dtype=torch.bfloat16, device="cpu"
        )
        wp_tp1.load_layer_bank_into_slot(1, rec_exact.layer_banks[0], tp_rank=0, tp_size=1)

        q_dec = torch.randn(2, n_q, d, dtype=torch.bfloat16)
        o_loc = torch.randn(2, 1, n_q, d, dtype=torch.bfloat16)
        lse_loc = torch.randn(2, n_q, 1, dtype=torch.float32)
        slots = torch.tensor([1, 0], dtype=torch.int64)
        out_tp1 = wp_tp1.merge_decode_cudagraph_safe(q_dec, o_loc, lse_loc, slots, scale)

        tp_parts = []
        for rk_i in range(4):
            wp_sh = MultiSlotLayerWeightDictionaryPool(
                dp_tp1, max_slots=2, num_q_heads=n_q // 4, num_kv_heads=n_kv // 4, head_dim=d, max_rank=128, dtype=torch.bfloat16, device="cpu"
            )
            wp_sh.load_layer_bank_into_slot(1, rec_exact.layer_banks[0], tp_rank=rk_i, tp_size=4)
            h0, h1 = rk_i * (n_q // 4), (rk_i + 1) * (n_q // 4)
            part = wp_sh.merge_decode_cudagraph_safe(q_dec[:, h0:h1, :], o_loc[:, :, h0:h1, :], lse_loc[:, h0:h1, :], slots, scale)
            tp_parts.append(part)
        out_tp4_cat = torch.cat(tp_parts, dim=2)
        self.assertEqual(float((out_tp1 - out_tp4_cat).float().abs().max().item()), 0.0)

        # 3) Verify Two-Slab L2 Packing & Swap-In produces 0.0 exact diff vs direct load!
        class _DummyAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = n_q
                self.num_kv_heads = n_kv
                self.head_dim = d

        class _DummySelfAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = _DummyAttn()

        class _DummyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _DummySelfAttn()
                self.dummy_p = torch.nn.Parameter(torch.zeros(1))

        class _DummyInner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([_DummyLayer(), _DummyLayer()])

        class _DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _DummyInner()

        m_direct = _DummyModel()
        m_swapped = _DummyModel()
        install_paged_latent_index_weight_pools(m_direct, max_slots=2, layer_group_size=1, num_blocks_per_group=8, max_rank=128)
        install_paged_latent_index_weight_pools(m_swapped, max_slots=2, layer_group_size=1, num_blocks_per_group=8, max_rank=128)
        load_receipt_into_paged_latent_slot(m_direct, 1, rec_exact)
        l2_ent = pack_receipt_to_pinned_l2_entry(rec_exact, head_groups=1, pin_memory=False)
        swap_in_latent_slot_lookahead_pipelined(m_swapped, 1, l2_ent, async_lookahead=False)

        for l_i in (0, 1):
            o_d = m_direct.model.layers[l_i].self_attn.attn.latent_weight_pool.merge_decode_cudagraph_safe(q_dec, o_loc, lse_loc, slots, scale)
            o_s = m_swapped.model.layers[l_i].self_attn.attn.latent_weight_pool.merge_decode_cudagraph_safe(q_dec, o_loc, lse_loc, slots, scale)
            self.assertEqual(float((o_d - o_s).float().abs().max().item()), 0.0)

    def test_dual_elastic_segmented_compile_streaming_append_and_paged_pool(self):
        torch.manual_seed(4242)
        n_layers = 2
        n_q, n_kv, d = 8, 2, 16
        group_sz = n_q // n_kv
        scale = 1.0 / math.sqrt(float(d))

        def _rope_neg(length_val: int):
            half = d // 2
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / float(half)))
            ang = float(-length_val) * inv_freq
            return torch.cat([ang.cos(), ang.cos()], dim=-1), torch.cat([ang.sin(), ang.sin()], dim=-1)

        # Build 3 initial segments (t_init = 200) + 1 streaming delta segment (dt = 80) -> total 280 tokens
        t_init, dt, s_loc = 200, 80, 4
        t_tot = t_init + dt
        pos_all = torch.arange(t_tot, dtype=torch.long)

        full_k_post, full_v = [], []
        for _ in range(n_layers):
            kr = torch.randn(n_kv, t_tot, d, dtype=torch.float32)
            full_k_post.append(_apply_rope_simple(kr, pos_all))
            full_v.append(torch.randn(n_kv, t_tot, d, dtype=torch.float32))

        c_init, s_init = _rope_neg(t_init)
        elastic_init = compile_elastic_segmented_latent_cache(
            layer_keys_post_rope=[lk[:, :t_init, :] for lk in full_k_post],
            layer_values=[lv[:, :t_init, :] for lv in full_v],
            cos_neg_total_len=c_init,
            sin_neg_total_len=s_init,
            num_q_heads=n_q,
            sink_tokens=4,
            segment_tokens=64,
            layer_group_size=2,
            segment_rank_k=64,
            segment_rank_v=64,
            index_bits=32,
            weight_bits=32,
            compute_dtype=torch.float32,
            device="cpu",
        )
        self.assertEqual(elastic_init.num_segments, 3)

        # O(dT) Zero-Re-SVD streaming append of segment 4 (global positions t_init .. t_tot-1)
        c_dt, s_dt = _rope_neg(dt)
        c_tot, s_tot = _rope_neg(t_tot)
        elastic_4 = append_streaming_segment_elastic_dictionary(
            elastic_init,
            delta_layer_keys_post_rope=[lk[:, t_init:, :] for lk in full_k_post],
            delta_layer_values=[lv[:, t_init:, :] for lv in full_v],
            cos_neg_delta_len=c_dt,
            sin_neg_delta_len=s_dt,
            cos_neg_new_total_len=c_tot,
            sin_neg_new_total_len=s_tot,
            delta_keys_global_positions=True,
            index_bits=32,
            weight_bits=32,
            compute_dtype=torch.float32,
            device="cpu",
        )
        self.assertEqual(elastic_4.num_segments, 4)

        # Compare against exact ground-truth Full-KV attention over all 280 prefix + 4 local tokens
        q_raw = torch.randn(1, n_q, s_loc, d, dtype=torch.float32)
        k_loc_raw = torch.randn(1, n_kv, s_loc, d, dtype=torch.float32)
        v_loc = torch.randn(1, n_kv, s_loc, d, dtype=torch.float32)
        q_glob = _apply_rope_simple(q_raw, torch.arange(t_tot, t_tot + s_loc, dtype=torch.long))
        q_loc = _apply_rope_simple(q_raw, torch.arange(0, s_loc, dtype=torch.long))
        k_loc_glob = _apply_rope_simple(k_loc_raw, torch.arange(t_tot, t_tot + s_loc, dtype=torch.long))
        k_loc = _apply_rope_simple(k_loc_raw, torch.arange(0, s_loc, dtype=torch.long))

        for l_i in range(n_layers):
            k_all = torch.cat([full_k_post[l_i].unsqueeze(0), k_loc_glob], dim=2).repeat_interleave(group_sz, dim=1)
            v_all = torch.cat([full_v[l_i].unsqueeze(0), v_loc], dim=2).repeat_interleave(group_sz, dim=1)
            sc = torch.matmul(q_glob, k_all.transpose(-1, -2)) * scale
            q_pos = torch.arange(t_tot, t_tot + s_loc).unsqueeze(1)
            k_pos = torch.arange(t_tot + s_loc).unsqueeze(0)
            sc = sc.masked_fill(k_pos > q_pos, -1e9)
            out_exact = torch.matmul(F.softmax(sc, dim=-1), v_all)
            out_elastic = elastic_4.layer_banks[l_i].forward_fused_attention(q_loc, k_loc, v_loc, is_causal_local=True, scale=scale)
            self.assertLess(float((out_exact - out_elastic).abs().max().item()), 1e-4)

        # Also verify multi-topic low-rank regime: 4 topic-shifting segments (each inner dim 3 -> post-RoPE group rank <= 12 <= 16)
        # Elastic dictionary (segment_rank=16) captures 100% of all 4 topics; fixed dictionary (rank=16) drops >65% of topics!
        topic_k_post, topic_v = [], []
        seg_ck_shared = [torch.randn(seg_len, 3) for seg_len in (72, 68, 68, 72)]
        seg_cv_shared = [torch.randn(seg_len, 3) for seg_len in (72, 68, 68, 72)]
        for _ in range(n_layers):
            segs_k, segs_v = [], []
            for ck_s, cv_s in zip(seg_ck_shared, seg_cv_shared):
                uk = torch.randn(n_kv, 3, d)
                uv = torch.randn(n_kv, 3, d)
                segs_k.append(torch.einsum("tr,krd->ktd", ck_s, uk) / math.sqrt(3.0))
                segs_v.append(torch.einsum("tr,krd->ktd", cv_s, uv) / math.sqrt(3.0))
            topic_k_post.append(_apply_rope_simple(torch.cat(segs_k, dim=1), pos_all))
            topic_v.append(torch.cat(segs_v, dim=1))

        el_low = compile_elastic_segmented_latent_cache(
            layer_keys_post_rope=topic_k_post,
            layer_values=topic_v,
            cos_neg_total_len=c_tot,
            sin_neg_total_len=s_tot,
            num_q_heads=n_q,
            sink_tokens=4,
            segment_tokens=68,
            layer_group_size=2,
            segment_rank_k=16,
            segment_rank_v=16,
            index_bits=8,
            weight_bits=8,
            compute_dtype=torch.bfloat16,
            device="cpu",
        )
        single_fixed = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=topic_k_post,
            layer_values=topic_v,
            layer_ref_queries=None,
            cos_neg_total_len=c_tot,
            sin_neg_total_len=s_tot,
            num_q_heads=n_q,
            sink_tokens=4,
            layer_group_size=2,
            rank_k=16,
            rank_v=16,
            index_bits=8,
            weight_bits=8,
            use_query_whitening=False,
            compute_dtype=torch.bfloat16,
            device="cpu",
        )
        k_all0 = torch.cat([topic_k_post[0].unsqueeze(0), k_loc_glob], dim=2).repeat_interleave(group_sz, dim=1)
        v_all0 = torch.cat([topic_v[0].unsqueeze(0), v_loc], dim=2).repeat_interleave(group_sz, dim=1)
        sc0 = torch.matmul(q_glob, k_all0.transpose(-1, -2)) * scale
        sc0 = sc0.masked_fill(torch.arange(t_tot + s_loc).unsqueeze(0) > torch.arange(t_tot, t_tot + s_loc).unsqueeze(1), -1e9)
        ref0 = torch.matmul(F.softmax(sc0, dim=-1), v_all0)
        err_el = float((ref0 - el_low.layer_banks[0].forward_fused_attention(q_loc.bfloat16(), k_loc.bfloat16(), v_loc.bfloat16(), scale=scale).float()).abs().mean().item())
        err_fix = float((ref0 - single_fixed.layer_banks[0].forward_fused_attention(q_loc.bfloat16(), k_loc.bfloat16(), v_loc.bfloat16(), scale=scale).float()).abs().mean().item())
        self.assertLess(err_el, err_fix * 0.5)

        # Verify PagedSharedLatentDirectoryPool + MultiSlotLayerWeightDictionaryPool multi-segment decode & prefill + slot cleanup!
        class _DummyAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = n_q
                self.num_kv_heads = n_kv
                self.head_dim = d

        class _DummySelfAttn(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = _DummyAttn()

        class _DummyLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _DummySelfAttn()
                self.dummy_p = torch.nn.Parameter(torch.zeros(1))

        class _DummyInner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([_DummyLayer() for _ in range(n_layers)])

        class _DummyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = _DummyInner()

        m_pool = _DummyModel()
        install_paged_latent_index_weight_pools(
            m_pool, max_slots=2, layer_group_size=2, num_blocks_per_group=16, block_size=64, max_rank=128, page_storage_bits=8
        )
        dp0 = m_pool._paged_latent_dir_pools[0]
        free_aux_before = len(dp0._free_aux_rows)
        meta_load = load_receipt_into_paged_latent_slot(m_pool, 1, el_low)
        self.assertEqual(meta_load["num_elastic_segments"], el_low.num_segments)
        self.assertEqual(len(dp0._free_aux_rows), free_aux_before - (el_low.num_segments - 1))

        # Check decode & varlen prefill against ElasticSegmentedLatentLayerBank
        wp0 = m_pool.model.layers[0].self_attn.attn.latent_weight_pool
        q_step = q_loc[:, :, -1, :].bfloat16()  # [1, n_q, d]
        sc_loc_step = torch.einsum("bkgsd,bktd->bkgst", q_step.float().view(1, n_kv, group_sz, 1, d), k_loc) * scale
        lse_step = torch.logsumexp(sc_loc_step, dim=-1).reshape(1, n_q, 1)
        o_step = torch.einsum("bkgst,bktd->bkgsd", F.softmax(sc_loc_step, dim=-1), v_loc).reshape(1, 1, n_q, d).bfloat16()
        out_pool_dec = wp0.merge_decode_cudagraph_safe(q_step, o_step, lse_step, torch.tensor([1], dtype=torch.int64), scale)
        out_ref_dec = el_low.layer_banks[0].forward_fused_attention(q_step.unsqueeze(2), k_loc.bfloat16(), v_loc.bfloat16(), is_causal_local=False, scale=scale).squeeze(2).unsqueeze(1)
        self.assertLess(float((out_pool_dec.float() - out_ref_dec.float()).abs().max().item()), 2e-2)

        # Varlen prefill across all s_loc=4 tokens
        sc_pf = torch.einsum("bkgsd,bktd->bkgst", q_loc.view(1, n_kv, group_sz, s_loc, d), k_loc) * scale
        sc_pf = sc_pf.masked_fill(torch.arange(s_loc).unsqueeze(0) > torch.arange(s_loc).unsqueeze(1), -1e9)
        lse_pf = torch.logsumexp(sc_pf, dim=-1).reshape(n_q, s_loc)
        o_pf = torch.einsum("bkgst,bktd->bkgsd", F.softmax(sc_pf, dim=-1), v_loc).permute(0, 3, 1, 2, 4).reshape(s_loc, n_q, d).bfloat16()
        # Regression check: in-place mutated cu_seqlens_q (reused data_ptr across consecutive prefill steps!)
        cu_reused = torch.tensor([0, 2], dtype=torch.int32)
        _ = wp0.merge_prefill_varlen(
            q_loc[:, :, :2, :].permute(0, 2, 1, 3).reshape(2, n_q, d).bfloat16(),
            o_pf[:2],
            lse_pf[:, :2],
            cu_reused,
            [1],
            scale,
        )
        cu_reused[1] = s_loc  # Mutate in-place -> identical data_ptr() and numel()!
        out_pool_pf = wp0.merge_prefill_varlen(
            q_loc.permute(0, 2, 1, 3).reshape(s_loc, n_q, d).bfloat16(),
            o_pf,
            lse_pf,
            cu_reused,
            [1],
            scale,
        )
        out_ref_pf = el_low.layer_banks[0].forward_fused_attention(q_loc.bfloat16(), k_loc.bfloat16(), v_loc.bfloat16(), is_causal_local=True, scale=scale).permute(0, 2, 1, 3).reshape(s_loc, n_q, d)
        self.assertLess(float((out_pool_pf.float() - out_ref_pf.float()).abs().max().item()), 2e-2)

        clear_paged_latent_slot(m_pool, 1)
        self.assertEqual(len(dp0._free_aux_rows), free_aux_before)


if __name__ == "__main__":
    unittest.main()
