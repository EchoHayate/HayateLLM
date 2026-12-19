from __future__ import annotations

import pathlib
import sys
import types
import unittest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if "tinyvllm" not in sys.modules:
    stub = types.ModuleType("tinyvllm")
    stub.__path__ = [str(REPO_ROOT / "tinyvllm")]
    sys.modules["tinyvllm"] = stub

from tinyvllm.lora.compressibility_gatekeeper import (
    diagnose_stage1_self_information_route,
    diagnose_stage2_svd_energy_and_compile,
    select_high_surprise_probe_spans,
    verify_stage3_micro_probe_kl_circuit_breaker,
)
from tinyvllm.lora.l1_eviction_archiver import (
    L1EvictionLatentArchiver,
    compute_inverse_rope_cos_sin,
)
from tinyvllm.lora.latent_index_weight_cache import (
    ElasticSegmentedLatentReceipt,
    LatentIndexWeightCompilationReceipt,
    classify_context_compression_route,
)


class TestCompressibilityGatekeeper(unittest.TestCase):
    def test_stage1_short_context_stays_in_l1(self) -> None:
        surprises = torch.full((1024,), 1.5, dtype=torch.float32)
        dec = diagnose_stage1_self_information_route(surprises, min_compress_tokens=4096)
        self.assertEqual(dec.recommended_route, "keep_l1_paged_kv")
        self.assertIn("short_context", dec.reason)

    def test_stage1_catches_digit_free_high_entropy_chat_vs_repetitive_numeric_logs(self) -> None:
        # Counterexample 1: Digit-free multi-fact chat (like LoCoMo) — 12% of tokens are unseen names/events (4.5 nats)
        locomo_surprises = torch.full((6000,), 0.8, dtype=torch.float32)
        locomo_surprises[::8] = 4.5
        dec_locomo = diagnose_stage1_self_information_route(locomo_surprises, min_compress_tokens=4096)
        self.assertEqual(dec_locomo.recommended_route, "latent_index_weight")

        # Counterexample 2: Repetitive timestamp server logs — first 40 tokens surprising, next 5960 predictable (0.15 nats)!
        rep_log_surprises = torch.full((6000,), 0.15, dtype=torch.float32)
        rep_log_surprises[:40] = 3.8
        dec_rep = diagnose_stage1_self_information_route(rep_log_surprises, min_compress_tokens=4096)
        self.assertEqual(dec_rep.recommended_route, "temporal_lora")

        # Also verify classify_context_compression_route text fallback handles repetitive logs & named entities!
        rep_log_txt = "\n".join(
            "2026-12-18 12:00:00 INFO worker=104 latency=12ms status=200 retries=0" for _ in range(120)
        )
        r_rep_txt = classify_context_compression_route(rep_log_txt)
        self.assertEqual(r_rep_txt["recommended_route"], "temporal_lora")
        self.assertLess(r_rep_txt["uniqueness_ratio"], 0.10)

        locomo_txt = " ".join(
            "Yesterday Caroline met Melanie in Seattle near Lincoln Park and discussed Austin concert tickets with Jordan and Taylor,"
            for _ in range(1)
        ) + " and later Evelyn visited Marcus in Boston while Sophia called Lucas from Denver about Claire and Ethan."
        r_loc_txt = classify_context_compression_route(locomo_txt)
        self.assertEqual(r_loc_txt["recommended_route"], "latent_index_weight")

    def test_stage2_svd_energy_gate_single_vs_autosplit_vs_reject(self) -> None:
        torch.manual_seed(42)
        # Paged kv_cache shape: [2, num_layers=4, num_blocks=20, bs=256, n_kv=4, h_dim=32]
        n_layers, n_blks, bs, n_kv, h_dim = 4, 20, 256, 4, 32
        n_tok = 4096
        blk_ids = list(range(16))
        cos_neg, sin_neg = compute_inverse_rope_cos_sin(n_tok, h_dim)

        # Case A: Low-rank structured KV (rank-8 latent structure) -> single dictionary accepted!
        kv_lowrank = torch.zeros((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16)
        u_base = torch.randn((n_tok, 8))
        for kv_i in range(2):
            for l_i in range(n_layers):
                v_base = torch.randn((8, n_kv * h_dim))
                mat = (u_base @ v_base).reshape(n_tok, n_kv, h_dim).to(torch.bfloat16)
                kv_lowrank[kv_i, l_i, :16] = mat.reshape(16, bs, n_kv, h_dim)

        d_single = diagnose_stage2_svd_energy_and_compile(
            kv_lowrank,
            blk_ids,
            n_tok,
            num_q_heads=8,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            rank=32,
            layer_group_size=2,
            candidate_segment_sizes=(2048, 1024),
        )
        self.assertTrue(d_single.accepted)
        self.assertEqual(d_single.num_segments, 1)
        self.assertIsInstance(d_single.receipt, LatentIndexWeightCompilationReceipt)
        self.assertGreaterEqual(d_single.single_dict_energy_ratio, 0.92)

        # Case B: Piecewise-local subspace shift across 4 segments (rank-24 per 1024-tok segment -> rank-96 globally!)
        # Single dict at rank=28 has low global energy, but splitting into 1024-tok segments recovers ~100% energy!
        kv_piecewise = torch.zeros((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16)
        for seg_idx in range(4):
            t0, t1 = seg_idx * 1024, (seg_idx + 1) * 1024
            u_seg = torch.randn((1024, 24))
            for kv_i in range(2):
                for l_i in range(n_layers):
                    v_seg = torch.randn((24, n_kv * h_dim))
                    mat_s = (u_seg @ v_seg).reshape(1024, n_kv, h_dim).to(torch.bfloat16)
                    kv_piecewise[kv_i, l_i, seg_idx * 4 : (seg_idx + 1) * 4] = mat_s.reshape(4, bs, n_kv, h_dim)

        d_split = diagnose_stage2_svd_energy_and_compile(
            kv_piecewise,
            blk_ids,
            n_tok,
            num_q_heads=8,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            rank=28,
            layer_group_size=2,
            single_dict_energy_threshold=0.92,
            min_accept_energy_threshold=0.85,
            candidate_segment_sizes=(2048, 1024),
        )
        self.assertTrue(d_split.accepted)
        self.assertGreater(d_split.num_segments, 1)
        self.assertIsInstance(d_split.receipt, ElasticSegmentedLatentReceipt)
        self.assertGreater(d_split.final_energy_ratio, d_split.single_dict_energy_ratio)

        # Case C: Pure isotropic full-rank Gaussian noise compressed to tiny rank=8 -> rejected back to L1!
        kv_noise = torch.randn((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16)
        d_rej = diagnose_stage2_svd_energy_and_compile(
            kv_noise,
            blk_ids,
            n_tok,
            num_q_heads=8,
            cos_neg_prefix_len=cos_neg,
            sin_neg_prefix_len=sin_neg,
            rank=8,
            layer_group_size=2,
            min_accept_energy_threshold=0.80,
            candidate_segment_sizes=(2048, 1024),
        )
        self.assertFalse(d_rej.accepted)
        self.assertIsNone(d_rej.receipt)
        self.assertIn("reject_to_l1", d_rej.reason)

    def test_stage3_micro_probe_kl_circuit_breaker(self) -> None:
        torch.manual_seed(7)
        toks = list(range(100, 500))
        surprises = torch.ones((400,), dtype=torch.float32) * 0.4
        surprises[120:144] = 5.2
        surprises[280:304] = 4.9
        spans = select_high_surprise_probe_spans(toks, surprises, num_probes=2, span_len=24)
        self.assertEqual(len(spans), 2)
        self.assertEqual(len(spans[0]), 24)

        full_logits = torch.randn((48, 1024), dtype=torch.float32) * 3.0
        good_comp_logits = full_logits + torch.randn_like(full_logits) * 0.05
        bad_comp_logits = torch.randn_like(full_logits) * 3.0

        ok_dec = verify_stage3_micro_probe_kl_circuit_breaker(full_logits, good_comp_logits)
        self.assertTrue(ok_dec.passed)
        self.assertFalse(ok_dec.circuit_tripped)
        self.assertEqual(ok_dec.fallback_action, "commit_compressed")

        trip_dec = verify_stage3_micro_probe_kl_circuit_breaker(full_logits, bad_comp_logits)
        self.assertFalse(trip_dec.passed)
        self.assertTrue(trip_dec.circuit_tripped)
        self.assertEqual(trip_dec.fallback_action, "fallback_to_l1_kv")

    def test_l1_eviction_archiver_adaptive_svd_gate_wiring(self) -> None:
        torch.manual_seed(99)
        n_layers, n_blks, bs, n_kv, h_dim = 4, 20, 256, 4, 32
        n_tok = 4096
        blk_ids = list(range(16))
        dummy_model = torch.nn.Linear(4, 4)

        arch = L1EvictionLatentArchiver(
            max_l0_slots=4,
            rank_k=28,
            rank_v=28,
            layer_group_size=2,
            adaptive_svd_gate=True,
        )

        # 1) Smooth low-rank KV -> auto-picks 1 single dictionary!
        kv_smooth = torch.zeros((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16)
        u_b = torch.randn((n_tok, 6))
        for kv_i in range(2):
            for l_i in range(n_layers):
                mat = (u_b @ torch.randn((6, n_kv * h_dim))).reshape(n_tok, n_kv, h_dim).to(torch.bfloat16)
                kv_smooth[kv_i, l_i, :16] = mat.reshape(16, bs, n_kv, h_dim)

        ent_smooth = arch.archive_victim_from_kv_cache(
            key="smooth",
            prefix_tokens=list(range(n_tok)),
            block_ids=blk_ids,
            num_tokens=n_tok,
            kv_cache=kv_smooth,
            model=dummy_model,
            num_q_heads=8,
        )
        self.assertIsNotNone(ent_smooth)
        self.assertEqual(len(ent_smooth.l2_segments), 1)

        # 2) Piecewise multi-topic KV -> auto-splits into 2 segments (2048 tokens/seg)!
        kv_piece = torch.zeros((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16)
        for seg_i in range(2):
            u_s = torch.randn((2048, 22))
            for kv_i in range(2):
                for l_i in range(n_layers):
                    mat_s = (u_s @ torch.randn((22, n_kv * h_dim))).reshape(2048, n_kv, h_dim).to(torch.bfloat16)
                    kv_piece[kv_i, l_i, seg_i * 8 : (seg_i + 1) * 8] = mat_s.reshape(8, bs, n_kv, h_dim)

        ent_piece = arch.archive_victim_from_kv_cache(
            key="piecewise",
            prefix_tokens=list(range(n_tok)),
            block_ids=blk_ids,
            num_tokens=n_tok,
            kv_cache=kv_piece,
            model=dummy_model,
            num_q_heads=8,
        )
        self.assertIsNotNone(ent_piece)
        self.assertEqual(len(ent_piece.l2_segments), 2)

        # 3) Pure incompressible noise -> auto-rejects!
        kv_noise = torch.randn((2, n_layers, n_blks, bs, n_kv, h_dim), dtype=torch.bfloat16)
        ent_rej = arch.archive_victim_from_kv_cache(
            key="noise",
            prefix_tokens=list(range(n_tok)),
            block_ids=blk_ids,
            num_tokens=n_tok,
            kv_cache=kv_noise,
            model=dummy_model,
            num_q_heads=8,
        )
        self.assertIsNone(ent_rej)
        self.assertEqual(arch.stats["svd_gate_rejections"], 1)

        # 4) Verify online Stage-1 tracking + Stage-3 Attention-KL Circuit Breaker inside L1EvictionLatentArchiver!
        arch_s3 = L1EvictionLatentArchiver(
            max_l0_slots=4,
            rank_k=4,
            rank_v=4,
            layer_group_size=2,
            adaptive_svd_gate=False,
            enable_kl_circuit_breaker=True,
            max_probe_attn_kl_nats=0.10,
        )
        s1_d = arch_s3.evaluate_stage1_route(token_surprises_nats=torch.full((6000,), 3.5))
        self.assertEqual(s1_d.recommended_route, "latent_index_weight")
        self.assertEqual(arch_s3.stats["stage1_routed_latent_dir"], 1)

        # High-rank KV forced into tiny rank_k=4 trips Stage-3 Attention KL Circuit Breaker!
        ent_trip = arch_s3.archive_victim_from_kv_cache(
            key="corrupted_r4",
            prefix_tokens=list(range(n_tok)),
            block_ids=blk_ids,
            num_tokens=n_tok,
            kv_cache=kv_noise * 3.0,
            model=dummy_model,
            num_q_heads=8,
        )
        self.assertIsNone(ent_trip)
        self.assertEqual(arch_s3.stats["kl_circuit_breaker_trips"], 1)


if __name__ == "__main__":
    unittest.main()
