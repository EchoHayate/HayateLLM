from __future__ import annotations

import math
import unittest
import torch

from tinyvllm.lora.streaming_lsm_kv_field import (
    PackedLayerWeightSlice,
    StreamingLSMWeightLayer,
    combine_neural_field_with_live_kv,
)
from tinyvllm.lora.triton_windowed_exp_field import (
    CompiledWindowedWeightLayer,
    _rotate_delta_pytorch,
    seal_window_layer_batched_omp_fast,
)


class TestTritonWindowedExpField(unittest.TestCase):
    def test_compiled_windowed_layer_matches_streaming_lsm_and_live_kv_merge(self) -> None:
        torch.manual_seed(101)
        d = 64
        half = d // 2
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))

        sink_k = torch.randn(2, 3, d) * 0.5
        sink_v = torch.randn(2, 3, d) * 0.5
        lsm = StreamingLSMWeightLayer(4, 2, d, sink_k, sink_v)

        sketch = torch.randn(2, 16, d)
        # Window 0: ragged widths (12, 28)
        sl0 = PackedLayerWeightSlice.from_head_lists(
            1, 3, 103,
            [torch.randn(12, d) * 0.6, torch.randn(28, d) * 0.6],
            [torch.randn(12) * 0.2, torch.randn(28) * 0.2],
            [torch.randn(12, d) * 0.6, torch.randn(28, d) * 0.6],
            sketch,
        )
        # Window 1: ragged widths (20, 10)
        sl1 = PackedLayerWeightSlice.from_head_lists(
            1, 103, 203,
            [torch.randn(20, d) * 0.6, torch.randn(10, d) * 0.6],
            [torch.randn(20) * 0.2, torch.randn(10) * 0.2],
            [torch.randn(20, d) * 0.6, torch.randn(10, d) * 0.6],
            sketch,
        )
        lsm.append_l1_slice(sl0)
        lsm.append_l1_slice(sl1)

        comp = CompiledWindowedWeightLayer.from_streaming_lsm_layer(lsm, inv_freq, lag_step=96, lag_cap=384)
        self.assertEqual(comp.num_windows, 2)
        self.assertEqual(comp.used_neurons, 12 + 28 + 20 + 10)

        # Test at extreme sequence clock pos = 180,000!
        n_tok = 5
        q_unrot = torch.randn(n_tok, 4, d) * 0.6
        q_pos = torch.arange(180000, 180000 + n_tok, dtype=torch.long)
        u_loc = torch.arange(0, n_tok, dtype=torch.int32)
        q_rot = _rotate_delta_pytorch(q_unrot, q_pos.float(), inv_freq)

        mu_comp, lse_comp = comp.forward_fused(q_rot, q_pos, u_loc, has_active_live_tail=False)

        # Reference via StreamingLSMWeightLayer with explicit per-slice rotated queries
        q_sink = _rotate_delta_pytorch(q_unrot, 2048.0 + u_loc.float(), inv_freq).permute(1, 0, 2).unsqueeze(0)
        q_w0 = _rotate_delta_pytorch(q_unrot, 96.0 + u_loc.float(), inv_freq).permute(1, 0, 2).unsqueeze(0)
        q_w1 = _rotate_delta_pytorch(q_unrot, 0.0 + u_loc.float(), inv_freq).permute(1, 0, 2).unsqueeze(0)
        mu_ref, lse_ref = lsm.query_field(q_sink, q_states_per_slice=[q_w0, q_w1])
        mu_ref = mu_ref[0].permute(1, 0, 2)
        lse_ref = lse_ref[0, :, :, 0].permute(1, 0)

        self.assertTrue(torch.allclose(mu_comp.float(), mu_ref.float(), atol=2e-3))
        self.assertTrue(torch.allclose(lse_comp.float(), lse_ref.float(), atol=2e-3))

        # Test fused active live-window merge (`has_active_live_tail=True`)
        live_k = torch.randn(1, 2, 16, d) * 0.5
        live_v = torch.randn(1, 2, 16, d) * 0.5
        k_rep = live_k.repeat_interleave(2, dim=1)
        v_rep = live_v.repeat_interleave(2, dim=1)
        q_4d = q_rot.permute(1, 0, 2).unsqueeze(0)  # [1, 4, n_tok, d]
        sc = 1.0 / math.sqrt(float(d))
        z_live = torch.matmul(q_4d.float(), k_rep.float().transpose(-1, -2)) * sc
        live_lse = torch.logsumexp(z_live, dim=-1)  # [1, 4, n_tok] -> [4, n_tok]
        live_o = torch.matmul(torch.softmax(z_live, dim=-1), v_rep.float())[0].permute(1, 0, 2)  # [n_tok, 4, d]

        mu_fused, _ = comp.forward_fused(
            q_rot, q_pos, u_loc, has_active_live_tail=True, live_o=live_o, live_lse=live_lse[0]
        )

        # Reference merge (`has_active_live_tail=True` shifts sealed windows by +96 -> lags 192, 96)
        q_w0_live = _rotate_delta_pytorch(q_unrot, 192.0 + u_loc.float(), inv_freq).permute(1, 0, 2).unsqueeze(0)
        q_w1_live = _rotate_delta_pytorch(q_unrot, 96.0 + u_loc.float(), inv_freq).permute(1, 0, 2).unsqueeze(0)
        f_mu_l, f_ell_l = lsm.query_field(q_sink, q_states_per_slice=[q_w0_live, q_w1_live])
        ref_merged = combine_neural_field_with_live_kv(q_4d, f_mu_l, f_ell_l, live_k, live_v, is_causal_local=False, scale=sc)
        ref_merged_3d = ref_merged[0].permute(1, 0, 2)
        self.assertTrue(torch.allclose(mu_fused.float(), ref_merged_3d.float(), atol=2e-3))

    def test_batched_omp_fast_adaptive_head_sealing(self) -> None:
        torch.manual_seed(202)
        d = 32
        t_ctx = 96
        # Head 0: 4 repeated clusters (compresses easily at lowest ratio 0.12!)
        # Head 1: 32 orthogonal high-norm needles (steps up to higher ratio!)
        k0 = torch.randn(4, d).repeat(24, 1) + 0.01 * torch.randn(t_ctx, d)
        v0 = torch.randn(4, d).repeat(24, 1) + 0.01 * torch.randn(t_ctx, d)
        k1 = torch.randn(t_ctx, d) * 2.2
        v1 = torch.randn(t_ctx, d) * 2.2
        k_win = torch.stack([k0, k1], dim=0)
        v_win = torch.stack([v0, v1], dim=0)

        q_tr = torch.randn(2, 256, d)
        q_vl = q_tr[:, :64, :] + 0.03 * torch.randn(2, 64, d)
        cos_0 = torch.ones(d)
        sin_0 = torch.zeros(d)

        wk_l, wb_l, wv_l, errs = seal_window_layer_batched_omp_fast(
            k_win, v_win, q_tr, q_vl, cos_0, sin_0,
            rel_error_tol=0.03,
            candidate_ratios=(0.15, 0.45, 0.85),
            polish_steps=18,
        )
        self.assertEqual(len(wk_l), 2)
        self.assertLess(wk_l[0].shape[0], wk_l[1].shape[0])
        self.assertLess(errs[0], 0.03)

    def test_multislot_windowed_pool_decode_and_prefill_parity(self) -> None:
        from tinyvllm.lora.triton_windowed_exp_field import (
            MultiSlotWindowedExpFieldPool,
            build_windowed_exp_field_template_fast,
        )
        from tinyvllm.utils.context import reset_context, set_context

        torch.manual_seed(303)
        d = 128
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / float(d)))
        rec1 = build_windowed_exp_field_template_fast(
            1, 8, 2, d, 400, sink_tokens=4, num_windows=2, neurons_per_window_head=24, seed=11, device="cpu"
        )
        rec2 = build_windowed_exp_field_template_fast(
            1, 8, 2, d, 600, sink_tokens=4, num_windows=3, neurons_per_window_head=20, seed=22, device="cpu"
        )

        step_cache: dict = {}
        pool = MultiSlotWindowedExpFieldPool(
            8, 2, d, inv_freq,
            max_slots=4, max_windows_per_slot=4, max_neurons_per_slot_head=128,
            is_first_layer=True, shared_step_cache=step_cache, device="cpu",
        )
        pool.load_slot(1, rec1.per_layer_sink_k[0], rec1.per_layer_sink_v[0], rec1.per_layer_slices[0])
        pool.load_slot(2, rec2.per_layer_sink_k[0], rec2.per_layer_sink_v[0], rec2.per_layer_slices[0])

        # Reference single-slot CompiledWindowedWeightLayer for Slot 1 & Slot 2
        c1 = CompiledWindowedWeightLayer(8, 2, d, inv_freq, rec1.per_layer_sink_k[0], rec1.per_layer_sink_v[0], lag_cap=16384, use_true_window_spans=True, device="cpu")
        for sl in rec1.per_layer_slices[0]:
            c1.append_packed_window(sl)
        c2 = CompiledWindowedWeightLayer(8, 2, d, inv_freq, rec2.per_layer_sink_k[0], rec2.per_layer_sink_v[0], lag_cap=16384, use_true_window_spans=True, device="cpu")
        for sl in rec2.per_layer_slices[0]:
            c2.append_packed_window(sl)

        # Decode batch of 4: [slot 1, slot 0 (inactive), slot 2, slot 1]
        q_dec = torch.randn(4, 8, d, dtype=torch.bfloat16)
        o_loc = torch.randn(4, 1, 8, d, dtype=torch.bfloat16) * 0.3
        lse_loc = torch.randn(4, 8, 1, dtype=torch.float32)
        slots_b = torch.tensor([1, 0, 2, 1], dtype=torch.int64)
        ctx_lens = torch.tensor([15, 10, 25, 40], dtype=torch.int32)
        sc = 1.0 / math.sqrt(float(d))

        set_context(False, context_lens=ctx_lens)
        try:
            merged_dec = pool.merge_decode_cudagraph_safe(q_dec, o_loc, lse_loc, slots_b, sc)
        finally:
            reset_context()

        # Slot 0 row passes through untouched
        self.assertTrue(torch.equal(merged_dec[1], o_loc[1]))
        # Slot 1 & Slot 2 rows match exact CompiledWindowedWeightLayer reference
        ref0, _ = c1.forward_fused(q_dec[0:1], torch.tensor([14]), torch.tensor([14], dtype=torch.int32), live_o=o_loc[0:1, 0], live_lse=lse_loc[0:1, :, 0], sm_scale=sc)
        ref2, _ = c2.forward_fused(q_dec[2:3], torch.tensor([24]), torch.tensor([24], dtype=torch.int32), live_o=o_loc[2:3, 0], live_lse=lse_loc[2:3, :, 0], sm_scale=sc)
        self.assertTrue(torch.allclose(merged_dec[0, 0].float(), ref0[0].float(), atol=1e-2))
        self.assertTrue(torch.allclose(merged_dec[2, 0].float(), ref2[0].float(), atol=1e-2))

        # Prefill varlen: seq 0 (len 3, slot 2), seq 1 (len 2, slot 0)
        q_pref = torch.randn(5, 8, d, dtype=torch.bfloat16)
        o_pref = torch.randn(5, 8, d, dtype=torch.bfloat16) * 0.3
        lse_pref = torch.randn(8, 5, dtype=torch.float32)
        cu_q = torch.tensor([0, 3, 5], dtype=torch.int32)
        set_context(True, cu_seqlens_q=cu_q, cu_seqlens_k=cu_q)
        try:
            merged_pref = pool.merge_prefill_varlen(q_pref, o_pref, lse_pref, cu_q, (2, 0), sc)
        finally:
            reset_context()
        self.assertTrue(torch.equal(merged_pref[3:5], o_pref[3:5]))
        ref_p, _ = c2.forward_fused(q_pref[:3], torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2], dtype=torch.int32), live_o=o_pref[:3], live_lse=lse_pref[:, :3].t(), sm_scale=sc)
        self.assertTrue(torch.allclose(merged_pref[:3].float(), ref_p.float(), atol=1e-2))

    def test_tp2_head_sharding_parity(self) -> None:
        from torch import nn
        from tinyvllm.lora.triton_windowed_exp_field import (
            MultiSlotWindowedExpFieldPool,
            build_windowed_exp_field_template_fast,
            load_windowed_receipt_into_slot,
        )
        from tinyvllm.utils.context import reset_context, set_context

        torch.manual_seed(404)
        d = 128
        inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, d, 2, dtype=torch.float32) / float(d)))
        full_rec = build_windowed_exp_field_template_fast(
            1, 8, 4, d, 500, sink_tokens=4, num_windows=2, neurons_per_window_head=16, seed=77, device="cpu"
        )

        class _DummyModel(nn.Module):
            pass

        m_full = _DummyModel()
        p_full = MultiSlotWindowedExpFieldPool(8, 4, d, inv_freq, max_slots=2, max_windows_per_slot=4, max_neurons_per_slot_head=64, is_first_layer=True, device="cpu")
        m_full._windowed_exp_field_pools = [p_full]  # type: ignore[attr-defined]
        load_windowed_receipt_into_slot(m_full, 1, full_rec, tp_rank=0, tp_size=1)

        m_tp0, m_tp1 = _DummyModel(), _DummyModel()
        p_tp0 = MultiSlotWindowedExpFieldPool(4, 2, d, inv_freq, max_slots=2, max_windows_per_slot=4, max_neurons_per_slot_head=64, is_first_layer=True, device="cpu")
        p_tp1 = MultiSlotWindowedExpFieldPool(4, 2, d, inv_freq, max_slots=2, max_windows_per_slot=4, max_neurons_per_slot_head=64, is_first_layer=True, device="cpu")
        m_tp0._windowed_exp_field_pools = [p_tp0]  # type: ignore[attr-defined]
        m_tp1._windowed_exp_field_pools = [p_tp1]  # type: ignore[attr-defined]
        load_windowed_receipt_into_slot(m_tp0, 1, full_rec, tp_rank=0, tp_size=2)
        load_windowed_receipt_into_slot(m_tp1, 1, full_rec, tp_rank=1, tp_size=2)

        q = torch.randn(2, 8, d, dtype=torch.bfloat16)
        o_l = torch.randn(2, 1, 8, d, dtype=torch.bfloat16) * 0.2
        lse_l = torch.randn(2, 8, 1, dtype=torch.float32)
        sl = torch.tensor([1, 1], dtype=torch.int64)
        sc = 1.0 / math.sqrt(float(d))

        set_context(False, context_lens=torch.tensor([12, 20], dtype=torch.int32))
        try:
            out_full = p_full.merge_decode_cudagraph_safe(q, o_l, lse_l, sl, sc)
            out_0 = p_tp0.merge_decode_cudagraph_safe(q[:, :4, :], o_l[:, :, :4, :], lse_l[:, :4, :], sl, sc)
            out_1 = p_tp1.merge_decode_cudagraph_safe(q[:, 4:, :], o_l[:, :, 4:, :], lse_l[:, 4:, :], sl, sc)
        finally:
            reset_context()

        out_cat = torch.cat([out_0, out_1], dim=2)
        self.assertTrue(torch.allclose(out_full.float(), out_cat.float(), atol=1e-4))

    def test_online_l1_eviction_windowed_archiver_and_llama3_rope(self) -> None:
        from types import SimpleNamespace
        from torch import nn
        from tinyvllm.layers.attention import Attention
        from tinyvllm.lora.triton_windowed_exp_field import (
            WindowedExpFieldL1EvictionArchiver,
            install_windowed_exp_field_pools,
        )

        torch.manual_seed(505)
        d = 128

        class _ToyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn0 = Attention(num_heads=8, head_dim=d, scale=1.0 / math.sqrt(float(d)), num_kv_heads=2)
                self.p = nn.Parameter(torch.zeros(1))

        m = _ToyModel()
        # Simulate Llama-3.1 HF config where top-level `rope_theta` is None and lives inside `rope_scaling`
        llama_cfg = SimpleNamespace(
            rope_theta=None,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
                "rope_theta": 500000.0,
            },
        )
        pools = install_windowed_exp_field_pools(
            m, max_slots=1, max_windows_per_slot=4, max_neurons_per_slot_head=64, hf_config=llama_cfg
        )
        self.assertEqual(len(pools), 1)
        self.assertEqual(pools[0].lag_cap, 32768)

        # Build synthetic 6D paged kv_cache: [2, L=1, B=4, bs=64, H_kv=2, D=128]
        kv_cache = torch.randn(2, 1, 4, 64, 2, d, dtype=torch.bfloat16) * 0.4
        arch = WindowedExpFieldL1EvictionArchiver(
            max_l0_slots=1,
            max_l2_entries=2,
            min_archive_tokens=64,
            keep_tail_tokens=8,
            sink_tokens=4,
            window_size=60,
            neurons_per_window_head=16,
            polish_steps=2,
            use_omp=True,
        )
        # Odd token length `131` inside `@torch.inference_mode()` tests both variable-length `min_w_len != max_w_len`
        # AND calling Batched Block-OMP + Adam polish from C++17 `generate_fast` (`@torch.inference_mode()`)!
        pref_a = list(range(10, 10 + 131))
        with torch.inference_mode():
            ent_a = arch.archive_victim_from_kv_cache(
                key="docA",
                prefix_tokens=pref_a,
                block_ids=[0, 1, 2],
                num_tokens=131,
                kv_cache=kv_cache,
                model=m,
                num_q_heads=8,
            )
        self.assertIsNotNone(ent_a)
        self.assertEqual(ent_a.l0_slot_id, 1)

        # Live L1 bypass check
        q_a = pref_a + [999, 1000]
        rew_live, sl_live = arch.match_and_promote_if_needed(q_a, model=m, has_live_l1_fn=lambda _p: True)
        self.assertEqual(sl_live, 0)
        self.assertEqual(len(rew_live), len(q_a))
        self.assertEqual(arch.stats["l1_hot_bypasses"], 1)

        # Direct L0 hit check
        rew_hit, sl_hit = arch.match_and_promote_if_needed(q_a, model=m, has_live_l1_fn=lambda _p: False)
        self.assertEqual(sl_hit, 1)
        self.assertEqual(rew_hit, [999, 1000])
        self.assertEqual(arch.stats["l0_direct_hits"], 1)

        # Archive second entry -> overflows L0=1 into CPU L2 backup, then promotes on demand!
        pref_b = list(range(500, 500 + 128))
        ent_b = arch.archive_victim_from_kv_cache(
            key="docB",
            prefix_tokens=pref_b,
            block_ids=[1, 3],
            num_tokens=128,
            kv_cache=kv_cache,
            model=m,
            num_q_heads=8,
        )
        self.assertEqual(ent_b.l0_slot_id, 0)
        rew_b, sl_b = arch.match_and_promote_if_needed(pref_b + [777], model=m)
        self.assertEqual(sl_b, 1)
        self.assertEqual(rew_b, [777])
        self.assertEqual(arch.stats["l2_to_l0_wakeups"], 1)

    def test_piggyback_prefill_true_q_sketch_and_async_bg_tp_wakeup(self) -> None:
        from pathlib import Path
        from torch import nn
        from tinyvllm.layers.attention import Attention
        from tinyvllm.lora.triton_windowed_exp_field import (
            WindowedExpFieldL1EvictionArchiver,
            install_windowed_exp_field_pools,
        )
        from tinyvllm.utils.context import reset_context, set_context

        torch.manual_seed(606)
        d = 128

        class _ToyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn0 = Attention(num_heads=8, head_dim=d, scale=1.0 / math.sqrt(float(d)), num_kv_heads=2)
                self.p = nn.Parameter(torch.zeros(1))

        m0 = _ToyModel()
        m1 = _ToyModel()
        p0 = install_windowed_exp_field_pools(m0, max_slots=1, max_windows_per_slot=4, max_neurons_per_slot_head=96)[0]
        p1 = install_windowed_exp_field_pools(m1, max_slots=1, max_windows_per_slot=4, max_neurons_per_slot_head=96)[0]

        # Bind `[num_blocks=4, spb=4, H_q=8, D=128]` for block_size=64 -> stride=16!
        q_sk = torch.zeros(4, 4, 8, d, dtype=torch.float16)
        p0.bind_paged_q_sketch(q_sk, block_size=64)
        p1.bind_paged_q_sketch(q_sk.clone(), block_size=64)

        # Simulate L1 Prefill with anisotropic `W_Q + q_norm` (`12x` channel outlier on first 8 dims!)
        n_tok = 160
        q_raw = torch.randn(n_tok, 8, d, dtype=torch.bfloat16) * 0.3
        q_raw[:, :, :8] *= 12.0
        # Physical blocks `[2, 0, 3]` (`192` slots)
        slot_map = torch.tensor([2 * 64 + i if i < 64 else (0 * 64 + (i - 64) if i < 128 else 3 * 64 + (i - 128)) for i in range(n_tok)], dtype=torch.int32)
        set_context(True, slot_mapping=slot_map, latent_dir_has_active=False)
        try:
            p0.record_prefill_pre_rope_q(q_raw.view(n_tok, -1))
            p1.record_prefill_pre_rope_q(q_raw.view(n_tok, -1))
        finally:
            reset_context()

        # Verify strided positions `0, 16, 32, ...` landed in physical blocks `2, 0, 3`!
        self.assertTrue(torch.allclose(q_sk[2, 0].float(), q_raw[0].float(), atol=5e-2))
        self.assertTrue(torch.allclose(q_sk[0, 1].float(), q_raw[80].float(), atol=5e-2))
        self.assertTrue(torch.allclose(q_sk[3, 1].float(), q_raw[144].float(), atol=5e-2))

        kv_cache = torch.randn(2, 1, 4, 64, 2, d, dtype=torch.bfloat16) * 0.4
        arch0 = WindowedExpFieldL1EvictionArchiver(
            max_l0_slots=1,
            max_l2_entries=2,
            min_archive_tokens=64,
            keep_tail_tokens=8,
            sink_tokens=4,
            window_size=75,
            neurons_per_window_head=28,
            polish_steps=3,
            use_omp=True,
            adaptive_head_ratios=True,
            async_background=True,
        )
        arch1 = WindowedExpFieldL1EvictionArchiver(
            max_l0_slots=1,
            max_l2_entries=2,
            min_archive_tokens=64,
            keep_tail_tokens=8,
            sink_tokens=4,
            window_size=75,
            neurons_per_window_head=28,
            polish_steps=3,
            use_omp=True,
            adaptive_head_ratios=True,
            async_background=True,
        )
        pref_1 = list(range(100, 100 + n_tok))
        pref_2 = list(range(500, 500 + 128))
        arch0.submit_async_background_victim(key="u1", prefix_tokens=pref_1, block_ids=[2, 0, 3], num_tokens=n_tok, kv_cache=kv_cache, model=m0, num_q_heads=8)
        arch1.submit_async_background_victim(key="u1", prefix_tokens=pref_1, block_ids=[2, 0, 3], num_tokens=n_tok, kv_cache=kv_cache, model=m1, num_q_heads=8)
        arch0.submit_async_background_victim(key="u2", prefix_tokens=pref_2, block_ids=[1, 2], num_tokens=128, kv_cache=kv_cache, model=m0, num_q_heads=8)
        arch1.submit_async_background_victim(key="u2", prefix_tokens=pref_2, block_ids=[1, 2], num_tokens=128, kv_cache=kv_cache, model=m1, num_q_heads=8)

        unp0 = arch0.flush_background_archives()
        _ = arch1.flush_background_archives()
        self.assertEqual(len(unp0), 2)
        self.assertEqual(arch0.stats["async_bg_archives"], 2)
        self.assertEqual(arch0._store["u1"].l0_slot_id, 1)
        self.assertEqual(arch0._store["u2"].l0_slot_id, 0)

        # Promote `u2` on Rank 0 and mirror via `force_promote_key_to_slot` on Rank 1!
        ev_box = [0]
        rew2, s2 = arch0.match_and_promote_if_needed(
            pref_2 + [42], model=m0, on_slot_evicted_fn=lambda old_s: ev_box.__setitem__(0, old_s)
        )
        self.assertEqual(s2, 1)
        self.assertEqual(rew2, [42])
        ok_tp = arch1.force_promote_key_to_slot("u2", slot_id=s2, evicted_slot_id=ev_box[0], model=m1)
        self.assertTrue(ok_tp)
        self.assertEqual(arch1._store["u2"].l0_slot_id, 1)

        # Verify CLI entrypoints expose `--windowed-pure-weight` & `windowed-pure-weight` demo
        repo_root = Path(__file__).resolve().parents[1]
        self.assertIn("--windowed-pure-weight", (repo_root / "tinyvllm/entrypoints/openai_server.py").read_text("utf-8"))
        self.assertIn("windowed-pure-weight", (repo_root / "example.py").read_text("utf-8"))

    def test_pass1_q_sketch_disabled_by_default_and_l3_kl_circuit_breaker_plus_true_q_echo(self) -> None:
        import tempfile
        from pathlib import Path
        from torch import nn
        from tinyvllm.config import Config
        from tinyvllm.layers.attention import Attention
        from tinyvllm.layers.layernorm import RMSNorm
        from tinyvllm.layers.rotary_embedding import get_rope
        from tinyvllm.lora.triton_windowed_exp_field import (
            WindowedExpFieldL1EvictionArchiver,
            install_windowed_exp_field_pools,
            load_windowed_receipt_from_l3,
            save_windowed_receipt_to_l3,
        )

        torch.manual_seed(707)
        with tempfile.TemporaryDirectory() as tmp:
            import json
            (Path(tmp) / "config.json").write_text(
                json.dumps({"model_type": "qwen3", "max_position_embeddings": 32768, "hidden_size": 256, "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 1}),
                encoding="utf-8",
            )
            cfg = Config(model=tmp, windowed_exp_field_mode=True, latent_dir_max_slots=2)
            self.assertFalse(cfg.windowed_exp_field_enable_pass1_q_sketch)

            d = 64
            h_q, h_kv = 4, 2
            hidden = h_q * d

            class _MiniSelfAttn(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.num_heads = h_q
                    self.num_kv_heads = h_kv
                    self.head_dim = d
                    self.q_size = h_q * d
                    self.kv_size = h_kv * d
                    self.scaling = 1.0 / math.sqrt(float(d))
                    self.qkv_proj = nn.Linear(hidden, self.q_size + 2 * self.kv_size, bias=False)
                    self.o_proj = nn.Linear(self.q_size, hidden, bias=False)
                    self.q_norm = RMSNorm(d, eps=1e-6)
                    self.k_norm = RMSNorm(d, eps=1e-6)
                    self.rotary_emb = get_rope(d, rotary_dim=d, max_position=4096, base=1000000.0)
                    self.attn = Attention(num_heads=h_q, head_dim=d, scale=self.scaling, num_kv_heads=h_kv)

            class _MiniLayer(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.input_layernorm = RMSNorm(hidden, eps=1e-6)
                    self.self_attn = _MiniSelfAttn()
                    self.post_attention_layernorm = RMSNorm(hidden, eps=1e-6)
                    self.mlp = nn.Sequential(nn.Linear(hidden, hidden, bias=False), nn.SiLU(), nn.Linear(hidden, hidden, bias=False))

            class _MiniInner(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.embed_tokens = nn.Embedding(512, hidden)
                    self.layers = nn.ModuleList([_MiniLayer()])

            class _MiniCausalLM(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.model = _MiniInner()

            lm = _MiniCausalLM().to(torch.float32)
            install_windowed_exp_field_pools(lm, max_slots=2, max_windows_per_slot=4, max_neurons_per_slot_head=128)
            kv_cache = torch.randn(2, 1, 4, 64, h_kv, d, dtype=torch.bfloat16) * 0.8

            l3_dir = Path(tmp) / "l3_pure_weights"
            arch = WindowedExpFieldL1EvictionArchiver(
                max_l0_slots=1,
                max_l2_entries=2,
                min_archive_tokens=48,
                keep_tail_tokens=8,
                sink_tokens=4,
                window_size=40,
                neurons_per_window_head=24,
                polish_steps=3,
                use_omp=True,
                use_true_q_echo=True,
                enable_kl_circuit_breaker=False,
                l3_cache_dir=str(l3_dir),
            )
            pref = [5 + (i % 120) for i in range(84)]
            ent = arch.archive_victim_from_kv_cache(
                key="true_q_doc",
                prefix_tokens=pref,
                block_ids=[0, 1],
                num_tokens=len(pref),
                kv_cache=kv_cache,
                model=lm,
                num_q_heads=h_q,
            )
            self.assertIsNotNone(ent)
            self.assertEqual(arch.stats["true_q_echo_compiles"], 1)
            self.assertEqual(arch.stats["l3_saves"], 1)
            self.assertGreater(ent.segment_tokens_used, 0)

            # Restart fresh archiver pointing at same L3 NVMe directory -> reloads & verifies SHA256!
            lm_fresh = _MiniCausalLM().to(torch.float32)
            install_windowed_exp_field_pools(lm_fresh, max_slots=2, max_windows_per_slot=4, max_neurons_per_slot_head=128)
            arch_restarted = WindowedExpFieldL1EvictionArchiver(
                max_l0_slots=1,
                max_l2_entries=2,
                min_archive_tokens=48,
                l3_cache_dir=str(l3_dir),
            )
            rew, sl_id = arch_restarted.match_and_promote_if_needed(pref + [321, 322], model=lm_fresh)
            self.assertEqual(sl_id, 1)
            self.assertEqual(rew, [321, 322])
            self.assertEqual(arch_restarted.stats["l3_reloads"], 1)

            # Tamper guard on L3 file must raise ValueError on SHA256 mismatch
            pt_file = save_windowed_receipt_to_l3(l3_dir, "tamper_test", pref, arch_restarted._store["true_q_doc"].cpu_backup)
            raw_bytes = bytearray(pt_file.read_bytes())
            raw_bytes[-4] ^= 0xFF
            pt_file.write_bytes(bytes(raw_bytes))
            with self.assertRaises(ValueError):
                load_windowed_receipt_from_l3(pt_file)

            # Stage-3 Probe Attention-KL Circuit Breaker trips when severely under-provisioned on sharp KV
            kv_sharp = torch.randn(2, 1, 4, 64, h_kv, d, dtype=torch.bfloat16) * 3.5
            arch_strict = WindowedExpFieldL1EvictionArchiver(
                max_l0_slots=1,
                max_l2_entries=2,
                min_archive_tokens=48,
                window_size=90,
                neurons_per_window_head=2,
                polish_steps=0,
                use_omp=False,
                use_true_q_echo=False,
                enable_kl_circuit_breaker=True,
                max_probe_kl_bits=0.02,
            )
            rejected = arch_strict.archive_victim_from_kv_cache(
                key="high_entropy_bad",
                prefix_tokens=list(range(10, 10 + 96)),
                block_ids=[0, 1],
                num_tokens=96,
                kv_cache=kv_sharp,
                model=lm,
                num_q_heads=h_q,
            )
            self.assertIsNone(rejected)
            self.assertEqual(arch_strict.stats["kl_circuit_breaker_trips"], 1)

    def test_hybrid_thin_dir_and_pure_weight_pool_plus_auto_hot_promotion(self) -> None:
        from torch import nn
        from tinyvllm.layers.attention import Attention
        from tinyvllm.lora.triton_windowed_exp_field import (
            AutoTieredHybridArchiver,
            install_hybrid_thin_and_pure_weight_pools,
        )
        from tinyvllm.utils.context import reset_context, set_context

        torch.manual_seed(808)
        d = 128

        class _ToySA(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = Attention(num_heads=8, head_dim=d, scale=1.0 / math.sqrt(float(d)), num_kv_heads=2)

        class _ToyLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = _ToySA()

        class _ToyInner(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([_ToyLayer()])

        class _ToyHybridModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = _ToyInner()
                self.p = nn.Parameter(torch.zeros(1))

        m = _ToyHybridModel()
        hyb_pools = install_hybrid_thin_and_pure_weight_pools(
            m,
            thin_max_slots=2,
            pure_max_slots=2,
            layer_group_size=1,
            num_blocks_per_group=16,
            block_size=64,
            max_blocks_per_slot=4,
            max_rank=32,
            max_windows_per_slot=4,
            max_neurons_per_slot_head=64,
        )
        self.assertEqual(len(hyb_pools), 1)

        arch = AutoTieredHybridArchiver(
            thin_max_l0_slots=2,
            pure_max_l0_slots=2,
            min_archive_tokens=64,
            keep_tail_tokens=8,
            promote_pure_weight_hits=3,
            thin_rank=32,
            pure_window_size=60,
            pure_neurons_per_window_head=20,
            pure_polish_steps=2,
        )
        kv_cache = torch.randn(2, 1, 4, 64, 2, d, dtype=torch.bfloat16) * 0.4
        pref = list(range(200, 200 + 128))
        ent = arch.archive_victim_from_kv_cache(
            key="tenant_hot",
            prefix_tokens=pref,
            block_ids=[0, 1],
            num_tokens=128,
            kv_cache=kv_cache,
            model=m,
            num_q_heads=8,
        )
        self.assertIsNotNone(ent)

        # Hits 1 & 2 serve from Modality B Thin-Dir (`slot_id in [1..2]`)
        _, s_hit1 = arch.match_and_promote_if_needed(pref + [11], model=m)
        _, s_hit2 = arch.match_and_promote_if_needed(pref + [12], model=m)
        self.assertIn(s_hit1, (1, 2))
        self.assertEqual(s_hit1, s_hit2)
        self.assertEqual(arch.stats["pure_weight_promotions"], 0)

        # Hit 3 crosses `promote_pure_weight_hits=3` -> automatically promotes to O(W) Pure-Weight (`slot_id > 2`)!
        rew3, s_hit3 = arch.match_and_promote_if_needed(pref + [13, 14], model=m)
        self.assertGreater(s_hit3, 2)
        self.assertEqual(rew3, [13, 14])
        self.assertEqual(arch.stats["pure_weight_promotions"], 1)

        # Verify mixed decode batch `[thin_slot=1, inactive=0, pure_slot=s_hit3]` runs cleanly in one forward!
        q_dec = torch.randn(3, 8, d, dtype=torch.bfloat16)
        o_loc = torch.randn(3, 1, 8, d, dtype=torch.bfloat16) * 0.2
        lse_loc = torch.randn(3, 8, 1, dtype=torch.float32)
        slot_vec = torch.tensor([1, 0, s_hit3], dtype=torch.int64)
        set_context(False, context_lens=torch.tensor([10, 10, 10], dtype=torch.int32))
        try:
            merged = hyb_pools[0].merge_decode_cudagraph_safe(q_dec, o_loc, lse_loc, slot_vec, 1.0 / math.sqrt(float(d)))
        finally:
            reset_context()
        self.assertEqual(tuple(merged.shape), (3, 1, 8, d))
        self.assertTrue(torch.equal(merged[1], o_loc[1]))

    def test_incremental_windowed_agent_session_o1_single_window_sealing(self) -> None:
        from torch import nn
        from tinyvllm.layers.attention import Attention
        from tinyvllm.layers.layernorm import RMSNorm
        from tinyvllm.layers.rotary_embedding import get_rope
        from tinyvllm.lora.triton_windowed_exp_field import (
            IncrementalWindowedAgentSession,
            install_windowed_exp_field_pools,
        )

        torch.manual_seed(909)
        d = 64
        h_q, h_kv = 4, 2
        hidden = h_q * d

        class _MiniSA(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.num_heads = h_q
                self.num_kv_heads = h_kv
                self.head_dim = d
                self.q_size = h_q * d
                self.kv_size = h_kv * d
                self.scaling = 1.0 / math.sqrt(float(d))
                self.qkv_proj = nn.Linear(hidden, self.q_size + 2 * self.kv_size, bias=False)
                self.o_proj = nn.Linear(self.q_size, hidden, bias=False)
                self.q_norm = RMSNorm(d, eps=1e-6)
                self.k_norm = RMSNorm(d, eps=1e-6)
                self.rotary_emb = get_rope(d, rotary_dim=d, max_position=4096, base=1000000.0)
                self.attn = Attention(num_heads=h_q, head_dim=d, scale=self.scaling, num_kv_heads=h_kv)

        class _MiniL(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.input_layernorm = RMSNorm(hidden, eps=1e-6)
                self.self_attn = _MiniSA()
                self.post_attention_layernorm = RMSNorm(hidden, eps=1e-6)
                self.mlp = nn.Sequential(nn.Linear(hidden, hidden, bias=False), nn.SiLU(), nn.Linear(hidden, hidden, bias=False))

        class _MiniM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(256, hidden)
                self.model.layers = nn.ModuleList([_MiniL()])

        lm = _MiniM().to(torch.float32)
        pools = install_windowed_exp_field_pools(lm, max_slots=2, max_windows_per_slot=6, max_neurons_per_slot_head=128)
        sess = IncrementalWindowedAgentSession(
            lm,
            slot_id=1,
            sink_tokens=4,
            window_size=40,
            candidate_ratios=(0.35,),
            polish_steps=3,
            max_train_probes=256,
        )
        r1 = sess.append_turn_tokens([10 + (i % 80) for i in range(50)])
        self.assertEqual(r1["newly_sealed_windows"], 1)
        self.assertEqual(r1["total_sealed_windows"], 1)
        self.assertEqual(r1["live_tail_len"], 6)
        self.assertEqual(int(pools[0].slot_num_win[0].item()), 1)

        r2 = sess.append_turn_tokens([30 + (i % 80) for i in range(82)])
        self.assertEqual(r2["newly_sealed_windows"], 2)
        self.assertEqual(r2["total_sealed_windows"], 3)
        self.assertEqual(r2["live_tail_len"], 8)
        self.assertEqual(int(pools[0].slot_num_win[0].item()), 3)


if __name__ == "__main__":
    unittest.main()
