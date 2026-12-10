from __future__ import annotations

import os
import pickle
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from torch import nn

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_THIS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if "tinyvllm" not in sys.modules:
    _pkg = types.ModuleType("tinyvllm")
    _pkg.__path__ = [os.path.join(_REPO_ROOT, "tinyvllm")]
    sys.modules["tinyvllm"] = _pkg

from tinyvllm.lora import (
    HierarchicalParametricCacheManager,
    PrefixLoRARegistry,
    append_adapter_rank_slice,
    install_mlp_down_lora_pools,
    install_qkv_lora_pools,
    load_hf_lora_into_tinyvllm_slot,
)
from tinyvllm.sampling_params import SamplingParams
from tinyvllm.engine.sequence import Sequence
from tinyvllm.utils.context import reset_context, set_context
from tinyvllm.layers.linear import QKVParallelLinear, RowParallelLinear


def _make_mini_model() -> nn.Module:
    class MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(256, 16)
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.qkv_proj = QKVParallelLinear(16, 8, 2, 1, bias=False)
            layer.mlp = nn.Module()
            layer.mlp.down_proj = RowParallelLinear(32, 16, bias=False)
            self.model.layers = nn.ModuleList([layer])

    with mock.patch("torch.distributed.get_world_size", return_value=1), mock.patch(
        "torch.distributed.get_rank", return_value=0
    ):
        mod = MiniModel().to(dtype=torch.float32)
    nn.init.normal_(mod.model.layers[0].self_attn.qkv_proj.weight, std=0.05)
    nn.init.normal_(mod.model.layers[0].mlp.down_proj.weight, std=0.05)
    return mod


def _rand_adapter(rank: int = 4, include_mlp: bool = True, seed: int = 1) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    d = {
        "model.layers.0.self_attn.q_proj.adapter_a": torch.randn((rank, 16), generator=gen) * 0.2,
        "model.layers.0.self_attn.q_proj.adapter_b": torch.randn((16, rank), generator=gen) * 0.2,
        "model.layers.0.self_attn.v_proj.adapter_a": torch.randn((rank, 16), generator=gen) * 0.2,
        "model.layers.0.self_attn.v_proj.adapter_b": torch.randn((8, rank), generator=gen) * 0.2,
    }
    if include_mlp:
        d["model.layers.0.mlp.down_proj.adapter_a"] = torch.randn((rank, 32), generator=gen) * 0.2
        d["model.layers.0.mlp.down_proj.adapter_b"] = torch.randn((16, rank), generator=gen) * 0.2
    return d


class HierarchicalParametricCacheUnitTests(unittest.TestCase):
    def test_parent_child_additive_dual_slot_forward_and_sequence_pickle(self):
        mini = _make_mini_model()
        install_qkv_lora_pools(mini, max_slots=3, rank=8)
        install_mlp_down_lora_pools(mini, max_slots=3, rank=8)

        root_ad = _rand_adapter(rank=4, include_mlp=True, seed=11)
        child_ad = _rand_adapter(rank=8, include_mlp=True, seed=22)
        load_hf_lora_into_tinyvllm_slot(mini, 1, root_ad, alpha=8.0, rank=4)
        load_hf_lora_into_tinyvllm_slot(mini, 2, child_ad, alpha=16.0, rank=8)

        seq = Sequence(
            [1, 2, 3],
            SamplingParams(temperature=0.0, max_tokens=16, lora_slot_id=2, lora_parent_slot_id=1),
        )
        self.assertEqual(seq.lora_slot_id, 2)
        self.assertEqual(seq.lora_parent_slot_id, 1)
        restored = pickle.loads(pickle.dumps(seq))
        self.assertEqual(restored.lora_slot_id, 2)
        self.assertEqual(restored.lora_parent_slot_id, 1)

        x_qkv = torch.randn(3, 16, dtype=torch.float32)
        x_mlp = torch.randn(3, 32, dtype=torch.float32)
        reset_context()
        base_qkv = mini.model.layers[0].self_attn.qkv_proj(x_qkv)
        base_mlp = mini.model.layers[0].mlp.down_proj(x_mlp)

        try:
            set_context(
                True,
                lora_token_slot_ids=torch.tensor([0, 2, 2], dtype=torch.int64),
                lora_parent_token_slot_ids=torch.tensor([0, 0, 1], dtype=torch.int64),
            )
            out_qkv = mini.model.layers[0].self_attn.qkv_proj(x_qkv)
            out_mlp = mini.model.layers[0].mlp.down_proj(x_mlp)
        finally:
            reset_context()

        self.assertTrue(torch.equal(out_qkv[0], base_qkv[0]))
        self.assertTrue(torch.equal(out_mlp[0], base_mlp[0]))

        dq_child_1 = 2.0 * (x_qkv[1] @ child_ad["model.layers.0.self_attn.q_proj.adapter_a"].t() @ child_ad["model.layers.0.self_attn.q_proj.adapter_b"].t())
        self.assertTrue(torch.allclose(out_qkv[1, :16], base_qkv[1, :16] + dq_child_1, atol=1e-5))

        dq_root_2 = 2.0 * (x_qkv[2] @ root_ad["model.layers.0.self_attn.q_proj.adapter_a"].t() @ root_ad["model.layers.0.self_attn.q_proj.adapter_b"].t())
        dq_child_2 = 2.0 * (x_qkv[2] @ child_ad["model.layers.0.self_attn.q_proj.adapter_a"].t() @ child_ad["model.layers.0.self_attn.q_proj.adapter_b"].t())
        self.assertTrue(torch.allclose(out_qkv[2, :16], base_qkv[2, :16] + dq_root_2 + dq_child_2, atol=1e-5))

        dmlp_root_2 = 2.0 * (x_mlp[2] @ root_ad["model.layers.0.mlp.down_proj.adapter_a"].t() @ root_ad["model.layers.0.mlp.down_proj.adapter_b"].t())
        dmlp_child_2 = 2.0 * (x_mlp[2] @ child_ad["model.layers.0.mlp.down_proj.adapter_a"].t() @ child_ad["model.layers.0.mlp.down_proj.adapter_b"].t())
        self.assertTrue(torch.allclose(out_mlp[2], base_mlp[2] + dmlp_root_2 + dmlp_child_2, atol=1e-5))

    def test_l0_l1_l2_l3_lifecycle_and_tree_inheritance(self):
        mini = _make_mini_model()
        install_qkv_lora_pools(mini, max_slots=2, rank=8)
        install_mlp_down_lora_pools(mini, max_slots=2, rank=8)

        with tempfile.TemporaryDirectory() as tmp_l3:
            mgr = HierarchicalParametricCacheManager(
                max_gpu_slots=2,
                max_l2_entries=2,
                l3_cache_dir=tmp_l3,
            )
            ad_a = _rand_adapter(rank=4, seed=101)
            ad_b = _rand_adapter(rank=4, seed=102)
            ad_c = _rand_adapter(rank=4, seed=103)

            mgr.register_entry(
                "tenant_a",
                ad_a,
                long_prefix_ids=[10, 11, 12, 13, 14],
                short_prefix_ids=[10],
                alpha=8.0,
                rank=4,
                promote_threshold=3,
            )
            mgr.register_entry(
                "child_b",
                ad_b,
                long_prefix_ids=[10, 11, 12, 13, 14, 20, 21, 22],
                short_prefix_ids=[10, 20],
                parent_key="tenant_a",
                alpha=8.0,
                rank=4,
                promote_threshold=1,
            )
            mgr.register_entry(
                "tenant_c",
                ad_c,
                long_prefix_ids=[30, 31, 32, 33, 34],
                short_prefix_ids=[30],
                alpha=8.0,
                rank=4,
                promote_threshold=1,
            )

            self.assertEqual(mgr.entry_tier("tenant_a"), "L3_DISK")

            raw_a = [10, 11, 12, 13, 14, 99, 100]
            r1 = mgr.route_prompt(mini, raw_a)
            self.assertEqual(r1["served_tier"], "L1_PAGED_KV")
            self.assertEqual(r1["rewritten_ids"], raw_a)
            self.assertEqual(r1["lora_slot_id"], 0)

            r2 = mgr.route_prompt(mini, raw_a)
            self.assertEqual(r2["served_tier"], "L1_PAGED_KV")

            r3 = mgr.route_prompt(mini, raw_a)
            self.assertEqual(r3["served_tier"], "L0_GPU_PROMOTED")
            self.assertEqual(r3["rewritten_ids"], [10, 99, 100])
            self.assertGreater(r3["lora_slot_id"], 0)
            self.assertEqual(mgr.entry_tier("tenant_a"), "L0_GPU")

            raw_tree = [10, 11, 12, 13, 14, 20, 21, 22, 77]
            r_tree = mgr.route_prompt(mini, raw_tree)
            self.assertEqual(r_tree["rewritten_ids"], [10, 20, 77])
            self.assertGreater(r_tree["lora_slot_id"], 0)
            self.assertGreater(r_tree["lora_parent_slot_id"], 0)
            self.assertNotEqual(r_tree["lora_slot_id"], r_tree["lora_parent_slot_id"])

            raw_c = [30, 31, 32, 33, 34, 88]
            r_c = mgr.route_prompt(mini, raw_c)
            self.assertEqual(r_c["rewritten_ids"], [30, 88])
            self.assertEqual(mgr.entry_tier("tenant_c"), "L0_GPU")
            self.assertGreaterEqual(mgr.stats()["l0_to_l2_evictions"], 1)

    def test_elastic_dynamic_rank_expansion_preserves_existing_slots_and_grows(self):
        mini = _make_mini_model()
        install_qkv_lora_pools(mini, max_slots=3, rank=4)
        install_mlp_down_lora_pools(mini, max_slots=3, rank=4)
        self.assertEqual(mini.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.rank, 4)

        ad_slot1_r4 = _rand_adapter(rank=4, include_mlp=True, seed=301)
        load_hf_lora_into_tinyvllm_slot(mini, 1, ad_slot1_r4, alpha=8.0, rank=4)

        x_qkv = torch.randn(2, 16, dtype=torch.float32)
        x_mlp = torch.randn(2, 32, dtype=torch.float32)
        try:
            set_context(True, lora_token_slot_ids=torch.tensor([1, 0], dtype=torch.int64))
            before_qkv_s1 = mini.model.layers[0].self_attn.qkv_proj(x_qkv)[0].clone()
            before_mlp_s1 = mini.model.layers[0].mlp.down_proj(x_mlp)[0].clone()
        finally:
            reset_context()

        ad_slot2_r12 = _rand_adapter(rank=12, include_mlp=True, seed=302)
        receipt_r12 = load_hf_lora_into_tinyvllm_slot(mini, 2, ad_slot2_r12, alpha=24.0, rank=12)
        self.assertTrue(receipt_r12["rank_expanded"])
        self.assertGreaterEqual(mini.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.rank, 12)
        self.assertGreaterEqual(mini.model.layers[0].mlp.down_proj.mlp_lora_pool.rank, 12)

        delta_slice_r8 = _rand_adapter(rank=8, include_mlp=True, seed=303)
        grown_r20 = append_adapter_rank_slice(
            ad_slot2_r12, base_alpha=24.0, base_rank=12,
            new_slice=delta_slice_r8, slice_alpha=16.0, slice_rank=8,
        )
        load_hf_lora_into_tinyvllm_slot(mini, 2, grown_r20["adapter"], alpha=grown_r20["alpha"], rank=grown_r20["rank"])
        self.assertGreaterEqual(mini.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.rank, 20)

        try:
            set_context(True, lora_token_slot_ids=torch.tensor([1, 2], dtype=torch.int64))
            after_qkv = mini.model.layers[0].self_attn.qkv_proj(x_qkv)
            after_mlp = mini.model.layers[0].mlp.down_proj(x_mlp)
        finally:
            reset_context()

        self.assertTrue(torch.allclose(after_qkv[0], before_qkv_s1, atol=1e-5))
        self.assertTrue(torch.allclose(after_mlp[0], before_mlp_s1, atol=1e-5))

    def test_temporal_positional_rank_slices_and_router_roundtrip(self):
        import io
        import pickle
        from tinyvllm.lora import TemporalPositionalSliceRouter

        mini = _make_mini_model()
        install_qkv_lora_pools(mini, max_slots=2, rank=4)
        install_mlp_down_lora_pools(mini, max_slots=2, rank=4)

        sl_10 = _rand_adapter(rank=4, include_mlp=True, seed=401)
        sl_18 = _rand_adapter(rank=4, include_mlp=True, seed=402)
        sl_24 = _rand_adapter(rank=4, include_mlp=True, seed=403)

        g_18 = append_adapter_rank_slice(
            sl_10,
            base_alpha=8.0,
            base_rank=4,
            new_slice=sl_18,
            slice_alpha=8.0,
            slice_rank=4,
            base_rank_positions=[10] * 4,
            slice_position=18,
        )
        g_24 = append_adapter_rank_slice(
            g_18["adapter"],
            base_alpha=g_18["alpha"],
            base_rank=g_18["rank"],
            new_slice=sl_24,
            slice_alpha=8.0,
            slice_rank=4,
            base_rank_positions=g_18["rank_positions"],
            slice_position=24,
        )
        self.assertEqual(g_24["rank_positions"], [10] * 4 + [18] * 4 + [24] * 4)
        load_hf_lora_into_tinyvllm_slot(
            mini,
            1,
            g_24["adapter"],
            alpha=g_24["alpha"],
            rank=g_24["rank"],
            rank_positions=g_24["rank_positions"],
        )

        x_qkv = torch.randn(4, 16, dtype=torch.float32)
        x_mlp = torch.randn(4, 32, dtype=torch.float32)
        base_qkv = mini.model.layers[0].self_attn.qkv_proj(x_qkv)
        base_mlp = mini.model.layers[0].mlp.down_proj(x_mlp)

        try:
            set_context(
                True,
                lora_token_slot_ids=torch.tensor([0, 1, 1, 1], dtype=torch.int64),
                lora_token_max_pos=torch.tensor([24, 10, 18, 24], dtype=torch.int64),
            )
            out_qkv = mini.model.layers[0].self_attn.qkv_proj(x_qkv)
            out_mlp = mini.model.layers[0].mlp.down_proj(x_mlp)
        finally:
            reset_context()

        self.assertTrue(torch.equal(out_qkv[0], base_qkv[0]))
        self.assertTrue(torch.equal(out_mlp[0], base_mlp[0]))

        def _dq(sl, row_i):
            return 2.0 * (x_qkv[row_i] @ sl["model.layers.0.self_attn.q_proj.adapter_a"].t() @ sl["model.layers.0.self_attn.q_proj.adapter_b"].t())

        def _dm(sl, row_i):
            return 2.0 * (x_mlp[row_i] @ sl["model.layers.0.mlp.down_proj.adapter_a"].t() @ sl["model.layers.0.mlp.down_proj.adapter_b"].t())

        self.assertTrue(torch.allclose(out_qkv[1, :16], base_qkv[1, :16] + _dq(sl_10, 1), atol=1e-5))
        self.assertTrue(torch.allclose(out_qkv[2, :16], base_qkv[2, :16] + _dq(sl_10, 2) + _dq(sl_18, 2), atol=1e-5))
        self.assertTrue(torch.allclose(out_qkv[3, :16], base_qkv[3, :16] + _dq(sl_10, 3) + _dq(sl_18, 3) + _dq(sl_24, 3), atol=1e-5))

        self.assertTrue(torch.allclose(out_mlp[1], base_mlp[1] + _dm(sl_10, 1), atol=1e-5))
        self.assertTrue(torch.allclose(out_mlp[2], base_mlp[2] + _dm(sl_10, 2) + _dm(sl_18, 2), atol=1e-5))
        self.assertTrue(torch.allclose(out_mlp[3], base_mlp[3] + _dm(sl_10, 3) + _dm(sl_18, 3) + _dm(sl_24, 3), atol=1e-5))

        seq = Sequence([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=8, lora_slot_id=1, lora_max_pos=18))
        unpickled = pickle.loads(pickle.dumps(seq))
        self.assertEqual(unpickled.lora_slot_id, 1)
        self.assertEqual(unpickled.lora_max_pos, 18)

        router = TemporalPositionalSliceRouter(hidden_size=16, slice_positions=[10, 18, 24], proj_dim=32, pe_dim=16)
        emb_w = torch.randn(64, 16)
        buf = io.BytesIO()
        torch.save(router.export_state(), buf)
        reloaded_payload = torch.load(io.BytesIO(buf.getvalue()), map_location="cpu", weights_only=True)
        router_2 = TemporalPositionalSliceRouter.from_exported_state(reloaded_payload)
        p1, pr1 = router.predict_max_pos_from_token_ids([3, 7, 11, 15], emb_w)
        p2, pr2 = router_2.predict_max_pos_from_token_ids([3, 7, 11, 15], emb_w)
        self.assertEqual(p1, p2)
        self.assertEqual(pr1, pr2)

    def test_slack_bounded_coserving_distiller_interleaved_lifecycle(self):
        from tinyvllm.lora import SlackBoundedCoServingDistiller

        steps_seen = []

        def _step_fn(idx: int) -> float:
            steps_seen.append(idx)
            return 1.0 / float(idx + 1)

        def _export_fn() -> dict:
            return _rand_adapter(rank=4, include_mlp=True, seed=505)

        distiller = SlackBoundedCoServingDistiller(
            total_steps=5,
            step_fn=_step_fn,
            export_fn=_export_fn,
            rank=4,
            alpha=8.0,
            device="cpu",
        )
        self.assertFalse(distiller.is_ready)
        r1 = distiller.run_slack_microsteps(max_microsteps=2, max_slack_ms=500.0)
        self.assertEqual(r1["steps_executed"], 2)
        self.assertFalse(r1["just_finished"])
        r2 = distiller.run_slack_microsteps(max_microsteps=3, max_slack_ms=500.0)
        self.assertTrue(r2["just_finished"])
        self.assertTrue(distiller.is_ready)
        self.assertEqual(steps_seen, [0, 1, 2, 3, 4])
        exported = distiller.get_exported_adapter()
        self.assertIn("model.layers.0.mlp.down_proj.adapter_a", exported)

    def test_64slot_o1_bmm_and_segmented_prefill_exact_parity(self):
        from tinyvllm.lora.prefix_lora_manager import (
            _fused_multislot_lora_delta,
            _legacy_stacked_multislot_lora_delta,
        )

        torch.manual_seed(909)
        num_slots = 65
        rank = 8
        in_dim = 32
        out_dim = 24
        lora_a = torch.randn(num_slots, rank, in_dim, dtype=torch.float32)
        lora_b = torch.randn(num_slots, out_dim, rank, dtype=torch.float32)
        lora_a[0].zero_()
        lora_b[0].zero_()
        rank_pos = torch.randint(1, 30, (num_slots, rank), dtype=torch.long)
        rank_pos[0].zero_()

        for n_tok in (16, 600):
            x = torch.randn(n_tok, in_dim, dtype=torch.float32)
            slots = torch.randint(0, num_slots, (n_tok,), dtype=torch.long)
            pslots = torch.randint(0, 6, (n_tok,), dtype=torch.long)
            max_p = torch.randint(5, 30, (n_tok,), dtype=torch.long)
            ref = _legacy_stacked_multislot_lora_delta(
                x, lora_a, lora_b, slots, pslots, torch.float32, rank_pos=rank_pos, token_max_pos=max_p
            )
            got = _fused_multislot_lora_delta(
                x, lora_a, lora_b, slots, pslots, torch.float32, rank_pos=rank_pos, token_max_pos=max_p
            )
            self.assertTrue(torch.allclose(got, ref, atol=1e-4), f"Mismatch at n_tok={n_tok}")

    def test_l0_l2_l3_eviction_and_reload_preserves_temporal_rank_positions_and_router(self):
        from tinyvllm.lora import TemporalPositionalSliceRouter

        mini = _make_mini_model()
        install_qkv_lora_pools(mini, max_slots=1, rank=4)
        install_mlp_down_lora_pools(mini, max_slots=1, rank=4)

        router = TemporalPositionalSliceRouter(hidden_size=16, slice_positions=[10, 24], proj_dim=32, pe_dim=16)
        r_state = router.export_state()

        with tempfile.TemporaryDirectory() as tmp_l3:
            mgr = HierarchicalParametricCacheManager(max_gpu_slots=1, max_l2_entries=1, l3_cache_dir=tmp_l3)
            ad_t = _rand_adapter(rank=4, include_mlp=True, seed=601)
            ad_other = _rand_adapter(rank=4, include_mlp=True, seed=602)

            mgr.register_entry(
                "temporal_tenant",
                ad_t,
                long_prefix_ids=[11, 12, 13, 14],
                short_prefix_ids=[11],
                alpha=8.0,
                rank=4,
                promote_threshold=1,
                rank_positions=[10, 10, 24, 24],
                temporal_router_state=r_state,
            )
            mgr.register_entry(
                "evictor_tenant",
                ad_other,
                long_prefix_ids=[21, 22, 23, 24],
                short_prefix_ids=[21],
                alpha=8.0,
                rank=4,
                promote_threshold=1,
            )
            self.assertEqual(mgr.entry_tier("temporal_tenant"), "L3_DISK")

            res = mgr.route_prompt(mini, [11, 12, 13, 14, 55, 56])
            self.assertEqual(res["lora_slot_id"], 1)
            self.assertIn(res["lora_max_pos"], (10, 24))
            qkv_pos = mini.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.lora_rank_pos[1].tolist()
            mlp_pos = mini.model.layers[0].mlp.down_proj.mlp_lora_pool.lora_rank_pos[1].tolist()
            self.assertEqual(qkv_pos, [10, 10, 24, 24])
            self.assertEqual(mlp_pos, [10, 10, 24, 24])

    def test_full_7module_l0_l2_l3_eviction_and_reload_preserves_all_projections(self):
        from tinyvllm.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear
        from tinyvllm.lora import install_full_7module_lora_pools
        from tinyvllm.utils.context import reset_context, set_context

        class MiniFull7(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.Module()
                self.model.embed_tokens = nn.Embedding(64, 16)
                layer = nn.Module()
                layer.self_attn = nn.Module()
                layer.self_attn.qkv_proj = QKVParallelLinear(16, 8, 2, 1, bias=False)
                layer.self_attn.o_proj = RowParallelLinear(16, 16, bias=False)
                layer.mlp = nn.Module()
                layer.mlp.gate_up_proj = MergedColumnParallelLinear(16, [32, 32], bias=False)
                layer.mlp.down_proj = RowParallelLinear(32, 16, bias=False)
                self.model.layers = nn.ModuleList([layer])

        torch.manual_seed(777)
        with mock.patch("torch.distributed.get_world_size", return_value=1), mock.patch(
            "torch.distributed.get_rank", return_value=0
        ):
            mini = MiniFull7().to(dtype=torch.bfloat16)
        with torch.no_grad():
            for param in mini.parameters():
                nn.init.normal_(param, mean=0.0, std=0.02)

        install_qkv_lora_pools(mini, max_slots=1, rank=4, enable_k_lora=True)
        install_mlp_down_lora_pools(mini, max_slots=1, rank=4)
        install_full_7module_lora_pools(mini, max_slots=1, rank=4)

        ad_7 = {
            "model.layers.0.self_attn.q_proj.adapter_a": torch.randn(4, 16) * 0.2,
            "model.layers.0.self_attn.q_proj.adapter_b": torch.randn(16, 4) * 0.2,
            "model.layers.0.self_attn.k_proj.adapter_a": torch.randn(4, 16) * 0.2,
            "model.layers.0.self_attn.k_proj.adapter_b": torch.randn(8, 4) * 0.2,
            "model.layers.0.self_attn.v_proj.adapter_a": torch.randn(4, 16) * 0.2,
            "model.layers.0.self_attn.v_proj.adapter_b": torch.randn(8, 4) * 0.2,
            "model.layers.0.self_attn.o_proj.adapter_a": torch.randn(4, 16) * 0.2,
            "model.layers.0.self_attn.o_proj.adapter_b": torch.randn(16, 4) * 0.2,
            "model.layers.0.mlp.gate_proj.adapter_a": torch.randn(4, 16) * 0.2,
            "model.layers.0.mlp.gate_proj.adapter_b": torch.randn(32, 4) * 0.2,
            "model.layers.0.mlp.up_proj.adapter_a": torch.randn(4, 16) * 0.2,
            "model.layers.0.mlp.up_proj.adapter_b": torch.randn(32, 4) * 0.2,
            "model.layers.0.mlp.down_proj.adapter_a": torch.randn(4, 32) * 0.2,
            "model.layers.0.mlp.down_proj.adapter_b": torch.randn(16, 4) * 0.2,
        }
        ad_3_evictor = _rand_adapter(rank=4, include_mlp=True, seed=809)
        x_in = torch.randn(2, 16, dtype=torch.bfloat16)

        with tempfile.TemporaryDirectory() as tmp_l3:
            mgr = HierarchicalParametricCacheManager(max_gpu_slots=1, max_l2_entries=1, l3_cache_dir=tmp_l3)
            mgr.register_entry("rule_7mod", ad_7, long_prefix_ids=[1, 2, 3], short_prefix_ids=[1], alpha=8.0, rank=4, promote_threshold=1)
            mgr.route_prompt(mini, [1, 2, 3, 9])

            lyr = mini.model.layers[0]
            with mock.patch("torch.distributed.get_world_size", return_value=1):
                try:
                    set_context(True, lora_token_slot_ids=torch.tensor([1, 1], dtype=torch.int64))
                    pre_qkv = lyr.self_attn.qkv_proj(x_in).clone()
                    pre_o = lyr.self_attn.o_proj(x_in).clone()
                    pre_gu = lyr.mlp.gate_up_proj(x_in).clone()
                    pre_ag = lyr.mlp.gate_up_proj.gate_up_lora_pool.lora_a_gate.clone()
                    pre_bg = lyr.mlp.gate_up_proj.gate_up_lora_pool.lora_b_gate.clone()
                finally:
                    reset_context()

            mgr.register_entry("evictor_a", ad_3_evictor, long_prefix_ids=[4, 5, 6], short_prefix_ids=[4], alpha=8.0, rank=4, promote_threshold=1)
            mgr.route_prompt(mini, [4, 5, 6, 9])
            mgr.register_entry("evictor_b", ad_3_evictor, long_prefix_ids=[7, 8, 9], short_prefix_ids=[7], alpha=8.0, rank=4, promote_threshold=1)
            mgr.route_prompt(mini, [7, 8, 9, 10])
            self.assertEqual(mgr.entry_tier("rule_7mod"), "L3_DISK")

            mgr.route_prompt(mini, [1, 2, 3, 9])
            with mock.patch("torch.distributed.get_world_size", return_value=1):
                try:
                    set_context(True, lora_token_slot_ids=torch.tensor([1, 1], dtype=torch.int64))
                    post_qkv = lyr.self_attn.qkv_proj(x_in)
                    post_o = lyr.self_attn.o_proj(x_in)
                    post_gu = lyr.mlp.gate_up_proj(x_in)
                    post_ag = lyr.mlp.gate_up_proj.gate_up_lora_pool.lora_a_gate
                    post_bg = lyr.mlp.gate_up_proj.gate_up_lora_pool.lora_b_gate
                finally:
                    reset_context()

            self.assertTrue(torch.equal(pre_ag, post_ag))
            self.assertTrue(torch.equal(pre_bg, post_bg))
            self.assertTrue(torch.allclose(pre_qkv.float(), post_qkv.float(), atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(pre_o.float(), post_o.float(), atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(pre_gu.float(), post_gu.float(), atol=1e-4, rtol=1e-4))

    def test_lookahead_layer_pipelined_l2_swap_deferred_tail_and_exactness(self):
        from tinyvllm.layers.linear import MergedColumnParallelLinear
        from tinyvllm.lora import install_full_7module_lora_pools

        def _make_8layer_7mod() -> nn.Module:
            class Mini8(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.model = nn.Module()
                    self.model.embed_tokens = nn.Embedding(128, 16)
                    layers = []
                    for _ in range(8):
                        lyr = nn.Module()
                        lyr.self_attn = nn.Module()
                        lyr.self_attn.qkv_proj = QKVParallelLinear(16, 8, 2, 1, bias=False)
                        lyr.self_attn.o_proj = RowParallelLinear(16, 16, bias=False)
                        lyr.mlp = nn.Module()
                        lyr.mlp.gate_up_proj = MergedColumnParallelLinear(16, [32, 32], bias=False)
                        lyr.mlp.down_proj = RowParallelLinear(32, 16, bias=False)
                        layers.append(lyr)
                    self.model.layers = nn.ModuleList(layers)

            with mock.patch("torch.distributed.get_world_size", return_value=1), mock.patch(
                "torch.distributed.get_rank", return_value=0
            ):
                m = Mini8().to(dtype=torch.bfloat16)
            torch.manual_seed(901)
            for p in m.parameters():
                nn.init.normal_(p, std=0.04)
            install_qkv_lora_pools(m, max_slots=2, rank=4, enable_k_lora=True)
            install_mlp_down_lora_pools(m, max_slots=2, rank=4)
            install_full_7module_lora_pools(m, max_slots=2, rank=4)
            return m

        def _rand_8layer_7mod(seed: int) -> dict[str, torch.Tensor]:
            g = torch.Generator().manual_seed(seed)
            ad = {}
            for li in range(8):
                pa = f"model.layers.{li}.self_attn"
                pm = f"model.layers.{li}.mlp"
                ad[f"{pa}.q_proj.adapter_a"] = torch.randn((4, 16), generator=g) * 0.15
                ad[f"{pa}.q_proj.adapter_b"] = torch.randn((16, 4), generator=g) * 0.15
                ad[f"{pa}.k_proj.adapter_a"] = torch.randn((4, 16), generator=g) * 0.15
                ad[f"{pa}.k_proj.adapter_b"] = torch.randn((8, 4), generator=g) * 0.15
                ad[f"{pa}.v_proj.adapter_a"] = torch.randn((4, 16), generator=g) * 0.15
                ad[f"{pa}.v_proj.adapter_b"] = torch.randn((8, 4), generator=g) * 0.15
                ad[f"{pa}.o_proj.adapter_a"] = torch.randn((4, 16), generator=g) * 0.15
                ad[f"{pa}.o_proj.adapter_b"] = torch.randn((16, 4), generator=g) * 0.15
                ad[f"{pm}.gate_proj.adapter_a"] = torch.randn((4, 16), generator=g) * 0.15
                ad[f"{pm}.gate_proj.adapter_b"] = torch.randn((32, 4), generator=g) * 0.15
                ad[f"{pm}.up_proj.adapter_a"] = torch.randn((4, 16), generator=g) * 0.15
                ad[f"{pm}.up_proj.adapter_b"] = torch.randn((32, 4), generator=g) * 0.15
                ad[f"{pm}.down_proj.adapter_a"] = torch.randn((4, 32), generator=g) * 0.15
                ad[f"{pm}.down_proj.adapter_b"] = torch.randn((16, 4), generator=g) * 0.15
            return ad

        def _run_8layers(mod: nn.Module, x: torch.Tensor, slot_ids: torch.Tensor) -> torch.Tensor:
            h = x.clone()
            with mock.patch("torch.distributed.get_world_size", return_value=1):
                try:
                    set_context(True, lora_token_slot_ids=slot_ids)
                    for lyr in mod.model.layers:
                        qkv = lyr.self_attn.qkv_proj(h)
                        o_in = qkv[:, :16]
                        h = h + lyr.self_attn.o_proj(o_in)
                        gu = lyr.mlp.gate_up_proj(h)
                        act = torch.nn.functional.silu(gu[:, :32]) * gu[:, 32:]
                        h = h + lyr.mlp.down_proj(act)
                finally:
                    reset_context()
            return h

        mod_sync = _make_8layer_7mod()
        mod_pipe = _make_8layer_7mod()
        ad_t1 = _rand_8layer_7mod(1001)
        ad_t2 = _rand_8layer_7mod(1002)
        ad_t3 = _rand_8layer_7mod(1003)

        mgr_sync = HierarchicalParametricCacheManager(max_gpu_slots=2, max_l2_entries=8, enable_layer_pipelined_h2d=False)
        mgr_pipe = HierarchicalParametricCacheManager(
            max_gpu_slots=2, max_l2_entries=8, enable_layer_pipelined_h2d=True, lookahead_layers=2, pipeline_group_layers=2
        )
        for mgr in (mgr_sync, mgr_pipe):
            mgr.register_entry("t1", ad_t1, long_prefix_ids=[10, 11, 12], short_prefix_ids=[10], alpha=8.0, rank=4, promote_threshold=1)
            mgr.register_entry("t2", ad_t2, long_prefix_ids=[20, 21, 22], short_prefix_ids=[20], alpha=8.0, rank=4, promote_threshold=1)
            mgr.register_entry("t3", ad_t3, long_prefix_ids=[30, 31, 32], short_prefix_ids=[30], alpha=8.0, rank=4, promote_threshold=1)

        r_sync = mgr_sync.route_prompt(mod_sync, [10, 11, 12, 99])
        r_pipe = mgr_pipe.route_prompt(mod_pipe, [10, 11, 12, 99])
        self.assertEqual(r_sync["lora_slot_id"], r_pipe["lora_slot_id"])
        slot1 = r_pipe["lora_slot_id"]

        # Verify genuine 2-layer lookahead: before forward(), Layers 0..1 are loaded while Layers 2..7 await Layer 1 trigger!
        self.assertGreater(float(mod_pipe.model.layers[0].self_attn.qkv_proj.qkv_lora_pool.lora_a_q[slot1].abs().max()), 0.0)
        self.assertGreater(float(mod_pipe.model.layers[1].self_attn.qkv_proj.qkv_lora_pool.lora_a_q[slot1].abs().max()), 0.0)
        self.assertEqual(float(mod_pipe.model.layers[2].self_attn.qkv_proj.qkv_lora_pool.lora_a_q[slot1].abs().max()), 0.0)
        self.assertEqual(len(mgr_pipe._layer_barriers[1].deferred_tail_callbacks), 1)

        torch.manual_seed(777)
        x_in = torch.randn(3, 16, dtype=torch.bfloat16)
        slots_t = torch.tensor([0, slot1, slot1], dtype=torch.int64)
        out_sync = _run_8layers(mod_sync, x_in, slots_t)
        out_pipe = _run_8layers(mod_pipe, x_in, slots_t)
        self.assertTrue(torch.equal(out_sync, out_pipe))
        self.assertEqual(mgr_pipe._layer_barriers[1].tail_dispatch_count, 1)
        self.assertEqual(len(mgr_pipe._layer_barriers[1].deferred_tail_callbacks), 0)
        for li in range(8):
            self.assertGreaterEqual(mgr_pipe._layer_barriers[li].wait_count, 1)

        # Verify back-to-back swaps + L0 LRU eviction without intervening forward() stay 100% consistent!
        mgr_sync.route_prompt(mod_sync, [20, 21, 22, 99])
        r3_sync = mgr_sync.route_prompt(mod_sync, [30, 31, 32, 99])
        mgr_pipe.route_prompt(mod_pipe, [20, 21, 22, 99])
        r3_pipe = mgr_pipe.route_prompt(mod_pipe, [30, 31, 32, 99])
        self.assertEqual(r3_sync["lora_slot_id"], r3_pipe["lora_slot_id"])
        slots_ev = torch.tensor([r3_pipe["lora_slot_id"], 2, 0], dtype=torch.int64)
        self.assertTrue(torch.equal(_run_8layers(mod_sync, x_in, slots_ev), _run_8layers(mod_pipe, x_in, slots_ev)))


if __name__ == "__main__":
    unittest.main()
