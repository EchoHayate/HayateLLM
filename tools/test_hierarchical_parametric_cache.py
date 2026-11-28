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


if __name__ == "__main__":
    unittest.main()
