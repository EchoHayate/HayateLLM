from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import types
import unittest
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

from tinyvllm.engine.async_llm_engine import AsyncLLMEngine
from tinyvllm.engine.cpp_fast_scheduler import load_hayate_cpp_scheduler_ext
from tinyvllm.entrypoints.openai_server import OpenAIServingServer
from tinyvllm.layers.rotary_embedding import _compute_inv_freq, get_rope
from tinyvllm.layers.sampler import Sampler
from tinyvllm.lora.l1_eviction_archiver import L1EvictionLatentArchiver
from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools
from tinyvllm.sampling_params import SamplingParams


class _MockTokenizer:
    def encode(self, text: str) -> list[int]:
        return [100 + (ord(c) % 50) for c in str(text)] or [101]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(chr(65 + (int(t) % 26)) for t in token_ids)

    def apply_chat_template(self, messages: list[dict], tokenize: bool = True, add_generation_prompt: bool = True):
        joined = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        return self.encode(joined) if tokenize else joined


class _MockCppFastWrapper:
    def __init__(self):
        ext = load_hayate_cpp_scheduler_ext()
        self.core = ext.HayateFastSchedulerCore(8, 2048, 32, 256, 9999, 6)
        self.pref_i64 = torch.zeros((2, 2048), dtype=torch.int64)
        self.pref_cu = torch.zeros((2, 9), dtype=torch.int32)
        self.pref_slot = torch.zeros((2048,), dtype=torch.int32)
        self.pref_bt = torch.zeros((8, 6), dtype=torch.int32)
        self.i64 = [torch.zeros((6, 8), dtype=torch.int64) for _ in range(2)]
        self.i32 = [torch.zeros((2 * 8 + 8 * 6,), dtype=torch.int32) for _ in range(2)]
        self.temps = torch.zeros((8,), dtype=torch.float32)
        self.sampled = torch.zeros((8,), dtype=torch.int64)
        self.core.bind_persistent_arenas(self.i64[0], self.i64[1], self.i32[0], self.i32[1], self.temps, self.sampled, [1, 2, 4, 8])
        self._step_counter = 0

    def enqueue_online_request(self, prompt, sp: SamplingParams) -> int:
        self.core.set_streaming_enabled(True)
        toks = [101, 102, 103] if isinstance(prompt, str) else [int(x) for x in prompt]
        stop_ids = [int(x) for x in (sp.stop_token_ids or ())]
        return int(
            self.core.add_request(
                toks,
                float(sp.temperature),
                int(sp.max_tokens),
                bool(sp.ignore_eos),
                0,
                0,
                2147483647,
                0,
                stop_ids,
            )
        )

    def step_online_once(self) -> list[tuple[int, int, bool]]:
        self.core.set_streaming_enabled(True)
        if self.core.is_finished():
            return []
        self._step_counter += 1
        if self.core.should_schedule_prefill():
            meta = self.core.schedule_prefill_and_pack(self.pref_i64, self.pref_cu, self.pref_slot, self.pref_bt)
            bsz = int(meta["bsz"])
            for i in range(bsz):
                self.sampled[i] = (self._step_counter + i) % 26
            self.core.commit_prefill_tokens(self.sampled)
        else:
            act_bs, *_ = self.core.pack_decode_step_bound(0)
            for i in range(act_bs):
                self.sampled[i] = (self._step_counter + i) % 26
            self.core.commit_decode_tokens_bound(1)
        evs = self.core.drain_stream_events()
        if self.core.is_finished():
            _ = self.core.collect_finished_completions()
        return [(int(s), int(t), bool(f)) for s, t, f in evs]


class _MockEngine:
    def __init__(self):
        self.tokenizer = _MockTokenizer()
        self.cpp_fast_engine = _MockCppFastWrapper()


def _create_mock_engine_for_mp() -> _MockEngine:
    return _MockEngine()


class _DummyInnerAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 8
        self.num_kv_heads = 2
        self.head_dim = 128


class _DummySelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _DummyInnerAttn()


class _DummyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _DummySelfAttn()


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int = 4):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyLayer() for _ in range(n_layers)])


class ProductionEngineFeatureTests(unittest.TestCase):
    def test_llama3_smooth_rope_scaling_exact_formula(self) -> None:
        rs = {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        }
        inv = _compute_inv_freq(128, 500000.0, rs)
        self.assertEqual(tuple(inv.shape), (64,))
        # High-frequency dim 0 (wavelen = 2*pi < 2048) must remain unscaled (= 1.0)
        self.assertAlmostEqual(float(inv[0].item()), 1.0, places=6)
        # Lowest-frequency dim -1 (wavelen >> 8192) must be scaled by 1/8.0
        raw_last = 1.0 / (500000.0 ** (126.0 / 128.0))
        self.assertAlmostEqual(float(inv[-1].item()), raw_last / 8.0, places=9)
        rope_mod = get_rope(128, 128, 32768, 500000.0, rs)
        self.assertEqual(tuple(rope_mod.cos_sin_cache.shape), (32768, 128))

    def test_production_sampler_topk_topp_minp_penalty_and_seed(self) -> None:
        sampler = Sampler()
        logits = torch.tensor(
            [
                [10.0, 9.5, 1.0, -2.0],
                [5.0, 4.9, 4.8, -5.0],
            ],
            dtype=torch.float32,
        )
        temps = torch.tensor([1.0, 0.8], dtype=torch.float32)

        # Repetition penalty on token 0 for row 0 pushes token 1 to win under top_k=1
        out_pen = sampler(
            logits,
            temps,
            top_ks=[1, 1],
            repetition_penalties=[2.0, 1.0],
            token_histories=[[0], []],
        )
        self.assertEqual(out_pen.tolist(), [1, 0])

        # Deterministic per-request seed reproducibility
        s_a = sampler(logits, temps, top_ps=[0.9, 0.9], min_ps=[0.05, 0.05], seeds=[12345, 67890])
        s_b = sampler(logits, temps, top_ps=[0.9, 0.9], min_ps=[0.05, 0.05], seeds=[12345, 67890])
        self.assertEqual(s_a.tolist(), s_b.tolist())

    def test_high_watermark_background_async_eviction_zero_foreground_stall(self) -> None:
        ext = load_hayate_cpp_scheduler_ext()
        core = ext.HayateFastSchedulerCore(8, 2048, 5, 256, 9999, 6)
        core.set_auto_archive_policy(True, 512, 16)

        dummy_model = _DummyModel(4)
        dummy_model._paged_latent_dir_pools = install_paged_latent_index_weight_pools(
            dummy_model,
            max_slots=2,
            layer_group_size=2,
            num_blocks_per_group=16,
            max_blocks_per_slot=4,
            block_size=256,
            max_rank=128,
            dtype=torch.bfloat16,
        )
        kv_cache = torch.randn((2, 4, 5, 256, 2, 128), dtype=torch.bfloat16)
        archiver = L1EvictionLatentArchiver(
            max_l0_slots=2,
            min_archive_tokens=512,
            keep_tail_tokens=16,
            layer_group_size=2,
            rank_k=64,
            rank_v=64,
            pin_memory=False,
            async_background=True,
            high_watermark_ratio=0.0,  # Trigger immediately once idle!
        )

        pref_i64 = torch.zeros((2, 2048), dtype=torch.int64)
        pref_cu = torch.zeros((2, 9), dtype=torch.int32)
        pref_slot = torch.zeros((2048,), dtype=torch.int32)
        pref_bt = torch.zeros((8, 6), dtype=torch.int32)

        topic_a = [500 + (i % 70) for i in range(512)]
        core.add_request(topic_a + [11] * 20, 0.0, 1, True, 0, 0, 2147483647, 0)
        _ = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        core.commit_prefill_tokens(torch.tensor([7], dtype=torch.int64))
        _ = core.collect_finished_completions()

        # Pop & pin idle Topic A for background archival
        bg_vics = core.pop_and_pin_high_watermark_victims(0.0, 1)
        self.assertEqual(len(bg_vics), 1)
        self.assertEqual(core.num_free_blocks(), 3)  # 2 prefix blocks temporarily pinned!

        for vic in bg_vics:
            archiver.submit_async_background_victim(
                key=str(vic["key"]),
                prefix_tokens=list(vic["prefix_tokens"]),
                block_ids=list(vic["block_ids"]),
                num_tokens=int(vic["num_tokens"]),
                kv_cache=kv_cache,
                model=dummy_model,
                num_q_heads=8,
            )
        unpins = archiver.flush_background_archives()
        for blks in unpins:
            core.unpin_archived_blocks(blks)

        self.assertEqual(core.num_free_blocks(), 5)  # All 5 blocks free again!
        self.assertEqual(archiver.stats["async_bg_archives"], 1)
        self.assertEqual(archiver.stats["foreground_stall_seconds"], 0.0)

    def test_async_llm_engine_and_openai_sse_streaming_and_abort(self) -> None:
        async def _run():
            mock_eng = _MockEngine()
            async_eng = AsyncLLMEngine(mock_eng)
            srv = OpenAIServingServer(async_eng, model_name="hayate-test")
            host, port = await srv.start("127.0.0.1", 0)
            try:
                # 1) Test concurrent dynamic mid-flight streaming via AsyncLLMEngine + custom stop_token_ids
                t1 = asyncio.create_task(
                    async_eng.generate_one([10, 11, 12], SamplingParams(temperature=0.0, max_tokens=5))
                )
                await asyncio.sleep(0)
                t2 = asyncio.create_task(
                    async_eng.generate_one([20, 21], SamplingParams(temperature=0.0, max_tokens=3))
                )
                r1, r2 = await asyncio.gather(t1, t2)
                self.assertEqual(len(r1["token_ids"]), 5)
                self.assertEqual(len(r2["token_ids"]), 3)

                # 2) Test live OpenAI /v1/chat/completions SSE stream (`stream=True`)
                reader, writer = await asyncio.open_connection(host, port)
                req_body = json.dumps(
                    {
                        "model": "hayate-test",
                        "messages": [{"role": "user", "content": "Hello Hayate"}],
                        "max_tokens": 4,
                        "stream": True,
                    }
                ).encode("utf-8")
                http_req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: {host}:{port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(req_body)}\r\n\r\n"
                ).encode("ascii") + req_body
                writer.write(http_req)
                await writer.drain()
                raw_resp = (await reader.read()).decode("utf-8")
                writer.close()
                await writer.wait_closed()

                self.assertIn("200 OK", raw_resp)
                self.assertIn("chat.completion.chunk", raw_resp)
                self.assertIn("data: [DONE]", raw_resp)

                # 3) Test real TCP socket abrupt disconnect mid-SSE stream immediately aborting sequence & freeing KV blocks
                r_ab, w_ab = await asyncio.open_connection(host, port)
                ab_body = json.dumps(
                    {
                        "model": "hayate-test",
                        "prompt_token_ids": [40, 41, 42, 43],
                        "max_tokens": 100,
                        "stream": True,
                    }
                ).encode("utf-8")
                w_ab.write(
                    (
                        f"POST /v1/completions HTTP/1.1\r\n"
                        f"Host: {host}:{port}\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(ab_body)}\r\n\r\n"
                    ).encode("ascii")
                    + ab_body
                )
                await w_ab.drain()
                # Read HTTP header + first SSE chunk, then slam the TCP socket shut!
                _ = await r_ab.readline()
                w_ab.close()
                await w_ab.wait_closed()
                for _ in range(40):
                    if srv.aborted_requests >= 1 and mock_eng.cpp_fast_engine.core.num_free_blocks() == 32:
                        break
                    await asyncio.sleep(0.01)
                self.assertGreaterEqual(srv.aborted_requests, 1)
                self.assertEqual(mock_eng.cpp_fast_engine.core.num_free_blocks(), 32)
            finally:
                await srv.close()
                await async_eng.shutdown()

        asyncio.run(_run())

    def test_group_leader_and_final_layer_prefill_step_cache_cleanup(self) -> None:
        from tinyvllm.lora.latent_index_weight_cache import compile_block_shared_latent_index_and_weights
        from tinyvllm.lora.paged_latent_index_pool import (
            install_paged_latent_index_weight_pools,
            load_receipt_into_paged_latent_slot,
        )

        class _FakeAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads = 4
                self.num_kv_heads = 2
                self.head_dim = 16

        class _FakeSelfAttn(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = _FakeAttn()

        class _FakeLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = _FakeSelfAttn()

        class _FakeInner(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([_FakeLayer() for _ in range(4)])

        class _FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))
                self.model = _FakeInner()

        m = _FakeModel()
        pools = install_paged_latent_index_weight_pools(
            m,
            max_slots=4,
            layer_group_size=2,
            num_blocks_per_group=16,
            block_size=64,
            max_blocks_per_slot=4,
            max_rank=16,
            page_storage_bits=32,
            dtype=torch.float32,
        )
        self.assertEqual(len(pools), 2)
        self.assertTrue(m.model.layers[0].self_attn.attn.latent_weight_pool.is_first_layer)
        self.assertFalse(m.model.layers[3].self_attn.attn.latent_weight_pool.is_first_layer)
        self.assertTrue(m.model.layers[3].self_attn.attn.latent_weight_pool.is_final_layer)

        torch.manual_seed(7)
        ks = [torch.randn(2, 130, 16) for _ in range(4)]
        vs = [torch.randn(2, 130, 16) for _ in range(4)]
        cos_n = torch.ones(16)
        sin_n = torch.zeros(16)
        rec = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=ks,
            layer_values=vs,
            layer_ref_queries=None,
            cos_neg_total_len=cos_n,
            sin_neg_total_len=sin_n,
            num_q_heads=4,
            layer_group_size=2,
            rank_k=12,
            rank_v=12,
            sink_tokens=2,
            index_bits=32,
            weight_bits=16,
            compute_dtype=torch.float32,
            device="cpu",
        )
        load_receipt_into_paged_latent_slot(m, 1, rec)
        load_receipt_into_paged_latent_slot(m, 2, rec)

        q = torch.randn(10, 4, 16)
        o_loc = torch.randn(10, 4, 16)
        lse_loc = torch.randn(4, 10)
        cu = torch.tensor([0, 4, 10], dtype=torch.int32)
        for l_i in range(4):
            wp = m.model.layers[l_i].self_attn.attn.latent_weight_pool
            out = wp.merge_prefill_varlen(q, o_loc, lse_loc, cu, (1, 2), 0.25)
            self.assertEqual(tuple(out.shape), (10, 4, 16))
            self.assertTrue(torch.isfinite(out).all())
        self.assertNotIn("cublas_pref_scratch", m.model.layers[3].self_attn.attn.latent_weight_pool._shared_step_cache)

    def test_sampler_forward_cudagraph_safe_mixed_greedy_top_k_top_p_min_p(self) -> None:
        sampler = Sampler()
        # Row 0: greedy -> must pick token 3 (highest logit 9.0)
        # Row 1: top_k=2 -> must only pick from {3, 1}
        # Row 2: top_p=0.50 -> token 3 has >70% prob alone, so nucleus is strictly {3}!
        # Row 3: min_p=0.60 -> only token 3 survives min_p threshold!
        logits = torch.tensor(
            [
                [0.0, 5.0, 1.0, 9.0, -2.0],
                [-5.0, 8.0, 0.0, 8.2, -5.0],
                [-5.0, 1.0, 0.0, 4.0, -5.0],
                [-5.0, 1.0, 0.0, 4.0, -5.0],
            ],
            dtype=torch.float32,
        )
        temps = torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
        top_ps = torch.tensor([1.0, 1.0, 0.50, 1.0], dtype=torch.float32)
        min_ps = torch.tensor([0.0, 0.0, 0.0, 0.60], dtype=torch.float32)
        top_ks = torch.tensor([-1, 2, -1, -1], dtype=torch.int64)
        gumbel_buf = torch.empty((4, 512), dtype=torch.float32)
        out = torch.empty((4,), dtype=torch.int64)

        seen_row1 = set()
        for _ in range(30):
            res = sampler.forward_cudagraph_safe(
                logits, temps, top_ps, min_ps, top_ks, gumbel_buf, out, k_cap=512
            )
            self.assertEqual(int(res[0].item()), 3)
            self.assertIn(int(res[1].item()), {1, 3})
            seen_row1.add(int(res[1].item()))
            self.assertEqual(int(res[2].item()), 3)
            self.assertEqual(int(res[3].item()), 3)
        self.assertEqual(seen_row1, {1, 3})

    def test_cpp_scheduler_sampling_arenas_and_special_sampler_flags(self) -> None:
        ext = load_hayate_cpp_scheduler_ext()
        core = ext.HayateFastSchedulerCore(8, 1024, 32, 16, 9999, 8)
        i64 = [torch.zeros((7, 8), dtype=torch.int64) for _ in range(2)]
        i32 = [torch.zeros((2 * 8 + 8 * 8,), dtype=torch.int32) for _ in range(2)]
        f32 = [torch.zeros((3, 8), dtype=torch.float32) for _ in range(2)]
        sampled = torch.zeros((8,), dtype=torch.int64)
        core.bind_persistent_arenas(i64[0], i64[1], i32[0], i32[1], f32[0][0], sampled, [1, 2, 4, 8])
        core.bind_sampling_arenas(f32[0], f32[1])

        pref_i64 = torch.zeros((2, 1024), dtype=torch.int64)
        pref_cu = torch.zeros((2, 9), dtype=torch.int32)
        pref_slot = torch.zeros((1024,), dtype=torch.int32)
        pref_bt = torch.zeros((8, 8), dtype=torch.int32)

        core.add_request([10, 11, 12], 0.7, 10, False, 0, 0, 2147483647, 0, [], 0.92, 40, 0.05, 1.0, -1)
        core.add_request([20, 21], 0.0, 10, False, 0, 0, 2147483647, 0, [], 1.0, -1, 0.0, 1.0, -1)
        meta = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        self.assertFalse(bool(meta["all_greedy"]))
        self.assertFalse(bool(meta["needs_special_sampler"]))
        self.assertEqual(list(meta["top_ks"]), [40, -1])

        sampled[0] = 30
        sampled[1] = 31
        core.commit_prefill_tokens(sampled)

        act_bs, gbs, greedy, _ = core.pack_decode_step_bound(0)
        self.assertEqual((act_bs, gbs, greedy), (2, 2, False))
        self.assertFalse(core.batch_needs_special_sampler())
        self.assertAlmostEqual(float(f32[0][0, 0].item()), 0.7, places=5)
        self.assertAlmostEqual(float(f32[0][1, 0].item()), 0.92, places=5)
        self.assertAlmostEqual(float(f32[0][2, 0].item()), 0.05, places=5)
        self.assertEqual(int(i64[0][6, 0].item()), 40)

        self.assertTrue(core.try_prepack_next_decode_bound(1, gbs))
        self.assertAlmostEqual(float(f32[1][1, 0].item()), 0.92, places=5)
        self.assertEqual(int(i64[1][6, 0].item()), 40)

    def test_multiprocess_async_engine_detached_ipc_and_sse(self) -> None:
        from tinyvllm.engine.multiprocess_engine import MultiprocessAsyncLLMEngine

        async def _run_mp():
            mp_eng = MultiprocessAsyncLLMEngine(
                tokenizer=_MockTokenizer(),
                custom_factory=_create_mock_engine_for_mp,
                startup_timeout_s=30.0,
            )
            srv = OpenAIServingServer(mp_eng, model_name="hayate-mp-test")
            host, port = await srv.start("127.0.0.1", 0)
            try:
                r1, r2, r3 = await asyncio.gather(
                    mp_eng.generate_one([10, 11], SamplingParams(max_tokens=4)),
                    mp_eng.generate_one([20, 21, 22], SamplingParams(max_tokens=6)),
                    mp_eng.generate_one("hello world", SamplingParams(max_tokens=3)),
                )
                self.assertEqual(len(r1["token_ids"]), 4)
                self.assertEqual(len(r2["token_ids"]), 6)
                self.assertEqual(len(r3["token_ids"]), 3)

                reader, writer = await asyncio.open_connection(host, port)
                req_body = json.dumps(
                    {
                        "model": "hayate-mp-test",
                        "messages": [{"role": "user", "content": "Detached IPC SSE test"}],
                        "max_tokens": 5,
                        "stream": True,
                    }
                ).encode("utf-8")
                http_req = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: {host}:{port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(req_body)}\r\n\r\n"
                ).encode("ascii") + req_body
                writer.write(http_req)
                await writer.drain()
                raw_resp = (await reader.read()).decode("utf-8")
                writer.close()
                await writer.wait_closed()
                self.assertIn("200 OK", raw_resp)
                self.assertIn("chat.completion.chunk", raw_resp)
                self.assertIn("data: [DONE]", raw_resp)
            finally:
                await srv.close()
                await mp_eng.shutdown()

        asyncio.run(_run_mp())

    def test_structured_json_schema_fsm_100pct_valid_under_random_logits(self) -> None:
        from tinyvllm.layers.structured_output import (
            apply_packed_vocab_bitmask,
            compile_response_format_fsm,
        )

        # Build a realistic multi-char BPE vocabulary including single chars, multi-char JSON tokens, UTF-8, and invalid junk
        vocab_pieces = [chr(c) for c in range(32, 127)] + [
            "\n",
            "\t",
            '{"',
            '": ',
            '", "',
            "user_id",
            "status",
            "score",
            "verified",
            "tags",
            "meta",
            "city",
            "active",
            "pending",
            "true",
            "false",
            "123",
            "0.95",
            "中文",
            "SELECT * FROM",
            "undefined",
            "{{bad}}",
            "<|im_end|>",
        ]
        eos_id = len(vocab_pieces) - 1

        class _VocabTok:
            all_special_ids = [eos_id]
            eos_token_id = eos_id

            def batch_decode(self, batch, **kwargs):
                return ["".join(vocab_pieces[i] for i in row) for row in batch]

        vtok = _VocabTok()
        schema = {
            "type": "object",
            "properties": {
                "user_id": {"type": "integer"},
                "status": {"enum": ["active", "pending"]},
                "score": {"type": "number"},
                "verified": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "meta": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
        fsm = compile_response_format_fsm(
            {"type": "json_schema", "json_schema": {"schema": schema}},
            vtok,
            len(vocab_pieces),
            extra_eos_ids=[eos_id],
        )
        self.assertIsNotNone(fsm)

        torch.manual_seed(2026)
        valid_count = 0
        quote_id = vocab_pieces.index('"')
        rbrack_id = vocab_pieces.index("]")
        for _trial in range(25):
            st = 0
            pieces = []
            hit_eos = False
            for _step in range(600):
                logits = torch.randn((1, len(vocab_pieces)), dtype=torch.float32)
                logits[0, quote_id] += 2.0
                logits[0, rbrack_id] += 2.0
                if st in fsm.accepting_states:
                    logits[0, eos_id] += 6.0
                apply_packed_vocab_bitmask(logits, fsm.bitmask_table_cpu, torch.tensor([st], dtype=torch.int32))
                probs = torch.softmax(logits, dim=-1)
                tid = int(torch.multinomial(probs[0], 1).item())
                if tid == eos_id:
                    hit_eos = True
                    break
                pieces.append(vocab_pieces[tid])
                st = fsm.advance_token(st, tid)
                self.assertGreaterEqual(st, 0)
            self.assertTrue(hit_eos)
            obj = json.loads("".join(pieces))
            self.assertIsInstance(obj["user_id"], int)
            self.assertIn(obj["status"], ("active", "pending"))
            self.assertIsInstance(obj["score"], (int, float))
            self.assertIsInstance(obj["verified"], bool)
            self.assertIsInstance(obj["tags"], list)
            self.assertIn("city", obj["meta"])
            valid_count += 1
        self.assertEqual(valid_count, 25)

    def test_cpp17_zero_memory_ngram_speculative_verification_and_block_rollback(self) -> None:
        ext = load_hayate_cpp_scheduler_ext()
        # Small block_size=4 to aggressively exercise multi-block allocation and partial rollback across block boundaries!
        core = ext.HayateFastSchedulerCore(4, 256, 32, 4, 9999, 16)
        i64 = [torch.zeros((7, 4), dtype=torch.int64) for _ in range(2)]
        i32 = [torch.zeros((2 * 4 + 4 * 16,), dtype=torch.int32) for _ in range(2)]
        f32 = [torch.zeros((3, 4), dtype=torch.float32) for _ in range(2)]
        sampled = torch.zeros((32,), dtype=torch.int64)
        core.bind_persistent_arenas(i64[0], i64[1], i32[0], i32[1], f32[0][0], sampled, [1, 2, 4])
        core.bind_sampling_arenas(f32[0], f32[1])

        pref_i64 = torch.zeros((2, 256), dtype=torch.int64)
        pref_cu = torch.zeros((2, 5), dtype=torch.int32)
        pref_slot = torch.zeros((256,), dtype=torch.int32)
        pref_bt = torch.zeros((4, 16), dtype=torch.int32)

        # Register compressed L0 prefix rule so `raw_prompt` goes into `prompt_lookup_pool`!
        core.register_latent_prefix(1, [10, 20, 30, 40, 50, 60, 70, 80], [90])
        # Prompt ends with [20, 30, 40] -> matches [20, 30, 40] inside compressed 32K prefix and proposes [50, 60, 70, 80]!
        core.add_request(
            [10, 20, 30, 40, 50, 60, 70, 80, 20, 30],
            0.0,
            16,
            False,
            0,
            0,
            2147483647,
            1,
            [],
            1.0,
            -1,
            0.0,
            1.0,
            -1,
            4,  # speculative_lookahead = 4
        )
        _ = core.schedule_prefill_and_pack(pref_i64, pref_cu, pref_slot, pref_bt)
        sampled[0] = 40  # Now seq tail is [..., 20, 30, 40]!
        core.commit_prefill_tokens(sampled)

        self.assertTrue(core.can_try_speculative_step())
        smeta = core.pack_speculative_verify_step(pref_i64, pref_cu, pref_slot, pref_bt)
        self.assertTrue(bool(smeta["has_draft"]))
        self.assertEqual(int(smeta["total_q"]), 5)  # 1 base token (40) + 4 draft tokens [50, 60, 70, 80]
        self.assertEqual([int(x) for x in pref_i64[0, :5].tolist()], [40, 50, 60, 70, 80])

        # Target accepts first 2 drafts (50, 60) and rejects 3rd (predicts 777 instead of 70)!
        sampled[0] = 50
        sampled[1] = 60
        sampled[2] = 777
        sampled[3] = 888
        sampled[4] = 999
        emitted, accepted, proposed = core.commit_speculative_tokens(sampled)
        self.assertEqual((int(emitted), int(accepted), int(proposed)), (3, 2, 4))

        # Finish cleanly with EOS and verify 100% of KV blocks returned to free pool!
        act_bs, *_ = core.pack_decode_step_bound(0)
        self.assertEqual(act_bs, 1)
        sampled[0] = 9999
        core.commit_decode_tokens_bound(1)
        done = core.collect_finished_completions()
        self.assertEqual(list(done[0][1]), [40, 50, 60, 777, 9999])
        self.assertEqual(core.num_free_blocks(), 32)


if __name__ == "__main__":
    unittest.main()
