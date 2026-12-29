"""End-to-end tests for the 4 production engine gap closures:

1. Multi-GPU TP=2/4 online automatic L1 -> L2 -> L0 eviction archival & wakeup (`world_size > 1`)
2. C++17 online Chunked Prefill (`chunked_prefill_size > 0`): fair decode interleaving & bit-exact parity
3. Zero-OOM chunked LM-head self-information (`Stage 1` gatekeeper) + boundary stitching across chunks
4. Native `Qwen3MoeForCausalLM` sparse MoE architecture + `FP8 (float8_e4m3fn)` safetensor checkpoint loader
"""

from __future__ import annotations

from types import SimpleNamespace
import tempfile
import unittest

from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.engine.cpp_fast_scheduler import CppFastDecodeEngine, load_hayate_cpp_scheduler_ext
from tinyvllm.lora.compressibility_gatekeeper import compute_chunked_lm_head_surprisal_nats
from tinyvllm.lora.l1_eviction_archiver import L1EvictionLatentArchiver
from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools
from tinyvllm.models.qwen3 import Qwen3ForCausalLM
from tinyvllm.models.qwen3_moe import Qwen3MoeForCausalLM
from tinyvllm.sampling_params import SamplingParams
from tinyvllm.layers.sampler import Sampler
from tinyvllm.utils.loader import load_model


def _bind_kv_caches(model: nn.Module, kv_cache: torch.Tensor) -> None:
    for l_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn.attn
        attn.layer_idx = l_idx
        attn.k_cache = kv_cache[0, l_idx]
        attn.v_cache = kv_cache[1, l_idx]


class _FakeTokenizer:
    def encode(self, s: str) -> list[int]:
        return [10 + (ord(ch) % 50) for ch in s]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(x) for x in ids)


class _SingleRankHarness:
    def __init__(self, model: nn.Module, hf_cfg, *, chunked_prefill_size: int = 0, num_blocks: int = 16, block_size: int = 64):
        self.hf_cfg = hf_cfg
        self.config = SimpleNamespace(
            hf_config=hf_cfg,
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            kvcache_block_size=block_size,
            num_kvcache_blocks=num_blocks,
            eos=99999,
            max_model_len=1024,
            enforce_eager=True,
            prefix_lora_max_slots=0,
            latent_dir_max_slots=2,
            chunked_prefill_size=chunked_prefill_size,
        )
        n_layers = int(hf_cfg.num_hidden_layers)
        n_kv = int(hf_cfg.num_key_value_heads)
        h_dim = int(hf_cfg.head_dim)
        self.kv_cache = torch.zeros((2, n_layers, num_blocks, block_size, n_kv, h_dim), dtype=torch.float32)
        _bind_kv_caches(model, self.kv_cache)
        model._paged_latent_dir_pools = install_paged_latent_index_weight_pools(
            model,
            max_slots=2,
            layer_group_size=1,
            num_blocks_per_group=32,
            max_blocks_per_slot=16,
            block_size=block_size,
            max_rank=32,
            dtype=torch.float32,
        )
        self.runner = SimpleNamespace(
            config=self.config,
            kv_cache=self.kv_cache,
            model=model,
            sampler=Sampler(),
            world_size=1,
            enforce_eager=True,
        )
        self.engine = SimpleNamespace(
            model_runner=self.runner,
            tokenizer=_FakeTokenizer(),
            l1_eviction_archiver=None,
            latent_dir_registry=None,
        )


class TestProductionGapClosures(unittest.TestCase):
    def test_chunked_prefill_interleaves_decode_and_matches_full_prefill_bit_exact(self) -> None:
        torch.manual_seed(7)
        hf_cfg = SimpleNamespace(
            model_type="qwen3",
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            max_position_embeddings=2048,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        base_model = Qwen3ForCausalLM(hf_cfg).float().eval()
        for p in base_model.parameters():
            nn.init.normal_(p, mean=0.0, std=0.04)

        import copy

        model_full = copy.deepcopy(base_model)
        model_chunk = copy.deepcopy(base_model)

        h_full = _SingleRankHarness(model_full, hf_cfg, chunked_prefill_size=0, num_blocks=24, block_size=32)
        h_chunk = _SingleRankHarness(model_chunk, hf_cfg, chunked_prefill_size=64, num_blocks=24, block_size=32)
        eng_full = CppFastDecodeEngine(h_full.engine)
        eng_chunk = CppFastDecodeEngine(h_chunk.engine)

        short_prompt = [5 + (i % 40) for i in range(20)]
        long_prompt = [12 + ((i * 7) % 90) for i in range(210)]  # 210 tokens -> 4 chunks of 64!

        # 1) Offline parity check: full prefill vs chunked prefill (chunk=64) produce identical tokens!
        sp_det = SamplingParams(temperature=0.0, max_tokens=6, ignore_eos=True)
        out_full = eng_full.generate_fast([short_prompt, long_prompt], sp_det, use_tqdm=False)
        out_chunk = eng_chunk.generate_fast([short_prompt, long_prompt], sp_det, use_tqdm=False)
        self.assertEqual(out_full[0]["token_ids"], out_chunk[0]["token_ids"])
        self.assertEqual(out_full[1]["token_ids"], out_chunk[1]["token_ids"])

        # 2) Online continuous-batching ITL interleaving check:
        #    Start user A decoding first, then inject 210-token cold user B mid-stream!
        eng_chunk.core.reset_all()
        sid_a = eng_chunk.enqueue_online_request(short_prompt, SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))
        ev0 = eng_chunk.step_online_once()  # Prefills short user A and emits 1st token
        self.assertEqual(len(ev0), 1)
        self.assertEqual(ev0[0][0], sid_a)

        sid_b = eng_chunk.enqueue_online_request(long_prompt, SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True))
        step_trace: list[str] = []
        tokens_a = [ev0[0][1]]
        tokens_b: list[int] = []
        while not eng_chunk.core.is_finished():
            evs = eng_chunk.step_online_once()
            if not evs:
                step_trace.append("P_CHUNK")
            else:
                emitted_sids = {e[0] for e in evs}
                step_trace.append("EMIT_" + "_".join(str(s) for s in sorted(emitted_sids)))
                for s, tok, _fin in evs:
                    if s == sid_a:
                        tokens_a.append(tok)
                    elif s == sid_b:
                        tokens_b.append(tok)

        stats = eng_chunk.core.get_chunked_prefill_stats()
        self.assertGreaterEqual(stats["prefill_chunks_executed"], 4)
        self.assertGreaterEqual(stats["interleaved_decode_steps"], 3)
        # User A never suffers >1 consecutive P_CHUNK step without emitting a decode token!
        for idx_s in range(len(step_trace) - 1):
            self.assertFalse(step_trace[idx_s] == "P_CHUNK" and step_trace[idx_s + 1] == "P_CHUNK")
        self.assertEqual(tokens_a[:6], out_full[0]["token_ids"])
        self.assertEqual(tokens_b, out_full[1]["token_ids"][:4])

    def test_chunked_stage1_self_information_zero_oom_and_online_stitching(self) -> None:
        torch.manual_seed(19)
        t_len, d_model, vocab = 300, 32, 96
        hidden = torch.randn(t_len, d_model)
        lm_w = torch.randn(vocab, d_model)
        lm_b = torch.randn(vocab)
        toks = torch.randint(0, vocab, (t_len,))

        # Reference full-tensor NLL
        full_logits = F.linear(hidden[:-1], lm_w, lm_b).float()
        ref_nll = F.cross_entropy(full_logits, toks[1:], reduction="none")

        # 1) Single-call tiled computation (`chunk_size=37`)
        tiled_nll = compute_chunked_lm_head_surprisal_nats(
            hidden, lm_w, toks, lm_head_bias=lm_b, chunk_size=37
        )
        self.assertTrue(torch.allclose(ref_nll, tiled_nll, atol=1e-5))

        # 2) Multi-step Chunked-Prefill stitched computation (`[0:110]`, `[110:220]`, `[220:300]`)
        parts = []
        prev_h = None
        for s, e in ((0, 110), (110, 220), (220, 300)):
            p_nll = compute_chunked_lm_head_surprisal_nats(
                hidden[s:e], lm_w, toks[s:e], lm_head_bias=lm_b, prev_last_hidden=prev_h, chunk_size=32
            )
            parts.append(p_nll)
            prev_h = hidden[e - 1 : e]
        stitched_nll = torch.cat(parts, dim=0)
        self.assertTrue(torch.allclose(ref_nll, stitched_nll, atol=1e-5))

        # 3) Verify live online Stage-1 recording inside CppFastDecodeEngine under Chunked Prefill
        hf_cfg = SimpleNamespace(
            model_type="qwen3",
            vocab_size=96,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=1024,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        model = Qwen3ForCausalLM(hf_cfg).float().eval()
        h = _SingleRankHarness(model, hf_cfg, chunked_prefill_size=64, num_blocks=16, block_size=32)
        archiver = L1EvictionLatentArchiver(
            max_l0_slots=2,
            min_archive_tokens=128,
            keep_tail_tokens=16,
            layer_group_size=1,
            rank_k=16,
            rank_v=16,
            pin_memory=False,
            adaptive_svd_gate=True,
            enable_online_stage1_gate=True,
        )
        h.engine.l1_eviction_archiver = archiver
        eng = CppFastDecodeEngine(h.engine)
        prompt = [3 + (i % 70) for i in range(180)]
        _ = eng.generate_fast([prompt], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
        tot_s1 = (
            archiver.stats["stage1_routed_temporal_lora"]
            + archiver.stats["stage1_routed_latent_dir"]
            + archiver.stats["stage1_kept_l1_short"]
        )
        self.assertEqual(tot_s1, 1)

    def test_multi_gpu_tp2_online_auto_eviction_archive_and_wakeup(self) -> None:
        """Simulate a 2-rank TP=2 cluster (Rank 0 + Worker Rank 1) with independent KV-head shards
        and verify online automatic L1 -> L2 -> L0 eviction archival & slot wakeup across all TP ranks!"""
        torch.manual_seed(42)
        hf_cfg = SimpleNamespace(
            model_type="qwen3",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            max_position_embeddings=1024,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            rope_theta=10000.0,
            tie_word_embeddings=True,
        )
        # Each TP=2 rank holds 2 of the 4 KV heads (`n_kv_local = 2`) and 5 KV blocks of size 32
        local_cfg = SimpleNamespace(**{**hf_cfg.__dict__, "num_attention_heads": 2, "num_key_value_heads": 2})
        m_r0 = Qwen3ForCausalLM(local_cfg).float().eval()
        m_r1 = Qwen3ForCausalLM(local_cfg).float().eval()
        kv_r0 = torch.randn((2, 2, 6, 32, 2, 8), dtype=torch.float32)
        kv_r1 = torch.randn((2, 2, 6, 32, 2, 8), dtype=torch.float32)
        _bind_kv_caches(m_r0, kv_r0)
        _bind_kv_caches(m_r1, kv_r1)
        for m in (m_r0, m_r1):
            m._paged_latent_dir_pools = install_paged_latent_index_weight_pools(
                m,
                max_slots=1,
                layer_group_size=1,
                num_blocks_per_group=16,
                max_blocks_per_slot=8,
                block_size=32,
                max_rank=16,
                dtype=torch.float32,
            )

        arch_r0 = L1EvictionLatentArchiver(
            max_l0_slots=1,
            min_archive_tokens=96,
            keep_tail_tokens=16,
            layer_group_size=1,
            rank_k=16,
            rank_v=16,
            segment_tokens=64,
            pin_memory=False,
            adaptive_svd_gate=True,
            enable_kl_circuit_breaker=True,
            max_probe_attn_kl_nats=5.0,
        )
        arch_r1 = L1EvictionLatentArchiver(
            max_l0_slots=1,
            min_archive_tokens=96,
            keep_tail_tokens=16,
            layer_group_size=1,
            rank_k=16,
            rank_v=16,
            segment_tokens=64,
            pin_memory=False,
            adaptive_svd_gate=False,
            enable_kl_circuit_breaker=False,
        )

        class _MockTP2Runner:
            def __init__(self):
                self.world_size = 2
                self.enforce_eager = True
                self.kv_cache = kv_r0
                self.model = m_r0
                self.sampler = Sampler()
                self._tp_local_archiver = arch_r0
                self.config = SimpleNamespace(
                    hf_config=hf_cfg,
                    max_num_seqs=4,
                    max_num_batched_tokens=512,
                    kvcache_block_size=32,
                    num_kvcache_blocks=6,
                    eos=99999,
                    max_model_len=512,
                    enforce_eager=True,
                    prefix_lora_max_slots=0,
                    latent_dir_max_slots=1,
                    chunked_prefill_size=0,
                )

            def call(self, method_name: str, *args):
                if method_name == "init_cpp_fast_tp_worker":
                    _, max_bs, max_blks, max_btoks, _ = args
                    self._cpp_tp_shm_pref_i64 = torch.zeros((2, max_btoks), dtype=torch.int64)
                    self._cpp_tp_shm_pref_cu = torch.zeros((2, max_bs + 1), dtype=torch.int32)
                    self._cpp_tp_shm_pref_slot = torch.zeros((max_btoks,), dtype=torch.int32)
                    self._cpp_tp_shm_pref_bt = torch.zeros((max_bs, max_blks), dtype=torch.int32)
                    return True
                if method_name == "tp_parallel_archive_victim":
                    key, pref_toks, blk_ids, n_tok, n_q, r_theta, seg_over, skip_r0 = args
                    if not skip_r0:
                        arch_r0.archive_victim_from_kv_cache(
                            key=key,
                            prefix_tokens=pref_toks,
                            block_ids=blk_ids,
                            num_tokens=n_tok,
                            kv_cache=kv_r0,
                            model=m_r0,
                            num_q_heads=n_q,
                            rope_theta=r_theta,
                            segment_tokens_override=seg_over,
                        )
                    arch_r1.archive_victim_from_kv_cache(
                        key=key,
                        prefix_tokens=pref_toks,
                        block_ids=blk_ids,
                        num_tokens=n_tok,
                        kv_cache=kv_r1,
                        model=m_r1,
                        num_q_heads=n_q,
                        rope_theta=r_theta,
                        segment_tokens_override=seg_over,
                    )
                    return True
                if method_name == "tp_sync_slot_wakeup":
                    key, slot_id, ev_slot, new_c_max = args
                    return arch_r1.force_promote_key_to_slot(
                        key, slot_id=slot_id, evicted_slot_id=ev_slot, model=m_r1, new_c_max=new_c_max
                    )
                if method_name == "recapture_cpp_fast_tp_graphs":
                    return True
                if method_name == "run_cpp_fast_tp_prefill":
                    bsz = int(args[0])
                    return torch.randn((bsz, hf_cfg.vocab_size), dtype=torch.float32)
                return True

        runner = _MockTP2Runner()
        eng_obj = SimpleNamespace(
            model_runner=runner, tokenizer=_FakeTokenizer(), l1_eviction_archiver=arch_r0, latent_dir_registry=None
        )
        fast_eng = CppFastDecodeEngine(eng_obj)
        try:
            fast_eng.core.set_auto_archive_policy(True, 96, 16)

            # Topic A (96 prefix tokens = 3 blocks + 16 query tokens = 4 blocks out of 6)
            topic_a = [10 + (i % 45) for i in range(96)]
            _ = fast_eng._enqueue_single_sp_request(
                topic_a + [55] * 16, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
            )
            _ = fast_eng._execute_prefill_step()
            _ = fast_eng.core.collect_finished_completions()

            # Topic B (another 4 blocks -> forces eviction of Topic A's L1 blocks, triggering TP=2 archive!)
            topic_b = [20 + ((i * 3) % 40) for i in range(96)]
            _ = fast_eng._enqueue_single_sp_request(
                topic_b + [56] * 16, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
            )
            _ = fast_eng._execute_prefill_step()
            _ = fast_eng.core.collect_finished_completions()

            self.assertEqual(arch_r0.stats["l1_eviction_archives"], 1)
            self.assertEqual(arch_r1.stats["l1_eviction_archives"], 1)

            # Re-query Topic A: Rank 0 promotes L2 -> L0 slot 1 AND broadcasts wakeup to Worker Rank 1!
            sid_re = fast_eng._enqueue_single_sp_request(
                topic_a + [57] * 12, SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
            )
            self.assertGreaterEqual(sid_re, 0)
            self.assertEqual(arch_r0.stats["l2_to_l0_wakeups"], 1)
            self.assertEqual(arch_r1.stats["l2_to_l0_wakeups"], 1)
            # Verify BOTH Rank 0 and Rank 1 have identical active L0 slot 1 & segment counts!
            self.assertEqual(
                m_r0._paged_latent_dir_pools[0].slot_segment_rows.get(1),
                m_r1._paged_latent_dir_pools[0].slot_segment_rows.get(1),
            )
        finally:
            if getattr(runner, "_cpp_tp_shm", None) is not None:
                runner._cpp_tp_shm.close()
                runner._cpp_tp_shm.unlink()

    def test_native_qwen3_moe_and_fp8_safetensors_checkpoint_loader(self) -> None:
        torch.manual_seed(101)
        moe_cfg = SimpleNamespace(
            model_type="qwen3_moe",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            num_experts=4,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            decoder_sparse_step=1,
            mlp_only_layers=[],
            shared_expert_intermediate_size=0,
            max_position_embeddings=512,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            rope_theta=10000.0,
            tie_word_embeddings=False,
        )
        model = Qwen3MoeForCausalLM(moe_cfg).to(torch.float32).eval()
        kv_cache = torch.zeros((2, 2, 8, 32, 2, 8), dtype=torch.float32)
        _bind_kv_caches(model, kv_cache)

        # Build a synthetic HuggingFace FP8 (float8_e4m3fn + 2D block weight_scale_inv) + MoE expert checkpoint!
        state_tensors: dict[str, torch.Tensor] = {}
        ref_gate0 = torch.randn(16, 32, dtype=torch.float32) * 0.2

        # Save embed_tokens, norm, lm_head, attention, layernorms, router gates, and FP8 MoE experts
        state_tensors["model.embed_tokens.weight"] = torch.randn(64, 32, dtype=torch.float32) * 0.1
        state_tensors["model.norm.weight"] = torch.ones(32, dtype=torch.float32)
        state_tensors["lm_head.weight"] = torch.randn(64, 32, dtype=torch.float32) * 0.1

        for l_idx in range(2):
            pfx = f"model.layers.{l_idx}"
            state_tensors[f"{pfx}.input_layernorm.weight"] = torch.ones(32, dtype=torch.float32)
            state_tensors[f"{pfx}.post_attention_layernorm.weight"] = torch.ones(32, dtype=torch.float32)
            state_tensors[f"{pfx}.self_attn.q_proj.weight"] = torch.randn(32, 32, dtype=torch.float32) * 0.05
            state_tensors[f"{pfx}.self_attn.k_proj.weight"] = torch.randn(16, 32, dtype=torch.float32) * 0.05
            state_tensors[f"{pfx}.self_attn.v_proj.weight"] = torch.randn(16, 32, dtype=torch.float32) * 0.05
            state_tensors[f"{pfx}.self_attn.o_proj.weight"] = torch.randn(32, 32, dtype=torch.float32) * 0.05
            state_tensors[f"{pfx}.self_attn.q_norm.weight"] = torch.ones(8, dtype=torch.float32)
            state_tensors[f"{pfx}.self_attn.k_norm.weight"] = torch.ones(8, dtype=torch.float32)
            state_tensors[f"{pfx}.mlp.gate.weight"] = torch.randn(4, 32, dtype=torch.float32) * 0.1

            for e_idx in range(4):
                epfx = f"{pfx}.mlp.experts.{e_idx}"
                g_w = ref_gate0 if (l_idx == 0 and e_idx == 0) else (torch.randn(16, 32) * 0.1)
                u_w = torch.randn(16, 32) * 0.1
                d_w = torch.randn(32, 16) * 0.1
                # Store expert 0 on layer 0 as real FP8 E4M3 + 2x2 block scale_inv + dummy input_scale!
                if hasattr(torch, "float8_e4m3fn") and l_idx == 0 and e_idx == 0:
                    blk_scale = torch.tensor([[0.05, 0.08], [0.06, 0.04]], dtype=torch.float32)
                    s_exp = blk_scale.repeat_interleave(8, dim=0).repeat_interleave(16, dim=1)
                    fp8_w = (g_w / s_exp).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    state_tensors[f"{epfx}.gate_proj.weight"] = fp8_w
                    state_tensors[f"{epfx}.gate_proj.weight_scale_inv"] = blk_scale
                    state_tensors[f"{epfx}.gate_proj.input_scale"] = torch.tensor([1.0], dtype=torch.float32)
                    expected_dequant = fp8_w.to(torch.float32) * s_exp
                else:
                    state_tensors[f"{epfx}.gate_proj.weight"] = g_w
                state_tensors[f"{epfx}.up_proj.weight"] = u_w
                state_tensors[f"{epfx}.down_proj.weight"] = d_w

        with tempfile.TemporaryDirectory() as tmpdir:
            save_file(state_tensors, f"{tmpdir}/model.safetensors")
            load_model(model, tmpdir)

        if hasattr(torch, "float8_e4m3fn"):
            loaded_g0 = model.model.layers[0].mlp.w_gate_up.data[0, :16, :]
            self.assertTrue(torch.allclose(loaded_g0, expected_dequant, atol=1e-5))

        # Verify small-batch (<128) bmm path and large-batch (>128) grouped-expert path match identically!
        moe_blk = model.model.layers[0].mlp
        x_test = torch.randn(140, 32, dtype=torch.float32)
        y_grouped = moe_blk(x_test)  # 140 > 128 -> grouped prefill path
        y_bmm_parts = [moe_blk(x_test[:70]), moe_blk(x_test[70:])]  # 70 <= 128 -> CUDA-Graph bmm path
        y_bmm = torch.cat(y_bmm_parts, dim=0)
        self.assertTrue(torch.allclose(y_grouped, y_bmm, atol=1e-5))

        # Run full Qwen3MoeForCausalLM inside CppFastDecodeEngine end-to-end!
        cfg_wrap = SimpleNamespace(
            hf_config=moe_cfg,
            max_num_seqs=4,
            max_num_batched_tokens=256,
            kvcache_block_size=32,
            num_kvcache_blocks=8,
            eos=99999,
            max_model_len=256,
            enforce_eager=True,
            prefix_lora_max_slots=0,
            latent_dir_max_slots=0,
            chunked_prefill_size=32,
        )
        runner = SimpleNamespace(
            config=cfg_wrap,
            kv_cache=kv_cache,
            model=model,
            sampler=Sampler(),
            world_size=1,
            enforce_eager=True,
        )
        eng_ns = SimpleNamespace(
            model_runner=runner, tokenizer=_FakeTokenizer(), l1_eviction_archiver=None, latent_dir_registry=None
        )
        fast_moe = CppFastDecodeEngine(eng_ns)
        res = fast_moe.generate_fast([[3, 7, 11, 15, 19] * 10], SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True), use_tqdm=False)
        self.assertEqual(len(res[0]["token_ids"]), 4)

    def test_scan_resistant_2hit_ghost_filter_skips_oneshots(self):
        from tinyvllm.lora.l1_eviction_archiver import L1EvictionLatentArchiver
        from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools

        hf_cfg = SimpleNamespace(
            vocab_size=1024,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=32,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            rope_theta=10000.0,
            max_position_embeddings=1024,
            tie_word_embeddings=True,
        )
        m = Qwen3ForCausalLM(hf_cfg).float().eval()
        kv = torch.randn((2, 2, 16, 32, 2, 8), dtype=torch.float32)
        _bind_kv_caches(m, kv)
        m._paged_latent_dir_pools = install_paged_latent_index_weight_pools(
            m, max_slots=2, layer_group_size=1, num_blocks_per_group=16, max_blocks_per_slot=8, block_size=32, max_rank=8, dtype=torch.float32
        )
        arch = L1EvictionLatentArchiver(
            max_l0_slots=2,
            min_archive_tokens=64,
            keep_tail_tokens=8,
            layer_group_size=1,
            rank_k=8,
            rank_v=8,
            segment_tokens=64,
            pin_memory=False,
            min_reuse_hits=2,
        )
        cfg_w = SimpleNamespace(
            hf_config=hf_cfg,
            max_num_seqs=4,
            max_num_batched_tokens=512,
            kvcache_block_size=32,
            num_kvcache_blocks=16,
            eos=99999,
            max_model_len=512,
            enforce_eager=True,
            prefix_lora_max_slots=0,
            latent_dir_max_slots=2,
            chunked_prefill_size=0,
        )
        run_w = SimpleNamespace(config=cfg_w, kv_cache=kv, model=m, sampler=Sampler(), world_size=1, enforce_eager=True)
        eng_w = SimpleNamespace(model_runner=run_w, tokenizer=_FakeTokenizer(), l1_eviction_archiver=arch, latent_dir_registry=None)
        fast = CppFastDecodeEngine(eng_w)
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

        # 1) Cold one-shot (>= 64 tokens, seen ONLY ONCE) -> skipped by 2-hit ghost filter!
        oneshot = [100 + i for i in range(110)]
        fast.generate_fast([oneshot], sp1, use_tqdm=False)
        self.assertEqual(len(fast.core.pop_and_pin_high_watermark_victims(0.0, 4)), 0)

        # 2) Multi-turn session: Turn 1 (ghost=1, skip), Turn 2 (ghost=2, registers exact 96-token shared root!)
        shared_root = [300 + i for i in range(96)]
        fast.generate_fast([shared_root + [501 + i for i in range(12)]], sp1, use_tqdm=False)
        self.assertEqual(len(fast.core.pop_and_pin_high_watermark_victims(0.0, 4)), 0)

        fast.generate_fast([shared_root + [601 + i for i in range(44)]], sp1, use_tqdm=False)
        vics = fast.core.pop_and_pin_high_watermark_victims(0.0, 4)
        self.assertEqual(len(vics), 1)
        self.assertEqual(int(vics[0]["num_tokens"]), 96)
        self.assertEqual(list(vics[0]["prefix_tokens"]), shared_root)
        fast.core.unpin_archived_blocks(list(vics[0]["block_ids"]))

    def test_variable_length_short_tail_segment_swap_in_under_max_rank(self):
        from tinyvllm.lora.l1_eviction_archiver import L1EvictionLatentArchiver
        from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools

        torch.manual_seed(77)
        hf_cfg = SimpleNamespace(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            rope_theta=10000.0,
            max_position_embeddings=1024,
            tie_word_embeddings=True,
        )
        m = Qwen3ForCausalLM(hf_cfg).float().eval()
        kv = torch.randn((2, 2, 8, 32, 2, 8), dtype=torch.float32)
        _bind_kv_caches(m, kv)
        m._paged_latent_dir_pools = install_paged_latent_index_weight_pools(
            m,
            max_slots=1,
            layer_group_size=1,
            num_blocks_per_group=16,
            max_blocks_per_slot=8,
            block_size=32,
            max_rank=16,
            max_segments_per_slot=2,
            dtype=torch.float32,
        )
        arch = L1EvictionLatentArchiver(
            max_l0_slots=1,
            max_l2_entries=4,
            min_archive_tokens=64,
            keep_tail_tokens=8,
            layer_group_size=1,
            rank_k=16,
            rank_v=16,
            sink_tokens=4,
            segment_tokens=64,
            pin_memory=False,
            adaptive_svd_gate=False,
        )
        # Doc A: 76 archived tokens -> Seg 0 = 64 toks (ctx=60, rank=16), Seg 1 = 12 toks (ctx=8 < max_rank 16 -> rank=8!)
        doc_a = [10 + (i % 120) for i in range(88)]
        doc_b = [90 + (i % 120) for i in range(88)]
        arch.archive_victim_from_kv_cache(
            key="doc_a", prefix_tokens=doc_a[:76], block_ids=[0, 1, 2], num_tokens=76, kv_cache=kv, model=m, num_q_heads=4
        )
        arch.archive_victim_from_kv_cache(
            key="doc_b", prefix_tokens=doc_b[:76], block_ids=[3, 4, 5], num_tokens=76, kv_cache=kv, model=m, num_q_heads=4
        )
        # Evict Doc A from L0 by promoting Doc B, then wake Doc A back from L2 -> L0 via _swap_in_multi_segment_pinned_l2!
        rem_b, slot_b = arch.match_and_promote_if_needed(doc_b, model=m)
        self.assertEqual(slot_b, 1)
        self.assertEqual(len(rem_b), 12)
        rem_a, slot_a = arch.match_and_promote_if_needed(doc_a + [204, 205], model=m)
        self.assertEqual(slot_a, 1)
        self.assertEqual(len(rem_a), 14)
        self.assertGreaterEqual(arch.stats["l2_to_l0_wakeups"], 2)

    def test_native_fp8_e4m3_l1_kv_and_three_tier_l0_l2_l3_nvme_async_prefetch(self):
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")
        import tempfile
        from tinyvllm.lora.l1_eviction_archiver import L1EvictionLatentArchiver
        from tinyvllm.lora.paged_latent_index_pool import install_paged_latent_index_weight_pools

        torch.manual_seed(2026)
        hf_cfg = SimpleNamespace(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            rope_theta=10000.0,
            max_position_embeddings=1024,
            tie_word_embeddings=True,
        )
        with tempfile.TemporaryDirectory() as l3_tmp:
            m = Qwen3ForCausalLM(hf_cfg).float().eval()
            kv_fp8 = torch.zeros((2, 2, 16, 32, 2, 16), dtype=torch.float8_e4m3fn)
            _bind_kv_caches(m, kv_fp8)
            m._paged_latent_dir_pools = install_paged_latent_index_weight_pools(
                m,
                max_slots=1,
                layer_group_size=1,
                num_blocks_per_group=16,
                max_blocks_per_slot=8,
                block_size=32,
                max_rank=16,
                max_segments_per_slot=1,
                dtype=torch.float32,
            )
            arch = L1EvictionLatentArchiver(
                max_l0_slots=1,
                max_l2_entries=16,
                max_l2_bytes=999999,
                l3_cache_dir=l3_tmp,
                min_archive_tokens=64,
                keep_tail_tokens=8,
                layer_group_size=1,
                rank_k=16,
                rank_v=16,
                sink_tokens=4,
                segment_tokens=128,
                pin_memory=False,
                min_reuse_hits=1,
            )
            cfg_w = SimpleNamespace(
                hf_config=hf_cfg,
                max_num_seqs=4,
                max_num_batched_tokens=512,
                kvcache_block_size=32,
                num_kvcache_blocks=16,
                eos=99999,
                max_model_len=512,
                enforce_eager=True,
                prefix_lora_max_slots=0,
                latent_dir_max_slots=1,
                chunked_prefill_size=64,
                kv_cache_dtype="fp8",
            )
            run_w = SimpleNamespace(config=cfg_w, kv_cache=kv_fp8, model=m, sampler=Sampler(), world_size=1, enforce_eager=True)
            eng_w = SimpleNamespace(model_runner=run_w, tokenizer=_FakeTokenizer(), l1_eviction_archiver=arch, latent_dir_registry=None)
            fast = CppFastDecodeEngine(eng_w)
            sp4 = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)

            root_a = [20 + (i % 90) for i in range(96)]
            out1 = fast.generate_fast([root_a + [150, 151, 152, 153]], sp4, use_tqdm=False)
            self.assertEqual(len(out1[0]["token_ids"]), 4)
            out2 = fast.generate_fast([root_a + [160, 161, 162, 163]], sp4, use_tqdm=False)
            self.assertEqual(len(out2[0]["token_ids"]), 4)

            vics = fast.core.pop_and_pin_high_watermark_victims(0.0, 4)
            self.assertGreaterEqual(len(vics), 1)
            fast._archive_eviction_victims(vics)
            for v in vics:
                fast.core.unpin_archived_blocks(list(v["block_ids"]))
            self.assertEqual(len(arch._l2_store), 1)
            one_entry = next(iter(arch._l2_store.values()))
            one_bytes = sum(int(sg.total_pinned_bytes) for sg in one_entry.l2_segments)
            arch.max_l2_bytes = int(one_bytes * 1.4)

            # Archive root_b -> forces root_a to spill from L2 DRAM into L3 NVMe SSD!
            root_b = [110 + (i % 90) for i in range(96)]
            _ = fast.generate_fast([root_b + [170, 171, 172, 173]], sp4, use_tqdm=False)
            vics_b = fast.core.pop_and_pin_high_watermark_victims(0.0, 4)
            fast._archive_eviction_victims(vics_b)
            for v in vics_b:
                fast.core.unpin_archived_blocks(list(v["block_ids"]))
            self.assertEqual(len(arch._l2_store), 1)
            self.assertEqual(arch.stats["l3_spills"], 1)
            self.assertEqual(len(arch._l3_index), 1)

            # Flush L1 with short cold prompts, then async prefetch & query spilled root_a from L3 -> L2 -> L0!
            for k_i in range(6):
                _ = fast.generate_fast([[210 + ((k_i * 7 + i) % 40) for i in range(50)]], sp4, use_tqdm=False)
            n_pf = arch.prefetch_batch_for_prompts([root_a + [190, 191]])
            self.assertEqual(n_pf, 1)
            out_a3 = fast.generate_fast([root_a + [190, 191, 192, 193]], sp4, use_tqdm=False)
            self.assertEqual(len(out_a3[0]["token_ids"]), 4)
            self.assertEqual(arch.stats["l3_reloads"], 1)
            self.assertGreaterEqual(arch.stats["l2_to_l0_wakeups"], 1)


if __name__ == "__main__":
    unittest.main()
