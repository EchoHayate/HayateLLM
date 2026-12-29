from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
import torch
try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore[assignment]

from tinyvllm.engine.flash_attn_split_policy import (
    FlashAttentionSplitInputs,
    flash_attn_263_decode_num_splits,
)
from tinyvllm.sampling_params import SamplingParams
from tinyvllm.utils.context import reset_context, set_context

_CPP_EXT_CACHE = None


def load_hayate_cpp_scheduler_ext(*, verbose: bool = False):
    """Compile and load the C++17 HayateFastSchedulerCore extension once per process (zero Ninja requirement!)."""
    global _CPP_EXT_CACHE
    if _CPP_EXT_CACHE is not None:
        return _CPP_EXT_CACHE

    import hashlib
    import importlib.util
    import platform
    import shutil
    import subprocess
    import sysconfig
    from torch.utils import cpp_extension

    src_path = Path(__file__).resolve().parent.parent / "csrc" / "hayate_fast_scheduler.cpp"
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing C++ scheduler source: {src_path}")

    src_hash = hashlib.sha256(src_path.read_bytes()).hexdigest()[:16]
    uid = os.getuid() if hasattr(os, "getuid") else 0
    py_tag = f"py{sysconfig.get_python_version().replace('.', '')}"
    build_dir = Path(f"/tmp/hayate_cpp_sched_u{uid}_{py_tag}_{src_hash}")
    build_dir.mkdir(parents=True, exist_ok=True)

    ext_name = "hayate_fast_scheduler_ext"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    so_path = build_dir / f"{ext_name}{ext_suffix}"

    if not so_path.is_file():
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not cxx:
            raise RuntimeError("No C++17 compiler (g++/clang++/c++) found in PATH")

        inc_dirs = list(cpp_extension.include_paths())
        py_inc = sysconfig.get_paths().get("include")
        if py_inc and py_inc not in inc_dirs:
            inc_dirs.append(py_inc)

        cmd = [
            cxx,
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
        ]
        if platform.system() == "Darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        for inc in inc_dirs:
            cmd.append(f"-I{inc}")
        cmd.append(str(src_path))

        tmp_so = build_dir / f".tmp_{os.getpid()}_{ext_name}{ext_suffix}"
        cmd.extend(["-o", str(tmp_so)])
        if verbose:
            print("Compiling C++17 scheduler:", " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile C++17 scheduler (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}"
            )
        os.replace(tmp_so, so_path)

    spec = importlib.util.spec_from_file_location(ext_name, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _CPP_EXT_CACHE = mod
    return _CPP_EXT_CACHE


def _build_graph_bs_buckets(max_bs: int) -> list[int]:
    buckets = [b for b in (1, 2, 4, 8, 16, 32, 48, 64) if b <= max_bs]
    for b in range(96, min(max_bs, 256) + 1, 32):
        buckets.append(b)
    for b in range(320, max_bs + 1, 64):
        buckets.append(b)
    if not buckets or buckets[-1] != max_bs:
        buckets.append(max_bs)
    return sorted(set(buckets))


class CppFastDecodeEngine:
    """Native C++17 Paged Scheduler + Fused Pinned Arena + Multi-Seq CUDA Graph Overlap Runner."""

    def __init__(self, llm_engine):
        self.engine = llm_engine
        self.runner = llm_engine.model_runner
        self.config = self.runner.config
        self.block_size = int(self.config.kvcache_block_size)
        self.max_bs = min(int(self.config.max_num_seqs), 512)
        self.max_batched_tokens = max(
            int(self.config.max_num_batched_tokens),
            int(self.config.max_model_len),
        )
        self.max_blocks_per_seq = (int(self.config.max_model_len) + self.block_size - 1) // self.block_size + 2
        self.num_kv_blocks = int(self.config.num_kvcache_blocks)
        self.eos = int(self.config.eos)

        ext = load_hayate_cpp_scheduler_ext()
        self.core = ext.HayateFastSchedulerCore(
            self.max_bs,
            self.max_batched_tokens,
            self.num_kv_blocks,
            self.block_size,
            self.eos,
            self.max_blocks_per_seq,
        )

        self.device = (
            self.runner.kv_cache.device
            if hasattr(self.runner, "kv_cache") and isinstance(self.runner.kv_cache, torch.Tensor)
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.is_cuda = self.device.type == "cuda"
        self.world_size = int(self.runner.world_size)
        pin = self.is_cuda

        i32_arena_len = 2 * self.max_bs + self.max_bs * self.max_blocks_per_seq
        self.pinned_i64 = [
            torch.zeros((7, self.max_bs), dtype=torch.int64, pin_memory=pin),
            torch.zeros((7, self.max_bs), dtype=torch.int64, pin_memory=pin),
        ]
        self.pinned_i32 = [
            torch.zeros((i32_arena_len,), dtype=torch.int32, pin_memory=pin),
            torch.zeros((i32_arena_len,), dtype=torch.int32, pin_memory=pin),
        ]
        self.pinned_f32 = [
            torch.zeros((3, self.max_bs), dtype=torch.float32, pin_memory=pin),
            torch.zeros((3, self.max_bs), dtype=torch.float32, pin_memory=pin),
        ]
        self.pinned_f32[0][1].fill_(1.0)
        self.pinned_f32[1][1].fill_(1.0)
        self.pinned_temps = self.pinned_f32[0][0]
        self.pinned_sampled = torch.zeros((self.max_bs,), dtype=torch.int64, pin_memory=pin)
        self.pinned_spec_sampled = torch.zeros((max(128, self.max_bs * 17),), dtype=torch.int64, pin_memory=pin)
        self._active_fsm_map: dict[int, list] = {}
        self._stage1_chunk_acc: dict[int, list] = {}
        chunk_sz = int(getattr(self.config, "chunked_prefill_size", 0) or 0)
        if chunk_sz > 0:
            self.core.set_chunked_prefill_size(chunk_sz)

        self.pref_i64 = torch.zeros((2, self.max_batched_tokens), dtype=torch.int64, pin_memory=pin)
        self.pref_cu_i32 = torch.zeros((2, self.max_bs + 1), dtype=torch.int32, pin_memory=pin)
        self.pref_slot_i32 = torch.zeros((self.max_batched_tokens,), dtype=torch.int32, pin_memory=pin)
        self.pref_bt_i32 = torch.zeros((self.max_bs, self.max_blocks_per_seq), dtype=torch.int32, pin_memory=pin)

        self.gpu_i64 = torch.zeros((7, self.max_bs), dtype=torch.int64, device=self.device)
        self.gpu_i32 = torch.zeros((i32_arena_len,), dtype=torch.int32, device=self.device)
        self.gpu_f32 = torch.zeros((3, self.max_bs), dtype=torch.float32, device=self.device)
        self.gpu_f32[1].fill_(1.0)
        self.gpu_gumbel_buf = torch.empty((self.max_bs, 512), dtype=torch.float32, device=self.device)
        self.gpu_next_tokens = torch.zeros((self.max_bs,), dtype=torch.int64, device=self.device)
        self.gpu_temps = self.gpu_f32[0]

        self.graph_bs_list = _build_graph_bs_buckets(self.max_bs)
        self.core.bind_persistent_arenas(
            self.pinned_i64[0],
            self.pinned_i64[1],
            self.pinned_i32[0],
            self.pinned_i32[1],
            self.pinned_temps,
            self.pinned_sampled,
            self.graph_bs_list,
        )
        self.core.bind_sampling_arenas(self.pinned_f32[0], self.pinned_f32[1])
        self.fast_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.fast_graphs_no_lat: dict[int, torch.cuda.CUDAGraph] = {}
        self.fast_sample_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.fast_backbone_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.fast_num_splits: dict[int, int] = {}
        self.done_event = torch.cuda.Event() if self.is_cuda else None
        self.use_lora = int(getattr(self.config, "prefix_lora_max_slots", 0)) > 0
        self.use_latent_dir = int(getattr(self.config, "latent_dir_max_slots", 0)) > 0

        if self.world_size > 1:
            self._init_tp_shared_arena(i32_arena_len)
        elif self.is_cuda and not self.runner.enforce_eager:
            self.capture_fused_decode_graphs()

    def _init_tp_shared_arena(self, i32_arena_len: int) -> None:
        from multiprocessing.shared_memory import SharedMemory
        import uuid

        def _aligned(nbytes: int) -> int:
            return (nbytes + 63) & ~63

        total_bytes = (
            _aligned(7 * self.max_bs * 8)
            + _aligned(i32_arena_len * 4)
            + _aligned(2 * self.max_batched_tokens * 8)
            + _aligned(2 * (self.max_bs + 1) * 4)
            + _aligned(self.max_batched_tokens * 4)
            + _aligned(self.max_bs * self.max_blocks_per_seq * 4)
            + 256
        )
        shm_name = f"hayate_tp_fast_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        self.runner._cpp_tp_shm = SharedMemory(name=shm_name, create=True, size=total_bytes)
        self.runner.call(
            "init_cpp_fast_tp_worker",
            shm_name,
            self.max_bs,
            self.max_blocks_per_seq,
            self.max_batched_tokens,
            self.graph_bs_list,
        )

    def _compute_fixed_splits(self, bs: int) -> int:
        if not self.is_cuda:
            return 0
        hf_cfg = self.config.hf_config
        m_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        props = torch.cuda.get_device_properties(self.device)
        inputs = FlashAttentionSplitInputs(
            batch_size=int(bs),
            num_query_heads=int(m_cfg.num_attention_heads // self.runner.world_size),
            num_kv_heads=int(m_cfg.num_key_value_heads // self.runner.world_size),
            head_dim=int(m_cfg.head_dim),
            page_block_size=self.block_size,
            page_table_width=self.max_blocks_per_seq,
            max_seqlen_q=1,
            multi_processor_count=int(props.multi_processor_count),
        )
        return int(flash_attn_263_decode_num_splits(inputs))

    @torch.inference_mode()
    def capture_fused_decode_graphs(self) -> None:
        if not self.is_cuda or self.runner.enforce_eager:
            return
        if self.world_size > 1:
            self.runner.call("recapture_cpp_fast_tp_graphs")
            return
        self.fast_graphs.clear()
        self.fast_graphs_no_lat.clear()
        self.fast_sample_graphs.clear()
        self.fast_backbone_graphs.clear()
        self.fast_num_splits.clear()
        if getattr(self.runner, "graphs", None):
            pool = getattr(self.runner, "graph_pool", None)
        else:
            self.runner.graph_pool = None
            pool = None

        hf_cfg = self.config.hf_config
        m_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        dtype = getattr(hf_cfg, "torch_dtype", torch.bfloat16) or torch.bfloat16
        self.gpu_hidden_out = torch.zeros((self.max_bs, int(m_cfg.hidden_size)), dtype=dtype, device=self.device)

        # Initialize safe dummy state: slot_mapping = -1 so store_kvcache performs 0 writes!
        self.gpu_i64.zero_()
        self.gpu_i64[5].fill_(2147483647)
        self.gpu_i64[6].fill_(-1)
        self.gpu_f32[0].fill_(0.8)
        self.gpu_f32[1].fill_(0.9)
        self.gpu_f32[2].fill_(0.0)
        self.gpu_i32.zero_()
        self.gpu_i32[: self.max_bs].fill_(-1)

        bt_all = self.gpu_i32[2 * self.max_bs :].view(self.max_bs, self.max_blocks_per_seq)

        for bs in reversed(self.graph_bs_list):
            n_splits = self._compute_fixed_splits(bs)
            self.fast_num_splits[bs] = n_splits

            in_ids = self.gpu_i64[0, :bs]
            pos = self.gpu_i64[1, :bs]
            lat_sl = self.gpu_i64[2, :bs] if self.use_latent_dir else None
            lora_sl = self.gpu_i64[3, :bs] if self.use_lora else None
            par_sl = self.gpu_i64[4, :bs] if self.use_lora else None
            max_p = self.gpu_i64[5, :bs] if self.use_lora else None
            top_ks = self.gpu_i64[6, :bs]
            temps = self.gpu_f32[0, :bs]
            top_ps = self.gpu_f32[1, :bs]
            min_ps = self.gpu_f32[2, :bs]
            slot_m = self.gpu_i32[:bs]
            ctx_l = self.gpu_i32[self.max_bs : self.max_bs + bs]
            bt_bs = bt_all[:bs, :]

            set_context(
                False,
                slot_mapping=slot_m,
                context_lens=ctx_l,
                block_tables=bt_bs,
                flash_attn_num_splits=n_splits,
                lora_token_slot_ids=lora_sl,
                lora_parent_token_slot_ids=par_sl,
                lora_token_max_pos=max_p,
                latent_dir_slot_ids=lat_sl,
                latent_dir_has_active=self.use_latent_dir,
            )
            # 1) Warmup & Capture Greedy Argmax Graph
            h_warm = self.runner.model(in_ids, pos)
            self.gpu_hidden_out[:bs].copy_(h_warm)
            logits_warm = self.runner.model.compute_logits(self.gpu_hidden_out[:bs])
            torch.argmax(logits_warm, dim=-1, out=self.gpu_next_tokens[:bs])
            self.runner.sampler.forward_cudagraph_safe(
                logits_warm, temps, top_ps, min_ps, top_ks, self.gpu_gumbel_buf, self.gpu_next_tokens[:bs]
            )
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool):
                h_out = self.runner.model(in_ids, pos)
                self.gpu_hidden_out[:bs].copy_(h_out)
                logits_out = self.runner.model.compute_logits(self.gpu_hidden_out[:bs])
                torch.argmax(logits_out, dim=-1, out=self.gpu_next_tokens[:bs])
            if pool is None:
                pool = g.pool()
                if getattr(self.runner, "graph_pool", None) is None:
                    self.runner.graph_pool = pool
            self.fast_graphs[bs] = g

            # 2) Capture Fused Stochastic Sampling Graph (Temperature + Top-K + Top-P + Min-P sharing memory pool!)
            g_samp = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_samp, pool):
                h_out_s = self.runner.model(in_ids, pos)
                self.gpu_hidden_out[:bs].copy_(h_out_s)
                logits_out_s = self.runner.model.compute_logits(self.gpu_hidden_out[:bs])
                self.runner.sampler.forward_cudagraph_safe(
                    logits_out_s, temps, top_ps, min_ps, top_ks, self.gpu_gumbel_buf, self.gpu_next_tokens[:bs]
                )
            self.fast_sample_graphs[bs] = g_samp

            # 3) Capture Backbone-Only Graph (shares pool; used when Structured JSON FSM bitmask is active!)
            g_bb = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_bb, pool):
                h_out_b = self.runner.model(in_ids, pos)
                self.gpu_hidden_out[:bs].copy_(h_out_b)
            self.fast_backbone_graphs[bs] = g_bb

            # 4) Zero-VRAM-Overhead L1-Only Bypass Graph (`any_lat == False` -> 0 Triton weight-pool launches!)
            if self.use_latent_dir:
                set_context(
                    False,
                    slot_mapping=slot_m,
                    context_lens=ctx_l,
                    block_tables=bt_bs,
                    flash_attn_num_splits=n_splits,
                    lora_token_slot_ids=lora_sl,
                    lora_parent_token_slot_ids=par_sl,
                    lora_token_max_pos=max_p,
                    latent_dir_slot_ids=None,
                    latent_dir_has_active=False,
                )
                g_nolat = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_nolat, pool):
                    h_out_nl = self.runner.model(in_ids, pos)
                    self.gpu_hidden_out[:bs].copy_(h_out_nl)
                    logits_nl = self.runner.model.compute_logits(self.gpu_hidden_out[:bs])
                    torch.argmax(logits_nl, dim=-1, out=self.gpu_next_tokens[:bs])
                self.fast_graphs_no_lat[bs] = g_nolat

            torch.cuda.synchronize(self.device)
            reset_context()

    def sync_registry_from_engine(self) -> None:
        lat_reg = getattr(self.engine, "latent_dir_registry", None)
        if lat_reg is not None:
            entries = getattr(lat_reg, "_entries", {})
            for s_id, ent in entries.items():
                self.core.register_latent_prefix(
                    int(s_id),
                    [int(t) for t in ent.long_prefix_ids],
                    [int(t) for t in ent.short_prefix_ids],
                )

    def _archive_eviction_victims(self, victims) -> None:
        archiver = getattr(self.engine, "l1_eviction_archiver", None)
        if archiver is None or not victims:
            return
        hf_cfg = self.config.hf_config
        m_cfg = getattr(hf_cfg, "text_config", hf_cfg)
        n_q = int(m_cfg.num_attention_heads // self.runner.world_size)
        rope_theta = float(
            getattr(m_cfg, "rope_theta", None)
            or (getattr(m_cfg, "rope_scaling", None) or {}).get("rope_theta", 1000000.0)
        )
        for vic in victims:
            if self.world_size > 1:
                if archiver.adaptive_svd_gate or archiver.enable_kl_circuit_breaker:
                    ent = archiver.archive_victim_from_kv_cache(
                        key=str(vic["key"]),
                        prefix_tokens=list(vic["prefix_tokens"]),
                        block_ids=list(vic["block_ids"]),
                        num_tokens=int(vic["num_tokens"]),
                        kv_cache=self.runner.kv_cache,
                        model=self.runner.model,
                        num_q_heads=n_q,
                        rope_theta=rope_theta,
                    )
                    if ent is not None:
                        self.runner.call(
                            "tp_parallel_archive_victim",
                            str(vic["key"]),
                            [int(t) for t in vic["prefix_tokens"]],
                            [int(b) for b in vic["block_ids"]],
                            int(vic["num_tokens"]),
                            int(n_q),
                            float(rope_theta),
                            int(ent.segment_tokens_used),
                            True,
                        )
                else:
                    self.runner.call(
                        "tp_parallel_archive_victim",
                        str(vic["key"]),
                        [int(t) for t in vic["prefix_tokens"]],
                        [int(b) for b in vic["block_ids"]],
                        int(vic["num_tokens"]),
                        int(n_q),
                        float(rope_theta),
                        int(archiver.segment_tokens),
                        False,
                    )
            else:
                archiver.archive_victim_from_kv_cache(
                    key=str(vic["key"]),
                    prefix_tokens=list(vic["prefix_tokens"]),
                    block_ids=list(vic["block_ids"]),
                    num_tokens=int(vic["num_tokens"]),
                    kv_cache=self.runner.kv_cache,
                    model=self.runner.model,
                    num_q_heads=n_q,
                    rope_theta=rope_theta,
                )

    def _reap_and_trigger_background_archives(self, *, force_flush_if_tight: bool = False) -> None:
        archiver = getattr(self.engine, "l1_eviction_archiver", None)
        if archiver is None or not getattr(archiver, "async_background", False):
            return
        if self.world_size > 1:
            # In TP mode, flush worker background archives cleanly when tight; use parallel deterministic archival
            for blks in archiver.drain_completed_unpins():
                if self.runner is not None:
                    self.runner.call("tp_flush_bg_archives")
                self.core.unpin_archived_blocks(blks)
            if force_flush_if_tight and self.core.num_waiting() > 0 and not self.core.should_schedule_prefill():
                unpins = archiver.flush_background_archives()
                self.runner.call("tp_flush_bg_archives")
                for blks in unpins:
                    self.core.unpin_archived_blocks(blks)
        else:
            for blks in archiver.drain_completed_unpins():
                self.core.unpin_archived_blocks(blks)
            if force_flush_if_tight and self.core.num_waiting() > 0 and not self.core.should_schedule_prefill():
                for blks in archiver.flush_background_archives():
                    self.core.unpin_archived_blocks(blks)
        bg_victims = self.core.pop_and_pin_high_watermark_victims(archiver.high_watermark_ratio, 1)
        if bg_victims:
            hf_cfg = self.config.hf_config
            m_cfg = getattr(hf_cfg, "text_config", hf_cfg)
            n_q = int(m_cfg.num_attention_heads // self.runner.world_size)
            rope_theta = float(
                getattr(m_cfg, "rope_theta", None)
                or (getattr(m_cfg, "rope_scaling", None) or {}).get("rope_theta", 1000000.0)
            )
            for vic in bg_victims:
                if self.world_size > 1:
                    if archiver.adaptive_svd_gate or archiver.enable_kl_circuit_breaker:
                        # Gatekeeper-enabled TP path: deterministic Rank-0 gate decision + parallel worker archive
                        self._archive_eviction_victims([vic])
                        self.core.unpin_archived_blocks([int(b) for b in vic["block_ids"]])
                    else:
                        self.runner.call(
                            "tp_submit_async_bg_victim",
                            str(vic["key"]),
                            [int(t) for t in vic["prefix_tokens"]],
                            [int(b) for b in vic["block_ids"]],
                            int(vic["num_tokens"]),
                            int(n_q),
                            float(rope_theta),
                            int(archiver.segment_tokens),
                        )
                else:
                    archiver.submit_async_background_victim(
                        key=str(vic["key"]),
                        prefix_tokens=list(vic["prefix_tokens"]),
                        block_ids=list(vic["block_ids"]),
                        num_tokens=int(vic["num_tokens"]),
                        kv_cache=self.runner.kv_cache,
                        model=self.runner.model,
                        num_q_heads=n_q,
                        rope_theta=rope_theta,
                    )

    def _apply_structured_fsm_masks(self, logits: torch.Tensor, seq_ids: list[int]) -> None:
        if not self._active_fsm_map or not seq_ids:
            return
        from tinyvllm.layers.structured_output import apply_packed_vocab_bitmask

        bsz = int(logits.shape[0])
        by_fsm: dict[int, tuple[object, list[int]]] = {}
        for i in range(min(bsz, len(seq_ids))):
            ent = self._active_fsm_map.get(int(seq_ids[i]))
            if ent is not None and ent[1] >= 0:
                fid = id(ent[0])
                if fid not in by_fsm:
                    by_fsm[fid] = (ent[0], [-1] * bsz)
                by_fsm[fid][1][i] = int(ent[1])
        for fsm_obj, st_list in by_fsm.values():
            st_gpu = torch.tensor(st_list, dtype=torch.int32, device=logits.device)
            apply_packed_vocab_bitmask(logits, fsm_obj.get_gpu_table(logits.device), st_gpu)

    def _advance_structured_fsm_states(self, seq_ids: list[int], sampled_cpu: torch.Tensor) -> None:
        if not self._active_fsm_map or not seq_ids:
            return
        for i, sid_raw in enumerate(seq_ids):
            sid = int(sid_raw)
            ent = self._active_fsm_map.get(sid)
            if ent is not None:
                ent[1] = ent[0].advance_token(ent[1], int(sampled_cpu[i].item()))

    def _sample_prefill_logits(self, logits: torch.Tensor, meta: dict) -> torch.Tensor:
        if self._active_fsm_map:
            self._apply_structured_fsm_masks(logits, list(meta.get("seq_ids", ())))
        if bool(meta["all_greedy"]):
            return torch.argmax(logits, dim=-1)
        bsz = int(logits.shape[0])
        temps = torch.tensor(meta["temperatures"], dtype=torch.float32, device=self.device)
        if not bool(meta.get("needs_special_sampler", False)):
            top_ps = torch.tensor(meta["top_ps"], dtype=torch.float32, device=self.device)
            min_ps = torch.tensor(meta["min_ps"], dtype=torch.float32, device=self.device)
            top_ks = torch.tensor(meta["top_ks"], dtype=torch.int64, device=self.device)
            out_toks = torch.empty((bsz,), dtype=torch.int64, device=self.device)
            if self.gpu_gumbel_buf.shape[0] < bsz:
                self.gpu_gumbel_buf = torch.empty((max(bsz, self.max_bs), 512), dtype=torch.float32, device=self.device)
            return self.runner.sampler.forward_cudagraph_safe(
                logits, temps, top_ps, min_ps, top_ks, self.gpu_gumbel_buf, out_toks
            )
        seeds_raw = meta.get("seeds", [-1] * bsz)
        seeds = [int(s) if int(s) >= 0 else None for s in seeds_raw]
        return self.runner.sampler(
            logits,
            temps,
            top_ps=[float(x) for x in meta["top_ps"]],
            top_ks=[int(x) for x in meta["top_ks"]],
            min_ps=[float(x) for x in meta["min_ps"]],
            repetition_penalties=[float(x) for x in meta.get("rep_penalties", [1.0] * bsz)],
            token_histories=meta.get("token_histories"),
            seeds=seeds,
        )

    @torch.inference_mode()
    def _execute_prefill_step(self) -> int:
        archiver = getattr(self.engine, "l1_eviction_archiver", None)
        if archiver is not None:
            self._reap_and_trigger_background_archives(force_flush_if_tight=True)
            victims = self.core.peek_eviction_victims_before_prefill()
            if victims:
                self._archive_eviction_victims(victims)

        meta = self.core.schedule_prefill_and_pack(
            self.pref_i64,
            self.pref_cu_i32,
            self.pref_slot_i32,
            self.pref_bt_i32,
        )
        bsz = int(meta["bsz"])
        if bsz == 0:
            return 0

        total_q = int(meta["total_q"])
        max_sq = int(meta["max_seqlen_q"])
        max_sk = int(meta["max_seqlen_k"])
        max_blks = int(meta["max_blocks_used"])
        has_pref_cache = bool(meta["has_prefix_cache"])
        any_lat = bool(meta["any_lat_slot"])
        any_lora = bool(meta["any_lora_slot"])
        any_final = bool(meta.get("any_final", True))
        final_mask = [bool(x) for x in meta.get("final_mask", [True] * bsz)]
        seq_ids_batch = [int(x) for x in meta.get("seq_ids", ())]
        lat_seq_slots = tuple(int(s) for s in meta["latent_seq_slots"]) if any_lat else ()

        if self.world_size > 1:
            self.runner._cpp_tp_shm_pref_i64[:, :total_q].copy_(self.pref_i64[:, :total_q])
            self.runner._cpp_tp_shm_pref_cu[:, : bsz + 1].copy_(self.pref_cu_i32[:, : bsz + 1])
            self.runner._cpp_tp_shm_pref_slot[:total_q].copy_(self.pref_slot_i32[:total_q])
            if has_pref_cache:
                self.runner._cpp_tp_shm_pref_bt[:bsz, :max_blks].copy_(self.pref_bt_i32[:bsz, :max_blks])
            lora_meta = (
                (meta["lora_tok_slots"], meta["parent_tok_slots"], meta["lora_tok_max_pos"]) if any_lora else None
            )
            logits = self.runner.call(
                "run_cpp_fast_tp_prefill",
                bsz,
                total_q,
                max_sq,
                max_sk,
                max_blks,
                has_pref_cache,
                any_lat,
                lat_seq_slots,
                lora_meta,
                not any_final,
            )
            if not any_final:
                self.core.commit_incomplete_prefill_chunks()
                return total_q
            next_toks = self._sample_prefill_logits(logits, meta)
        else:
            pref_i64_gpu = self.pref_i64[:, :total_q].to(device=self.device, non_blocking=True)
            cu_gpu = self.pref_cu_i32[:, : bsz + 1].to(device=self.device, non_blocking=True)
            slot_gpu = self.pref_slot_i32[:total_q].to(device=self.device, non_blocking=True)
            bt_gpu = (
                self.pref_bt_i32[:bsz, :max_blks].contiguous().to(device=self.device, non_blocking=True)
                if has_pref_cache
                else None
            )

            lora_tok_t = None
            par_tok_t = None
            max_pos_t = None
            if any_lora:
                lora_tok_t = torch.tensor(meta["lora_tok_slots"], dtype=torch.int64, device=self.device)
                par_tok_t = torch.tensor(meta["parent_tok_slots"], dtype=torch.int64, device=self.device)
                max_pos_t = torch.tensor(meta["lora_tok_max_pos"], dtype=torch.int64, device=self.device)

            set_context(
                True,
                cu_seqlens_q=cu_gpu[0],
                cu_seqlens_k=cu_gpu[1],
                max_seqlen_q=max_sq,
                max_seqlen_k=max_sk,
                slot_mapping=slot_gpu,
                block_tables=bt_gpu,
                lora_token_slot_ids=lora_tok_t,
                lora_parent_token_slot_ids=par_tok_t,
                lora_token_max_pos=max_pos_t,
                latent_dir_seq_slots=lat_seq_slots,
                latent_dir_has_active=any_lat,
            )
            hidden = self.runner.model(pref_i64_gpu[0], pref_i64_gpu[1])
            if (
                archiver is not None
                and getattr(archiver, "enable_online_stage1_gate", False)
                and hasattr(self.runner.model, "lm_head")
                and getattr(self.runner.model.lm_head, "weight", None) is not None
            ):
                self._collect_chunked_stage1_surprisal(
                    archiver=archiver,
                    hidden=hidden,
                    pref_toks_gpu=pref_i64_gpu[0],
                    seq_ids_batch=seq_ids_batch,
                    final_mask=final_mask,
                    lat_seq_slots=lat_seq_slots,
                )
            if not any_final:
                reset_context()
                self.core.commit_incomplete_prefill_chunks()
                return total_q
            logits = self.runner.model.compute_logits(hidden)
            next_toks = self._sample_prefill_logits(logits, meta)
            reset_context()

        self.pinned_sampled[:bsz].copy_(next_toks, non_blocking=True)
        if self.is_cuda:
            self.done_event.record()
            self.done_event.synchronize()
        if self._active_fsm_map and seq_ids_batch:
            fin_sids = [sid for sid, is_f in zip(seq_ids_batch, final_mask) if is_f]
            if fin_sids:
                fin_toks = torch.tensor(
                    [int(self.pinned_sampled[i].item()) for i, is_f in enumerate(final_mask) if is_f],
                    dtype=torch.int64,
                )
                self._advance_structured_fsm_states(fin_sids, fin_toks)
        self.core.commit_prefill_tokens(self.pinned_sampled)
        return total_q

    @torch.no_grad()
    def _collect_chunked_stage1_surprisal(
        self,
        *,
        archiver,
        hidden: torch.Tensor,
        pref_toks_gpu: torch.Tensor,
        seq_ids_batch: list[int],
        final_mask: list[bool],
        lat_seq_slots: tuple[int, ...],
    ) -> None:
        from tinyvllm.lora.compressibility_gatekeeper import compute_chunked_lm_head_surprisal_nats

        lm_head = self.runner.model.lm_head
        w = lm_head.weight
        b = getattr(lm_head, "bias", None)
        for bi, sid in enumerate(seq_ids_batch):
            if lat_seq_slots and int(lat_seq_slots[bi]) > 0:
                continue
            q_s = int(self.pref_cu_i32[0, bi].item())
            q_e = int(self.pref_cu_i32[0, bi + 1].item())
            k_e = int(self.pref_cu_i32[1, bi + 1].item())
            is_f = final_mask[bi]
            # Fast-skip short single-step prompts below min_archive_tokens (0.00 ms overhead!)
            if is_f and (sid not in self._stage1_chunk_acc) and k_e < archiver.min_archive_tokens:
                continue
            if q_e <= q_s:
                continue
            acc = self._stage1_chunk_acc.get(sid)
            prev_h = acc[2] if acc is not None else None
            # Only stitch when no skipped APC gap exists at start of first chunk
            if acc is None and q_e != k_e:
                # APC partial cache hit: evaluate surprisal on the uncached suffix chunk
                prev_h = None
            surp = compute_chunked_lm_head_surprisal_nats(
                hidden[q_s:q_e],
                w,
                pref_toks_gpu[q_s:q_e],
                lm_head_bias=b,
                prev_last_hidden=prev_h,
                chunk_size=512,
            )
            chunk_toks = [int(t) for t in self.pref_i64[0, q_s:q_e].tolist()]
            if is_f and acc is None:
                if k_e >= archiver.min_archive_tokens and q_e == k_e:
                    archiver.record_online_prefill_surprisal(
                        chunk_toks, surp, block_size=self.block_size
                    )
            else:
                if acc is None:
                    acc = [[], [], None]
                    self._stage1_chunk_acc[sid] = acc
                acc[0].extend(chunk_toks)
                if surp.numel() > 0:
                    acc[1].append(surp.detach().cpu())
                acc[2] = hidden[q_e - 1 : q_e].detach().clone()
                if is_f:
                    self._stage1_chunk_acc.pop(sid, None)
                    if len(acc[0]) >= archiver.min_archive_tokens and acc[1]:
                        full_surp = torch.cat(acc[1], dim=0)
                        archiver.record_online_prefill_surprisal(
                            acc[0], full_surp, block_size=self.block_size
                        )

    @torch.inference_mode()
    def _try_execute_speculative_step(self) -> int:
        if self.world_size > 1 or self._active_fsm_map or not self.core.can_try_speculative_step():
            return 0
        smeta = self.core.pack_speculative_verify_step(
            self.pref_i64,
            self.pref_cu_i32,
            self.pref_slot_i32,
            self.pref_bt_i32,
        )
        if not bool(smeta.get("has_draft", False)):
            return 0

        bsz = int(smeta["bsz"])
        total_q = int(smeta["total_q"])
        max_sq = int(smeta["max_seqlen_q"])
        max_sk = int(smeta["max_seqlen_k"])
        max_blks = int(smeta["max_blocks_used"])
        any_lat = bool(smeta["any_lat_slot"])
        lat_seq_slots = tuple(int(s) for s in smeta["latent_seq_slots"]) if any_lat else ()

        pref_i64_gpu = self.pref_i64[:, :total_q].to(device=self.device, non_blocking=True)
        cu_gpu = self.pref_cu_i32[:, : bsz + 1].to(device=self.device, non_blocking=True)
        slot_gpu = self.pref_slot_i32[:total_q].to(device=self.device, non_blocking=True)
        bt_gpu = self.pref_bt_i32[:bsz, :max_blks].contiguous().to(device=self.device, non_blocking=True)
        logits_idx = torch.arange(total_q, dtype=torch.int64, device=self.device)

        set_context(
            True,
            cu_seqlens_q=cu_gpu[0],
            cu_seqlens_k=cu_gpu[1],
            max_seqlen_q=max_sq,
            max_seqlen_k=max_sk,
            slot_mapping=slot_gpu,
            block_tables=bt_gpu,
            logits_indices=logits_idx,
            latent_dir_seq_slots=lat_seq_slots,
            latent_dir_has_active=any_lat,
        )
        hidden = self.runner.model(pref_i64_gpu[0], pref_i64_gpu[1])
        logits = self.runner.model.compute_logits(hidden)
        next_toks = torch.argmax(logits, dim=-1)
        reset_context()

        if self.pinned_spec_sampled.numel() < total_q:
            self.pinned_spec_sampled = torch.zeros((total_q + 64,), dtype=torch.int64, pin_memory=self.is_cuda)
        self.pinned_spec_sampled[:total_q].copy_(next_toks, non_blocking=True)
        if self.is_cuda:
            self.done_event.record()
            self.done_event.synchronize()
        emitted, _acc, _prop = self.core.commit_speculative_tokens(self.pinned_spec_sampled)
        return int(emitted)

    @torch.inference_mode()
    def _sample_decode_logits_on_rank0(
        self,
        logits: torch.Tensor,
        cur: int,
        active_bs: int,
        all_greedy: bool,
    ) -> None:
        if all_greedy:
            torch.argmax(logits, dim=-1, out=self.gpu_next_tokens[:active_bs])
            return
        if not self.core.batch_needs_special_sampler():
            self.gpu_f32.copy_(self.pinned_f32[cur], non_blocking=True)
            self.gpu_i64[6, :active_bs].copy_(self.pinned_i64[cur][6, :active_bs], non_blocking=True)
            self.runner.sampler.forward_cudagraph_safe(
                logits,
                self.gpu_f32[0, :active_bs],
                self.gpu_f32[1, :active_bs],
                self.gpu_f32[2, :active_bs],
                self.gpu_i64[6, :active_bs],
                self.gpu_gumbel_buf,
                self.gpu_next_tokens[:active_bs],
            )
            return
        smeta = self.core.get_active_decode_special_sampling_meta()
        temps = torch.tensor(smeta["temperatures"], dtype=torch.float32, device=self.device)
        seeds = [int(s) if int(s) >= 0 else None for s in smeta["seeds"]]
        sampled = self.runner.sampler(
            logits,
            temps,
            top_ps=[float(x) for x in smeta["top_ps"]],
            top_ks=[int(x) for x in smeta["top_ks"]],
            min_ps=[float(x) for x in smeta["min_ps"]],
            repetition_penalties=[float(x) for x in smeta["rep_penalties"]],
            token_histories=smeta["token_histories"],
            seeds=seeds,
        )
        self.gpu_next_tokens[:active_bs].copy_(sampled)

    @torch.inference_mode()
    def _run_decode_eager_fallback(self, cur: int, active_bs: int, graph_bs: int, all_greedy: bool, any_lat: bool) -> None:
        in_ids = self.gpu_i64[0, :active_bs]
        pos = self.gpu_i64[1, :active_bs]
        lat_sl = self.gpu_i64[2, :active_bs] if self.use_latent_dir else None
        lora_sl = self.gpu_i64[3, :active_bs] if self.use_lora else None
        par_sl = self.gpu_i64[4, :active_bs] if self.use_lora else None
        max_p = self.gpu_i64[5, :active_bs] if self.use_lora else None
        slot_m = self.gpu_i32[:active_bs]
        ctx_l = self.gpu_i32[self.max_bs : self.max_bs + active_bs]
        bt_all = self.gpu_i32[2 * self.max_bs :].view(self.max_bs, self.max_blocks_per_seq)

        set_context(
            False,
            slot_mapping=slot_m,
            context_lens=ctx_l,
            block_tables=bt_all[:active_bs, :],
            flash_attn_num_splits=self._compute_fixed_splits(active_bs),
            lora_token_slot_ids=lora_sl,
            lora_parent_token_slot_ids=par_sl,
            lora_token_max_pos=max_p,
            latent_dir_slot_ids=lat_sl,
            latent_dir_has_active=any_lat,
        )
        hidden = self.runner.model(in_ids, pos)
        logits = self.runner.model.compute_logits(hidden)
        if self._active_fsm_map:
            self._apply_structured_fsm_masks(logits, self.core.get_active_decode_seq_ids())
        self._sample_decode_logits_on_rank0(logits, cur, active_bs, all_greedy)
        reset_context()

    def _dispatch_decode_gpu_step(
        self,
        cur: int,
        active_bs: int,
        graph_bs: int,
        all_greedy: bool,
        any_lat: bool,
    ) -> None:
        i32_span = 2 * self.max_bs + graph_bs * self.max_blocks_per_seq
        if self.world_size > 1:
            self.runner._cpp_tp_shm_dec_i64.copy_(self.pinned_i64[cur])
            self.runner._cpp_tp_shm_dec_i32[:i32_span].copy_(self.pinned_i32[cur][:i32_span])
            logits = self.runner.call("run_cpp_fast_tp_decode", active_bs, graph_bs, any_lat)
            if self._active_fsm_map:
                self._apply_structured_fsm_masks(logits, self.core.get_active_decode_seq_ids())
            self._sample_decode_logits_on_rank0(logits, cur, active_bs, all_greedy)
            return

        self.gpu_i64.copy_(self.pinned_i64[cur], non_blocking=True)
        self.gpu_i32[:i32_span].copy_(self.pinned_i32[cur][:i32_span], non_blocking=True)
        if self._active_fsm_map:
            if graph_bs in self.fast_backbone_graphs:
                self.fast_backbone_graphs[graph_bs].replay()
                logits = self.runner.model.compute_logits(self.gpu_hidden_out[:active_bs])
                self._apply_structured_fsm_masks(logits, self.core.get_active_decode_seq_ids())
                self._sample_decode_logits_on_rank0(logits, cur, active_bs, all_greedy)
            else:
                self._run_decode_eager_fallback(cur, active_bs, graph_bs, all_greedy, any_lat)
            return
        if all_greedy and (not any_lat) and graph_bs in self.fast_graphs_no_lat:
            self.fast_graphs_no_lat[graph_bs].replay()
        elif all_greedy and graph_bs in self.fast_graphs:
            self.fast_graphs[graph_bs].replay()
        elif (not all_greedy) and (not self.core.batch_needs_special_sampler()) and graph_bs in self.fast_sample_graphs:
            self.gpu_f32.copy_(self.pinned_f32[cur], non_blocking=True)
            self.fast_sample_graphs[graph_bs].replay()
        else:
            self._run_decode_eager_fallback(cur, active_bs, graph_bs, all_greedy, any_lat)

    def _enqueue_single_sp_request(self, raw_p: str | list[int], sp: SamplingParams) -> int:
        archiver = getattr(self.engine, "l1_eviction_archiver", None)
        if isinstance(raw_p, dict) or hasattr(raw_p, "keys"):
            raw_p = raw_p["input_ids"]
        toks = self.engine.tokenizer.encode(raw_p) if isinstance(raw_p, str) else [int(t) for t in raw_p]
        lat_slot = int(getattr(sp, "latent_dir_slot_id", 0))
        lora_slot = int(getattr(sp, "lora_slot_id", 0))
        par_slot = int(getattr(sp, "lora_parent_slot_id", 0))
        max_pos = int(getattr(sp, "lora_max_pos", 2147483647))

        if archiver is not None and lat_slot == 0 and lora_slot == 0 and par_slot == 0:
            if self.world_size > 1:
                evicted_box = [0]
                bound_box = [False]
                expand_box = [False]

                def _on_evict(s_old: int) -> None:
                    evicted_box[0] = int(s_old)
                    self.core.unregister_latent_slot(int(s_old))

                def _on_bound(_s_new: int, _pref_toks: list[int]) -> None:
                    bound_box[0] = True

                def _on_expand() -> None:
                    expand_box[0] = True

                toks, promoted_slot = archiver.match_and_promote_if_needed(
                    toks,
                    model=self.runner.model,
                    has_live_l1_fn=self.core.has_live_l1_prefix,
                    on_slot_bound_fn=_on_bound,
                    on_slot_evicted_fn=_on_evict,
                    on_graph_expand_fn=_on_expand,
                )
                if promoted_slot > 0:
                    lat_slot = promoted_slot
                    if bound_box[0]:
                        matched_key = archiver._l0_lru_slots.get(int(promoted_slot), "")
                        d_pools = getattr(self.runner.model, "_paged_latent_dir_pools", [])
                        new_c_max = int(d_pools[0]._graph_captured_c_max) if d_pools else 1
                        self.runner.call(
                            "tp_sync_slot_wakeup",
                            str(matched_key),
                            int(promoted_slot),
                            int(evicted_box[0]),
                            int(new_c_max),
                        )
                        if expand_box[0]:
                            self.capture_fused_decode_graphs()
            else:
                toks, promoted_slot = archiver.match_and_promote_if_needed(
                    toks,
                    model=self.runner.model,
                    has_live_l1_fn=self.core.has_live_l1_prefix,
                    on_slot_evicted_fn=self.core.unregister_latent_slot,
                    on_graph_expand_fn=self.capture_fused_decode_graphs,
                )
                if promoted_slot > 0:
                    lat_slot = promoted_slot

        stop_ids = [int(x) for x in (getattr(sp, "stop_token_ids", None) or ())]
        seed_val = getattr(sp, "seed", None)
        seed_i64 = int(seed_val) if seed_val is not None and int(seed_val) >= 0 else -1
        spec_k = int(getattr(sp, "speculative_lookahead", 0))
        resp_fmt = getattr(sp, "response_format", None)
        if resp_fmt is not None:
            spec_k = 0

        seq_id = int(
            self.core.add_request(
                toks,
                float(sp.temperature),
                int(sp.max_tokens),
                bool(sp.ignore_eos),
                lora_slot,
                par_slot,
                max_pos,
                lat_slot,
                stop_ids,
                float(getattr(sp, "top_p", 1.0)),
                int(getattr(sp, "top_k", -1)),
                float(getattr(sp, "min_p", 0.0)),
                float(getattr(sp, "repetition_penalty", 1.0)),
                seed_i64,
                spec_k,
            )
        )
        if resp_fmt is not None:
            from tinyvllm.layers.structured_output import compile_response_format_fsm

            hf_cfg = self.config.hf_config
            m_cfg = getattr(hf_cfg, "text_config", hf_cfg)
            vocab_size = int(getattr(m_cfg, "vocab_size", 151936))
            fsm = compile_response_format_fsm(
                resp_fmt,
                self.engine.tokenizer,
                vocab_size,
                extra_eos_ids=[self.eos, *stop_ids],
            )
            if fsm is not None:
                self._active_fsm_map[seq_id] = [fsm, 0]
        return seq_id

    @torch.inference_mode()
    def generate_fast(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[dict]:
        if not prompts:
            return []
        if not isinstance(sampling_params, list):
            sp_list = [sampling_params] * len(prompts)
        else:
            sp_list = list(sampling_params)

        self.sync_registry_from_engine()
        archiver = getattr(self.engine, "l1_eviction_archiver", None)
        if archiver is not None:
            self.core.set_auto_archive_policy(
                True,
                archiver.min_archive_tokens,
                archiver.keep_tail_tokens,
                getattr(archiver, "min_reuse_hits", 1),
            )
            slot_cap = max(1, int(getattr(archiver, "max_l0_slots", getattr(archiver, "thin_max_l0_slots", len(prompts)))))
            if len(prompts) > slot_cap:
                if hasattr(archiver, "prefetch_batch_for_prompts"):
                    archiver.prefetch_batch_for_prompts(prompts[:slot_cap], tokenizer=self.engine.tokenizer)
                out_all: list[dict] = []
                for w0 in range(0, len(prompts), slot_cap):
                    nxt_w = w0 + slot_cap
                    if nxt_w < len(prompts) and hasattr(archiver, "prefetch_batch_for_prompts"):
                        archiver.prefetch_batch_for_prompts(prompts[nxt_w : nxt_w + slot_cap], tokenizer=self.engine.tokenizer)
                    out_all.extend(
                        self.generate_fast(
                            prompts[w0:nxt_w],
                            sp_list[w0:nxt_w],
                            use_tqdm=use_tqdm,
                        )
                    )
                return out_all
            if hasattr(archiver, "prefetch_batch_for_prompts"):
                archiver.prefetch_batch_for_prompts(prompts, tokenizer=self.engine.tokenizer)

        for raw_p, sp in zip(prompts, sp_list):
            self._enqueue_single_sp_request(raw_p, sp)

        pbar = (
            tqdm(total=len(prompts), desc="Generating (C++17)", dynamic_ncols=True)
            if (use_tqdm and tqdm is not None)
            else None
        )

        while not self.core.is_finished():
            if archiver is not None:
                self._reap_and_trigger_background_archives(force_flush_if_tight=True)
            if self.core.should_schedule_prefill():
                t0 = perf_counter()
                pref_toks = self._execute_prefill_step()
                if pbar is not None and pref_toks > 0:
                    dt = max(perf_counter() - t0, 1e-6)
                    pbar.set_postfix({"prefill": f"{int(pref_toks / dt)} tok/s"})
                continue

            if self.core.can_try_speculative_step() and not self._active_fsm_map:
                emitted_spec = self._try_execute_speculative_step()
                if emitted_spec > 0:
                    continue

            # Enter tight C++17 Double-Buffered Zero-Boxing Async Overlap Decode Loop!
            cur = 0
            active_bs, graph_bs, all_greedy, any_lat = self.core.pack_decode_step_bound(cur)
            if active_bs == 0:
                if archiver is not None:
                    self._reap_and_trigger_background_archives(force_flush_if_tight=True)
                continue

            while active_bs > 0 and not self.core.should_schedule_prefill():
                t_step = perf_counter() if pbar is not None else 0.0
                has_fsm = bool(self._active_fsm_map)
                spec_eligible = (not has_fsm) and self.core.can_try_speculative_step()
                active_sids = self.core.get_active_decode_seq_ids() if has_fsm else None

                # 1+2) Fused Async H2D + Single CUDA Graph Launch (Greedy OR Top-K/Top-P/Min-P OR Multi-GPU TP!)
                self._dispatch_decode_gpu_step(cur, active_bs, graph_bs, all_greedy, any_lat)

                # 3) Async D2H of sampled tokens
                self.pinned_sampled[:active_bs].copy_(self.gpu_next_tokens[:active_bs], non_blocking=True)
                if self.is_cuda:
                    self.done_event.record()

                # 4) CPU-GPU ASYNC OVERLAP: Pre-pack step t+1 geometry in C++17 WHILE GPU runs step t!
                nxt = 1 - cur
                if not spec_eligible:
                    self.core.try_prepack_next_decode_bound(nxt, graph_bs)

                # 5) Sync GPU completion & 0.05us Zero-Boxing C++ fast commit
                if self.is_cuda:
                    self.done_event.synchronize()
                if has_fsm and active_sids is not None:
                    self._advance_structured_fsm_states(active_sids, self.pinned_sampled[:active_bs])
                fast_ok, new_active, new_gbs, new_greedy, new_lat = self.core.commit_decode_tokens_bound(nxt)
                if pbar is not None:
                    dt = max(perf_counter() - t_step, 1e-6)
                    finished_now = max(0, active_bs - new_active)
                    if finished_now > 0:
                        pbar.update(finished_now)
                    pbar.set_postfix({"Decode": f"{int(active_bs / dt)} tok/s"})

                if spec_eligible:
                    # Break back to outer loop so step t+1 immediately checks for a new N-Gram burst!
                    break

                if fast_ok:
                    cur = nxt
                    active_bs = new_active
                    graph_bs = new_gbs
                    all_greedy = new_greedy
                    any_lat = new_lat
                else:
                    if new_active <= 0 or self.core.should_schedule_prefill():
                        break
                    cur = 0
                    active_bs, graph_bs, all_greedy, any_lat = self.core.pack_decode_step_bound(cur)

        completed = self.core.collect_finished_completions()
        for seq_id, _ in completed:
            self._active_fsm_map.pop(int(seq_id), None)
        if self.world_size == 1:
            self._reap_and_trigger_background_archives()
        if pbar is not None:
            rem = len(prompts) - pbar.n
            if rem > 0:
                pbar.update(rem)
            pbar.close()

        results = []
        for _seq_id, comp_ids in completed:
            tok_list = [int(t) for t in comp_ids]
            results.append(
                {
                    "text": self.engine.tokenizer.decode(tok_list),
                    "token_ids": tok_list,
                }
            )
        return results

    def enqueue_online_request(
        self,
        raw_prompt: str | list[int],
        sp: SamplingParams,
    ) -> int:
        """Enqueue a single arriving request dynamically (mid-flight Continuous Batching!)."""
        self.core.set_streaming_enabled(True)
        self.sync_registry_from_engine()
        archiver = getattr(self.engine, "l1_eviction_archiver", None)
        if archiver is not None:
            self.core.set_auto_archive_policy(
                True,
                archiver.min_archive_tokens,
                archiver.keep_tail_tokens,
                getattr(archiver, "min_reuse_hits", 1),
            )
        return self._enqueue_single_sp_request(raw_prompt, sp)

    @torch.inference_mode()
    def step_online_once(self) -> list[tuple[int, int, bool]]:
        """Execute one continuous-batching step (admitting newly arrived waiting requests or stepping decode)
        and return [(seq_id, token_id, is_finished), ...] emitted on this step."""
        self.core.set_streaming_enabled(True)
        self._reap_and_trigger_background_archives()
        if self.core.is_finished():
            return []

        if self.core.should_schedule_prefill():
            self._execute_prefill_step()
        elif self.core.can_try_speculative_step() and not self._active_fsm_map and self._try_execute_speculative_step() > 0:
            pass
        else:
            active_bs, graph_bs, all_greedy, any_lat = self.core.pack_decode_step_bound(0)
            if active_bs > 0:
                has_fsm = bool(self._active_fsm_map)
                active_sids = self.core.get_active_decode_seq_ids() if has_fsm else None
                self._dispatch_decode_gpu_step(0, active_bs, graph_bs, all_greedy, any_lat)
                self.pinned_sampled[:active_bs].copy_(self.gpu_next_tokens[:active_bs], non_blocking=True)
                if self.is_cuda:
                    self.done_event.record()
                    self.done_event.synchronize()
                if has_fsm and active_sids is not None:
                    self._advance_structured_fsm_states(active_sids, self.pinned_sampled[:active_bs])
                self.core.commit_decode_tokens_bound(1)

        events = self.core.drain_stream_events()
        for sid, _tok, is_fin in events:
            if is_fin:
                self._active_fsm_map.pop(int(sid), None)
        if self.core.is_finished():
            _ = self.core.collect_finished_completions()
            self._active_fsm_map.clear()
            if self.world_size == 1:
                self._reap_and_trigger_background_archives()
        return [(int(sid), int(tok), bool(fin)) for sid, tok, fin in events]
