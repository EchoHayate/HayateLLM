from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import io
import os
from pathlib import Path
import re
import time
from typing import Sequence

import torch
from torch import nn

from tinyvllm.lora.prefix_lora_manager import (
    LayerH2DLookaheadBarrier,
    _discover_gate_up_modules,
    _discover_mlp_down_modules,
    _discover_o_proj_modules,
    _discover_qkv_modules,
    clear_tinyvllm_lora_slot,
)


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


@dataclass
class HierarchicalCacheEntry:
    key: str
    long_prefix: tuple[int, ...]
    short_prefix: tuple[int, ...]
    alpha: float
    rank: int
    promote_threshold: int
    parent_key: str | None = None
    hit_count: int = 0
    last_access_tick: int = 0
    l0_slot_id: int = 0
    rank_positions: tuple[int, ...] | None = None
    temporal_router_state: dict | None = field(default=None, repr=False)
    l2_tensors: dict[str, torch.Tensor] | None = field(default=None, repr=False)
    l2_slab: torch.Tensor | None = field(default=None, repr=False)
    l2_rank_pos_pin: torch.Tensor | None = field(default=None, repr=False)
    l3_path: Path | None = None
    l3_sha256: str | None = None


_LAYER_NUM_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _layer_sort_key(param_key: str) -> tuple[int, str]:
    m = _LAYER_NUM_RE.search(param_key)
    return (int(m.group(1)) if m else 999999, param_key)


class HierarchicalParametricCacheManager:
    """Four-tier (L0 GPU <-> L1 Paged KV <-> L2 Pinned DRAM <-> L3 Disk) & tree-composable LoRA cache."""

    def __init__(
        self,
        max_gpu_slots: int,
        *,
        max_l2_entries: int = 16,
        l3_cache_dir: str | Path | None = None,
        pin_host_memory: bool = True,
        enable_layer_pipelined_h2d: bool = True,
        use_coalesced_slab: bool = True,
        lookahead_layers: int = 2,
        pipeline_group_layers: int = 4,
    ):
        if max_gpu_slots <= 0 or max_l2_entries <= 0:
            raise ValueError("max_gpu_slots and max_l2_entries must be positive integers")
        if lookahead_layers <= 0 or pipeline_group_layers <= 0:
            raise ValueError("lookahead_layers and pipeline_group_layers must be positive integers")
        self.max_gpu_slots = int(max_gpu_slots)
        self.max_l2_entries = int(max_l2_entries)
        self.l3_cache_dir = Path(l3_cache_dir).resolve() if l3_cache_dir is not None else None
        if self.l3_cache_dir is not None:
            self.l3_cache_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.pin_host_memory = bool(pin_host_memory and torch.cuda.is_available())
        self.enable_layer_pipelined_h2d = bool(enable_layer_pipelined_h2d)
        self.use_coalesced_slab = bool(use_coalesced_slab)
        self.lookahead_layers = int(lookahead_layers)
        self.pipeline_group_layers = int(pipeline_group_layers)
        self._h2d_stream = torch.cuda.Stream() if torch.cuda.is_available() else None

        self._entries: dict[str, HierarchicalCacheEntry] = {}
        self._l0_slot_to_key: dict[int, str] = {}
        self._l2_lru_keys: list[str] = []
        self._routers: dict[str, object] = {}
        self._tick: int = 0
        self._cached_model_id: int | None = None
        self._cached_qkv_mods: list = []
        self._cached_o_mods: dict = {}
        self._cached_gu_mods: dict = {}
        self._cached_down_mods: dict = {}
        self._layer_barriers: dict[int, LayerH2DLookaheadBarrier] = {}
        self._gpu_staging_slabs: dict[int, torch.Tensor] = {}
        self._coalesced_plan_cache: dict = {}
        self._slots_with_rank_pos: set[int] = set()
        self._slot_prev_state: dict[int, tuple[int, tuple[str, ...]]] = {}

        self._stats = {
            "l1_kv_passthru_hits": 0,
            "l0_direct_hits": 0,
            "l1_to_l0_promotions": 0,
            "l2_to_l0_swaps": 0,
            "pipelined_l2_swaps": 0,
            "l0_to_l2_evictions": 0,
            "l2_to_l3_demotions": 0,
            "l3_to_l2_reloads": 0,
            "last_h2d_swap_ms": 0.0,
            "last_sync_blocking_ms": 0.0,
            "Swap_ms_history": [],
        }

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _prepare_l2_tensors(
        self,
        adapter_tensors: dict[str, torch.Tensor],
        alpha: float = 16.0,
        rank: int = 8,
        already_prescaled: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        scale = 1.0 if already_prescaled else (float(alpha) / float(rank))
        ordered_keys = sorted(adapter_tensors.keys(), key=_layer_sort_key)
        converted: list[tuple[str, torch.Tensor]] = []
        total_numel = 0
        for k in ordered_keys:
            t = adapter_tensors[k]
            fl = t.detach().float()
            if k.endswith(".adapter_b") and scale != 1.0:
                fl = fl * scale
            cpu_bf16 = fl.to(device="cpu", dtype=torch.bfloat16).contiguous()
            converted.append((k, cpu_bf16))
            total_numel += cpu_bf16.numel()

        if total_numel == 0:
            return {}, None
        slab = torch.empty(total_numel, dtype=torch.bfloat16, device="cpu")
        if self.pin_host_memory:
            slab = slab.pin_memory()
        packed: dict[str, torch.Tensor] = {}
        offset = 0
        for k, cpu_bf16 in converted:
            n = cpu_bf16.numel()
            view = slab.narrow(0, offset, n).view(cpu_bf16.shape)
            view.copy_(cpu_bf16)
            packed[k] = view
            offset += n
        return packed, slab

    def _prepare_rank_pos_pin(self, rank_positions: Sequence[int] | None, rank: int) -> torch.Tensor | None:
        if rank_positions is None:
            return None
        pos_list = [int(v) for v in rank_positions]
        if len(pos_list) != int(rank):
            raise ValueError("rank_positions length must match rank")
        t_pos = torch.tensor(pos_list, dtype=torch.long, device="cpu").contiguous()
        if self.pin_host_memory:
            t_pos = t_pos.pin_memory()
        return t_pos

    def _spill_l2_to_l3(self, entry: HierarchicalCacheEntry) -> None:
        if entry.l2_tensors is None:
            return
        if self.l3_cache_dir is None:
            return
        if entry.l3_path is None or not entry.l3_path.exists():
            buf = io.BytesIO()
            plain_cpu = {k: v.detach().cpu() for k, v in entry.l2_tensors.items()}
            payload = {
                "adapter": plain_cpu,
                "alpha": entry.alpha,
                "rank": entry.rank,
                "rank_positions": list(entry.rank_positions) if entry.rank_positions is not None else None,
                "temporal_router_state": entry.temporal_router_state,
            }
            torch.save(payload, buf)
            raw = buf.getvalue()
            target = self.l3_cache_dir / f"{entry.key}.l3.pt"
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as st:
                os.fchmod(st.fileno(), 0o600)
                st.write(raw)
                st.flush()
                os.fsync(st.fileno())
            entry.l3_path = target
            entry.l3_sha256 = _sha256_bytes(raw)
        entry.l2_tensors = None
        entry.l2_slab = None
        entry.l2_rank_pos_pin = None
        if entry.key in self._l2_lru_keys:
            self._l2_lru_keys.remove(entry.key)
        self._stats["l2_to_l3_demotions"] += 1

    def _enforce_l2_budget(self, protected_keys: set[str] | None = None) -> None:
        protected = protected_keys or set()
        while len(self._l2_lru_keys) > self.max_l2_entries:
            victim_key = next((k for k in self._l2_lru_keys if k not in protected), None)
            if victim_key is None:
                break
            victim = self._entries[victim_key]
            if victim.l0_slot_id > 0 and self.l3_cache_dir is None:
                break
            self._spill_l2_to_l3(victim)

    def _touch_l2(self, key: str, protected_keys: set[str] | None = None) -> None:
        if key in self._l2_lru_keys:
            self._l2_lru_keys.remove(key)
        self._l2_lru_keys.append(key)
        self._enforce_l2_budget(protected_keys)

    def _ensure_in_l2(self, entry: HierarchicalCacheEntry, protected_keys: set[str] | None = None) -> None:
        if entry.l2_tensors is not None:
            self._touch_l2(entry.key, protected_keys)
            return
        if entry.l3_path is None or not entry.l3_path.exists():
            raise RuntimeError(f"Entry {entry.key} missing from both L2 and L3")
        raw = entry.l3_path.read_bytes()
        if _sha256_bytes(raw) != entry.l3_sha256:
            raise ValueError(f"L3 disk checksum mismatch for {entry.key}")
        loaded = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        entry.l2_tensors, entry.l2_slab = self._prepare_l2_tensors(
            loaded["adapter"], alpha=entry.alpha, rank=entry.rank, already_prescaled=True
        )
        rpos = loaded.get("rank_positions")
        if rpos is not None:
            entry.rank_positions = tuple(int(v) for v in rpos)
            entry.l2_rank_pos_pin = self._prepare_rank_pos_pin(entry.rank_positions, entry.rank)
        if loaded.get("temporal_router_state") is not None:
            entry.temporal_router_state = loaded["temporal_router_state"]
        self._stats["l3_to_l2_reloads"] += 1
        self._touch_l2(entry.key, protected_keys)

    def register_entry(
        self,
        key: str,
        adapter_tensors: dict[str, torch.Tensor],
        *,
        long_prefix_ids: Sequence[int],
        short_prefix_ids: Sequence[int] = (),
        parent_key: str | None = None,
        alpha: float = 16.0,
        rank: int = 8,
        promote_threshold: int = 2,
        rank_positions: Sequence[int] | None = None,
        temporal_router_state: dict | None = None,
    ) -> HierarchicalCacheEntry:
        if not key or not isinstance(key, str):
            raise ValueError("key must be a non-empty string")
        if parent_key is not None and parent_key not in self._entries:
            raise ValueError(f"Unknown parent_key {parent_key!r}; register parent first")
        long_tup = tuple(int(x) for x in long_prefix_ids)
        short_tup = tuple(int(x) for x in short_prefix_ids)
        if not long_tup or len(long_tup) <= len(short_tup):
            raise ValueError("long_prefix_ids must be non-empty and strictly longer than short_prefix_ids")

        rpos_tup = tuple(int(v) for v in rank_positions) if rank_positions is not None else None
        rpos_pin = self._prepare_rank_pos_pin(rpos_tup, int(rank))
        l2_dict, l2_slab = self._prepare_l2_tensors(
            adapter_tensors, alpha=float(alpha), rank=int(rank), already_prescaled=False
        )
        entry = HierarchicalCacheEntry(
            key=key,
            long_prefix=long_tup,
            short_prefix=short_tup,
            alpha=float(alpha),
            rank=int(rank),
            promote_threshold=max(1, int(promote_threshold)),
            parent_key=parent_key,
            rank_positions=rpos_tup,
            temporal_router_state=temporal_router_state,
            l2_tensors=l2_dict,
            l2_slab=l2_slab,
            l2_rank_pos_pin=rpos_pin,
        )
        self._entries[key] = entry
        self._touch_l2(key)
        return entry

    def entry_tier(self, key: str) -> str:
        entry = self._entries[key]
        if entry.l0_slot_id > 0:
            return "L0_GPU"
        if entry.l2_tensors is not None:
            return "L2_PINNED_DRAM"
        if entry.l3_path is not None and entry.l3_path.exists():
            return "L3_DISK"
        return "UNMATERIALIZED"

    def _bind_model_caches(self, model: nn.Module) -> None:
        if self._cached_model_id == id(model):
            return
        self._cached_qkv_mods = _discover_qkv_modules(model)
        self._cached_o_mods = _discover_o_proj_modules(model)
        self._cached_gu_mods = _discover_gate_up_modules(model)
        self._cached_down_mods = _discover_mlp_down_modules(model)
        self._layer_barriers = {}
        for layer_idx, qkv_mod in self._cached_qkv_mods:
            barrier = LayerH2DLookaheadBarrier(layer_idx)
            self._layer_barriers[layer_idx] = barrier
            qkv_mod.qkv_lora_pool._h2d_barrier = barrier
            o_mod = self._cached_o_mods.get(layer_idx)
            if o_mod is not None and getattr(o_mod, "mlp_lora_pool", None) is not None:
                o_mod.mlp_lora_pool._h2d_barrier = barrier
            gu_mod = self._cached_gu_mods.get(layer_idx)
            if gu_mod is not None and getattr(gu_mod, "gate_up_lora_pool", None) is not None:
                gu_mod.gate_up_lora_pool._h2d_barrier = barrier
            d_mod = self._cached_down_mods.get(layer_idx)
            if d_mod is not None and getattr(d_mod, "mlp_lora_pool", None) is not None:
                d_mod.mlp_lora_pool._h2d_barrier = barrier
        self._cached_model_id = id(model)

    def flush_pending_h2d_transfers(self, sync_gpu: bool = False) -> None:
        dev = (
            self._cached_qkv_mods[0][1].qkv_lora_pool.lora_a_q.device
            if self._cached_qkv_mods
            else torch.device("cpu")
        )
        for _l_idx, barrier in sorted(self._layer_barriers.items()):
            if barrier.pending_event is not None or barrier.deferred_tail_callbacks:
                barrier.consume_before_compute(dev)
        if sync_gpu and self._h2d_stream is not None and torch.cuda.is_available():
            torch.cuda.current_stream(dev).wait_stream(self._h2d_stream)
            self._h2d_stream.synchronize()

    def _allocate_or_evict_l0_slot(self, model: nn.Module, pinned_slots: set[int], skip_eager_clear: bool = False) -> int:
        self.flush_pending_h2d_transfers(sync_gpu=False)
        for slot_id in range(1, self.max_gpu_slots + 1):
            if slot_id not in self._l0_slot_to_key:
                return slot_id
        candidates = [
            (self._entries[k].last_access_tick, sl_id, k)
            for sl_id, k in self._l0_slot_to_key.items()
            if sl_id not in pinned_slots
        ]
        if not candidates:
            raise RuntimeError("All L0 GPU LoRA slots are pinned by active hierarchy")
        candidates.sort(key=lambda item: item[0])
        _oldest_tick, victim_slot, victim_key = candidates[0]
        victim_entry = self._entries[victim_key]
        victim_entry.l0_slot_id = 0
        self._l0_slot_to_key.pop(victim_slot, None)
        if not skip_eager_clear:
            clear_tinyvllm_lora_slot(model, victim_slot)
        self._stats["l0_to_l2_evictions"] += 1
        return victim_slot

    def _get_coalesced_cuda_plan(self, entry: HierarchicalCacheEntry, slot_id: int, dev: torch.device) -> dict:
        slab = entry.l2_slab
        assert slab is not None
        total_n = int(slab.numel())
        cur_stg = self._gpu_staging_slabs.get(int(slot_id))
        if cur_stg is None or cur_stg.device != dev or int(cur_stg.numel()) < total_n:
            cur_stg = torch.empty(max(total_n, 64 * 1024 * 1024 // 2), dtype=torch.bfloat16, device=dev)
            self._gpu_staging_slabs[int(slot_id)] = cur_stg

        pool_r = int(self._cached_qkv_mods[0][1].qkv_lora_pool.rank)
        cache_key = (id(slab), int(slot_id), pool_r, id(cur_stg))
        cached = self._coalesced_plan_cache.get(cache_key)
        if cached is not None:
            return cached

        l2_d = entry.l2_tensors
        r_in = int(entry.rank)
        head_end = min(self.lookahead_layers, len(self._cached_qkv_mods))
        stg = cur_stg
        base_ptr = slab.data_ptr()
        elem_sz = slab.element_size()

        head_dst, head_stg = [], []
        tail_dst, tail_stg = [], []
        zero_tail_dst = []
        zero_unused_mod_dst = []
        head_pos_dst, tail_pos_dst = [], []
        has_k_any = False

        def _stg_view_for(cpu_view: torch.Tensor) -> torch.Tensor:
            elem_off = (cpu_view.data_ptr() - base_ptr) // elem_sz
            return stg.narrow(0, elem_off, cpu_view.numel()).view(cpu_view.shape)

        head_max_end = 0
        for li, (layer_idx, qkv_mod) in enumerate(self._cached_qkv_mods):
            is_head = li < head_end
            d_list = head_dst if is_head else tail_dst
            s_list = head_stg if is_head else tail_stg
            p_list = head_pos_dst if is_head else tail_pos_dst

            pool = qkv_mod.qkv_lora_pool
            q_p = f"model.layers.{layer_idx}.self_attn.q_proj"
            k_p = f"model.layers.{layer_idx}.self_attn.k_proj"
            v_p = f"model.layers.{layer_idx}.self_attn.v_proj"

            for dst_t, src_t in (
                (pool.lora_a_q[slot_id, :r_in], l2_d[f"{q_p}.adapter_a"]),
                (pool.lora_b_q[slot_id, :, :r_in], l2_d[f"{q_p}.adapter_b"]),
                (pool.lora_a_v[slot_id, :r_in], l2_d[f"{v_p}.adapter_a"]),
                (pool.lora_b_v[slot_id, :, :r_in], l2_d[f"{v_p}.adapter_b"]),
            ):
                d_list.append(dst_t)
                s_list.append(_stg_view_for(src_t))
                if is_head:
                    head_max_end = max(head_max_end, ((src_t.data_ptr() - base_ptr) // elem_sz) + src_t.numel())
            if r_in < pool.rank:
                zero_tail_dst.extend([
                    pool.lora_a_q[slot_id, r_in:],
                    pool.lora_b_q[slot_id, :, r_in:],
                    pool.lora_a_v[slot_id, r_in:],
                    pool.lora_b_v[slot_id, :, r_in:],
                ])

            ak_pin = l2_d.get(f"{k_p}.adapter_a")
            bk_pin = l2_d.get(f"{k_p}.adapter_b")
            if ak_pin is not None and bk_pin is not None:
                has_k_any = True
                pool.enable_k_lora = True
                for dst_t, src_t in (
                    (pool.lora_a_k[slot_id, :r_in], ak_pin),
                    (pool.lora_b_k[slot_id, :, :r_in], bk_pin),
                ):
                    d_list.append(dst_t)
                    s_list.append(_stg_view_for(src_t))
                    if is_head:
                        head_max_end = max(head_max_end, ((src_t.data_ptr() - base_ptr) // elem_sz) + src_t.numel())
                if r_in < pool.rank:
                    zero_tail_dst.extend([pool.lora_a_k[slot_id, r_in:], pool.lora_b_k[slot_id, :, r_in:]])
            elif pool.enable_k_lora:
                zero_unused_mod_dst.extend([pool.lora_a_k[slot_id], pool.lora_b_k[slot_id]])
            p_list.append(pool.lora_rank_pos[slot_id, :r_in])

            o_mod = self._cached_o_mods.get(layer_idx)
            if o_mod is not None and getattr(o_mod, "mlp_lora_pool", None) is not None:
                op = o_mod.mlp_lora_pool
                o_p = f"model.layers.{layer_idx}.self_attn.o_proj"
                if f"{o_p}.adapter_a" in l2_d and f"{o_p}.adapter_b" in l2_d:
                    for dst_t, src_t in ((op.lora_a[slot_id, :r_in], l2_d[f"{o_p}.adapter_a"]), (op.lora_b[slot_id, :, :r_in], l2_d[f"{o_p}.adapter_b"])):
                        d_list.append(dst_t)
                        s_list.append(_stg_view_for(src_t))
                        if is_head:
                            head_max_end = max(head_max_end, ((src_t.data_ptr() - base_ptr) // elem_sz) + src_t.numel())
                    if r_in < op.rank:
                        zero_tail_dst.extend([op.lora_a[slot_id, r_in:], op.lora_b[slot_id, :, r_in:]])
                    p_list.append(op.lora_rank_pos[slot_id, :r_in])
                else:
                    zero_unused_mod_dst.extend([op.lora_a[slot_id], op.lora_b[slot_id]])

            gu_mod = self._cached_gu_mods.get(layer_idx)
            if gu_mod is not None and getattr(gu_mod, "gate_up_lora_pool", None) is not None:
                gp = gu_mod.gate_up_lora_pool
                g_p = f"model.layers.{layer_idx}.mlp.gate_proj"
                u_p = f"model.layers.{layer_idx}.mlp.up_proj"
                if f"{g_p}.adapter_a" in l2_d and f"{u_p}.adapter_a" in l2_d:
                    for dst_t, src_t in (
                        (gp.lora_a_gate[slot_id, :r_in], l2_d[f"{g_p}.adapter_a"]),
                        (gp.lora_b_gate[slot_id, :, :r_in], l2_d[f"{g_p}.adapter_b"]),
                        (gp.lora_a_up[slot_id, :r_in], l2_d[f"{u_p}.adapter_a"]),
                        (gp.lora_b_up[slot_id, :, :r_in], l2_d[f"{u_p}.adapter_b"]),
                    ):
                        d_list.append(dst_t)
                        s_list.append(_stg_view_for(src_t))
                        if is_head:
                            head_max_end = max(head_max_end, ((src_t.data_ptr() - base_ptr) // elem_sz) + src_t.numel())
                    if r_in < gp.rank:
                        zero_tail_dst.extend([
                            gp.lora_a_gate[slot_id, r_in:], gp.lora_b_gate[slot_id, :, r_in:],
                            gp.lora_a_up[slot_id, r_in:], gp.lora_b_up[slot_id, :, r_in:],
                        ])
                    p_list.append(gp.lora_rank_pos[slot_id, :r_in])
                else:
                    zero_unused_mod_dst.extend([gp.lora_a_gate[slot_id], gp.lora_b_gate[slot_id], gp.lora_a_up[slot_id], gp.lora_b_up[slot_id]])

            d_mod = self._cached_down_mods.get(layer_idx)
            if d_mod is not None and getattr(d_mod, "mlp_lora_pool", None) is not None:
                dp = d_mod.mlp_lora_pool
                d_p = f"model.layers.{layer_idx}.mlp.down_proj"
                if f"{d_p}.adapter_a" in l2_d and f"{d_p}.adapter_b" in l2_d:
                    for dst_t, src_t in ((dp.lora_a[slot_id, :r_in], l2_d[f"{d_p}.adapter_a"]), (dp.lora_b[slot_id, :, :r_in], l2_d[f"{d_p}.adapter_b"])):
                        d_list.append(dst_t)
                        s_list.append(_stg_view_for(src_t))
                        if is_head:
                            head_max_end = max(head_max_end, ((src_t.data_ptr() - base_ptr) // elem_sz) + src_t.numel())
                    if r_in < dp.rank:
                        zero_tail_dst.extend([dp.lora_a[slot_id, r_in:], dp.lora_b[slot_id, :, r_in:]])
                    p_list.append(dp.lora_rank_pos[slot_id, :r_in])
                else:
                    zero_unused_mod_dst.extend([dp.lora_a[slot_id], dp.lora_b[slot_id]])

        mod_sig = tuple(sorted({k.split(".layers.0.", 1)[1].rsplit(".", 1)[0] for k in l2_d if ".layers.0." in k}))
        plan = {
            "total_numel": total_n,
            "head_numel": head_max_end,
            "head_end": head_end,
            "rank": r_in,
            "mod_sig": mod_sig,
            "head_dst": head_dst,
            "head_stg": head_stg,
            "tail_dst": tail_dst,
            "tail_stg": tail_stg,
            "zero_tail_dst": zero_tail_dst,
            "zero_unused_mod_dst": zero_unused_mod_dst,
            "head_pos_dst": head_pos_dst,
            "tail_pos_dst": tail_pos_dst,
            "has_k_any": has_k_any,
        }
        self._coalesced_plan_cache[cache_key] = plan
        return plan

    def _copy_single_layer_fast(
        self,
        list_idx: int,
        slot_id: int,
        l2_d: dict[str, torch.Tensor],
        pos_pin: torch.Tensor | None,
    ) -> bool:
        expanded_flag = False
        layer_idx, qkv_mod = self._cached_qkv_mods[list_idx]
        pool = qkv_mod.qkv_lora_pool
        q_p = f"model.layers.{layer_idx}.self_attn.q_proj"
        k_p = f"model.layers.{layer_idx}.self_attn.k_proj"
        v_p = f"model.layers.{layer_idx}.self_attn.v_proj"
        ak_pin = l2_d.get(f"{k_p}.adapter_a")
        bk_pin = l2_d.get(f"{k_p}.adapter_b")
        if pool.load_prescaled_bf16_fast(
            slot_id,
            l2_d[f"{q_p}.adapter_a"],
            l2_d[f"{q_p}.adapter_b"],
            l2_d[f"{v_p}.adapter_a"],
            l2_d[f"{v_p}.adapter_b"],
            rank_positions_pin=pos_pin,
            a_k_pin=ak_pin,
            b_k_pin=bk_pin,
        ):
            expanded_flag = True

        o_mod = self._cached_o_mods.get(layer_idx)
        if o_mod is not None and getattr(o_mod, "mlp_lora_pool", None) is not None:
            o_p = f"model.layers.{layer_idx}.self_attn.o_proj"
            if f"{o_p}.adapter_a" in l2_d and f"{o_p}.adapter_b" in l2_d:
                if o_mod.mlp_lora_pool.load_prescaled_bf16_fast(
                    slot_id, l2_d[f"{o_p}.adapter_a"], l2_d[f"{o_p}.adapter_b"], rank_positions_pin=pos_pin
                ):
                    expanded_flag = True
            else:
                o_mod.mlp_lora_pool.clear_slot(slot_id)

        gu_mod = self._cached_gu_mods.get(layer_idx)
        if gu_mod is not None and getattr(gu_mod, "gate_up_lora_pool", None) is not None:
            g_p = f"model.layers.{layer_idx}.mlp.gate_proj"
            u_p = f"model.layers.{layer_idx}.mlp.up_proj"
            if f"{g_p}.adapter_a" in l2_d and f"{u_p}.adapter_a" in l2_d:
                if gu_mod.gate_up_lora_pool.load_prescaled_bf16_fast(
                    slot_id,
                    l2_d[f"{g_p}.adapter_a"],
                    l2_d[f"{g_p}.adapter_b"],
                    l2_d[f"{u_p}.adapter_a"],
                    l2_d[f"{u_p}.adapter_b"],
                    rank_positions_pin=pos_pin,
                ):
                    expanded_flag = True
            else:
                gu_mod.gate_up_lora_pool.clear_slot(slot_id)

        d_mod = self._cached_down_mods.get(layer_idx)
        if d_mod is not None and getattr(d_mod, "mlp_lora_pool", None) is not None:
            d_p = f"model.layers.{layer_idx}.mlp.down_proj"
            ak = f"{d_p}.adapter_a"
            bk = f"{d_p}.adapter_b"
            if ak in l2_d and bk in l2_d:
                if d_mod.mlp_lora_pool.load_prescaled_bf16_fast(
                    slot_id, l2_d[ak], l2_d[bk], rank_positions_pin=pos_pin
                ):
                    expanded_flag = True
            else:
                d_mod.mlp_lora_pool.clear_slot(slot_id)
        return expanded_flag

    def _materialize_in_l0(
        self,
        model: nn.Module,
        entry: HierarchicalCacheEntry,
        *,
        pinned_slots: set[int],
        protected_keys: set[str],
    ) -> tuple[int, bool, bool]:
        entry.last_access_tick = self._next_tick()
        if entry.l0_slot_id > 0:
            return entry.l0_slot_id, False, False

        self.flush_pending_h2d_transfers(sync_gpu=False)
        was_l2_or_l3 = entry.hit_count > entry.promote_threshold
        self._ensure_in_l2(entry, protected_keys=protected_keys)
        self._bind_model_caches(model)
        num_layers = len(self._cached_qkv_mods)
        needs_rank_expand = bool(
            num_layers > 0 and int(entry.rank) > int(self._cached_qkv_mods[0][1].qkv_lora_pool.rank)
        )
        is_cuda_model = bool(
            num_layers > 0
            and self._cached_qkv_mods[0][1].qkv_lora_pool.lora_a_q.is_cuda
            and self._h2d_stream is not None
        )
        can_coalesce_cuda = bool(
            is_cuda_model and self.use_coalesced_slab and not needs_rank_expand and entry.l2_slab is not None
        )
        slot_id = self._allocate_or_evict_l0_slot(model, pinned_slots, skip_eager_clear=can_coalesce_cuda)

        l2_d = entry.l2_tensors
        pos_pin = entry.l2_rank_pos_pin
        expanded_flag = False

        t0 = time.perf_counter_ns()
        if can_coalesce_cuda:
            dev = self._cached_qkv_mods[0][1].qkv_lora_pool.lora_a_q.device
            plan = self._get_coalesced_cuda_plan(entry, slot_id, dev)
            slab = entry.l2_slab
            stg = self._gpu_staging_slabs[int(slot_id)]
            head_n = plan["head_numel"]
            total_n = plan["total_numel"]
            head_end = plan["head_end"]

            prev_st = self._slot_prev_state.get(slot_id)
            need_zero_tail = bool(prev_st is not None and prev_st[0] > plan["rank"])
            need_zero_unused = bool(prev_st is not None and prev_st[1] != plan["mod_sig"])
            self._slot_prev_state[slot_id] = (plan["rank"], plan["mod_sig"])

            if self.enable_layer_pipelined_h2d:
                # Keep _h2d_stream 100% SM-free (pure PCIe DMA Copy-Engine only!) to avoid SM wave contention with cuBLAS!
                pos_gpu_holder = [None]
                self._h2d_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(self._h2d_stream):
                    if head_n > 0:
                        stg.narrow(0, 0, head_n).copy_(slab.narrow(0, 0, head_n), non_blocking=True)
                    if pos_pin is not None:
                        pos_gpu_holder[0] = pos_pin.to(device=dev, non_blocking=True)
                    ev_head = torch.cuda.Event()
                    ev_head.record(self._h2d_stream)
                    if total_n > head_n and plan["tail_dst"]:
                        tail_n = total_n - head_n
                        stg.narrow(0, head_n, tail_n).copy_(slab.narrow(0, head_n, tail_n), non_blocking=True)
                    ev_tail = torch.cuda.Event()
                    ev_tail.record(self._h2d_stream)

                def _scatter_head_on_compute() -> None:
                    if need_zero_tail and plan["zero_tail_dst"]:
                        torch._foreach_zero_(plan["zero_tail_dst"])
                    if need_zero_unused and plan["zero_unused_mod_dst"]:
                        torch._foreach_zero_(plan["zero_unused_mod_dst"])
                    if head_n > 0 and plan["head_dst"]:
                        torch._foreach_copy_(plan["head_dst"], plan["head_stg"])
                    if pos_gpu_holder[0] is not None and plan["head_pos_dst"]:
                        torch._foreach_copy_(plan["head_pos_dst"], [pos_gpu_holder[0]] * len(plan["head_pos_dst"]))
                    elif pos_pin is None and slot_id in self._slots_with_rank_pos:
                        for p_t in plan["head_pos_dst"]:
                            p_t.zero_()

                def _scatter_tail_on_compute() -> None:
                    if total_n > head_n and plan["tail_dst"]:
                        torch._foreach_copy_(plan["tail_dst"], plan["tail_stg"])
                    if pos_gpu_holder[0] is not None:
                        if plan["tail_pos_dst"]:
                            torch._foreach_copy_(plan["tail_pos_dst"], [pos_gpu_holder[0]] * len(plan["tail_pos_dst"]))
                        self._slots_with_rank_pos.add(slot_id)
                    elif slot_id in self._slots_with_rank_pos:
                        for p_t in plan["tail_pos_dst"]:
                            p_t.zero_()
                        self._slots_with_rank_pos.discard(slot_id)

                b0 = self._layer_barriers[self._cached_qkv_mods[0][0]]
                b0.pending_event = ev_head
                b0.deferred_tail_callbacks.append(_scatter_head_on_compute)
                if head_end < num_layers:
                    bt = self._layer_barriers[self._cached_qkv_mods[head_end][0]]
                    bt.pending_event = ev_tail
                    bt.deferred_tail_callbacks.append(_scatter_tail_on_compute)
                else:
                    _scatter_tail_on_compute()
                self._stats["pipelined_l2_swaps"] += 1
            else:
                self._h2d_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(self._h2d_stream):
                    if need_zero_tail and plan["zero_tail_dst"]:
                        torch._foreach_zero_(plan["zero_tail_dst"])
                    if need_zero_unused and plan["zero_unused_mod_dst"]:
                        torch._foreach_zero_(plan["zero_unused_mod_dst"])
                    if total_n > 0:
                        stg.narrow(0, 0, total_n).copy_(slab.narrow(0, 0, total_n), non_blocking=True)
                    all_dst = plan["head_dst"] + plan["tail_dst"]
                    all_stg = plan["head_stg"] + plan["tail_stg"]
                    if all_dst:
                        torch._foreach_copy_(all_dst, all_stg)
                    if pos_pin is not None:
                        pos_gpu = pos_pin.to(device=dev, non_blocking=True)
                        all_pos = plan["head_pos_dst"] + plan["tail_pos_dst"]
                        if all_pos:
                            torch._foreach_copy_(all_pos, [pos_gpu] * len(all_pos))
                        self._slots_with_rank_pos.add(slot_id)
                    elif slot_id in self._slots_with_rank_pos:
                        for p_t in plan["head_pos_dst"] + plan["tail_pos_dst"]:
                            p_t.zero_()
                        self._slots_with_rank_pos.discard(slot_id)
                torch.cuda.current_stream(dev).wait_stream(self._h2d_stream)
                self._h2d_stream.synchronize()
        elif self.enable_layer_pipelined_h2d and not needs_rank_expand and num_layers > 0:
            head_end = min(self.lookahead_layers, num_layers)
            for li in range(head_end):
                self._copy_single_layer_fast(li, slot_id, l2_d, pos_pin)
                lyr_id = self._cached_qkv_mods[li][0]
                self._layer_barriers[lyr_id].pending_event = object()

            if head_end < num_layers:
                grp = self.pipeline_group_layers

                def _enqueue_tail_dma() -> None:
                    for g_start in range(head_end, num_layers, grp):
                        g_end = min(g_start + grp, num_layers)
                        for li in range(g_start, g_end):
                            self._copy_single_layer_fast(li, slot_id, l2_d, pos_pin)
                            lyr_id = self._cached_qkv_mods[li][0]
                            self._layer_barriers[lyr_id].pending_event = object()

                trigger_lyr_id = self._cached_qkv_mods[head_end - 1][0]
                self._layer_barriers[trigger_lyr_id].deferred_tail_callbacks.append(_enqueue_tail_dma)

            self._stats["pipelined_l2_swaps"] += 1
        else:
            if is_cuda_model:
                dev = self._cached_qkv_mods[0][1].qkv_lora_pool.lora_a_q.device
                self._h2d_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(self._h2d_stream):
                    for li in range(num_layers):
                        if self._copy_single_layer_fast(li, slot_id, l2_d, pos_pin):
                            expanded_flag = True
                torch.cuda.current_stream(dev).wait_stream(self._h2d_stream)
                self._h2d_stream.synchronize()
            else:
                for li in range(num_layers):
                    if self._copy_single_layer_fast(li, slot_id, l2_d, pos_pin):
                        expanded_flag = True
            self._slot_prev_state.pop(slot_id, None)

        swap_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self._stats["last_h2d_swap_ms"] = round(swap_ms, 4)
        self._stats["last_sync_blocking_ms"] = round(swap_ms, 4)
        self._stats["Swap_ms_history"].append(round(swap_ms, 4))

        entry.l0_slot_id = slot_id
        self._l0_slot_to_key[slot_id] = entry.key
        if was_l2_or_l3:
            self._stats["l2_to_l0_swaps"] += 1
        else:
            self._stats["l1_to_l0_promotions"] += 1
        if expanded_flag:
            self._stats["rank_expansions"] = self._stats.get("rank_expansions", 0) + 1
        return slot_id, True, expanded_flag

    def route_prompt(self, model: nn.Module, prompt_token_ids: Sequence[int]) -> dict:
        p_list = [int(x) for x in prompt_token_ids]
        p_len = len(p_list)
        ordered = sorted(self._entries.values(), key=lambda e: len(e.long_prefix), reverse=True)

        matched: HierarchicalCacheEntry | None = None
        for cand in ordered:
            c_len = len(cand.long_prefix)
            if p_len > c_len and tuple(p_list[:c_len]) == cand.long_prefix:
                matched = cand
                break

        if matched is None:
            return {
                "matched_key": None,
                "served_tier": "L1_PAGED_KV",
                "rewritten_ids": p_list,
                "lora_slot_id": 0,
                "lora_parent_slot_id": 0,
                "h2d_swap_ms": 0.0,
            }

        matched.hit_count += 1
        if matched.l0_slot_id == 0 and matched.hit_count < matched.promote_threshold:
            self._stats["l1_kv_passthru_hits"] += 1
            return {
                "matched_key": matched.key,
                "served_tier": "L1_PAGED_KV",
                "rewritten_ids": p_list,
                "lora_slot_id": 0,
                "lora_parent_slot_id": 0,
                "h2d_swap_ms": 0.0,
            }

        was_already_l0 = matched.l0_slot_id > 0
        pinned_slots: set[int] = set()
        protected_keys = {matched.key}
        parent_slot = 0
        any_expanded = False
        if matched.parent_key is not None:
            protected_keys.add(matched.parent_key)
            parent_entry = self._entries[matched.parent_key]
            parent_entry.hit_count = max(parent_entry.hit_count, parent_entry.promote_threshold)
            parent_slot, _, p_exp = self._materialize_in_l0(
                model, parent_entry, pinned_slots=pinned_slots, protected_keys=protected_keys
            )
            any_expanded = any_expanded or p_exp
            pinned_slots.add(parent_slot)

        child_slot, swapped, c_exp = self._materialize_in_l0(
            model, matched, pinned_slots=pinned_slots, protected_keys=protected_keys
        )
        any_expanded = any_expanded or c_exp
        if was_already_l0 and not swapped:
            self._stats["l0_direct_hits"] += 1
            tier_tag = "L0_GPU_HIT"
        else:
            tier_tag = "L0_GPU_PROMOTED"

        rewritten = list(matched.short_prefix) + p_list[len(matched.long_prefix) :]
        resolved_max_pos = 2147483647
        if matched.temporal_router_state is not None:
            if matched.key not in self._routers:
                from tinyvllm.lora.temporal_router import TemporalPositionalSliceRouter

                emb_dev = model.model.embed_tokens.weight.device
                self._routers[matched.key] = TemporalPositionalSliceRouter.from_exported_state(
                    matched.temporal_router_state, device=emb_dev
                )
            router_obj = self._routers[matched.key]
            pred_p, _pr = router_obj.predict_max_pos_from_token_ids(rewritten, model.model.embed_tokens.weight)
            resolved_max_pos = int(pred_p)
        return {
            "matched_key": matched.key,
            "served_tier": tier_tag,
            "rewritten_ids": rewritten,
            "lora_slot_id": child_slot,
            "lora_parent_slot_id": parent_slot,
            "lora_max_pos": resolved_max_pos,
            "h2d_swap_ms": self._stats["last_h2d_swap_ms"] if swapped else 0.0,
            "rank_expanded": any_expanded,
        }

    def stats(self) -> dict:
        out = dict(self._stats)
        hist = out.pop("Swap_ms_history", [])
        out["swap_count"] = len(hist)
        out["median_h2d_swap_ms"] = (
            sorted(hist)[len(hist) // 2] if hist else 0.0
        )
        out["l0_active_keys"] = {sl: k for sl, k in sorted(self._l0_slot_to_key.items())}
        out["tiers"] = {k: self.entry_tier(k) for k in sorted(self._entries)}
        return out
