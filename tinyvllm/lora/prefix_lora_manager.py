from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.utils.context import get_context


def _legacy_stacked_multislot_lora_delta(
    x_flat: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_long: torch.Tensor,
    parent_slot_long: torch.Tensor | None,
    out_dtype: torch.dtype,
    rank_pos: torch.Tensor | None = None,
    token_max_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = x_flat.shape[0]
    num_slots, rank, in_dim = lora_a.shape
    out_dim = lora_b.shape[1]
    work_dtype = lora_a.dtype

    x_work = x_flat.to(dtype=work_dtype)
    a_stacked = lora_a.reshape(num_slots * rank, in_dim)
    proj_all = F.linear(x_work, a_stacked).view(num_tokens, num_slots, rank)

    slot_grid = torch.arange(num_slots, device=x_flat.device, dtype=torch.long).unsqueeze(0)
    child_match = (slot_long.unsqueeze(1) == slot_grid).unsqueeze(-1)
    if rank_pos is not None and token_max_pos is not None:
        pos_gate = rank_pos.unsqueeze(0) <= token_max_pos[:num_tokens].to(device=x_flat.device, dtype=torch.long).view(-1, 1, 1)
        weights_3d = (child_match & pos_gate).to(dtype=work_dtype)
    else:
        weights_3d = child_match.expand(-1, -1, rank).to(dtype=work_dtype)

    if parent_slot_long is not None:
        parent_match = (parent_slot_long.unsqueeze(1) == slot_grid).unsqueeze(-1).expand(-1, -1, rank).to(dtype=work_dtype)
        weights_3d = weights_3d + parent_match

    masked_proj = (proj_all * weights_3d).reshape(num_tokens, num_slots * rank)
    b_fused = lora_b.permute(1, 0, 2).reshape(out_dim, num_slots * rank)
    return F.linear(masked_proj, b_fused).to(dtype=out_dtype)


def _fused_multislot_lora_delta(
    x_flat: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    slot_long: torch.Tensor,
    parent_slot_long: torch.Tensor | None,
    out_dtype: torch.dtype,
    rank_pos: torch.Tensor | None = None,
    token_max_pos: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = x_flat.shape[0]
    _num_slots, _rank, _in_dim = lora_a.shape
    out_dim = lora_b.shape[1]
    work_dtype = lora_a.dtype
    x_work = x_flat.to(dtype=work_dtype)
    is_capturing = bool(x_flat.is_cuda and torch.cuda.is_current_stream_capturing())

    if not is_capturing:
        ctx = get_context()
        u_slot = getattr(ctx, "lora_uniform_slot_id", None)
        if u_slot is not None and parent_slot_long is None:
            if u_slot <= 0:
                return torch.zeros(num_tokens, out_dim, dtype=out_dtype, device=x_flat.device)
            proj_u = F.linear(x_work, lora_a[u_slot])
            return F.linear(proj_u, lora_b[u_slot]).to(dtype=out_dtype)

    if num_tokens <= 64 or is_capturing:
        x_3d = x_work.unsqueeze(1)
        a_c = lora_a.index_select(0, slot_long)
        b_c = lora_b.index_select(0, slot_long)
        proj_c = torch.bmm(x_3d, a_c.transpose(1, 2))
        if rank_pos is not None and token_max_pos is not None:
            pos_c = rank_pos.index_select(0, slot_long)
            t_lim = token_max_pos[:num_tokens].to(device=x_flat.device, dtype=torch.long).unsqueeze(1)
            gate_c = (pos_c <= t_lim).unsqueeze(1).to(dtype=work_dtype)
            proj_c = proj_c * gate_c
        out_c = torch.bmm(proj_c, b_c.transpose(1, 2)).squeeze(1)

        if parent_slot_long is not None:
            a_p = lora_a.index_select(0, parent_slot_long)
            b_p = lora_b.index_select(0, parent_slot_long)
            proj_p = torch.bmm(x_3d, a_p.transpose(1, 2))
            out_c = out_c + torch.bmm(proj_p, b_p.transpose(1, 2)).squeeze(1)
        return out_c.to(dtype=out_dtype)

    out_acc = torch.zeros(num_tokens, out_dim, dtype=work_dtype, device=x_flat.device)
    t_lim_full = (
        token_max_pos[:num_tokens].to(device=x_flat.device, dtype=torch.long)
        if (rank_pos is not None and token_max_pos is not None)
        else None
    )
    ctx_active = getattr(get_context(), "lora_active_slots", None)

    def _accum_segmented(slots_1d: torch.Tensor, use_pos_gate: bool, known_slots: tuple[int, ...] | None = None) -> None:
        slot_iter = known_slots if known_slots is not None else [int(v) for v in torch.unique(slots_1d).tolist()]
        for s_idx in slot_iter:
            if s_idx <= 0:
                continue
            tok_idx = torch.nonzero(slots_1d == s_idx, as_tuple=False).squeeze(-1)
            x_sub = x_work.index_select(0, tok_idx)
            proj = F.linear(x_sub, lora_a[s_idx])
            if use_pos_gate and t_lim_full is not None and rank_pos is not None:
                t_sub = t_lim_full.index_select(0, tok_idx).unsqueeze(1)
                proj = proj * (rank_pos[s_idx].unsqueeze(0) <= t_sub).to(dtype=work_dtype)
            out_acc.index_add_(0, tok_idx, F.linear(proj, lora_b[s_idx]))

    _accum_segmented(slot_long, True, ctx_active)
    if parent_slot_long is not None:
        _accum_segmented(parent_slot_long, False, None)
    return out_acc.to(dtype=out_dtype)


@dataclass(frozen=True)
class PromotedPrefixEntry:
    slot_id: int
    long_prefix: tuple[int, ...]
    short_prefix: tuple[int, ...]
    name: str


@dataclass(frozen=True)
class TemplatePrefixEntry:
    slot_id: int
    head_anchor: tuple[int, ...]
    tail_anchor: tuple[int, ...]
    max_var_tokens: int
    short_prefix: tuple[int, ...]
    preserve_var_span: bool
    name: str


class PrefixLoRARegistry:
    def __init__(self, max_slots: int):
        if isinstance(max_slots, bool) or not isinstance(max_slots, int) or max_slots < 0:
            raise ValueError("max_slots must be a non-negative integer")
        self.max_slots = max_slots
        self._by_slot: dict[int, PromotedPrefixEntry] = {}
        self._by_prefix: dict[tuple[int, ...], PromotedPrefixEntry] = {}
        self._sorted_lengths: list[int] = []
        self._templates_by_slot: dict[int, TemplatePrefixEntry] = {}

    def _rebuild_lengths(self) -> None:
        self._sorted_lengths = sorted({len(prefix) for prefix in self._by_prefix}, reverse=True)

    def _validate_slot(self, slot_id: int) -> int:
        if isinstance(slot_id, bool) or not isinstance(slot_id, int):
            raise ValueError("slot_id must be an integer")
        if self.max_slots <= 0 or not (1 <= slot_id <= self.max_slots):
            raise ValueError(f"slot_id must be in [1, {self.max_slots}]")
        return slot_id

    @staticmethod
    def _normalize_tokens(tokens: Sequence[int], label: str) -> tuple[int, ...]:
        out = tuple(tokens)
        if not out or any(isinstance(tok, bool) or not isinstance(tok, int) or tok < 0 for tok in out):
            raise ValueError(f"{label} must be a non-empty sequence of non-negative integer token IDs")
        return out

    def register_promoted_prefix(
        self,
        slot_id: int,
        long_prefix_ids: Sequence[int],
        short_prefix_ids: Sequence[int] = (),
        *,
        name: str = "",
    ) -> PromotedPrefixEntry:
        valid_slot = self._validate_slot(slot_id)
        long_tup = self._normalize_tokens(long_prefix_ids, "long_prefix_ids")
        short_tup = tuple(short_prefix_ids)
        if any(isinstance(tok, bool) or not isinstance(tok, int) or tok < 0 for tok in short_tup):
            raise ValueError("short_prefix_ids must contain non-negative integer token IDs")
        if len(long_tup) <= len(short_tup):
            raise ValueError("long_prefix_ids must be strictly longer than short_prefix_ids")
        existing = self._by_prefix.get(long_tup)
        if existing is not None and existing.slot_id != valid_slot:
            raise ValueError(f"long_prefix_ids already bound to slot {existing.slot_id}")

        self.unregister_slot(valid_slot)
        entry = PromotedPrefixEntry(
            slot_id=valid_slot,
            long_prefix=long_tup,
            short_prefix=short_tup,
            name=str(name),
        )
        self._by_slot[valid_slot] = entry
        self._by_prefix[long_tup] = entry
        self._rebuild_lengths()
        return entry

    def register_template_prefix(
        self,
        slot_id: int,
        head_anchor_ids: Sequence[int],
        tail_anchor_ids: Sequence[int],
        *,
        max_var_tokens: int = 64,
        short_prefix_ids: Sequence[int] = (),
        preserve_var_span: bool = True,
        name: str = "",
    ) -> TemplatePrefixEntry:
        valid_slot = self._validate_slot(slot_id)
        head_tup = self._normalize_tokens(head_anchor_ids, "head_anchor_ids")
        tail_tup = self._normalize_tokens(tail_anchor_ids, "tail_anchor_ids")
        if isinstance(max_var_tokens, bool) or not isinstance(max_var_tokens, int) or max_var_tokens < 0:
            raise ValueError("max_var_tokens must be a non-negative integer")
        short_tup = tuple(short_prefix_ids)
        if any(isinstance(tok, bool) or not isinstance(tok, int) or tok < 0 for tok in short_tup):
            raise ValueError("short_prefix_ids must contain non-negative integer token IDs")
        if len(head_tup) + len(tail_tup) <= len(head_tup) + len(short_tup):
            raise ValueError("tail_anchor_ids must be strictly longer than short_prefix_ids")

        self.unregister_slot(valid_slot)
        entry = TemplatePrefixEntry(
            slot_id=valid_slot,
            head_anchor=head_tup,
            tail_anchor=tail_tup,
            max_var_tokens=max_var_tokens,
            short_prefix=short_tup,
            preserve_var_span=bool(preserve_var_span),
            name=str(name),
        )
        self._templates_by_slot[valid_slot] = entry
        return entry

    def unregister_slot(self, slot_id: int) -> None:
        valid_slot = self._validate_slot(slot_id)
        old_entry = self._by_slot.pop(valid_slot, None)
        if old_entry is not None:
            self._by_prefix.pop(old_entry.long_prefix, None)
            self._rebuild_lengths()
        self._templates_by_slot.pop(valid_slot, None)

    def match_and_rewrite(
        self,
        prompt_token_ids: list[int],
        explicit_slot_id: int = 0,
    ) -> tuple[list[int], int]:
        if isinstance(explicit_slot_id, bool) or not isinstance(explicit_slot_id, int) or explicit_slot_id < 0:
            raise ValueError("explicit_slot_id must be a non-negative integer")
        if explicit_slot_id > 0:
            self._validate_slot(explicit_slot_id)
            return list(prompt_token_ids), explicit_slot_id

        prompt_len = len(prompt_token_ids)
        for cand_len in self._sorted_lengths:
            if prompt_len <= cand_len:
                continue
            head_key = tuple(prompt_token_ids[:cand_len])
            matched = self._by_prefix.get(head_key)
            if matched is not None:
                rewritten = list(matched.short_prefix) + list(prompt_token_ids[cand_len:])
                return rewritten, matched.slot_id

        if self._templates_by_slot:
            ordered_tpls = sorted(
                self._templates_by_slot.values(),
                key=lambda item: len(item.head_anchor) + len(item.tail_anchor),
                reverse=True,
            )
            for tpl in ordered_tpls:
                h_len = len(tpl.head_anchor)
                t_len = len(tpl.tail_anchor)
                if prompt_len <= h_len + t_len:
                    continue
                if tuple(prompt_token_ids[:h_len]) != tpl.head_anchor:
                    continue
                max_v = min(tpl.max_var_tokens, prompt_len - h_len - t_len - 1)
                for var_len in range(max_v + 1):
                    t_start = h_len + var_len
                    t_end = t_start + t_len
                    if tuple(prompt_token_ids[t_start:t_end]) == tpl.tail_anchor:
                        var_part = (
                            list(prompt_token_ids[:t_start]) if tpl.preserve_var_span else []
                        )
                        rewritten = var_part + list(tpl.short_prefix) + list(prompt_token_ids[t_end:])
                        return rewritten, tpl.slot_id

        return list(prompt_token_ids), 0


class LayerH2DLookaheadBarrier:
    """Per-layer async H2D lookahead barrier inspired by MFlashKV (arXiv:2612.11484).

    Coordinates hardware CUDA Event synchronization between the background PCIe H2D stream
    and the foreground compute stream, plus deferred tail-layer DMA dispatch right after
    head-layer base GEMMs saturate GPU SMs.
    """

    __slots__ = ("layer_idx", "pending_event", "deferred_tail_callbacks", "wait_count", "tail_dispatch_count")

    def __init__(self, layer_idx: int):
        self.layer_idx = int(layer_idx)
        self.pending_event = None
        self.deferred_tail_callbacks: list = []
        self.wait_count: int = 0
        self.tail_dispatch_count: int = 0

    def consume_before_compute(self, device: torch.device) -> None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            return
        ev = self.pending_event
        if ev is not None:
            self.pending_event = None
            self.wait_count += 1
            if device.type == "cuda":
                torch.cuda.current_stream(device).wait_event(ev)
        if self.deferred_tail_callbacks:
            callbacks = list(self.deferred_tail_callbacks)
            self.deferred_tail_callbacks.clear()
            for cb in callbacks:
                self.tail_dispatch_count += 1
                cb()


class QKVLoRASlotPool(nn.Module):
    def __init__(
        self,
        max_slots: int,
        rank: int,
        hidden_size: int,
        q_shard_size: int,
        kv_shard_size: int,
        *,
        enable_k_lora: bool = False,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if max_slots <= 0 or rank <= 0:
            raise ValueError("max_slots and rank must be positive integers")
        self.max_slots = int(max_slots)
        self.rank = int(rank)
        self.hidden_size = int(hidden_size)
        self.q_shard_size = int(q_shard_size)
        self.kv_shard_size = int(kv_shard_size)
        self.total_out_size = self.q_shard_size + 2 * self.kv_shard_size
        self.enable_k_lora = bool(enable_k_lora)
        self._h2d_barrier: LayerH2DLookaheadBarrier | None = None
        self._slot_has_rank_pos: list[bool] = [False] * (self.max_slots + 1)

        total_rows = self.max_slots + 1
        self.register_buffer(
            "lora_a_q",
            torch.zeros(total_rows, self.rank, self.hidden_size, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_b_q",
            torch.zeros(total_rows, self.q_shard_size, self.rank, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_a_k",
            torch.zeros(total_rows, self.rank, self.hidden_size, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_b_k",
            torch.zeros(total_rows, self.kv_shard_size, self.rank, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_a_v",
            torch.zeros(total_rows, self.rank, self.hidden_size, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_b_v",
            torch.zeros(total_rows, self.kv_shard_size, self.rank, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_rank_pos",
            torch.zeros(total_rows, self.rank, dtype=torch.long, device=device),
            persistent=False,
        )

    def _check_slot(self, slot_id: int) -> int:
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or not (1 <= slot_id <= self.max_slots):
            raise ValueError(f"slot_id must be in [1, {self.max_slots}]; slot 0 is immutable sentinel")
        return slot_id

    @torch.no_grad()
    def ensure_rank_capacity(self, required_rank: int) -> bool:
        req = int(required_rank)
        if req <= 0:
            raise ValueError("required_rank must be positive")
        if req <= self.rank:
            return False
        old_r = self.rank
        new_r = max(req, old_r * 2)
        total_rows = self.max_slots + 1
        dt = self.lora_a_q.dtype
        dev = self.lora_a_q.device

        new_aq = torch.zeros(total_rows, new_r, self.hidden_size, dtype=dt, device=dev)
        new_bq = torch.zeros(total_rows, self.q_shard_size, new_r, dtype=dt, device=dev)
        new_ak = torch.zeros(total_rows, new_r, self.hidden_size, dtype=dt, device=dev)
        new_bk = torch.zeros(total_rows, self.kv_shard_size, new_r, dtype=dt, device=dev)
        new_av = torch.zeros(total_rows, new_r, self.hidden_size, dtype=dt, device=dev)
        new_bv = torch.zeros(total_rows, self.kv_shard_size, new_r, dtype=dt, device=dev)
        new_pos = torch.zeros(total_rows, new_r, dtype=torch.long, device=dev)

        new_aq[:, :old_r].copy_(self.lora_a_q)
        new_bq[:, :, :old_r].copy_(self.lora_b_q)
        new_ak[:, :old_r].copy_(self.lora_a_k)
        new_bk[:, :, :old_r].copy_(self.lora_b_k)
        new_av[:, :old_r].copy_(self.lora_a_v)
        new_bv[:, :, :old_r].copy_(self.lora_b_v)
        new_pos[:, :old_r].copy_(self.lora_rank_pos)

        self.lora_a_q = new_aq
        self.lora_b_q = new_bq
        self.lora_a_k = new_ak
        self.lora_b_k = new_bk
        self.lora_a_v = new_av
        self.lora_b_v = new_bv
        self.lora_rank_pos = new_pos
        self.rank = new_r
        return True

    @torch.no_grad()
    def load_slot(
        self,
        slot_id: int,
        a_q: torch.Tensor,
        b_q: torch.Tensor,
        a_v: torch.Tensor,
        b_v: torch.Tensor,
        *,
        a_k: torch.Tensor | None = None,
        b_k: torch.Tensor | None = None,
        scale: float = 2.0,
        rank_positions: Sequence[int] | torch.Tensor | None = None,
    ) -> bool:
        valid_slot = self._check_slot(slot_id)
        r_in = int(a_q.shape[0])
        if r_in < 1:
            raise ValueError("Adapter rank must be >= 1")
        expanded = self.ensure_rank_capacity(r_in)
        if tuple(a_q.shape) != (r_in, self.hidden_size) or tuple(b_q.shape) != (self.q_shard_size, r_in):
            raise ValueError("Q LoRA tensor shape mismatch")
        if tuple(a_v.shape) != (r_in, self.hidden_size) or tuple(b_v.shape) != (self.kv_shard_size, r_in):
            raise ValueError("V LoRA tensor shape mismatch")
        if (a_k is None) != (b_k is None):
            raise ValueError("a_k and b_k must both be provided or both be None")
        if a_k is not None and (tuple(a_k.shape) != (r_in, self.hidden_size) or tuple(b_k.shape) != (self.kv_shard_size, r_in)):
            raise ValueError("K LoRA tensor shape mismatch")

        target_dtype = self.lora_a_q.dtype
        target_dev = self.lora_a_q.device
        self.clear_slot(valid_slot)
        self.lora_a_q[valid_slot, :r_in].copy_(a_q.to(device=target_dev, dtype=target_dtype))
        self.lora_b_q[valid_slot, :, :r_in].copy_((b_q.float() * float(scale)).to(device=target_dev, dtype=target_dtype))
        if a_k is not None and b_k is not None:
            self.enable_k_lora = True
            self.lora_a_k[valid_slot, :r_in].copy_(a_k.to(device=target_dev, dtype=target_dtype))
            self.lora_b_k[valid_slot, :, :r_in].copy_((b_k.float() * float(scale)).to(device=target_dev, dtype=target_dtype))
        self.lora_a_v[valid_slot, :r_in].copy_(a_v.to(device=target_dev, dtype=target_dtype))
        self.lora_b_v[valid_slot, :, :r_in].copy_((b_v.float() * float(scale)).to(device=target_dev, dtype=target_dtype))
        if rank_positions is not None:
            pos_t = torch.as_tensor(rank_positions, dtype=torch.long, device=target_dev)
            if tuple(pos_t.shape) != (r_in,):
                raise ValueError("rank_positions length must equal adapter rank")
            self.lora_rank_pos[valid_slot, :r_in].copy_(pos_t)
            self._slot_has_rank_pos[valid_slot] = True
        self.lora_a_q[0].zero_()
        self.lora_b_q[0].zero_()
        self.lora_a_k[0].zero_()
        self.lora_b_k[0].zero_()
        self.lora_a_v[0].zero_()
        self.lora_b_v[0].zero_()
        self.lora_rank_pos[0].zero_()
        return expanded

    @torch.no_grad()
    def clear_slot(self, slot_id: int) -> None:
        valid_slot = self._check_slot(slot_id)
        self.lora_a_q[valid_slot].zero_()
        self.lora_b_q[valid_slot].zero_()
        self.lora_a_k[valid_slot].zero_()
        self.lora_b_k[valid_slot].zero_()
        self.lora_a_v[valid_slot].zero_()
        self.lora_b_v[valid_slot].zero_()
        self.lora_rank_pos[valid_slot].zero_()
        self._slot_has_rank_pos[valid_slot] = False

    @torch.no_grad()
    def load_prescaled_bf16_fast(
        self,
        slot_id: int,
        a_q_pin: torch.Tensor,
        b_q_pin: torch.Tensor,
        a_v_pin: torch.Tensor,
        b_v_pin: torch.Tensor,
        rank_positions_pin: torch.Tensor | None = None,
        a_k_pin: torch.Tensor | None = None,
        b_k_pin: torch.Tensor | None = None,
    ) -> bool:
        valid_slot = self._check_slot(slot_id)
        r_in = int(a_q_pin.shape[0])
        expanded = self.ensure_rank_capacity(r_in)
        self.lora_a_q[valid_slot, :r_in].copy_(a_q_pin, non_blocking=True)
        self.lora_b_q[valid_slot, :, :r_in].copy_(b_q_pin, non_blocking=True)
        self.lora_a_v[valid_slot, :r_in].copy_(a_v_pin, non_blocking=True)
        self.lora_b_v[valid_slot, :, :r_in].copy_(b_v_pin, non_blocking=True)
        if r_in < self.rank:
            self.lora_a_q[valid_slot, r_in:].zero_()
            self.lora_b_q[valid_slot, :, r_in:].zero_()
            self.lora_a_v[valid_slot, r_in:].zero_()
            self.lora_b_v[valid_slot, :, r_in:].zero_()
        if a_k_pin is not None and b_k_pin is not None:
            self.enable_k_lora = True
            self.lora_a_k[valid_slot, :r_in].copy_(a_k_pin, non_blocking=True)
            self.lora_b_k[valid_slot, :, :r_in].copy_(b_k_pin, non_blocking=True)
            if r_in < self.rank:
                self.lora_a_k[valid_slot, r_in:].zero_()
                self.lora_b_k[valid_slot, :, r_in:].zero_()
        elif self.enable_k_lora:
            self.lora_a_k[valid_slot].zero_()
            self.lora_b_k[valid_slot].zero_()
        if rank_positions_pin is not None:
            self.lora_rank_pos[valid_slot, :r_in].copy_(rank_positions_pin, non_blocking=True)
            if r_in < self.rank:
                self.lora_rank_pos[valid_slot, r_in:].zero_()
            self._slot_has_rank_pos[valid_slot] = True
        elif self._slot_has_rank_pos[valid_slot]:
            self.lora_rank_pos[valid_slot].zero_()
            self._slot_has_rank_pos[valid_slot] = False
        return expanded

    def apply(
        self,
        x: torch.Tensor,
        base_qkv: torch.Tensor,
        slot_ids: torch.Tensor,
        parent_slot_ids: torch.Tensor | None = None,
        token_max_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._h2d_barrier is not None:
            self._h2d_barrier.consume_before_compute(x.device)
        orig_out_shape = base_qkv.shape
        x_flat = x.reshape(-1, self.hidden_size)
        out_flat = base_qkv.reshape(-1, self.total_out_size)
        num_tokens = x_flat.shape[0]
        slot_long = slot_ids[:num_tokens].to(device=x_flat.device, dtype=torch.long)
        pslot_long = (
            parent_slot_ids[:num_tokens].to(device=x_flat.device, dtype=torch.long)
            if parent_slot_ids is not None
            else None
        )

        dq = _fused_multislot_lora_delta(
            x_flat,
            self.lora_a_q,
            self.lora_b_q,
            slot_long,
            pslot_long,
            out_flat.dtype,
            rank_pos=self.lora_rank_pos,
            token_max_pos=token_max_pos,
        )
        dv = _fused_multislot_lora_delta(
            x_flat,
            self.lora_a_v,
            self.lora_b_v,
            slot_long,
            pslot_long,
            out_flat.dtype,
            rank_pos=self.lora_rank_pos,
            token_max_pos=token_max_pos,
        )

        v_offset = self.q_shard_size + self.kv_shard_size
        out_q = out_flat[:, :self.q_shard_size] + dq
        out_k = out_flat[:, self.q_shard_size:v_offset]
        if self.enable_k_lora:
            dk = _fused_multislot_lora_delta(
                x_flat,
                self.lora_a_k,
                self.lora_b_k,
                slot_long,
                pslot_long,
                out_flat.dtype,
                rank_pos=self.lora_rank_pos,
                token_max_pos=token_max_pos,
            )
            out_k = out_k + dk
        out_v = out_flat[:, v_offset:] + dv
        merged = torch.cat((out_q, out_k, out_v), dim=-1)
        return merged.reshape(orig_out_shape)


class GateUpLoRASlotPool(nn.Module):
    def __init__(
        self,
        max_slots: int,
        rank: int,
        hidden_size: int,
        gate_shard_size: int,
        up_shard_size: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if max_slots <= 0 or rank <= 0:
            raise ValueError("max_slots and rank must be positive integers")
        self.max_slots = int(max_slots)
        self.rank = int(rank)
        self.hidden_size = int(hidden_size)
        self.gate_shard_size = int(gate_shard_size)
        self.up_shard_size = int(up_shard_size)
        self.total_out_size = self.gate_shard_size + self.up_shard_size
        self._h2d_barrier: LayerH2DLookaheadBarrier | None = None
        self._slot_has_rank_pos: list[bool] = [False] * (self.max_slots + 1)

        total_rows = self.max_slots + 1
        self.register_buffer("lora_a_gate", torch.zeros(total_rows, self.rank, self.hidden_size, dtype=dtype, device=device), persistent=False)
        self.register_buffer("lora_b_gate", torch.zeros(total_rows, self.gate_shard_size, self.rank, dtype=dtype, device=device), persistent=False)
        self.register_buffer("lora_a_up", torch.zeros(total_rows, self.rank, self.hidden_size, dtype=dtype, device=device), persistent=False)
        self.register_buffer("lora_b_up", torch.zeros(total_rows, self.up_shard_size, self.rank, dtype=dtype, device=device), persistent=False)
        self.register_buffer("lora_rank_pos", torch.zeros(total_rows, self.rank, dtype=torch.long, device=device), persistent=False)

    def _check_slot(self, slot_id: int) -> int:
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or not (1 <= slot_id <= self.max_slots):
            raise ValueError(f"slot_id must be in [1, {self.max_slots}]; slot 0 is immutable sentinel")
        return slot_id

    @torch.no_grad()
    def ensure_rank_capacity(self, required_rank: int) -> bool:
        req = int(required_rank)
        if req <= self.rank:
            return False
        old_r = self.rank
        new_r = max(req, old_r * 2)
        total_rows = self.max_slots + 1
        dt = self.lora_a_gate.dtype
        dev = self.lora_a_gate.device
        nag = torch.zeros(total_rows, new_r, self.hidden_size, dtype=dt, device=dev)
        nbg = torch.zeros(total_rows, self.gate_shard_size, new_r, dtype=dt, device=dev)
        nau = torch.zeros(total_rows, new_r, self.hidden_size, dtype=dt, device=dev)
        nbu = torch.zeros(total_rows, self.up_shard_size, new_r, dtype=dt, device=dev)
        npos = torch.zeros(total_rows, new_r, dtype=torch.long, device=dev)
        nag[:, :old_r].copy_(self.lora_a_gate)
        nbg[:, :, :old_r].copy_(self.lora_b_gate)
        nau[:, :old_r].copy_(self.lora_a_up)
        nbu[:, :, :old_r].copy_(self.lora_b_up)
        npos[:, :old_r].copy_(self.lora_rank_pos)
        self.lora_a_gate, self.lora_b_gate = nag, nbg
        self.lora_a_up, self.lora_b_up = nau, nbu
        self.lora_rank_pos = npos
        self.rank = new_r
        return True

    @torch.no_grad()
    def clear_slot(self, slot_id: int) -> None:
        valid_slot = self._check_slot(slot_id)
        self.lora_a_gate[valid_slot].zero_()
        self.lora_b_gate[valid_slot].zero_()
        self.lora_a_up[valid_slot].zero_()
        self.lora_b_up[valid_slot].zero_()
        self.lora_rank_pos[valid_slot].zero_()
        self._slot_has_rank_pos[valid_slot] = False

    @torch.no_grad()
    def load_prescaled_bf16_fast(
        self,
        slot_id: int,
        a_gate_pin: torch.Tensor,
        b_gate_pin: torch.Tensor,
        a_up_pin: torch.Tensor,
        b_up_pin: torch.Tensor,
        rank_positions_pin: torch.Tensor | None = None,
    ) -> bool:
        valid_slot = self._check_slot(slot_id)
        r_in = int(a_gate_pin.shape[0])
        expanded = self.ensure_rank_capacity(r_in)
        self.lora_a_gate[valid_slot, :r_in].copy_(a_gate_pin, non_blocking=True)
        self.lora_b_gate[valid_slot, :, :r_in].copy_(b_gate_pin, non_blocking=True)
        self.lora_a_up[valid_slot, :r_in].copy_(a_up_pin, non_blocking=True)
        self.lora_b_up[valid_slot, :, :r_in].copy_(b_up_pin, non_blocking=True)
        if r_in < self.rank:
            self.lora_a_gate[valid_slot, r_in:].zero_()
            self.lora_b_gate[valid_slot, :, r_in:].zero_()
            self.lora_a_up[valid_slot, r_in:].zero_()
            self.lora_b_up[valid_slot, :, r_in:].zero_()
        if rank_positions_pin is not None:
            self.lora_rank_pos[valid_slot, :r_in].copy_(rank_positions_pin, non_blocking=True)
            if r_in < self.rank:
                self.lora_rank_pos[valid_slot, r_in:].zero_()
            self._slot_has_rank_pos[valid_slot] = True
        elif self._slot_has_rank_pos[valid_slot]:
            self.lora_rank_pos[valid_slot].zero_()
            self._slot_has_rank_pos[valid_slot] = False
        return expanded

    @torch.no_grad()
    def load_slot(
        self,
        slot_id: int,
        a_gate: torch.Tensor,
        b_gate: torch.Tensor,
        a_up: torch.Tensor,
        b_up: torch.Tensor,
        *,
        scale: float = 2.0,
        rank_positions: Sequence[int] | torch.Tensor | None = None,
    ) -> bool:
        valid_slot = self._check_slot(slot_id)
        r_in = int(a_gate.shape[0])
        expanded = self.ensure_rank_capacity(r_in)
        target_dtype = self.lora_a_gate.dtype
        target_dev = self.lora_a_gate.device
        self.clear_slot(valid_slot)
        self.lora_a_gate[valid_slot, :r_in].copy_(a_gate.to(device=target_dev, dtype=target_dtype))
        self.lora_b_gate[valid_slot, :, :r_in].copy_((b_gate.float() * float(scale)).to(device=target_dev, dtype=target_dtype))
        self.lora_a_up[valid_slot, :r_in].copy_(a_up.to(device=target_dev, dtype=target_dtype))
        self.lora_b_up[valid_slot, :, :r_in].copy_((b_up.float() * float(scale)).to(device=target_dev, dtype=target_dtype))
        if rank_positions is not None:
            pos_t = torch.as_tensor(rank_positions, dtype=torch.long, device=target_dev)
            self.lora_rank_pos[valid_slot, :r_in].copy_(pos_t)
            self._slot_has_rank_pos[valid_slot] = True
        self.lora_a_gate[0].zero_()
        self.lora_b_gate[0].zero_()
        self.lora_a_up[0].zero_()
        self.lora_b_up[0].zero_()
        self.lora_rank_pos[0].zero_()
        return expanded

    def apply(
        self,
        x: torch.Tensor,
        base_gate_up: torch.Tensor,
        slot_ids: torch.Tensor,
        parent_slot_ids: torch.Tensor | None = None,
        token_max_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._h2d_barrier is not None:
            self._h2d_barrier.consume_before_compute(x.device)
        orig_out_shape = base_gate_up.shape
        x_flat = x.reshape(-1, self.hidden_size)
        out_flat = base_gate_up.reshape(-1, self.total_out_size)
        num_tokens = x_flat.shape[0]
        slot_long = slot_ids[:num_tokens].to(device=x_flat.device, dtype=torch.long)
        pslot_long = parent_slot_ids[:num_tokens].to(device=x_flat.device, dtype=torch.long) if parent_slot_ids is not None else None
        dg = _fused_multislot_lora_delta(
            x_flat, self.lora_a_gate, self.lora_b_gate, slot_long, pslot_long, out_flat.dtype,
            rank_pos=self.lora_rank_pos, token_max_pos=token_max_pos,
        )
        du = _fused_multislot_lora_delta(
            x_flat, self.lora_a_up, self.lora_b_up, slot_long, pslot_long, out_flat.dtype,
            rank_pos=self.lora_rank_pos, token_max_pos=token_max_pos,
        )
        out_g = out_flat[:, :self.gate_shard_size] + dg
        out_u = out_flat[:, self.gate_shard_size:] + du
        return torch.cat((out_g, out_u), dim=-1).reshape(orig_out_shape)


class LinearLoRASlotPool(nn.Module):
    def __init__(
        self,
        max_slots: int,
        rank: int,
        in_features: int,
        out_features: int,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if max_slots <= 0 or rank <= 0:
            raise ValueError("max_slots and rank must be positive integers")
        self.max_slots = int(max_slots)
        self.rank = int(rank)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self._h2d_barrier: LayerH2DLookaheadBarrier | None = None
        self._slot_has_rank_pos: list[bool] = [False] * (self.max_slots + 1)

        total_rows = self.max_slots + 1
        self.register_buffer(
            "lora_a",
            torch.zeros(total_rows, self.rank, self.in_features, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_b",
            torch.zeros(total_rows, self.out_features, self.rank, dtype=dtype, device=device),
            persistent=False,
        )
        self.register_buffer(
            "lora_rank_pos",
            torch.zeros(total_rows, self.rank, dtype=torch.long, device=device),
            persistent=False,
        )

    def _check_slot(self, slot_id: int) -> int:
        if isinstance(slot_id, bool) or not isinstance(slot_id, int) or not (1 <= slot_id <= self.max_slots):
            raise ValueError(f"slot_id must be in [1, {self.max_slots}]; slot 0 is immutable sentinel")
        return slot_id

    @torch.no_grad()
    def ensure_rank_capacity(self, required_rank: int) -> bool:
        req = int(required_rank)
        if req <= 0:
            raise ValueError("required_rank must be positive")
        if req <= self.rank:
            return False
        old_r = self.rank
        new_r = max(req, old_r * 2)
        total_rows = self.max_slots + 1
        dt = self.lora_a.dtype
        dev = self.lora_a.device

        new_a = torch.zeros(total_rows, new_r, self.in_features, dtype=dt, device=dev)
        new_b = torch.zeros(total_rows, self.out_features, new_r, dtype=dt, device=dev)
        new_pos = torch.zeros(total_rows, new_r, dtype=torch.long, device=dev)
        new_a[:, :old_r].copy_(self.lora_a)
        new_b[:, :, :old_r].copy_(self.lora_b)
        new_pos[:, :old_r].copy_(self.lora_rank_pos)

        self.lora_a = new_a
        self.lora_b = new_b
        self.lora_rank_pos = new_pos
        self.rank = new_r
        return True

    @torch.no_grad()
    def load_slot(
        self,
        slot_id: int,
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        *,
        scale: float = 2.0,
        rank_positions: Sequence[int] | torch.Tensor | None = None,
    ) -> bool:
        valid_slot = self._check_slot(slot_id)
        r_in = int(mat_a.shape[0])
        if r_in < 1:
            raise ValueError("Adapter rank must be >= 1")
        expanded = self.ensure_rank_capacity(r_in)
        if tuple(mat_a.shape) != (r_in, self.in_features) or tuple(mat_b.shape) != (self.out_features, r_in):
            raise ValueError("Linear LoRA tensor shape mismatch")

        target_dtype = self.lora_a.dtype
        target_dev = self.lora_a.device
        self.clear_slot(valid_slot)
        self.lora_a[valid_slot, :r_in].copy_(mat_a.to(device=target_dev, dtype=target_dtype))
        self.lora_b[valid_slot, :, :r_in].copy_((mat_b.float() * float(scale)).to(device=target_dev, dtype=target_dtype))
        if rank_positions is not None:
            pos_t = torch.as_tensor(rank_positions, dtype=torch.long, device=target_dev)
            if tuple(pos_t.shape) != (r_in,):
                raise ValueError("rank_positions length must equal adapter rank")
            self.lora_rank_pos[valid_slot, :r_in].copy_(pos_t)
            self._slot_has_rank_pos[valid_slot] = True
        self.lora_a[0].zero_()
        self.lora_b[0].zero_()
        self.lora_rank_pos[0].zero_()
        return expanded

    @torch.no_grad()
    def clear_slot(self, slot_id: int) -> None:
        valid_slot = self._check_slot(slot_id)
        self.lora_a[valid_slot].zero_()
        self.lora_b[valid_slot].zero_()
        self.lora_rank_pos[valid_slot].zero_()
        self._slot_has_rank_pos[valid_slot] = False

    @torch.no_grad()
    def load_prescaled_bf16_fast(
        self,
        slot_id: int,
        a_pin: torch.Tensor,
        b_pin: torch.Tensor,
        rank_positions_pin: torch.Tensor | None = None,
    ) -> bool:
        valid_slot = self._check_slot(slot_id)
        r_in = int(a_pin.shape[0])
        expanded = self.ensure_rank_capacity(r_in)
        self.lora_a[valid_slot, :r_in].copy_(a_pin, non_blocking=True)
        self.lora_b[valid_slot, :, :r_in].copy_(b_pin, non_blocking=True)
        if r_in < self.rank:
            self.lora_a[valid_slot, r_in:].zero_()
            self.lora_b[valid_slot, :, r_in:].zero_()
        if rank_positions_pin is not None:
            self.lora_rank_pos[valid_slot, :r_in].copy_(rank_positions_pin, non_blocking=True)
            if r_in < self.rank:
                self.lora_rank_pos[valid_slot, r_in:].zero_()
            self._slot_has_rank_pos[valid_slot] = True
        elif self._slot_has_rank_pos[valid_slot]:
            self.lora_rank_pos[valid_slot].zero_()
            self._slot_has_rank_pos[valid_slot] = False
        return expanded

    def apply(
        self,
        x: torch.Tensor,
        base_out: torch.Tensor,
        slot_ids: torch.Tensor,
        parent_slot_ids: torch.Tensor | None = None,
        token_max_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._h2d_barrier is not None:
            self._h2d_barrier.consume_before_compute(x.device)
        orig_out_shape = base_out.shape
        x_flat = x.reshape(-1, self.in_features)
        out_flat = base_out.reshape(-1, self.out_features)
        num_tokens = x_flat.shape[0]
        slot_long = slot_ids[:num_tokens].to(device=x_flat.device, dtype=torch.long)
        pslot_long = (
            parent_slot_ids[:num_tokens].to(device=x_flat.device, dtype=torch.long)
            if parent_slot_ids is not None
            else None
        )
        delta = _fused_multislot_lora_delta(
            x_flat,
            self.lora_a,
            self.lora_b,
            slot_long,
            pslot_long,
            out_flat.dtype,
            rank_pos=self.lora_rank_pos,
            token_max_pos=token_max_pos,
        )
        return (out_flat + delta).reshape(orig_out_shape)


def _discover_qkv_modules(model: nn.Module) -> list[tuple[int, nn.Module]]:
    discovered: list[tuple[int, nn.Module]] = []
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.qkv_proj$")
    for mod_name, mod_obj in model.named_modules():
        matched = pattern.search(mod_name)
        if matched is not None:
            discovered.append((int(matched.group(1)), mod_obj))
    discovered.sort(key=lambda pair: pair[0])
    if not discovered:
        raise ValueError("no layers.{idx}.self_attn.qkv_proj modules found on model")
    expected_indices = list(range(len(discovered)))
    if [idx for idx, _ in discovered] != expected_indices:
        raise ValueError("non-contiguous layer indices in discovered qkv_proj modules")
    return discovered


def _discover_mlp_down_modules(model: nn.Module) -> dict[int, nn.Module]:
    discovered: dict[int, nn.Module] = {}
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.down_proj$")
    for mod_name, mod_obj in model.named_modules():
        matched = pattern.search(mod_name)
        if matched is not None:
            discovered[int(matched.group(1))] = mod_obj
    return discovered


def _discover_o_proj_modules(model: nn.Module) -> dict[int, nn.Module]:
    discovered: dict[int, nn.Module] = {}
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.self_attn\.o_proj$")
    for mod_name, mod_obj in model.named_modules():
        matched = pattern.search(mod_name)
        if matched is not None:
            discovered[int(matched.group(1))] = mod_obj
    return discovered


def _discover_gate_up_modules(model: nn.Module) -> dict[int, nn.Module]:
    discovered: dict[int, nn.Module] = {}
    pattern = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.gate_up_proj$")
    for mod_name, mod_obj in model.named_modules():
        matched = pattern.search(mod_name)
        if matched is not None:
            discovered[int(matched.group(1))] = mod_obj
    return discovered


def install_qkv_lora_pools(model: nn.Module, max_slots: int, rank: int, *, enable_k_lora: bool = False) -> int:
    discovered = _discover_qkv_modules(model)
    for _layer_idx, qkv_mod in discovered:
        weight_param = qkv_mod.weight
        q_shard = int(qkv_mod.num_heads * qkv_mod.head_size)
        kv_shard = int(qkv_mod.num_kv_heads * qkv_mod.head_size)
        hidden_sz = int(weight_param.shape[1])
        qkv_mod.qkv_lora_pool = QKVLoRASlotPool(
            max_slots=max_slots,
            rank=rank,
            hidden_size=hidden_sz,
            q_shard_size=q_shard,
            kv_shard_size=kv_shard,
            enable_k_lora=enable_k_lora,
            dtype=weight_param.dtype,
            device=weight_param.device,
        )
    return len(discovered)


def install_mlp_down_lora_pools(model: nn.Module, max_slots: int, rank: int) -> int:
    down_map = _discover_mlp_down_modules(model)
    if not down_map:
        raise ValueError("no layers.{idx}.mlp.down_proj modules found on model")
    for _layer_idx, down_mod in sorted(down_map.items()):
        w_param = down_mod.weight
        out_sz = int(w_param.shape[0])
        in_shard_sz = int(w_param.shape[1])
        down_mod.mlp_lora_pool = LinearLoRASlotPool(
            max_slots=max_slots,
            rank=rank,
            in_features=in_shard_sz,
            out_features=out_sz,
            dtype=w_param.dtype,
            device=w_param.device,
        )
    return len(down_map)


def install_full_7module_lora_pools(model: nn.Module, max_slots: int, rank: int) -> int:
    for _layer_idx, qkv_mod in _discover_qkv_modules(model):
        pool = getattr(qkv_mod, "qkv_lora_pool", None)
        if pool is not None:
            pool.enable_k_lora = True
    o_map = _discover_o_proj_modules(model)
    for _layer_idx, o_mod in sorted(o_map.items()):
        w_p = o_mod.weight
        o_mod.mlp_lora_pool = LinearLoRASlotPool(
            max_slots=max_slots,
            rank=rank,
            in_features=int(w_p.shape[1]),
            out_features=int(w_p.shape[0]),
            dtype=w_p.dtype,
            device=w_p.device,
        )
    gu_map = _discover_gate_up_modules(model)
    for _layer_idx, gu_mod in sorted(gu_map.items()):
        w_p = gu_mod.weight
        loc_sizes = getattr(gu_mod, "local_output_sizes", None)
        if loc_sizes is not None and len(loc_sizes) == 2:
            g_sh, u_sh = int(loc_sizes[0]), int(loc_sizes[1])
        else:
            half = int(w_p.shape[0]) // 2
            g_sh, u_sh = half, half
        gu_mod.gate_up_lora_pool = GateUpLoRASlotPool(
            max_slots=max_slots,
            rank=rank,
            hidden_size=int(w_p.shape[1]),
            gate_shard_size=g_sh,
            up_shard_size=u_sh,
            dtype=w_p.dtype,
            device=w_p.device,
        )
    down_map = _discover_mlp_down_modules(model)
    if down_map and getattr(next(iter(down_map.values())), "mlp_lora_pool", None) is None:
        install_mlp_down_lora_pools(model, max_slots, rank)
    return len(gu_map)


@torch.no_grad()
def load_hf_lora_into_tinyvllm_slot(
    model: nn.Module,
    slot_id: int,
    adapter_tensors: dict[str, torch.Tensor],
    *,
    alpha: float = 16.0,
    rank: int = 8,
    rank_positions: Sequence[int] | torch.Tensor | None = None,
) -> dict[str, int]:
    discovered = _discover_qkv_modules(model)
    down_map = _discover_mlp_down_modules(model)
    o_map = _discover_o_proj_modules(model)
    gu_map = _discover_gate_up_modules(model)
    scale = float(alpha) / float(rank)
    loaded_bytes = 0
    mlp_layers_loaded = 0
    any_rank_expanded = False

    for layer_idx, qkv_mod in discovered:
        pool = getattr(qkv_mod, "qkv_lora_pool", None)
        if pool is None:
            raise ValueError("install_qkv_lora_pools must be called before loading slots")
        q_pref = f"model.layers.{layer_idx}.self_attn.q_proj"
        k_pref = f"model.layers.{layer_idx}.self_attn.k_proj"
        v_pref = f"model.layers.{layer_idx}.self_attn.v_proj"
        a_q = adapter_tensors[f"{q_pref}.adapter_a"]
        b_q_full = adapter_tensors[f"{q_pref}.adapter_b"]
        a_v = adapter_tensors[f"{v_pref}.adapter_a"]
        b_v_full = adapter_tensors[f"{v_pref}.adapter_b"]

        tp_size = int(getattr(qkv_mod, "tp_size", 1))
        tp_rank = int(getattr(qkv_mod, "tp_rank", 0))
        b_q_shard = b_q_full.chunk(tp_size, dim=0)[tp_rank]
        b_v_shard = b_v_full.chunk(tp_size, dim=0)[tp_rank]

        a_k_opt = adapter_tensors.get(f"{k_pref}.adapter_a")
        b_k_full_opt = adapter_tensors.get(f"{k_pref}.adapter_b")
        b_k_shard = b_k_full_opt.chunk(tp_size, dim=0)[tp_rank] if b_k_full_opt is not None else None

        if pool.load_slot(
            slot_id, a_q, b_q_shard, a_v, b_v_shard,
            a_k=a_k_opt, b_k=b_k_shard, scale=scale, rank_positions=rank_positions
        ):
            any_rank_expanded = True
        k_elems = (a_k_opt.numel() + b_k_shard.numel()) if (a_k_opt is not None and b_k_shard is not None) else 0
        loaded_bytes += (
            (a_q.numel() + b_q_shard.numel() + a_v.numel() + b_v_shard.numel() + k_elems)
            * pool.lora_a_q.element_size()
        )

        o_mod = o_map.get(layer_idx)
        if o_mod is not None:
            o_pool = getattr(o_mod, "mlp_lora_pool", None)
            if o_pool is not None:
                o_pref = f"model.layers.{layer_idx}.self_attn.o_proj"
                a_o_k, b_o_k = f"{o_pref}.adapter_a", f"{o_pref}.adapter_b"
                if a_o_k in adapter_tensors and b_o_k in adapter_tensors:
                    a_o_sh = adapter_tensors[a_o_k].chunk(int(getattr(o_mod, "tp_size", 1)), dim=1)[int(getattr(o_mod, "tp_rank", 0))]
                    b_o = adapter_tensors[b_o_k]
                    if o_pool.load_slot(slot_id, a_o_sh, b_o, scale=scale, rank_positions=rank_positions):
                        any_rank_expanded = True
                    loaded_bytes += (a_o_sh.numel() + b_o.numel()) * o_pool.lora_a.element_size()
                else:
                    o_pool.clear_slot(slot_id)

        gu_mod = gu_map.get(layer_idx)
        if gu_mod is not None:
            gu_pool = getattr(gu_mod, "gate_up_lora_pool", None)
            if gu_pool is not None:
                g_pref = f"model.layers.{layer_idx}.mlp.gate_proj"
                u_pref = f"model.layers.{layer_idx}.mlp.up_proj"
                if f"{g_pref}.adapter_a" in adapter_tensors and f"{u_pref}.adapter_a" in adapter_tensors:
                    gu_tp = int(getattr(gu_mod, "tp_size", 1))
                    gu_rk = int(getattr(gu_mod, "tp_rank", 0))
                    ag = adapter_tensors[f"{g_pref}.adapter_a"]
                    bg_sh = adapter_tensors[f"{g_pref}.adapter_b"].chunk(gu_tp, dim=0)[gu_rk]
                    au = adapter_tensors[f"{u_pref}.adapter_a"]
                    bu_sh = adapter_tensors[f"{u_pref}.adapter_b"].chunk(gu_tp, dim=0)[gu_rk]
                    if gu_pool.load_slot(slot_id, ag, bg_sh, au, bu_sh, scale=scale, rank_positions=rank_positions):
                        any_rank_expanded = True
                    loaded_bytes += (ag.numel() + bg_sh.numel() + au.numel() + bu_sh.numel()) * gu_pool.lora_a_gate.element_size()
                else:
                    gu_pool.clear_slot(slot_id)

        down_mod = down_map.get(layer_idx)
        if down_mod is not None:
            mlp_pool = getattr(down_mod, "mlp_lora_pool", None)
            if mlp_pool is not None:
                d_pref = f"model.layers.{layer_idx}.mlp.down_proj"
                a_d_key = f"{d_pref}.adapter_a"
                b_d_key = f"{d_pref}.adapter_b"
                if a_d_key in adapter_tensors and b_d_key in adapter_tensors:
                    a_d_full = adapter_tensors[a_d_key]
                    b_d = adapter_tensors[b_d_key]
                    d_tp_size = int(getattr(down_mod, "tp_size", 1))
                    d_tp_rank = int(getattr(down_mod, "tp_rank", 0))
                    a_d_shard = a_d_full.chunk(d_tp_size, dim=1)[d_tp_rank]
                    if mlp_pool.load_slot(slot_id, a_d_shard, b_d, scale=scale, rank_positions=rank_positions):
                        any_rank_expanded = True
                    loaded_bytes += (a_d_shard.numel() + b_d.numel()) * mlp_pool.lora_a.element_size()
                    mlp_layers_loaded += 1
                else:
                    mlp_pool.clear_slot(slot_id)

    return {
        "slot_id": int(slot_id),
        "layers_loaded": len(discovered),
        "mlp_layers_loaded": mlp_layers_loaded,
        "slot_resident_bytes": loaded_bytes,
        "rank_expanded": any_rank_expanded,
    }


@torch.no_grad()
def append_adapter_rank_slice(
    base_adapter: dict[str, torch.Tensor],
    *,
    base_alpha: float,
    base_rank: int,
    new_slice: dict[str, torch.Tensor],
    slice_alpha: float,
    slice_rank: int,
    base_rank_positions: Sequence[int] | None = None,
    slice_position: int = 0,
) -> dict:
    total_rank = int(base_rank) + int(slice_rank)
    target_scale = 2.0
    total_alpha = target_scale * float(total_rank)
    base_factor = (float(base_alpha) / float(base_rank)) / target_scale
    slice_factor = (float(slice_alpha) / float(slice_rank)) / target_scale

    prev_pos = [int(v) for v in base_rank_positions] if base_rank_positions is not None else [0] * int(base_rank)
    if len(prev_pos) != int(base_rank):
        raise ValueError("base_rank_positions length must match base_rank")
    merged_pos = prev_pos + [int(slice_position)] * int(slice_rank)

    merged: dict[str, torch.Tensor] = {}
    prefixes = sorted({k.rsplit(".", 1)[0] for k in base_adapter.keys()})
    for pref in prefixes:
        a_base = base_adapter[f"{pref}.adapter_a"].detach().float()
        b_base = base_adapter[f"{pref}.adapter_b"].detach().float() * base_factor
        a_sl = new_slice[f"{pref}.adapter_a"].detach().float()
        b_sl = new_slice[f"{pref}.adapter_b"].detach().float() * slice_factor
        merged[f"{pref}.adapter_a"] = torch.cat([a_base, a_sl], dim=0).contiguous()
        merged[f"{pref}.adapter_b"] = torch.cat([b_base, b_sl], dim=1).contiguous()
    return {
        "adapter": merged,
        "rank": total_rank,
        "alpha": total_alpha,
        "rank_positions": merged_pos,
    }


@torch.no_grad()
def clear_tinyvllm_lora_slot(model: nn.Module, slot_id: int) -> None:
    for _layer_idx, qkv_mod in _discover_qkv_modules(model):
        pool = getattr(qkv_mod, "qkv_lora_pool", None)
        if pool is not None:
            pool.clear_slot(slot_id)
    for _layer_idx, o_mod in _discover_o_proj_modules(model).items():
        o_pool = getattr(o_mod, "mlp_lora_pool", None)
        if o_pool is not None:
            o_pool.clear_slot(slot_id)
    for _layer_idx, gu_mod in _discover_gate_up_modules(model).items():
        gu_pool = getattr(gu_mod, "gate_up_lora_pool", None)
        if gu_pool is not None:
            gu_pool.clear_slot(slot_id)
    for _layer_idx, down_mod in _discover_mlp_down_modules(model).items():
        mlp_pool = getattr(down_mod, "mlp_lora_pool", None)
        if mlp_pool is not None:
            mlp_pool.clear_slot(slot_id)
