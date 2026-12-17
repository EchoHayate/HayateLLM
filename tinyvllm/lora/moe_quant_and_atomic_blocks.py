from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Sequence
import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.surprise_needle_hybrid import compute_token_self_information_nats


class SharedSwiGLUMoEBypass(nn.Module):
    def __init__(
        self,
        base_moe_block: nn.Module,
        hidden_size: int,
        rank: int,
        *,
        alpha: float | None = None,
        frozen_parent_state: dict[str, torch.Tensor] | None = None,
        active_max_pos: int | None = None,
        rank_positions: Sequence[int] | None = None,
    ):
        super().__init__()
        self.base_moe = base_moe_block
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else 2.0 * rank)
        self.scale = self.alpha / float(self.rank)

        ref_param = next(base_moe_block.parameters())
        dev = ref_param.device
        self.w_gate = nn.Parameter(torch.empty(self.rank, self.hidden_size, device=dev, dtype=torch.float32))
        self.w_up = nn.Parameter(torch.empty(self.rank, self.hidden_size, device=dev, dtype=torch.float32))
        self.w_down = nn.Parameter(torch.zeros(self.hidden_size, self.rank, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.w_gate, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_up, a=math.sqrt(5))

        if frozen_parent_state is not None:
            p_g = frozen_parent_state["w_gate"].detach().to(device=dev, dtype=torch.float32)
            p_u = frozen_parent_state["w_up"].detach().to(device=dev, dtype=torch.float32)
            p_d = frozen_parent_state["w_down"].detach().to(device=dev, dtype=torch.float32)
            self.register_buffer("parent_gate", p_g, persistent=False)
            self.register_buffer("parent_up", p_u, persistent=False)
            self.register_buffer("parent_down", p_d, persistent=False)
            self.parent_scale = float(frozen_parent_state.get("scale", 2.0))
        else:
            self.parent_gate = None
            self.parent_up = None
            self.parent_down = None
            self.parent_scale = 0.0

        self.active_max_pos = active_max_pos
        if rank_positions is not None:
            self.register_buffer(
                "rank_pos_buf",
                torch.tensor([int(v) for v in rank_positions], dtype=torch.long, device=dev),
                persistent=False,
            )
        else:
            self.rank_pos_buf = None

    def export_slice_state(self) -> dict[str, torch.Tensor | float]:
        return {
            "w_gate": self.w_gate.detach().cpu().clone(),
            "w_up": self.w_up.detach().cpu().clone(),
            "w_down": self.w_down.detach().cpu().clone(),
            "scale": self.scale,
        }

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_out = self.base_moe(hidden_states)
        orig_dtype = base_out.dtype
        xf = hidden_states.float()

        act = F.silu(F.linear(xf, self.w_gate)) * F.linear(xf, self.w_up)
        if self.rank_pos_buf is not None and self.active_max_pos is not None:
            gate_mask = (self.rank_pos_buf <= int(self.active_max_pos)).to(dtype=act.dtype)
            act = act * gate_mask
        delta = self.scale * F.linear(act, self.w_down)

        if self.parent_gate is not None and self.parent_up is not None and self.parent_down is not None:
            p_act = F.silu(F.linear(xf, self.parent_gate)) * F.linear(xf, self.parent_up)
            delta = delta + self.parent_scale * F.linear(p_act, self.parent_down)

        return base_out + delta.to(dtype=orig_dtype)


@torch.no_grad()
def concat_moe_swiglu_slices(
    slice_a: dict[str, torch.Tensor | float],
    pos_a: Sequence[int],
    slice_b: dict[str, torch.Tensor | float],
    pos_b: Sequence[int],
) -> dict:
    target_scale = 2.0
    fa = float(slice_a["scale"]) / target_scale
    fb = float(slice_b["scale"]) / target_scale
    wg = torch.cat([slice_a["w_gate"].float(), slice_b["w_gate"].float()], dim=0).contiguous()
    wu = torch.cat([slice_a["w_up"].float(), slice_b["w_up"].float()], dim=0).contiguous()
    wd = torch.cat([slice_a["w_down"].float() * fa, slice_b["w_down"].float() * fb], dim=1).contiguous()
    positions = [int(v) for v in pos_a] + [int(v) for v in pos_b]
    return {
        "w_gate": wg,
        "w_up": wu,
        "w_down": wd,
        "scale": target_scale,
        "rank": int(wg.shape[0]),
        "rank_positions": positions,
    }


@torch.no_grad()
def quantize_linear_weight_w8a16_per_channel(weight: torch.Tensor) -> tuple[torch.Tensor, int]:
    orig_dtype = weight.dtype
    w_f32 = weight.detach().float()
    max_abs = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = max_abs / 127.0
    q_int8 = torch.clamp(torch.round(w_f32 / scales), -127, 127).to(torch.int8)
    w_deq = (q_int8.float() * scales).to(dtype=orig_dtype)
    quant_bytes = int(q_int8.numel()) + int(scales.numel()) * 2
    return w_deq, quant_bytes


@dataclass(frozen=True)
class AtomicBlockSelection:
    retained_text: str
    retained_block_indices: tuple[int, ...]
    original_tokens: int
    retained_tokens: int
    token_keep_ratio: float


def split_document_into_atomic_blocks(raw_context: str) -> list[str]:
    normalized = raw_context.replace("\r\n", "\n")
    raw_chunks = re.split(r"\n\s*\n", normalized)
    blocks: list[str] = []
    for ch in raw_chunks:
        lines = [ln.rstrip() for ln in ch.splitlines() if ln.strip() and not set(ln.strip()) <= {"=", "-"}]
        if lines:
            blocks.append("\n".join(lines))
    return blocks


def select_atomic_blocks_from_surprises(
    blocks: list[str],
    block_token_ids: list[list[int]],
    block_surprises: list[torch.Tensor],
    *,
    budget_ratio: float = 0.18,
    peak_k: int = 10,
) -> AtomicBlockSelection:
    total_tokens = sum(max(1, len(t)) for t in block_token_ids)
    max_budget = max(24, int(round(total_tokens * float(budget_ratio))))

    scored: list[tuple[float, int]] = []
    for idx, (blk, surp) in enumerate(zip(blocks, block_surprises)):
        if surp.numel() == 0:
            continue
        is_table = sum(1 for ln in blk.splitlines() if "|" in ln) >= 2
        k_use = min(int(peak_k), int(surp.numel()))
        peak_mean = float(torch.topk(surp.float(), k=k_use).values.mean().item())
        all_mean = float(surp.float().mean().item())
        bonus = 1.35 if is_table else 1.0
        scored.append(((0.75 * peak_mean + 0.25 * all_mean) * bonus, idx))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    chosen: set[int] = set()
    used = 0
    for _sc, idx in scored:
        nt = len(block_token_ids[idx])
        if used + nt > max_budget:
            continue
        chosen.add(idx)
        used += nt

    ordered = tuple(sorted(chosen))
    return AtomicBlockSelection(
        retained_text="\n\n".join(blocks[i] for i in ordered),
        retained_block_indices=ordered,
        original_tokens=total_tokens,
        retained_tokens=used,
        token_keep_ratio=round(used / float(max(total_tokens, 1)), 4),
    )


@torch.no_grad()
def extract_atomic_block_surprise_prefix(
    model,
    tokenizer,
    raw_context: str,
    *,
    budget_ratio: float = 0.18,
    peak_k: int = 10,
    max_chunk_tokens: int = 3072,
) -> AtomicBlockSelection:
    blocks = split_document_into_atomic_blocks(raw_context)
    if not blocks:
        return AtomicBlockSelection("", (), 0, 0, 0.0)

    sep_ids = tokenizer.encode("\n\n", add_special_tokens=False) or [198]
    blk_tids: list[list[int]] = []
    flat_ids: list[int] = []
    spans: list[tuple[int, int]] = []

    for idx, blk in enumerate(blocks):
        tids = [int(x) for x in tokenizer.encode(blk, add_special_tokens=False)] or list(sep_ids[:1])
        s = len(flat_ids)
        flat_ids.extend(tids)
        e = len(flat_ids)
        spans.append((s, e))
        blk_tids.append(tids)
        if idx + 1 < len(blocks):
            flat_ids.extend(sep_ids)

    dev = next(model.parameters()).device
    full_surp = torch.zeros(len(flat_ids), dtype=torch.float32)
    pos = 0
    while pos < len(flat_ids):
        ws = max(0, pos - 128) if pos > 0 else 0
        we = min(len(flat_ids), ws + int(max_chunk_tokens))
        ch = flat_ids[ws:we]
        if len(ch) >= 2:
            inp = torch.tensor([ch], dtype=torch.long, device=dev)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            nll = compute_token_self_information_nats(out.logits[0, :-1], torch.tensor(ch[1:], dtype=torch.long, device=dev))
            del out, inp
            full_surp[pos:we] = nll[pos - ws :]
        if we >= len(flat_ids):
            break
        pos = we

    blk_surps = [full_surp[s:e] for s, e in spans]
    return select_atomic_blocks_from_surprises(blocks, blk_tids, blk_surps, budget_ratio=budget_ratio, peak_k=peak_k)
