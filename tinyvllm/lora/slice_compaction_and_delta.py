from __future__ import annotations

import re
from typing import Sequence
import torch


@torch.no_grad()
def compact_oldest_slices_qr_svd(
    adapter_tensors: dict[str, torch.Tensor],
    *,
    alpha: float,
    rank: int,
    rank_positions: Sequence[int],
    compact_up_to_pos: int,
    target_old_rank: int,
) -> dict:
    pos_list = [int(p) for p in rank_positions]
    if len(pos_list) != int(rank):
        raise ValueError("rank_positions length must match rank")
    if int(target_old_rank) < 1:
        raise ValueError("target_old_rank must be >= 1")

    old_indices = [i for i, p in enumerate(pos_list) if p <= int(compact_up_to_pos)]
    hot_indices = [i for i, p in enumerate(pos_list) if p > int(compact_up_to_pos)]
    if not old_indices:
        raise ValueError(f"No rank columns have position <= {compact_up_to_pos}")

    r_old = len(old_indices)
    r_keep = min(int(target_old_rank), r_old)
    in_scale = float(alpha) / float(rank)
    target_scale = 2.0
    new_total_rank = r_keep + len(hot_indices)
    new_alpha = target_scale * float(new_total_rank)

    old_idx_t = torch.tensor(old_indices, dtype=torch.long)
    hot_idx_t = torch.tensor(hot_indices, dtype=torch.long) if hot_indices else None

    compacted: dict[str, torch.Tensor] = {}
    energy_retained_list: list[float] = []
    prefixes = sorted({k.rsplit(".", 1)[0] for k in adapter_tensors.keys()})

    for pref in prefixes:
        a_full = adapter_tensors[f"{pref}.adapter_a"].detach().float()
        b_full = adapter_tensors[f"{pref}.adapter_b"].detach().float() * in_scale

        a_old = a_full.index_select(0, old_idx_t.to(a_full.device))
        b_old = b_full.index_select(1, old_idx_t.to(b_full.device))

        q_b, r_b = torch.linalg.qr(b_old, mode="reduced")
        q_a, r_a = torch.linalg.qr(a_old.t(), mode="reduced")

        core = r_b @ r_a.t()
        u_c, s_vals, vh_c = torch.linalg.svd(core, full_matrices=False)

        tot_energy = float((s_vals ** 2).sum().item())
        kept_energy = float((s_vals[:r_keep] ** 2).sum().item())
        if tot_energy > 1e-12:
            energy_retained_list.append(kept_energy / tot_energy)

        sqrt_s = torch.sqrt(torch.clamp(s_vals[:r_keep], min=0.0))
        b_comp_scaled = (q_b @ u_c[:, :r_keep]) * sqrt_s.unsqueeze(0)
        a_comp = sqrt_s.unsqueeze(1) * (vh_c[:r_keep, :] @ q_a.t())
        b_comp_stored = b_comp_scaled / target_scale

        if hot_idx_t is not None and hot_idx_t.numel() > 0:
            a_hot = a_full.index_select(0, hot_idx_t.to(a_full.device))
            b_hot_stored = b_full.index_select(1, hot_idx_t.to(b_full.device)) / target_scale
            a_out = torch.cat([a_comp, a_hot], dim=0).contiguous()
            b_out = torch.cat([b_comp_stored, b_hot_stored], dim=1).contiguous()
        else:
            a_out = a_comp.contiguous()
            b_out = b_comp_stored.contiguous()

        compacted[f"{pref}.adapter_a"] = a_out.cpu()
        compacted[f"{pref}.adapter_b"] = b_out.cpu()

    new_positions = [int(compact_up_to_pos)] * r_keep + [pos_list[i] for i in hot_indices]
    mean_energy = sum(energy_retained_list) / float(max(len(energy_retained_list), 1))
    return {
        "adapter": compacted,
        "rank": new_total_rank,
        "alpha": new_alpha,
        "rank_positions": new_positions,
        "old_rank_before": r_old,
        "old_rank_after": r_keep,
        "mean_frobenius_energy_retained": round(mean_energy, 6),
    }


_COMPARATIVE_DELTA_PATTERNS = (
    r"\bhow\s+much\s+(?:did|has|have|faster|slower|more|less|longer|shorter)\b",
    r"\bwhat\s+changed\b",
    r"\bhow\s+did\b.*\bchange\b",
    r"\bdifference\s+between\b",
    r"\bcompare\b.*\b(?:initial|first|original|earlier|day\s*1|session\s*1)\b",
    r"\bfrom\s+(?:our\s+first|the\s+initial|day\s*1|session\s*1|originally)\b.*\bto\s+(?:now|currently|day\s*2|session\s*2|latest)\b",
    r"\bboth\s+(?:the\s+)?(?:initial|original|earlier|first)\b.*\band\s+(?:the\s+)?(?:current|latest|updated|new|final)\b",
    r"\bimproved?\s+by\s+how\s+much\b",
    r"\bincreased?\s+or\s+decreased?\b",
)


def detect_comparative_delta_intent(query_text: str) -> bool:
    q_low = str(query_text).strip().lower()
    for pat in _COMPARATIVE_DELTA_PATTERNS:
        if re.search(pat, q_low):
            return True
    return False


def build_dual_horizon_probe_and_synthesis_prompts(
    query_text: str,
    *,
    early_label: str = "Initial State (Epoch 1)",
    latest_label: str = "Latest State (Current)",
) -> dict[str, str]:
    clean_q = str(query_text).strip()
    early_probe = (
        f"State ONLY the exact initial value/fact from the earliest session (ignoring any later updates) "
        f"relevant to: {clean_q}\nEnd with `STATE_VALUE: <concise_value>`."
    )
    latest_probe = (
        f"State ONLY the exact current/latest updated value/fact right now "
        f"relevant to: {clean_q}\nEnd with `STATE_VALUE: <concise_value>`."
    )
    return {
        "early_label": early_label,
        "latest_label": latest_label,
        "early_probe": early_probe,
        "latest_probe": latest_probe,
    }


def format_dual_horizon_synthesis_prompt(
    query_text: str,
    early_value: str,
    latest_value: str,
) -> str:
    return (
        "Given the two temporal snapshots recovered from parametric memory below, compute the exact comparison or change "
        "and answer concisely in 1 line ending with `FINAL_ANSWER: <concise_answer>`.\n"
        f"- Initial Snapshot (Earlier Session): {early_value.strip()}\n"
        f"- Latest Snapshot (After Update): {latest_value.strip()}\n\n"
        f"Question: {query_text.strip()}"
    )
