from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class SurpriseNeedleSelection:
    retained_text: str
    retained_line_indices: tuple[int, ...]
    original_tokens: int
    retained_tokens: int
    token_keep_ratio: float


def compute_token_self_information_nats(
    shift_logits: torch.Tensor,
    shift_labels: torch.Tensor,
) -> torch.Tensor:
    if shift_logits.ndim != 2 or shift_labels.ndim != 1:
        raise ValueError("shift_logits must be [L-1, V] and shift_labels must be [L-1]")
    if shift_logits.shape[0] != shift_labels.shape[0]:
        raise ValueError("shift_logits and shift_labels length mismatch")
    nll = F.cross_entropy(shift_logits.float(), shift_labels.long(), reduction="none")
    return torch.cat([torch.zeros(1, dtype=torch.float32, device=nll.device), nll], dim=0).cpu()


def _is_structural_header_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 110:
        return False
    if (s.startswith("[") and s.endswith("]")) or s.startswith("SECTION ") or s.startswith("##"):
        return True
    if s.isupper() and len(s) >= 6:
        return True
    return False


def select_surprise_needle_lines_from_scores(
    lines: list[str],
    line_token_ids: list[list[int]],
    line_token_surprises: list[torch.Tensor],
    *,
    budget_ratio: float = 0.15,
    peak_k: int = 6,
) -> SurpriseNeedleSelection:
    if not (0.01 <= float(budget_ratio) <= 0.95):
        raise ValueError("budget_ratio must be in [0.01, 0.95]")
    if not (len(lines) == len(line_token_ids) == len(line_token_surprises)):
        raise ValueError("lines, line_token_ids, and line_token_surprises must match in length")

    total_tokens = sum(max(1, len(tids)) for tids in line_token_ids)
    max_budget_tokens = max(16, int(round(total_tokens * float(budget_ratio))))

    active_header_for_line: dict[int, int] = {}
    cur_hdr: int | None = None
    for idx, ln in enumerate(lines):
        if _is_structural_header_line(ln):
            cur_hdr = idx
        elif cur_hdr is not None:
            active_header_for_line[idx] = cur_hdr

    scored_candidates: list[tuple[float, int]] = []
    for idx, (ln, surp) in enumerate(zip(lines, line_token_surprises)):
        clean = ln.strip()
        if not clean or set(clean) <= {"=", "-", "_", "*"}:
            continue
        if _is_structural_header_line(clean):
            continue
        if surp.numel() == 0:
            continue
        k_use = min(int(peak_k), int(surp.numel()))
        top_vals = torch.topk(surp.float(), k=k_use).values
        peak_mean = float(top_vals.mean().item())
        overall_mean = float(surp.float().mean().item())
        score = 0.75 * peak_mean + 0.25 * overall_mean
        scored_candidates.append((score, idx))

    scored_candidates.sort(key=lambda pair: pair[0], reverse=True)

    selected_set: set[int] = set()
    used_tokens = 0
    for _sc, idx in scored_candidates:
        needed = len(line_token_ids[idx])
        hdr_idx = active_header_for_line.get(idx)
        hdr_needed = len(line_token_ids[hdr_idx]) if (hdr_idx is not None and hdr_idx not in selected_set) else 0
        if used_tokens + needed + hdr_needed > max_budget_tokens:
            continue
        if hdr_idx is not None and hdr_idx not in selected_set:
            selected_set.add(hdr_idx)
            used_tokens += hdr_needed
        selected_set.add(idx)
        used_tokens += needed
        if used_tokens >= max_budget_tokens:
            break

    ordered = tuple(sorted(selected_set))
    retained_txt = "\n".join(lines[i] for i in ordered)
    return SurpriseNeedleSelection(
        retained_text=retained_txt,
        retained_line_indices=ordered,
        original_tokens=total_tokens,
        retained_tokens=used_tokens,
        token_keep_ratio=round(used_tokens / float(max(total_tokens, 1)), 4),
    )


@torch.no_grad()
def extract_surprise_needle_prefix(
    model,
    tokenizer,
    raw_context: str,
    *,
    budget_ratio: float = 0.15,
    peak_k: int = 6,
    max_chunk_tokens: int = 3072,
) -> SurpriseNeedleSelection:
    raw_lines = [ln for ln in raw_context.splitlines() if ln.strip()]
    if not raw_lines:
        return SurpriseNeedleSelection("", (), 0, 0, 0.0)

    line_tids: list[list[int]] = []
    flat_ids: list[int] = []
    spans: list[tuple[int, int]] = []
    nl_ids = tokenizer.encode("\n", add_special_tokens=False) or [198]

    for idx, ln in enumerate(raw_lines):
        tids = [int(x) for x in tokenizer.encode(ln, add_special_tokens=False)]
        if not tids:
            tids = list(nl_ids[:1])
        start = len(flat_ids)
        flat_ids.extend(tids)
        end = len(flat_ids)
        spans.append((start, end))
        line_tids.append(tids)
        if idx + 1 < len(raw_lines):
            flat_ids.extend(nl_ids)

    dev = next(model.parameters()).device
    full_surp = torch.zeros(len(flat_ids), dtype=torch.float32)

    stride = max(256, int(max_chunk_tokens) - 128)
    pos = 0
    while pos < len(flat_ids):
        win_start = max(0, pos - 128) if pos > 0 else 0
        win_end = min(len(flat_ids), win_start + int(max_chunk_tokens))
        chunk = flat_ids[win_start:win_end]
        if len(chunk) >= 2:
            inp = torch.tensor([chunk], dtype=torch.long, device=dev)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            chunk_nll = compute_token_self_information_nats(
                out.logits[0, :-1], torch.tensor(chunk[1:], dtype=torch.long, device=dev)
            )
            del out, inp
            copy_off = pos - win_start
            full_surp[pos:win_end] = chunk_nll[copy_off:]
        if win_end >= len(flat_ids):
            break
        pos = win_end

    line_surps = [full_surp[s:e] for s, e in spans]
    return select_surprise_needle_lines_from_scores(
        raw_lines,
        line_tids,
        line_surps,
        budget_ratio=budget_ratio,
        peak_k=peak_k,
    )
