from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VerifiedSymbolicCore:
    compact_text: str
    original_tokens: int
    compact_tokens: int
    token_keep_ratio: float
    initial_self_audit_agreement: float
    repaired_self_audit_agreement: float
    repair_rounds_used: int


def build_initial_symbolic_compaction_prompt(raw_manual_text: str, max_words: int = 320) -> str:
    return (
        "Compress the following specification document into a lossless, ultra-compact SYMBOLIC REFERENCE KERNEL "
        f"(strictly <= {int(max_words)} words).\n"
        "RULES:\n"
        "1. Delete all introductory/closing boilerplate, background rationale, prose explanations, and worked story examples.\n"
        "2. Preserve EVERY exact numeric table row/column, threshold number, arithmetic adjustment formula, exception note, "
        "and strict top-to-bottom priority rule order (`IF ... -> ...`) with ZERO omissions.\n"
        "Output ONLY the compact symbolic reference kernel.\n\n"
        f"=== SOURCE DOCUMENT ===\n{raw_manual_text}"
    )


def build_discrepancy_repair_prompt(
    raw_manual_text: str,
    current_compact_text: str,
    discrepancy_records: list[dict],
    max_words: int = 360,
) -> str:
    examples_lines = []
    for idx, rec in enumerate(discrepancy_records[:6], 1):
        examples_lines.append(
            f"Discrepancy {idx}:\n"
            f"Case Input:\n{rec['vignette']}\n"
            f"- Full-Document Output: {rec['full_output']}\n"
            f"- Current Compact-Kernel Output (WRONG/DIFFERENT): {rec['compact_output']}"
        )
    joined_discs = "\n\n".join(examples_lines)
    return (
        "During self-verification, the Current Compact Kernel produced different decisions from the Full Source Document "
        "on the following cases due to omitted or ambiguous edge-case clauses/thresholds:\n\n"
        f"{joined_discs}\n\n"
        f"=== CURRENT COMPACT KERNEL ===\n{current_compact_text}\n\n"
        f"=== FULL SOURCE DOCUMENT ===\n{raw_manual_text}\n\n"
        f"Output an updated, complete SYMBOLIC REFERENCE KERNEL (strictly <= {int(max_words)} words) that preserves all tables "
        "and explicitly fixes every missing threshold, arithmetic step, or exception rule responsible for the discrepancies above. "
        "Output ONLY the updated compact symbolic reference kernel."
    )


def select_best_verified_core(
    candidates: list[tuple[str, int, float]],
    *,
    original_tokens: int,
    initial_agreement: float,
) -> VerifiedSymbolicCore:
    if not candidates:
        raise ValueError("candidates must be non-empty")
    best_idx = max(range(len(candidates)), key=lambda i: (candidates[i][2], -candidates[i][1]))
    best_txt, best_toks, best_agr = candidates[best_idx]
    return VerifiedSymbolicCore(
        compact_text=best_txt,
        original_tokens=int(original_tokens),
        compact_tokens=int(best_toks),
        token_keep_ratio=round(int(best_toks) / float(max(int(original_tokens), 1)), 4),
        initial_self_audit_agreement=round(float(initial_agreement), 4),
        repaired_self_audit_agreement=round(float(best_agr), 4),
        repair_rounds_used=int(best_idx),
    )
