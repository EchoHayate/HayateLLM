from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import string


_NUM_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}


def load_verified_public_mem_bundle(data_dir: str | Path | None = None) -> dict:
    base = (
        Path(data_dir)
        if data_dir is not None
        else Path(__file__).resolve().parent / "data/public_mem_v1"
    )
    manifest = json.loads((base / "manifest.json").read_text("utf-8"))
    b_raw = (base / "blind_contexts_only.json").read_bytes()
    o_raw = (base / "sealed_eval_oracles.json").read_bytes()
    if hashlib.sha256(b_raw).hexdigest() != manifest["blind_contexts_sha256"]:
        raise ValueError("blind_contexts_only.json SHA256 mismatch")
    if hashlib.sha256(o_raw).hexdigest() != manifest["sealed_oracles_sha256"]:
        raise ValueError("sealed_eval_oracles.json SHA256 mismatch")
    return {
        "manifest": manifest,
        "blind_contexts": json.loads(b_raw.decode("utf-8")),
        "sealed_oracles": json.loads(o_raw.decode("utf-8")),
    }


def partition_locomo_into_10_slices(loc_blind: dict) -> list[dict]:
    sessions = list(loc_blind["sessions"])
    num_s = len(sessions)
    num_slices = int(loc_blind.get("num_slices_target", 10))
    if num_slices != 10 or num_s < 10:
        raise ValueError("Expected >=10 sessions for 10-slice chronological partition")

    slices = []
    for k in range(num_slices):
        start_i = (k * num_s) // num_slices
        end_i = ((k + 1) * num_s) // num_slices
        chunk_sessions = sessions[start_i:end_i]
        blocks = []
        turn_windows = []
        for s_obj in chunk_sessions:
            hdr = f"[Session {s_obj['session_num']} | Date: {s_obj['date_time']}]"
            t_lines = [f"{t['speaker']}: {t['text']}" for t in s_obj["turns"]]
            blocks.append(hdr + "\n" + "\n".join(t_lines))
            for w_start in range(0, len(t_lines), 4):
                w_slice = t_lines[w_start : w_start + 4]
                if w_slice:
                    turn_windows.append(hdr + "\n" + "\n".join(w_slice))
        slices.append(
            {
                "slice_idx": k + 1,
                "slice_pos": (k + 1) * 10,
                "session_range": [chunk_sessions[0]["session_num"], chunk_sessions[-1]["session_num"]],
                "date_range": [chunk_sessions[0]["date_time"], chunk_sessions[-1]["date_time"]],
                "text": "\n\n".join(blocks),
                "turn_windows": turn_windows,
            }
        )
    return slices


def extract_final_short_answer(raw_pred: str) -> str:
    if not isinstance(raw_pred, str):
        return ""
    m = re.findall(r"FINAL_ANSWER:\s*([^\n\r`]+)", raw_pred)
    if m:
        return m[-1].strip().rstrip(".")
    lines = [ln.strip() for ln in raw_pred.strip().splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def normalize_answer_tokens(text: str) -> list[str]:
    low = str(text).lower()
    low = "".join(ch if ch not in string.punctuation else " " for ch in low)
    toks = []
    for w in low.split():
        if w in ("a", "an", "the"):
            continue
        toks.append(_NUM_WORDS.get(w, w))
    return toks


def compute_token_f1_and_containment(pred_raw: str, gold_raw: str) -> dict:
    pred_ans = extract_final_short_answer(pred_raw)
    p_toks = normalize_answer_tokens(pred_ans)
    g_toks = normalize_answer_tokens(gold_raw)
    if not g_toks:
        return {"f1": 0.0, "contains": False}
    if not p_toks:
        return {"f1": 0.0, "contains": False}

    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    f1 = (
        0.0
        if num_same == 0
        else (2.0 * num_same) / float(len(p_toks) + len(g_toks))
    )

    p_join = " ".join(p_toks)
    g_join = " ".join(g_toks)
    alt_parts = [
        " ".join(normalize_answer_tokens(seg))
        for seg in re.split(r"\bor\b|\(|\)|/", str(gold_raw), flags=re.IGNORECASE)
        if normalize_answer_tokens(seg)
    ]
    contains = (g_join in p_join) or any(ap and ap in p_join for ap in alt_parts)
    if not contains and len(g_toks) >= 2 and num_same / float(len(g_toks)) >= 0.75:
        contains = True
    return {"f1": round(f1, 4), "contains": bool(contains)}


def parse_self_study_qa_pairs(raw_text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    q_cur = None
    for line in str(raw_text).splitlines():
        s = line.strip()
        mq = re.match(r"^(?:Q\d*|Question\s*\d*)\s*:\s*(.+)$", s, flags=re.IGNORECASE)
        ma = re.match(r"^(?:A\d*|Answer\s*\d*)\s*:\s*(.+)$", s, flags=re.IGNORECASE)
        if mq:
            q_cur = mq.group(1).strip()
        elif ma and q_cur:
            a_val = ma.group(1).strip()
            if q_cur and a_val:
                pairs.append((q_cur, a_val))
            q_cur = None
    return pairs


def exact_mcnemar_two_sided_p(a_wins_bool: list[bool], b_wins_bool: list[bool]) -> dict:
    import math

    if len(a_wins_bool) != len(b_wins_bool):
        raise ValueError("Paired boolean lists must have equal length")
    b_only = sum(1 for a, b in zip(a_wins_bool, b_wins_bool) if (not a) and b)
    a_only = sum(1 for a, b in zip(a_wins_bool, b_wins_bool) if a and (not b))
    n_disc = a_only + b_only
    if n_disc == 0:
        return {"a_only": 0, "b_only": 0, "two_sided_p": 1.0}
    k = min(a_only, b_only)
    tail = sum(math.comb(n_disc, i) for i in range(k + 1)) / float(2 ** n_disc)
    return {
        "a_only": a_only,
        "b_only": b_only,
        "two_sided_p": min(1.0, 2.0 * tail),
    }
