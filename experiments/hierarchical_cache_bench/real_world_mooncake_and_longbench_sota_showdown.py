from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import re
import socket
import statistics
import string
import subprocess
import sys
import time


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _query_visible_gpu_used_mib() -> int:
    try:
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).splitlines()
        idx = int(vis) if (vis.isdigit() and int(vis) < len(lines)) else 0
        return int(lines[idx].strip())
    except Exception:
        return -1


def _merge_json_output(out_json: Path, updates: dict) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    cur = {}
    if out_json.is_file():
        try:
            cur = json.loads(out_json.read_text("utf-8"))
        except Exception:
            cur = {}
    cur.update(updates)
    out_json.write_text(json.dumps(cur, indent=2) + "\n", "utf-8")


def _normalize_longbench_en(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", "".join(ch for ch in s.lower() if ch not in set(string.punctuation)))
    return " ".join(s.split())


def official_longbench_qa_f1(prediction: str, ground_truths: list[str]) -> float:
    pred_clean = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", prediction)
    pred_clean = re.sub(r"<think>.*?</think>", "", pred_clean, flags=re.DOTALL).strip()
    pred_clean = pred_clean.splitlines()[0].strip() if pred_clean.splitlines() else pred_clean
    pred_tokens = _normalize_longbench_en(pred_clean).split()
    best = 0.0
    for gt in ground_truths:
        gt_tokens = _normalize_longbench_en(str(gt)).split()
        if not pred_tokens or not gt_tokens:
            score = float(pred_tokens == gt_tokens)
        else:
            common = Counter(pred_tokens) & Counter(gt_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                score = 0.0
            else:
                prec = 1.0 * num_same / len(pred_tokens)
                rec = 1.0 * num_same / len(gt_tokens)
                score = (2.0 * prec * rec) / (prec + rec)
        if score > best:
            best = score
    return best


def _load_sharegpt_short_chats(tok, data_dir: Path) -> tuple[list[dict], list[int]]:
    sg_chats: list[dict] = []
    sg_tokens: list[int] = []
    sg_path = data_dir / "sharegpt_3000.jsonl"
    if sg_path.is_file():
        for line in sg_path.read_text("utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            msg = f"<|im_start|>user\n{row['user']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ids = tok.encode(msg, add_special_tokens=False)
            if 96 <= len(ids) <= 2200:
                sg_chats.append({"input_ids": ids, "max_tokens": 96})
                sg_tokens.extend(ids)
    return sg_chats, sg_tokens


def _build_longbench_multiwave_suite(
    tok,
    lb_dir: Path,
    sg_chats: list[dict],
    *,
    subsets: tuple[tuple[str, str], ...],
    target_docs: int,
    min_doc_toks: int,
    max_doc_toks: int,
    sharegpt_per_wave: int,
    sg_start_idx: int,
    round_robin: bool = False,
) -> tuple[list[dict], list[list[dict]]]:
    per_subset_docs: dict[str, list[dict]] = defaultdict(list)
    for subset, fn in subsets:
        p = lb_dir / fn
        if not p.is_file():
            continue
        rows = [json.loads(ln) for ln in p.read_text("utf-8").split("\n") if ln.strip()]
        by_ctx: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_ctx[str(r["context"])].append(r)
        for ctx_text, q_rows in by_ctx.items():
            hdr = (
                "<|im_start|>user\nRead the following document carefully and answer the question concisely.\n\n"
                f"Document:\n{ctx_text}"
            )
            pref_ids = tok.encode(hdr, add_special_tokens=False)
            if not (min_doc_toks <= len(pref_ids) <= max_doc_toks):
                continue
            r0 = q_rows[0]
            q0_str = str(r0["input"]).strip()
            gts = [str(a) for a in r0.get("answers", []) if str(a).strip()]
            if not gts or not q0_str:
                continue
            q_turns = [
                (
                    f"\n\nBased on the document above, answer briefly with only the exact answer phrase.\nQuestion: {q0_str}\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    gts,
                    True,
                )
            ]
            for extra_r in q_rows[1:4]:
                eq = str(extra_r["input"]).strip()
                egts = [str(a) for a in extra_r.get("answers", []) if str(a).strip()]
                if eq:
                    q_turns.append(
                        (
                            f"\n\nBased on the document above, answer briefly with only the exact answer phrase.\nQuestion: {eq}\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                            egts,
                            bool(egts),
                        )
                    )
            followups = [
                f"\n\nIn one short phrase, restate the exact answer to: {q0_str}\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "\n\nIdentify the primary entity, system, or topic discussed in the opening section in under 10 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "\n\nList two key factual details or numbers explicitly stated in the document in one sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            ]
            f_i = 0
            while len(q_turns) < 4:
                is_restate = f_i == 0
                q_turns.append((followups[f_i], gts if is_restate else [], is_restate))
                f_i += 1

            encoded_turns = []
            for suf_txt, ans_list, scored in q_turns[:4]:
                suf_ids = tok.encode(suf_txt, add_special_tokens=False)
                encoded_turns.append(
                    {
                        "input_ids": pref_ids + suf_ids,
                        "prefix_len": len(pref_ids),
                        "answers": ans_list,
                        "scored_f1": scored,
                        "subset": subset,
                    }
                )
            per_subset_docs[subset].append({"prefix_len": len(pref_ids), "subset": subset, "turns": encoded_turns})
            if not round_robin and sum(len(v) for v in per_subset_docs.values()) >= target_docs:
                break
        if not round_robin and sum(len(v) for v in per_subset_docs.values()) >= target_docs:
            break

    lb_docs: list[dict] = []
    if round_robin:
        sub_names = [s for s, _ in subsets]
        ptrs = {s: 0 for s in sub_names}
        while len(lb_docs) < target_docs:
            added = False
            for s in sub_names:
                if ptrs[s] < len(per_subset_docs[s]):
                    lb_docs.append(per_subset_docs[s][ptrs[s]])
                    ptrs[s] += 1
                    added = True
                    if len(lb_docs) >= target_docs:
                        break
            if not added:
                break
    else:
        for s, _ in subsets:
            lb_docs.extend(per_subset_docs[s])
        lb_docs = lb_docs[:target_docs]

    waves: list[list[dict]] = []
    sg_ptr = sg_start_idx
    stride = max(1, len(lb_docs) // max(1, sharegpt_per_wave))
    for w_i in range(4):
        w_reqs: list[dict] = []
        sg_in_w = 0
        for d_i, doc in enumerate(lb_docs):
            t_obj = doc["turns"][w_i]
            w_reqs.append(
                {
                    "doc_id": d_i,
                    "wave": w_i,
                    "input_ids": t_obj["input_ids"],
                    "input_len": len(t_obj["input_ids"]),
                    "max_tokens": 64,
                    "answers": t_obj["answers"],
                    "scored_f1": t_obj["scored_f1"],
                    "subset": t_obj["subset"],
                }
            )
            if (d_i + 1) % stride == 0 and sg_in_w < sharegpt_per_wave and sg_ptr < len(sg_chats):
                sc = sg_chats[sg_ptr]
                sg_ptr += 1
                sg_in_w += 1
                w_reqs.append(
                    {
                        "doc_id": -1,
                        "wave": w_i,
                        "input_ids": sc["input_ids"],
                        "input_len": len(sc["input_ids"]),
                        "max_tokens": 64,
                        "answers": [],
                        "scored_f1": False,
                        "subset": "sharegpt",
                    }
                )
        waves.append(w_reqs)
    return lb_docs, waves


# =============================================================================
# STEP 0: Tokenize Genuine Open-Source Corpora (Mooncake + LongBench + ShareGPT)
# =============================================================================


def prepare_suite4_only(model_path: str, data_dir: Path, work_dir: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    sg_chats, _ = _load_sharegpt_short_chats(tok, data_dir)
    lb_dir = data_dir / "data"

    # Suite 4: 128 genuine variable-length LongBench QA docs across 5 official QA subsets (~1.95M tokens = ~135 GiB FP8 KV > 2.3x 80GB HBM!)
    lb_docs4, waves_s4 = _build_longbench_multiwave_suite(
        tok,
        lb_dir,
        sg_chats,
        subsets=(
            ("hotpotqa", "hotpotqa.jsonl"),
            ("musique", "musique.jsonl"),
            ("2wikimqa", "2wikimqa.jsonl"),
            ("multifieldqa_en", "multifieldqa_en.jsonl"),
            ("qasper", "qasper.jsonl"),
        ),
        target_docs=128,
        min_doc_toks=10500,
        max_doc_toks=31200,
        sharegpt_per_wave=32,
        sg_start_idx=600,
        round_robin=True,
    )
    (work_dir / "suite4_longbench_over_cap_128docs_natural_eos.json").write_text(json.dumps(waves_s4) + "\n", "utf-8")
    meta_path = work_dir / "workload_metadata.json"
    meta_stats = json.loads(meta_path.read_text("utf-8")) if meta_path.is_file() else {}
    by_sub = Counter(d["subset"] for d in lb_docs4)
    meta_stats["suite4_longbench_over_cap_128docs_natural_eos"] = {
        "num_longbench_docs": len(lb_docs4),
        "subset_counts": dict(by_sub),
        "total_unique_doc_tokens": sum(d["prefix_len"] for d in lb_docs4),
        "equivalent_fp8_kv_gib": round(sum(d["prefix_len"] for d in lb_docs4) * 73728 / (1024**3), 2),
        "equivalent_bf16_kv_gib": round(sum(d["prefix_len"] for d in lb_docs4) * 147456 / (1024**3), 2),
        "doc_min_toks": min(d["prefix_len"] for d in lb_docs4),
        "doc_median_toks": int(statistics.median(d["prefix_len"] for d in lb_docs4)),
        "doc_p90_toks": sorted(d["prefix_len"] for d in lb_docs4)[int(0.9 * len(lb_docs4))],
        "doc_max_toks": max(d["prefix_len"] for d in lb_docs4),
        "waves": len(waves_s4),
        "total_requests": sum(len(w) for w in waves_s4),
    }
    meta_path.write_text(json.dumps(meta_stats, indent=2) + "\n", "utf-8")
    print("Prepared Suite 4 over-capacity real LongBench + ShareGPT workload:", json.dumps(meta_stats["suite4_longbench_over_cap_128docs_natural_eos"], indent=2))


def prepare_real_workloads(model_path: str, data_dir: Path, work_dir: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    prose_tokens: list[int] = []
    lb_dir = data_dir / "data"
    for fn in ("multifieldqa_en.jsonl", "qasper.jsonl", "hotpotqa.jsonl", "gov_report.jsonl", "lcc.jsonl"):
        p = lb_dir / fn
        if not p.is_file():
            continue
        for line in p.read_text("utf-8").split("\n"):
            if not line.strip():
                continue
            row = json.loads(line)
            ctx = str(row.get("context", ""))
            if len(ctx) >= 500:
                prose_tokens.extend(tok.encode(ctx, add_special_tokens=False))
            if len(prose_tokens) >= 3_200_000:
                break
        if len(prose_tokens) >= 3_200_000:
            break

    sg_chats, sg_toks = _load_sharegpt_short_chats(tok, data_dir)
    prose_tokens.extend(sg_toks)
    n_base_blocks = max(1, len(prose_tokens) // 512)

    def _map_mooncake_hash_block(hid: int) -> list[int]:
        b_idx = int(hid) % n_base_blocks
        chunk = list(prose_tokens[b_idx * 512 : (b_idx + 1) * 512])
        if len(chunk) < 512:
            chunk = (chunk * ((512 // max(1, len(chunk))) + 1))[:512]
        chunk[0] = 1000 + (int(hid) % 4096)
        chunk[1] = 6000 + ((int(hid) // 4096) % 4096)
        return chunk

    def _materialize_mooncake_row(row: dict, req_idx: int, suite_offset: int = 0) -> dict:
        in_len = min(int(row["input_length"]), 32128)
        out_len = max(4, min(int(row["output_length"]), 128))
        hids = list(row["hash_ids"])
        toks: list[int] = []
        for h in hids:
            toks.extend(_map_mooncake_hash_block(int(h) + suite_offset))
            if len(toks) >= in_len + 64:
                break
        if len(toks) < in_len:
            extra_b = _map_mooncake_hash_block(900000 + suite_offset + req_idx)
            while len(toks) < in_len:
                toks.extend(extra_b)
        toks = toks[:in_len]
        tail_q = tok.encode(
            f"\nSummarize key technical takeaway #{req_idx % 997} concisely:\n",
            add_special_tokens=False,
        )
        if len(toks) > len(tail_q) + 64:
            toks[-len(tail_q) :] = tail_q
        return {
            "input_ids": toks,
            "input_len": len(toks),
            "max_tokens": out_len,
            "timestamp": int(row.get("timestamp", 0)),
        }

    ta_rows = [json.loads(ln) for ln in (data_dir / "toolagent_trace.jsonl").read_text("utf-8").split("\n") if ln.strip()]
    ta_valid = [
        r for r in ta_rows if int(r["input_length"]) + min(int(r["output_length"]), 128) <= 32512 and len(r["hash_ids"]) >= 2
    ][:512]
    suite1 = [_materialize_mooncake_row(r, idx) for idx, r in enumerate(ta_valid)]
    (work_dir / "suite1_mooncake_untouched_toolagent512.json").write_text(json.dumps(suite1) + "\n", "utf-8")

    cv_rows = [json.loads(ln) for ln in (data_dir / "conversation_trace.jsonl").read_text("utf-8").split("\n") if ln.strip()]
    cv_valid = [
        r for r in cv_rows if int(r["input_length"]) + min(int(r["output_length"]), 128) <= 32512 and len(r["hash_ids"]) >= 2
    ]
    by_root16: dict[tuple[int, ...], list[dict]] = defaultdict(list)
    cold_oneshots: list[dict] = []
    for r in cv_valid:
        if len(r["hash_ids"]) >= 17:
            by_root16[tuple(r["hash_ids"][:16])].append(r)
        elif len(r["hash_ids"]) >= 10 and len(cold_oneshots) < 96:
            cold_oneshots.append(r)

    multi_sessions = sorted(
        [turns for turns in by_root16.values() if len(turns) >= 4],
        key=lambda ts: (-len(ts), ts[0]["timestamp"]),
    )[:64]
    selected_cv: list[tuple[int, dict]] = []
    for turns in multi_sessions:
        for t_row in turns[:6]:
            selected_cv.append((int(t_row["timestamp"]), t_row))
    for c_row in cold_oneshots[:48]:
        selected_cv.append((int(c_row["timestamp"]), c_row))
    selected_cv.sort(key=lambda pair: pair[0])
    selected_cv = selected_cv[:384]

    suite2: list[dict] = []
    sg_idx = 0
    for i, (_ts, r) in enumerate(selected_cv):
        suite2.append(_materialize_mooncake_row(r, i, suite_offset=500000))
        if (i + 1) % 3 == 0 and sg_idx < len(sg_chats) and len(suite2) < 512:
            sc = sg_chats[sg_idx]
            sg_idx += 1
            suite2.append({"input_ids": sc["input_ids"], "input_len": len(sc["input_ids"]), "max_tokens": 64, "timestamp": _ts})
        if len(suite2) >= 512:
            break
    suite2 = suite2[:512]
    (work_dir / "suite2_mooncake_multiturn_mixed512.json").write_text(json.dumps(suite2) + "\n", "utf-8")

    lb_docs3, waves_s3 = _build_longbench_multiwave_suite(
        tok,
        lb_dir,
        sg_chats,
        subsets=(("multifieldqa_en", "multifieldqa_en.jsonl"), ("qasper", "qasper.jsonl"), ("hotpotqa", "hotpotqa.jsonl")),
        target_docs=64,
        min_doc_toks=7500,
        max_doc_toks=31200,
        sharegpt_per_wave=24,
        sg_start_idx=400,
        round_robin=False,
    )
    (work_dir / "suite3_longbench_sharegpt_natural_eos.json").write_text(json.dumps(waves_s3) + "\n", "utf-8")

    meta_stats = {
        "suite1_mooncake_toolagent512": {
            "num_requests": len(suite1),
            "min_input_toks": min(x["input_len"] for x in suite1),
            "median_input_toks": int(statistics.median(x["input_len"] for x in suite1)),
            "p90_input_toks": sorted(x["input_len"] for x in suite1)[int(0.9 * len(suite1))],
            "max_input_toks": max(x["input_len"] for x in suite1),
            "short_lt_4k_pct": round(100.0 * sum(1 for x in suite1 if x["input_len"] < 4096) / len(suite1), 1),
            "mean_max_output_toks": round(statistics.mean(x["max_tokens"] for x in suite1), 1),
        },
        "suite2_mooncake_multiturn_mixed512": {
            "num_requests": len(suite2),
            "min_input_toks": min(x["input_len"] for x in suite2),
            "median_input_toks": int(statistics.median(x["input_len"] for x in suite2)),
            "p90_input_toks": sorted(x["input_len"] for x in suite2)[int(0.9 * len(suite2))],
            "max_input_toks": max(x["input_len"] for x in suite2),
            "short_lt_4k_pct": round(100.0 * sum(1 for x in suite2 if x["input_len"] < 4096) / len(suite2), 1),
            "mean_max_output_toks": round(statistics.mean(x["max_tokens"] for x in suite2), 1),
        },
        "suite3_longbench_sharegpt_natural_eos": {
            "num_longbench_docs": len(lb_docs3),
            "total_unique_doc_tokens": sum(d["prefix_len"] for d in lb_docs3),
            "doc_min_toks": min(d["prefix_len"] for d in lb_docs3),
            "doc_median_toks": int(statistics.median(d["prefix_len"] for d in lb_docs3)),
            "doc_max_toks": max(d["prefix_len"] for d in lb_docs3),
            "waves": len(waves_s3),
            "total_requests": sum(len(w) for w in waves_s3),
        },
    }
    (work_dir / "workload_metadata.json").write_text(json.dumps(meta_stats, indent=2) + "\n", "utf-8")
    prepare_suite4_only(model_path, data_dir, work_dir)


# =============================================================================
# ENGINE RUNNERS ACROSS ALL 4 REAL-WORLD SUITES
# =============================================================================


def _run_hayate_single_suite(
    model_path: str,
    repo_root: Path,
    work_dir: Path,
    suite_id: str,
    *,
    min_reuse_hits: int = 2,
) -> dict:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    is_s4 = suite_id == "4"
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=32768,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.76,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        chunked_prefill_size=8192,
        latent_dir_max_slots=(132 if is_s4 else 64),
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=(8800 if is_s4 else 3200),
        latent_dir_max_blocks_per_slot=128,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=(1 if is_s4 else 2),
    )
    arch = eng.enable_l1_eviction_latent_archiver(
        max_l2_entries=(144 if is_s4 else 128),
        min_archive_tokens=4096,
        keep_tail_tokens=48,
        rank_k=384,
        rank_v=384,
        segment_tokens=(32768 if is_s4 else 16384),
        async_background=False,
        high_watermark_ratio=0.65,
        adaptive_svd_gate=True,
        enable_kl_circuit_breaker=False,
        min_reuse_hits=min_reuse_hits,
    )
    _ = eng.generate([[100, 101, 102, 103]], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()

    if suite_id in ("1", "2"):
        fn = "suite1_mooncake_untouched_toolagent512.json" if suite_id == "1" else "suite2_mooncake_multiturn_mixed512.json"
        reqs = json.loads((work_dir / fn).read_text("utf-8"))
        wave_times = []
        tot_out_toks = 0
        t_all0 = time.perf_counter()
        for b0 in range(0, len(reqs), 32):
            batch = reqs[b0 : b0 + 32]
            p_list = [r["input_ids"] for r in batch]
            sp_list = [SamplingParams(temperature=0.0, max_tokens=int(r["max_tokens"]), ignore_eos=True) for r in batch]
            tw0 = time.perf_counter()
            outs = eng.generate(p_list, sp_list, use_tqdm=False)
            vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.55, 8)
            if vics:
                eng.cpp_fast_engine._archive_eviction_victims(vics)
                for v in vics:
                    eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
            torch.cuda.synchronize()
            wave_times.append(time.perf_counter() - tw0)
            tot_out_toks += sum(len(o["token_ids"]) for o in outs)
        wall_s = time.perf_counter() - t_all0
        vram_mib = _query_visible_gpu_used_mib()
        st = dict(arch.stats)
        eng.exit()
        del eng, arch
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "wall_seconds": round(wall_s, 2),
            "total_generated_tokens": tot_out_toks,
            "output_tok_per_s": round(tot_out_toks / wall_s, 1),
            "reqs_per_s": round(len(reqs) / wall_s, 2),
            "p50_wave_s": round(statistics.median(wave_times), 2),
            "p90_wave_s": round(sorted(wave_times)[int(0.9 * len(wave_times))], 2),
            "nvidia_smi_used_mib": vram_mib,
            "archiver_stats": {
                "l1_eviction_archives": int(st["l1_eviction_archives"]),
                "l0_direct_hits": int(st["l0_direct_hits"]),
                "l2_to_l0_wakeups": int(st["l2_to_l0_wakeups"]),
                "l1_hot_bypasses": int(st["l1_hot_bypasses"]),
                "total_svd_archive_seconds": round(float(st["total_archive_seconds"]), 2),
            },
        }

    fn = "suite4_longbench_over_cap_128docs_natural_eos.json" if is_s4 else "suite3_longbench_sharegpt_natural_eos.json"
    waves = json.loads((work_dir / fn).read_text("utf-8"))
    wave_s = []
    wave_toks = []
    w1_f1s: list[float] = []
    reuse_f1s: list[float] = []
    steady_f1s: list[float] = []
    t_0 = time.perf_counter()
    for w_idx, w_reqs in enumerate(waves):
        p_list = [r["input_ids"] for r in w_reqs]
        sp_list = [SamplingParams(temperature=0.0, max_tokens=int(r["max_tokens"]), ignore_eos=False) for r in w_reqs]
        tw0 = time.perf_counter()
        outs = eng.generate(p_list, sp_list, use_tqdm=False)
        wm = 0.35 if (not is_s4 and w_idx == 0) else 0.65
        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(wm, 16)
        if vics:
            eng.cpp_fast_engine._archive_eviction_victims(vics)
            for v in vics:
                eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
        torch.cuda.synchronize()
        wave_s.append(round(time.perf_counter() - tw0, 2))
        wave_toks.append(sum(len(o["token_ids"]) for o in outs))
        for req_meta, out_obj in zip(w_reqs, outs):
            if req_meta["scored_f1"] and req_meta["answers"]:
                sc = official_longbench_qa_f1(out_obj["text"], req_meta["answers"])
                if w_idx == 0:
                    w1_f1s.append(sc)
                else:
                    reuse_f1s.append(sc)
                    if w_idx >= 2:
                        steady_f1s.append(sc)
    tot_s = time.perf_counter() - t_0
    warm_s = sum(wave_s[1:])
    warm_toks = sum(wave_toks[1:])
    w34_s = sum(wave_s[2:])
    w34_toks = sum(wave_toks[2:])
    vram_mib = _query_visible_gpu_used_mib()
    st = dict(arch.stats)
    eng.exit()
    del eng, arch
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "end_to_end_incl_compile_seconds": round(tot_s, 2),
        "per_wave_seconds": wave_s,
        "per_wave_generated_tokens": wave_toks,
        "warm_waves_2_to_4_seconds": round(warm_s, 2),
        "warm_waves_2_to_4_tok_per_s": round(warm_toks / max(0.01, warm_s), 1),
        "warm_waves_2_to_4_reqs_per_s": round(sum(len(w) for w in waves[1:]) / max(0.01, warm_s), 2),
        "steady_waves_3_to_4_seconds": round(w34_s, 2),
        "steady_waves_3_to_4_tok_per_s": round(w34_toks / max(0.01, w34_s), 1),
        "wave1_cold_l1_qa_f1": round(100.0 * statistics.mean(w1_f1s), 2) if w1_f1s else 0.0,
        "waves2_to_4_compressed_latent_qa_f1": round(100.0 * statistics.mean(reuse_f1s), 2) if reuse_f1s else 0.0,
        "waves3_to_4_compressed_latent_qa_f1": round(100.0 * statistics.mean(steady_f1s), 2) if steady_f1s else 0.0,
        "nvidia_smi_used_mib": vram_mib,
        "archiver_stats": {
            "l1_eviction_archives": int(st["l1_eviction_archives"]),
            "l0_direct_hits": int(st["l0_direct_hits"]),
            "l2_to_l0_wakeups": int(st["l2_to_l0_wakeups"]),
            "l1_hot_bypasses": int(st["l1_hot_bypasses"]),
            "total_svd_archive_seconds": round(float(st["total_archive_seconds"]), 2),
        },
    }


def _run_hayate_real_traces(
    model_path: str,
    repo_root: Path,
    work_dir: Path,
    out_json: Path,
    *,
    min_reuse_hits: int = 2,
    suites: str = "all",
) -> None:
    key_map = {
        "1": "suite1_mooncake_untouched_toolagent512",
        "2": "suite2_mooncake_multiturn_mixed512",
        "3": "suite3_longbench_sharegpt_natural_eos",
        "4": "suite4_longbench_over_cap_128docs_natural_eos",
    }
    wanted = ["1", "2", "3", "4"] if suites == "all" else [ch for ch in suites if ch in key_map]
    updates: dict = {
        "engine": f"HayateLLM v0.3.1 (min_reuse_hits={min_reuse_hits}, Live SVD + 3-Stage Gate, 0 GB Host Swap)",
    }
    for s_id in wanted:
        res = _run_hayate_single_suite(model_path, repo_root, work_dir, s_id, min_reuse_hits=min_reuse_hits)
        updates[key_map[s_id]] = res
        _merge_json_output(out_json, updates)


def _run_vllm035_real_traces(
    model_path: str,
    work_dir: Path,
    out_json: Path,
    *,
    offload_mode: str = "none",
    lmcache_port: int = 65440,
    suites: str = "all",
) -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    kw = {}
    if offload_mode == "native":
        kw = {"kv_offloading_size": 240.0, "kv_offloading_backend": "native"}
    elif offload_mode == "lmcache":
        kw = {
            "kv_transfer_config": KVTransferConfig(
                kv_connector="LMCacheMPConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"lmcache.mp.port": lmcache_port},
            )
        }
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=32768,
        max_num_seqs=64,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
        **kw,
    )
    _ = llm.generate(
        [{"prompt_token_ids": [100, 101, 102, 103]}],
        SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True),
        use_tqdm=False,
    )

    def _replay_vllm(reqs: list[dict], wave_sz: int = 32) -> dict:
        if hasattr(llm, "reset_prefix_cache"):
            llm.reset_prefix_cache()
        wave_times = []
        tot_out = 0
        t0 = time.perf_counter()
        for b0 in range(0, len(reqs), wave_sz):
            batch = reqs[b0 : b0 + wave_sz]
            p_list = [{"prompt_token_ids": r["input_ids"]} for r in batch]
            sp_list = [SamplingParams(temperature=0.0, max_tokens=int(r["max_tokens"]), ignore_eos=True) for r in batch]
            tw = time.perf_counter()
            outs = llm.generate(p_list, sp_list, use_tqdm=False)
            wave_times.append(time.perf_counter() - tw)
            tot_out += sum(len(o.outputs[0].token_ids) for o in outs)
        wall_s = time.perf_counter() - t0
        return {
            "wall_seconds": round(wall_s, 2),
            "total_generated_tokens": tot_out,
            "output_tok_per_s": round(tot_out / wall_s, 1),
            "reqs_per_s": round(len(reqs) / wall_s, 2),
            "p50_wave_s": round(statistics.median(wave_times), 2),
            "p90_wave_s": round(sorted(wave_times)[int(0.9 * len(wave_times))], 2),
            "nvidia_smi_used_mib": _query_visible_gpu_used_mib(),
        }

    def _replay_vllm_waves(waves: list[list[dict]]) -> dict:
        if hasattr(llm, "reset_prefix_cache"):
            llm.reset_prefix_cache()
        wave_s = []
        wave_toks = []
        w1_f1s, reuse_f1s, steady_f1s = [], [], []
        t_s = time.perf_counter()
        for w_idx, w_reqs in enumerate(waves):
            p_list = [{"prompt_token_ids": r["input_ids"]} for r in w_reqs]
            sp_list = [SamplingParams(temperature=0.0, max_tokens=int(r["max_tokens"]), ignore_eos=False) for r in w_reqs]
            tw0 = time.perf_counter()
            outs = llm.generate(p_list, sp_list, use_tqdm=False)
            wave_s.append(round(time.perf_counter() - tw0, 2))
            wave_toks.append(sum(len(o.outputs[0].token_ids) for o in outs))
            for req_meta, o in zip(w_reqs, outs):
                if req_meta["scored_f1"] and req_meta["answers"]:
                    sc = official_longbench_qa_f1(o.outputs[0].text, req_meta["answers"])
                    if w_idx == 0:
                        w1_f1s.append(sc)
                    else:
                        reuse_f1s.append(sc)
                        if w_idx >= 2:
                            steady_f1s.append(sc)
        tot_s = time.perf_counter() - t_s
        warm_s = sum(wave_s[1:])
        warm_toks = sum(wave_toks[1:])
        w34_s = sum(wave_s[2:])
        w34_toks = sum(wave_toks[2:])
        return {
            "end_to_end_seconds": round(tot_s, 2),
            "per_wave_seconds": wave_s,
            "per_wave_generated_tokens": wave_toks,
            "warm_waves_2_to_4_seconds": round(warm_s, 2),
            "warm_waves_2_to_4_tok_per_s": round(warm_toks / max(0.01, warm_s), 1),
            "warm_waves_2_to_4_reqs_per_s": round(sum(len(w) for w in waves[1:]) / max(0.01, warm_s), 2),
            "steady_waves_3_to_4_seconds": round(w34_s, 2),
            "steady_waves_3_to_4_tok_per_s": round(w34_toks / max(0.01, w34_s), 1),
            "wave1_qa_f1": round(100.0 * statistics.mean(w1_f1s), 2) if w1_f1s else 0.0,
            "waves2_to_4_qa_f1": round(100.0 * statistics.mean(reuse_f1s), 2) if reuse_f1s else 0.0,
            "waves3_to_4_qa_f1": round(100.0 * statistics.mean(steady_f1s), 2) if steady_f1s else 0.0,
            "nvidia_smi_used_mib": _query_visible_gpu_used_mib(),
        }

    wanted = ["1", "2", "3", "4"] if suites == "all" else list(suites)
    updates: dict = {"engine": f"Official vLLM 0.35.0 FP8 (offload={offload_mode})"}
    if "1" in wanted:
        s1 = json.loads((work_dir / "suite1_mooncake_untouched_toolagent512.json").read_text("utf-8"))
        updates["suite1_mooncake_untouched_toolagent512"] = _replay_vllm(s1)
        _merge_json_output(out_json, updates)
    if "2" in wanted:
        s2 = json.loads((work_dir / "suite2_mooncake_multiturn_mixed512.json").read_text("utf-8"))
        updates["suite2_mooncake_multiturn_mixed512"] = _replay_vllm(s2)
        _merge_json_output(out_json, updates)
    if "3" in wanted:
        w3 = json.loads((work_dir / "suite3_longbench_sharegpt_natural_eos.json").read_text("utf-8"))
        updates["suite3_longbench_sharegpt_natural_eos"] = _replay_vllm_waves(w3)
        _merge_json_output(out_json, updates)
    if "4" in wanted:
        w4 = json.loads((work_dir / "suite4_longbench_over_cap_128docs_natural_eos.json").read_text("utf-8"))
        updates["suite4_longbench_over_cap_128docs_natural_eos"] = _replay_vllm_waves(w4)
        _merge_json_output(out_json, updates)


def _run_sglang101_real_traces(
    model_path: str,
    work_dir: Path,
    out_json: Path,
    *,
    enable_hicache: bool = False,
    suites: str = "all",
) -> None:
    import sglang as sgl

    extra = {}
    if enable_hicache:
        extra = {
            "enable_hierarchical_cache": True,
            "hicache_size": 240,
            "hicache_io_backend": "kernel",
            "hicache_mem_layout": "layer_first",
            "hicache_write_policy": "write_through",
        }
    eng = sgl.Engine(
        model_path=model_path,
        port=_pick_free_port(),
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.88,
        context_length=32768,
        max_running_requests=64,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
        log_level="error",
        **extra,
    )
    _ = eng.generate(input_ids=[[100, 101, 102, 103]], sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})

    def _flush():
        try:
            eng.flush_cache()
        except Exception:
            pass

    def _replay_sgl(reqs: list[dict], wave_sz: int = 32) -> dict:
        _flush()
        wave_times = []
        tot_out = 0
        t0 = time.perf_counter()
        for b0 in range(0, len(reqs), wave_sz):
            batch = reqs[b0 : b0 + wave_sz]
            p_list = [r["input_ids"] for r in batch]
            sp_list = [{"temperature": 0.0, "max_new_tokens": int(r["max_tokens"]), "ignore_eos": True} for r in batch]
            tw = time.perf_counter()
            outs = eng.generate(input_ids=p_list, sampling_params=sp_list)
            wave_times.append(time.perf_counter() - tw)
            tot_out += sum(int(o.get("meta_info", {}).get("completion_tokens", int(r["max_tokens"]))) for o, r in zip(outs, batch))
        wall_s = time.perf_counter() - t0
        return {
            "wall_seconds": round(wall_s, 2),
            "total_generated_tokens": tot_out,
            "output_tok_per_s": round(tot_out / wall_s, 1),
            "reqs_per_s": round(len(reqs) / wall_s, 2),
            "p50_wave_s": round(statistics.median(wave_times), 2),
            "p90_wave_s": round(sorted(wave_times)[int(0.9 * len(wave_times))], 2),
            "nvidia_smi_used_mib": _query_visible_gpu_used_mib(),
        }

    def _replay_sgl_waves(waves: list[list[dict]]) -> dict:
        _flush()
        wave_s = []
        wave_toks = []
        w1_f1s, reuse_f1s, steady_f1s = [], [], []
        t_s = time.perf_counter()
        for w_idx, w_reqs in enumerate(waves):
            p_list = [r["input_ids"] for r in w_reqs]
            sp_list = [{"temperature": 0.0, "max_new_tokens": int(r["max_tokens"]), "ignore_eos": False} for r in w_reqs]
            tw0 = time.perf_counter()
            outs = eng.generate(input_ids=p_list, sampling_params=sp_list)
            wave_s.append(round(time.perf_counter() - tw0, 2))
            wave_toks.append(sum(int(o.get("meta_info", {}).get("completion_tokens", 1)) for o in outs))
            for req_meta, o in zip(w_reqs, outs):
                if req_meta["scored_f1"] and req_meta["answers"]:
                    sc = official_longbench_qa_f1(str(o.get("text", "")), req_meta["answers"])
                    if w_idx == 0:
                        w1_f1s.append(sc)
                    else:
                        reuse_f1s.append(sc)
                        if w_idx >= 2:
                            steady_f1s.append(sc)
        tot_s = time.perf_counter() - t_s
        warm_s = sum(wave_s[1:])
        warm_toks = sum(wave_toks[1:])
        w34_s = sum(wave_s[2:])
        w34_toks = sum(wave_toks[2:])
        return {
            "end_to_end_seconds": round(tot_s, 2),
            "per_wave_seconds": wave_s,
            "per_wave_generated_tokens": wave_toks,
            "warm_waves_2_to_4_seconds": round(warm_s, 2),
            "warm_waves_2_to_4_tok_per_s": round(warm_toks / max(0.01, warm_s), 1),
            "warm_waves_2_to_4_reqs_per_s": round(sum(len(w) for w in waves[1:]) / max(0.01, warm_s), 2),
            "steady_waves_3_to_4_seconds": round(w34_s, 2),
            "steady_waves_3_to_4_tok_per_s": round(w34_toks / max(0.01, w34_s), 1),
            "wave1_qa_f1": round(100.0 * statistics.mean(w1_f1s), 2) if w1_f1s else 0.0,
            "waves2_to_4_qa_f1": round(100.0 * statistics.mean(reuse_f1s), 2) if reuse_f1s else 0.0,
            "waves3_to_4_qa_f1": round(100.0 * statistics.mean(steady_f1s), 2) if steady_f1s else 0.0,
            "nvidia_smi_used_mib": _query_visible_gpu_used_mib(),
        }

    wanted = ["1", "2", "3", "4"] if suites == "all" else list(suites)
    updates: dict = {"engine": f"Official SGLang 1.0.1 FP8 (kernel_hicache={enable_hicache})"}
    if "1" in wanted:
        s1 = json.loads((work_dir / "suite1_mooncake_untouched_toolagent512.json").read_text("utf-8"))
        updates["suite1_mooncake_untouched_toolagent512"] = _replay_sgl(s1)
        _merge_json_output(out_json, updates)
    if "2" in wanted:
        s2 = json.loads((work_dir / "suite2_mooncake_multiturn_mixed512.json").read_text("utf-8"))
        updates["suite2_mooncake_multiturn_mixed512"] = _replay_sgl(s2)
        _merge_json_output(out_json, updates)
    if "3" in wanted:
        w3 = json.loads((work_dir / "suite3_longbench_sharegpt_natural_eos.json").read_text("utf-8"))
        updates["suite3_longbench_sharegpt_natural_eos"] = _replay_sgl_waves(w3)
        _merge_json_output(out_json, updates)
    if "4" in wanted:
        w4 = json.loads((work_dir / "suite4_longbench_over_cap_128docs_natural_eos.json").read_text("utf-8"))
        updates["suite4_longbench_over_cap_128docs_natural_eos"] = _replay_sgl_waves(w4)
        _merge_json_output(out_json, updates)
    eng.shutdown()


# =============================================================================
# SUITE 5: 3x 8B Same-GPU Co-Location on Real Variable-Length LongBench + ShareGPT
# =============================================================================


def prepare_suite5_coloc3(qwen_path: str, llama_path: str, data_dir: Path, work_dir: Path) -> None:
    from transformers import AutoTokenizer

    tok_q = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True)
    tok_l = AutoTokenizer.from_pretrained(llama_path, trust_remote_code=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    lb_dir = data_dir / "data"

    # Collect 72 distinct variable-length LongBench documents (24 for Qwen-A, 24 for Qwen-B, 24 for Llama-C)
    raw_docs: list[tuple[str, str]] = []
    seen_ctx: set[str] = set()
    for subset, fn in (
        ("gov_report", "gov_report.jsonl"),
        ("hotpotqa", "hotpotqa.jsonl"),
        ("musique", "musique.jsonl"),
        ("2wikimqa", "2wikimqa.jsonl"),
        ("multifieldqa_en", "multifieldqa_en.jsonl"),
    ):
        p = lb_dir / fn
        if not p.is_file():
            continue
        for ln in p.read_text("utf-8").split("\n"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            ctx = str(r.get("context", ""))
            if ctx in seen_ctx or not (44000 <= len(ctx) <= 90000):
                continue
            q_ids = tok_q.encode(ctx, add_special_tokens=False)
            l_ids = tok_l.encode(ctx, add_special_tokens=False)
            if 10800 <= len(q_ids) <= 21800 and 10800 <= len(l_ids) <= 21800:
                seen_ctx.add(ctx)
                raw_docs.append((subset, ctx))
                if len(raw_docs) >= 72:
                    break
        if len(raw_docs) >= 72:
            break

    sg_raw: list[str] = []
    sg_p = data_dir / "sharegpt_3000.jsonl"
    if sg_p.is_file():
        for ln in sg_p.read_text("utf-8").split("\n"):
            if not ln.strip():
                continue
            u = str(json.loads(ln).get("user", ""))
            if 400 <= len(u) <= 3500:
                sg_raw.append(u)
            if len(sg_raw) >= 60:
                break

    inst_payloads = []
    tot_unique_toks = 0
    all_doc_lens = []
    for inst_i, (name, is_llama) in enumerate(
        (("Qwen3-8B-Instance-A", False), ("Qwen3-8B-Instance-B", False), ("Llama-3.1-8B-Instance-C", True))
    ):
        tok = tok_l if is_llama else tok_q
        docs_slice = raw_docs[inst_i * 24 : (inst_i + 1) * 24]
        prefixes = []
        warm_reqs = []
        interleaved_reqs = []
        for d_i, (sub, ctx_txt) in enumerate(docs_slice):
            if is_llama:
                hdr = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nRead the following document carefully.\n\nDocument:\n{ctx_txt}"
                w_suf = "\n\nAcknowledge receipt in one word.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                q1_suf = "\n\nSummarize the five most important factual findings, entities, and mechanisms in 5 concise bullet points.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                q2_suf = "\n\nExtract the key dates, numbers, and technical conclusions from the document in 5 concise bullet points.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            else:
                hdr = f"<|im_start|>user\nRead the following document carefully.\n\nDocument:\n{ctx_txt}"
                w_suf = "\n\nAcknowledge receipt in one word.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                q1_suf = "\n\nSummarize the five most important factual findings, entities, and mechanisms in 5 concise bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                q2_suf = "\n\nExtract the key dates, numbers, and technical conclusions from the document in 5 concise bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            p_ids = tok.encode(hdr, add_special_tokens=False)
            prefixes.append(p_ids)
            tot_unique_toks += len(p_ids)
            all_doc_lens.append(len(p_ids))
            warm_reqs.append(p_ids + tok.encode(w_suf, add_special_tokens=False))

        # Two interleaved multi-turn waves over all 24 variable-length LongBench docs + 8 ShareGPT short chats = 56 reqs/instance (168 total!)
        sg_ptr = inst_i * 12
        for turn_i in range(2):
            for d_i, p_ids in enumerate(prefixes):
                suf_str = (
                    (
                        "\n\nSummarize the five most important factual findings, entities, and mechanisms in 5 concise bullet points.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                        if turn_i == 0
                        else "\n\nExtract the key dates, numbers, and technical conclusions from the document in 5 concise bullet points.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                    )
                    if is_llama
                    else (
                        "\n\nSummarize the five most important factual findings, entities, and mechanisms in 5 concise bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                        if turn_i == 0
                        else "\n\nExtract the key dates, numbers, and technical conclusions from the document in 5 concise bullet points.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    )
                )
                interleaved_reqs.append(p_ids + tok.encode(suf_str, add_special_tokens=False))
                if (d_i + 1) % 6 == 0 and sg_ptr < len(sg_raw):
                    u_txt = sg_raw[sg_ptr]
                    sg_ptr += 1
                    sg_msg = (
                        f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{u_txt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                        if is_llama
                        else f"<|im_start|>user\n{u_txt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                    )
                    sg_ids = tok.encode(sg_msg, add_special_tokens=False)[:2048]
                    interleaved_reqs.append(sg_ids)

        inst_payloads.append(
            {
                "name": name,
                "is_llama": is_llama,
                "prefixes": prefixes,
                "warm_reqs": warm_reqs,
                "interleaved_reqs": interleaved_reqs,
            }
        )

    (work_dir / "suite5_coloc3_real_longbench_sharegpt.json").write_text(json.dumps(inst_payloads) + "\n", "utf-8")
    meta_path = work_dir / "workload_metadata.json"
    meta_stats = json.loads(meta_path.read_text("utf-8")) if meta_path.is_file() else {}
    meta_stats["suite5_coloc3_real_longbench_sharegpt"] = {
        "co_located_models": ["Qwen3-8B", "Qwen3-8B", "Meta-Llama-3.1-8B-Instruct"],
        "total_longbench_docs": len(all_doc_lens),
        "docs_per_model": 24,
        "total_unique_doc_tokens": tot_unique_toks,
        "doc_min_toks": min(all_doc_lens),
        "doc_median_toks": int(statistics.median(all_doc_lens)),
        "doc_max_toks": max(all_doc_lens),
        "requests_per_model": len(inst_payloads[0]["interleaved_reqs"]),
        "total_simultaneous_requests": sum(len(x["interleaved_reqs"]) for x in inst_payloads),
    }
    meta_path.write_text(json.dumps(meta_stats, indent=2) + "\n", "utf-8")
    print("Prepared Suite 5 3x8B real LongBench+ShareGPT workload:", json.dumps(meta_stats["suite5_coloc3_real_longbench_sharegpt"], indent=2))


def _precompile_real_suite5_l2_subproc(
    inst_idx: int, model_path: str, repo_root_str: str, work_dir_str: str, out_pt_str: str, res_q
) -> None:
    _setup_imports(Path(repo_root_str))
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    inst = json.loads((Path(work_dir_str) / "suite5_coloc3_real_longbench_sharegpt.json").read_text("utf-8"))[inst_idx]
    warm_reqs = inst["warm_reqs"]

    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        model_path,
        max_num_seqs=16,
        max_model_len=24576,
        max_num_batched_tokens=24576,
        gpu_memory_utilization=0.72,
        enforce_eager=True,
        cpp_fast_scheduler=True,
        chunked_prefill_size=8192,
        latent_dir_max_slots=24,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=1800,
        latent_dir_max_blocks_per_slot=96,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    arch = eng.enable_l1_eviction_latent_archiver(
        max_l2_entries=32,
        min_archive_tokens=4096,
        keep_tail_tokens=48,
        rank_k=384,
        rank_v=384,
        segment_tokens=32768,
        pin_memory=False,
        async_background=False,
        high_watermark_ratio=0.50,
        adaptive_svd_gate=False,
        enable_kl_circuit_breaker=False,
        min_reuse_hits=1,
    )
    for w_req in warm_reqs:
        _ = eng.generate([w_req], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True), use_tqdm=False)
        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 8)
        if vics:
            eng.cpp_fast_engine._archive_eviction_victims(vics)
            for v in vics:
                eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
    torch.cuda.synchronize()
    svd_s = float(arch.stats["total_archive_seconds"])

    # Serialize unpinned L2 entries cleanly to disk for co-located worker
    serial_entries = []
    for key, ent in arch._l2_store.items():
        segs_raw = []
        for sg in ent.l2_segments:
            segs_raw.append(
                {
                    "head_slab": sg.head_slab_pinned.detach().cpu(),
                    "head_manifest": sg.head_manifest,
                    "tail_slab": sg.tail_slab_pinned.detach().cpu(),
                    "tail_manifest": sg.tail_manifest,
                    "head_groups": sg.head_groups,
                    "layer_group_size": sg.layer_group_size,
                    "ctx_len": sg.ctx_len,
                    "rank_k": sg.rank_k,
                    "rank_v": sg.rank_v,
                    "total_pinned_bytes": sg.total_pinned_bytes,
                }
            )
        serial_entries.append(
            {
                "key": key,
                "prefix_tokens": ent.prefix_tokens,
                "num_tokens": ent.num_tokens,
                "segment_tokens_used": ent.segment_tokens_used,
                "segs": segs_raw,
            }
        )
    torch.save(serial_entries, out_pt_str)
    n_arch = len(serial_entries)
    eng.exit()
    res_q.put((n_arch, svd_s))


def _hayate_s5_worker(
    inst_idx: int, model_path: str, repo_root_str: str, work_dir_str: str, pt_path_str: str, ready_ev, go_ev, res_q
) -> None:
    _setup_imports(Path(repo_root_str))
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.l1_eviction_archiver import ArchivedTopicEntry
    from tinyvllm.lora.paged_latent_index_pool import PinnedLatentDirectoryHostEntry
    from tinyvllm.sampling_params import SamplingParams

    inst = json.loads((Path(work_dir_str) / "suite5_coloc3_real_longbench_sharegpt.json").read_text("utf-8"))[inst_idx]
    warm_reqs = inst["warm_reqs"]
    q_inter = inst["interleaved_reqs"]

    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        model_path,
        max_num_seqs=32,
        max_model_len=2560,
        max_num_batched_tokens=4096,
        max_kvcache_blocks=68,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=24,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=1800,
        latent_dir_max_blocks_per_slot=96,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=1,
    )
    arch = eng.enable_l1_eviction_latent_archiver(
        max_l2_entries=32,
        min_archive_tokens=4096,
        keep_tail_tokens=48,
        rank_k=384,
        rank_v=384,
        segment_tokens=32768,
        pin_memory=False,
        async_background=False,
        min_reuse_hits=1,
    )
    serial_entries = torch.load(pt_path_str, weights_only=False)
    for item in serial_entries:
        l2_segs = [
            PinnedLatentDirectoryHostEntry(
                head_slab_pinned=sg["head_slab"],
                head_manifest=sg["head_manifest"],
                tail_slab_pinned=sg["tail_slab"],
                tail_manifest=sg["tail_manifest"],
                head_groups=sg["head_groups"],
                layer_group_size=sg["layer_group_size"],
                ctx_len=sg["ctx_len"],
                rank_k=sg["rank_k"],
                rank_v=sg["rank_v"],
                total_pinned_bytes=sg["total_pinned_bytes"],
            )
            for sg in item["segs"]
        ]
        arch._l2_store[item["key"]] = ArchivedTopicEntry(
            key=item["key"],
            prefix_tokens=tuple(item["prefix_tokens"]),
            num_tokens=int(item["num_tokens"]),
            l2_segments=l2_segs,
            segment_tokens_used=int(item["segment_tokens_used"]),
        )
    # Promote all 24 real LongBench documents into GPU L0 slots 1..24 so Host RAM = 0 GB during serving!
    for w_req in warm_reqs:
        _ = arch.match_and_promote_if_needed(w_req, model=eng.model_runner.model)
    for ent in arch._l2_store.values():
        ent.l2_segments = []
    del serial_entries
    gc.collect()
    torch.cuda.empty_cache()

    _ = eng.generate(q_inter[:4], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    torch.cuda.synchronize()
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    outs = eng.generate(q_inter, SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=False), use_tqdm=False)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gen_toks = sum(len(o["token_ids"]) for o in outs)
    res_q.put((inst_idx, dt, gen_toks, 0.0, _query_visible_gpu_used_mib()))
    time.sleep(0.5)
    eng.exit()


def _vllm_s5_worker(inst_idx: int, model_path: str, work_dir_str: str, offload_mode: str, lmcache_port: int, ready_ev, go_ev, res_q) -> None:
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    inst = json.loads((Path(work_dir_str) / "suite5_coloc3_real_longbench_sharegpt.json").read_text("utf-8"))[inst_idx]
    warm_reqs = [{"prompt_token_ids": x} for x in inst["warm_reqs"]]
    q_inter = [{"prompt_token_ids": x} for x in inst["interleaved_reqs"]]
    kw = {}
    if offload_mode == "native":
        kw = {"kv_cache_memory_bytes": int(5.6 * (1024**3)), "kv_offloading_size": 64.0, "kv_offloading_backend": "native"}
    elif offload_mode == "lmcache":
        port_use = int(lmcache_port) + (2 if inst_idx == 2 else 0)
        kw = {
            "kv_transfer_config": KVTransferConfig(
                kv_connector="LMCacheMPConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"lmcache.mp.port": port_use},
            )
        }
    else:
        kw = {"kv_cache_memory_bytes": int(5.6 * (1024**3))}
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        max_model_len=24576,
        max_num_seqs=32,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.29,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enforce_eager=False,
        **kw,
    )
    if offload_mode in ("native", "lmcache"):
        _ = llm.generate(warm_reqs, SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    else:
        _ = llm.generate(warm_reqs[:2], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    outs = llm.generate(q_inter, SamplingParams(temperature=0.0, max_tokens=128, ignore_eos=False), use_tqdm=False)
    dt = time.perf_counter() - t0
    gen_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    res_q.put((inst_idx, dt, gen_toks, 0.0, _query_visible_gpu_used_mib()))
    time.sleep(0.5)


def _sglang_s5_worker(inst_idx: int, model_path: str, work_dir_str: str, enable_hicache: bool, ready_ev, go_ev, res_q) -> None:
    import sglang as sgl

    inst = json.loads((Path(work_dir_str) / "suite5_coloc3_real_longbench_sharegpt.json").read_text("utf-8"))[inst_idx]
    warm_reqs = inst["warm_reqs"]
    q_inter = inst["interleaved_reqs"]
    extra = {}
    if enable_hicache:
        extra = {
            "enable_hierarchical_cache": True,
            "hicache_size": 64,
            "hicache_io_backend": "kernel",
            "hicache_write_policy": "write_through",
        }
    eng = sgl.Engine(
        model_path=model_path,
        port=_pick_free_port(),
        dtype="bfloat16",
        kv_cache_dtype="fp8_e4m3",
        attention_backend="flashinfer",
        mem_fraction_static=0.88,
        max_total_tokens=76800,
        context_length=24576,
        max_running_requests=32,
        chunked_prefill_size=8192,
        disable_cuda_graph=False,
        log_level="error",
        **extra,
    )
    if enable_hicache:
        _ = eng.generate(input_ids=warm_reqs, sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
    else:
        _ = eng.generate(input_ids=warm_reqs[:2], sampling_params={"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
    ready_ev.set()
    go_ev.wait()
    t0 = time.perf_counter()
    outs = eng.generate(input_ids=q_inter, sampling_params={"temperature": 0.0, "max_new_tokens": 128, "ignore_eos": False})
    dt = time.perf_counter() - t0
    gen_toks = sum(int(o.get("meta_info", {}).get("completion_tokens", 1)) for o in outs)
    res_q.put((inst_idx, dt, gen_toks, 0.0, _query_visible_gpu_used_mib()))
    time.sleep(0.5)
    eng.shutdown()


def _run_suite5_coloc3_driver(
    mode_tag: str,
    qwen_path: str,
    llama_path: str,
    repo_root: Path,
    work_dir: Path,
    out_json: Path,
    *,
    lmcache_port: int = 65460,
) -> None:
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    specs = [
        (0, qwen_path, "Qwen3-8B-Instance-A"),
        (1, qwen_path, "Qwen3-8B-Instance-B"),
        (2, llama_path, "Llama-3.1-8B-Instance-C"),
    ]
    tot_svd_s = 0.0
    pt_paths = [str(work_dir / f"s5_real_l2_inst_{idx}.pt") for idx in range(3)]
    if mode_tag == "s5_hayate":
        pre_q: mp.Queue = ctx.Queue()
        for idx, m_path, _ in specs:
            pp = ctx.Process(
                target=_precompile_real_suite5_l2_subproc,
                args=(idx, m_path, str(repo_root), str(work_dir), pt_paths[idx], pre_q),
            )
            pp.start()
            pp.join(timeout=600.0)
            if pp.exitcode != 0:
                raise RuntimeError(f"Suite 5 precompile idx={idx} failed with exitcode={pp.exitcode}")
            _n_arch, svd_s = pre_q.get(timeout=30.0)
            tot_svd_s += float(svd_s)

    ready_evs = [ctx.Event() for _ in range(3)]
    go_ev = ctx.Event()
    res_q: mp.Queue = ctx.Queue()
    procs = []
    for idx, m_path, _ in specs:
        if mode_tag == "s5_hayate":
            p = ctx.Process(
                target=_hayate_s5_worker,
                args=(idx, m_path, str(repo_root), str(work_dir), pt_paths[idx], ready_evs[idx], go_ev, res_q),
            )
        elif mode_tag in ("s5_vllm_gpu", "s5_vllm_native", "s5_vllm_lmcache"):
            off = {"s5_vllm_gpu": "none", "s5_vllm_native": "native", "s5_vllm_lmcache": "lmcache"}[mode_tag]
            p = ctx.Process(target=_vllm_s5_worker, args=(idx, m_path, str(work_dir), off, lmcache_port, ready_evs[idx], go_ev, res_q))
        else:
            hc = mode_tag == "s5_sglang_hicache"
            p = ctx.Process(target=_sglang_s5_worker, args=(idx, m_path, str(work_dir), hc, ready_evs[idx], go_ev, res_q))
        p.start()
        if not ready_evs[idx].wait(timeout=900.0):
            raise RuntimeError(f"Suite 5 worker {mode_tag} idx={idx} timeout")
        procs.append(p)

    peak_mib = _query_visible_gpu_used_mib()
    t_w0 = time.perf_counter()
    go_ev.set()
    per_inst_s = {}
    tot_gen_toks = 0
    for _ in range(3):
        i_idx, dt_s, g_toks, _svd_unused, mib = res_q.get(timeout=2400.0)
        per_inst_s[specs[i_idx][2]] = round(dt_s, 2)
        tot_gen_toks += int(g_toks)
        peak_mib = max(peak_mib, int(mib))
    wall_s = time.perf_counter() - t_w0
    for p in procs:
        p.join(timeout=30.0)

    res_obj = {
        "simultaneous_wall_seconds": round(wall_s, 2),
        "per_instance_seconds": per_inst_s,
        "total_generated_tokens": tot_gen_toks,
        "aggregate_card_tok_per_s": round(tot_gen_toks / wall_s, 1),
        "nvidia_smi_peak_used_mib": peak_mib,
    }
    if mode_tag == "s5_hayate":
        res_obj["real_kv_zero_forward_svd_compile_seconds_all_72docs"] = round(tot_svd_s, 2)
    _merge_json_output(out_json, {"suite5_coloc3_real_longbench_sharegpt": res_obj})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Real Open-Source Variable-Length Trace & Corpus Showdown (Mooncake FAST'25 + THUDM/LongBench + ShareGPT)"
    )
    parser.add_argument("--mode", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--llama-path", default="")
    parser.add_argument("--data-dir", default="")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--lmcache-port", type=int, default=65440)
    parser.add_argument("--suites", default="all", help="Subset of suites to run: all, 123, 4, 1, 2, 3")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    work_p = Path(args.work_dir)
    repo_p = Path(args.repo_root).resolve()

    if args.mode == "prepare":
        prepare_real_workloads(args.model_path, Path(args.data_dir), work_p)
        return
    if args.mode == "prepare_suite4":
        prepare_suite4_only(args.model_path, Path(args.data_dir), work_p)
        return
    if args.mode == "prepare_suite5":
        prepare_suite5_coloc3(args.model_path, args.llama_path, Path(args.data_dir), work_p)
        return

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "hayate_2hit":
        _run_hayate_real_traces(args.model_path, repo_p, work_p, out_p, min_reuse_hits=2, suites=args.suites)
    elif args.mode == "hayate_1hit":
        _run_hayate_real_traces(args.model_path, repo_p, work_p, out_p, min_reuse_hits=1, suites=args.suites)
    elif args.mode == "vllm035_gpu":
        _run_vllm035_real_traces(args.model_path, work_p, out_p, offload_mode="none", suites=args.suites)
    elif args.mode == "vllm035_native_offload":
        _run_vllm035_real_traces(args.model_path, work_p, out_p, offload_mode="native", suites=args.suites)
    elif args.mode == "vllm035_lmcache059":
        _run_vllm035_real_traces(
            args.model_path, work_p, out_p, offload_mode="lmcache", lmcache_port=args.lmcache_port, suites=args.suites
        )
    elif args.mode == "sglang101_gpu":
        _run_sglang101_real_traces(args.model_path, work_p, out_p, enable_hicache=False, suites=args.suites)
    elif args.mode == "sglang101_kernel_hicache":
        _run_sglang101_real_traces(args.model_path, work_p, out_p, enable_hicache=True, suites=args.suites)
    elif args.mode in ("s5_hayate", "s5_vllm_gpu", "s5_vllm_native", "s5_vllm_lmcache", "s5_sglang_gpu", "s5_sglang_hicache"):
        _run_suite5_coloc3_driver(
            args.mode, args.model_path, args.llama_path, repo_p, work_p, out_p, lmcache_port=args.lmcache_port
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()
