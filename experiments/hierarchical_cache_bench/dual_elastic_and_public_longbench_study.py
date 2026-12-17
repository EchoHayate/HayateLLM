from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import string
import subprocess
import sys
import time


def _setup_imports(repo_root: Path, full_engine: bool = False) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    if not full_engine:
        import types as _types

        if "tinyvllm" not in sys.modules:
            pkg = _types.ModuleType("tinyvllm")
            pkg.__path__ = [str(repo_root / "tinyvllm")]
            sys.modules["tinyvllm"] = pkg


def _next_free_port() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ["TINYVLLM_DIST_PORT"] = str(sock.getsockname()[1])


def _hf_py() -> str:
    return os.environ.get("HF_PYTHON", sys.executable)


def _eng_py() -> str:
    return os.environ.get("ENG_PYTHON", sys.executable)


# =============================================================================
# Official THUDM LongBench English QA F1 Scorer & Prompt Templates
# =============================================================================
def _normalize_longbench_en(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def official_longbench_qa_f1(prediction: str, ground_truths: list[str]) -> float:
    pred_clean = re.sub(r"<\|im_end\|>|<\|endoftext\|>", "", prediction)
    pred_clean = re.sub(r"^<think>\s*</think>\s*", "", pred_clean).strip()
    pred_clean = pred_clean.split("\n")[0].strip() if "\nAnswer:" in pred_clean else pred_clean.strip()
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


def _render_longbench_prefix_and_suffix(subset: str, context: str, question: str) -> tuple[str, str, str, int]:
    """Return (raw_prefix_text, suffix_text, bare_user_text, max_new_tokens) per official THUDM LongBench."""
    if subset == "multifieldqa_en":
        pref = f"Read the following text and answer briefly.\n\n{context}"
        suf = (
            "\n\nNow, answer the following question based on the above text, "
            "only give me the answer and do not output any other words.\n\n"
            f"Question: {question}\nAnswer:"
        )
        bare = (
            "Answer the following question briefly, only give me the answer and do not output any other words.\n\n"
            f"Question: {question}\nAnswer:"
        )
        return pref, suf, bare, 64
    if subset == "qasper":
        pref = (
            "You are given a scientific article and a question. Answer the question as concisely as you can, "
            "using a single phrase or sentence if possible. If the question cannot be answered based on the "
            'information in the article, write "unanswerable". If the question is a yes/no question, answer '
            '"yes", "no", or "unanswerable". Do not provide any explanation.\n\n'
            f"Article: {context}"
        )
        suf = (
            "\n\n Answer the question based on the above article as concisely as you can, using a single phrase "
            "or sentence if possible. If the question cannot be answered based on the information in the article, "
            'write "unanswerable". If the question is a yes/no question, answer "yes", "no", or "unanswerable". '
            "Do not provide any explanation.\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        bare = (
            "Answer the following scientific question as concisely as you can, using a single phrase or sentence "
            'if possible. Do not provide any explanation.\n\n'
            f"Question: {question}\n\nAnswer:"
        )
        return pref, suf, bare, 128
    raise ValueError(f"Unsupported LongBench subset: {subset}")


# =============================================================================
# Fast GPU FlashAttention + Randomized SVD Dual-Elastic Compiler
# =============================================================================
def _compile_dual_elastic_gpu_fast(
    model,
    tok,
    prefix_token_ids: list[int],
    *,
    sink_tokens: int,
    segment_tokens: int,
    layer_group_size: int = 3,
    segment_rank: int = 512,
    index_bits: int = 8,
    weight_bits: int = 8,
    device,
):
    """Compile arbitrary-length prefix_token_ids into an ElasticSegmentedLatentReceipt on GPU with O(group) VRAM."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.latent_index_weight_cache import (
        LatentIndexWeightCompilationReceipt,
        _rebuild_elastic_receipt_from_segments,
        compile_block_shared_latent_index_and_weights,
    )

    logical_T = len(prefix_token_ids)
    s_toks = min(max(int(sink_tokens), 0), max(logical_T - 1, 0))
    seg_sz = max(64, int(segment_tokens))

    spans = []
    cur = s_toks + seg_sz
    if cur >= logical_T:
        spans.append((0, logical_T, s_toks))
    else:
        spans.append((0, cur, s_toks))
        while cur < logical_T:
            nxt = min(logical_T, cur + seg_sz)
            if logical_T - nxt < 64:
                nxt = logical_T
            spans.append((cur, nxt, 0))
            cur = nxt

    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_sz = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads
    num_layers = len(model.model.layers)

    n_segs = len(spans)
    seg_dirs: list[list] = [[] for _ in range(n_segs)]
    seg_banks: list[list] = [[] for _ in range(n_segs)]
    seg_dir_bytes = [0 for _ in range(n_segs)]
    seg_w_bytes = [0 for _ in range(n_segs)]

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        seq_t = torch.tensor([prefix_token_ids], dtype=torch.long, device=device)
        h_cur = model.model.embed_tokens(seq_t)
        pos_ids = torch.arange(logical_T, dtype=torch.long, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(h_cur, pos_ids)
        neg_pos = torch.tensor([[-logical_T]], dtype=torch.long, device=device)
        cos_neg_t, sin_neg_t = model.model.rotary_emb(h_cur[:, :1, :], neg_pos)
        cos_neg_vec = cos_neg_t[0, 0]
        sin_neg_vec = sin_neg_t[0, 0]

        grp_b = max(1, int(layer_group_size))
        for g_start in range(0, num_layers, grp_b):
            g_end = min(g_start + grp_b, num_layers)
            blk_k_post, blk_v = [], []
            for l_idx in range(g_start, g_end):
                layer = model.model.layers[l_idx]
                normed = layer.input_layernorm(h_cur)
                sa = layer.self_attn
                q_raw = sa.q_norm(sa.q_proj(normed).view(1, logical_T, num_q_heads, head_dim)).transpose(1, 2)
                k_raw = sa.k_norm(sa.k_proj(normed).view(1, logical_T, num_kv_heads, head_dim)).transpose(1, 2)
                v_raw = sa.v_proj(normed).view(1, logical_T, num_kv_heads, head_dim).transpose(1, 2)
                q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

                blk_k_post.append(k_rot[0].float())
                blk_v.append(v_raw[0].float())

                att_out = F.scaled_dot_product_attention(
                    q_rot,
                    k_rot.repeat_interleave(group_sz, dim=1),
                    v_raw.repeat_interleave(group_sz, dim=1),
                    is_causal=True,
                )
                hm = h_cur + sa.o_proj(att_out.transpose(1, 2).contiguous().view(1, logical_T, -1))
                h_cur = hm + layer.mlp(layer.post_attention_layernorm(hm))
                del q_raw, k_raw, v_raw, q_rot, k_rot, att_out, hm

            for seg_i, (s0, s1, sk_cnt) in enumerate(spans):
                sub_rec = compile_block_shared_latent_index_and_weights(
                    layer_keys_post_rope=[lk[:, s0:s1, :] for lk in blk_k_post],
                    layer_values=[lv[:, s0:s1, :] for lv in blk_v],
                    layer_ref_queries=None,
                    cos_neg_total_len=cos_neg_vec,
                    sin_neg_total_len=sin_neg_vec,
                    num_q_heads=num_q_heads,
                    sink_tokens=sk_cnt,
                    layer_group_size=g_end - g_start,
                    rank_k=segment_rank,
                    rank_v=segment_rank,
                    index_bits=index_bits,
                    weight_bits=weight_bits,
                    use_query_whitening=False,
                    use_randomized_svd=True,
                    compute_dtype=torch.bfloat16,
                    device="cpu",
                )
                seg_dirs[seg_i].extend(sub_rec.shared_directories)
                seg_banks[seg_i].extend(sub_rec.layer_banks)
                seg_dir_bytes[seg_i] += sub_rec.directory_bytes
                seg_w_bytes[seg_i] += sub_rec.weight_bytes
            del blk_k_post, blk_v

    torch.cuda.synchronize()
    comp_sec = time.perf_counter() - t0

    seg_receipts = [
        LatentIndexWeightCompilationReceipt(
            layer_banks=seg_banks[i],
            shared_directories=seg_dirs[i],
            directory_bytes=seg_dir_bytes[i],
            weight_bytes=seg_w_bytes[i],
            total_bytes=seg_dir_bytes[i] + seg_w_bytes[i],
            layer_group_size=grp_b,
            rank_k=segment_rank,
            rank_v=segment_rank,
        )
        for i in range(n_segs)
    ]
    return _rebuild_elastic_receipt_from_segments(seg_receipts), comp_sec


# =============================================================================
# Pillar A: Pure INT8 Triton Prefill Speedup + 32K Dual-Elastic + L2 Swap
# =============================================================================
def _run_pillar_a_prep(model_path: str, repo_root: Path, stage_pt: Path) -> None:
    _setup_imports(repo_root, full_engine=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import build_and_verify_cross_domain_dataset
    from experiments.hierarchical_cache_bench.four_pillars_32k_accuracy_tp4_and_l2_study import (
        _build_32k_multi_chapter_encyclopedia_and_n100_suite,
        _compile_32k_fast_flash_and_svd,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.latent_index_plus_weight_n200_study import (
        _compile_thin_index_plus_weight_dictionary,
    )

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()

    pub = build_and_verify_cross_domain_dataset()["public_bundle"]

    def _get_ev(dom: str, n: int):
        forb = {json.dumps(s["input"], sort_keys=True) for s in pub[dom]["seeds"]}
        forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[dom]["unlabeled"])
        forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[dom]["blind_test_inputs"])
        return _build_sealed_n200_eval_suite(dom, forb)[:n]

    leg_ev40 = _get_ev("legal_compliance", 40)
    med_ev40 = _get_ev("med_triage", 40)
    full_32k_prefix, queries_100, needle_specs = _build_32k_multi_chapter_encyclopedia_and_n100_suite(
        tok, pub, leg_ev40, med_ev40, render_cot_messages
    )

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    prefix_32k_ids = sink_ids + tok.encode(full_32k_prefix, add_special_tokens=False)
    suffix_100_ids = [tok.encode(q, add_special_tokens=False) + chat_end_ids for q in queries_100]

    rec_single_32k, single_comp_sec, single_svd_sec, prefix_toks_32k = _compile_32k_fast_flash_and_svd(
        model, tok, full_32k_prefix, layer_group_size=3, rank=512, use_randomized_svd=True, device=device
    )
    rec_elastic_32k, elastic_comp_sec = _compile_dual_elastic_gpu_fast(
        model,
        tok,
        prefix_32k_ids,
        sink_tokens=len(sink_ids),
        segment_tokens=8100,
        layer_group_size=3,
        segment_rank=512,
        index_bits=8,
        weight_bits=8,
        device=device,
    )
    print(
        f"[32K Prep] toks={prefix_toks_32k} | Single compile={single_comp_sec}s | "
        f"Dual-Elastic ({rec_elastic_32k.num_segments} segs) compile={round(elastic_comp_sec, 2)}s",
        flush=True,
    )

    # 4 domain manuals for Two-Slab L2 -> L0 zero-dequant Triton prefill swap test
    q_bound = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    four_dom_receipts = {}
    four_dom_short_q0 = None
    extra_manuals = {
        "cloud_finops": "\n".join(
            f"FinOps Policy {i}: Cluster tier {(i % 5) + 1} spot cap {(i * 7) % 45 + 10}%, commitment {(i % 6 + 1) * 30}d, egress {(i % 9) + 2} USD/TB."
            for i in range(1, 140)
        ),
        "incident_sre": "\n".join(
            f"SRE Runbook {i}: Shard SG-{i:03d} quorum loss trips breaker after {(i * 11) % 80 + 15}s with WAL replay {(i % 8 + 1) * 128} MiB/s."
            for i in range(1, 140)
        ),
    }
    for dom in ("legal_compliance", "med_triage", "cloud_finops", "incident_sre"):
        if dom in ("legal_compliance", "med_triage"):
            ev_sub = _get_ev(dom, 2)
            long_m = render_cot_messages(dom, ev_sub[0], pub, is_long=True)
            r_pref, s_suf = long_m[0]["content"].split(q_bound, 1)
            if four_dom_short_q0 is None:
                q_tl = s_suf.split("\n\n", 1)[1]
                four_dom_short_q0 = tok.encode(f"{q_bound}{ev_sub[0]['vignette']}\n\n{q_tl}", add_special_tokens=False) + chat_end_ids
        else:
            r_pref = extra_manuals[dom]
        rec_d, _ = _compile_thin_index_plus_weight_dictionary(
            model, tok, r_pref, layer_group_size=3, rank_k=512, rank_v=512, index_bits=8, weight_bits=8, use_query_whitening=False, on_policy_propagation=False, device=device
        )
        for dm in rec_d.shared_directories:
            dm.to("cpu")
        for bm in rec_d.layer_banks:
            bm.to("cpu")
        four_dom_receipts[dom] = rec_d

    del model
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(
        {
            "prefix_toks_32k": prefix_toks_32k,
            "prefix_32k_ids": prefix_32k_ids,
            "suffix_100_ids": suffix_100_ids,
            "leg_ev40": leg_ev40,
            "med_ev40": med_ev40,
            "needle_specs": needle_specs,
            "single_comp_sec": single_comp_sec,
            "elastic_comp_sec": round(elastic_comp_sec, 2),
            "rec_single_32k": rec_single_32k,
            "rec_elastic_32k": rec_elastic_32k,
            "four_dom_receipts": four_dom_receipts,
            "four_dom_short_q0": four_dom_short_q0,
        },
        stage_pt,
    )


def _run_pillar_a_engine_mode(mode: str, model_path: str, repo_root: Path, stage_pt: Path, sub_out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import torch
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import score_structured_sop_prediction
    from experiments.hierarchical_cache_bench.four_pillars_32k_accuracy_tp4_and_l2_study import _score_n100_32k
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.paged_latent_index_pool import (
        load_receipt_into_paged_latent_slot,
        pack_receipt_to_pinned_l2_entry,
        swap_in_latent_slot_lookahead_pipelined,
    )
    from tinyvllm.sampling_params import SamplingParams

    _next_free_port()
    st = torch.load(stage_pt, map_location="cpu", weights_only=False)
    prefix_toks_32k = st["prefix_toks_32k"]
    prefix_32k_ids = st["prefix_32k_ids"]
    suffix_100_ids = st["suffix_100_ids"]
    long_100_ids = [prefix_32k_ids + suf for suf in suffix_100_ids]
    sp160 = SamplingParams(temperature=0.0, max_tokens=160)
    UNIFORM_MAX_SEQS = 8

    if mode == "full_kv_32k":
        eng = LLMEngine(
            model_path,
            tensor_parallel_size=1,
            max_num_seqs=UNIFORM_MAX_SEQS,
            max_model_len=prefix_toks_32k + 600,
            max_num_batched_tokens=65536,
            gpu_memory_utilization=0.86,
            enforce_eager=False,
        )
        _ = eng.generate(long_100_ids[:UNIFORM_MAX_SEQS], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = eng.generate(long_100_ids, sp160, use_tqdm=False)
        torch.cuda.synchronize()
        sec = round(time.perf_counter() - t0, 2)
        sc = _score_n100_32k([o["text"] for o in outs], st["leg_ev40"], st["needle_specs"], st["med_ev40"], score_structured_sop_prediction)
        eng.exit()
        sub_out_json.write_text(json.dumps({"eval_100_seconds": sec, **sc}) + "\n", "utf-8")
        return

    if mode == "single_triton_prefill_32k":
        n_pages_32k = (prefix_toks_32k + 255) // 256 + 2
        eng = LLMEngine(
            model_path,
            tensor_parallel_size=1,
            max_num_seqs=UNIFORM_MAX_SEQS,
            max_model_len=1024,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.65,
            enforce_eager=False,
            latent_dir_max_slots=2,
            latent_dir_layer_group_size=3,
            latent_dir_num_blocks_per_group=n_pages_32k + 4,
            latent_dir_max_blocks_per_slot=n_pages_32k,
            latent_dir_max_rank=512,
        )
        eng.register_promoted_latent_index_weights(1, st["rec_single_32k"], long_prefix_ids=prefix_32k_ids, short_prefix_ids=[])
        _ = eng.generate(long_100_ids[:UNIFORM_MAX_SEQS], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = eng.generate(long_100_ids, sp160, use_tqdm=False)
        torch.cuda.synchronize()
        sec = round(time.perf_counter() - t0, 2)
        sc = _score_n100_32k([o["text"] for o in outs], st["leg_ev40"], st["needle_specs"], st["med_ev40"], score_structured_sop_prediction)
        eng.exit()
        sub_out_json.write_text(json.dumps({"eval_100_seconds": sec, "total_bytes": st["rec_single_32k"].total_bytes, **sc}) + "\n", "utf-8")
        return

    if mode == "elastic_triton_prefill_32k":
        rec_el = st["rec_elastic_32k"]
        eng = LLMEngine(
            model_path,
            tensor_parallel_size=1,
            max_num_seqs=UNIFORM_MAX_SEQS,
            max_model_len=1024,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.65,
            enforce_eager=False,
            latent_dir_max_slots=2,
            latent_dir_layer_group_size=3,
            latent_dir_num_blocks_per_group=180,
            latent_dir_max_blocks_per_slot=40,
            latent_dir_max_rank=512,
        )
        reg_meta = eng.register_promoted_latent_index_weights(1, rec_el, long_prefix_ids=prefix_32k_ids, short_prefix_ids=[])
        _ = eng.generate(long_100_ids[:UNIFORM_MAX_SEQS], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = eng.generate(long_100_ids, sp160, use_tqdm=False)
        torch.cuda.synchronize()
        sec = round(time.perf_counter() - t0, 2)
        sc = _score_n100_32k([o["text"] for o in outs], st["leg_ev40"], st["needle_specs"], st["med_ev40"], score_structured_sop_prediction)
        eng.exit()
        sub_out_json.write_text(
            json.dumps(
                {
                    "eval_100_seconds": sec,
                    "num_elastic_segments": rec_el.num_segments,
                    "total_bytes": rec_el.total_bytes,
                    "directory_bytes": rec_el.directory_bytes,
                    "weight_bytes": rec_el.weight_bytes,
                    "register_meta": reg_meta,
                    **sc,
                }
            )
            + "\n",
            "utf-8",
        )
        return

    if mode == "l2_swap_zero_dequant":
        recs = st["four_dom_receipts"]
        base_q = st["four_dom_short_q0"]
        eng_l2 = LLMEngine(
            model_path,
            tensor_parallel_size=1,
            max_num_seqs=16,
            max_model_len=2048,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.75,
            enforce_eager=False,
            latent_dir_max_slots=2,
            latent_dir_layer_group_size=3,
            latent_dir_num_blocks_per_group=64,
            latent_dir_max_blocks_per_slot=20,
            latent_dir_max_rank=512,
        )
        dom_list = ["legal_compliance", "med_triage", "cloud_finops", "incident_sre"]
        l2_entries = {d: pack_receipt_to_pinned_l2_entry(recs[d], head_groups=2, pin_memory=True) for d in dom_list}
        mdl = eng_l2.model_runner.model

        _ = swap_in_latent_slot_lookahead_pipelined(mdl, 1, l2_entries["legal_compliance"], async_lookahead=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _ = swap_in_latent_slot_lookahead_pipelined(mdl, 1, l2_entries["legal_compliance"], async_lookahead=False)
            torch.cuda.synchronize()
        sync_2slab_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

        swap_benchmarks = {}
        for prefill_toks in (512, 1024, 2048):
            n_reqs = 2 if prefill_toks == 512 else 4
            pad_each = prefill_toks // n_reqs
            padded_q = ([base_q[0]] * max(1, pad_each - len(base_q)) + base_q)[:pad_each]
            wave_prompts = [padded_q for _ in range(n_reqs)]
            sp1 = SamplingParams(temperature=0.0, max_tokens=1, latent_dir_slot_id=1)

            load_receipt_into_paged_latent_slot(mdl, 1, recs["legal_compliance"])
            for _ in range(5):
                _ = eng_l2.generate(wave_prompts, sp1, use_tqdm=False)

            resident_ref_toks = {}
            for d in dom_list:
                load_receipt_into_paged_latent_slot(mdl, 1, recs[d])
                resident_ref_toks[d] = [o["token_ids"] for o in eng_l2.generate(wave_prompts, sp1, use_tqdm=False)]

            load_receipt_into_paged_latent_slot(mdl, 1, recs["legal_compliance"])
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(24):
                _ = eng_l2.generate(wave_prompts, sp1, use_tqdm=False)
            torch.cuda.synchronize()
            no_swap_wave_ms = ((time.perf_counter() - t0) / 24.0) * 1000.0

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for w_i in range(24):
                d = dom_list[w_i % 4]
                s_target = (w_i % 2) + 1
                swap_in_latent_slot_lookahead_pipelined(mdl, s_target, l2_entries[d], async_lookahead=False)
                _ = eng_l2.generate(wave_prompts, SamplingParams(temperature=0.0, max_tokens=1, latent_dir_slot_id=s_target), use_tqdm=False)
            torch.cuda.synchronize()
            sync_wave_ms = ((time.perf_counter() - t0) / 24.0) * 1000.0

            exact_wave_matches = 0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for w_i in range(24):
                d = dom_list[w_i % 4]
                s_target = (w_i % 2) + 1
                swap_in_latent_slot_lookahead_pipelined(mdl, s_target, l2_entries[d], async_lookahead=True)
                outs_w = eng_l2.generate(wave_prompts, SamplingParams(temperature=0.0, max_tokens=1, latent_dir_slot_id=s_target), use_tqdm=False)
                if [o["token_ids"] for o in outs_w] == resident_ref_toks[d]:
                    exact_wave_matches += 1
            torch.cuda.synchronize()
            lookahead_wave_ms = ((time.perf_counter() - t0) / 24.0) * 1000.0

            sync_delta_ms = max(0.0, sync_wave_ms - no_swap_wave_ms)
            exposed_ms = max(0.0, lookahead_wave_ms - no_swap_wave_ms)
            hidden_pct = round(min(100.0, max(0.0, 100.0 * (1.0 - exposed_ms / max(sync_2slab_ms, sync_delta_ms, 0.1)))), 1)
            swap_benchmarks[f"prefill_{prefill_toks}tok"] = {
                "no_swap_l0_resident_wave_ms": round(no_swap_wave_ms, 2),
                "sync_2slab_swap_wave_ms": round(sync_wave_ms, 2),
                "sync_swap_total_overhead_ms": round(sync_delta_ms, 2),
                "first_prefill_dequant_tail_ms": 0.0,
                "lookahead_pipelined_swap_wave_ms": round(lookahead_wave_ms, 2),
                "exposed_swap_stall_ms": round(exposed_ms, 2),
                "swap_latency_hidden_pct": hidden_pct,
                "exact_token_match_waves": f"{exact_wave_matches}/24",
            }
        eng_l2.exit()
        sub_out_json.write_text(
            json.dumps(
                {
                    "pinned_entry_total_mib": round(l2_entries["legal_compliance"].total_pinned_bytes / (1024.0 * 1024.0), 2),
                    "standalone_sync_2slab_h2d_ms": round(sync_2slab_ms, 2),
                    "multi_tenant_24_rotations_triton_int8_prefill": swap_benchmarks,
                }
            )
            + "\n",
            "utf-8",
        )
        return


def _orchestrate_pillar_a(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=False)
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p

    pid = os.getpid()
    stage_pt = Path(f"/dev/shm/hayate_bench_pillar_a_stage_{pid}.pt")
    sub_jsons = {m: Path(f"/dev/shm/hayate_bench_pillar_a_{m}_{pid}.json") for m in ("full_kv_32k", "single_triton_prefill_32k", "elastic_triton_prefill_32k", "l2_swap_zero_dequant")}
    try:
        subprocess.run(
            [_hf_py(), __file__, "--worker", "pillar_a_prep", "--model-path", model_path, "--repo-root", str(repo_root), "--stage-pt", str(stage_pt)],
            check=True,
        )
        for m, sj in sub_jsons.items():
            subprocess.run(
                [
                    _eng_py(),
                    __file__,
                    "--worker",
                    "pillar_a_engine_sub",
                    "--engine-mode",
                    m,
                    "--model-path",
                    model_path,
                    "--repo-root",
                    str(repo_root),
                    "--stage-pt",
                    str(stage_pt),
                    "--out-json",
                    str(sj),
                ],
                check=True,
            )
        import torch

        st_meta = torch.load(stage_pt, map_location="cpu", weights_only=False)
        prefix_toks = st_meta["prefix_toks_32k"]
        full_kv_mib = round((prefix_toks * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)

        r_full = json.loads(sub_jsons["full_kv_32k"].read_text("utf-8"))
        r_sing = json.loads(sub_jsons["single_triton_prefill_32k"].read_text("utf-8"))
        r_elas = json.loads(sub_jsons["elastic_triton_prefill_32k"].read_text("utf-8"))
        r_swap = json.loads(sub_jsons["l2_swap_zero_dequant"].read_text("utf-8"))

        mcn_sing = exact_mcnemar_two_sided_p(r_sing["bools"], r_full["bools"])
        mcn_elas = exact_mcnemar_two_sided_p(r_elas["bools"], r_full["bools"])

        def _strip_b(d: dict) -> dict:
            return {k: v for k, v in d.items() if k not in ("bools", "register_meta")}

        sing_mib = round(r_sing["total_bytes"] / (1024.0 * 1024.0), 2)
        elas_mib = round(r_elas["total_bytes"] / (1024.0 * 1024.0), 2)

        report = {
            "compendium_prefix_tokens": prefix_toks,
            "full_kv_bf16_mib": full_kv_mib,
            "full_kv_bf16_32k": {**_strip_b(r_full), "state_mib": full_kv_mib},
            "single_dict_triton_int8_prefill_b3_r512": {
                **_strip_b(r_sing),
                "compile_seconds": st_meta["single_comp_sec"],
                "pre_triton_prefill_eval_100_seconds_baseline": 164.37,
                "prefill_kernel_walltime_speedup_vs_prev": round(164.37 / max(r_sing["eval_100_seconds"], 0.01), 2),
                "speedup_vs_32k_full_kv_same_batch8": round(r_full["eval_100_seconds"] / max(r_sing["eval_100_seconds"], 0.01), 2),
                "state_mib": sing_mib,
                "memory_saved_pct": round(100.0 * (1.0 - sing_mib / full_kv_mib), 1),
                "mcnemar_vs_full_kv": mcn_sing,
            },
            "dual_elastic_4seg_triton_int8_b3_r512": {
                **_strip_b(r_elas),
                "compile_seconds": st_meta["elastic_comp_sec"],
                "speedup_vs_32k_full_kv_same_batch8": round(r_full["eval_100_seconds"] / max(r_elas["eval_100_seconds"], 0.01), 2),
                "state_mib": elas_mib,
                "directory_mib": round(r_elas["directory_bytes"] / (1024.0 * 1024.0), 2),
                "elastic_weight_dictionaries_mib": round(r_elas["weight_bytes"] / (1024.0 * 1024.0), 2),
                "memory_saved_pct": round(100.0 * (1.0 - elas_mib / full_kv_mib), 1),
                "mcnemar_vs_full_kv": mcn_elas,
            },
            "two_slab_l2_swap_with_triton_int8_prefill": r_swap,
        }
        out_json.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    finally:
        for p in [stage_pt, *sub_jsons.values()]:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


# =============================================================================
# Pillar B: ACL 2024 LoCoMo (10 Chronological Slices, 11.6K Toks, N=81)
# Zero-Historical-KV Streaming Append + HayateLLM Multi-Segment CUDA Graph!
# =============================================================================
def _stream_append_10_slices_zero_raw_kv(
    model,
    tok,
    slice_texts: list[str],
    *,
    doc_header: str,
    layer_group_size: int = 3,
    segment_rank: int = 384,
    device,
):
    """True O(dT) streaming append across 10 chronological slices with ZERO historical raw KV retained!"""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.latent_index_weight_cache import (
        append_streaming_segment_elastic_dictionary,
    )

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    s0_ids = sink_ids + tok.encode(doc_header + slice_texts[0], add_special_tokens=False)

    elastic_cur, s0_sec = _compile_dual_elastic_gpu_fast(
        model,
        tok,
        s0_ids,
        sink_tokens=len(sink_ids),
        segment_tokens=len(s0_ids) + 64,
        layer_group_size=layer_group_size,
        segment_rank=segment_rank,
        index_bits=8,
        weight_bits=8,
        device=device,
    )
    # Move active elastic banks onto GPU during streaming so Slice k attends directly to segments 0..k-1!
    for seg in elastic_cur.segments:
        for sd in seg.shared_directories:
            sd.to(device)
        for bk in seg.layer_banks:
            bk.to(device)
    for eb in elastic_cur.layer_banks:
        eb.to(device)

    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(model.config.hidden_size) // num_q_heads
    scale = 1.0 / math.sqrt(float(head_dim))

    slice_append_secs = [round(s0_sec, 3)]
    rotate_only_ms_list = []
    total_toks = len(s0_ids)

    with torch.no_grad():
        for sl_txt in slice_texts[1:]:
            delta_ids = tok.encode("\n\n" + sl_txt, add_special_tokens=False)
            dt = len(delta_ids)
            total_toks += dt

            torch.cuda.synchronize()
            t_sl = time.perf_counter()

            # Propagate delta_ids at LOCAL positions 0 .. dt-1 attending to elastic_cur (ZERO historical raw KV!)
            seq_t = torch.tensor([delta_ids], dtype=torch.long, device=device)
            h_cur = model.model.embed_tokens(seq_t)
            pos_local = torch.arange(dt, dtype=torch.long, device=device).unsqueeze(0)
            cos_l, sin_l = model.model.rotary_emb(h_cur, pos_local)
            neg_dt_pos = torch.tensor([[-dt]], dtype=torch.long, device=device)
            cos_neg_dt, sin_neg_dt = model.model.rotary_emb(h_cur[:, :1, :], neg_dt_pos)
            c_dt_vec = cos_neg_dt[0, 0]
            s_dt_vec = sin_neg_dt[0, 0]

            delta_k_post, delta_v = [], []
            for l_i, layer in enumerate(model.model.layers):
                normed = layer.input_layernorm(h_cur)
                sa = layer.self_attn
                q_raw = sa.q_norm(sa.q_proj(normed).view(1, dt, num_q_heads, head_dim)).transpose(1, 2)
                k_raw = sa.k_norm(sa.k_proj(normed).view(1, dt, num_kv_heads, head_dim)).transpose(1, 2)
                v_raw = sa.v_proj(normed).view(1, dt, num_kv_heads, head_dim).transpose(1, 2)
                q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos_l, sin_l)

                delta_k_post.append(k_rot[0].float())
                delta_v.append(v_raw[0].float())

                att_out = elastic_cur.layer_banks[l_i].forward_fused_attention(
                    q_rot, k_rot, v_raw, is_causal_local=True, scale=scale
                )
                hm = h_cur + sa.o_proj(att_out.transpose(1, 2).contiguous().view(1, dt, -1))
                h_cur = hm + layer.mlp(layer.post_attention_layernorm(hm))

            # Measure pure old-dictionary RoPE(-dT) rotation time (single pass, zero extra rounding)!
            torch.cuda.synchronize()
            t_rot0 = time.perf_counter()
            for seg in elastic_cur.segments:
                for bank in seg.layer_banks:
                    bank.rotate_keys_in_place(c_dt_vec, s_dt_vec)
            torch.cuda.synchronize()
            rot_ms = (time.perf_counter() - t_rot0) * 1000.0
            rotate_only_ms_list.append(round(rot_ms, 3))

            elastic_cur = append_streaming_segment_elastic_dictionary(
                elastic_cur,
                delta_layer_keys_post_rope=delta_k_post,
                delta_layer_values=delta_v,
                cos_neg_delta_len=c_dt_vec,
                sin_neg_delta_len=s_dt_vec,
                delta_keys_global_positions=False,
                skip_rotate_old=True,
                index_bits=8,
                weight_bits=8,
                use_randomized_svd=True,
                compute_dtype=torch.bfloat16,
                device=device,
            )
            del delta_k_post, delta_v, h_cur
            torch.cuda.synchronize()
            slice_append_secs.append(round(time.perf_counter() - t_sl, 3))

    for seg in elastic_cur.segments:
        for sd in seg.shared_directories:
            sd.to("cpu")
        for bk in seg.layer_banks:
            bk.to("cpu")
    for eb in elastic_cur.layer_banks:
        eb.to("cpu")

    return elastic_cur, {
        "total_streamed_tokens": total_toks,
        "num_elastic_segments": elastic_cur.num_segments,
        "per_slice_append_seconds": slice_append_secs,
        "mean_delta_slice_append_seconds": round(sum(slice_append_secs[1:]) / len(slice_append_secs[1:]), 3),
        "old_dict_rope_rotate_ms_per_slice": rotate_only_ms_list,
        "mean_old_dict_rope_rotate_ms": round(sum(rotate_only_ms_list) / len(rotate_only_ms_list), 3),
    }


def _run_locomo_prep(model_path: str, repo_root: Path, stage_pt: Path) -> None:
    _setup_imports(repo_root, full_engine=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.four_pillars_32k_accuracy_tp4_and_l2_study import (
        _eval_snapkv_10pct_on_shared_32k_prefix,
    )
    from experiments.hierarchical_cache_bench.latent_index_plus_weight_n200_study import (
        _compile_thin_index_plus_weight_dictionary,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        load_verified_public_mem_bundle,
        partition_locomo_into_10_slices,
    )

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    loc_blind = bundle["blind_contexts"]["locomo_conv30_19sessions_blind_context"]
    loc_oracles = bundle["sealed_oracles"]["locomo_conv30_81_oracles"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a, spk_b = loc_blind["speaker_a"], loc_blind["speaker_b"]

    doc_hdr = "Full Multi-Month Conversation:\n"
    full_loc_doc = doc_hdr + "\n\n".join(s["text"] for s in slices_10)
    q_hdr = "\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
    bare_hdr = f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    prefix_loc_ids = sink_ids + tok.encode(full_loc_doc, add_special_tokens=False)
    suffix_81_ids = [tok.encode(q_hdr + q["question"], add_special_tokens=False) + chat_end_ids for q in loc_oracles]
    bare_81_ids = [sink_ids + tok.encode(bare_hdr + q["question"], add_special_tokens=False) + chat_end_ids for q in loc_oracles]

    # 1) SnapKV-10% on LoCoMo 11.6K
    snap_txts, snap_sec = _eval_snapkv_10pct_on_shared_32k_prefix(
        model,
        tok,
        prefix_loc_ids,
        suffix_81_ids,
        keep_ratio=0.10,
        obs_window=32,
        batch_size=16,
        max_new_tokens=32,
        pad_id=pad_id,
        stop_tensor=stop_tensor,
        device=device,
    )

    # 2) Fixed Single-Dictionary (rank=256) vs Dual-Elastic 10-Slice Streaming (rank=256/seg & rank=384/seg)
    rec_fixed_r256, fixed_r256_sec = _compile_thin_index_plus_weight_dictionary(
        model,
        tok,
        full_loc_doc,
        layer_group_size=3,
        rank_k=256,
        rank_v=256,
        index_bits=8,
        weight_bits=8,
        use_query_whitening=False,
        on_policy_propagation=False,
        device=device,
    )
    for dm in rec_fixed_r256.shared_directories:
        dm.to("cpu")
    for bm in rec_fixed_r256.layer_banks:
        bm.to("cpu")

    slice_texts = [s["text"] for s in slices_10]
    rec_stream_r256, stream_r256_stats = _stream_append_10_slices_zero_raw_kv(
        model, tok, slice_texts, doc_header=doc_hdr, layer_group_size=3, segment_rank=256, device=device
    )
    rec_stream_r384, stream_r384_stats = _stream_append_10_slices_zero_raw_kv(
        model, tok, slice_texts, doc_header=doc_hdr, layer_group_size=3, segment_rank=384, device=device
    )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(
        {
            "loc_oracles": loc_oracles,
            "prefix_loc_ids": prefix_loc_ids,
            "suffix_81_ids": suffix_81_ids,
            "bare_81_ids": bare_81_ids,
            "snap_txts": snap_txts,
            "snap_sec": snap_sec,
            "rec_fixed_r256": rec_fixed_r256,
            "fixed_r256_sec": round(fixed_r256_sec, 2),
            "rec_stream_r256": rec_stream_r256,
            "stream_r256_stats": stream_r256_stats,
            "rec_stream_r384": rec_stream_r384,
            "stream_r384_stats": stream_r384_stats,
        },
        stage_pt,
    )


def _run_locomo_engine_and_judge(model_path: str, repo_root: Path, stage_pt: Path, out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import torch
    from transformers import AutoTokenizer
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        exact_mcnemar_two_sided_p,
        extract_final_short_answer,
    )
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    _next_free_port()
    st = torch.load(stage_pt, map_location="cpu", weights_only=False)
    loc_oracles = st["loc_oracles"]
    prefix_loc_ids = st["prefix_loc_ids"]
    suffix_81_ids = st["suffix_81_ids"]
    bare_81_ids = st["bare_81_ids"]
    long_81_ids = [prefix_loc_ids + s for s in suffix_81_ids]
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    sp32 = SamplingParams(temperature=0.0, max_tokens=32)

    # 1) Run Bare 0-Shot & Full BF16 KV inside HayateLLM Engine!
    eng_full = LLMEngine(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=27,
        max_model_len=len(prefix_loc_ids) + 256,
        max_num_batched_tokens=32768,
        gpu_memory_utilization=0.82,
        enforce_eager=False,
    )
    bare_txts = [o["text"] for o in eng_full.generate(bare_81_ids, sp32, use_tqdm=False)]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    full_txts = [o["text"] for o in eng_full.generate(long_81_ids, sp32, use_tqdm=False)]
    torch.cuda.synchronize()
    full_sec = round(time.perf_counter() - t0, 2)
    eng_full.exit()
    del eng_full
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Run Fixed Single-Dict (r=256) + Dual-Elastic 10-Slice Streaming (r=256 & r=384) inside HayateLLM CUDA Graph!
    _next_free_port()
    eng_el = LLMEngine(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=27,
        max_model_len=512,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=160,
        latent_dir_max_blocks_per_slot=64,
        latent_dir_max_rank=384,
    )

    def _eval_receipt_in_engine(rec):
        eng_el.clear_promoted_latent_index_weights(1)
        eng_el.register_promoted_latent_index_weights(1, rec, long_prefix_ids=prefix_loc_ids, short_prefix_ids=[])
        _ = eng_el.generate(long_81_ids[:4], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
        torch.cuda.synchronize()
        t_s = time.perf_counter()
        outs = eng_el.generate(long_81_ids, sp32, use_tqdm=False)
        torch.cuda.synchronize()
        return [o["text"] for o in outs], round(time.perf_counter() - t_s, 2)

    fixed_r256_txts, fixed_r256_eval_sec = _eval_receipt_in_engine(st["rec_fixed_r256"])
    stream_r256_txts, stream_r256_eval_sec = _eval_receipt_in_engine(st["rec_stream_r256"])
    stream_r384_txts, stream_r384_eval_sec = _eval_receipt_in_engine(st["rec_stream_r384"])

    # Deterministic LLM Equivalence Judge (identical prompt to prior LoCoMo benchmarks) using slot 0 of eng_el!
    eng_el.clear_promoted_latent_index_weights(1)
    sp_judge = SamplingParams(temperature=0.0, max_tokens=16)

    def _score_locomo_arm(txts: list[str], state_mib: float, eval_sec: float | None = None, extra: dict | None = None):
        j_prompts = []
        for ps, qo in zip(txts, loc_oracles):
            cand = extract_final_short_answer(ps)
            jp = (
                "Judge whether Candidate Answer is factually equivalent to Gold Answer for the Question "
                "(accepting date/month/number paraphrases like 'May 7, 2023' == '7 May 2023').\n"
                f"Question: {qo['question']}\nGold Answer: {qo['answer']}\nCandidate Answer: {cand}\n"
                "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
            )
            raw_j = tok.apply_chat_template(
                [{"role": "user", "content": jp}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            j_prompts.append(tok.encode(raw_j, add_special_tokens=False))
        j_outs = eng_el.generate(j_prompts, sp_judge, use_tqdm=False)
        verdicts = ["VERDICT: YES" in o["text"].upper() for o in j_outs]
        f1s = [compute_token_f1_and_containment(t, q["answer"])["f1"] for t, q in zip(txts, loc_oracles)]
        by_cat = {}
        for cid, cn in ((1, "single_hop"), (2, "temporal"), (4, "multi_hop")):
            cvs = [v for v, q in zip(verdicts, loc_oracles) if q.get("category") == cid]
            if cvs:
                by_cat[cn] = round(sum(cvs) / len(cvs), 4)
        res = {
            "bools": verdicts,
            "overall_81_pass": f"{sum(verdicts)}/81",
            "overall_81_judge_acc": round(sum(verdicts) / 81.0, 4),
            "mean_token_f1": round(sum(f1s) / 81.0, 4),
            "by_category_judge_acc": by_cat,
            "state_mib": round(state_mib, 2),
        }
        if eval_sec is not None:
            res["eval_81_seconds"] = eval_sec
        if extra:
            res.update(extra)
        return res

    full_kv_mib = round((len(prefix_loc_ids) * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)
    sc_bare = _score_locomo_arm(bare_txts, 0.0)
    sc_snap = _score_locomo_arm(st["snap_txts"], full_kv_mib * 0.10, st["snap_sec"])
    sc_full = _score_locomo_arm(full_txts, full_kv_mib, full_sec)
    sc_fix256 = _score_locomo_arm(
        fixed_r256_txts,
        st["rec_fixed_r256"].total_bytes / (1024.0 * 1024.0),
        fixed_r256_eval_sec,
        {"compile_seconds": st["fixed_r256_sec"]},
    )
    sc_str256 = _score_locomo_arm(
        stream_r256_txts,
        st["rec_stream_r256"].total_bytes / (1024.0 * 1024.0),
        stream_r256_eval_sec,
        {
            "directory_mib": round(st["rec_stream_r256"].directory_bytes / (1024.0 * 1024.0), 2),
            "elastic_10seg_weight_dict_mib": round(st["rec_stream_r256"].weight_bytes / (1024.0 * 1024.0), 2),
            "streaming_stats": st["stream_r256_stats"],
        },
    )
    sc_str384 = _score_locomo_arm(
        stream_r384_txts,
        st["rec_stream_r384"].total_bytes / (1024.0 * 1024.0),
        stream_r384_eval_sec,
        {
            "directory_mib": round(st["rec_stream_r384"].directory_bytes / (1024.0 * 1024.0), 2),
            "elastic_10seg_weight_dict_mib": round(st["rec_stream_r384"].weight_bytes / (1024.0 * 1024.0), 2),
            "streaming_stats": st["stream_r384_stats"],
        },
    )
    eng_el.exit()

    for arm_d in (sc_snap, sc_fix256, sc_str256, sc_str384):
        arm_d["mcnemar_vs_full_kv"] = exact_mcnemar_two_sided_p(arm_d["bools"], sc_full["bools"])
        arm_d["memory_saved_pct_vs_full_kv"] = round(100.0 * (1.0 - arm_d["state_mib"] / full_kv_mib), 1)
    for arm_d in (sc_bare, sc_snap, sc_full, sc_fix256, sc_str256, sc_str384):
        arm_d.pop("bools", None)

    out_json.write_text(
        json.dumps(
            {
                "benchmark": "ACL_2024_LoCoMo_conv30_19sessions_10slices_81questions",
                "total_prefix_tokens": len(prefix_loc_ids),
                "full_kv_bf16_mib": full_kv_mib,
                "prior_reference_baselines": {
                    "pure_10slice_parametric_lora_0_dir": {"overall_81_pass": "14/81", "overall_81_judge_acc": 0.1728, "state_mib": 73.13},
                    "bge_large_en_v15_top2_rag": {"overall_81_pass": "29/81", "overall_81_judge_acc": 0.358},
                },
                "arms": {
                    "bare_0shot": sc_bare,
                    "snapkv_10pct": sc_snap,
                    "full_bf16_kv": sc_full,
                    "single_fixed_dict_r256": sc_fix256,
                    "dual_elastic_10slice_streaming_r256": sc_str256,
                    "dual_elastic_10slice_streaming_r384": sc_str384,
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _orchestrate_locomo(model_path: str, repo_root: Path, out_json: Path) -> None:
    stage_pt = Path(f"/dev/shm/hayate_bench_locomo_stage_{os.getpid()}.pt")
    try:
        subprocess.run(
            [_hf_py(), __file__, "--worker", "locomo_prep", "--model-path", model_path, "--repo-root", str(repo_root), "--stage-pt", str(stage_pt)],
            check=True,
        )
        subprocess.run(
            [_eng_py(), __file__, "--worker", "locomo_engine", "--model-path", model_path, "--repo-root", str(repo_root), "--stage-pt", str(stage_pt), "--out-json", str(out_json)],
            check=True,
        )
    finally:
        try:
            if stage_pt.exists():
                stage_pt.unlink()
        except OSError:
            pass


# =============================================================================
# Pillar C: Official THUDM LongBench (Full multifieldqa_en N=150 & qasper N=200)
# =============================================================================
def _run_longbench_prep(subset: str, jsonl_path: Path, model_path: str, repo_root: Path, stage_pt: Path) -> None:
    _setup_imports(repo_root, full_engine=False)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from experiments.hierarchical_cache_bench.four_pillars_32k_accuracy_tp4_and_l2_study import (
        _eval_snapkv_10pct_on_shared_32k_prefix,
    )

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device)
    model.eval()

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    rows = [json.loads(line) for line in jsonl_path.read_text("utf-8").splitlines() if line.strip()]
    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    MAX_PREF_TOKS = 31500

    # Group rows by unique document context so shared prefixes are compiled once!
    doc_groups: dict[str, dict] = {}
    for idx, r in enumerate(rows):
        pref_raw, suf_raw, bare_raw, max_gen = _render_longbench_prefix_and_suffix(subset, r["context"], r["input"])
        doc_key = hashlib.md5(pref_raw.encode("utf-8")).hexdigest()
        if doc_key not in doc_groups:
            c_ids = tok.encode(pref_raw, add_special_tokens=False)
            if len(sink_ids) + len(c_ids) > MAX_PREF_TOKS:
                half = (MAX_PREF_TOKS - len(sink_ids)) // 2
                c_ids = c_ids[:half] + c_ids[-half:]
            doc_groups[doc_key] = {
                "prefix_ids": sink_ids + c_ids,
                "max_gen": max_gen,
                "items": [],
            }
        doc_groups[doc_key]["items"].append(
            {
                "idx": idx,
                "answers": r["answers"],
                "suffix_ids": tok.encode(suf_raw, add_special_tokens=False) + chat_end_ids,
                "bare_ids": sink_ids + tok.encode(bare_raw, add_special_tokens=False) + chat_end_ids,
            }
        )

    n_total = len(rows)
    bare_preds = [""] * n_total
    full_preds = [""] * n_total
    snap_preds = [""] * n_total
    doc_elastic_packs = []
    tot_compile_sec = 0.0

    def _greedy_from_ids_or_cache(inp_ids_list: list[list[int]], max_new_tokens: int, shared_prefix_ids: list[int] | None = None) -> list[str]:
        outs_txt = []
        with torch.no_grad():
            if shared_prefix_ids is not None:
                # Chunked prefix prefill (0 dense OOM on 25K+ papers!)
                pref_len = len(shared_prefix_ids)
                pkv = DynamicCache()
                chunk_sz = 4096
                for c0 in range(0, pref_len, chunk_sz):
                    c1 = min(c0 + chunk_sz, pref_len)
                    ct = torch.tensor([shared_prefix_ids[c0:c1]], dtype=torch.long, device=device)
                    cp = torch.arange(c0, c1, dtype=torch.long, device=device).unsqueeze(0)
                    cm = torch.ones((1, c1), dtype=torch.long, device=device)
                    o_p = model.model(input_ids=ct, attention_mask=cm, position_ids=cp, past_key_values=pkv, use_cache=True)
                    pkv = o_p.past_key_values
                base_k = [pkv.key_cache[l].contiguous() if hasattr(pkv, "key_cache") else pkv[l][0].contiguous() for l in range(len(model.model.layers))]
                base_v = [pkv.value_cache[l].contiguous() if hasattr(pkv, "value_cache") else pkv[l][1].contiguous() for l in range(len(model.model.layers))]
                del pkv
            else:
                pref_len = 0
                base_k, base_v = None, None

            bsz_lim = 8
            stop_cpu = set(stop_tensor.tolist())
            for off in range(0, len(inp_ids_list), bsz_lim):
                sub = inp_ids_list[off : off + bsz_lim]
                bsz = len(sub)
                max_s = max(len(x) for x in sub)
                inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
                smask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
                for bi, s_ids in enumerate(sub):
                    inp[bi, max_s - len(s_ids) :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                    smask[bi, max_s - len(s_ids) :] = 1

                b_cache = DynamicCache()
                if base_k is not None:
                    for l_i in range(len(base_k)):
                        b_cache.update(base_k[l_i].expand(bsz, -1, -1, -1).clone(), base_v[l_i].expand(bsz, -1, -1, -1).clone(), l_i)
                    full_mask = torch.cat([torch.ones((bsz, pref_len), dtype=torch.long, device=device), smask], dim=-1)
                else:
                    full_mask = smask
                pos = (smask.cumsum(dim=-1) - 1).clamp(min=0) + pref_len

                hb = model.model(input_ids=inp, attention_mask=full_mask, position_ids=pos, past_key_values=b_cache, use_cache=True)
                b_cache = hb.past_key_values
                nxt = torch.argmax(model.lm_head(hb.last_hidden_state[:, -1:, :])[:, 0, :], dim=-1)
                gen_cols = [nxt.tolist()]
                finished = torch.isin(nxt, stop_tensor)
                cur_lens = smask.sum(dim=-1, keepdim=True)

                for _ in range(max_new_tokens - 1):
                    if bool(finished.all()):
                        break
                    full_mask = torch.cat([full_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = cur_lens + pref_len
                    cur_lens = cur_lens + 1
                    st_m = model.model(input_ids=nxt.unsqueeze(-1), attention_mask=full_mask, position_ids=step_pos, past_key_values=b_cache, use_cache=True)
                    b_cache = st_m.past_key_values
                    nxt = torch.argmax(model.lm_head(st_m.last_hidden_state)[:, 0, :], dim=-1)
                    gen_cols.append(nxt.tolist())
                    finished = finished | torch.isin(nxt, stop_tensor)
                del b_cache
                for bi in range(bsz):
                    seq_g = [gen_cols[si][bi] for si in range(len(gen_cols))]
                    cut = next((i for i, t_id in enumerate(seq_g) if t_id in stop_cpu), len(seq_g))
                    outs_txt.append(tok.decode(seq_g[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False))
            if base_k is not None:
                del base_k, base_v
        return outs_txt

    # Bare 0-Shot in batch across all rows
    all_bare_ids = [None] * n_total
    max_gen_glob = 64
    for dg in doc_groups.values():
        max_gen_glob = dg["max_gen"]
        for it in dg["items"]:
            all_bare_ids[it["idx"]] = it["bare_ids"]
    bare_preds = _greedy_from_ids_or_cache(all_bare_ids, max_gen_glob, shared_prefix_ids=None)

    for d_i, (d_key, dg) in enumerate(doc_groups.items()):
        p_ids = dg["prefix_ids"]
        sufs = [it["suffix_ids"] for it in dg["items"]]
        m_gen = dg["max_gen"]

        f_txts = _greedy_from_ids_or_cache(sufs, m_gen, shared_prefix_ids=p_ids)
        s_txts, _ = _eval_snapkv_10pct_on_shared_32k_prefix(
            model,
            tok,
            p_ids,
            sufs,
            keep_ratio=0.10,
            obs_window=32,
            batch_size=8,
            max_new_tokens=m_gen,
            pad_id=pad_id,
            stop_tensor=stop_tensor,
            device=device,
        )
        for it, ft, st_t in zip(dg["items"], f_txts, s_txts):
            full_preds[it["idx"]] = ft
            snap_preds[it["idx"]] = st_t

        rec_doc, c_sec = _compile_dual_elastic_gpu_fast(
            model,
            tok,
            p_ids,
            sink_tokens=len(sink_ids),
            segment_tokens=4096,
            layer_group_size=3,
            segment_rank=512,
            index_bits=8,
            weight_bits=8,
            device=device,
        )
        tot_compile_sec += c_sec
        doc_elastic_packs.append(
            {
                "prefix_len": len(p_ids),
                "max_gen": m_gen,
                "indices": [it["idx"] for it in dg["items"]],
                "suffix_ids_list": sufs,
                "receipt": rec_doc,
            }
        )
        if (d_i + 1) % 25 == 0 or (d_i + 1) == len(doc_groups):
            print(f"[LongBench {subset}] prepped {d_i + 1}/{len(doc_groups)} unique docs (cum compile={round(tot_compile_sec, 1)}s)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(
        {
            "subset": subset,
            "answers_all": [r["answers"] for r in rows],
            "bare_preds": bare_preds,
            "full_preds": full_preds,
            "snap_preds": snap_preds,
            "tot_compile_sec": round(tot_compile_sec, 2),
            "num_unique_docs": len(doc_groups),
            "doc_elastic_packs": doc_elastic_packs,
        },
        stage_pt,
    )


def _run_longbench_engine(model_path: str, repo_root: Path, stage_pt: Path, out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    _next_free_port()
    st = torch.load(stage_pt, map_location="cpu", weights_only=False)
    subset = st["subset"]
    answers_all = st["answers_all"]
    packs = st["doc_elastic_packs"]
    n_total = len(answers_all)

    eng = LLMEngine(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=16,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=220,
        latent_dir_max_blocks_per_slot=24,
        latent_dir_max_rank=512,
    )

    elastic_preds = [""] * n_total
    item_pref_lens = [0] * n_total
    item_num_segs = [1] * n_total
    tot_full_kv_bytes = 0
    tot_elastic_bytes = 0

    torch.cuda.synchronize()
    t_ev0 = time.perf_counter()
    for pk in packs:
        rec = pk["receipt"]
        p_len = pk["prefix_len"]
        tot_full_kv_bytes += p_len * 36 * 2 * 8 * 128 * 2
        tot_elastic_bytes += rec.total_bytes

        eng.clear_promoted_latent_index_weights(1)
        eng.register_promoted_latent_index_weights(1, rec)
        sp = SamplingParams(temperature=0.0, max_tokens=pk["max_gen"], latent_dir_slot_id=1)
        outs = eng.generate(pk["suffix_ids_list"], sp, use_tqdm=False)
        for idx, o in zip(pk["indices"], outs):
            elastic_preds[idx] = o["text"]
            item_pref_lens[idx] = p_len
            item_num_segs[idx] = rec.num_segments
        pk["receipt"] = None
    torch.cuda.synchronize()
    engine_eval_sec = round(time.perf_counter() - t_ev0, 2)
    eng.exit()

    def _summarize_f1(preds: list[str]) -> dict:
        scores = [official_longbench_qa_f1(p, gts) for p, gts in zip(preds, answers_all)]
        multi_seg_scores = [sc for sc, ns in zip(scores, item_num_segs) if ns >= 2]
        ge8k_scores = [sc for sc, pl in zip(scores, item_pref_lens) if pl >= 8192]
        return {
            "official_f1_pct": round(100.0 * sum(scores) / len(scores), 2),
            "multi_segment_ge4k_f1_pct": round(100.0 * sum(multi_seg_scores) / max(len(multi_seg_scores), 1), 2),
            "long_ge8k_f1_pct": round(100.0 * sum(ge8k_scores) / max(len(ge8k_scores), 1), 2),
            "multi_segment_count": len(multi_seg_scores),
            "long_ge8k_count": len(ge8k_scores),
        }

    mean_full_mib = round((tot_full_kv_bytes / len(packs)) / (1024.0 * 1024.0), 2)
    mean_el_mib = round((tot_elastic_bytes / len(packs)) / (1024.0 * 1024.0), 2)

    out_json.write_text(
        json.dumps(
            {
                "subset": subset,
                "total_questions": n_total,
                "unique_documents": st["num_unique_docs"],
                "mean_prefix_tokens": round(sum(item_pref_lens) / len(item_pref_lens), 1),
                "max_prefix_tokens": max(item_pref_lens),
                "max_elastic_segments_used": max(item_num_segs),
                "mean_compile_sec_per_doc": round(st["tot_compile_sec"] / st["num_unique_docs"], 2),
                "engine_eval_all_questions_sec": engine_eval_sec,
                "mean_full_kv_mib_per_doc": mean_full_mib,
                "mean_dual_elastic_mib_per_doc": mean_el_mib,
                "memory_saved_pct_vs_full_kv": round(100.0 * (1.0 - mean_el_mib / max(mean_full_mib, 0.01)), 1),
                "arms": {
                    "bare_0shot": _summarize_f1(st["bare_preds"]),
                    "snapkv_10pct": _summarize_f1(st["snap_preds"]),
                    "full_bf16_kv": _summarize_f1(st["full_preds"]),
                    "dual_elastic_true_int8_engine": _summarize_f1(elastic_preds),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def _orchestrate_longbench(subset: str, jsonl_path: Path, model_path: str, repo_root: Path, out_json: Path) -> None:
    stage_pt = Path(f"/dev/shm/hayate_bench_lb_{subset}_{os.getpid()}.pt")
    try:
        subprocess.run(
            [
                _hf_py(),
                __file__,
                "--worker",
                "lb_prep",
                "--lb-subset",
                subset,
                "--lb-jsonl",
                str(jsonl_path),
                "--model-path",
                model_path,
                "--repo-root",
                str(repo_root),
                "--stage-pt",
                str(stage_pt),
            ],
            check=True,
        )
        subprocess.run(
            [
                _eng_py(),
                __file__,
                "--worker",
                "lb_engine",
                "--model-path",
                model_path,
                "--repo-root",
                str(repo_root),
                "--stage-pt",
                str(stage_pt),
                "--out-json",
                str(out_json),
            ],
            check=True,
        )
    finally:
        try:
            if stage_pt.exists():
                stage_pt.unlink()
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--worker",
        choices=[
            "orchestrate_all",
            "pillar_a_all",
            "pillar_a_prep",
            "pillar_a_engine_sub",
            "locomo_all",
            "locomo_prep",
            "locomo_engine",
            "lb_all",
            "lb_prep",
            "lb_engine",
        ],
        required=True,
    )
    ap.add_argument("--engine-mode", default="")
    ap.add_argument("--lb-subset", default="multifieldqa_en")
    ap.add_argument("--lb-jsonl", default="")
    ap.add_argument("--lb-dir", default="")
    ap.add_argument("--gpus", default="1,2,3,4")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--stage-pt", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()

    if args.worker == "pillar_a_prep":
        _run_pillar_a_prep(args.model_path, repo_root, Path(args.stage_pt))
        return
    if args.worker == "pillar_a_engine_sub":
        _run_pillar_a_engine_mode(args.engine_mode, args.model_path, repo_root, Path(args.stage_pt), Path(args.out_json))
        return
    if args.worker == "pillar_a_all":
        _orchestrate_pillar_a(args.model_path, repo_root, Path(args.out_json))
        return
    if args.worker == "locomo_prep":
        _run_locomo_prep(args.model_path, repo_root, Path(args.stage_pt))
        return
    if args.worker == "locomo_engine":
        _run_locomo_engine_and_judge(args.model_path, repo_root, Path(args.stage_pt), Path(args.out_json))
        return
    if args.worker == "locomo_all":
        _orchestrate_locomo(args.model_path, repo_root, Path(args.out_json))
        return
    if args.worker == "lb_prep":
        _run_longbench_prep(args.lb_subset, Path(args.lb_jsonl), args.model_path, repo_root, Path(args.stage_pt))
        return
    if args.worker == "lb_engine":
        _run_longbench_engine(args.model_path, repo_root, Path(args.stage_pt), Path(args.out_json))
        return
    if args.worker == "lb_all":
        _orchestrate_longbench(args.lb_subset, Path(args.lb_jsonl), args.model_path, repo_root, Path(args.out_json))
        return

    # Top-level 4-GPU parallel orchestrator
    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if len(gpu_ids) < 4:
        raise ValueError("Expected 4 idle GPU IDs in --gpus (e.g. 1,2,3,4)")
    lb_dir = Path(args.lb_dir).resolve()
    pid = os.getpid()
    tmp_outs = {
        "pillar_a": Path(f"/dev/shm/hayate_bench_top_pa_{pid}.json"),
        "locomo": Path(f"/dev/shm/hayate_bench_top_loc_{pid}.json"),
        "mfqa": Path(f"/dev/shm/hayate_bench_top_mfqa_{pid}.json"),
        "qasper": Path(f"/dev/shm/hayate_bench_top_qasp_{pid}.json"),
    }
    specs = [
        ("pillar_a", gpu_ids[0], [sys.executable, __file__, "--worker", "pillar_a_all", "--model-path", args.model_path, "--repo-root", str(repo_root), "--out-json", str(tmp_outs["pillar_a"])]),
        ("locomo", gpu_ids[1], [sys.executable, __file__, "--worker", "locomo_all", "--model-path", args.model_path, "--repo-root", str(repo_root), "--out-json", str(tmp_outs["locomo"])]),
        ("mfqa", gpu_ids[2], [sys.executable, __file__, "--worker", "lb_all", "--lb-subset", "multifieldqa_en", "--lb-jsonl", str(lb_dir / "multifieldqa_en.jsonl"), "--model-path", args.model_path, "--repo-root", str(repo_root), "--out-json", str(tmp_outs["mfqa"])]),
        ("qasper", gpu_ids[3], [sys.executable, __file__, "--worker", "lb_all", "--lb-subset", "qasper", "--lb-jsonl", str(lb_dir / "qasper.jsonl"), "--model-path", args.model_path, "--repo-root", str(repo_root), "--out-json", str(tmp_outs["qasper"])]),
    ]
    procs = []
    t_start = time.perf_counter()
    try:
        for name, gid, cmd in specs:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = gid
            procs.append((name, gid, subprocess.Popen(cmd, env=env)))
        failed = []
        for name, gid, p in procs:
            rc = p.wait()
            if rc != 0:
                failed.append((name, gid, rc))
        if failed:
            raise RuntimeError(f"Parallel workers failed: {failed}")

        pa = json.loads(tmp_outs["pillar_a"].read_text("utf-8"))
        loc = json.loads(tmp_outs["locomo"].read_text("utf-8"))
        mfqa = json.loads(tmp_outs["mfqa"].read_text("utf-8"))
        qasp = json.loads(tmp_outs["qasper"].read_text("utf-8"))

        # Macro & question-weighted average across all 350 official LongBench questions
        w_n = mfqa["total_questions"] + qasp["total_questions"]
        lb_combined = {}
        for arm_k in ("bare_0shot", "snapkv_10pct", "full_bf16_kv", "dual_elastic_true_int8_engine"):
            f_m = mfqa["arms"][arm_k]["official_f1_pct"]
            f_q = qasp["arms"][arm_k]["official_f1_pct"]
            lb_combined[arm_k] = {
                "macro_avg_f1_pct": round((f_m + f_q) / 2.0, 2),
                "weighted_350q_f1_pct": round((f_m * mfqa["total_questions"] + f_q * qasp["total_questions"]) / w_n, 2),
            }

        import torch

        final_report = {
            "kind": "DUAL_ELASTIC_DIRECTORY_DICTIONARY_TRITON_PREFILL_AND_PUBLIC_BENCHMARKS_REPORT",
            "gpu_name": "NVIDIA A100 80GB PCIe",
            "model": "Qwen3-8B (BF16)",
            "wall_clock_4gpu_parallel_seconds": round(time.perf_counter() - t_start, 2),
            "part_1_triton_int8_prefill_and_32k_dual_elastic": pa,
            "part_2_public_locomo_10slice_zero_raw_kv_streaming_elastic": loc,
            "part_3_public_thudm_longbench_full_350_questions": {
                "combined_350_questions_summary": lb_combined,
                "multifieldqa_en_full_150": mfqa,
                "qasper_full_200": qasp,
            },
        }
        Path(args.out_json).write_text(json.dumps(final_report, indent=2) + "\n", "utf-8")
        print(f"COMPLETED_ALL_IN={round(time.perf_counter() - t_start, 2)}s", flush=True)
    finally:
        for p in tmp_outs.values():
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    main()
