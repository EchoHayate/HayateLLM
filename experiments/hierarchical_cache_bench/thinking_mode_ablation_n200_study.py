from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _strip_think_block(raw_text: str) -> str:
    if not isinstance(raw_text, str):
        return ""
    if "</think>" in raw_text:
        return raw_text.split("</think>", 1)[1].strip()
    return raw_text.strip()


def _generate_pure_weights_thinking_on(
    model,
    tok,
    banks: list,
    suffix_only_texts: list[str],
    *,
    batch_size: int = 20,
    max_new_tokens: int = 1280,
    pad_id: int,
    stop_set: set[int],
    stop_tensor,
    device,
) -> tuple[list[str], float, int, float]:
    import torch
    from torch import nn
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from experiments.hierarchical_cache_bench.pure_parametric_kv_weights_n200_study import (
        _make_parametric_kv_attn_wrapper,
    )

    # Thinking ON chat end suffix for Qwen3: leaves <think>\n open!
    chat_end_think_on = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n", add_special_tokens=False)
    orig_attns = []
    wrappers = []

    try:
        for l_i, layer in enumerate(model.model.layers):
            banks[l_i].eval()
            banks[l_i].requires_grad_(False)
            wrap = _make_parametric_kv_attn_wrapper(torch, nn, layer.self_attn, banks[l_i], apply_rotary_pos_emb)
            orig_attns.append((layer, layer.self_attn))
            layer.self_attn = wrap
            wrappers.append(wrap)

        results: list[str] = []
        gen_lens: list[int] = []
        observed_init_cache = -1
        model.config.use_cache = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            for off in range(0, len(suffix_only_texts), batch_size):
                chunk = suffix_only_texts[off : off + batch_size]
                bsz = len(chunk)
                suf_lists = [tok.encode(st, add_special_tokens=False) + chat_end_think_on for st in chunk]
                max_s = max(len(x) for x in suf_lists)

                inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
                pmask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
                for r_i, s_ids in enumerate(suf_lists):
                    slen = len(s_ids)
                    inp[r_i, max_s - slen :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                    pmask[r_i, max_s - slen :] = 1

                pkv = DynamicCache()
                if observed_init_cache < 0:
                    observed_init_cache = int(pkv.get_seq_length())
                    if observed_init_cache != 0:
                        raise RuntimeError(f"Expected 0 initial KV tokens, got {observed_init_cache}")

                pos = (pmask.cumsum(dim=-1) - 1).clamp(min=0)
                for w in wrappers:
                    w.active_local_pad_mask = pmask

                out = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1, return_dict=True)
                pkv = out.past_key_values
                nxt = torch.argmax(out.logits[:, -1].float(), dim=-1)
                del out
                gen_cols = [nxt.tolist()]
                finished = torch.isin(nxt, stop_tensor)
                cur_pmask = pmask

                for _st in range(max_new_tokens - 1):
                    if bool(finished.all()):
                        break
                    cur_pmask = torch.cat([cur_pmask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = (cur_pmask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                    for w in wrappers:
                        w.active_local_pad_mask = cur_pmask
                    st_out = model(
                        input_ids=nxt.unsqueeze(-1),
                        position_ids=step_pos,
                        past_key_values=pkv,
                        use_cache=True,
                        return_dict=True,
                    )
                    pkv = st_out.past_key_values
                    nxt = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                    del st_out
                    gen_cols.append(nxt.tolist())
                    finished = finished | torch.isin(nxt, stop_tensor)

                del pkv, inp, pmask, cur_pmask
                for r_i in range(bsz):
                    toks_o = []
                    for col in gen_cols:
                        if col[r_i] in stop_set:
                            break
                        toks_o.append(col[r_i])
                    gen_lens.append(len(toks_o))
                    results.append(tok.decode(toks_o, skip_special_tokens=False, clean_up_tokenization_spaces=False))
    finally:
        for w in wrappers:
            w.active_local_pad_mask = None
        for layer, orig_sa in reversed(orig_attns):
            layer.self_attn = orig_sa

    torch.cuda.synchronize()
    avg_gen_toks = sum(gen_lens) / float(max(len(gen_lens), 1))
    return results, time.perf_counter() - t0, observed_init_cache, round(avg_gen_toks, 1)


def _generate_standard_kv_thinking_on(
    model,
    tok,
    messages_list: list[list[dict]],
    *,
    batch_size: int = 12,
    max_new_tokens: int = 1280,
    pad_id: int,
    stop_set: set[int],
    stop_tensor,
    device,
) -> tuple[list[str], float, float]:
    import torch

    def _chat_ids_think(msgs: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(
            msgs, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=True
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    results: list[str] = []
    gen_lens: list[int] = []
    model.config.use_cache = True
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [_chat_ids_think(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)

            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
            mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                mask[r_i, max_p - plen :] = 1
            pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)

            out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1].float(), dim=-1)
            del out
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_mask = mask

            for _st in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(
                    input_ids=nxt.unsqueeze(-1),
                    attention_mask=cur_mask,
                    position_ids=step_pos,
                    past_key_values=pkv,
                    use_cache=True,
                    return_dict=True,
                )
                pkv = st_out.past_key_values
                nxt = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                del st_out
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)

            del pkv, inp, mask, cur_mask
            for r_i in range(bsz):
                toks_o = []
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        break
                    toks_o.append(col[r_i])
                gen_lens.append(len(toks_o))
                results.append(tok.decode(toks_o, skip_special_tokens=False, clean_up_tokenization_spaces=False))

    torch.cuda.synchronize()
    avg_gen_toks = sum(gen_lens) / float(max(len(gen_lens), 1))
    return results, time.perf_counter() - t0, round(avg_gen_toks, 1)


def _run_shard_worker(domain: str, shard_idx: int, num_shards: int, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.attention_matching_lora_n200_study import _load_qwen8b_sdpa
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.pure_parametric_kv_weights_n200_study import (
        _compile_entire_kv_cache_to_pure_weights,
    )

    device, tok, model, init_sha, _eos, pad_id, stop_set, stop_tensor = _load_qwen8b_sdpa(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in pub[domain]["seeds"]}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[domain]["unlabeled"])
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    my_cases = [eval200[i] for i in range(200) if (i % num_shards) == shard_idx]

    sample_long_content = render_cot_messages(domain, eval200[0], pub, is_long=True)[0]["content"]
    query_boundary = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    raw_entire_prefix_str, sample_q_suf = sample_long_content.split(query_boundary, 1)
    q_tail = sample_q_suf.split("\n\n", 1)[1]

    short_hdr = (
        "Apply institutional clinical pharmacy protocol MED-SOP-2026-V4."
        if domain == "med_triage"
        else "Apply enterprise legal procurement policy LEGAL-SOP-2026-V3."
    )
    bare_msgs = [[{"role": "user", "content": f"{short_hdr}{query_boundary}{c['vignette']}\n\n{q_tail}"}] for c in my_cases]
    full_msgs = [render_cot_messages(domain, c, pub, is_long=True) for c in my_cases]
    query_only_sufs = [f"{query_boundary}{c['vignette']}\n\n{q_tail}" for c in my_cases]

    def _eval_preds(raw_outs: list[str]) -> dict:
        bools = []
        fm = 0
        closed_think = 0
        for rt, ec in zip(raw_outs, my_cases):
            if "</think>" in rt:
                closed_think += 1
            ans_part = _strip_think_block(rt)
            sc = score_structured_sop_prediction(domain, ans_part, ec["expected"])
            bools.append(bool(sc["strict_pass"]))
            fm += int(sc["matched_fields"])
        return {"bools": bools, "matched_fields": fm, "closed_think_count": closed_think}

    # 1. Bare (0 Context, Thinking ON)
    bare_outs, bare_sec, bare_toks = _generate_standard_kv_thinking_on(
        model, tok, bare_msgs, batch_size=25, max_new_tokens=1280,
        pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    bare_sc = _eval_preds(bare_outs)

    # 2. Full BF16 KV Cache (100% Uncompressed, Thinking ON)
    full_outs, full_sec, full_toks = _generate_standard_kv_thinking_on(
        model, tok, full_msgs, batch_size=10, max_new_tokens=1280,
        pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    full_sc = _eval_preds(full_outs)

    # 3. Pure Softmax-KV Weights 10% (10x Compression, 0 Prefix KV Cache, 0 Retraining, Thinking ON!)
    banks_10, bytes_10, comp10_sec = _compile_entire_kv_cache_to_pure_weights(
        model, tok, raw_entire_prefix_str, ratio=0.10, seed=42, device=device
    )
    w10_outs, w10_sec, w10_init_kv, w10_toks = _generate_pure_weights_thinking_on(
        model, tok, banks_10, query_only_sufs, batch_size=20, max_new_tokens=1280,
        pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w10_sc = _eval_preds(w10_outs)
    del banks_10
    torch.cuda.empty_cache()

    # 4. Pure Softmax-KV Weights 20% (5x Compression, 0 Prefix KV Cache, 0 Retraining, Thinking ON!)
    banks_20, bytes_20, comp20_sec = _compile_entire_kv_cache_to_pure_weights(
        model, tok, raw_entire_prefix_str, ratio=0.20, seed=42, device=device
    )
    w20_outs, w20_sec, w20_init_kv, w20_toks = _generate_pure_weights_thinking_on(
        model, tok, banks_20, query_only_sufs, batch_size=20, max_new_tokens=1280,
        pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w20_sc = _eval_preds(w20_outs)
    del banks_20
    torch.cuda.empty_cache()

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted in thinking ablation worker!")

    out = {
        "domain": domain,
        "shard_idx": shard_idx,
        "count": len(my_cases),
        "verified_initial_kv_len": max(w10_init_kv, w20_init_kv),
        "arms": {
            "bare_think_on": {**bare_sc, "sec": bare_sec, "avg_gen_toks": bare_toks},
            "full_kv_think_on": {**full_sc, "sec": full_sec, "avg_gen_toks": full_toks},
            "pure_softmax_weights_10pct_think_on": {
                **w10_sc, "sec": w10_sec, "avg_gen_toks": w10_toks,
                "compile_sec": comp10_sec, "weight_mib": round(bytes_10 / (1024.0 * 1024.0), 2),
            },
            "pure_softmax_weights_20pct_think_on": {
                **w20_sc, "sec": w20_sec, "avg_gen_toks": w20_toks,
                "compile_sec": comp20_sec, "weight_mib": round(bytes_20 / (1024.0 * 1024.0), 2),
            },
        },
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--domain", choices=["med_triage", "legal_compliance"], required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    _run_shard_worker(
        args.domain,
        args.shard_idx,
        args.num_shards,
        args.qwen8b_path,
        Path(args.repo_root).resolve(),
        Path(args.out_json),
    )


if __name__ == "__main__":
    main()
