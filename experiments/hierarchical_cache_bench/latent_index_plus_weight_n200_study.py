from __future__ import annotations

import argparse
import gc
import json
import os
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


def _compile_thin_index_plus_weight_dictionary(
    model,
    tok,
    raw_prefix_text: str,
    *,
    layer_group_size: int,
    rank_k: int,
    rank_v: int,
    index_bits: int = 8,
    weight_bits: int = 8,
    use_query_whitening: bool = True,
    on_policy_propagation: bool = True,
    device,
) -> tuple[object, float]:
    """Compile raw_prefix_text in ~2-3 seconds (0 backprop!) into Thin Shared INT8 Directories + O(1) Layer Weight Dictionaries."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.latent_index_weight_cache import (
        LatentIndexWeightCompilationReceipt,
        compile_block_shared_latent_index_and_weights,
    )
    from tinyvllm.lora.parametric_kv_weights import fold_inverse_rope_into_keys

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    ctx_ids = tok.encode(raw_prefix_text, add_special_tokens=False)
    s_end = len(sink_ids)
    ctx_len = len(ctx_ids)
    logical_T = s_end + ctx_len

    # Multi-span self-probe suffix (~800 tokens) to capture authentic multi-head query covariance in 1 fast prefill!
    span_len = min(256, max(32, ctx_len // 3))
    mid = max(0, (ctx_len // 2) - (span_len // 2))
    probe_ids = (
        tok.encode("\n\nReview every rule, table entry, numeric threshold, and priority override above:\n", add_special_tokens=False)
        + ctx_ids[:span_len]
        + ctx_ids[mid : mid + span_len]
        + ctx_ids[-span_len:]
    )
    full_seq = sink_ids + ctx_ids + probe_ids
    r_start = logical_T
    total_seq_len = len(full_seq)

    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_sz = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads
    num_layers = len(model.model.layers)

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        seq_t = torch.tensor([full_seq], dtype=torch.long, device=device)
        h_cur = model.model.embed_tokens(seq_t)
        pos_ids = torch.arange(total_seq_len, dtype=torch.long, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(h_cur, pos_ids)

        neg_pos = torch.tensor([[-logical_T]], dtype=torch.long, device=device)
        cos_neg_t, sin_neg_t = model.model.rotary_emb(h_cur[:, :1, :], neg_pos)
        cos_neg_vec = cos_neg_t[0, 0]
        sin_neg_vec = sin_neg_t[0, 0]

        #Also compute positive +logical_T phase to reconstruct post-RoPE prefix K for on-policy block propagation!
        pos_pos = torch.tensor([[logical_T]], dtype=torch.long, device=device)
        cos_pos_t, sin_pos_t = model.model.rotary_emb(h_cur[:, :1, :], pos_pos)
        cos_pos_vec = cos_pos_t[0, 0]
        sin_pos_vec = sin_pos_t[0, 0]

        full_causal = torch.triu(
            torch.full((1, 1, total_seq_len, total_seq_len), -3.0e4, device=device, dtype=h_cur.dtype),
            diagonal=1,
        )

        all_banks = []
        all_dirs = []
        dir_bytes_tot = 0
        w_bytes_tot = 0

        grp_b = max(1, int(layer_group_size))
        for g_start in range(0, num_layers, grp_b):
            g_end = min(g_start + grp_b, num_layers)
            h_probe = h_cur

            blk_k_post = []
            blk_v = []
            blk_q_ref = []
            for l_idx in range(g_start, g_end):
                layer = model.model.layers[l_idx]
                normed = layer.input_layernorm(h_probe)
                sa = layer.self_attn
                q_raw = sa.q_norm(sa.q_proj(normed).view(1, total_seq_len, num_q_heads, head_dim)).transpose(1, 2)
                k_raw = sa.k_norm(sa.k_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim)).transpose(1, 2)
                v_raw = sa.v_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim).transpose(1, 2)
                q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

                blk_k_post.append(k_rot[0, :, :logical_T, :].float())
                blk_v.append(v_raw[0, :, :logical_T, :].float())
                # Gather probe queries grouped per KV head: [num_kv_heads, group_sz * probe_len, head_dim]
                q_probe = q_rot[0, :, r_start:, :].float().contiguous().reshape(num_kv_heads, group_sz * (total_seq_len - r_start), head_dim)
                blk_q_ref.append(q_probe)

                if l_idx + 1 < g_end:
                    att_p = F.scaled_dot_product_attention(
                        q_rot,
                        k_rot.repeat_interleave(group_sz, dim=1),
                        v_raw.repeat_interleave(group_sz, dim=1),
                        attn_mask=full_causal,
                    )
                    hm = h_probe + sa.o_proj(att_p.transpose(1, 2).contiguous().view(1, total_seq_len, -1))
                    h_probe = hm + layer.mlp(layer.post_attention_layernorm(hm))

            blk_rec = compile_block_shared_latent_index_and_weights(
                layer_keys_post_rope=blk_k_post,
                layer_values=blk_v,
                layer_ref_queries=blk_q_ref if use_query_whitening else None,
                cos_neg_total_len=cos_neg_vec,
                sin_neg_total_len=sin_neg_vec,
                num_q_heads=num_q_heads,
                sink_tokens=s_end,
                layer_group_size=(g_end - g_start),
                rank_k=rank_k,
                rank_v=rank_v,
                index_bits=index_bits,
                weight_bits=weight_bits,
                use_query_whitening=use_query_whitening,
                compute_dtype=h_cur.dtype,
                device=device,
            )
            all_banks.extend(blk_rec.layer_banks)
            all_dirs.extend(blk_rec.shared_directories)
            dir_bytes_tot += blk_rec.directory_bytes
            w_bytes_tot += blk_rec.weight_bytes

            # Advance h_cur to g_end (on-policy using reconstructed prefix KV so downstream blocks heal upstream error!)
            s_dir = blk_rec.shared_directories[0]
            for sub_i, l_idx in enumerate(range(g_start, g_end)):
                layer = model.model.layers[l_idx]
                normed = layer.input_layernorm(h_cur)
                sa = layer.self_attn
                q_raw = sa.q_norm(sa.q_proj(normed).view(1, total_seq_len, num_q_heads, head_dim)).transpose(1, 2)
                k_raw = sa.k_norm(sa.k_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim)).transpose(1, 2)
                v_raw = sa.v_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim).transpose(1, 2)
                q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

                if on_policy_propagation:
                    bank = blk_rec.layer_banks[sub_i]
                    # Reconstruct shifted prefix K/V for on-policy forward propagation during compilation only
                    k_ctx_sh = torch.einsum("tr,kdr->ktd", s_dir.z_k.float(), bank.w_k_kdr.float()) + bank.mu_k_kd.float().unsqueeze(1)
                    k_pref_sh = torch.cat([bank.sink_k.float(), k_ctx_sh], dim=1)
                    k_pref_post = fold_inverse_rope_into_keys(k_pref_sh, cos_pos_vec, sin_pos_vec).to(dtype=h_cur.dtype)
                    v_ctx_rec = torch.einsum("tr,krd->ktd", s_dir.z_v.float(), bank.w_v_krd.float()) + bank.mu_v_kd.float().unsqueeze(1)
                    v_pref_rec = torch.cat([bank.sink_v.float(), v_ctx_rec], dim=1).to(dtype=h_cur.dtype)

                    k_cat = torch.cat([k_pref_post.unsqueeze(0), k_rot[:, :, logical_T:, :]], dim=2)
                    v_cat = torch.cat([v_pref_rec.unsqueeze(0), v_raw[:, :, logical_T:, :]], dim=2)
                else:
                    k_cat = k_rot
                    v_cat = v_raw

                att_c = F.scaled_dot_product_attention(
                    q_rot,
                    k_cat.repeat_interleave(group_sz, dim=1),
                    v_cat.repeat_interleave(group_sz, dim=1),
                    attn_mask=full_causal,
                )
                hm = h_cur + sa.o_proj(att_c.transpose(1, 2).contiguous().view(1, total_seq_len, -1))
                h_cur = hm + layer.mlp(layer.post_attention_layernorm(hm))

    torch.cuda.synchronize()
    compile_sec = time.perf_counter() - t0
    final_rec = LatentIndexWeightCompilationReceipt(
        layer_banks=all_banks,
        shared_directories=all_dirs,
        directory_bytes=dir_bytes_tot,
        weight_bytes=w_bytes_tot,
        total_bytes=dir_bytes_tot + w_bytes_tot,
        layer_group_size=grp_b,
        rank_k=rank_k,
        rank_v=rank_v,
    )
    return final_rec, compile_sec


def _run_domain_worker(domain: str, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        batched_cached_greedy_generate,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.hierarchical_cache_bench.pure_parametric_kv_weights_n200_study import (
        _generate_with_pure_weights_zero_prefix_kv,
    )

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))
    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    _primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else _primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in pub[domain]["seeds"]}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[domain]["unlabeled"])
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    long_msgs_200 = [render_cot_messages(domain, c, pub, is_long=True) for c in eval200]
    short_msgs_200 = [render_cot_messages(domain, c, pub, is_long=False) for c in eval200]

    sample_long_content = long_msgs_200[0][0]["content"]
    query_boundary = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    raw_entire_prefix_str, sample_q_suf = sample_long_content.split(query_boundary, 1)
    q_tail = sample_q_suf.split("\n\n", 1)[1]
    query_only_200 = [f"{query_boundary}{c['vignette']}\n\n{q_tail}" for c in eval200]

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    ctx_ids = tok.encode(raw_entire_prefix_str, add_special_tokens=False)
    full_kv_tokens = len(sink_ids) + len(ctx_ids)
    full_kv_mib = round((full_kv_tokens * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)

    UNIFORM_BS = 20

    def _score200(txts: list[str]) -> tuple[list[bool], str, float, float]:
        bools = []
        fm = 0
        for gt, ec in zip(txts, eval200):
            sc = score_structured_sop_prediction(domain, gt, ec["expected"])
            bools.append(bool(sc["strict_pass"]))
            fm += int(sc["matched_fields"])
        return bools, f"{sum(bools)}/200", round(sum(bools) / 200.0, 4), round(fm / 1000.0, 4)

    # 1) Bare 0-shot (uniform batch_size = 20)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    bare_outs_raw = batched_cached_greedy_generate(model, tok, short_msgs_200, batch_size=UNIFORM_BS, max_new_tokens=160, device=device)
    torch.cuda.synchronize()
    bare_sec = time.perf_counter() - t0
    bare_bools, bare_sp, bare_acc, bare_facc = _score200([o["text"] for o in bare_outs_raw])
    print(f"[{domain}] Bare={bare_sp} ({bare_acc:.1%}, field {bare_facc:.1%}) in {bare_sec:.1f}s", flush=True)

    # 2) Full BF16 KV Cache (uniform batch_size = 20, live measured!)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    full_outs_raw = batched_cached_greedy_generate(model, tok, long_msgs_200, batch_size=UNIFORM_BS, max_new_tokens=160, device=device)
    torch.cuda.synchronize()
    full_sec = time.perf_counter() - t0
    full_bools, full_sp, full_acc, full_facc = _score200([o["text"] for o in full_outs_raw])
    print(f"[{domain}] Full_KV={full_sp} ({full_acc:.1%}, field {full_facc:.1%}) in {full_sec:.1f}s ({full_kv_mib} MiB)", flush=True)

    def _eval_index_weight_config(
        cfg_name: str,
        *,
        grp_b: int,
        rk: int,
        rv: int,
        idx_bits: int = 8,
        w_bits: int = 8,
        whiten: bool = True,
        on_policy: bool = True,
    ) -> dict:
        rec, comp_sec = _compile_thin_index_plus_weight_dictionary(
            model,
            tok,
            raw_entire_prefix_str,
            layer_group_size=grp_b,
            rank_k=rk,
            rank_v=rv,
            index_bits=idx_bits,
            weight_bits=w_bits,
            use_query_whitening=whiten,
            on_policy_propagation=on_policy,
            device=device,
        )
        txts, ev_sec, init_kv_len = _generate_with_pure_weights_zero_prefix_kv(
            model,
            tok,
            rec.layer_banks,
            None,
            8,
            query_only_200,
            batch_size=UNIFORM_BS,
            max_new_tokens=160,
            pad_id=pad_id,
            stop_set=stop_set,
            stop_tensor=stop_tensor,
            device=device,
        )
        b_list, sp_s, s_acc, f_acc = _score200(txts)
        dir_mib = round(rec.directory_bytes / (1024.0 * 1024.0), 2)
        w_mib = round(rec.weight_bytes / (1024.0 * 1024.0), 2)
        tot_mib = round(rec.total_bytes / (1024.0 * 1024.0), 2)
        comp_ratio = round(full_kv_mib / max(tot_mib, 0.01), 2)
        sav_pct = round(100.0 * (1.0 - tot_mib / full_kv_mib), 1)
        mcn_full = exact_mcnemar_two_sided_p(b_list, full_bools)
        print(
            f"[{domain}] {cfg_name}: compile={comp_sec:.2f}s | Index={dir_mib}MiB + Weight={w_mib}MiB (Total={tot_mib}MiB, -{sav_pct}%) "
            f"| Pass={sp_s} ({s_acc:.1%}, field {f_acc:.1%}, p_vs_full={mcn_full['two_sided_p']:.4f}) | eval={ev_sec:.1f}s ({full_sec/ev_sec:.2f}x)",
            flush=True,
        )
        del rec
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "config": cfg_name,
            "layer_group_size": grp_b,
            "num_shared_directories": (36 + grp_b - 1) // grp_b,
            "rank_k": rk,
            "rank_v": rv,
            "query_whitening": whiten,
            "on_policy_healing": on_policy,
            "compile_seconds_zero_backprop": round(comp_sec, 2),
            "thin_kv_directory_mib": dir_mib,
            "fixed_o1_weight_dictionary_mib": w_mib,
            "total_state_mib": tot_mib,
            "compression_ratio_vs_full_kv": comp_ratio,
            "memory_saved_pct": sav_pct,
            "verified_initial_dynamic_cache_len": init_kv_len,
            "eval_batch_size_uniform": UNIFORM_BS,
            "eval_200_seconds": round(ev_sec, 2),
            "speedup_vs_full_kv_same_batch": round(full_sec / max(ev_sec, 1e-6), 2),
            "strict_pass_200": sp_s,
            "strict_pass_rate": s_acc,
            "field_accuracy_1000": f_acc,
            "mcnemar_vs_full_kv": mcn_full,
        }

    arms = [
        _eval_index_weight_config("ultra_light_B4_r384_whitened", grp_b=4, rk=384, rv=384, idx_bits=8, w_bits=8, whiten=True, on_policy=True),
        _eval_index_weight_config("balanced_B3_r512_whitened", grp_b=3, rk=512, rv=512, idx_bits=8, w_bits=8, whiten=True, on_policy=True),
        _eval_index_weight_config("ablation_B3_r512_unwhitened_offpolicy", grp_b=3, rk=512, rv=512, idx_bits=8, w_bits=8, whiten=False, on_policy=False),
        _eval_index_weight_config("high_prec_B2_r640_whitened", grp_b=2, rk=640, rv=640, idx_bits=8, w_bits=8, whiten=True, on_policy=True),
        _eval_index_weight_config("per_layer_B1_r512_whitened", grp_b=1, rk=512, rv=512, idx_bits=8, w_bits=8, whiten=True, on_policy=True),
    ]

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError(f"Base weights drifted in {domain} worker!")

    out = {
        "domain": domain,
        "eval_batch_size_uniform": UNIFORM_BS,
        "prefix_tokens": full_kv_tokens,
        "full_kv_bf16_mib": full_kv_mib,
        "bare_0shot": {
            "strict_pass_200": bare_sp,
            "strict_pass_rate": bare_acc,
            "field_accuracy_1000": bare_facc,
            "eval_200_seconds": round(bare_sec, 2),
        },
        "full_kv_bf16_lossless_ceiling": {
            "strict_pass_200": full_sp,
            "strict_pass_rate": full_acc,
            "field_accuracy_1000": full_facc,
            "eval_200_seconds": round(full_sec, 2),
            "kv_cache_mib": full_kv_mib,
        },
        "thin_index_plus_weight_dictionary_arms": arms,
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--domain", choices=["legal_compliance", "med_triage", "merge"], required=True)
    ap.add_argument("--leg-json", default="")
    ap.add_argument("--med-json", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.domain == "merge":
        import torch

        leg_d = json.loads(Path(args.leg_json).read_text("utf-8"))
        med_d = json.loads(Path(args.med_json).read_text("utf-8"))
        final_d = {
            "kind": "THIN_KV_DIRECTORY_PLUS_O1_WEIGHT_DICTIONARY_MATRIX_ABSORBED_N200_REPORT",
            "gpu_name": "NVIDIA A100 80GB PCIe",
            "model": "Qwen3-8B (BF16, Zero-Decompression Matrix-Absorbed Lookup, Strictly Uniform Batch=20)",
            "parallel_gpus_used": 2,
            "legal_compliance_n200": leg_d,
            "med_triage_n200": med_d,
        }
        out_p.write_text(json.dumps(final_d, indent=2) + "\n", "utf-8")
    else:
        _run_domain_worker(args.domain, args.model_path, repo_root, out_p)


if __name__ == "__main__":
    main()
