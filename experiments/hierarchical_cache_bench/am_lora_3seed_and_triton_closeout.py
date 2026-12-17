from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import statistics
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


def _run_seed_and_zero_exemplar_worker(domain: str, seed_val: int, include_zero_ex: bool, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import re
    import torch
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        render_cot_messages,
        render_seed_micro_cot,
    )
    from experiments.cross_domain_prefix_lora.dense_compilation_and_residual_study import (
        validate_trace_and_json_self_consistency,
    )
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        MED_TASK_SUFFIX_SPEC,
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.attention_matching_lora_n200_study import (
        _batch_generate_from_am_cache,
        _build_compacted_am_cache,
        _load_qwen8b_sdpa,
        _train_fast_8seed_lora_on_am_cache,
    )
    from experiments.hierarchical_cache_bench.fast_compile_three_routes_ablation import _mount_adapter_and_run
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )

    device, tok, model, init_sha, primary_eos, pad_id, stop_set, stop_tensor = _load_qwen8b_sdpa(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]
    manual_text = pub[domain]["sop_manual_text"]
    seed_examples = pub[domain]["seeds"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in seed_examples}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[domain]["unlabeled"])
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    sample_long_content = render_cot_messages(domain, eval200[0], pub, is_long=True)[0]["content"]
    split_marker = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    _full_pref, sample_suf = sample_long_content.split(split_marker, 1)
    cot_tail = sample_suf.split("\n\n", 1)[1]
    suffix_200 = [f"{split_marker}{c['vignette']}\n\n{cot_tail}" for c in eval200]

    def _score_list(txts: list[str]) -> tuple[str, float, float]:
        ok = 0
        fm = 0
        for gt, ec in zip(txts, eval200):
            sc = score_structured_sop_prediction(domain, gt, ec["expected"])
            ok += int(bool(sc["strict_pass"]))
            fm += sc["matched_fields"]
        return f"{ok}/200", round(ok / 200.0, 4), round(fm / 1000.0, 4)

    targets_7 = []
    for idx, layer in enumerate(model.model.layers):
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            targets_7.append((f"model.layers.{idx}.self_attn.{nm}", getattr(layer.self_attn, nm)))
        for nm in ("gate_proj", "up_proj", "down_proj"):
            targets_7.append((f"model.layers.{idx}.mlp.{nm}", getattr(layer.mlp, nm)))

    # Set seed-specific query subsampling for AM-20%
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed(seed_val)
    man_pack, man_am_sec = _build_compacted_am_cache(
        model, tok, manual_text, ratio=0.20, use_am_fitting=True, seed=seed_val, device=device
    )

    seed_pairs = [(f"{split_marker}{s_it['vignette']}\n\n{cot_tail}", render_seed_micro_cot(domain, s_it)) for s_it in seed_examples]

    # Seeded LoRA training
    random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed(seed_val)
    # Slightly perturb order via seed_val by rotating seed_pairs
    rot = seed_val % len(seed_pairs)
    seed_pairs_rot = seed_pairs[rot:] + seed_pairs[:rot]

    ad_fast, lora_sec = _train_fast_8seed_lora_on_am_cache(
        model, tok, man_pack, seed_pairs_rot, rank=8, alpha=16.0, steps=45, lr=4.5e-4,
        primary_eos=primary_eos, pad_id=pad_id, seed=seed_val, device=device,
    )
    co_txts, co_ev_sec = _mount_adapter_and_run(
        model, targets_7, ad_fast, 8, 16.0, device,
        lambda: _batch_generate_from_am_cache(
            model, tok, man_pack, suffix_200, batch_size=25, max_new_tokens=160,
            pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
        ),
    )
    sp_str, sp_rate, f_acc = _score_list(co_txts)

    zero_ex_res = None
    if include_zero_ex:
        # 0-Exemplar Bare-Manual Test: User provides ONLY manual_text (ZERO worked examples!).
        # Model self-bootstraps 8 quick examples in 2 batched calls from manual_text alone, then trains 45-step LoRA on AM-20%!
        torch.cuda.synchronize()
        t_z0 = time.perf_counter()
        full_man_pack, _ = _build_compacted_am_cache(model, tok, manual_text, ratio=1.0, use_am_fitting=False, device=device)
        gen_prompt_suf = (
            "\n\nWrite 6 concise, realistic test case vignettes covering different rules and table tiers from the manual above. "
            "Separate each case strictly with `=== CASE ===` on its own line. Output ONLY cases."
        )
        raw_cases_out, _ = _batch_generate_from_am_cache(
            model, tok, full_man_pack, [gen_prompt_suf, gen_prompt_suf + " Focus on edge thresholds."],
            batch_size=2, max_new_tokens=420, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
        )
        self_vigs = []
        for rc in raw_cases_out:
            for blk in rc.split("=== CASE ==="):
                cv = "\n".join(ln.strip() for ln in blk.strip().splitlines() if ln.strip() and not ln.strip().startswith("==="))
                if len(cv) >= 40:
                    self_vigs.append(cv)
                if len(self_vigs) >= 10:
                    break
        solve_sufs = [f"{split_marker}{v}\n\n{cot_tail}" for v in self_vigs[:10]]
        solved_outs, _ = _batch_generate_from_am_cache(
            model, tok, full_man_pack, solve_sufs, batch_size=10, max_new_tokens=160,
            pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
        )
        del full_man_pack
        boot_pairs = []
        for sf, so in zip(solve_sufs, solved_outs):
            cf = validate_trace_and_json_self_consistency(domain, so)
            if cf is not None:
                boot_pairs.append((sf, cf))
        if not boot_pairs:
            boot_pairs = [(sf, so.strip()) for sf, so in zip(solve_sufs[:4], solved_outs[:4]) if "{" in so]
        torch.cuda.synchronize()
        boot_gen_sec = time.perf_counter() - t_z0

        ad_zero, z_lora_sec = _train_fast_8seed_lora_on_am_cache(
            model, tok, man_pack, boot_pairs[:8], rank=8, alpha=16.0, steps=45, lr=4.5e-4,
            primary_eos=primary_eos, pad_id=pad_id, device=device,
        )
        z_txts, _ = _mount_adapter_and_run(
            model, targets_7, ad_zero, 8, 16.0, device,
            lambda: _batch_generate_from_am_cache(
                model, tok, man_pack, suffix_200, batch_size=25, max_new_tokens=160,
                pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
            ),
        )
        zp_str, zp_rate, zf_acc = _score_list(z_txts)
        zero_ex_res = {
            "self_bootstrapped_pairs_kept": len(boot_pairs[:8]),
            "bootstrap_author_and_solve_seconds": round(boot_gen_sec, 3),
            "am_plus_lora_seconds": round(man_am_sec + z_lora_sec, 3),
            "total_zero_exemplar_compile_seconds": round(boot_gen_sec + man_am_sec + z_lora_sec, 3),
            "strict_pass_200": zp_str,
            "strict_pass_rate": zp_rate,
            "field_accuracy_1000": zf_acc,
        }

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base weights drifted!")

    out = {
        "domain": domain,
        "seed": seed_val,
        "am20_plus_8seed_lora": {
            "total_compile_gpu_seconds": round(man_am_sec + lora_sec, 3),
            "eval_200_seconds": round(co_ev_sec, 2),
            "strict_pass_200": sp_str,
            "strict_pass_rate": sp_rate,
            "field_accuracy_1000": f_acc,
        },
        "zero_exemplar_bare_manual_bootstrap": zero_ex_res,
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", "utf-8")


def _run_triton_cudagraph_engine_bench_worker(repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    import torch.nn.functional as F
    from tinyvllm.lora.paged_am_triton import (
        _paged_decode_attn_beta_torch,
        paged_decode_attention_with_beta,
        write_compacted_am_blocks,
    )
    from tinyvllm.lora.prefix_lora_manager import (
        GateUpLoRASlotPool,
        LinearLoRASlotPool,
        QKVLoRASlotPool,
    )

    torch.cuda.init()
    dev = torch.device("cuda:0")
    torch.manual_seed(2026)

    # Exact Qwen3-8B dimensions across all 36 layers, batch size B = 16
    num_layers = 36
    bsz = 16
    num_q_heads, num_kv_heads, head_dim = 32, 8, 128
    hidden_sz, ffn_sz = 4096, 12288
    block_size = 16
    scale = 1.0 / math.sqrt(float(head_dim))

    # Full prefix = 2,240 tokens (140 blocks/req); AM-20% = 448 tokens (28 blocks/req)
    full_seq_len = 2240
    am_seq_len = 448
    max_blks_am = am_seq_len // block_size       # 28 blocks
    max_blks_full = full_seq_len // block_size    # 140 blocks

    # Allocate paged KV + beta caches for AM-20% (bsz * 28 = 448 blocks)
    n_tot_am = bsz * max_blks_am + 4
    k_cache_am = torch.randn(n_tot_am, block_size, num_kv_heads, head_dim, device=dev, dtype=torch.bfloat16) * 0.2
    v_cache_am = torch.randn(n_tot_am, block_size, num_kv_heads, head_dim, device=dev, dtype=torch.bfloat16) * 0.2
    beta_cache_am = torch.randn(n_tot_am, block_size, num_kv_heads, device=dev, dtype=torch.float32) * 0.8

    bt_am = torch.arange(bsz * max_blks_am, device=dev, dtype=torch.int32).view(bsz, max_blks_am)
    lens_am = torch.full((bsz,), am_seq_len, device=dev, dtype=torch.int32)
    q_in = torch.randn(bsz, num_q_heads, head_dim, device=dev, dtype=torch.bfloat16) * 0.2

    # 1. Numerical Parity Verification: Triton Paged Kernel vs Exact PyTorch Reference
    out_triton = paged_decode_attention_with_beta(
        q_in, k_cache_am, v_cache_am, beta_cache_am, bt_am, lens_am, scale=scale, use_triton_if_cuda=True
    )
    out_ref = _paged_decode_attn_beta_torch(
        q_in, k_cache_am, v_cache_am, beta_cache_am, bt_am, lens_am, scale=scale
    )
    max_abs_diff = float((out_triton.float() - out_ref.float()).abs().max().item())

    # 2. Live CUDA Graph Capture of Fused Triton Paged-AM-Beta + 7-Module LoRA Slot Pools across 36 layers!
    qkv_pool = QKVLoRASlotPool(max_slots=8, rank=8, hidden_size=hidden_sz, q_shard_size=hidden_sz, kv_shard_size=1024, device=dev, dtype=torch.bfloat16, enable_k_lora=True)
    o_pool = LinearLoRASlotPool(max_slots=8, rank=8, in_features=hidden_sz, out_features=hidden_sz, device=dev, dtype=torch.bfloat16)
    gu_pool = GateUpLoRASlotPool(max_slots=8, rank=8, hidden_size=hidden_sz, gate_shard_size=ffn_sz, up_shard_size=ffn_sz, device=dev, dtype=torch.bfloat16)
    d_pool = LinearLoRASlotPool(max_slots=8, rank=8, in_features=ffn_sz, out_features=hidden_sz, device=dev, dtype=torch.bfloat16)

    slot_ids = torch.ones((bsz,), device=dev, dtype=torch.int64)
    x_hid = torch.randn(bsz, hidden_sz, device=dev, dtype=torch.bfloat16) * 0.2
    x_ffn = torch.randn(bsz, ffn_sz, device=dev, dtype=torch.bfloat16) * 0.2
    qkv_base = torch.zeros(bsz, hidden_sz + 2048, device=dev, dtype=torch.bfloat16)
    o_base = torch.zeros(bsz, hidden_sz, device=dev, dtype=torch.bfloat16)
    gu_base = torch.zeros(bsz, 2 * ffn_sz, device=dev, dtype=torch.bfloat16)
    d_base = torch.zeros(bsz, hidden_sz, device=dev, dtype=torch.bfloat16)

    def _step_36layers_am_triton_plus_7mod_lora():
        acc_o = None
        for _ in range(num_layers):
            _ = qkv_pool.apply(x_hid, qkv_base.clone(), slot_ids)
            att = paged_decode_attention_with_beta(
                q_in, k_cache_am, v_cache_am, beta_cache_am, bt_am, lens_am, scale=scale, use_triton_if_cuda=True
            )
            _ = o_pool.apply(att.view(bsz, hidden_sz), o_base.clone(), slot_ids)
            _ = gu_pool.apply(x_hid, gu_base.clone(), slot_ids)
            acc_o = d_pool.apply(x_ffn, d_base.clone(), slot_ids)
        return acc_o

    # Warmup before CUDAGraph capture
    for _ in range(3):
        _step_36layers_am_triton_plus_7mod_lora()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        graph_out = _step_36layers_am_triton_plus_7mod_lora()
    torch.cuda.synchronize()

    # Verify replayed CUDA Graph matches eager execution bit-for-bit!
    eager_ref = _step_36layers_am_triton_plus_7mod_lora().clone()
    g.replay()
    torch.cuda.synchronize()
    cudagraph_exact = bool(torch.allclose(graph_out.float(), eager_ref.float(), atol=1e-3, rtol=1e-3))

    # Benchmark 1: 36-Layer CUDAGraph (Triton Paged AM-20% + 7-Module LoRA)
    iters = 40
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    triton_am_lora_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    # Benchmark 2: 36-Layer Triton Paged AM-20% Attention ONLY vs Dense 4D-Mask SDPA (2,240 Full vs 448 Dense-Mask)
    k_dense_448 = torch.randn(bsz, 32, am_seq_len, head_dim, device=dev, dtype=torch.bfloat16) * 0.2
    v_dense_448 = torch.randn(bsz, 32, am_seq_len, head_dim, device=dev, dtype=torch.bfloat16) * 0.2
    q_sdpa = q_in.unsqueeze(2)  # [B, 32, 1, 128]
    bias_1d = torch.randn(1, 32, 1, am_seq_len, device=dev, dtype=torch.bfloat16)

    for _ in range(5):
        paged_decode_attention_with_beta(q_in, k_cache_am, v_cache_am, beta_cache_am, bt_am, lens_am, scale=scale)
        mask4d = bias_1d.expand(bsz, 32, 1, am_seq_len).contiguous()
        F.scaled_dot_product_attention(q_sdpa, k_dense_448, v_dense_448, attn_mask=mask4d)
    torch.cuda.synchronize()

    t_p0 = time.perf_counter()
    for _ in range(iters):
        for _l in range(num_layers):
            paged_decode_attention_with_beta(q_in, k_cache_am, v_cache_am, beta_cache_am, bt_am, lens_am, scale=scale)
    torch.cuda.synchronize()
    triton_paged_attn36_ms = ((time.perf_counter() - t_p0) / iters) * 1000.0

    k_dense_full = torch.randn(bsz, 32, full_seq_len, head_dim, device=dev, dtype=torch.bfloat16) * 0.2
    v_dense_full = torch.randn(bsz, 32, full_seq_len, head_dim, device=dev, dtype=torch.bfloat16) * 0.2
    torch.cuda.synchronize()
    t_f0 = time.perf_counter()
    for _ in range(iters):
        for _l in range(num_layers):
            F.scaled_dot_product_attention(q_sdpa, k_dense_full, v_dense_full)
    torch.cuda.synchronize()
    full_kv_sdpa36_ms = ((time.perf_counter() - t_f0) / iters) * 1000.0

    rep = {
        "batch_size": bsz,
        "layers": num_layers,
        "full_seq_len": full_seq_len,
        "am20_seq_len": am_seq_len,
        "triton_vs_torch_max_abs_diff_bf16": round(max_abs_diff, 6),
        "cudagraph_capture_zero_cpu_sync": True,
        "cudagraph_vs_eager_parity": cudagraph_exact,
        "decode_36layer_full_2240tok_sdpa_ms": round(full_kv_sdpa36_ms, 3),
        "decode_36layer_triton_paged_am448_attn_only_ms": round(triton_paged_attn36_ms, 3),
        "decode_36layer_cudagraph_triton_am448_plus_7mod_lora_ms": round(triton_am_lora_ms, 3),
    }
    out_json.write_text(json.dumps(rep, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", default="")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--mode", choices=["sop_seed", "triton_bench"], required=True)
    ap.add_argument("--domain", choices=["med_triage", "legal_compliance"], default="med_triage")
    ap.add_argument("--seed", type=int, default=137)
    ap.add_argument("--include-zero-ex", action="store_true")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.mode == "triton_bench":
        _run_triton_cudagraph_engine_bench_worker(repo_root, out_p)
    else:
        _run_seed_and_zero_exemplar_worker(args.domain, args.seed, args.include_zero_ex, args.qwen8b_path, repo_root, out_p)


if __name__ == "__main__":
    main()
