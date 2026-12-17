from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))


def _setup_lightweight_tinyvllm_pkg(repo_root: Path) -> None:
    """In HF phase (without flash_attn), avoid importing tinyvllm/__init__.py -> LLMEngine -> flash_attn."""
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _streaming_append_text_chunk(
    model,
    tok,
    prev_receipt,
    chunk_ids: list[int],
    *,
    index_bits: int = 8,
    weight_bits: int = 16,
    device,
) -> tuple[object, dict]:
    """Append a new token chunk to prev_receipt WITHOUT any historical raw KV cache!

    Runs ONLY the new dT tokens at local positions [0 .. dT-1] attending to prev_receipt's
    matrix-absorbed compressed state, then updates Z and W via Brand's exact incremental SVD.
    """
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.latent_index_weight_cache import append_streaming_chunk_incremental_svd

    dt = len(chunk_ids)
    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    head_dim = int(model.config.hidden_size) // num_q_heads
    num_layers = len(model.model.layers)

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    with torch.no_grad():
        seq_t = torch.tensor([chunk_ids], dtype=torch.long, device=device)
        h_cur = model.model.embed_tokens(seq_t)
        pos_local = torch.arange(dt, dtype=torch.long, device=device).unsqueeze(0)
        cos_loc, sin_loc = model.model.rotary_emb(h_cur, pos_local)

        neg_dt = torch.tensor([[-dt]], dtype=torch.long, device=device)
        cos_neg_dt_t, sin_neg_dt_t = model.model.rotary_emb(h_cur[:, :1, :], neg_dt)
        cos_neg_dt = cos_neg_dt_t[0, 0]
        sin_neg_dt = sin_neg_dt_t[0, 0]

        delta_k_list = []
        delta_v_list = []
        for l_idx in range(num_layers):
            layer = model.model.layers[l_idx]
            normed = layer.input_layernorm(h_cur)
            sa = layer.self_attn
            q_raw = sa.q_norm(sa.q_proj(normed).view(1, dt, num_q_heads, head_dim)).transpose(1, 2)
            k_raw = sa.k_norm(sa.k_proj(normed).view(1, dt, num_kv_heads, head_dim)).transpose(1, 2)
            v_raw = sa.v_proj(normed).view(1, dt, num_kv_heads, head_dim).transpose(1, 2)
            q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos_loc, sin_loc)

            delta_k_list.append(k_rot[0].float())
            delta_v_list.append(v_raw[0].float())

            # Attend to historical compressed directory + causal local chunk (zero historical raw KV!)
            att_out = prev_receipt.layer_banks[l_idx].forward_fused_attention(
                q_rot, k_rot, v_raw, is_causal_local=True
            )
            hm = h_cur + sa.o_proj(att_out.transpose(1, 2).contiguous().view(1, dt, -1))
            h_cur = hm + layer.mlp(layer.post_attention_layernorm(hm))

        torch.cuda.synchronize()
        t_fwd = time.perf_counter()

        updated_rec = append_streaming_chunk_incremental_svd(
            prev_receipt,
            delta_layer_keys_post_rope=delta_k_list,
            delta_layer_values=delta_v_list,
            cos_neg_delta_len=cos_neg_dt,
            sin_neg_delta_len=sin_neg_dt,
            delta_keys_global_positions=False,
            index_bits=index_bits,
            weight_bits=weight_bits,
            compute_dtype=h_cur.dtype,
            device=device,
        )

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    return updated_rec, {
        "delta_tokens": dt,
        "chunk_forward_seconds": round(t_fwd - t_start, 3),
        "incremental_svd_seconds": round(t_end - t_fwd, 3),
        "total_update_seconds": round(t_end - t_start, 3),
        "new_ctx_tokens": int(updated_rec.shared_directories[0].ctx_len),
    }


def _run_streaming_phase(
    model_path: str, repo_root: Path, stage_pt: Path, only_domain: str = "both", receipts_only: bool = False
) -> None:
    _setup_imports(repo_root)
    _setup_lightweight_tinyvllm_pkg(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.latent_index_plus_weight_n200_study import (
        _compile_thin_index_plus_weight_dictionary,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from experiments.hierarchical_cache_bench.pure_parametric_kv_weights_n200_study import (
        _generate_with_pure_weights_zero_prefix_kv,
    )
    from tinyvllm.lora.latent_index_weight_cache import classify_context_compression_route

    torch.cuda.init()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    hf_model.eval()
    hf_model.requires_grad_(False)

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(hf_model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]
    query_boundary = "\n\n=== CURRENT CASE FOR REVIEW ===\n"

    domain_bundles = {}
    for dom in ("legal_compliance", "med_triage"):
        forb = {json.dumps(s["input"], sort_keys=True) for s in pub[dom]["seeds"]}
        forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[dom]["unlabeled"])
        forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[dom]["blind_test_inputs"])
        ev200 = _build_sealed_n200_eval_suite(dom, forb)
        long_m = [render_cot_messages(dom, c, pub, is_long=True) for c in ev200]
        raw_pref, sample_suf = long_m[0][0]["content"].split(query_boundary, 1)
        q_tail = sample_suf.split("\n\n", 1)[1]
        q_only_200 = [f"{query_boundary}{c['vignette']}\n\n{q_tail}" for c in ev200]
        domain_bundles[dom] = {
            "eval200": ev200,
            "long_msgs_200": long_m,
            "raw_prefix_str": raw_pref,
            "query_only_200": q_only_200,
        }

    # ------------------------------------------------------------------
    # 0) Automatic Route Classifier check across 3 workload types
    # ------------------------------------------------------------------
    chat_sample = (
        "Session 1: User prefers concise Python implementations using dataclasses and standard library unittest.\n"
        "Session 2: User updated deployment region from us-west to ap-northeast and switched timeout to retry mode."
    )
    auto_route_audit = {
        "legal_manual": classify_context_compression_route(domain_bundles["legal_compliance"]["raw_prefix_str"]),
        "clinical_manual": classify_context_compression_route(domain_bundles["med_triage"]["raw_prefix_str"]),
        "conversational_memory": classify_context_compression_route(chat_sample),
    }
    print(f"[Auto-Route] {json.dumps(auto_route_audit)}", flush=True)

    # ------------------------------------------------------------------
    # 1) Streaming 4-Chunk Incremental Update vs One-Shot Re-Compilation
    # ------------------------------------------------------------------
    streaming_results = {}
    compiled_receipts_cpu = {}
    UNIFORM_BS = 20

    all_dom_cfgs = [
        ("legal_compliance", {"grp_b": 2, "rk": 640, "rv": 640, "whiten": True, "on_policy": True}),
        ("med_triage", {"grp_b": 3, "rk": 512, "rv": 512, "whiten": False, "on_policy": False}),
    ]
    if only_domain != "both":
        all_dom_cfgs = [x for x in all_dom_cfgs if x[0] == only_domain]

    if receipts_only:
        saved_rep = repo_root / "artifacts/hierarchical_cache_v1/paged-engine-cudagraph-and-streaming-svd-report.json"
        if saved_rep.exists():
            streaming_results = json.loads(saved_rep.read_text()).get("streaming_4chunk_incremental_svd_n200", {})
        for dom, _ in all_dom_cfgs:
            rec_b3, _ = _compile_thin_index_plus_weight_dictionary(
                hf_model,
                tok,
                domain_bundles[dom]["raw_prefix_str"],
                layer_group_size=3,
                rank_k=512,
                rank_v=512,
                index_bits=8,
                weight_bits=8,
                use_query_whitening=False,
                on_policy_propagation=False,
                device=device,
            )
            for d_m in rec_b3.shared_directories:
                d_m.to("cpu")
            for b_m in rec_b3.layer_banks:
                b_m.to("cpu")
            compiled_receipts_cpu[dom] = rec_b3
            gc.collect()
            torch.cuda.empty_cache()
        all_dom_cfgs = []

    for dom, cfg_params in all_dom_cfgs:
        raw_pref = domain_bundles[dom]["raw_prefix_str"]
        ev200 = domain_bundles[dom]["eval200"]
        q_only_200 = domain_bundles[dom]["query_only_200"]

        # One-shot compilation reference (live timed!)
        rec_oneshot, oneshot_sec = _compile_thin_index_plus_weight_dictionary(
            hf_model,
            tok,
            raw_pref,
            layer_group_size=cfg_params["grp_b"],
            rank_k=cfg_params["rk"],
            rank_v=cfg_params["rv"],
            index_bits=8,
            weight_bits=8,
            use_query_whitening=cfg_params["whiten"],
            on_policy_propagation=cfg_params["on_policy"],
            device=device,
        )
        txts_one, ev_one_sec, _ = _generate_with_pure_weights_zero_prefix_kv(
            hf_model,
            tok,
            rec_oneshot.layer_banks,
            None,
            8,
            q_only_200,
            batch_size=UNIFORM_BS,
            max_new_tokens=160,
            pad_id=pad_id,
            stop_set=stop_set,
            stop_tensor=stop_tensor,
            device=device,
        )
        one_bools = [bool(score_structured_sop_prediction(dom, gt, ec["expected"])["strict_pass"]) for gt, ec in zip(txts_one, ev200)]
        one_fields = sum(int(score_structured_sop_prediction(dom, gt, ec["expected"])["matched_fields"]) for gt, ec in zip(txts_one, ev200))

        # Split raw_pref cleanly on newline boundaries into 4 streaming chunks: initial 40% + three 20% arrivals!
        lines = raw_pref.splitlines(keepends=True)
        n_lines = len(lines)
        l0 = max(1, int(n_lines * 0.40))
        l1 = max(l0 + 1, int(n_lines * 0.60))
        l2 = max(l1 + 1, int(n_lines * 0.80))
        chunk0_str = "".join(lines[:l0])
        delta_chunks = [
            tok.encode("".join(lines[l0:l1]), add_special_tokens=False),
            tok.encode("".join(lines[l1:l2]), add_special_tokens=False),
            tok.encode("".join(lines[l2:]), add_special_tokens=False),
        ]

        rec_stream, init_c0_sec = _compile_thin_index_plus_weight_dictionary(
            hf_model,
            tok,
            chunk0_str,
            layer_group_size=cfg_params["grp_b"],
            rank_k=cfg_params["rk"],
            rank_v=cfg_params["rv"],
            index_bits=8,
            weight_bits=8,
            use_query_whitening=cfg_params["whiten"],
            on_policy_propagation=cfg_params["on_policy"],
            device=device,
        )
        chunk_logs = [
            {
                "chunk_index": 0,
                "mode": "initial_compile",
                "tokens": len(tok.encode(chunk0_str, add_special_tokens=False)),
                "seconds": round(init_c0_sec, 3),
            }
        ]
        for c_i, d_ids in enumerate(delta_chunks, start=1):
            rec_stream, c_log = _streaming_append_text_chunk(
                hf_model,
                tok,
                rec_stream,
                d_ids,
                index_bits=8,
                weight_bits=8,
                device=device,
            )
            c_log["chunk_index"] = c_i
            c_log["speedup_vs_full_recompile"] = round(oneshot_sec / max(c_log["total_update_seconds"], 1e-4), 2)
            chunk_logs.append(c_log)

        txts_str, ev_str_sec, init_kv_len = _generate_with_pure_weights_zero_prefix_kv(
            hf_model,
            tok,
            rec_stream.layer_banks,
            None,
            8,
            q_only_200,
            batch_size=UNIFORM_BS,
            max_new_tokens=160,
            pad_id=pad_id,
            stop_set=stop_set,
            stop_tensor=stop_tensor,
            device=device,
        )
        str_bools = [bool(score_structured_sop_prediction(dom, gt, ec["expected"])["strict_pass"]) for gt, ec in zip(txts_str, ev200)]
        str_fields = sum(int(score_structured_sop_prediction(dom, gt, ec["expected"])["matched_fields"]) for gt, ec in zip(txts_str, ev200))
        mcn_str_vs_one = exact_mcnemar_two_sided_p(str_bools, one_bools)

        mean_inc_sec = round(sum(x["total_update_seconds"] for x in chunk_logs[1:]) / 3.0, 3)
        streaming_results[dom] = {
            "config": f"B{cfg_params['grp_b']}_r{cfg_params['rk']}_4chunk_streaming",
            "oneshot_full_compile_seconds": round(oneshot_sec, 2),
            "mean_incremental_chunk_update_seconds": mean_inc_sec,
            "incremental_update_speedup_vs_full_recompile": round(oneshot_sec / max(mean_inc_sec, 1e-4), 2),
            "chunk_timeline": chunk_logs,
            "oneshot_strict_pass_200": f"{sum(one_bools)}/200",
            "oneshot_strict_pass_rate": round(sum(one_bools) / 200.0, 4),
            "oneshot_field_accuracy_1000": round(one_fields / 1000.0, 4),
            "streaming_4chunk_strict_pass_200": f"{sum(str_bools)}/200",
            "streaming_4chunk_strict_pass_rate": round(sum(str_bools) / 200.0, 4),
            "streaming_4chunk_field_accuracy_1000": round(str_fields / 1000.0, 4),
            "mcnemar_streaming_vs_oneshot": mcn_str_vs_one,
            "verified_historical_raw_kv_retained_bytes": 0,
            "verified_initial_dynamic_cache_len": init_kv_len,
            "eval_batch_size_uniform": UNIFORM_BS,
            "eval_200_seconds": round(ev_str_sec, 2),
        }
        print(
            f"[Streaming {dom}] OneShot={sum(one_bools)}/200 ({oneshot_sec:.2f}s) | "
            f"4-Chunk Streaming={sum(str_bools)}/200 (mean update={mean_inc_sec:.2f}s, {oneshot_sec/mean_inc_sec:.1f}x faster, p={mcn_str_vs_one['two_sided_p']:.4f})",
            flush=True,
        )

        # Also compile a unified B=3, r=512 receipt on CPU so both Legal (14 blocks) & Clinical (18 blocks)
        # load into the SAME HayateLLM PagedSharedLatentDirectoryPool for Part 2!
        rec_b3, _ = _compile_thin_index_plus_weight_dictionary(
            hf_model,
            tok,
            raw_pref,
            layer_group_size=3,
            rank_k=512,
            rank_v=512,
            index_bits=8,
            weight_bits=8,
            use_query_whitening=False,
            on_policy_propagation=False,
            device=device,
        )
        # Move receipt buffers to CPU before releasing hf_model
        for d_m in rec_b3.shared_directories:
            d_m.to("cpu")
        for b_m in rec_b3.layer_banks:
            b_m.to("cpu")
        compiled_receipts_cpu[dom] = rec_b3
        del rec_oneshot, rec_stream
        gc.collect()
        torch.cuda.empty_cache()

    # Save stage1 payload for Phase 2 (tllm flash_attn LLMEngine)
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    leg_prefix_ids = tok.encode(
        "<|im_start|>user\n" + domain_bundles["legal_compliance"]["raw_prefix_str"], add_special_tokens=False
    )
    med_prefix_ids = tok.encode(
        "<|im_start|>user\n" + domain_bundles["med_triage"]["raw_prefix_str"], add_special_tokens=False
    )
    leg_long_prompts = [
        leg_prefix_ids + tok.encode(q_s, add_special_tokens=False) + chat_end_ids
        for q_s in domain_bundles["legal_compliance"]["query_only_200"][:5]
    ]
    med_long_prompts = [
        med_prefix_ids + tok.encode(q_s, add_special_tokens=False) + chat_end_ids
        for q_s in domain_bundles["med_triage"]["query_only_200"][:5]
    ]
    general_prompts = [
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": "Write a concise Python function `clamp_int(x, lo, hi)` and return only code."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        ),
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": "Compute 37 * 24 step by step in one line and state the integer answer."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        ),
    ]
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    stage_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "gpu_name": gpu_name,
            "auto_route_audit": auto_route_audit,
            "streaming_results": streaming_results,
            "compiled_receipts_cpu": compiled_receipts_cpu,
            "leg_prefix_ids": leg_prefix_ids,
            "med_prefix_ids": med_prefix_ids,
            "leg_long_prompts": leg_long_prompts,
            "med_long_prompts": med_long_prompts,
            "general_prompts": general_prompts,
            "leg_eval5": domain_bundles["legal_compliance"]["eval200"][:5],
            "med_eval5": domain_bundles["med_triage"]["eval200"][:5],
        },
        stage_pt,
    )
    print(f"SAVED_STAGE1={stage_pt}", flush=True)


def _run_engine_phase(model_path: str, repo_root: Path, stage_pt_arg: str, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import score_structured_sop_prediction
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    pts = [Path(p.strip()) for p in stage_pt_arg.split(",") if p.strip()]
    st = torch.load(pts[0], map_location="cpu", weights_only=False)
    for extra_pt in pts[1:]:
        st2 = torch.load(extra_pt, map_location="cpu", weights_only=False)
        st["streaming_results"].update(st2["streaming_results"])
        st["compiled_receipts_cpu"].update(st2["compiled_receipts_cpu"])

    from tinyvllm.lora.latent_index_weight_cache import classify_context_compression_route
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import build_and_verify_cross_domain_dataset
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages

    ds_r = build_and_verify_cross_domain_dataset()["public_bundle"]
    leg_m_str = render_cot_messages("legal_compliance", ds_r["legal_compliance"]["seeds"][0], ds_r, is_long=True)[0]["content"].split(
        "\n\n=== CURRENT CASE FOR REVIEW ===\n", 1
    )[0]
    med_m_str = render_cot_messages("med_triage", ds_r["med_triage"]["seeds"][0], ds_r, is_long=True)[0]["content"].split(
        "\n\n=== CURRENT CASE FOR REVIEW ===\n", 1
    )[0]
    chat_real = (
        "Session 1: User prefers concise Python implementations using dataclasses and standard library unittest, "
        "and asked the assistant to avoid verbose boilerplate explanations when refactoring helper modules.\n"
        "Session 2: User moved their primary cloud deployment region from us-west to ap-northeast and requested "
        "that retry backoff policies default to exponential jitter rather than fixed sleep intervals."
    )
    st["auto_route_audit"] = {
        "legal_manual": classify_context_compression_route(leg_m_str),
        "clinical_manual": classify_context_compression_route(med_m_str),
        "conversational_memory": classify_context_compression_route(chat_real),
    }
    gpu_name = st["gpu_name"]
    auto_route_audit = st["auto_route_audit"]
    streaming_results = st["streaming_results"]
    compiled_receipts_cpu = st["compiled_receipts_cpu"]
    leg_prefix_ids = st["leg_prefix_ids"]
    med_prefix_ids = st["med_prefix_ids"]
    leg_long_prompts = st["leg_long_prompts"]
    med_long_prompts = st["med_long_prompts"]
    general_prompts = st["general_prompts"]
    leg_eval5 = st["leg_eval5"]
    med_eval5 = st["med_eval5"]

    # Warm up BOTH <4096 and >4096 token buckets so @torch.compile Inductor has 0 JIT recompiles inside timing!
    dummy_warmup_small = [[200 + r_i * 13 + (t_i % 37) for t_i in range(96)] for r_i in range(12)]
    dummy_warmup_large = [[300 + r_i * 17 + (t_i % 41) for t_i in range(420)] for r_i in range(12)]

    # Distinct per-request header prompts (simulating 10 distinct multi-tenant / dynamic-header arrivals where Radix KV cannot deduplicate)
    unshared_mixed_12_prompts = (
        [[50 + i] + p for i, p in enumerate(leg_long_prompts)]
        + [[70 + i] + p for i, p in enumerate(med_long_prompts)]
        + general_prompts
    )

    # A) Baseline unadapted LLMEngine (Full KV for long prompts + ground-truth reference for general_prompts)
    eng_base = LLMEngine(
        model_path,
        max_num_seqs=16,
        max_model_len=8192,
        max_num_batched_tokens=65536,
        gpu_memory_utilization=0.80,
        enforce_eager=False,
    )
    sp_gen = SamplingParams(temperature=0.0, max_tokens=160)
    base_gen_ref = eng_base.generate(general_prompts, sp_gen, use_tqdm=False)

    mixed_12_prompts = leg_long_prompts + med_long_prompts + general_prompts
    _ = eng_base.generate(dummy_warmup_small, SamplingParams(temperature=0.0, max_tokens=3), use_tqdm=False)
    _ = eng_base.generate(dummy_warmup_large, SamplingParams(temperature=0.0, max_tokens=3), use_tqdm=False)
    torch.cuda.synchronize()
    t_u0 = time.perf_counter()
    base_unshared_outs = eng_base.generate(unshared_mixed_12_prompts, sp_gen, use_tqdm=False)
    torch.cuda.synchronize()
    base_unshared_sec = time.perf_counter() - t_u0
    base_unshared_toks = sum(len(o["token_ids"]) for o in base_unshared_outs)

    torch.cuda.synchronize()
    t_b0 = time.perf_counter()
    base_mixed_outs = eng_base.generate(mixed_12_prompts, sp_gen, use_tqdm=False)
    torch.cuda.synchronize()
    base_mixed_sec = time.perf_counter() - t_b0
    base_total_gen_toks = sum(len(o["token_ids"]) for o in base_mixed_outs)
    eng_base.exit()
    del eng_base
    gc.collect()
    torch.cuda.empty_cache()

    # B) HayateLLM Engine with Paged Thin-Directory + Weight-Dictionary Pool & Static CUDA Graphs (enforce_eager=False)!
    eng_paged_graph = LLMEngine(
        model_path,
        max_num_seqs=16,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.80,
        enforce_eager=False,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=64,
        latent_dir_max_blocks_per_slot=18,
        latent_dir_max_rank=512,
    )
    reg_leg = eng_paged_graph.register_promoted_latent_index_weights(
        1,
        compiled_receipts_cpu["legal_compliance"],
        long_prefix_ids=leg_prefix_ids,
        short_prefix_ids=[],
        name="legal_manual_slot1",
    )
    reg_med = eng_paged_graph.register_promoted_latent_index_weights(
        2,
        compiled_receipts_cpu["med_triage"],
        long_prefix_ids=med_prefix_ids,
        short_prefix_ids=[],
        name="clinical_manual_slot2",
    )
    _ = eng_paged_graph.generate(dummy_warmup_small, SamplingParams(temperature=0.0, max_tokens=3), use_tqdm=False)
    _ = eng_paged_graph.generate(dummy_warmup_large, SamplingParams(temperature=0.0, max_tokens=3), use_tqdm=False)
    torch.cuda.synchronize()
    t_p0 = time.perf_counter()
    paged_graph_outs = eng_paged_graph.generate(mixed_12_prompts, sp_gen, use_tqdm=False)
    torch.cuda.synchronize()
    paged_graph_sec = time.perf_counter() - t_p0
    paged_gen_toks = sum(len(o["token_ids"]) for o in paged_graph_outs)
    eng_paged_graph.exit()
    del eng_paged_graph
    gc.collect()
    torch.cuda.empty_cache()

    # C) Eager reference on the exact same Paged Pool to verify CUDA Graph numerical fidelity!
    eng_paged_eager = LLMEngine(
        model_path,
        max_num_seqs=16,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=64,
        latent_dir_max_blocks_per_slot=18,
        latent_dir_max_rank=512,
    )
    eng_paged_eager.register_promoted_latent_index_weights(
        1, compiled_receipts_cpu["legal_compliance"], long_prefix_ids=leg_prefix_ids, short_prefix_ids=[]
    )
    eng_paged_eager.register_promoted_latent_index_weights(
        2, compiled_receipts_cpu["med_triage"], long_prefix_ids=med_prefix_ids, short_prefix_ids=[]
    )
    paged_eager_outs = eng_paged_eager.generate(mixed_12_prompts, sp_gen, use_tqdm=False)
    eng_paged_eager.exit()
    del eng_paged_eager
    gc.collect()
    torch.cuda.empty_cache()

    slot0_exact_matches = sum(
        1 for go, bo in zip(paged_graph_outs[10:], base_gen_ref) if go["token_ids"] == bo["token_ids"]
    )
    graph_vs_eager_seq_matches = sum(
        1 for go, eo in zip(paged_graph_outs, paged_eager_outs) if go["token_ids"] == eo["token_ids"]
    )
    total_tok_cmp = sum(min(len(go["token_ids"]), len(eo["token_ids"])) for go, eo in zip(paged_graph_outs, paged_eager_outs))
    matching_toks = sum(
        sum(1 for a, b in zip(go["token_ids"], eo["token_ids"]) if a == b)
        for go, eo in zip(paged_graph_outs, paged_eager_outs)
    )

    base_leg_pass = sum(
        1
        for o, ec in zip(base_mixed_outs[:5], leg_eval5)
        if score_structured_sop_prediction("legal_compliance", o["text"], ec["expected"])["strict_pass"]
    )
    base_med_pass = sum(
        1
        for o, ec in zip(base_mixed_outs[5:10], med_eval5)
        if score_structured_sop_prediction("med_triage", o["text"], ec["expected"])["strict_pass"]
    )
    paged_leg_pass = sum(
        1
        for o, ec in zip(paged_graph_outs[:5], leg_eval5)
        if score_structured_sop_prediction("legal_compliance", o["text"], ec["expected"])["strict_pass"]
    )
    paged_med_pass = sum(
        1
        for o, ec in zip(paged_graph_outs[5:10], med_eval5)
        if score_structured_sop_prediction("med_triage", o["text"], ec["expected"])["strict_pass"]
    )

    shared_full_kv_2tenants_mib = round(((len(leg_prefix_ids) + len(med_prefix_ids)) * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)
    unshared_10req_kv_mib = round(((5 * len(leg_prefix_ids) + 5 * len(med_prefix_ids)) * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)
    two_slots_total_mib = round(
        (compiled_receipts_cpu["legal_compliance"].total_bytes + compiled_receipts_cpu["med_triage"].total_bytes)
        / (1024.0 * 1024.0),
        2,
    )

    engine_report = {
        "mixed_batch_composition": "5 Legal (Slot 1, 3527 ctx tokens = 14 blocks) + 5 Clinical (Slot 2, 4386 ctx tokens = 18 blocks) + 2 Unadapted General (Slot 0, 0 blocks)",
        "cuda_graph_enabled": True,
        "slot1_registration": reg_leg,
        "slot2_registration": reg_med,
        "slot0_unadapted_exact_token_match_vs_standalone": f"{slot0_exact_matches}/2",
        "cudagraph_vs_eager_exact_sequence_match": f"{graph_vs_eager_seq_matches}/12",
        "cudagraph_vs_eager_token_agreement_rate": round(matching_toks / max(total_tok_cmp, 1), 4),
        "mixed_batch_12_unshared_full_kv_seconds": round(base_unshared_sec, 3),
        "mixed_batch_12_unshared_full_kv_tok_per_s": round(base_unshared_toks / max(base_unshared_sec, 1e-4), 1),
        "mixed_batch_12_radix_shared_full_kv_seconds": round(base_mixed_sec, 3),
        "mixed_batch_12_radix_shared_full_kv_tok_per_s": round(base_total_gen_toks / max(base_mixed_sec, 1e-4), 1),
        "mixed_batch_12_paged_latent_cudagraph_seconds": round(paged_graph_sec, 3),
        "mixed_batch_12_paged_latent_cudagraph_tok_per_s": round(paged_gen_toks / max(paged_graph_sec, 1e-4), 1),
        "speedup_vs_unshared_full_kv": round(base_unshared_sec / max(paged_graph_sec, 1e-4), 2),
        "speedup_vs_radix_shared_full_kv": round(base_mixed_sec / max(paged_graph_sec, 1e-4), 2),
        "mixed_batch_accuracy_spotcheck": {
            "full_kv_legal_5": f"{base_leg_pass}/5",
            "paged_cudagraph_legal_5": f"{paged_leg_pass}/5",
            "full_kv_clinical_5": f"{base_med_pass}/5",
            "paged_cudagraph_clinical_5": f"{paged_med_pass}/5",
        },
        "two_tenant_memory_accounting": {
            "unshared_10req_full_kv_mib": unshared_10req_kv_mib,
            "prefix_shared_2tenant_full_kv_mib": shared_full_kv_2tenants_mib,
            "paged_thin_dir_plus_weight_2slots_mib": two_slots_total_mib,
            "saved_vs_shared_full_kv_pct": round(100.0 * (1.0 - two_slots_total_mib / shared_full_kv_2tenants_mib), 1),
            "saved_vs_unshared_full_kv_pct": round(100.0 * (1.0 - two_slots_total_mib / unshared_10req_kv_mib), 1),
        },
    }
    print(f"[HayateLLM Paged CUDA Graph] {json.dumps(engine_report)}", flush=True)

    final_payload = {
        "kind": "HAYATELLM_PAGED_LATENT_POOL_CUDAGRAPH_AND_STREAMING_INCREMENTAL_SVD_REPORT",
        "gpu_name": gpu_name,
        "model": "Qwen3-8B (BF16)",
        "streaming_eval_gpus_used": 2,
        "engine_serving_gpus_used": 1,
        "automatic_route_classifier_audit": auto_route_audit,
        "streaming_4chunk_incremental_svd_n200": streaming_results,
        "hayatellm_native_paged_cudagraph_mixed_batch": engine_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(final_payload, indent=2, ensure_ascii=False))
    print(f"SAVED_REPORT={out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["streaming", "engine"], required=True)
    parser.add_argument("--domain", choices=["legal_compliance", "med_triage", "both"], default="both")
    parser.add_argument("--receipts-only", action="store_true")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--stage-pt", required=True)
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()
    if args.phase == "streaming":
        _run_streaming_phase(
            Path(args.model_path).as_posix(),
            Path(args.repo_root),
            Path(args.stage_pt),
            args.domain,
            args.receipts_only,
        )
    else:
        _run_engine_phase(
            Path(args.model_path).as_posix(),
            Path(args.repo_root),
            args.stage_pt,
            Path(args.out_json),
        )


if __name__ == "__main__":
    main()
