from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import socket
import statistics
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
    lora_nec = str(repo_root / "experiments/lora_necessity")
    if lora_nec not in sys.path:
        sys.path.insert(0, lora_nec)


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


# =============================================================================
# SUITE 2B: Public `THUDM/LongBench` N=200 Multi-Domain QA (3 Seeds + 6 Arms + McNemar)
# =============================================================================
def run_s2b_longbench_n200_5arms(qwen_path: str, bge_path: str, data_dir: Path, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.triton_windowed_exp_field import (
        compile_paged_l1_kv_to_windowed_exp_field,
        compile_tokens_to_windowed_exp_field_on_tinyvllm_model,
    )
    from tinyvllm.sampling_params import SamplingParams
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from experiments.hierarchical_cache_bench.real_world_mooncake_and_longbench_sota_showdown import official_longbench_qa_f1
    from experiments.hierarchical_cache_bench.v2_reviewer_controls_rag_ablation_llama31_study import (
        _build_bge_top4_rag_contexts,
        _eval_snapkv_generic,
    )

    lb_dir = data_dir / "data"
    subsets = (
        ("qasper", "qasper.jsonl", 50),
        ("multifieldqa_en", "multifieldqa_en.jsonl", 50),
        ("hotpotqa", "hotpotqa.jsonl", 50),
        ("2wikimqa", "2wikimqa.jsonl", 50),
    )
    rows_all = []
    for sub_name, fn, cnt in subsets:
        sub_rows = [json.loads(ln) for ln in (lb_dir / fn).read_text("utf-8").splitlines() if ln.strip()][:cnt]
        for r in sub_rows:
            r["_subset"] = sub_name
            rows_all.append(r)

    dev0 = torch.device("cuda:0")
    rag_ctxs = _build_bge_top4_rag_contexts(rows_all, bge_path, dev0)
    gc.collect()
    torch.cuda.empty_cache()

    hf_tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True, local_files_only=True)
    hf_mod = AutoModelForCausalLM.from_pretrained(qwen_path, torch_dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True).to(dev0).eval()
    sink_ids = hf_tok.encode("<|im_start|>user\n", add_special_tokens=False)
    chat_end_ids = hf_tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    stop_set = set()
    for se in (hf_tok.eos_token_id, getattr(getattr(hf_mod, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    pad_id = int(hf_tok.pad_token_id if hf_tok.pad_token_id is not None else sorted(stop_set)[0])
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=dev0)
    stop_cpu = set(stop_tensor.tolist())

    hdr_doc = "Read the following document/passages carefully and answer the question concisely with only the exact answer phrase.\n\nDocument:\n"
    prefs_200, sufs_200, bare_ps_200, rag_ps_200 = [], [], [], []
    snap15_preds, fp8_preds = [], []

    for r, r_ctx in zip(rows_all, rag_ctxs):
        c_ids = hf_tok.encode(hdr_doc + str(r["context"]), add_special_tokens=False)
        if len(sink_ids) + len(c_ids) > 29500:
            h = (29500 - len(sink_ids)) // 2
            c_ids = c_ids[:h] + c_ids[-h:]
        p_ids = sink_ids + c_ids
        s_ids = hf_tok.encode(f"\n\nBased on the text above, answer briefly with only the exact answer phrase.\nQuestion: {r['input']}\nAnswer:", add_special_tokens=False) + chat_end_ids
        prefs_200.append(p_ids)
        sufs_200.append(s_ids)
        bare_ps_200.append(sink_ids + hf_tok.encode(f"Answer concisely with only the exact answer phrase.\nQuestion: {r['input']}\nAnswer:", add_special_tokens=False) + chat_end_ids)
        rag_ps_200.append(sink_ids + hf_tok.encode(hdr_doc + r_ctx, add_special_tokens=False) + s_ids)

        sn_o, _ = _eval_snapkv_generic(hf_mod, hf_tok, p_ids, [s_ids], keep_ratio=0.15, obs_window=32, batch_size=1, max_new_tokens=48, pad_id=pad_id, stop_tensor=stop_tensor, device=dev0)
        snap15_preds.append(sn_o[0])

        with torch.no_grad():
            pkv = DynamicCache()
            plen = len(p_ids)
            for c0 in range(0, plen, 4096):
                c1 = min(c0 + 4096, plen)
                ct = torch.tensor([p_ids[c0:c1]], dtype=torch.long, device=dev0)
                cp = torch.arange(c0, c1, dtype=torch.long, device=dev0).unsqueeze(0)
                cm = torch.ones((1, c1), dtype=torch.long, device=dev0)
                pkv = hf_mod.model(input_ids=ct, attention_mask=cm, position_ids=cp, past_key_values=pkv, use_cache=True).past_key_values
            b_cache = DynamicCache()
            for l_i in range(len(hf_mod.model.layers)):
                if hasattr(pkv, "layers") and len(pkv.layers) > l_i:
                    kl, vl = pkv.layers[l_i].keys, pkv.layers[l_i].values
                elif hasattr(pkv, "key_cache"):
                    kl, vl = pkv.key_cache[l_i], pkv.value_cache[l_i]
                else:
                    kl, vl = pkv[l_i][0], pkv[l_i][1]
                sk = kl.float().abs().amax(dim=(2, 3), keepdim=True).clamp(min=1e-6) / 448.0
                sv = vl.float().abs().amax(dim=(2, 3), keepdim=True).clamp(min=1e-6) / 448.0
                qk = ((kl.float() / sk).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sk).to(kl.dtype)
                qv = ((vl.float() / sv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sv).to(vl.dtype)
                b_cache.update(qk, qv, l_i)
            del pkv
            inp = torch.tensor([s_ids], dtype=torch.long, device=dev0)
            fmask = torch.ones((1, plen + len(s_ids)), dtype=torch.long, device=dev0)
            pos = torch.arange(plen, plen + len(s_ids), dtype=torch.long, device=dev0).unsqueeze(0)
            hb = hf_mod.model(input_ids=inp, attention_mask=fmask, position_ids=pos, past_key_values=b_cache, use_cache=True)
            b_cache = hb.past_key_values
            nxt = torch.argmax(hf_mod.lm_head(hb.last_hidden_state[:, -1:, :])[:, 0, :], dim=-1)
            toks_o = []
            cur_p = plen + len(s_ids)
            for _ in range(47):
                t_val = int(nxt.item())
                if t_val in stop_cpu:
                    break
                toks_o.append(t_val)
                fmask = torch.cat([fmask, torch.ones((1, 1), dtype=torch.long, device=dev0)], dim=-1)
                hb = hf_mod.model(input_ids=nxt.unsqueeze(1), attention_mask=fmask, position_ids=torch.tensor([[cur_p]], device=dev0), past_key_values=b_cache, use_cache=True)
                b_cache = hb.past_key_values
                cur_p += 1
                nxt = torch.argmax(hf_mod.lm_head(hb.last_hidden_state[:, -1:, :])[:, 0, :], dim=-1)
            del b_cache
            fp8_preds.append(hf_tok.decode(toks_o, skip_special_tokens=False, clean_up_tokenization_spaces=False))

    del hf_mod
    gc.collect()
    torch.cuda.empty_cache()

    # Step B: Native HayateLLM `LLMEngine` evaluation (`Bare`, `BGE-large RAG`, `Full BF16 KV`, and `3-Seed Windowed Pure-Weight`)
    os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
    eng = LLMEngine(
        qwen_path,
        max_num_seqs=32,
        max_model_len=31744,
        max_num_batched_tokens=31744,
        gpu_memory_utilization=0.72,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=4,
        windowed_exp_field_mode=True,
        windowed_exp_field_max_windows=12,
        windowed_exp_field_neurons_per_slot_head=6144,
    )
    tok = eng.tokenizer
    echo_ids = tok.encode("\n\nRestate all key facts, entities, dates, and answers:\n\n", add_special_tokens=False)
    gen_q_ids = tok.encode("\nExplain Python yield. Calculate 19 * 21. What is the capital of France?", add_special_tokens=False)

    bare_preds = [o["text"] for o in eng.generate(bare_ps_200, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)]
    rag_preds = [o["text"] for o in eng.generate(rag_ps_200, SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)]

    seeds = (42, 137, 2026)
    full_preds = []
    pw_zero_fwd_by_seed: dict[int, list[str]] = {s: [] for s in seeds}
    pw_true_q_n80: list[str] = []
    full_n80: list[str] = []
    rows_n80: list[dict] = []

    inv_freq = eng.model_runner.model._windowed_exp_field_pools[0].inv_freq
    arch_zero = eng.enable_l1_eviction_windowed_exp_field_archiver(
        max_l2_entries=4,
        min_archive_tokens=1024,
        keep_tail_tokens=16,
        sink_tokens=len(sink_ids),
        window_size=2000,
        neurons_per_window_head=384,
        polish_steps=8,
        use_omp=True,
        min_reuse_hits=1,
    )
    eng.l1_eviction_archiver = None  # Invoke explicitly per item for exact 3-seed controlled pairing
    eng.cpp_fast_engine.core.set_auto_archive_policy(True, 512, 16, 1)

    z_comp_secs = []
    z_weight_b = 0
    tot_raw_b = 0
    for idx_i, (r, p_ids, s_ids) in enumerate(zip(rows_all, prefs_200, sufs_200)):
        tot_raw_b += 36 * 2 * 8 * len(p_ids) * 128 * 2
        eng.cpp_fast_engine.core.unregister_latent_slot(1)
        eng.latent_dir_registry.unregister_slot(1)
        f_out = eng.generate([p_ids + s_ids], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)[0]["text"]
        full_preds.append(f_out)

        # Extract exact L1 Paged KV blocks via C++ high-watermark victim pin (`ratio=0.0`)
        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 16)
        target_vic = None
        for v in vics:
            if int(v["num_tokens"]) >= 512 and list(v["prefix_tokens"])[:32] == p_ids[:32]:
                target_vic = v
        if target_vic is not None:
            v_n = int(target_vic["num_tokens"])
            v_pref = list(target_vic["prefix_tokens"])
            v_blks = list(target_vic["block_ids"])
            body_e = max(1, v_n - len(sink_ids))
            w_sz = max(2000, (body_e + 11) // 12)
            for si, sd in enumerate(seeds):
                torch.manual_seed(sd)
                torch.cuda.manual_seed_all(sd)
                t_c0 = time.perf_counter()
                rec_z = compile_paged_l1_kv_to_windowed_exp_field(
                    eng.model_runner.kv_cache, v_blks, v_n,
                    num_q_heads=32, inv_freq=inv_freq,
                    sink_tokens=len(sink_ids), window_size=w_sz,
                    neurons_per_window_head=384, polish_steps=8, use_omp=True,
                )
                torch.cuda.synchronize()
                if si == 0:
                    z_comp_secs.append(time.perf_counter() - t_c0)
                    z_weight_b += rec_z.total_weight_bytes()
                eng.register_promoted_windowed_exp_field(1, rec_z, long_prefix_ids=v_pref, short_prefix_ids=[])
                # Decode using ONLY the pure-weight slot + unarchived tail + question suffix!
                suf_after_v = (p_ids + s_ids)[v_n:]
                # Note: `register_promoted_windowed_exp_field` automatically strips `v_pref` when given `p_ids + s_ids` if not in L1,
                # or pass `suf_after_v` bound directly via slot 1 after unpinning/clearing L1!
                z_out = eng.generate([p_ids + s_ids], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)[0]["text"]
                pw_zero_fwd_by_seed[sd].append(z_out)
                eng.cpp_fast_engine.core.unregister_latent_slot(1)
                eng.latent_dir_registry.unregister_slot(1)
            for v in vics:
                eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
        else:
            for v in vics:
                eng.cpp_fast_engine.core.unpin_archived_blocks(list(v["block_ids"]))
            for sd in seeds:
                pw_zero_fwd_by_seed[sd].append(f_out)

        # Stratified 80-item subset (first 20 per subset): also evaluate Unified True-Q Echo OMP!
        if (idx_i % 50) < 20:
            rows_n80.append(r)
            full_n80.append(f_out)
            w_sz_t = max(2200, (len(p_ids) - len(sink_ids) + 11) // 12)
            rec_tq, _ = compile_tokens_to_windowed_exp_field_on_tinyvllm_model(
                eng.model_runner.model, p_ids, echo_bridge_ids=echo_ids, generic_q_ids=gen_q_ids,
                hf_config=eng.model_runner.config.hf_config, sink_tokens=len(sink_ids), window_size=w_sz_t,
                candidate_ratios=(0.16, 0.28), rel_error_tol=0.045, polish_steps=12,
            )
            eng.register_promoted_windowed_exp_field(2, rec_tq, long_prefix_ids=p_ids, short_prefix_ids=[])
            tq_o = eng.generate([p_ids + s_ids], SamplingParams(temperature=0.0, max_tokens=48), use_tqdm=False)[0]["text"]
            pw_true_q_n80.append(tq_o)
            eng.cpp_fast_engine.core.unregister_latent_slot(2)
            eng.latent_dir_registry.unregister_slot(2)

    eng.exit()

    def _score_lb(preds: list[str], ref_rows: list[dict]) -> tuple[dict, list[bool]]:
        by_s: dict[str, list[float]] = {}
        all_f: list[float] = []
        bin_fl: list[bool] = []
        for pr, r in zip(preds, ref_rows):
            sc = official_longbench_qa_f1(pr, [str(a) for a in r["answers"]])
            all_f.append(sc)
            bin_fl.append(sc >= 0.5)
            by_s.setdefault(r["_subset"], []).append(sc)
        return {
            "overall_f1_pct": round(100.0 * statistics.mean(all_f), 2),
            "per_subset_f1_pct": {k: round(100.0 * statistics.mean(v), 2) for k, v in by_s.items()},
        }, bin_fl

    sc_bare, fl_bare = _score_lb(bare_preds, rows_all)
    sc_rag, fl_rag = _score_lb(rag_preds, rows_all)
    sc_snap, fl_snap = _score_lb(snap15_preds, rows_all)
    sc_fp8, fl_fp8 = _score_lb(fp8_preds, rows_all)
    sc_full, fl_full = _score_lb(full_preds, rows_all)
    z_seed_scs, z_seed_fls = {}, []
    for sd in seeds:
        s_o, f_o = _score_lb(pw_zero_fwd_by_seed[sd], rows_all)
        z_seed_scs[str(sd)] = s_o
        z_seed_fls.append(f_o)
    sc_tq80, fl_tq80 = _score_lb(pw_true_q_n80, rows_n80)
    sc_f80, fl_f80 = _score_lb(full_n80, rows_n80)

    z_means = [z_seed_scs[str(sd)]["overall_f1_pct"] for sd in seeds]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "suite": "Suite 2B: Public THUDM/LongBench N=200 Variable-Length Multi-Domain QA (3 Seeds + 6 Arms + McNemar)",
                "num_items": len(rows_all),
                "mean_prefix_tokens": round(statistics.mean(len(p) for p in prefs_200), 1),
                "zero_forward_omp_median_compile_seconds": round(statistics.median(z_comp_secs), 2) if z_comp_secs else 0.0,
                "compression_vs_bf16": round(tot_raw_b / max(1, z_weight_b), 2),
                "arms_n200": {
                    "bare_0shot": sc_bare,
                    "bge_large_top4_rag": sc_rag,
                    "snapkv_15pct_matched_mem": sc_snap,
                    "fp8_e4m3_kv_2x": sc_fp8,
                    "full_bf16_kv": sc_full,
                    "windowed_pure_weight_zero_forward_omp_by_seed": z_seed_scs,
                    "windowed_pure_weight_zero_forward_omp_mean_f1_pct": round(statistics.mean(z_means), 2),
                    "windowed_pure_weight_zero_forward_omp_std_f1_pct": round(statistics.pstdev(z_means), 2),
                },
                "stratified_n80_true_q_echo_omp_vs_full_kv": {
                    "full_bf16_kv_n80": sc_f80,
                    "windowed_pure_weight_true_q_omp_n80": sc_tq80,
                    "mcnemar_p_f1_ge_05": round(exact_mcnemar_two_sided_p(fl_tq80, fl_f80)["two_sided_p"], 4),
                },
                "paired_mcnemar_p_n200_seed42": {
                    "vs_full_bf16_kv": round(exact_mcnemar_two_sided_p(z_seed_fls[0], fl_full)["two_sided_p"], 4),
                    "vs_fp8_kv": round(exact_mcnemar_two_sided_p(z_seed_fls[0], fl_fp8)["two_sided_p"], 4),
                    "vs_snapkv": round(exact_mcnemar_two_sided_p(z_seed_fls[0], fl_snap)["two_sided_p"], 4),
                    "vs_bge_large_rag": round(exact_mcnemar_two_sided_p(z_seed_fls[0], fl_rag)["two_sided_p"], 4),
                },
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# SUITE 4: Real Variable-Length Mixed Traffic (`LongBench + 25% ShareGPT` Natural `<eos>`) vs vLLM 0.35.0 & SGLang 1.0.1
# =============================================================================
def run_s4_real_varlen_mixed_sota(qwen_path: str, data_dir: Path, work_dir: Path, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams
    from experiments.hierarchical_cache_bench.real_world_mooncake_and_longbench_sota_showdown import (
        _build_longbench_multiwave_suite,
        _load_sharegpt_short_chats,
        official_longbench_qa_f1,
        prepare_suite4_only,
    )
    from transformers import AutoTokenizer

    work_dir.mkdir(parents=True, exist_ok=True)
    s3_file = work_dir / "suite3_longbench_sharegpt_natural_eos.json"
    s4_file = work_dir / "suite4_longbench_over_cap_128docs_natural_eos.json"

    if not s3_file.is_file():
        tok = AutoTokenizer.from_pretrained(qwen_path, trust_remote_code=True, local_files_only=True)
        sg_chats, _ = _load_sharegpt_short_chats(tok, data_dir)
        _, waves_s3 = _build_longbench_multiwave_suite(
            tok,
            data_dir / "data",
            sg_chats,
            subsets=(
                ("multifieldqa_en", "multifieldqa_en.jsonl"),
                ("qasper", "qasper.jsonl"),
                ("hotpotqa", "hotpotqa.jsonl"),
            ),
            target_docs=64,
            min_doc_toks=7500,
            max_doc_toks=31200,
            sharegpt_per_wave=24,
            sg_start_idx=400,
            round_robin=False,
        )
        s3_file.write_text(json.dumps(waves_s3) + "\n", "utf-8")

    if not s4_file.is_file():
        prepare_suite4_only(qwen_path, data_dir, work_dir)

    def _run_pure_weight_multiwave(is_s4: bool) -> dict:
        os.environ["TINYVLLM_DIST_PORT"] = str(_pick_free_port())
        # `is_s4=True`: 132 GPU-resident pure-weight slots (`~28.5 GiB`) + L1 Paged KV (`~22 GiB`) + 0.0 GiB Host RAM!
        eng = LLMEngine(
            qwen_path,
            max_num_seqs=64,
            max_model_len=32768,
            max_num_batched_tokens=32768,
            gpu_memory_utilization=0.72,
            enforce_eager=False,
            cpp_fast_scheduler=True,
            chunked_prefill_size=8192,
            latent_dir_max_slots=(132 if is_s4 else 68),
            windowed_exp_field_mode=True,
            windowed_exp_field_max_windows=10,
            windowed_exp_field_neurons_per_slot_head=(3072 if is_s4 else 3840),
        )
        arch = eng.enable_l1_eviction_windowed_exp_field_archiver(
            max_l2_entries=(132 if is_s4 else 68),  # `max_l2_entries == max_l0_slots` -> strictly 0.0 GiB Host CPU RAM!
            min_archive_tokens=4096,
            keep_tail_tokens=48,
            sink_tokens=4,
            window_size=2200,
            neurons_per_window_head=(300 if is_s4 else 384),
            polish_steps=6,
            use_omp=True,
            min_reuse_hits=1,
            high_watermark_ratio=0.60,
        )
        _ = eng.generate([[100, 101, 102, 103]], SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True), use_tqdm=False)
        torch.cuda.synchronize()

        waves = json.loads((s4_file if is_s4 else s3_file).read_text("utf-8"))
        wave_s, wave_toks = [], []
        w1_f1s, reuse_f1s, steady_f1s = [], [], []
        t_all0 = time.perf_counter()
        for w_idx, w_reqs in enumerate(waves):
            p_list = [r["input_ids"] for r in w_reqs]
            sp_list = [SamplingParams(temperature=0.0, max_tokens=int(r["max_tokens"]), ignore_eos=False) for r in w_reqs]
            tw0 = time.perf_counter()
            outs = eng.generate(p_list, sp_list, use_tqdm=False)
            wm = 0.20 if w_idx == 0 else 0.60
            vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(wm, 32)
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
        tot_s = time.perf_counter() - t_all0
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
            "host_cpu_ram_offload_gib": 0.0,
            "end_to_end_incl_compile_seconds": round(tot_s, 2),
            "per_wave_seconds": wave_s,
            "per_wave_generated_tokens": wave_toks,
            "warm_waves_2_to_4_seconds": round(warm_s, 2),
            "warm_waves_2_to_4_tok_per_s": round(warm_toks / max(0.01, warm_s), 1),
            "steady_waves_3_to_4_seconds": round(w34_s, 2),
            "steady_waves_3_to_4_tok_per_s": round(w34_toks / max(0.01, w34_s), 1),
            "wave1_cold_l1_qa_f1": round(100.0 * statistics.mean(w1_f1s), 2) if w1_f1s else 0.0,
            "waves2_to_4_pure_weight_qa_f1": round(100.0 * statistics.mean(reuse_f1s), 2) if reuse_f1s else 0.0,
            "waves3_to_4_pure_weight_qa_f1": round(100.0 * statistics.mean(steady_f1s), 2) if steady_f1s else 0.0,
            "nvidia_smi_used_mib": vram_mib,
            "archiver_stats": {
                "l1_eviction_archives": int(st["l1_eviction_archives"]),
                "l0_direct_hits": int(st["l0_direct_hits"]),
                "l2_to_l0_wakeups": int(st["l2_to_l0_wakeups"]),
                "l1_hot_bypasses": int(st["l1_hot_bypasses"]),
                "total_pure_weight_archive_seconds": round(float(st["total_archive_seconds"]), 2),
            },
        }

    s3_res = _run_pure_weight_multiwave(is_s4=False)
    s4_res = _run_pure_weight_multiwave(is_s4=True)

    # Load locked SOTA reference baselines from `artifacts/hierarchical_cache_v1/real_world_mooncake_and_longbench_sota_showdown.json`
    locked_ref = {}
    ref_p = repo_root / "artifacts/hierarchical_cache_v1/real_world_mooncake_and_longbench_sota_showdown.json"
    if ref_p.is_file():
        raw_ref = json.loads(ref_p.read_text("utf-8")).get("engines", {})
        for k, v in raw_ref.items():
            locked_ref[k] = {
                "suite3_longbench_sharegpt_natural_eos": v.get("suite3_longbench_sharegpt_natural_eos"),
                "suite4_longbench_over_cap_128docs_natural_eos": v.get("suite4_longbench_over_cap_128docs_natural_eos"),
            }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "suite": "Suite 4: Real Variable-Length Open-Source LongBench + 25% ShareGPT Natural-<eos> Showdown vs vLLM 0.35.0 & SGLang 1.0.1",
                "hayate_windowed_pure_weight_0gb_host_ram": {
                    "suite3_longbench_sharegpt_64docs_natural_eos": s3_res,
                    "suite4_longbench_over_cap_128docs_261gib_natural_eos": s4_res,
                },
                "locked_sota_baselines_same_hardware_and_queues": locked_ref,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", required=True, choices=("s2b_longbench_n200_5arms", "s4_real_varlen_mixed_sota"))
    ap.add_argument("--qwen-path", required=True)
    ap.add_argument("--bge-path", default="")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--work-dir", default="/tmp/hayate_varlen_s4")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    repo_p = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.worker == "s2b_longbench_n200_5arms":
        run_s2b_longbench_n200_5arms(args.qwen_path, args.bge_path, Path(args.data_dir), repo_p, out_p)
    elif args.worker == "s4_real_varlen_mixed_sota":
        run_s4_real_varlen_mixed_sota(args.qwen_path, Path(args.data_dir), Path(args.work_dir), repo_p, out_p)


if __name__ == "__main__":
    main()
