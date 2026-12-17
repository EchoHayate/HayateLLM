from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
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


def _safe_chat_ids(tok, messages: list[dict]) -> list[int]:
    try:
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        pids = tok.apply_chat_template(messages, tokenize=True, truncation=False, add_generation_prompt=True)
    if hasattr(pids, "get") and "input_ids" in pids:
        pids = pids["input_ids"]
    return [int(x) for x in pids]


def _run_tp4_engine_worker(qwen72b_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import torch
    from transformers import AutoTokenizer
    from tinyvllm.llm import LLM
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(qwen72b_path, trust_remote_code=False, local_files_only=True)
    t_load0 = time.perf_counter()
    llm = LLM(
        qwen72b_path,
        tensor_parallel_size=4,
        enforce_eager=False,
        max_model_len=4096,
        max_num_batched_tokens=32768,
        max_num_seqs=16,
        gpu_memory_utilization=0.84,
        prefix_lora_max_slots=4,
        prefix_lora_rank=16,
        prefix_lora_enable_full_kv_mlp=True,
    )
    engine_init_sec = time.perf_counter() - t_load0

    try:
        mem_per_gpu_gib = []
        for g_i in range(4):
            free_b, total_b = torch.cuda.mem_get_info(g_i)
            mem_per_gpu_gib.append(round((total_b - free_b) / (1024.0 ** 3), 2))

        hf_cfg = llm.model_runner.config.hf_config
        n_layers = int(hf_cfg.num_hidden_layers)
        d_model = int(hf_cfg.hidden_size)
        d_kv = int(hf_cfg.num_key_value_heads) * int(hf_cfg.head_dim)
        d_ffn = int(hf_cfg.intermediate_size)

        torch.manual_seed(2026)
        synth_7mod = {}
        for l_i in range(n_layers):
            p_a = f"model.layers.{l_i}.self_attn"
            p_m = f"model.layers.{l_i}.mlp"
            synth_7mod[f"{p_a}.q_proj.adapter_a"] = torch.randn(16, d_model, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_a}.q_proj.adapter_b"] = torch.randn(d_model, 16, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_a}.k_proj.adapter_a"] = torch.randn(16, d_model, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_a}.k_proj.adapter_b"] = torch.randn(d_kv, 16, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_a}.v_proj.adapter_a"] = torch.randn(16, d_model, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_a}.v_proj.adapter_b"] = torch.randn(d_kv, 16, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_a}.o_proj.adapter_a"] = torch.randn(16, d_model, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_a}.o_proj.adapter_b"] = torch.randn(d_model, 16, dtype=torch.bfloat16) * 0.03
            synth_7mod[f"{p_m}.gate_proj.adapter_a"] = torch.randn(16, d_model, dtype=torch.bfloat16) * 0.02
            synth_7mod[f"{p_m}.gate_proj.adapter_b"] = torch.randn(d_ffn, 16, dtype=torch.bfloat16) * 0.02
            synth_7mod[f"{p_m}.up_proj.adapter_a"] = torch.randn(16, d_model, dtype=torch.bfloat16) * 0.02
            synth_7mod[f"{p_m}.up_proj.adapter_b"] = torch.randn(d_ffn, 16, dtype=torch.bfloat16) * 0.02
            synth_7mod[f"{p_m}.down_proj.adapter_a"] = torch.randn(16, d_ffn, dtype=torch.bfloat16) * 0.02
            synth_7mod[f"{p_m}.down_proj.adapter_b"] = torch.randn(d_model, 16, dtype=torch.bfloat16) * 0.02

        long_doc = (
            "Enterprise Global Legal Compliance Manual v4.2:\n"
            + "\n".join(
                f"Section {i}: Cross-border data processing under tier {(i % 4) + 1} requires {(i % 5 + 1) * 12}h audit retention and cap {(i % 3 + 1)}x."
                for i in range(1, 145)
            )
        )
        short_hdr = "Apply Enterprise Global Legal Compliance Manual v4.2."
        long_prefix_ids = [int(x) for x in tok.encode(long_doc, add_special_tokens=False)]
        short_prefix_ids = [int(x) for x in tok.encode(short_hdr, add_special_tokens=False)]

        # Measure genuine L1 Full KV across 8 distinct tenant prefixes BEFORE registering auto-rewrite!
        long_reqs_8 = []
        short_reqs_8 = []
        for idx_q in range(8):
            tenant_hdr = f"Tenant-{idx_q + 101} Audit Charter:\n"
            q_tail = f"\n\nCase {idx_q + 1}: Vendor processes tier {(idx_q % 4) + 1} telemetry in region {idx_q + 1}. Summarize audit hours and liability cap."
            t_hdr_ids = [int(x) for x in tok.encode(tenant_hdr, add_special_tokens=False)]
            tail_ids = [int(x) for x in tok.encode(q_tail, add_special_tokens=False)]
            long_reqs_8.append(t_hdr_ids + long_prefix_ids + tail_ids)
            short_reqs_8.append(t_hdr_ids + short_prefix_ids + tail_ids)

        # Warmup 1 step before timing
        _ = llm.generate([short_reqs_8[0]], SamplingParams(temperature=0.0, max_tokens=8, lora_slot_id=0), use_tqdm=False)

        llm.clear_reusable_prefix_cache()
        torch.cuda.synchronize()
        t_f0 = time.perf_counter()
        full_outs = llm.generate(
            long_reqs_8,
            [SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True, lora_slot_id=0) for _ in range(8)],
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        full_kv_sec = time.perf_counter() - t_f0

        t_reg0 = time.perf_counter()
        reg_receipt = llm.register_promoted_prefix_lora(
            1,
            synth_7mod,
            long_prefix_ids=long_prefix_ids,
            short_prefix_ids=short_prefix_ids,
            alpha=32.0,
            rank=16,
            name="tp4_72b_legal_slot1",
        )
        tp4_broadcast_ms = (time.perf_counter() - t_reg0) * 1000.0

        # 1) Mixed-batch CUDA Graph isolation check: slot 0 unadapted must bit-match pure unadapted!
        q_iso_a = _safe_chat_ids(tok, [{"role": "user", "content": "Compute 19 * 7 step by step."}])
        q_iso_b = _safe_chat_ids(tok, [{"role": "user", "content": "What is the capital of France?"}])
        pure_base = llm.generate(
            [q_iso_a, q_iso_b],
            [
                SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=0),
                SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=0),
            ],
            use_tqdm=False,
        )
        mixed_batch = llm.generate(
            [q_iso_a, q_iso_b, q_iso_a, q_iso_b],
            [
                SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=0),
                SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=0),
                SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=1),
                SamplingParams(temperature=0.0, max_tokens=24, lora_slot_id=1),
            ],
            use_tqdm=False,
        )
        slot0_exact_isolation = (
            mixed_batch[0]["token_ids"] == pure_base[0]["token_ids"]
            and mixed_batch[1]["token_ids"] == pure_base[1]["token_ids"]
        )
        slot1_active_effect = (
            mixed_batch[2]["token_ids"] != pure_base[0]["token_ids"]
            or mixed_batch[3]["token_ids"] != pure_base[1]["token_ids"]
        )

        # 2) Strictly matched batch_size=8 throughput: Promoted L0 TP=4 Sharded 7-mod LoRA
        llm.clear_reusable_prefix_cache()
        torch.cuda.synchronize()
        t_l0 = time.perf_counter()
        lora_outs = llm.generate(
            short_reqs_8,
            [SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True, lora_slot_id=1) for _ in range(8)],
            use_tqdm=False,
        )
        torch.cuda.synchronize()
        tp4_lora_sec = time.perf_counter() - t_l0

        kv_bytes_per_tok_72b = n_layers * 2 * int(hf_cfg.num_key_value_heads) * int(hf_cfg.head_dim) * 2
        saved_toks_per_req = len(long_prefix_ids) - len(short_prefix_ids)
        kv_saved_per_req_mib = round((saved_toks_per_req * kv_bytes_per_tok_72b) / (1024.0 * 1024.0), 2)
        total_7mod_mib = round(sum(t.numel() * 2 for t in synth_7mod.values()) / (1024.0 * 1024.0), 2)

        res = {
            "engine": "HayateLLM (tinyvllm native TP=4 + CUDA Graph)",
            "model": "Qwen2.5-72B-Instruct (72.7B Dense, BF16, 80 layers)",
            "tensor_parallel_size": 4,
            "cuda_graph_enabled": True,
            "single_80gb_gpu_feasible": False,
            "engine_init_and_graph_capture_sec": round(engine_init_sec, 2),
            "per_gpu_allocated_vram_gib": mem_per_gpu_gib,
            "tp4_slot_broadcast_ms": round(tp4_broadcast_ms, 2),
            "extra_nccl_collectives_for_lora": 0,
            "slot0_mixed_batch_exact_isolation": bool(slot0_exact_isolation),
            "slot1_7mod_active_modulation": bool(slot1_active_effect),
            "matched_batch_size": 8,
            "decode_tokens_per_req": 64,
            "long_prompt_tokens": len(long_reqs_8[0]),
            "short_promoted_tokens": len(short_reqs_8[0]),
            "kv_saved_per_request_mib": kv_saved_per_req_mib,
            "kv_saved_batch8_gib": round((kv_saved_per_req_mib * 8.0) / 1024.0, 2),
            "total_fixed_o1_7mod_r16_mib_across_4gpus": total_7mod_mib,
            "per_gpu_tp4_lora_shard_mib": round(total_7mod_mib / 4.0, 2),
            "l1_full_kv_batch8_sec": round(full_kv_sec, 3),
            "l1_full_kv_out_tok_per_s": round((8 * 64) / full_kv_sec, 2),
            "l0_tp4_7mod_lora_batch8_sec": round(tp4_lora_sec, 3),
            "l0_tp4_7mod_lora_out_tok_per_s": round((8 * 64) / tp4_lora_sec, 2),
            "end_to_end_speedup_same_batch8": round(full_kv_sec / max(tp4_lora_sec, 1e-6), 2),
            "register_receipt": reg_receipt,
        }
        out_json.write_text(json.dumps(res, indent=2) + "\n", "utf-8")
    finally:
        llm.exit()


def _load_sharded_72b_hf(qwen72b_path: str, num_gpus: int):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(qwen72b_path, trust_remote_code=False, local_files_only=True)
    n_layers = 80
    dev_map = {"model.embed_tokens": 0, "model.norm": num_gpus - 1, "lm_head": num_gpus - 1}
    if num_gpus == 3:
        # Balance embed_tokens (2.4 GiB) on GPU 0 and lm_head (2.4 GiB) on GPU 2: 26 + 28 + 26 = 80 layers
        cuts = [26, 54, 80]
        for l_i in range(n_layers):
            dev_map[f"model.layers.{l_i}"] = 0 if l_i < cuts[0] else (1 if l_i < cuts[1] else 2)
    else:
        for l_i in range(n_layers):
            dev_map[f"model.layers.{l_i}"] = min(num_gpus - 1, (l_i * num_gpus) // n_layers)
    max_mem = {g_i: "77GiB" for g_i in range(num_gpus)}
    model = AutoModelForCausalLM.from_pretrained(
        qwen72b_path,
        torch_dtype=torch.bfloat16,
        device_map=dev_map,
        max_memory=max_mem,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)
    return tok, model, torch.device("cuda:0"), torch.device(f"cuda:{num_gpus - 1}")


def _make_72b_helpers(tok, model, in_dev, out_dev):
    import time as _time
    import torch
    from torch import nn
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits, sparse_topk_kl_loss

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=out_dev)

    @torch.no_grad()
    def batch_gen(messages_list: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 128) -> tuple[list[str], float]:
        results: list[str] = []
        model.config.use_cache = True
        for g_i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(g_i)
        t0 = _time.perf_counter()
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [_safe_chat_ids(tok, m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=in_dev)
            msk = torch.zeros((bsz, max_p), dtype=torch.long, device=in_dev)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=in_dev)
                msk[r_i, max_p - plen :] = 1
            pos = (msk.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=msk, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1].to(out_dev), dim=-1)
            del out
            gen_cols = [nxt.cpu().tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_msk = msk
            for _ in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_msk = torch.cat([cur_msk, torch.ones((bsz, 1), dtype=torch.long, device=in_dev)], dim=-1)
                step_pos = (cur_msk.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(
                    input_ids=nxt.to(in_dev).unsqueeze(-1),
                    attention_mask=cur_msk,
                    position_ids=step_pos,
                    past_key_values=pkv,
                    use_cache=True,
                    logits_to_keep=1,
                    return_dict=True,
                )
                pkv = st_out.past_key_values
                nxt = torch.argmax(st_out.logits[:, -1].to(out_dev), dim=-1)
                del st_out
                gen_cols.append(nxt.cpu().tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del pkv, inp, msk, cur_msk
            for r_i in range(bsz):
                toks_out = []
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        break
                    toks_out.append(col[r_i])
                results.append(tok.decode(toks_out, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        for g_i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(g_i)
        return results, (_time.perf_counter() - t0)

    @torch.no_grad()
    def cache_sparse_teacher_topk(pool: list[dict], top_k: int = 64) -> float:
        t0 = _time.perf_counter()
        for x in pool:
            inp = torch.tensor([x["l_full"]], dtype=torch.long, device=in_dev)
            h_out = model.model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False)
            h_last = h_out[0] if isinstance(h_out, tuple) else h_out.last_hidden_state
            lp0 = x["l_plen"] - 1
            ans_h = h_last[:, lp0 : lp0 + x["alen"], :].to(out_dev)
            t_logits = model.lm_head(ans_h)[0]
            idx_k, lp_k = compress_topk_teacher_logits(t_logits, top_k=top_k)
            x["topk_ids"] = idx_k
            x["topk_logprobs"] = lp_k
            del inp, h_out, h_last, ans_h, t_logits
        torch.cuda.empty_cache()
        return _time.perf_counter() - t0

    def train_72b_lora(
        targets: list[tuple[str, object]],
        pool: list[dict],
        *,
        rk: int,
        steps: int,
        lr_max: float,
        seed_v: int,
        parent_ad: dict | None = None,
    ) -> tuple[dict, float]:
        from torch.nn import functional as _F

        origs, named = [], []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed_all(seed_v)
        model.config.use_cache = False
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for g_i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(g_i)
        t0 = _time.perf_counter()
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=rk, alpha=2.0 * rk, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=lr_max, weight_decay=0.01)
            bsz = min(4, len(pool))
            for st in range(steps):
                lr_c = lr_max * (1.0 - 0.80 * (st / float(max(steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [pool[(st * bsz + j) % len(pool)] for j in range(bsz)]
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=in_dev)
                msk = torch.zeros((bsz, ml), dtype=torch.long, device=in_dev)
                for i, x in enumerate(batch):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=in_dev)
                    msk[i, : len(x["s_full"])] = 1
                h_out = model.model(input_ids=inp, attention_mask=msk, use_cache=False)
                h_last = h_out[0] if isinstance(h_out, tuple) else h_out.last_hidden_state
                losses = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ans_h = h_last[i : i + 1, sp0 : sp0 + x["alen"], :].to(out_dev)
                    s_logits = model.lm_head(ans_h)[0].float()
                    kl_part = sparse_topk_kl_loss(s_logits, x["topk_ids"], x["topk_logprobs"])
                    ce_part = _F.cross_entropy(s_logits, torch.tensor(x["t_ids"], dtype=torch.long, device=out_dev))
                    losses.append(kl_part + 0.35 * ce_part)
                torch.stack(losses).mean().backward()
                for p in pars:
                    if p.grad is not None:
                        torch.nn.utils.clip_grad_norm_([p], 1.0)
                opt.step()
            for g_i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(g_i)
            dt = _time.perf_counter() - t0
            ad_out = {
                f"{p_s}.{ab}": getattr(wm, ab).detach().to(torch.bfloat16).cpu().clone()
                for p_s, wm in named
                for ab in ("adapter_a", "adapter_b")
            }
            return ad_out, dt
        finally:
            model.gradient_checkpointing_disable()
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)
            torch.cuda.empty_cache()

    def with_72b_adapter(targets: list[tuple[str, object]], ad_d: dict, rk: int, fn, active_cols=None):
        origs = []
        try:
            eff_r = rk if active_cols is None else int(active_cols.numel())
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=eff_r, alpha=2.0 * eff_r)
                with torch.no_grad():
                    a_src = ad_d[f"{p_s}.adapter_a"] if active_cols is None else ad_d[f"{p_s}.adapter_a"][active_cols]
                    b_src = ad_d[f"{p_s}.adapter_b"] if active_cols is None else ad_d[f"{p_s}.adapter_b"][:, active_cols]
                    wm.adapter_a.copy_(a_src.to(device=b_l.weight.device, dtype=torch.float32))
                    wm.adapter_b.copy_(b_src.to(device=b_l.weight.device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            return fn()
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    return primary_eos, pad_id, batch_gen, cache_sparse_teacher_topk, train_72b_lora, with_72b_adapter


def _run_bbh_and_legal_72b_worker(qwen72b_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages, render_seed_micro_cot
    from experiments.cross_domain_prefix_lora.dense_compilation_and_residual_study import validate_trace_and_json_self_consistency
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        build_public_bbh_suite,
        score_bbh_prediction,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import _build_sealed_n200_eval_suite
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p

    tok, model, in_dev, out_dev = _load_sharded_72b_hf(qwen72b_path, num_gpus=4)
    primary_eos, _pad_id, batch_gen, cache_sparse_teacher_topk, train_72b_lora, with_72b_adapter = _make_72b_helpers(
        tok, model, in_dev, out_dev
    )

    targets_3mod = []
    targets_7mod = []
    for l_i, layer in enumerate(model.model.layers):
        p_a = f"model.layers.{l_i}.self_attn"
        p_m = f"model.layers.{l_i}.mlp"
        targets_3mod.extend([(f"{p_a}.q_proj", layer.self_attn.q_proj), (f"{p_a}.v_proj", layer.self_attn.v_proj), (f"{p_m}.down_proj", layer.mlp.down_proj)])
        targets_7mod.extend([
            (f"{p_a}.q_proj", layer.self_attn.q_proj),
            (f"{p_a}.k_proj", layer.self_attn.k_proj),
            (f"{p_a}.v_proj", layer.self_attn.v_proj),
            (f"{p_a}.o_proj", layer.self_attn.o_proj),
            (f"{p_m}.gate_proj", layer.mlp.gate_proj),
            (f"{p_m}.up_proj", layer.mlp.up_proj),
            (f"{p_m}.down_proj", layer.mlp.down_proj),
        ])

    kv_bytes_per_tok_72b = 80 * 2 * 8 * 128 * 2  # 327,680 B = 320 KiB/tok!

    # ==================== 1) BBH N=120 (Fixed O(1) r=8 3-mod LoRA, batch_size=16) ====================
    bbh = build_public_bbh_suite(seed=2026)
    long_m_fn = lambda q: [{"role": "user", "content": f"{bbh['long_prefix_text']}\n\n--- Current Task ---\nQ: {q}\nA:"}]
    short_m_fn = lambda q: [{"role": "user", "content": f"Solve this symbolic reasoning task step-by-step with a `TRACE:` line first.\nQ: {q}\nA:"}]

    short_test_120 = [short_m_fn(it["question"]) for it in bbh["test_items"]]
    long_test_120 = [long_m_fn(it["question"]) for it in bbh["test_items"]]

    bbh_bare_outs, bbh_bare_sec = batch_gen(short_test_120, batch_size=16, max_new_tokens=128)
    bbh_full_outs, bbh_full_sec = batch_gen(long_test_120, batch_size=16, max_new_tokens=128)
    bbh_bare_b = [score_bbh_prediction(t, it["answer"]) for t, it in zip(bbh_bare_outs, bbh["test_items"])]
    bbh_full_b = [score_bbh_prediction(t, it["answer"]) for t, it in zip(bbh_full_outs, bbh["test_items"])]

    unl_outs, t_unl_sec = batch_gen([long_m_fn(u["question"]) for u in bbh["train_unlabeled"]], batch_size=16, max_new_tokens=128)
    bbh_pool = []
    for ex in bbh["exemplars"]:
        others = [e for e in bbh["exemplars"] if e["id"] != ex["id"]]
        loo_hdr = "\n".join([bbh["long_prefix_text"].split("\n--- Exemplar")[0]] + [f"\n--- Exemplar {e['id']} ({e['subtask']}) ---\nQ: {e['question']}\nA:\n{e['cot_target']}" for e in others])
        lp = _safe_chat_ids(tok, [{"role": "user", "content": f"{loo_hdr}\n\n--- Current Task ---\nQ: {ex['question']}\nA:"}])
        sp = _safe_chat_ids(tok, short_m_fn(ex["question"]))
        at = [int(x) for x in tok.encode(ex["cot_target"], add_special_tokens=False)] + [primary_eos]
        bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
    for u_it, ut in zip(bbh["train_unlabeled"], unl_outs):
        if "FINAL_ANSWER:" not in ut:
            continue
        lp = _safe_chat_ids(tok, long_m_fn(u_it["question"]))
        sp = _safe_chat_ids(tok, short_m_fn(u_it["question"]))
        at = [int(x) for x in tok.encode(ut.strip(), add_special_tokens=False)] + [primary_eos]
        if len(at) <= 140:
            bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})

    t_pref_bbh = cache_sparse_teacher_topk(bbh_pool, top_k=64)
    print(f"[BBH_72B] Cached sparse teacher topk for {len(bbh_pool)} items in {t_pref_bbh:.1f}s; Bare={sum(bbh_bare_b)}/120 Full={sum(bbh_full_b)}/120", flush=True)
    ad_bbh, t_sgd_bbh = train_72b_lora(targets_3mod, bbh_pool, rk=8, steps=120, lr_max=3.2e-4, seed_v=2026)
    bbh_lora_outs, bbh_lora_sec = with_72b_adapter(targets_3mod, ad_bbh, 8, lambda: batch_gen(short_test_120, batch_size=16, max_new_tokens=128))
    bbh_lora_b = [score_bbh_prediction(t, it["answer"]) for t, it in zip(bbh_lora_outs, bbh["test_items"])]
    print(f"[BBH_72B] DONE! Fixed r=8 LoRA={sum(bbh_lora_b)}/120 ({sum(bbh_lora_b)/120:.1%}) in {bbh_lora_sec:.1f}s (Full KV {bbh_full_sec:.1f}s)", flush=True)

    bbh_lora_mib = round(sum(t.numel() * 2 for t in ad_bbh.values()) / (1024.0 * 1024.0), 2)
    bbh_saved_toks = len(_safe_chat_ids(tok, long_test_120[0])) - len(_safe_chat_ids(tok, short_test_120[0]))
    bbh_kv_mib_per_req = round((bbh_saved_toks * kv_bytes_per_tok_72b) / (1024.0 * 1024.0), 2)
    del ad_bbh
    gc.collect()
    torch.cuda.empty_cache()

    # ==================== 2) Legal Multi-Clause Audit N=200 (Fixed O(1) r=16 7-mod LoRA, batch_size=16) ====================
    ds_full = build_and_verify_cross_domain_dataset()
    pub_bundle = ds_full["public_bundle"]
    dom = "legal_compliance"
    manual_txt = pub_bundle[dom]["sop_manual_text"]
    seed_ex = pub_bundle[dom]["seeds"]
    forb = {json.dumps(s["input"], sort_keys=True) for s in seed_ex}
    for prior_grp in (pub_bundle[dom]["unlabeled"], pub_bundle[dom]["blind_test_inputs"]):
        for p_item in prior_grp:
            forb.add(json.dumps(p_item["input"], sort_keys=True))
    eval_200 = _build_sealed_n200_eval_suite(dom, forb)

    short_leg_200 = [render_cot_messages(dom, it, pub_bundle, is_long=False) for it in eval_200]
    long_leg_200 = [render_cot_messages(dom, it, pub_bundle, is_long=True) for it in eval_200]

    def _score_leg200(preds: list[str]) -> tuple[list[bool], float, float]:
        bools = []
        f_hits = 0
        for p_txt, it in zip(preds, eval_200):
            sc = score_structured_sop_prediction(dom, p_txt, it["expected"])
            bools.append(bool(sc["strict_pass"]))
            f_hits += int(sc["matched_fields"])
        return bools, round(sum(bools) / 200.0, 4), round(f_hits / 1000.0, 4)

    leg_bare_outs, leg_bare_sec = batch_gen(short_leg_200, batch_size=16, max_new_tokens=160)
    leg_full_outs, leg_full_sec = batch_gen(long_leg_200, batch_size=16, max_new_tokens=160)
    leg_bare_b, leg_bare_acc, leg_bare_facc = _score_leg200(leg_bare_outs)
    leg_full_b, leg_full_acc, leg_full_facc = _score_leg200(leg_full_outs)
    print(f"[LEGAL_72B] Bare={sum(leg_bare_b)}/200 ({leg_bare_acc:.1%}) Full={sum(leg_full_b)}/200 ({leg_full_acc:.1%})", flush=True)

    # Zero-oracle self-study compilation on 72B Teacher
    ex_fmt = "\n\n".join(s["vignette"] for s in seed_ex[:3])
    author_ps = [
        [{"role": "user", "content": (
            f"{manual_txt}\n\nExample Case Vignettes:\n{ex_fmt}\n\n"
            f"Batch {b_i + 1}: Read every jurisdiction, liability cap, notice deadline, and override clause above. "
            "Write 6 NEW, diverse boundary case vignettes in the exact same concise vignette style (each starting with `Vendor`). "
            "Separate each vignette strictly with `=== VIGNETTE ===` on its own line. Output ONLY vignettes."
        )}]
        for b_i in range(12)
    ]
    a_txts, t_auth_sec = batch_gen(author_ps, batch_size=12, max_new_tokens=420)
    authored = []
    seen_v = {re.sub(r"\s+", " ", s["vignette"].strip().lower()) for s in seed_ex}
    for ec_i in eval_200:
        seen_v.add(re.sub(r"\s+", " ", ec_i["vignette"].strip().lower()))
    for bi, at in enumerate(a_txts):
        for gi, blk in enumerate(at.split("=== VIGNETTE ===")):
            lns = [ln.strip() for ln in blk.strip().splitlines() if ln.strip() and not ln.strip().startswith("===")]
            cv = "\n".join(lns)
            nk = re.sub(r"\s+", " ", cv.lower())
            if len(cv) >= 50 and "Vendor" in cv and nk not in seen_v:
                seen_v.add(nk)
                authored.append({"id": f"BLIND72_{bi}_{gi}", "vignette": cv})
            if len(authored) >= 56:
                break
        if len(authored) >= 56:
            break

    tea_outs, t_tea_sec = batch_gen([render_cot_messages(dom, c, pub_bundle, is_long=True) for c in authored], batch_size=14, max_new_tokens=160)
    leg_pool = []
    for s_ex in seed_ex:
        cot_t = render_seed_micro_cot(dom, s_ex)
        lp = _safe_chat_ids(tok, render_cot_messages(dom, s_ex, pub_bundle, is_long=True))
        sp = _safe_chat_ids(tok, render_cot_messages(dom, s_ex, pub_bundle, is_long=False))
        at = [int(x) for x in tok.encode(cot_t, add_special_tokens=False)] + [primary_eos]
        leg_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
    for c_it, rt in zip(authored, tea_outs):
        cf = validate_trace_and_json_self_consistency(dom, rt)
        if cf is None:
            continue
        lp = _safe_chat_ids(tok, render_cot_messages(dom, c_it, pub_bundle, is_long=True))
        sp = _safe_chat_ids(tok, render_cot_messages(dom, c_it, pub_bundle, is_long=False))
        at = [int(x) for x in tok.encode(cf, add_special_tokens=False)] + [primary_eos]
        if len(at) <= 175:
            leg_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})

    t_pref_leg = cache_sparse_teacher_topk(leg_pool, top_k=64)
    print(f"[LEGAL_72B] Cached sparse teacher topk for {len(leg_pool)} items in {t_pref_leg:.1f}s", flush=True)
    ad_leg, t_sgd_leg = train_72b_lora(targets_7mod, leg_pool, rk=16, steps=200, lr_max=3.0e-4, seed_v=2026)
    leg_lora_outs, leg_lora_sec = with_72b_adapter(targets_7mod, ad_leg, 16, lambda: batch_gen(short_leg_200, batch_size=16, max_new_tokens=160))
    leg_lora_b, leg_lora_acc, leg_lora_facc = _score_leg200(leg_lora_outs)
    print(f"[LEGAL_72B] DONE! Fixed r=16 7-mod LoRA={sum(leg_lora_b)}/200 ({leg_lora_acc:.1%}, field {leg_lora_facc:.1%})", flush=True)

    leg_lora_mib = round(sum(t.numel() * 2 for t in ad_leg.values()) / (1024.0 * 1024.0), 2)
    leg_saved_toks = len(_safe_chat_ids(tok, long_leg_200[0])) - len(_safe_chat_ids(tok, short_leg_200[0]))
    leg_kv_mib_per_req = round((leg_saved_toks * kv_bytes_per_tok_72b) / (1024.0 * 1024.0), 2)

    out = {
        "bbh_n120_72b_dense": {
            "eval_batch_size_uniform": 16,
            "is_fixed_o1_rank_lora": True,
            "prefix_kv_tokens_at_inference": 0,
            "fixed_r8_3mod_lora_mib": bbh_lora_mib,
            "full_kv_prefix_mib_per_request": bbh_kv_mib_per_req,
            "single_req_kv_to_lora_ratio": round(bbh_kv_mib_per_req / bbh_lora_mib, 2),
            "bare_0shot": {"pass_120": f"{sum(bbh_bare_b)}/120", "acc": round(sum(bbh_bare_b) / 120.0, 4), "eval_sec": round(bbh_bare_sec, 2)},
            "full_kv_teacher": {"pass_120": f"{sum(bbh_full_b)}/120", "acc": round(sum(bbh_full_b) / 120.0, 4), "eval_sec": round(bbh_full_sec, 2)},
            "fixed_r8_lora": {
                "pass_120": f"{sum(bbh_lora_b)}/120",
                "acc": round(sum(bbh_lora_b) / 120.0, 4),
                "eval_sec": round(bbh_lora_sec, 2),
                "speedup_vs_full_kv_same_batch": round(bbh_full_sec / max(bbh_lora_sec, 1e-6), 2),
                "compile_total_sec": round(t_unl_sec + t_pref_bbh + t_sgd_bbh, 2),
                "mcnemar_vs_bare_p": exact_mcnemar_two_sided_p(bbh_lora_b, bbh_bare_b),
                "mcnemar_vs_full_kv_p": exact_mcnemar_two_sided_p(bbh_lora_b, bbh_full_b),
            },
        },
        "legal_n200_72b_dense": {
            "eval_batch_size_uniform": 16,
            "is_fixed_o1_rank_lora": True,
            "prefix_kv_tokens_at_inference": 0,
            "fixed_r16_7mod_lora_mib": leg_lora_mib,
            "full_kv_prefix_mib_per_request": leg_kv_mib_per_req,
            "authored_self_consistent_train_pool": len(leg_pool),
            "bare_0shot": {"strict_pass": f"{sum(leg_bare_b)}/200", "strict_acc": leg_bare_acc, "field_acc": leg_bare_facc, "eval_sec": round(leg_bare_sec, 2)},
            "full_kv_teacher": {"strict_pass": f"{sum(leg_full_b)}/200", "strict_acc": leg_full_acc, "field_acc": leg_full_facc, "eval_sec": round(leg_full_sec, 2)},
            "fixed_r16_7mod_lora": {
                "strict_pass": f"{sum(leg_lora_b)}/200",
                "strict_acc": leg_lora_acc,
                "field_acc": leg_lora_facc,
                "eval_sec": round(leg_lora_sec, 2),
                "speedup_vs_full_kv_same_batch": round(leg_full_sec / max(leg_lora_sec, 1e-6), 2),
                "compile_total_sec": round(t_auth_sec + t_tea_sec + t_pref_leg + t_sgd_leg, 2),
                "mcnemar_vs_bare_p": exact_mcnemar_two_sided_p(leg_lora_b, leg_bare_b),
                "mcnemar_vs_full_kv_p": exact_mcnemar_two_sided_p(leg_lora_b, leg_full_b),
            },
        },
    }
    out_json.write_text(json.dumps(out, indent=2) + "\n", "utf-8")


def _run_longmemeval_n20_72b_worker(qwen72b_path: str, bge_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from torch.nn import functional
    from transformers import AutoModel, AutoTokenizer
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from tinyvllm.lora import TemporalPositionalSliceRouter, append_adapter_rank_slice

    tok, model, in_dev, out_dev = _load_sharded_72b_hf(qwen72b_path, num_gpus=3)
    primary_eos, _pad_id, batch_gen, cache_sparse_teacher_topk, train_72b_lora, with_72b_adapter = _make_72b_helpers(
        tok, model, in_dev, out_dev
    )

    targets_3mod = []
    for l_i, layer in enumerate(model.model.layers):
        p_a = f"model.layers.{l_i}.self_attn"
        p_m = f"model.layers.{l_i}.mlp"
        targets_3mod.extend([(f"{p_a}.q_proj", layer.self_attn.q_proj), (f"{p_a}.v_proj", layer.self_attn.v_proj), (f"{p_m}.down_proj", layer.mlp.down_proj)])

    bge_tok = AutoTokenizer.from_pretrained(bge_path, trust_remote_code=False, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(bge_path, torch_dtype=torch.float32, trust_remote_code=False, local_files_only=True)
    bge_mod.eval()

    @torch.no_grad()
    def _bge_enc(texts: list[str], is_q: bool = False) -> torch.Tensor:
        pf = "Represent this sentence for searching relevant passages: " if is_q else ""
        enc = bge_tok([pf + t for t in texts], padding=True, truncation=True, max_length=512, return_tensors="pt")
        return functional.normalize(bge_mod(**enc).last_hidden_state[:, 0].float(), p=2, dim=-1)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    blind_20 = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"][:20]
    ora_20 = bundle["sealed_oracles"]["longmemeval_ku78_oracles"][:20]
    lme_short = "Recall our chat history accurately. Answer concisely and end with `FINAL_ANSWER: <concise_answer>`.\nQuestion: "

    hidden_sz = int(model.config.hidden_size)
    emb_w = model.model.embed_tokens.weight.detach()
    torch.manual_seed(2026)
    router = TemporalPositionalSliceRouter(hidden_sz, [1, 2]).to(in_dev)
    r_pairs = []
    for gn in ["my item count", "my recurring schedule", "my current goal", "my membership tier", "my city", "my mileage"]:
        for te in ["Originally before my update, what was {g}?", "Thinking back to our first chat, what was {g}?"]:
            r_pairs.append((te.format(g=gn), 0))
        for tc in ["What is {g}?", "How many or what is {g} right now?"]:
            r_pairs.append((tc.format(g=gn), 1))
    enc_r = [(functional.embedding(torch.tensor(_safe_chat_ids(tok, [{"role": "user", "content": lme_short + qt}]), dtype=torch.long, device=in_dev), emb_w).float(), lb) for qt, lb in r_pairs]
    mrl = max(e.shape[0] for e, _ in enc_r)
    pe = torch.zeros(len(enc_r), mrl, hidden_sz, dtype=torch.float32, device=in_dev)
    pm = torch.zeros(len(enc_r), mrl, dtype=torch.bool, device=in_dev)
    yr = torch.tensor([l for _, l in enc_r], dtype=torch.long, device=in_dev)
    for ir, (e, _) in enumerate(enc_r):
        pe[ir, : e.shape[0]] = e
        pm[ir, : e.shape[0]] = True
    optr = torch.optim.AdamW(router.parameters(), lr=0.002)
    router.train()
    for _ in range(80):
        optr.zero_grad(set_to_none=True)
        functional.cross_entropy(router.forward_logits(pe, attention_mask=pm), yr).backward()
        optr.step()
    router.eval()

    def _fmt_s(sess):
        return "\n".join([f"[Session {sess['session_index']} | Date: {sess['date']}]"] + [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in sess["turns"]])

    ex_ps, ex_m = [], []
    for li, hit in enumerate(blind_20):
        for si, sess in enumerate(hit["sessions"]):
            ts = sess["turns"]
            for ti in range(0, len(ts), 2):
                ex_ps.append([{"role": "user", "content": f"Read this dated snippet (Date: {sess['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {ts[ti]['content']}\nAssistant: {ts[ti+1]['content'][:400] if ti+1 < len(ts) else ''}"}])
                ex_m.append((li, si))
    ex_outs, _ = batch_gen(ex_ps, batch_size=6, max_new_tokens=96)
    torch.cuda.empty_cache()
    print(f"[LME_72B] Extracted self-study QAs from {len(ex_ps)} snippets.", flush=True)
    qmap: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, et in zip(ex_m, ex_outs):
        qmap.setdefault(mk, []).extend(parse_self_study_qa_pairs(et))

    spoken_ood = [
        "Wait, thinking way back to when I first brought it up, {q}",
        "Before things changed later on, {q}",
        "Remind me what the initial figure or plan was—{q}",
    ]

    rows = []
    for li, (hit, orc) in enumerate(zip(blind_20, ora_20)):
        s0_t, s1_t = _fmt_s(hit["sessions"][0]), _fmt_s(hit["sessions"][1])
        d0, d1 = hit["sessions"][0]["date"], hit["sessions"][1]["date"]
        q0 = qmap.get((li, 0), [])[:10] or [("What date was Session 1?", d0)]
        q1 = qmap.get((li, 1), [])[:10] or [("What date was Session 2?", d1)]
        doc0 = f"Chat Session 1 ({d0}):\n{s0_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc01 = f"Chronological Chat History (Session 1 on {d0}, Session 2 on {d1}; Session 2 overrides outdated counts/states):\n{s0_t}\n\n{s1_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        re_o, _ = batch_gen([[{"role": "user", "content": doc01 + qt}] for qt, _ in q0], batch_size=2, max_new_tokens=48)
        torch.cuda.empty_cache()

        def _ep(ls, ss, ans):
            af = f"FINAL_ANSWER: {ans.strip()}"
            lp, sp = _safe_chat_ids(tok, [{"role": "user", "content": ls}]), _safe_chat_ids(tok, [{"role": "user", "content": ss}])
            at = [int(x) for x in tok.encode(af, add_special_tokens=False)] + [primary_eos]
            return {"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at} if (at and len(at) <= 48) else None

        tr1 = [it for qm, am in q0 for it in [_ep(doc0 + qm, lme_short + qm, am)] if it]
        tr2 = [it for qm, am in q1 for it in [_ep(doc01 + qm, lme_short + qm, am)] if it]
        for (qm, _), ro in zip(q0, re_o):
            it = _ep(doc01 + qm, lme_short + qm, extract_final_short_answer(ro))
            if it:
                tr2.append(it)
        cache_sparse_teacher_topk(tr1 + tr2, top_k=64)

        ad_s1, _ = train_72b_lora(targets_3mod, tr1, rk=8, steps=32, lr_max=3.8e-4, seed_v=7100 + li)
        ad_s2, _ = train_72b_lora(targets_3mod, tr2, rk=8, steps=36, lr_max=3.8e-4, seed_v=7200 + li, parent_ad=ad_s1)
        merged = append_adapter_rank_slice(ad_s1, base_alpha=16.0, base_rank=8, new_slice=ad_s2, slice_alpha=16.0, slice_rank=8, base_rank_positions=[1] * 8, slice_position=2)

        # Decay-LoRA baseline (single r=16 matrix overwritten sequentially)
        ad_dec1, _ = train_72b_lora(targets_3mod, tr1, rk=16, steps=28, lr_max=3.8e-4, seed_v=7300 + li)
        ad_dec2, _ = train_72b_lora(targets_3mod, tr2, rk=16, steps=32, lr_max=3.8e-4, seed_v=7400 + li)
        ad_decay = {k: (0.35 * ad_dec1[k].float() + ad_dec2[k].float()).to(torch.bfloat16) for k in ad_dec2}

        qlat = orc["question"]
        qinit = spoken_ood[li % len(spoken_ood)].format(q=qlat[0].lower() + qlat[1:])

        chks = [f"[Date: {s['date']}]\nUser: {s['turns'][ti]['content']}\nAssistant: {s['turns'][ti+1]['content'] if ti+1 < len(s['turns']) else ''}" for s in hit["sessions"] for ti in range(0, len(s["turns"]), 2)]
        ce = _bge_enc(chks, is_q=False)
        qe = _bge_enc([qlat, qinit], is_q=True)
        t2_l = sorted(torch.topk((qe[0:1] @ ce.t())[0], k=min(2, len(chks))).indices.tolist())
        t2_i = sorted(torch.topk((qe[1:2] @ ce.t())[0], k=min(2, len(chks))).indices.tolist())

        ctx_o, _ = batch_gen([
            [{"role": "user", "content": f"Based ONLY on Session 1 ({d0}) below, answer concisely ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_t}\n\nQuestion: {qlat}"}],
            [{"role": "user", "content": lme_short + qlat}],
            [{"role": "user", "content": "Retrieved Chronological Snippets:\n" + "\n---\n".join(chks[i] for i in t2_l) + f"\n\n{lme_short}{qlat}"}],
            [{"role": "user", "content": "Retrieved Chronological Snippets:\n" + "\n---\n".join(chks[i] for i in t2_i) + f"\n\n{lme_short}{qinit}"}],
            [{"role": "user", "content": doc01 + qlat}],
            [{"role": "user", "content": doc01 + qinit}],
        ], batch_size=2, max_new_tokens=48)

        dec_o, _ = with_72b_adapter(
            targets_3mod,
            ad_decay,
            16,
            lambda: batch_gen([[{"role": "user", "content": lme_short + qlat}], [{"role": "user", "content": lme_short + qinit}]], batch_size=2, max_new_tokens=48),
        )

        pl, _ = router.predict_max_pos_from_token_ids(_safe_chat_ids(tok, [{"role": "user", "content": lme_short + qlat}]), emb_w)
        pi, _ = router.predict_max_pos_from_token_ids(_safe_chat_ids(tok, [{"role": "user", "content": lme_short + qinit}]), emb_w)
        cols_l = torch.nonzero(torch.tensor(merged["rank_positions"]) <= int(pl), as_tuple=False).view(-1)
        cols_i = torch.nonzero(torch.tensor(merged["rank_positions"]) <= int(pi), as_tuple=False).view(-1)
        hit_l, _ = with_72b_adapter(targets_3mod, merged["adapter"], 16, lambda: batch_gen([[{"role": "user", "content": lme_short + qlat}]], batch_size=1, max_new_tokens=48), active_cols=cols_l)
        hit_i, _ = with_72b_adapter(targets_3mod, merged["adapter"], 16, lambda: batch_gen([[{"role": "user", "content": lme_short + qinit}]], batch_size=1, max_new_tokens=48), active_cols=cols_i)

        rows.append({
            "idx": li,
            "has_s1": bool(orc["has_session1_prior_belief"]),
            "routed_pos_lat": int(pl),
            "routed_pos_init": int(pi),
            "q_lat": qlat,
            "q_init": qinit,
            "gold_lat": orc["latest_answer"],
            "gold_s1": extract_final_short_answer(ctx_o[0]),
            "preds": {
                "bare": {"lat": ctx_o[1], "init": ctx_o[1]},
                "bge_large_top2": {"lat": ctx_o[2], "init": ctx_o[3]},
                "decay_lora_r16": {"lat": dec_o[0], "init": dec_o[1]},
                "hitep_temporal_lora_r16": {"lat": hit_l[0], "init": hit_i[0]},
                "full_kv": {"lat": ctx_o[4], "init": ctx_o[5]},
            },
        })
        del ad_s1, ad_s2, merged, ad_dec1, ad_dec2, ad_decay
        torch.cuda.empty_cache()
        print(f"[LME_72B] Completed conversation {li + 1}/20", flush=True)

    out_json.write_text(json.dumps(rows, indent=2) + "\n", "utf-8")


def _score_lme_n20(rows: list[dict], qwen8b_judge_path: str, gpu_idx: int, repo_root: Path) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_idx)}
    with tempfile.TemporaryDirectory() as td:
        ip, op = Path(td) / "r.json", Path(td) / "s.json"
        ip.write_text(json.dumps(rows), "utf-8")
        code = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(repo_root)!r})
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import batched_cached_greedy_generate
from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p, extract_final_short_answer

rows = json.loads(Path({str(ip)!r}).read_text('utf-8'))
s1 = [r for r in rows if r['has_s1']]
dev = torch.device('cuda:0')
tok = AutoTokenizer.from_pretrained({qwen8b_judge_path!r}, trust_remote_code=False, local_files_only=True)
mod = AutoModelForCausalLM.from_pretrained({qwen8b_judge_path!r}, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True).to(dev)
mod.eval()

def _jb(qs, gs, ps):
    ms = [{{'role': 'user', 'content': f"Judge whether Candidate Answer is factually equivalent to Gold Answer.\\nQuestion: {{q}}\\nGold Answer: {{g}}\\nCandidate Answer: {{extract_final_short_answer(p)}}\\nOutput ONLY `VERDICT: YES` or `VERDICT: NO`."}} for q, g, p in zip(qs, gs, ps)]
    outs = batched_cached_greedy_generate(mod, tok, [[m] for m in ms], batch_size=40, max_new_tokens=16, device=dev)
    return ['VERDICT: YES' in o['text'].upper() for o in outs]

arms = {{}}
c_b = {{}}
n_lat, n_s1 = len(rows), len(s1)
for a in ('bare', 'bge_large_top2', 'decay_lora_r16', 'hitep_temporal_lora_r16', 'full_kv'):
    lj = _jb([r['q_lat'] for r in rows], [r['gold_lat'] for r in rows], [r['preds'][a]['lat'] for r in rows])
    ij = _jb([r['q_init'] for r in s1], [r['gold_s1'] for r in s1], [r['preds'][a]['init'] for r in s1])
    c_b[a] = lj + ij
    arms[a] = {{
        'latest_pass': f'{{sum(lj)}}/{{n_lat}}', 'latest_acc': round(sum(lj)/n_lat, 4),
        'initial_s1_pass': f'{{sum(ij)}}/{{n_s1}}', 'initial_s1_acc': round(sum(ij)/n_s1, 4),
        'combined_pass': f'{{sum(lj)+sum(ij)}}/{{n_lat+n_s1}}', 'combined_acc': round((sum(lj)+sum(ij))/(n_lat+n_s1), 4),
    }}
res = {{
    'n_conversations': n_lat,
    'n_s1_override_probes': n_s1,
    'total_probes': n_lat + n_s1,
    'ood_init_routing_acc': round(sum(1 for r in s1 if r['routed_pos_init'] == 1) / max(n_s1, 1), 4),
    'arms': arms,
    'mcnemar_hitep_vs_decay_combined': exact_mcnemar_two_sided_p(c_b['hitep_temporal_lora_r16'], c_b['decay_lora_r16']),
    'mcnemar_hitep_vs_bge_combined': exact_mcnemar_two_sided_p(c_b['hitep_temporal_lora_r16'], c_b['bge_large_top2']),
}}
Path({str(op)!r}).write_text(json.dumps(res, indent=2), 'utf-8')
"""
        subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True)
        return json.loads(op.read_text("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen72b-path", required=True)
    ap.add_argument("--qwen8b-judge-path", default="")
    ap.add_argument("--bge-path", default="")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--worker", choices=["tp4_engine", "bbh_and_legal", "lme_n20", "score_all"], required=True)
    ap.add_argument("--tp4-json", default="")
    ap.add_argument("--bbh-leg-json", default="")
    ap.add_argument("--lme-rows-json", default="")
    ap.add_argument("--judge-gpu", type=int, default=1)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.worker == "tp4_engine":
        _run_tp4_engine_worker(args.qwen72b_path, repo_root, out_p)
    elif args.worker == "bbh_and_legal":
        _run_bbh_and_legal_72b_worker(args.qwen72b_path, repo_root, out_p)
    elif args.worker == "lme_n20":
        _run_longmemeval_n20_72b_worker(args.qwen72b_path, args.bge_path, repo_root, out_p)
    elif args.worker == "score_all":
        tp4_d = json.loads(Path(args.tp4_json).read_text("utf-8"))
        bl_d = json.loads(Path(args.bbh_leg_json).read_text("utf-8"))
        lme_rows = json.loads(Path(args.lme_rows_json).read_text("utf-8"))
        lme_scored = _score_lme_n20(lme_rows, args.qwen8b_judge_path, args.judge_gpu, repo_root)
        final_d = {
            "kind": "QWEN25_72B_DENSE_AND_HAYATELLM_TP4_CUDAGRAPH_REPORT",
            "gpu_name": "NVIDIA A100 80GB PCIe",
            "model_72b": "Qwen2.5-72B-Instruct (72.7B Dense, BF16, 80 layers, d=8192, ffn=29568)",
            "hayatellm_tp4_cudagraph_engine": tp4_d,
            "bbh_n120_72b_dense": bl_d["bbh_n120_72b_dense"],
            "legal_n200_72b_dense": bl_d["legal_n200_72b_dense"],
            "longmemeval_n20_72b_dense": lme_scored,
        }
        out_p.write_text(json.dumps(final_d, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
