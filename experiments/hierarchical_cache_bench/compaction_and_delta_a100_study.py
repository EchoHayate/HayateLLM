from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time


def _select_idle_a100s_first(count: int = 4) -> list[dict]:
    gpu_csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps_csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = {ln.split(",")[0].strip() for ln in apps_csv.splitlines() if ln.strip()}
    idle = []
    for ln in gpu_csv.splitlines():
        cols = [seg.strip() for seg in ln.split(",")]
        if len(cols) == 5 and "A100" in cols[2] and cols[1] not in busy and int(cols[3]) >= 65536 and int(cols[4]) <= 512:
            idle.append({"index": int(cols[0]), "name": cols[2], "free_mib": int(cols[3]), "used_mib": int(cols[4])})
    if len(idle) < count:
        raise RuntimeError(f"Need {count} idle A100 GPUs, found {len(idle)}")
    return idle[:count]


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _make_runtime(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from training_worker import _state, _tensor_digest

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))

    stop_set: set[int] = set()
    for src_eos in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src_eos, list):
            stop_set.update(int(x) for x in src_eos)
        elif isinstance(src_eos, int):
            stop_set.add(int(src_eos))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    def chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def batch_generate(messages_list: list[list[dict]], batch_size: int = 20, max_new_tokens: int = 48) -> list[str]:
        results: list[str] = []
        model.config.use_cache = True
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [chat_ids(m) for m in chunk]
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
            nxt = torch.argmax(out.logits[:, -1], dim=-1)
            del out
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_mask = mask
            for _st in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(input_ids=nxt.unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos, past_key_values=pkv, use_cache=True, return_dict=True)
                pkv = st_out.past_key_values
                nxt = torch.argmax(st_out.logits[:, -1], dim=-1)
                del st_out
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)
            del pkv, inp, mask, cur_mask
            for r_i in range(bsz):
                toks_out = []
                for col in gen_cols:
                    if col[r_i] in stop_set:
                        break
                    toks_out.append(col[r_i])
                results.append(tok.decode(toks_out, skip_special_tokens=False, clean_up_tokenization_spaces=False))
        return results

    def verify_intact() -> None:
        if _tensor_digest(_state(model)) != init_sha:
            raise RuntimeError("Base model weights drifted!")

    return device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact


def _run_compaction_48fact_worker(model_path: str, repo_root: Path) -> dict:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import _collect_qkv_and_mlp_targets
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from experiments.hierarchical_cache_bench.temporal_overwrite_and_elastic_rank_study import (
        build_4session_scaling_corpus,
    )
    from experiments.hierarchical_cache_bench.true_cache_workloads import score_episodic_answer
    from tinyvllm.lora import append_adapter_rank_slice, compact_oldest_slices_qr_svd

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    sessions_4 = build_4session_scaling_corpus()
    targets = _collect_qkv_and_mlp_targets(model)
    short_hdr = "Answer from cached multi-session SRE runbook memory on one line ending with `FINAL_ANSWER: <exact_value>`:\n"

    session_trajs: list[list[dict]] = []
    for s_obj in sessions_4:
        long_hdr = s_obj["document"] + "\n"
        t_list = []
        for qa in s_obj["qas"]:
            q_s, a_s = qa["study_paraphrase"], qa["answer"]
            ans_f = f"FINAL_ANSWER: {a_s}"
            lp = chat_ids([{"role": "user", "content": long_hdr + q_s}])
            sp = chat_ids([{"role": "user", "content": short_hdr + q_s}])
            at = [int(x) for x in tok.encode(ans_f, add_special_tokens=False)] + [primary_eos]
            t_list.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
        with torch.no_grad():
            for x in t_list:
                inp = torch.tensor([x["l_full"]], dtype=torch.long, device=device)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                x["t_logits"] = out.logits[0, x["l_plen"] - 1 : x["l_plen"] - 1 + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                del out, inp
        session_trajs.append(t_list)

    accum_ad = None
    accum_rank = 0
    accum_pos: list[int] = []
    model.config.use_cache = False
    for s_idx in range(4):
        cur_p = session_trajs[s_idx]
        rep_p = [it for prev in session_trajs[:s_idx] for it in prev]
        origs, named = [], []
        torch.manual_seed(3100 + s_idx)
        torch.cuda.manual_seed(3100 + s_idx)
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = accum_ad[f"{p_s}.adapter_a"] if accum_ad is not None else None
                pb = accum_ad[f"{p_s}.adapter_b"] if accum_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=8, alpha=16.0, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=5e-4, weight_decay=0.01)
            for st in range(72):
                lr_c = 5e-4 * (1.0 - 0.80 * (st / 71.0))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [cur_p[(st * 6 + j) % len(cur_p)] for j in range(6)]
                if rep_p and (st % 2 == 1):
                    batch = batch + [rep_p[(st * 4 + j) % len(rep_p)] for j in range(min(4, len(rep_p)))]
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((len(batch), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(batch), ml), dtype=torch.long, device=device)
                for i, x in enumerate(batch):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                losses = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                    tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                    kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    losses.append(1.1 * kl + 0.9 * ce)
                torch.stack(losses).mean().backward()
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            sl_ad = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)
        if accum_ad is None:
            accum_ad, accum_rank, accum_pos = sl_ad, 8, [1] * 8
        else:
            mp = append_adapter_rank_slice(
                accum_ad, base_alpha=2.0 * accum_rank, base_rank=accum_rank,
                new_slice=sl_ad, slice_alpha=16.0, slice_rank=8,
                base_rank_positions=accum_pos, slice_position=s_idx + 1,
            )
            accum_ad, accum_rank, accum_pos = mp["adapter"], int(mp["rank"]), list(mp["rank_positions"])

    del session_trajs

    all_48_eval = [(s_i, qa["question"], qa["answer"]) for s_i, s_obj in enumerate(sessions_4) for qa in s_obj["qas"]]
    eval_msgs_48 = [[{"role": "user", "content": short_hdr + q_e}] for _si, q_e, _ge in all_48_eval]

    def _eval_48(ad_d: dict[str, torch.Tensor], rk: int) -> dict:
        origs = []
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rk, alpha=2.0 * rk)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_d[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_d[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            outs = batch_generate(eval_msgs_48, batch_size=24, max_new_tokens=32)
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)
        per_s = [0, 0, 0, 0]
        for (s_i, _qe, g_e), txt in zip(all_48_eval, outs):
            if score_episodic_answer(txt, g_e):
                per_s[s_i] += 1
        tot_ok = sum(per_s)
        mib = round((sum(t.numel() for t in ad_d.values()) * 2) / (1024.0 * 1024.0), 2)
        return {
            "total_48_pass": f"{tot_ok}/48",
            "total_48_acc": round(tot_ok / 48.0, 4),
            "old_3sessions_36_pass": f"{sum(per_s[:3])}/36",
            "hot_session4_12_pass": f"{per_s[3]}/12",
            "per_session_12": per_s,
            "resident_mib": mib,
        }

    uncompacted_r32 = _eval_48(accum_ad, 32)

    compaction_sweep = []
    for target_old_r in (18, 12, 8):
        t_c0 = time.perf_counter()
        comp_pack = compact_oldest_slices_qr_svd(
            accum_ad,
            alpha=64.0,
            rank=32,
            rank_positions=accum_pos,
            compact_up_to_pos=3,
            target_old_rank=target_old_r,
        )
        comp_ms = (time.perf_counter() - t_c0) * 1000.0
        svd_res = _eval_48(comp_pack["adapter"], int(comp_pack["rank"]))

        keep_cols = list(range(24 - target_old_r, 32))
        idx_t = torch.tensor(keep_cols, dtype=torch.long)
        fifo_ad = {}
        for p_s, _bl in targets:
            fifo_ad[f"{p_s}.adapter_a"] = accum_ad[f"{p_s}.adapter_a"].index_select(0, idx_t)
            fifo_ad[f"{p_s}.adapter_b"] = accum_ad[f"{p_s}.adapter_b"].index_select(1, idx_t)
        fifo_res = _eval_48(fifo_ad, len(keep_cols))

        compaction_sweep.append({
            "old_3slices_rank_compression": f"24 -> {target_old_r}",
            "total_slot_rank": int(comp_pack["rank"]),
            "compaction_wall_ms": round(comp_ms, 2),
            "frobenius_energy_retained": comp_pack["mean_frobenius_energy_retained"],
            "qr_svd_compacted": svd_res,
            "naive_fifo_slice_eviction_matched_rank": fifo_res,
        })

    verify_intact()
    return {
        "uncompacted_4slice_r32_baseline": uncompacted_r32,
        "data_free_compaction_vs_fifo_sweep": compaction_sweep,
    }


def _run_dual_horizon_delta_shard(
    model_path: str, bge_model_path: str, repo_root: Path, shard_idx: int, num_shards: int, out_json: Path
) -> None:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModel, AutoTokenizer
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import _collect_qkv_and_mlp_targets
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import (
        append_adapter_rank_slice,
        format_dual_horizon_synthesis_prompt,
    )

    device, tok, model, primary_eos, pad_id, chat_ids, batch_generate, verify_intact = _make_runtime(model_path)
    bge_tok = AutoTokenizer.from_pretrained(bge_model_path, trust_remote_code=False, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(bge_model_path, torch_dtype=torch.float16, trust_remote_code=False, local_files_only=True).to(device)
    bge_mod.eval()

    @torch.no_grad()
    def _bge_enc(texts: list[str], is_q: bool = False) -> torch.Tensor:
        pf = "Represent this sentence for searching relevant passages: " if is_q else ""
        enc = bge_tok([pf + t for t in texts], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        return functional.normalize(bge_mod(**enc).last_hidden_state[:, 0].float(), p=2, dim=-1)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    all_blind = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    all_ora = bundle["sealed_oracles"]["longmemeval_ku78_oracles"]
    dual_pairs = [(i, b, o) for i, (b, o) in enumerate(zip(all_blind, all_ora)) if bool(o["has_session1_prior_belief"])]
    my_pairs = [dp for k, dp in enumerate(dual_pairs) if (k % num_shards) == shard_idx]

    def _fmt_s(sess: dict) -> str:
        lns = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
        for m in sess["turns"]:
            lns.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}")
        return "\n".join(lns)

    targets = _collect_qkv_and_mlp_targets(model)
    lme_short = "Based on our personal chat history, answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    ex_ps, ex_m = [], []
    for loc_i, (_gi, h_it, _o) in enumerate(my_pairs):
        for s_i, sess in enumerate(h_it["sessions"]):
            turns = sess["turns"]
            for t_i in range(0, len(turns), 2):
                um = turns[t_i]["content"] if t_i < len(turns) else ""
                am = turns[t_i + 1]["content"] if (t_i + 1) < len(turns) else ""
                ex_ps.append([{"role": "user", "content": (
                    f"Read this dated chat snippet (Date: {sess['date']}). If the User states personal facts, counts, amounts, or updates, "
                    f"write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {um}\nAssistant: {am[:400]}"
                )}])
                ex_m.append((loc_i, s_i))
    ex_outs = batch_generate(ex_ps, batch_size=32, max_new_tokens=96)
    qas_map: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, et in zip(ex_m, ex_outs):
        qas_map.setdefault(mk, []).extend(parse_self_study_qa_pairs(et))

    def _enc_pair(l_str: str, s_str: str, ans_s: str) -> dict | None:
        af = f"FINAL_ANSWER: {ans_s.strip()}"
        lp = chat_ids([{"role": "user", "content": l_str}])
        sp = chat_ids([{"role": "user", "content": s_str}])
        lt = [int(x) for x in tok.encode(af, add_special_tokens=False)] + [primary_eos]
        if not lt or len(lt) > 48:
            return None
        return {"l_full": (lp + lt)[:-1], "l_plen": len(lp), "s_full": (sp + lt)[:-1], "s_plen": len(sp), "alen": len(lt), "t_ids": lt}

    def _pop_t(items: list[dict]) -> None:
        with torch.no_grad():
            for off in range(0, len(items), 8):
                sub = items[off : off + 8]
                ml = max(len(x["l_full"]) for x in sub)
                inp = torch.full((len(sub), ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((len(sub), ml), dtype=torch.long, device=device)
                for i, x in enumerate(sub):
                    inp[i, : len(x["l_full"])] = torch.tensor(x["l_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["l_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                for i, x in enumerate(sub):
                    st = x["l_plen"] - 1
                    x["t_logits"] = out.logits[i, st : st + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                del out, inp, msk

    def _train_1s(pool: list[dict], rk: int, seed_v: int, steps: int, parent_ad: dict | None = None, init_ad: dict | None = None, init_sc: float = 1.0) -> dict:
        origs, named = [], []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed(seed_v)
        model.config.use_cache = False
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rk, alpha=2.0 * rk, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0)
                if init_ad is not None:
                    with torch.no_grad():
                        wm.adapter_a.copy_(init_ad[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                        wm.adapter_b.copy_(init_ad[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32) * init_sc)
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=5e-4, weight_decay=0.01)
            bsz = min(8, len(pool))
            for st in range(steps):
                lr_c = 5e-4 * (1.0 - 0.80 * (st / float(max(steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [pool[(st * bsz + j) % len(pool)] for j in range(bsz)]
                ml = max(len(x["s_full"]) for x in batch)
                inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
                msk = torch.zeros((bsz, ml), dtype=torch.long, device=device)
                for i, x in enumerate(batch):
                    inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                    msk[i, : len(x["s_full"])] = 1
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                ls = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].float()
                    tsl = x["t_logits"].to(device=device, dtype=torch.float32)
                    kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                    ls.append(1.15 * kl + 0.85 * ce)
                torch.stack(ls).mean().backward()
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _gen_ad(ad_d: dict, rk: int, prompts_u: list[str]) -> list[str]:
        origs = []
        try:
            for p_s, b_l in targets:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rk, alpha=2.0 * rk)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_d[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_d[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            return batch_generate([[{"role": "user", "content": p}] for p in prompts_u], batch_size=len(prompts_u), max_new_tokens=56)
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    rows_out = []
    for loc_i, (g_idx, h_it, orc) in enumerate(my_pairs):
        s0_t = _fmt_s(h_it["sessions"][0])
        s1_t = _fmt_s(h_it["sessions"][1])
        d0, d1 = h_it["sessions"][0]["date"], h_it["sessions"][1]["date"]
        qas0 = qas_map.get((loc_i, 0), [])[:12] or [("What date was Session 1?", d0)]
        qas1 = qas_map.get((loc_i, 1), [])[:12] or [("What date was Session 2?", d1)]

        doc0 = f"Chat Session 1 ({d0}):\n{s0_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc01 = f"Chronological Chat History (Session 1 on {d0}, Session 2 on {d1}; Session 2 overrides outdated counts/states):\n{s0_t}\n\n{s1_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        re_outs = batch_generate([[{"role": "user", "content": doc01 + qt}] for qt, _a0 in qas0], batch_size=12, max_new_tokens=48)

        tr1 = [it for qm, am in qas0 for it in [_enc_pair(doc0 + qm, lme_short + qm, am)] if it is not None]
        tr2 = [it for qm, am in qas1 for it in [_enc_pair(doc01 + qm, lme_short + qm, am)] if it is not None]
        for (qm, _a0), ro in zip(qas0, re_outs):
            it = _enc_pair(doc01 + qm, lme_short + qm, extract_final_short_answer(ro))
            if it is not None:
                tr2.append(it)
        _pop_t(tr1)
        _pop_t(tr2)

        sl1 = _train_1s(tr1, 8, 4100 + g_idx, 24)
        sl2 = _train_1s(tr2, 8, 4200 + g_idx, 28, parent_ad=sl1)
        merged_12 = append_adapter_rank_slice(sl1, base_alpha=16.0, base_rank=8, new_slice=sl2, slice_alpha=16.0, slice_rank=8, base_rank_positions=[1]*8, slice_position=2)
        dec_s1 = _train_1s(tr1[:len(qas0)], 8, 4300 + g_idx, 20)
        dec_fin = _train_1s(tr2[:len(qas1)], 8, 4400 + g_idx, 24, init_ad=dec_s1, init_sc=0.35)

        q_base = orc["question"]
        q_delta = (
            f"How did this change from our first session to now: {q_base} "
            "State BOTH the initial Session-1 value and the current updated value, ending with `FINAL_ANSWER: <initial> -> <updated>`."
        )

        rag_chks = []
        for sess in h_it["sessions"]:
            ts = sess["turns"]
            for ti in range(0, len(ts), 2):
                um = ts[ti]["content"] if ti < len(ts) else ""
                am = ts[ti+1]["content"] if (ti+1) < len(ts) else ""
                rag_chks.append(f"[Date: {sess['date']}]\nUser: {um}\nAssistant: {am}")
        c_embs = _bge_enc(rag_chks, is_q=False)
        q_emb = _bge_enc([q_delta], is_q=True)
        t2 = sorted(torch.topk((q_emb @ c_embs.t())[0], k=min(2, len(rag_chks))).indices.tolist())
        bge2_ctx = "\n---\n".join(rag_chks[i] for i in t2)

        s0_gold_p = f"Based ONLY on Session 1 ({d0}) below, answer concisely ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_t}\n\nQuestion: {q_base}"
        full_delta_p = f"Full Chat History:\n{s0_t}\n\n{s1_t}\n\n{q_delta}"
        bge2_delta_p = f"Retrieved Chronological Snippets:\n{bge2_ctx}\n\n{q_delta}"
        ctx_outs = batch_generate([[{"role": "user", "content": p}] for p in (s0_gold_p, bge2_delta_p, full_delta_p)], batch_size=3, max_new_tokens=64)
        gold_s1 = extract_final_short_answer(ctx_outs[0])
        gold_lat = orc["latest_answer"]

        out_single_early = _gen_ad(sl1, 8, [lme_short + q_delta, lme_short + q_base])
        out_single_latest = _gen_ad(merged_12["adapter"], 16, [lme_short + q_delta, lme_short + q_base])
        out_decay = _gen_ad(dec_fin, 8, [lme_short + q_delta])[0]

        v_early = extract_final_short_answer(out_single_early[1])
        v_latest = extract_final_short_answer(out_single_latest[1])
        syn_p = format_dual_horizon_synthesis_prompt(q_delta, v_early, v_latest)
        dual_syn_out = batch_generate([[{"role": "user", "content": syn_p}]], batch_size=1, max_new_tokens=64)[0]

        rows_out.append({
            "global_idx": g_idx,
            "question_base": q_base,
            "question_delta": q_delta,
            "gold_s1_silver": gold_s1,
            "gold_latest": gold_lat,
            "extracted_snapshots": {"early_pos1": v_early, "latest_pos2": v_latest},
            "preds": {
                "single_horizon_early_pos1": out_single_early[0],
                "single_horizon_latest_pos2": out_single_latest[0],
                "decay_lora_r8": out_decay,
                "bge_large_rag_top2": ctx_outs[1],
                "hitep_dual_horizon_parallel": dual_syn_out,
                "full_context_kv_oracle": ctx_outs[2],
            },
        })
        del sl1, sl2, merged_12, dec_s1, dec_fin
        torch.cuda.empty_cache()

    verify_intact()
    out_json.write_text(json.dumps(rows_out, indent=2) + "\n", "utf-8")


def _score_dual_delta_rows(rows: list[dict], model_path: str, gpu_idx: int, repo_root: Path) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_idx)}
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "r.json"
        out_p = Path(td) / "s.json"
        in_p.write_text(json.dumps(rows), "utf-8")
        code = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(repo_root)!r})
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import batched_cached_greedy_generate
from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p, extract_final_short_answer

rows = json.loads(Path({str(in_p)!r}).read_text('utf-8'))
rows.sort(key=lambda x: x['global_idx'])
assert len(rows) == 70
dev = torch.device('cuda:0')
tok = AutoTokenizer.from_pretrained({model_path!r}, trust_remote_code=False, local_files_only=True)
mod = AutoModelForCausalLM.from_pretrained({model_path!r}, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True).to(dev)
mod.eval()

arms = ['single_horizon_early_pos1', 'single_horizon_latest_pos2', 'decay_lora_r8', 'bge_large_rag_top2', 'hitep_dual_horizon_parallel', 'full_context_kv_oracle']
metrics = {{}}
bools = {{}}
for arm in arms:
    j_ps = []
    for r in rows:
        cand = extract_final_short_answer(r['preds'][arm])
        jp = (
            "Judge whether the Candidate Answer accurately captures BOTH the Initial State AND the Updated Latest State "
            "(accepting equivalent numbers/words like '4' == 'four' or '$400k' == '400,000'). "
            "If either the initial value or the updated value is missing, wrong, or equal when they actually changed, output NO.\\n"
            f"Question: {{r['question_base']}}\\n"
            f"Gold Initial State (Session 1): {{r['gold_s1_silver']}}\\n"
            f"Gold Updated State (Session 2): {{r['gold_latest']}}\\n"
            f"Candidate Comparative Answer: {{cand}}\\n"
            "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
        )
        j_ps.append([{{'role': 'user', 'content': jp}}])
    outs = batched_cached_greedy_generate(mod, tok, j_ps, batch_size=35, max_new_tokens=16, device=dev)
    vs = ['VERDICT: YES' in o['text'].upper() for o in outs]
    bools[arm] = vs
    metrics[arm] = {{'dual_delta_70_pass': f'{{sum(vs)}}/70', 'dual_delta_70_acc': round(sum(vs)/70.0, 4)}}

res = {{
    'arms': metrics,
    'mcnemar_dual_vs_single_latest': exact_mcnemar_two_sided_p(bools['hitep_dual_horizon_parallel'], bools['single_horizon_latest_pos2']),
    'mcnemar_dual_vs_decay_lora': exact_mcnemar_two_sided_p(bools['hitep_dual_horizon_parallel'], bools['decay_lora_r8']),
    'mcnemar_dual_vs_bge_top2': exact_mcnemar_two_sided_p(bools['hitep_dual_horizon_parallel'], bools['bge_large_rag_top2']),
}}
Path({str(out_p)!r}).write_text(json.dumps(res, indent=2), 'utf-8')
"""
        subprocess.run([sys.executable, "-B", "-c", code], env=env, check=True)
        return json.loads(out_p.read_text("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--bge-model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--mode", choices=["orchestrate", "compaction", "delta_shard"], default="orchestrate")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=3)
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    if args.mode == "compaction":
        Path(args.out_json).write_text(json.dumps(_run_compaction_48fact_worker(args.model_path, repo_root), indent=2) + "\n", "utf-8")
        return
    if args.mode == "delta_shard":
        _run_dual_horizon_delta_shard(args.model_path, args.bge_model_path, repo_root, args.shard_idx, args.num_shards, Path(args.out_json))
        return

    gpus = _select_idle_a100s_first(count=4)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as td:
        f_comp = Path(td) / "comp.json"
        p_comp = subprocess.Popen(
            [
                sys.executable, "-B", str(Path(__file__).resolve()),
                "--model-path", args.model_path, "--bge-model-path", args.bge_model_path,
                "--repo-root", str(repo_root), "--out-json", str(f_comp), "--mode", "compaction",
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[0]["index"])},
        )
        shard_files = []
        shard_procs = []
        for s_i in range(3):
            fs = Path(td) / f"ds_{s_i}.json"
            shard_files.append(fs)
            ps = subprocess.Popen(
                [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--model-path", args.model_path, "--bge-model-path", args.bge_model_path,
                    "--repo-root", str(repo_root), "--out-json", str(fs),
                    "--mode", "delta_shard", "--shard-idx", str(s_i), "--num-shards", "3",
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[1 + s_i]["index"])},
            )
            shard_procs.append(ps)

        if p_comp.wait() != 0:
            raise RuntimeError("Compaction worker failed")
        for ps in shard_procs:
            if ps.wait() != 0:
                raise RuntimeError("Delta shard worker failed")

        merged_rows = []
        for sf in shard_files:
            merged_rows.extend(json.loads(sf.read_text("utf-8")))
        delta_scored = _score_dual_delta_rows(merged_rows, args.model_path, gpus[0]["index"], repo_root)

        rep = {
            "kind": "QR_SVD_SLICE_COMPACTION_AND_DUAL_HORIZON_DELTA_REPORT",
            "gpu_name": gpus[0]["name"],
            "parallel_gpus_used": 4,
            "elapsed_seconds": round(time.monotonic() - t0, 2),
            "experiment_1_qr_svd_old_slice_compaction_48facts": json.loads(f_comp.read_text("utf-8")),
            "experiment_2_longmemeval_70_dual_horizon_delta_qa": delta_scored,
        }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", "utf-8")


if __name__ == "__main__":
    main()
