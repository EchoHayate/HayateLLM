from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def _select_idle_a100s(max_gpus: int = 4) -> list[dict]:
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
    if not idle:
        raise RuntimeError("No idle A100 80GB GPU available")
    return idle[:max_gpus]


def _format_lme_session(sess: dict) -> str:
    lines = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
    for m in sess["turns"]:
        role_lbl = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role_lbl}: {m['content']}")
    return "\n".join(lines)


def _run_shard_worker(args: argparse.Namespace) -> None:
    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))

    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        _collect_qkv_and_mlp_targets,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import (
        ComposableLoRALinear,
    )

    import types as _types
    if "tinyvllm" not in sys.modules:
        _pkg = _types.ModuleType("tinyvllm")
        _pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = _pkg
    from tinyvllm.lora import TemporalPositionalSliceRouter, append_adapter_rank_slice

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))

    model_type = str(getattr(model.config, "model_type", "")).lower()
    is_qwen3 = "qwen3" in model_type

    stop_set: set[int] = set()
    raw_eos = tok.eos_token_id
    if isinstance(raw_eos, list):
        stop_set.update(int(x) for x in raw_eos)
    elif raw_eos is not None:
        stop_set.add(int(raw_eos))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, list):
        stop_set.update(int(x) for x in gen_eos)
    elif isinstance(gen_eos, int):
        stop_set.add(int(gen_eos))
    eot_cand = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_cand, int) and eot_cand >= 0 and eot_cand != getattr(tok, "unk_token_id", -1):
        stop_set.add(int(eot_cand))
        primary_eos = int(eot_cand)
    else:
        primary_eos = int(raw_eos[0] if isinstance(raw_eos, list) else raw_eos)

    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    targets_all = _collect_qkv_and_mlp_targets(model)
    emb_weight = model.model.embed_tokens.weight
    hidden_sz = int(emb_weight.shape[1])

    def _chat_ids(messages: list[dict]) -> list[int]:
        kw = {"enable_thinking": False} if is_qwen3 else {}
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, **kw
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def _greedy_gen(messages_list: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 48) -> list[str]:
        results: list[str] = []
        orig_cache = getattr(model.config, "use_cache", False)
        try:
            model.config.use_cache = True
            for off in range(0, len(messages_list), batch_size):
                chunk = messages_list[off : off + batch_size]
                p_lists = [_chat_ids(m) for m in chunk]
                max_p = max(len(p) for p in p_lists)
                bsz = len(chunk)
                inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=device)
                mask = torch.zeros((bsz, max_p), dtype=torch.long, device=device)
                for r_i, p_ids in enumerate(p_lists):
                    plen = len(p_ids)
                    inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=device)
                    mask[r_i, max_p - plen :] = 1
                pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
                out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, return_dict=True)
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
                    st_out = model(
                        input_ids=nxt.unsqueeze(-1),
                        attention_mask=cur_mask,
                        position_ids=step_pos,
                        past_key_values=pkv,
                        use_cache=True,
                        return_dict=True,
                    )
                    pkv = st_out.past_key_values
                    nxt = torch.argmax(st_out.logits[:, -1], dim=-1)
                    del st_out
                    gen_cols.append(nxt.tolist())
                    finished = finished | torch.isin(nxt, stop_tensor)
                del pkv, inp, mask, cur_mask
                for r_i in range(bsz):
                    toks_out = []
                    for col in gen_cols:
                        tid = col[r_i]
                        if tid in stop_set:
                            break
                        toks_out.append(tid)
                    results.append(tok.decode(toks_out, skip_special_tokens=True).strip())
        finally:
            model.config.use_cache = orig_cache
        return results

    def _encode_distill_item(long_user_str: str, short_user_str: str, ans_text: str) -> dict | None:
        ans_fmt = f"FINAL_ANSWER: {ans_text.strip()}"
        lp = _chat_ids([{"role": "user", "content": long_user_str}])
        sp = _chat_ids([{"role": "user", "content": short_user_str}])
        lt = [int(x) for x in tok.encode(ans_fmt, add_special_tokens=False)] + [primary_eos]
        if not lt or len(lt) > 48:
            return None
        return {
            "l_full": (lp + lt)[:-1],
            "l_plen": len(lp),
            "s_full": (sp + lt)[:-1],
            "s_plen": len(sp),
            "alen": len(lt),
            "t_ids": lt,
        }

    @torch.no_grad()
    def _populate_teacher_logits(items: list[dict], chunk_bsz: int = 2) -> list[dict]:
        for start in range(0, len(items), chunk_bsz):
            sub = items[start : start + chunk_bsz]
            max_l = max(len(it["l_full"]) for it in sub)
            inp = torch.full((len(sub), max_l), pad_id, dtype=torch.long, device=device)
            msk = torch.zeros((len(sub), max_l), dtype=torch.long, device=device)
            for idx_b, it in enumerate(sub):
                seq = it["l_full"]
                inp[idx_b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                msk[idx_b, : len(seq)] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
            for idx_b, it in enumerate(sub):
                p0 = it["l_plen"] - 1
                it["t_sl"] = out.logits[idx_b, p0 : p0 + it["alen"]].detach().to(torch.bfloat16).cpu().clone()
                del it["l_full"]
            del out, inp, msk
        return items

    def _run_minibatch_distill_step(batch_items: list[dict]) -> torch.Tensor:
        max_s = max(len(it["s_full"]) for it in batch_items)
        inp = torch.full((len(batch_items), max_s), pad_id, dtype=torch.long, device=device)
        msk = torch.zeros((len(batch_items), max_s), dtype=torch.long, device=device)
        for idx_b, it in enumerate(batch_items):
            seq = it["s_full"]
            inp[idx_b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            msk[idx_b, : len(seq)] = 1
        out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
        losses = []
        for idx_b, it in enumerate(batch_items):
            p0 = it["s_plen"] - 1
            ssl = out.logits[idx_b, p0 : p0 + it["alen"]].float()
            tsl = it["t_sl"].to(device=device, dtype=torch.float32)
            kl = functional.kl_div(
                functional.log_softmax(ssl, dim=-1),
                functional.log_softmax(tsl, dim=-1),
                log_target=True,
                reduction="batchmean",
            )
            ce = functional.cross_entropy(ssl, torch.tensor(it["t_ids"], dtype=torch.long, device=device))
            losses.append(1.15 * kl + 0.90 * ce)
        return torch.stack(losses).mean()

    @torch.no_grad()
    def _embed_texts_normalized(texts: list[str]) -> torch.Tensor:
        vecs = []
        for t_s in texts:
            ids = tok.encode(t_s, add_special_tokens=False)[:1024] or [pad_id]
            em = functional.embedding(torch.tensor(ids, dtype=torch.long, device=device), emb_weight).float()
            v = em.mean(dim=0)
            vecs.append(v / torch.clamp(v.norm(), min=1e-6))
        return torch.stack(vecs, dim=0)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    all_blind = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    all_oracles = bundle["sealed_oracles"]["longmemeval_ku78_oracles"]

    s_idx = int(args.worker_shard_idx)
    n_shards = int(args.worker_num_shards)
    my_indices = [i for i in range(len(all_blind)) if (i % n_shards) == s_idx]
    my_blind = [all_blind[i] for i in my_indices]
    my_oracles = [all_oracles[i] for i in my_indices]

    lme_short_hdr = "Based on my personal chat history memory, answer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"

    router = TemporalPositionalSliceRouter(hidden_size=hidden_sz, slice_positions=[1, 2], proj_dim=128, pe_dim=64).to(device)
    with torch.no_grad():
        d_anc = []
        for s_desc in ("Earlier first session initial past state before update", "Current latest active updated state now"):
            d_ids = tok.encode(s_desc, add_special_tokens=False) or [pad_id]
            d_anc.append(functional.embedding(torch.tensor(d_ids, dtype=torch.long, device=device), emb_weight).float().mean(dim=0))
        router.set_slice_descriptor_anchors(torch.stack(d_anc, dim=0))

    generic_nouns = ["my count", "my preference", "my friend's location", "my schedule", "my membership target", "my purchase total"]
    r_train_pairs = []
    for gn in generic_nouns:
        for t_early in [
            "As of our earlier session on 2023/04/10 (before 2023/05/15), what was {g}?",
            "Back in our first chat session (prior to the later update), what was {g}?",
            "In Session 1 before any later changes, what was {g}?",
            "Originally in our earliest conversation, what was {g}?",
        ]:
            r_train_pairs.append((t_early.format(g=gn), 0))
        for t_cur in [
            "What is {g}?",
            "How many or what is {g} so far?",
            "Where or when is {g} after the recent change?",
            "Do I currently have {g}?",
        ]:
            r_train_pairs.append((t_cur.format(g=gn), 1))

    enc_rt = []
    with torch.no_grad():
        for qt_s, lb_i in r_train_pairs:
            pids = _chat_ids([{"role": "user", "content": lme_short_hdr + qt_s}])
            enc_rt.append((functional.embedding(torch.tensor(pids, dtype=torch.long, device=device), emb_weight).float(), lb_i))

    max_rl = max(e.shape[0] for e, _l in enc_rt)
    p_emb = torch.zeros(len(enc_rt), max_rl, hidden_sz, dtype=torch.float32, device=device)
    p_msk = torch.zeros(len(enc_rt), max_rl, dtype=torch.bool, device=device)
    y_rt = torch.tensor([l for _e, l in enc_rt], dtype=torch.long, device=device)
    for idx_r, (e, _l) in enumerate(enc_rt):
        p_emb[idx_r, : e.shape[0]] = e
        p_msk[idx_r, : e.shape[0]] = True
    opt_r = torch.optim.AdamW(router.parameters(), lr=0.002, weight_decay=0.01)
    router.train()
    for _st_r in range(100):
        opt_r.zero_grad(set_to_none=True)
        rloss = functional.cross_entropy(router.forward_logits(p_emb, attention_mask=p_msk), y_rt)
        rloss.backward()
        opt_r.step()
    router.eval()

    ex_prompts = []
    ex_meta = []
    for loc_i, h_item in enumerate(my_blind):
        for s_i, sess in enumerate(h_item["sessions"]):
            turns = sess["turns"]
            for t_i in range(0, len(turns), 2):
                u_msg = turns[t_i]["content"] if t_i < len(turns) else ""
                a_msg = turns[t_i + 1]["content"] if (t_i + 1) < len(turns) else ""
                ex_p = (
                    f"Read this dated chat snippet (Date: {sess['date']}) between a User ('I'/'my') and Assistant.\n"
                    f"If the User states any concrete personal facts, counts, amounts, places, schedules, or updates about themselves or friends, "
                    f"write 2 specific first-person questions (using 'I'/'my') and concise exact answers.\n"
                    f"Format strictly as:\nQ1: <question>\nA1: <concise_answer>\nQ2: <question>\nA2: <concise_answer>\n"
                    f"If zero personal facts appear, output NONE.\n\n"
                    f"User: {u_msg}\nAssistant: {a_msg[:400]}"
                )
                ex_prompts.append([{"role": "user", "content": ex_p}])
                ex_meta.append((loc_i, s_i))

    ex_texts = _greedy_gen(ex_prompts, batch_size=32, max_new_tokens=96)
    qas_by_hs: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, et in zip(ex_meta, ex_texts):
        qas_by_hs.setdefault(mk, []).extend(parse_self_study_qa_pairs(et))

    def _train_slice(pool_items: list[dict], rank_v: int, seed_v: int, n_steps: int, parent_ad: dict | None = None, init_ad: dict | None = None, init_scale: float = 1.0) -> dict:
        origs = []
        named = []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed(seed_v)
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                if init_ad is not None:
                    with torch.no_grad():
                        wm.adapter_a.copy_(init_ad[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                        wm.adapter_b.copy_(init_ad[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32) * float(init_scale))
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
                named.append((p_s, wm))
            pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
            opt = torch.optim.AdamW(pars, lr=0.0005, weight_decay=0.01)
            bsz = min(8, len(pool_items))
            for st in range(n_steps):
                lr_c = 0.0005 * (1.0 - 0.80 * (st / float(max(n_steps - 1, 1))))
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                opt.zero_grad(set_to_none=True)
                batch = [pool_items[(st * bsz + j) % len(pool_items)] for j in range(bsz)]
                loss = _run_minibatch_distill_step(batch)
                loss.backward()
                del loss
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _gen_pair_with_adapter(ad_dict: dict, rank_v: int, p_lat: str, p_init: str) -> tuple[str, str]:
        origs = []
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank_v, alpha=2.0 * rank_v)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_dict[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_dict[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            outs = _greedy_gen([[{"role": "user", "content": p_lat}], [{"role": "user", "content": p_init}]], batch_size=2, max_new_tokens=48)
            return outs[0], outs[1]
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    shard_rows = []
    for loc_i, (g_idx, h_item, orc) in enumerate(zip(my_indices, my_blind, my_oracles)):
        assert h_item["id"] == orc["id"]
        s0_txt = _format_lme_session(h_item["sessions"][0])
        s1_txt = _format_lme_session(h_item["sessions"][1])
        d0 = h_item["sessions"][0]["date"]
        d1 = h_item["sessions"][1]["date"]

        qas_s0 = qas_by_hs.get((loc_i, 0), [])[:12] or [("What date did our first session occur?", d0)]
        qas_s1 = qas_by_hs.get((loc_i, 1), [])[:12] or [("What date did our second session occur?", d1)]

        doc_s0 = f"Chat Session 1 ({d0}):\n{s0_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc_s01 = (
            f"Chronological Chat History (Session 1 on {d0}, followed by Session 2 on {d1}; latest statements in Session 2 supersede outdated counts/states from Session 1):\n"
            f"{s0_txt}\n\n{s1_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        )

        re_outs = _greedy_gen([[{"role": "user", "content": doc_s01 + q_t}] for q_t, _a0 in qas_s0], batch_size=12, max_new_tokens=48)

        tr_s1 = []
        for q_t, a0 in qas_s0:
            it_c = _encode_distill_item(doc_s0 + q_t, lme_short_hdr + q_t, a0)
            if it_c is not None:
                tr_s1.append(it_c)
            q_dt = f"As of our earlier session on {d0} (before {d1}), {q_t[0].lower() + q_t[1:] if len(q_t) > 1 else q_t}"
            it_d = _encode_distill_item(doc_s0 + q_t, lme_short_hdr + q_dt, a0)
            if it_d is not None:
                tr_s1.append(it_d)

        tr_s2 = []
        for q_t, a1 in qas_s1:
            it2 = _encode_distill_item(doc_s01 + q_t, lme_short_hdr + q_t, a1)
            if it2 is not None:
                tr_s2.append(it2)
        for (q_t, _a0), ro_txt in zip(qas_s0, re_outs):
            upd_a = extract_final_short_answer(ro_txt)
            if upd_a:
                it_u = _encode_distill_item(doc_s01 + q_t, lme_short_hdr + q_t, upd_a)
                if it_u is not None:
                    tr_s2.append(it_u)

        _populate_teacher_logits(tr_s1, chunk_bsz=1)
        _populate_teacher_logits(tr_s2, chunk_bsz=1)

        ad_shuf = _train_slice(tr_s1[: len(qas_s0)] + tr_s2[: len(qas_s1)], rank_v=16, seed_v=1000 + g_idx, n_steps=32)
        ad_dec1 = _train_slice(tr_s1[: len(qas_s0)], rank_v=8, seed_v=2000 + g_idx, n_steps=20)
        ad_dec2 = _train_slice(tr_s2[: len(qas_s1)], rank_v=8, seed_v=2500 + g_idx, n_steps=24, init_ad=ad_dec1, init_scale=0.35)
        sl1 = _train_slice(tr_s1, rank_v=8, seed_v=3000 + g_idx, n_steps=24)
        sl2 = _train_slice(tr_s2, rank_v=8, seed_v=3500 + g_idx, n_steps=28, parent_ad=sl1)
        ours_m = append_adapter_rank_slice(
            sl1, base_alpha=16.0, base_rank=8, new_slice=sl2, slice_alpha=16.0, slice_rank=8,
            base_rank_positions=[1] * 8, slice_position=2,
        )

        rag_chunks = []
        for sess in h_item["sessions"]:
            turns = sess["turns"]
            for t_i in range(0, len(turns), 2):
                u_m = turns[t_i]["content"] if t_i < len(turns) else ""
                a_m = turns[t_i + 1]["content"] if (t_i + 1) < len(turns) else ""
                rag_chunks.append(f"[Date: {sess['date']}]\nUser: {u_m}\nAssistant: {a_m}")
        rag_embs = _embed_texts_normalized(rag_chunks)

        q_lat = orc["question"]
        q_init = f"As of our earlier session on {d0} (before {d1}), {q_lat[0].lower() + q_lat[1:] if len(q_lat) > 1 else q_lat}"

        s0_gold_p = f"Based ONLY on Session 1 ({d0}) below, answer concisely on one line ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_txt}\n\nQuestion: {q_lat}"
        f_lat_p = f"Chronological Chat History:\n{s0_txt}\n\n{s1_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_lat}"
        f_init_p = f"Chronological Chat History:\n{s0_txt}\n\n{s1_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_init}"

        qe_pair = _embed_texts_normalized([q_lat, q_init])
        top1_lat = int(torch.argmax(torch.mv(rag_embs, qe_pair[0])).item())
        top1_init = int(torch.argmax(torch.mv(rag_embs, qe_pair[1])).item())
        rag_lat_p = f"Retrieved Chat Snippet:\n{rag_chunks[top1_lat]}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_lat}"
        rag_init_p = f"Retrieved Chat Snippet:\n{rag_chunks[top1_init]}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_init}"

        base_and_ctx_outs = _greedy_gen(
            [
                [{"role": "user", "content": s0_gold_p}],
                [{"role": "user", "content": lme_short_hdr + q_lat}],
                [{"role": "user", "content": lme_short_hdr + q_init}],
                [{"role": "user", "content": rag_lat_p}],
                [{"role": "user", "content": rag_init_p}],
                [{"role": "user", "content": f_lat_p}],
                [{"role": "user", "content": f_init_p}],
            ],
            batch_size=1,
            max_new_tokens=48,
        )
        s0_gold_ans = extract_final_short_answer(base_and_ctx_outs[0])

        shuf_lat, shuf_init = _gen_pair_with_adapter(ad_shuf, 16, lme_short_hdr + q_lat, lme_short_hdr + q_init)
        dec_lat, dec_init = _gen_pair_with_adapter(ad_dec2, 8, lme_short_hdr + q_lat, lme_short_hdr + q_init)

        pred_pos_lat, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short_hdr + q_lat}]), emb_weight)
        pred_pos_init, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short_hdr + q_init}]), emb_weight)

        pos_t = torch.tensor(ours_m["rank_positions"], dtype=torch.long)
        ours_outs = []
        for p_pos, q_u in ((pred_pos_lat, q_lat), (pred_pos_init, q_init)):
            cols = torch.nonzero(pos_t <= int(p_pos), as_tuple=False).view(-1)
            sl_ad = {
                f"{p_s}.adapter_a": ours_m["adapter"][f"{p_s}.adapter_a"][cols]
                for p_s, _bl in targets_all
            }
            for p_s, _bl in targets_all:
                sl_ad[f"{p_s}.adapter_b"] = ours_m["adapter"][f"{p_s}.adapter_b"][:, cols]
            o_single, _ = _gen_pair_with_adapter(sl_ad, int(cols.numel()), lme_short_hdr + q_u, lme_short_hdr + q_u)
            ours_outs.append(o_single)

        shard_rows.append(
            {
                "global_idx": g_idx,
                "id": orc["id"],
                "has_s1_prior": bool(orc["has_session1_prior_belief"]),
                "question_latest": q_lat,
                "question_init": f"As of Session 1 ({d0}), {q_lat}",
                "gold_latest": orc["latest_answer"],
                "gold_s1_extracted": s0_gold_ans,
                "route_latest_pred": int(pred_pos_lat),
                "route_init_pred": int(pred_pos_init),
                "preds": {
                    "bare": {"latest": base_and_ctx_outs[1], "init": base_and_ctx_outs[2]},
                    "rag_top1": {"latest": base_and_ctx_outs[3], "init": base_and_ctx_outs[4]},
                    "shuffled_lora": {"latest": shuf_lat, "init": shuf_init},
                    "decay_lora_2611_25235": {"latest": dec_lat, "init": dec_init},
                    "ours_hitep": {"latest": ours_outs[0], "init": ours_outs[1]},
                    "full_kv_oracle": {"latest": base_and_ctx_outs[5], "init": base_and_ctx_outs[6]},
                },
            }
        )
        del ad_shuf, ad_dec1, ad_dec2, sl1, sl2, ours_m, tr_s1, tr_s2
        torch.cuda.empty_cache()

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base model weights drifted")

    Path(args.worker_out_json).write_text(json.dumps(shard_rows, indent=2) + "\n", encoding="utf-8")


def _score_model_rows(rows: list[dict], judge_model_path: str, judge_gpu_idx: int, repo_root: Path) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(judge_gpu_idx)}
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "rows.json"
        out_p = Path(td) / "scored.json"
        in_p.write_text(json.dumps(rows), encoding="utf-8")
        judge_code = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, {str(repo_root)!r})
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import batched_cached_greedy_generate
from experiments.hierarchical_cache_bench.public_mem_contracts import (
    compute_token_f1_and_containment,
    exact_mcnemar_two_sided_p,
    extract_final_short_answer,
)

rows = json.loads(Path({str(in_p)!r}).read_text('utf-8'))
rows.sort(key=lambda x: x['global_idx'])
assert len(rows) == 78

device = torch.device('cuda:0')
tok = AutoTokenizer.from_pretrained({judge_model_path!r}, trust_remote_code=False, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained({judge_model_path!r}, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True).to(device)
model.eval()

def _judge_batch(qs, gs, ps):
    prompts = []
    for q_s, g_s, p_s in zip(qs, gs, ps):
        cand = extract_final_short_answer(p_s)
        jp = (
            "Judge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
            "(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\\n"
            f"Question: {{q_s}}\\nGold Answer: {{g_s}}\\nCandidate Answer: {{cand}}\\n"
            "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
        )
        prompts.append([{{'role': 'user', 'content': jp}}])
    outs = batched_cached_greedy_generate(model, tok, prompts, batch_size=40, max_new_tokens=16, device=device)
    return ['VERDICT: YES' in o['text'].upper() for o in outs]

s1_rows = [r for r in rows if r['has_s1_prior']]
assert len(s1_rows) == 70

arms = ['bare', 'rag_top1', 'shuffled_lora', 'decay_lora_2611_25235', 'ours_hitep', 'full_kv_oracle']
lat_bools_by_arm = {{}}
s1_bools_by_arm = {{}}
arm_metrics = {{}}

for arm in arms:
    lat_j = _judge_batch(
        [r['question_latest'] for r in rows],
        [r['gold_latest'] for r in rows],
        [r['preds'][arm]['latest'] for r in rows],
    )
    s1_j = _judge_batch(
        [r['question_init'] for r in s1_rows],
        [r['gold_s1_extracted'] for r in s1_rows],
        [r['preds'][arm]['init'] for r in s1_rows],
    )
    lat_bools_by_arm[arm] = lat_j
    s1_bools_by_arm[arm] = s1_j
    lat_f1 = sum(compute_token_f1_and_containment(r['preds'][arm]['latest'], r['gold_latest'])['f1'] for r in rows) / 78.0
    s1_f1 = sum(compute_token_f1_and_containment(r['preds'][arm]['init'], r['gold_s1_extracted'])['f1'] for r in s1_rows) / 70.0
    arm_metrics[arm] = {{
        'latest_78_pass': f'{{sum(lat_j)}}/78',
        'latest_78_acc': round(sum(lat_j) / 78.0, 4),
        'latest_78_token_f1': round(lat_f1, 4),
        'initial_s1_70_pass': f'{{sum(s1_j)}}/70',
        'initial_s1_70_acc': round(sum(s1_j) / 70.0, 4),
        'initial_s1_70_token_f1': round(s1_f1, 4),
        'combined_148_pass': f'{{sum(lat_j) + sum(s1_j)}}/148',
        'combined_148_acc': round((sum(lat_j) + sum(s1_j)) / 148.0, 4),
    }}

mcnemar_tests = {{
    'latest78_hitep_vs_rag': exact_mcnemar_two_sided_p(lat_bools_by_arm['ours_hitep'], lat_bools_by_arm['rag_top1']),
    'latest78_hitep_vs_bare': exact_mcnemar_two_sided_p(lat_bools_by_arm['ours_hitep'], lat_bools_by_arm['bare']),
    's1_70_hitep_vs_decay_lora': exact_mcnemar_two_sided_p(s1_bools_by_arm['ours_hitep'], s1_bools_by_arm['decay_lora_2611_25235']),
    'combined148_hitep_vs_rag': exact_mcnemar_two_sided_p(
        lat_bools_by_arm['ours_hitep'] + s1_bools_by_arm['ours_hitep'],
        lat_bools_by_arm['rag_top1'] + s1_bools_by_arm['rag_top1'],
    ),
    'combined148_hitep_vs_decay_lora': exact_mcnemar_two_sided_p(
        lat_bools_by_arm['ours_hitep'] + s1_bools_by_arm['ours_hitep'],
        lat_bools_by_arm['decay_lora_2611_25235'] + s1_bools_by_arm['decay_lora_2611_25235'],
    ),
}}

res = {{
    'router_latest_78_accuracy': f"{{sum(1 for r in rows if r['route_latest_pred'] == 2)}}/78",
    'router_initial_s1_70_accuracy': f"{{sum(1 for r in s1_rows if r['route_init_pred'] == 1)}}/70",
    'arms': arm_metrics,
    'exact_mcnemar_significance': mcnemar_tests,
}}
Path({str(out_p)!r}).write_text(json.dumps(res, indent=2), encoding='utf-8')
"""
        subprocess.run([sys.executable, "-B", "-c", judge_code], env=env, check=True)
        return json.loads(out_p.read_text("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-model-path", default="")
    parser.add_argument("--llama-model-path", default="")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", default="")
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--worker-mode", action="store_true")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--worker-shard-idx", type=int, default=0)
    parser.add_argument("--worker-num-shards", type=int, default=1)
    parser.add_argument("--worker-out-json", default="")
    args = parser.parse_args()

    if args.worker_mode:
        _run_shard_worker(args)
        return

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        load_verified_public_mem_bundle,
    )

    manifest = load_verified_public_mem_bundle(
        repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full"
    )["manifest"]

    idle_gpus = _select_idle_a100s(max_gpus=args.max_gpus)
    num_shards = len(idle_gpus)

    models_to_run = [
        ("Qwen3-8B", args.qwen_model_path),
        ("Meta-Llama-3.1-8B-Instruct", args.llama_model_path),
    ]
    results_by_model = {}

    for model_label, m_path in models_to_run:
        t_m = time.monotonic()
        with tempfile.TemporaryDirectory() as td:
            procs = []
            out_files = []
            for s_i, gpu_info in enumerate(idle_gpus):
                w_out = Path(td) / f"shard_{s_i}.json"
                out_files.append(w_out)
                w_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_info["index"])}
                cmd = [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--worker-mode",
                    "--model-path",
                    m_path,
                    "--repo-root",
                    str(repo_root),
                    "--worker-shard-idx",
                    str(s_i),
                    "--worker-num-shards",
                    str(num_shards),
                    "--worker-out-json",
                    str(w_out),
                ]
                procs.append(subprocess.Popen(cmd, env=w_env))

            for p in procs:
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f"Worker shard exited with rc={rc} on {model_label}")

            merged_rows = []
            for wf in out_files:
                merged_rows.extend(json.loads(wf.read_text("utf-8")))

        scored = _score_model_rows(merged_rows, args.qwen_model_path, idle_gpus[0]["index"], repo_root)
        scored["wall_clock_seconds"] = round(time.monotonic() - t_m, 2)
        scored["parallel_a100_shards"] = num_shards
        results_by_model[model_label] = scored

    report = {
        "kind": "PUBLIC_LONGMEMEVAL_FULL78_DUAL_FAMILY_BLIND_REPORT",
        "gpu_pool_count": num_shards,
        "gpu_name": idle_gpus[0]["name"],
        "blind_isolation_manifest": manifest,
        "models": results_by_model,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
