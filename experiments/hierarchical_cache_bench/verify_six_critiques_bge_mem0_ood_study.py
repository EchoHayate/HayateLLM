from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


COLLOQUIAL_OOD_TEMPLATES = [
    "Thinking back to the very first time we chatted, {q}",
    "Before my later update, originally {q}",
    "What did I mention the first time around: {q}",
    "Going back to our initial conversation, {q}",
    "Prior to changing things in our second chat, {q}",
    "When I first brought this up earlier on, {q}",
    "Looking only at what I told you initially, {q}",
]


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
    return idle[-max_gpus:]


def _format_lme_session(sess: dict) -> str:
    lines = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
    for m in sess["turns"]:
        role_lbl = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role_lbl}: {m['content']}")
    return "\n".join(lines)


def _colloquial_init_q(q_orig: str, g_idx: int) -> str:
    lowered = q_orig[0].lower() + q_orig[1:] if len(q_orig) > 1 else q_orig
    tpl = COLLOQUIAL_OOD_TEMPLATES[g_idx % len(COLLOQUIAL_OOD_TEMPLATES)]
    return tpl.format(q=lowered)


def _run_shard_worker(args: argparse.Namespace) -> None:
    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))

    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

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

    bge_tok = AutoTokenizer.from_pretrained(args.bge_model_path, trust_remote_code=False, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(
        args.bge_model_path, torch_dtype=torch.float16, trust_remote_code=False, local_files_only=True
    ).to(device)
    bge_mod.eval()

    @torch.no_grad()
    def _bge_encode(texts: list[str], is_query: bool = False) -> torch.Tensor:
        pref = "Represent this sentence for searching relevant passages: " if is_query else ""
        prefixed = [pref + t for t in texts]
        enc = bge_tok(prefixed, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        out = bge_mod(**enc)
        cls_emb = out.last_hidden_state[:, 0].float()
        return functional.normalize(cls_emb, p=2, dim=-1)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    all_blind = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    all_oracles = bundle["sealed_oracles"]["longmemeval_ku78_oracles"]

    s_idx = int(args.worker_shard_idx)
    n_shards = int(args.worker_num_shards)
    my_indices = [i for i in range(len(all_blind)) if (i % n_shards) == s_idx]
    my_blind = [all_blind[i] for i in my_indices]
    my_oracles = [all_oracles[i] for i in my_indices]

    bge_selections = []
    for g_idx, h_item, orc in zip(my_indices, my_blind, my_oracles):
        rag_chunks = []
        for sess in h_item["sessions"]:
            turns = sess["turns"]
            for t_i in range(0, len(turns), 2):
                u_m = turns[t_i]["content"] if t_i < len(turns) else ""
                a_m = turns[t_i + 1]["content"] if (t_i + 1) < len(turns) else ""
                rag_chunks.append(f"[Date: {sess['date']}]\nUser: {u_m}\nAssistant: {a_m}")
        c_embs = _bge_encode(rag_chunks, is_query=False)
        q_lat = orc["question"]
        q_ood = _colloquial_init_q(q_lat, g_idx)
        q_embs = _bge_encode([q_lat, q_ood], is_query=True)
        sims_lat = torch.mv(c_embs, q_embs[0])
        sims_ood = torch.mv(c_embs, q_embs[1])
        t1_lat = int(torch.argmax(sims_lat).item())
        t1_ood = int(torch.argmax(sims_ood).item())
        t2_lat = sorted(torch.topk(sims_lat, k=min(2, len(rag_chunks))).indices.tolist())
        t2_ood = sorted(torch.topk(sims_ood, k=min(2, len(rag_chunks))).indices.tolist())
        bge_selections.append({
            "chunks": rag_chunks,
            "t1_lat": t1_lat,
            "t1_ood": t1_ood,
            "t2_lat": t2_lat,
            "t2_ood": t2_ood,
        })

    del bge_mod, bge_tok
    torch.cuda.empty_cache()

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
    for src_eos in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src_eos, list):
            stop_set.update(int(x) for x in src_eos)
        elif isinstance(src_eos, int):
            stop_set.add(int(src_eos))
    eot_cand = tok.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_cand, int) and eot_cand >= 0 and eot_cand != getattr(tok, "unk_token_id", -1):
        stop_set.add(int(eot_cand))
        primary_eos = int(eot_cand)
    else:
        raw_e = tok.eos_token_id
        primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)

    targets_all = _collect_qkv_and_mlp_targets(model)
    emb_weight = model.model.embed_tokens.weight
    hidden_sz = int(emb_weight.shape[1])

    def _chat_ids(messages: list[dict]) -> list[int]:
        kw = {"enable_thinking": False} if is_qwen3 else {}
        pids = tok.apply_chat_template(messages, tokenize=True, truncation=False, add_generation_prompt=True, **kw)
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def _greedy_gen(messages_list: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 48) -> list[str]:
        results: list[str] = []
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
                    input_ids=nxt.unsqueeze(-1), attention_mask=cur_mask, position_ids=step_pos,
                    past_key_values=pkv, use_cache=True, return_dict=True,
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
                    if col[r_i] in stop_set:
                        break
                    toks_out.append(col[r_i])
                results.append(tok.decode(toks_out, skip_special_tokens=True).strip())
        return results

    bg_anchor_queries = [
        "Write a short one-line Python expression that squares all integers in a list `nums`.",
        "What is the capital city of France? Reply in one word.",
        "Convert 100 degrees Celsius to Fahrenheit in one short phrase.",
        "State Newton's second law formula concisely.",
    ]
    bg_anchor_outs = _greedy_gen([[{"role": "user", "content": q}] for q in bg_anchor_queries], batch_size=4, max_new_tokens=32)
    bg_anchors = []
    with torch.no_grad():
        for q_bg, a_bg in zip(bg_anchor_queries, bg_anchor_outs):
            p_bg = _chat_ids([{"role": "user", "content": q_bg}])
            t_bg = [int(x) for x in tok.encode(a_bg, add_special_tokens=False)[:24]] + [primary_eos]
            tin = torch.tensor([(p_bg + t_bg)[:-1]], dtype=torch.long, device=device)
            tout = model(input_ids=tin, attention_mask=torch.ones_like(tin), use_cache=False, return_dict=True)
            tsl = tout.logits[0, len(p_bg) - 1 : len(p_bg) - 1 + len(t_bg)].detach().to(torch.bfloat16).cpu().clone()
            bg_anchors.append({"s_full": (p_bg + t_bg)[:-1], "s_plen": len(p_bg), "alen": len(t_bg), "t_sl": tsl})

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
    def _populate_teacher_logits(items: list[dict]) -> list[dict]:
        for it in items:
            tin = torch.tensor([it["l_full"]], dtype=torch.long, device=device)
            out = model(input_ids=tin, attention_mask=torch.ones_like(tin), use_cache=False, return_dict=True)
            p0 = it["l_plen"] - 1
            it["t_sl"] = out.logits[0, p0 : p0 + it["alen"]].detach().to(torch.bfloat16).cpu().clone()
            del it["l_full"], out, tin
        return items

    def _run_minibatch_step_with_bg(batch_items: list[dict], bg_item: dict | None) -> torch.Tensor:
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
            kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
            ce = functional.cross_entropy(ssl, torch.tensor(it["t_ids"], dtype=torch.long, device=device))
            losses.append(1.15 * kl + 0.90 * ce)
        tot_loss = torch.stack(losses).mean()
        if bg_item is not None:
            binp = torch.tensor([bg_item["s_full"]], dtype=torch.long, device=device)
            bout = model(input_ids=binp, attention_mask=torch.ones_like(binp), use_cache=False, return_dict=True)
            bssl = bout.logits[0, bg_item["s_plen"] - 1 : bg_item["s_plen"] - 1 + bg_item["alen"]].float()
            btsl = bg_item["t_sl"].to(device=device, dtype=torch.float32)
            bkl = functional.kl_div(functional.log_softmax(bssl, dim=-1), functional.log_softmax(btsl, dim=-1), log_target=True, reduction="batchmean")
            tot_loss = tot_loss + 0.85 * bkl
        return tot_loss

    def _train_slice_bg(pool_items: list[dict], rank_v: int, seed_v: int, n_steps: int, parent_ad: dict | None = None) -> dict:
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
                bg_it = bg_anchors[(st // 3) % len(bg_anchors)] if (st % 3 == 0) else None
                loss = _run_minibatch_step_with_bg(batch, bg_it)
                loss.backward()
                del loss
                torch.nn.utils.clip_grad_norm_(pars, 1.0)
                opt.step()
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _gen_single_with_adapter(ad_dict: dict, rank_v: int, prompt_str: str) -> str:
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
            return _greedy_gen([[{"role": "user", "content": prompt_str}]], batch_size=1, max_new_tokens=48)[0]
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    shard_rows = []
    for loc_i, (g_idx, h_item, orc, bge_sel) in enumerate(zip(my_indices, my_blind, my_oracles, bge_selections)):
        s0_txt = _format_lme_session(h_item["sessions"][0])
        s1_txt = _format_lme_session(h_item["sessions"][1])
        d0 = h_item["sessions"][0]["date"]
        d1 = h_item["sessions"][1]["date"]

        qas_s0 = qas_by_hs.get((loc_i, 0), [])[:12] or [("What date did our first session occur?", d0)]
        qas_s1 = qas_by_hs.get((loc_i, 1), [])[:12] or [("What date did our second session occur?", d1)]

        mem0_lines = [f"[Extracted Memory Notes — Session 1 ({d0})]:"]
        for q_m, a_m in qas_s0:
            mem0_lines.append(f"- {q_m} -> {a_m}")
        mem0_lines.append(f"\n[Extracted Memory Notes — Session 2 ({d1}, overrides earlier Session 1 if updated)]:")
        for q_m, a_m in qas_s1:
            mem0_lines.append(f"- {q_m} -> {a_m}")
        mem0_summary_block = "\n".join(mem0_lines)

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
            q_past = f"Back in our initial chat before any updates, {q_t[0].lower() + q_t[1:] if len(q_t) > 1 else q_t}"
            it_p = _encode_distill_item(doc_s0 + q_t, lme_short_hdr + q_past, a0)
            if it_p is not None:
                tr_s1.append(it_p)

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

        _populate_teacher_logits(tr_s1)
        _populate_teacher_logits(tr_s2)

        sl1 = _train_slice_bg(tr_s1, rank_v=8, seed_v=3000 + g_idx, n_steps=24)
        sl2 = _train_slice_bg(tr_s2, rank_v=8, seed_v=3500 + g_idx, n_steps=28, parent_ad=sl1)
        ours_m = append_adapter_rank_slice(
            sl1, base_alpha=16.0, base_rank=8, new_slice=sl2, slice_alpha=16.0, slice_rank=8,
            base_rank_positions=[1] * 8, slice_position=2,
        )

        q_lat = orc["question"]
        q_ood_init = _colloquial_init_q(q_lat, g_idx)

        chks = bge_sel["chunks"]
        bge1_lat_p = f"Retrieved Chat Snippet:\n{chks[bge_sel['t1_lat']]}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_lat}"
        bge1_ood_p = f"Retrieved Chat Snippet:\n{chks[bge_sel['t1_ood']]}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_ood_init}"
        bge2_lat_ctx = "\n---\n".join(chks[i] for i in bge_sel["t2_lat"])
        bge2_ood_ctx = "\n---\n".join(chks[i] for i in bge_sel["t2_ood"])
        bge2_lat_p = f"Retrieved Chronological Snippets (later dates override outdated earlier counts/states):\n{bge2_lat_ctx}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_lat}"
        bge2_ood_p = f"Retrieved Chronological Snippets:\n{bge2_ood_ctx}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_ood_init}"

        mem0_lat_p = f"{mem0_summary_block}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_lat}"
        mem0_ood_p = f"{mem0_summary_block}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_ood_init}"
        s0_gold_p = f"Based ONLY on Session 1 ({d0}) below, answer concisely on one line ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_txt}\n\nQuestion: {q_lat}"

        mem0_tok_len = len(_chat_ids([{"role": "user", "content": mem0_lat_p}]))
        hitep_tok_len = len(_chat_ids([{"role": "user", "content": lme_short_hdr + q_lat}]))
        bge2_tok_len = len(_chat_ids([{"role": "user", "content": bge2_lat_p}]))

        ctx_outs = _greedy_gen(
            [
                [{"role": "user", "content": s0_gold_p}],
                [{"role": "user", "content": bge1_lat_p}],
                [{"role": "user", "content": bge1_ood_p}],
                [{"role": "user", "content": bge2_lat_p}],
                [{"role": "user", "content": bge2_ood_p}],
                [{"role": "user", "content": mem0_lat_p}],
                [{"role": "user", "content": mem0_ood_p}],
            ],
            batch_size=2,
            max_new_tokens=48,
        )

        pred_pos_lat, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short_hdr + q_lat}]), emb_weight)
        pred_pos_ood, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short_hdr + q_ood_init}]), emb_weight)

        pos_t = torch.tensor(ours_m["rank_positions"], dtype=torch.long)
        ours_outs = []
        for p_pos, q_u in ((pred_pos_lat, q_lat), (pred_pos_ood, q_ood_init)):
            cols = torch.nonzero(pos_t <= int(p_pos), as_tuple=False).view(-1)
            sl_ad = {f"{p_s}.adapter_a": ours_m["adapter"][f"{p_s}.adapter_a"][cols] for p_s, _bl in targets_all}
            for p_s, _bl in targets_all:
                sl_ad[f"{p_s}.adapter_b"] = ours_m["adapter"][f"{p_s}.adapter_b"][:, cols]
            ours_outs.append(_gen_single_with_adapter(sl_ad, int(cols.numel()), lme_short_hdr + q_u))

        shard_rows.append({
            "global_idx": g_idx,
            "id": orc["id"],
            "has_s1_prior": bool(orc["has_session1_prior_belief"]),
            "question_latest": q_lat,
            "question_ood_init": q_ood_init,
            "gold_latest": orc["latest_answer"],
            "gold_s1_silver": extract_final_short_answer(ctx_outs[0]),
            "route_latest_pred": int(pred_pos_lat),
            "route_colloquial_ood_pred": int(pred_pos_ood),
            "token_lengths": {"hitep_short": hitep_tok_len, "mem0_text_summary": mem0_tok_len, "bge_top2": bge2_tok_len},
            "preds": {
                "bge_large_rag_top1": {"latest": ctx_outs[1], "init": ctx_outs[2]},
                "bge_large_rag_top2_ts": {"latest": ctx_outs[3], "init": ctx_outs[4]},
                "mem0_extracted_text_summary": {"latest": ctx_outs[5], "init": ctx_outs[6]},
                "hitep_bg_kl_ood": {"latest": ours_outs[0], "init": ours_outs[1]},
            },
        })
        del sl1, sl2, ours_m, tr_s1, tr_s2
        torch.cuda.empty_cache()

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base model weights drifted")

    Path(args.worker_out_json).write_text(json.dumps(shard_rows, indent=2) + "\n", encoding="utf-8")


def _score_rows(rows: list[dict], judge_model_path: str, judge_gpu_idx: int, repo_root: Path) -> dict:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(judge_gpu_idx)}
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "rows.json"
        out_p = Path(td) / "scored.json"
        in_p.write_text(json.dumps(rows), encoding="utf-8")
        j_code = f"""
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
s1_rows = [r for r in rows if r['has_s1_prior']]
assert len(s1_rows) == 70

device = torch.device('cuda:0')
tok = AutoTokenizer.from_pretrained({judge_model_path!r}, trust_remote_code=False, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained({judge_model_path!r}, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True).to(device)
model.eval()

def _jb(qs, gs, ps):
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

arms = ['bge_large_rag_top1', 'bge_large_rag_top2_ts', 'mem0_extracted_text_summary', 'hitep_bg_kl_ood']
arm_metrics = {{}}
comb_bools = {{}}
for arm in arms:
    lat_j = _jb([r['question_latest'] for r in rows], [r['gold_latest'] for r in rows], [r['preds'][arm]['latest'] for r in rows])
    s1_j = _jb([r['question_ood_init'] for r in s1_rows], [r['gold_s1_silver'] for r in s1_rows], [r['preds'][arm]['init'] for r in s1_rows])
    comb_bools[arm] = lat_j + s1_j
    lat_f1 = sum(compute_token_f1_and_containment(r['preds'][arm]['latest'], r['gold_latest'])['f1'] for r in rows) / 78.0
    s1_f1 = sum(compute_token_f1_and_containment(r['preds'][arm]['init'], r['gold_s1_silver'])['f1'] for r in s1_rows) / 70.0
    arm_metrics[arm] = {{
        'latest_78_pass': f'{{sum(lat_j)}}/78',
        'latest_78_acc': round(sum(lat_j) / 78.0, 4),
        'latest_78_token_f1': round(lat_f1, 4),
        'colloquial_ood_s1_70_pass': f'{{sum(s1_j)}}/70',
        'colloquial_ood_s1_70_acc': round(sum(s1_j) / 70.0, 4),
        'colloquial_ood_s1_70_f1': round(s1_f1, 4),
        'combined_148_pass': f'{{sum(lat_j) + sum(s1_j)}}/148',
        'combined_148_acc': round((sum(lat_j) + sum(s1_j)) / 148.0, 4),
    }}

avg_toks = {{
    k: round(sum(r['token_lengths'][k] for r in rows) / 78.0, 1)
    for k in ('hitep_short', 'mem0_text_summary', 'bge_top2')
}}
res = {{
    'router_latest_78_accuracy': f"{{sum(1 for r in rows if r['route_latest_pred'] == 2)}}/78",
    'router_colloquial_ood_s1_70_accuracy': f"{{sum(1 for r in s1_rows if r['route_colloquial_ood_pred'] == 1)}}/70",
    'avg_prompt_tokens': avg_toks,
    'arms': arm_metrics,
    'mcnemar_hitep_vs_bge_top1': exact_mcnemar_two_sided_p(comb_bools['hitep_bg_kl_ood'], comb_bools['bge_large_rag_top1']),
    'mcnemar_hitep_vs_bge_top2': exact_mcnemar_two_sided_p(comb_bools['hitep_bg_kl_ood'], comb_bools['bge_large_rag_top2_ts']),
    'mcnemar_hitep_vs_mem0_text': exact_mcnemar_two_sided_p(comb_bools['hitep_bg_kl_ood'], comb_bools['mem0_extracted_text_summary']),
}}
Path({str(out_p)!r}).write_text(json.dumps(res, indent=2), encoding='utf-8')
"""
        subprocess.run([sys.executable, "-B", "-c", j_code], env=env, check=True)
        return json.loads(out_p.read_text("utf-8"))


def _ensure_bge_model_downloaded(bge_dir: str) -> None:
    from transformers import AutoModel, AutoTokenizer

    dst = Path(bge_dir)
    dst.mkdir(parents=True, exist_ok=True)
    req_files = [
        "config.json",
        "tokenizer_config.json",
        "vocab.txt",
        "tokenizer.json",
        "special_tokens_map.json",
        "model.safetensors",
    ]
    bases = [
        "https://www.modelscope.cn/models/AI-ModelScope/bge-large-en-v1.5/resolve/master",
        "https://hf-mirror.com/BAAI/bge-large-en-v1.5/resolve/main",
    ]
    clean_curl_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    for fn in req_files:
        fp = dst / fn
        if fp.exists() and fp.stat().st_size > 64:
            continue
        ok = False
        for base_url in bases:
            tmp = dst / (fn + ".part")
            rc = subprocess.run(
                ["/usr/bin/curl", "-fsSL", "--retry", "3", "--connect-timeout", "20", "-o", str(tmp), f"{base_url}/{fn}"],
                env=clean_curl_env,
                capture_output=True,
            ).returncode
            if rc == 0 and tmp.exists() and tmp.stat().st_size > 64:
                tmp.replace(fp)
                ok = True
                break
            tmp.unlink(missing_ok=True)
        if not ok:
            raise RuntimeError(f"Failed to download {fn} for BGE-large")
    AutoTokenizer.from_pretrained(str(dst), local_files_only=True)
    AutoModel.from_pretrained(str(dst), local_files_only=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen-model-path", default="")
    parser.add_argument("--llama-model-path", default="")
    parser.add_argument("--bge-model-path", default="")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", default="")
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--only-model", choices=["both", "llama", "qwen"], default="both")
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
    _ensure_bge_model_downloaded(args.bge_model_path)
    idle_gpus = _select_idle_a100s(max_gpus=args.max_gpus)
    num_shards = len(idle_gpus)

    model_specs = []
    if args.only_model in ("both", "llama"):
        model_specs.append(("Meta-Llama-3.1-8B-Instruct", args.llama_model_path))
    if args.only_model in ("both", "qwen"):
        model_specs.append(("Qwen3-8B", args.qwen_model_path))

    results_by_model = {}
    for label, m_path in model_specs:
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as td:
            procs = []
            out_files = []
            for s_i, g_info in enumerate(idle_gpus):
                w_out = Path(td) / f"s_{s_i}.json"
                out_files.append(w_out)
                w_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g_info["index"])}
                cmd = [
                    sys.executable, "-B", str(Path(__file__).resolve()),
                    "--worker-mode",
                    "--model-path", m_path,
                    "--bge-model-path", args.bge_model_path,
                    "--repo-root", str(repo_root),
                    "--worker-shard-idx", str(s_i),
                    "--worker-num-shards", str(num_shards),
                    "--worker-out-json", str(w_out),
                ]
                procs.append(subprocess.Popen(cmd, env=w_env))
            for p in procs:
                if p.wait() != 0:
                    raise RuntimeError(f"Shard failed on {label}")
            merged = []
            for wf in out_files:
                merged.extend(json.loads(wf.read_text("utf-8")))
        scored = _score_rows(merged, args.qwen_model_path, idle_gpus[0]["index"], repo_root)
        scored["wall_clock_seconds"] = round(time.monotonic() - t0, 2)
        results_by_model[label] = scored

    rep = {
        "kind": "SIX_CRITIQUES_BGE_LARGE_MEM0_TEXT_AND_OOD_ROUTER_REPORT",
        "gpu_pool_count": num_shards,
        "gpu_name": idle_gpus[0]["name"],
        "models": results_by_model,
    }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
