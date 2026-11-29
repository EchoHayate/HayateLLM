from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _select_idle_a100() -> dict:
    gpu_csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.free,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps_csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True,
    )
    busy = {ln.split(",")[0].strip() for ln in apps_csv.splitlines() if ln.strip()}
    for ln in gpu_csv.splitlines():
        cols = [seg.strip() for seg in ln.split(",")]
        if len(cols) == 5 and "A100" in cols[2] and cols[1] not in busy and int(cols[3]) >= 65536 and int(cols[4]) <= 512:
            return {"index": int(cols[0]), "name": cols[2], "free_mib": int(cols[3]), "used_mib": int(cols[4])}
    raise RuntimeError("No idle A100 80GB GPU available")


def _format_lme_session(sess: dict) -> str:
    lines = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
    for m in sess["turns"]:
        role_lbl = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role_lbl}: {m['content']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--locomo-adapter-out", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    selected_gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected_gpu["index"])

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
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        batched_cached_greedy_generate,
    )
    from experiments.cross_domain_prefix_lora.surgical_json_csd_trainer import (
        chat_prompt_and_target_ids,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
        partition_locomo_into_10_slices,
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
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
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
    targets_all = _collect_qkv_and_mlp_targets(model)
    emb_weight = model.model.embed_tokens.weight
    hidden_sz = int(emb_weight.shape[1])

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    blind_contexts = bundle["blind_contexts"]

    def _encode_distill_item(long_user_str: str, short_user_str: str, ans_text: str) -> dict | None:
        ans_fmt = f"FINAL_ANSWER: {ans_text.strip()}"
        lp, lt = chat_prompt_and_target_ids(tok, [{"role": "user", "content": long_user_str}], answer_text=ans_fmt)
        sp, st = chat_prompt_and_target_ids(tok, [{"role": "user", "content": short_user_str}], answer_text=ans_fmt)
        if lt != st or not lt or len(lt) > 48:
            return None
        return {
            "l_full": (lp + lt)[:-1],
            "l_plen": len(lp),
            "s_full": (sp + st)[:-1],
            "s_plen": len(sp),
            "alen": len(lt),
            "t_ids": lt,
        }

    @torch.no_grad()
    def _populate_teacher_logits(items: list[dict], chunk_bsz: int = 8) -> list[dict]:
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
            ids = tok.encode(t_s, add_special_tokens=False)[:1024]
            if not ids:
                ids = [pad_id]
            em = functional.embedding(torch.tensor(ids, dtype=torch.long, device=device), emb_weight).float()
            v = em.mean(dim=0)
            vecs.append(v / torch.clamp(v.norm(), min=1e-6))
        return torch.stack(vecs, dim=0)

    lme_blind_list = blind_contexts["longmemeval_ku20_blind_contexts"]
    extraction_prompts = []
    extraction_meta = []
    for h_idx, h_item in enumerate(lme_blind_list):
        for s_idx, sess in enumerate(h_item["sessions"]):
            turns = sess["turns"]
            for t_i in range(0, len(turns), 2):
                u_msg = turns[t_i]["content"] if t_i < len(turns) else ""
                a_msg = turns[t_i + 1]["content"] if (t_i + 1) < len(turns) else ""
                ex_prompt = (
                    f"Read this dated chat snippet (Date: {sess['date']}) between a User ('I'/'my') and Assistant.\n"
                    f"If the User states any concrete personal facts, counts, amounts, places, schedules, or updates about themselves or friends, "
                    f"write 2 specific first-person questions (using 'I'/'my') and concise exact answers.\n"
                    f"Format strictly as:\nQ1: <question>\nA1: <concise_answer>\nQ2: <question>\nA2: <concise_answer>\n"
                    f"If zero personal facts appear, output NONE.\n\n"
                    f"User: {u_msg}\nAssistant: {a_msg[:400]}"
                )
                extraction_prompts.append([{"role": "user", "content": ex_prompt}])
                extraction_meta.append((h_idx, s_idx))

    ex_outs = batched_cached_greedy_generate(model, tok, extraction_prompts, batch_size=40, max_new_tokens=96, device=device)
    extracted_qas_by_hs: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for meta_key, eo in zip(extraction_meta, ex_outs):
        pairs = parse_self_study_qa_pairs(eo["text"])
        extracted_qas_by_hs.setdefault(meta_key, []).extend(pairs)

    lme_short_hdr = "Based on my personal chat history memory, answer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
    lme_trained_packs = []

    for h_idx, h_item in enumerate(lme_blind_list):
        s0_txt = _format_lme_session(h_item["sessions"][0])
        s1_txt = _format_lme_session(h_item["sessions"][1])
        d0 = h_item["sessions"][0]["date"]
        d1 = h_item["sessions"][1]["date"]

        qas_s0 = extracted_qas_by_hs.get((h_idx, 0), [])[:12]
        qas_s1 = extracted_qas_by_hs.get((h_idx, 1), [])[:12]
        if not qas_s0:
            qas_s0 = [("What date did our first session occur?", d0)]
        if not qas_s1:
            qas_s1 = [("What date did our second session occur?", d1)]

        doc_s0 = f"Chat Session 1 ({d0}):\n{s0_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc_s01 = (
            f"Chronological Chat History (Session 1 on {d0}, followed by Session 2 on {d1}; latest statements in Session 2 supersede outdated counts/states from Session 1):\n"
            f"{s0_txt}\n\n{s1_txt}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        )

        s1_recheck_prompts = [
            [{"role": "user", "content": doc_s01 + q_txt}]
            for q_txt, _a0 in qas_s0
        ]
        s1_recheck_outs = batched_cached_greedy_generate(model, tok, s1_recheck_prompts, batch_size=16, max_new_tokens=48, device=device)

        trajs_slice1 = []
        for q_txt, a0 in qas_s0:
            it_cur = _encode_distill_item(doc_s0 + q_txt, lme_short_hdr + q_txt, a0)
            if it_cur is not None:
                trajs_slice1.append(it_cur)
            q_dated = f"As of our earlier session on {d0} (before {d1}), {q_txt[0].lower() + q_txt[1:] if len(q_txt) > 1 else q_txt}"
            it_dt = _encode_distill_item(doc_s0 + q_txt, lme_short_hdr + q_dated, a0)
            if it_dt is not None:
                trajs_slice1.append(it_dt)

        trajs_slice2 = []
        for q_txt, a1 in qas_s1:
            it2 = _encode_distill_item(doc_s01 + q_txt, lme_short_hdr + q_txt, a1)
            if it2 is not None:
                trajs_slice2.append(it2)
        for (q_txt, _a0), ro in zip(qas_s0, s1_recheck_outs):
            upd_ans = extract_final_short_answer(ro["text"])
            if upd_ans:
                it_u = _encode_distill_item(doc_s01 + q_txt, lme_short_hdr + q_txt, upd_ans)
                if it_u is not None:
                    trajs_slice2.append(it_u)

        _populate_teacher_logits(trajs_slice1, chunk_bsz=12)
        _populate_teacher_logits(trajs_slice2, chunk_bsz=12)

        def _train_single_slice(pool_items: list[dict], rank_v: int, seed_v: int, n_steps: int, parent_ad: dict | None = None, init_ad: dict | None = None, init_scale: float = 1.0) -> dict:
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
                            wm.adapter_b.copy_((init_ad[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32)) * float(init_scale))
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
                return {
                    f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone()
                    for p_s, w in named
                    for ab in ("adapter_a", "adapter_b")
                }
            finally:
                for pm, an, bl in reversed(origs):
                    setattr(pm, an, bl)

        shuffled_pool = trajs_slice1[: len(qas_s0)] + trajs_slice2[: len(qas_s1)]
        ad_shuffled = _train_single_slice(shuffled_pool, rank_v=16, seed_v=1000 + h_idx, n_steps=32)

        ad_decay_s1 = _train_single_slice(trajs_slice1[: len(qas_s0)], rank_v=8, seed_v=2000 + h_idx, n_steps=20)
        ad_decay_final = _train_single_slice(
            trajs_slice2[: len(qas_s1)], rank_v=8, seed_v=2500 + h_idx, n_steps=24, init_ad=ad_decay_s1, init_scale=0.35
        )

        sl1 = _train_single_slice(trajs_slice1, rank_v=8, seed_v=3000 + h_idx, n_steps=24)
        sl2 = _train_single_slice(trajs_slice2, rank_v=8, seed_v=3500 + h_idx, n_steps=28, parent_ad=sl1)
        ours_merged = append_adapter_rank_slice(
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

        lme_trained_packs.append({
            "id": h_item["id"],
            "s0_txt": s0_txt,
            "s1_txt": s1_txt,
            "d0": d0,
            "d1": d1,
            "ad_shuffled": ad_shuffled,
            "ad_decay": ad_decay_final,
            "ad_ours": ours_merged["adapter"],
            "ours_positions": ours_merged["rank_positions"],
            "rag_chunks": rag_chunks,
            "rag_embs": rag_embs,
        })

    router_lme = TemporalPositionalSliceRouter(hidden_size=hidden_sz, slice_positions=[1, 2], proj_dim=128, pe_dim=64).to(device)
    with torch.no_grad():
        d_anc = []
        for s_desc in ("Earlier first session initial past state before update", "Current latest active updated state now"):
            d_ids = tok.encode(s_desc, add_special_tokens=False)
            d_anc.append(functional.embedding(torch.tensor(d_ids, dtype=torch.long, device=device), emb_weight).float().mean(dim=0))
        router_lme.set_slice_descriptor_anchors(torch.stack(d_anc, dim=0))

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
            pids = tok.apply_chat_template([{"role": "user", "content": lme_short_hdr + qt_s}], tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if hasattr(pids, "get") and "input_ids" in pids:
                pids = pids["input_ids"]
            enc_rt.append((functional.embedding(torch.tensor([int(x) for x in pids], dtype=torch.long, device=device), emb_weight).float(), lb_i))

    max_rl = max(e.shape[0] for e, _l in enc_rt)
    p_emb = torch.zeros(len(enc_rt), max_rl, hidden_sz, dtype=torch.float32, device=device)
    p_msk = torch.zeros(len(enc_rt), max_rl, dtype=torch.bool, device=device)
    y_rt = torch.tensor([l for _e, l in enc_rt], dtype=torch.long, device=device)
    for idx_r, (e, _l) in enumerate(enc_rt):
        p_emb[idx_r, : e.shape[0]] = e
        p_msk[idx_r, : e.shape[0]] = True
    opt_rlme = torch.optim.AdamW(router_lme.parameters(), lr=0.002, weight_decay=0.01)
    router_lme.train()
    for _st_r in range(100):
        opt_rlme.zero_grad(set_to_none=True)
        rloss = functional.cross_entropy(router_lme.forward_logits(p_emb, attention_mask=p_msk), y_rt)
        rloss.backward()
        opt_rlme.step()
    router_lme.eval()

    oracles = bundle["sealed_oracles"]
    lme_oracles = oracles["longmemeval_ku20_oracles"]

    s0_oracle_prompts = []
    for pack, orc in zip(lme_trained_packs, lme_oracles):
        assert pack["id"] == orc["id"]
        s0_p = (
            f"Based ONLY on Session 1 ({pack['d0']}) below, answer the question concisely on one line ending with `FINAL_ANSWER: <concise_answer>`.\n\n"
            f"{pack['s0_txt']}\n\nQuestion: {orc['question']}"
        )
        s0_oracle_prompts.append([{"role": "user", "content": s0_p}])
    s0_gold_outs = batched_cached_greedy_generate(model, tok, s0_oracle_prompts, batch_size=20, max_new_tokens=48, device=device)
    s0_gold_answers = [extract_final_short_answer(o["text"]) for o in s0_gold_outs]

    def _gen_with_adapter(ad_dict: dict, rank_v: int, prompt_str: str) -> str:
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
            out = batched_cached_greedy_generate(model, tok, [[{"role": "user", "content": prompt_str}]], batch_size=1, max_new_tokens=48, device=device)[0]
            return out["text"]
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    lme_preds = {k: {"latest": [], "initial_s1": []} for k in ("bare", "rag_top1", "shuffled_lora", "decay_lora_2611_25235", "ours_temporal_sliced", "full_kv_oracle")}
    lme_route_latest_ok = 0
    lme_route_init_ok = 0

    for idx_h, (pack, orc) in enumerate(zip(lme_trained_packs, lme_oracles)):
        q_lat = orc["question"]
        q_init = f"As of our earlier session on {pack['d0']} (before {pack['d1']}), {q_lat[0].lower() + q_lat[1:] if len(q_lat) > 1 else q_lat}"

        for mode_key, q_use in (("latest", q_lat), ("initial_s1", q_init)):
            b_out = batched_cached_greedy_generate(model, tok, [[{"role": "user", "content": lme_short_hdr + q_use}]], batch_size=1, max_new_tokens=48, device=device)[0]["text"]
            lme_preds["bare"][mode_key].append(b_out)

            q_emb = _embed_texts_normalized([q_use])[0]
            top1_idx = int(torch.argmax(torch.mv(pack["rag_embs"], q_emb)).item())
            rag_p = f"Retrieved Chat Snippet:\n{pack['rag_chunks'][top1_idx]}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_use}"
            r_out = batched_cached_greedy_generate(model, tok, [[{"role": "user", "content": rag_p}]], batch_size=1, max_new_tokens=48, device=device)[0]["text"]
            lme_preds["rag_top1"][mode_key].append(r_out)

            lme_preds["shuffled_lora"][mode_key].append(_gen_with_adapter(pack["ad_shuffled"], 16, lme_short_hdr + q_use))
            lme_preds["decay_lora_2611_25235"][mode_key].append(_gen_with_adapter(pack["ad_decay"], 8, lme_short_hdr + q_use))

            pids = tok.apply_chat_template([{"role": "user", "content": lme_short_hdr + q_use}], tokenize=True, add_generation_prompt=True, enable_thinking=False)
            if hasattr(pids, "get") and "input_ids" in pids:
                pids = pids["input_ids"]
            pred_pos, _pr = router_lme.predict_max_pos_from_token_ids([int(x) for x in pids], emb_weight)
            if mode_key == "latest" and pred_pos == 2:
                lme_route_latest_ok += 1
            if mode_key == "initial_s1" and pred_pos == 1:
                lme_route_init_ok += 1
            pos_t = torch.tensor(pack["ours_positions"], dtype=torch.long)
            cols = torch.nonzero(pos_t <= int(pred_pos), as_tuple=False).view(-1)
            sliced_ad = {}
            for p_s, _bl in targets_all:
                sliced_ad[f"{p_s}.adapter_a"] = pack["ad_ours"][f"{p_s}.adapter_a"][cols]
                sliced_ad[f"{p_s}.adapter_b"] = pack["ad_ours"][f"{p_s}.adapter_b"][:, cols]
            lme_preds["ours_temporal_sliced"][mode_key].append(_gen_with_adapter(sliced_ad, int(cols.numel()), lme_short_hdr + q_use))

            f_p = (
                f"Chronological Chat History:\n{pack['s0_txt']}\n\n{pack['s1_txt']}\n\n"
                f"Answer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_use}"
            )
            f_out = batched_cached_greedy_generate(model, tok, [[{"role": "user", "content": f_p}]], batch_size=1, max_new_tokens=48, device=device)[0]["text"]
            lme_preds["full_kv_oracle"][mode_key].append(f_out)

    def _llm_equivalence_judge(questions: list[str], golds: list[str], preds: list[str]) -> list[bool]:
        j_prompts = []
        for q_s, g_s, p_s in zip(questions, golds, preds):
            cand = extract_final_short_answer(p_s)
            jp = (
                f"Judge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
                f"(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\n"
                f"Question: {q_s}\nGold Answer: {g_s}\nCandidate Answer: {cand}\n"
                f"Output ONLY `VERDICT: YES` or `VERDICT: NO`."
            )
            j_prompts.append([{"role": "user", "content": jp}])
        j_outs = batched_cached_greedy_generate(model, tok, j_prompts, batch_size=40, max_new_tokens=16, device=device)
        return ["VERDICT: YES" in o["text"].upper() for o in j_outs]

    lat_qs = [o["question"] for o in lme_oracles]
    lat_golds = [o["latest_answer"] for o in lme_oracles]
    init_qs = [f"As of Session 1 ({p['d0']}), {o['question']}" for p, o in zip(lme_trained_packs, lme_oracles)]

    lme_summary = {}
    for arm_name, pred_pair in lme_preds.items():
        lat_j = _llm_equivalence_judge(lat_qs, lat_golds, pred_pair["latest"])
        init_j = _llm_equivalence_judge(init_qs, s0_gold_answers, pred_pair["initial_s1"])
        lat_f1 = sum(compute_token_f1_and_containment(p, g)["f1"] for p, g in zip(pred_pair["latest"], lat_golds)) / 20.0
        init_f1 = sum(compute_token_f1_and_containment(p, g)["f1"] for p, g in zip(pred_pair["initial_s1"], s0_gold_answers)) / 20.0
        lme_summary[arm_name] = {
            "latest_belief_judge_acc": round(sum(lat_j) / 20.0, 4),
            "latest_belief_pass": f"{sum(lat_j)}/20",
            "latest_token_f1": round(lat_f1, 4),
            "initial_session1_judge_acc": round(sum(init_j) / 20.0, 4),
            "initial_session1_pass": f"{sum(init_j)}/20",
            "initial_token_f1": round(init_f1, 4),
            "dual_horizon_combined_acc": round((sum(lat_j) + sum(init_j)) / 40.0, 4),
        }

    loc_blind = blind_contexts["locomo_conv30_19sessions_blind_context"]
    slices_10 = partition_locomo_into_10_slices(loc_blind)
    spk_a = loc_blind["speaker_a"]
    spk_b = loc_blind["speaker_b"]
    loc_short_hdr = f"Based on the multi-month conversation memory between {spk_a} and {spk_b}, answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"

    loc_win_prompts = []
    loc_win_slice_idx = []
    for sl_i, sl_obj in enumerate(slices_10):
        for w_txt in sl_obj["turn_windows"]:
            wp = (
                f"Read this dated conversation snippet between {spk_a} and {spk_b}.\n"
                f"Write 3 specific factual or date/time questions (naming `{spk_a}` or `{spk_b}`) and very concise 1-6 word answers.\n"
                f"Format strictly as:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nQ3: ...\nA3: ...\n\n{w_txt}"
            )
            loc_win_prompts.append([{"role": "user", "content": wp}])
            loc_win_slice_idx.append(sl_i)

    loc_win_outs = batched_cached_greedy_generate(model, tok, loc_win_prompts, batch_size=36, max_new_tokens=128, device=device)
    loc_slice_trajs: list[list[dict]] = [[] for _ in range(10)]
    for sl_i, wo in zip(loc_win_slice_idx, loc_win_outs):
        sl_doc = f"Conversation Segment:\n{slices_10[sl_i]['text']}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
        for q_s, a_s in parse_self_study_qa_pairs(wo["text"]):
            enc_it = _encode_distill_item(sl_doc + q_s, loc_short_hdr + q_s, a_s)
            if enc_it is not None:
                loc_slice_trajs[sl_i].append(enc_it)

    for sl_i in range(10):
        if not loc_slice_trajs[sl_i]:
            d_fb = slices_10[sl_i]["date_range"][0]
            sl_doc = f"Conversation Segment:\n{slices_10[sl_i]['text']}\n\nAnswer concisely:\n"
            fb = _encode_distill_item(sl_doc + f"When did slice {sl_i+1} begin?", loc_short_hdr + f"When did slice {sl_i+1} begin?", d_fb)
            if fb is not None:
                loc_slice_trajs[sl_i].append(fb)
        _populate_teacher_logits(loc_slice_trajs[sl_i], chunk_bsz=12)

    all_loc_seen = [it for s_l in loc_slice_trajs for it in s_l]

    origs_lf = []
    named_lf = []
    torch.manual_seed(601)
    torch.cuda.manual_seed(601)
    try:
        for p_s, b_l in targets_all:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=2, alpha=4.0)
            origs_lf.append((pm, an, b_l))
            setattr(pm, an, wm)
            named_lf.append((p_s, wm))
        pars_lf = [p for _n, w in named_lf for p in (w.adapter_a, w.adapter_b)]
        opt_lf = torch.optim.AdamW(pars_lf, lr=0.00045, weight_decay=0.01)
        for st in range(160):
            opt_lf.zero_grad(set_to_none=True)
            batch = [all_loc_seen[(st * 8 + j) % len(all_loc_seen)] for j in range(min(8, len(all_loc_seen)))]
            loss = _run_minibatch_distill_step(batch)
            loss.backward()
            del loss
            torch.nn.utils.clip_grad_norm_(pars_lf, 1.0)
            opt_lf.step()
        loc_fixed_r2_ad = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named_lf for ab in ("adapter_a", "adapter_b")}
    finally:
        for pm, an, bl in reversed(origs_lf):
            setattr(pm, an, bl)

    loc_decay_ad = None
    for sl_i in range(10):
        cur_s = loc_slice_trajs[sl_i]
        origs_ld = []
        named_ld = []
        torch.manual_seed(700 + sl_i)
        torch.cuda.manual_seed(700 + sl_i)
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=8, alpha=16.0)
                if loc_decay_ad is not None:
                    with torch.no_grad():
                        wm.adapter_a.copy_(loc_decay_ad[f"{p_s}.adapter_a"].to(device=device, dtype=torch.float32))
                        wm.adapter_b.copy_(loc_decay_ad[f"{p_s}.adapter_b"].to(device=device, dtype=torch.float32) * 0.78)
                origs_ld.append((pm, an, b_l))
                setattr(pm, an, wm)
                named_ld.append((p_s, wm))
            pars_ld = [p for _n, w in named_ld for p in (w.adapter_a, w.adapter_b)]
            opt_ld = torch.optim.AdamW(pars_ld, lr=0.00045, weight_decay=0.01)
            for st in range(24):
                opt_ld.zero_grad(set_to_none=True)
                batch = [cur_s[(st * 8 + j) % len(cur_s)] for j in range(min(8, len(cur_s)))]
                loss = _run_minibatch_distill_step(batch)
                loss.backward()
                del loss
                torch.nn.utils.clip_grad_norm_(pars_ld, 1.0)
                opt_ld.step()
            loc_decay_ad = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named_ld for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs_ld):
                setattr(pm, an, bl)

    loc_accum_ad = None
    loc_accum_rank = 0
    loc_accum_alpha = 0.0
    loc_accum_pos: list[int] = []
    torch.cuda.synchronize()
    t_loc_distill = time.perf_counter()
    for sl_i in range(10):
        cur_s = loc_slice_trajs[sl_i]
        rep_s = [it for prev in loc_slice_trajs[:sl_i] for it in prev]
        origs_le = []
        named_le = []
        torch.manual_seed(800 + sl_i)
        torch.cuda.manual_seed(800 + sl_i)
        try:
            for p_s, b_l in targets_all:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = loc_accum_ad[f"{p_s}.adapter_a"] if loc_accum_ad is not None else None
                pb = loc_accum_ad[f"{p_s}.adapter_b"] if loc_accum_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(
                    torch, nn, b_l, rank=4, alpha=8.0, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0
                )
                origs_le.append((pm, an, b_l))
                setattr(pm, an, wm)
                named_le.append((p_s, wm))
            pars_le = [p for _n, w in named_le for p in (w.adapter_a, w.adapter_b)]
            opt_le = torch.optim.AdamW(pars_le, lr=0.00048, weight_decay=0.01)
            for st in range(36):
                lr_c = 0.00048 * (1.0 - 0.80 * (st / 35.0))
                for pg in opt_le.param_groups:
                    pg["lr"] = lr_c
                opt_le.zero_grad(set_to_none=True)
                batch = [cur_s[(st * 8 + j) % len(cur_s)] for j in range(min(8, len(cur_s)))]
                loss = _run_minibatch_distill_step(batch)
                if rep_s and (st % 2 == 1):
                    rbatch = [rep_s[(st * 6 + j) % len(rep_s)] for j in range(min(6, len(rep_s)))]
                    loss = loss + 0.65 * _run_minibatch_distill_step(rbatch)
                loss.backward()
                del loss
                torch.nn.utils.clip_grad_norm_(pars_le, 1.0)
                opt_le.step()
            sl_ad = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named_le for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs_le):
                setattr(pm, an, bl)

        s_pos = int(slices_10[sl_i]["slice_pos"])
        if loc_accum_ad is None:
            loc_accum_ad = sl_ad
            loc_accum_rank = 4
            loc_accum_alpha = 8.0
            loc_accum_pos = [s_pos] * 4
        else:
            gr = append_adapter_rank_slice(
                loc_accum_ad, base_alpha=loc_accum_alpha, base_rank=loc_accum_rank,
                new_slice=sl_ad, slice_alpha=8.0, slice_rank=4,
                base_rank_positions=loc_accum_pos, slice_position=s_pos,
            )
            loc_accum_ad = gr["adapter"]
            loc_accum_rank = gr["rank"]
            loc_accum_alpha = gr["alpha"]
            loc_accum_pos = gr["rank_positions"]
    torch.cuda.synchronize()
    loc_distill_seconds = round(time.perf_counter() - t_loc_distill, 3)

    loc_save = Path(args.locomo_adapter_out).resolve()
    loc_save.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    buf_loc = io.BytesIO()
    torch.save(
        {
            "adapter": {k: v.detach().to(torch.bfloat16).cpu() for k, v in loc_accum_ad.items()},
            "rank": int(loc_accum_rank),
            "alpha": float(loc_accum_alpha),
            "rank_positions": list(loc_accum_pos),
        },
        buf_loc,
    )
    loc_bytes = buf_loc.getvalue()
    loc_save.write_bytes(loc_bytes)
    loc_pt_sha = _sha256_bytes(loc_bytes)

    loc_qas = oracles["locomo_conv30_81_oracles"]
    full_loc_doc = "\n\n".join(s["text"] for s in slices_10)
    all_loc_windows = [w for s in slices_10 for w in s["turn_windows"]]
    loc_rag_embs = _embed_texts_normalized(all_loc_windows)

    def _batch_eval_locomo_adapter(ad_dict: dict | None, rank_v: int) -> list[str]:
        prompts = [[{"role": "user", "content": loc_short_hdr + q["question"]}] for q in loc_qas]
        if ad_dict is None:
            outs = batched_cached_greedy_generate(model, tok, prompts, batch_size=27, max_new_tokens=36, device=device)
            return [o["text"] for o in outs]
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
            outs = batched_cached_greedy_generate(model, tok, prompts, batch_size=27, max_new_tokens=36, device=device)
            return [o["text"] for o in outs]
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    loc_preds = {
        "bare": _batch_eval_locomo_adapter(None, 0),
        "fixed_r2_lora": _batch_eval_locomo_adapter(loc_fixed_r2_ad, 2),
        "decay_r8_lora_2611_25235": _batch_eval_locomo_adapter(loc_decay_ad, 8),
        "ours_10slice_elastic_r40": _batch_eval_locomo_adapter(loc_accum_ad, 40),
    }

    rag_top2_prompts = []
    for q in loc_qas:
        qe = _embed_texts_normalized([q["question"]])[0]
        topk = torch.topk(torch.mv(loc_rag_embs, qe), k=min(2, len(all_loc_windows))).indices.tolist()
        ctx_r = "\n---\n".join(all_loc_windows[idx_w] for idx_w in sorted(topk))
        rag_top2_prompts.append([{"role": "user", "content": f"Retrieved Snippets:\n{ctx_r}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n{q['question']}"}])
    loc_preds["rag_top2_windows"] = [
        o["text"] for o in batched_cached_greedy_generate(model, tok, rag_top2_prompts, batch_size=27, max_new_tokens=36, device=device)
    ]

    torch.cuda.empty_cache()
    full_kv_prompts = [
        [{"role": "user", "content": f"Full Multi-Month Conversation:\n{full_loc_doc}\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n{q['question']}"}]
        for q in loc_qas
    ]
    loc_preds["full_11k_kv_oracle"] = [
        o["text"] for o in batched_cached_greedy_generate(model, tok, full_kv_prompts, batch_size=2, max_new_tokens=36, device=device)
    ]

    loc_q_strs = [q["question"] for q in loc_qas]
    loc_golds = [q["answer"] for q in loc_qas]
    loc_summary = {}
    for arm_nm, p_list in loc_preds.items():
        judged = _llm_equivalence_judge(loc_q_strs, loc_golds, p_list)
        f1_vals = [compute_token_f1_and_containment(p, g)["f1"] for p, g in zip(p_list, loc_golds)]
        by_cat = {}
        for cat_id, cat_lbl in ((1, "single_hop"), (2, "temporal"), (4, "multi_hop")):
            idxs = [i for i, q in enumerate(loc_qas) if q["category"] == cat_id]
            by_cat[cat_lbl] = round(sum(judged[i] for i in idxs) / float(max(len(idxs), 1)), 4)
        loc_summary[arm_nm] = {
            "overall_81_judge_acc": round(sum(judged) / 81.0, 4),
            "overall_81_pass": f"{sum(judged)}/81",
            "mean_token_f1": round(sum(f1_vals) / 81.0, 4),
            "by_category_judge_acc": by_cat,
        }

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError("Base model weights drifted")

    out_report = {
        "kind": "PUBLIC_LONGMEMEVAL_AND_LOCOMO_10SLICE_BLIND_REPORT",
        "gpu_summary": {k: v for k, v in selected_gpu.items() if k != "index"},
        "blind_isolation_manifest": bundle["manifest"],
        "longmemeval_iclr2025_knowledge_update_20histories": {
            "router_latest_accuracy": f"{lme_route_latest_ok}/20",
            "router_initial_s1_accuracy": f"{lme_route_init_ok}/20",
            "arms": lme_summary,
        },
        "locomo_acl2024_conv30_10slices_81blind_qas": {
            "num_chronological_slices": 10,
            "distill_10slice_gpu_seconds": loc_distill_seconds,
            "saved_r40_adapter_sha256": loc_pt_sha,
            "arms": loc_summary,
        },
    }
    Path(args.out_json).write_text(json.dumps(out_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
