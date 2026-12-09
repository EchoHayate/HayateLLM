from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def _select_idle_a100s_last(count: int = 2) -> list[dict]:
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
    return idle[-count:]


def _ensure_qwen3_30b_a3b_downloaded(dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    clean_env = {k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"}
    bases = [
        "https://www.modelscope.cn/models/Qwen/Qwen3-30B-A3B/resolve/master",
        "https://hf-mirror.com/Qwen/Qwen3-30B-A3B/resolve/main",
    ]
    meta_files = [
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.json",
        "model.safetensors.index.json",
    ]
    shards = [f"model-{i:05d}-of-00016.safetensors" for i in range(1, 17)]
    all_files = meta_files + shards

    def _fetch_one(fn: str) -> None:
        fp = dst_dir / fn
        min_sz = 100 * 1024 * 1024 if fn.endswith(".safetensors") else 32
        if fp.exists() and fp.stat().st_size >= min_sz:
            return
        for b in bases:
            tmp = dst_dir / f"{fn}.part"
            rc = subprocess.run(
                ["/usr/bin/curl", "-fsSL", "--retry", "4", "--connect-timeout", "25", "-o", str(tmp), f"{b}/{fn}"],
                env=clean_env,
                capture_output=True,
            ).returncode
            if rc == 0 and tmp.exists() and tmp.stat().st_size >= min_sz:
                tmp.replace(fp)
                return
            tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download {fn} for Qwen3-30B-A3B")

    for mf in meta_files:
        _fetch_one(mf)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_fetch_one, shards))


def _collect_moe_shared_attn_targets(model) -> list[tuple[str, object]]:
    targets = []
    for idx, layer in enumerate(model.model.layers):
        targets.append((f"model.layers.{idx}.self_attn.q_proj", layer.self_attn.q_proj))
        targets.append((f"model.layers.{idx}.self_attn.k_proj", layer.self_attn.k_proj))
        targets.append((f"model.layers.{idx}.self_attn.v_proj", layer.self_attn.v_proj))
        targets.append((f"model.layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj))
    return targets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--moe-model-dir", required=True)
    ap.add_argument("--judge-8b-path", required=True)
    ap.add_argument("--bge-model-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    gpus = _select_idle_a100s_last(count=2)
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{gpus[0]['index']},{gpus[1]['index']}"

    t_dl0 = time.monotonic()
    moe_dir = Path(args.moe_model_dir)
    _ensure_qwen3_30b_a3b_downloaded(moe_dir)
    dl_sec = round(time.monotonic() - t_dl0, 2)

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg

    import torch
    from torch import nn
    from torch.nn import functional
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        build_public_bbh_suite,
        score_bbh_prediction,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        exact_mcnemar_two_sided_p,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        parse_self_study_qa_pairs,
    )
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora import TemporalPositionalSliceRouter, append_adapter_rank_slice

    t0 = time.monotonic()
    tok = AutoTokenizer.from_pretrained(str(moe_dir), trust_remote_code=False, local_files_only=True)
    n_layers = 48
    max_memory = {0: "74GiB", 1: "74GiB"}
    dev_map = {"model.embed_tokens": 0, "model.norm": 1, "lm_head": 1}
    for l_i in range(n_layers):
        dev_map[f"model.layers.{l_i}"] = 0 if l_i < 24 else 1

    model = AutoModelForCausalLM.from_pretrained(
        str(moe_dir),
        torch_dtype=torch.bfloat16,
        device_map=dev_map,
        max_memory=max_memory,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    model.eval()
    model.requires_grad_(False)

    in_dev = torch.device("cuda:0")
    out_dev = torch.device("cuda:1")
    stop_set: set[int] = set()
    for src_e in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(src_e, list):
            stop_set.update(int(x) for x in src_e)
        elif isinstance(src_e, int):
            stop_set.add(int(src_e))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=out_dev)

    def _chat_ids(messages: list[dict]) -> list[int]:
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def _moe_greedy_gen(messages_list: list[list[dict]], batch_size: int = 16, max_new_tokens: int = 128) -> list[str]:
        results: list[str] = []
        model.config.use_cache = True
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [_chat_ids(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=in_dev)
            mask = torch.zeros((bsz, max_p), dtype=torch.long, device=in_dev)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=in_dev)
                mask[r_i, max_p - plen :] = 1
            pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1].to(out_dev), dim=-1)
            del out
            gen_cols = [nxt.cpu().tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_mask = mask
            for _st in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=in_dev)], dim=-1)
                step_pos = (cur_mask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st_out = model(
                    input_ids=nxt.to(in_dev).unsqueeze(-1),
                    attention_mask=cur_mask,
                    position_ids=step_pos,
                    past_key_values=pkv,
                    use_cache=True,
                    return_dict=True,
                )
                pkv = st_out.past_key_values
                nxt = torch.argmax(st_out.logits[:, -1].to(out_dev), dim=-1)
                del st_out
                gen_cols.append(nxt.cpu().tolist())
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

    targets_moe = _collect_moe_shared_attn_targets(model)

    def _train_moe_lora(pool: list[dict], rk: int, steps: int, lr_max: float, seed_v: int, parent_ad: dict | None = None, init_ad: dict | None = None, init_sc: float = 1.0) -> dict:
        origs, named = [], []
        torch.manual_seed(seed_v)
        torch.cuda.manual_seed_all(seed_v)
        model.config.use_cache = False
        try:
            for p_s, b_l in targets_moe:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                pa = parent_ad[f"{p_s}.adapter_a"] if parent_ad is not None else None
                pb = parent_ad[f"{p_s}.adapter_b"] if parent_ad is not None else None
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rk, alpha=2.0 * rk, frozen_parent_a=pa, frozen_parent_b=pb, parent_scale=2.0)
                if init_ad is not None:
                    with torch.no_grad():
                        wm.adapter_a.copy_(init_ad[f"{p_s}.adapter_a"].to(device=b_l.weight.device, dtype=torch.float32))
                        wm.adapter_b.copy_(init_ad[f"{p_s}.adapter_b"].to(device=b_l.weight.device, dtype=torch.float32) * init_sc)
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
                out = model(input_ids=inp, attention_mask=msk, use_cache=False, return_dict=True)
                ls = []
                for i, x in enumerate(batch):
                    sp0 = x["s_plen"] - 1
                    ssl = out.logits[i, sp0 : sp0 + x["alen"]].to(out_dev).float()
                    tsl = x["t_logits"].to(device=out_dev, dtype=torch.float32)
                    kl = functional.kl_div(functional.log_softmax(ssl, dim=-1), functional.log_softmax(tsl, dim=-1), log_target=True, reduction="batchmean")
                    ce = functional.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=out_dev))
                    ls.append(1.1 * kl + 0.9 * ce)
                torch.stack(ls).mean().backward()
                for p in pars:
                    if p.grad is not None:
                        torch.nn.utils.clip_grad_norm_([p], 1.0)
                opt.step()
            return {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    def _with_moe_ad(ad_d: dict | None, rk: int, fn):
        if ad_d is None:
            return fn()
        origs = []
        try:
            for p_s, b_l in targets_moe:
                pp, an = p_s.rsplit(".", 1)
                pm = model.get_submodule(pp)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rk, alpha=2.0 * rk)
                with torch.no_grad():
                    wm.adapter_a.copy_(ad_d[f"{p_s}.adapter_a"].to(device=b_l.weight.device, dtype=torch.float32))
                    wm.adapter_b.copy_(ad_d[f"{p_s}.adapter_b"].to(device=b_l.weight.device, dtype=torch.float32))
                wm.requires_grad_(False)
                wm.eval()
                origs.append((pm, an, b_l))
                setattr(pm, an, wm)
            return fn()
        finally:
            for pm, an, bl in reversed(origs):
                setattr(pm, an, bl)

    bbh = build_public_bbh_suite(seed=2026)
    long_m_fn = lambda q: [{"role": "user", "content": f"{bbh['long_prefix_text']}\n\n--- Current Task ---\nQ: {q}\nA:"}]
    short_m_fn = lambda q: [{"role": "user", "content": f"Solve this symbolic reasoning task step-by-step with a `TRACE:` line first.\nQ: {q}\nA:"}]

    short_test_120 = [short_m_fn(it["question"]) for it in bbh["test_items"]]
    long_test_120 = [long_m_fn(it["question"]) for it in bbh["test_items"]]

    bbh_base_outs = _moe_greedy_gen(short_test_120, batch_size=24, max_new_tokens=128)
    bbh_full_outs = _moe_greedy_gen(long_test_120, batch_size=12, max_new_tokens=128)
    bbh_base_bool = [score_bbh_prediction(t, it["answer"]) for t, it in zip(bbh_base_outs, bbh["test_items"])]
    bbh_full_bool = [score_bbh_prediction(t, it["answer"]) for t, it in zip(bbh_full_outs, bbh["test_items"])]

    unl_outs = _moe_greedy_gen([long_m_fn(u["question"]) for u in bbh["train_unlabeled"]], batch_size=12, max_new_tokens=128)
    bbh_pool = []
    for ex in bbh["exemplars"]:
        others = [e for e in bbh["exemplars"] if e["id"] != ex["id"]]
        loo_hdr = "\n".join([bbh["long_prefix_text"].split("\n--- Exemplar")[0]] + [f"\n--- Exemplar {e['id']} ({e['subtask']}) ---\nQ: {e['question']}\nA:\n{e['cot_target']}" for e in others])
        lp = _chat_ids([{"role": "user", "content": f"{loo_hdr}\n\n--- Current Task ---\nQ: {ex['question']}\nA:"}])
        sp = _chat_ids(short_m_fn(ex["question"]))
        at = [int(x) for x in tok.encode(ex["cot_target"], add_special_tokens=False)] + [primary_eos]
        bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})
    for u_it, ut in zip(bbh["train_unlabeled"], unl_outs):
        if "FINAL_ANSWER:" not in ut:
            continue
        lp = _chat_ids(long_m_fn(u_it["question"]))
        sp = _chat_ids(short_m_fn(u_it["question"]))
        at = [int(x) for x in tok.encode(ut.strip(), add_special_tokens=False)] + [primary_eos]
        if len(at) <= 140:
            bbh_pool.append({"l_full": (lp + at)[:-1], "l_plen": len(lp), "s_full": (sp + at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at})

    with torch.no_grad():
        for x in bbh_pool:
            inp = torch.tensor([x["l_full"]], dtype=torch.long, device=in_dev)
            out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
            x["t_logits"] = out.logits[0, x["l_plen"] - 1 : x["l_plen"] - 1 + x["alen"]].detach().to(torch.bfloat16).cpu().clone()
            del out, inp

    ad_bbh_moe = _train_moe_lora(bbh_pool, rk=8, steps=140, lr_max=4.5e-4, seed_v=2026)
    bbh_lora_outs = _with_moe_ad(ad_bbh_moe, 8, lambda: _moe_greedy_gen(short_test_120, batch_size=24, max_new_tokens=128))
    bbh_lora_bool = [score_bbh_prediction(t, it["answer"]) for t, it in zip(bbh_lora_outs, bbh["test_items"])]
    moe_r8_mib = round((sum(t.numel() for t in ad_bbh_moe.values()) * 2) / (1024.0 * 1024.0), 2)
    kv_per_tok_moe = 48 * 2 * 4 * 128 * 2
    bbh_pref_toks = len(_chat_ids(long_test_120[0])) - len(_chat_ids(short_test_120[0]))
    bbh_full_kv_mib = round((bbh_pref_toks * kv_per_tok_moe) / (1024.0 * 1024.0), 2)

    bge_tok = AutoTokenizer.from_pretrained(args.bge_model_path, trust_remote_code=False, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(args.bge_model_path, torch_dtype=torch.float16, trust_remote_code=False, local_files_only=True).to(in_dev)
    bge_mod.eval()

    @torch.no_grad()
    def _bge_enc(texts: list[str], is_q: bool = False) -> torch.Tensor:
        pf = "Represent this sentence for searching relevant passages: " if is_q else ""
        enc = bge_tok([pf + t for t in texts], padding=True, truncation=True, max_length=512, return_tensors="pt").to(in_dev)
        return functional.normalize(bge_mod(**enc).last_hidden_state[:, 0].float(), p=2, dim=-1)

    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    blind_20 = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"][:20]
    ora_20 = bundle["sealed_oracles"]["longmemeval_ku78_oracles"][:20]

    def _fmt_s(sess: dict) -> str:
        lns = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
        for m in sess["turns"]:
            lns.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}")
        return "\n".join(lns)

    lme_short = "Based on our personal chat history, answer concisely in 1-8 words and end with `FINAL_ANSWER: <concise_answer>`:\n"
    emb_w = model.model.embed_tokens.weight
    hidden_sz = int(emb_w.shape[1])
    router = TemporalPositionalSliceRouter(hidden_size=hidden_sz, slice_positions=[1, 2], proj_dim=64, pe_dim=32).to(in_dev)
    r_pairs = []
    for gn in ["my count", "my preference", "my schedule", "my target"]:
        for te in ["Originally before my update, what was {g}?", "Thinking back to our first chat, what was {g}?"]:
            r_pairs.append((te.format(g=gn), 0))
        for tc in ["What is {g}?", "How many or what is {g} right now?"]:
            r_pairs.append((tc.format(g=gn), 1))
    enc_r = [(functional.embedding(torch.tensor(_chat_ids([{"role": "user", "content": lme_short + qt}]), dtype=torch.long, device=in_dev), emb_w).float(), lb) for qt, lb in r_pairs]
    mrl = max(e.shape[0] for e, _ in enc_r)
    pe = torch.zeros(len(enc_r), mrl, hidden_sz, dtype=torch.float32, device=in_dev)
    pm = torch.zeros(len(enc_r), mrl, dtype=torch.bool, device=in_dev)
    yr = torch.tensor([l for _, l in enc_r], dtype=torch.long, device=in_dev)
    for ir, (e, _) in enumerate(enc_r):
        pe[ir, :e.shape[0]] = e
        pm[ir, :e.shape[0]] = True
    optr = torch.optim.AdamW(router.parameters(), lr=0.002)
    router.train()
    for _ in range(80):
        optr.zero_grad(set_to_none=True)
        functional.cross_entropy(router.forward_logits(pe, attention_mask=pm), yr).backward()
        optr.step()
    router.eval()

    ex_ps, ex_m = [], []
    for li, hit in enumerate(blind_20):
        for si, sess in enumerate(hit["sessions"]):
            ts = sess["turns"]
            for ti in range(0, len(ts), 2):
                um = ts[ti]["content"] if ti < len(ts) else ""
                am = ts[ti+1]["content"] if (ti+1) < len(ts) else ""
                ex_ps.append([{"role": "user", "content": f"Read this dated chat snippet (Date: {sess['date']}). Write 2 specific first-person questions ('I'/'my') and concise answers:\nQ1: ...\nA1: ...\nQ2: ...\nA2: ...\nOtherwise NONE.\n\nUser: {um}\nAssistant: {am[:400]}"}])
                ex_m.append((li, si))
    ex_outs = _moe_greedy_gen(ex_ps, batch_size=24, max_new_tokens=96)
    qmap: dict[tuple[int, int], list[tuple[str, str]]] = {}
    for mk, et in zip(ex_m, ex_outs):
        qmap.setdefault(mk, []).extend(parse_self_study_qa_pairs(et))

    lme_rows = []
    for li, (hit, orc) in enumerate(zip(blind_20, ora_20)):
        s0_t, s1_t = _fmt_s(hit["sessions"][0]), _fmt_s(hit["sessions"][1])
        d0, d1 = hit["sessions"][0]["date"], hit["sessions"][1]["date"]
        q0 = qmap.get((li, 0), [])[:10] or [("What date was Session 1?", d0)]
        q1 = qmap.get((li, 1), [])[:10] or [("What date was Session 2?", d1)]
        doc0 = f"Chat Session 1 ({d0}):\n{s0_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        doc01 = f"Chronological Chat History (Session 1 on {d0}, Session 2 on {d1}; Session 2 overrides outdated counts/states):\n{s0_t}\n\n{s1_t}\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n"
        re_o = _moe_greedy_gen([[{"role": "user", "content": doc01 + qt}] for qt, _ in q0], batch_size=10, max_new_tokens=48)

        def _ep(ls, ss, ans):
            af = f"FINAL_ANSWER: {ans.strip()}"
            lp, sp = _chat_ids([{"role": "user", "content": ls}]), _chat_ids([{"role": "user", "content": ss}])
            at = [int(x) for x in tok.encode(af, add_special_tokens=False)] + [primary_eos]
            return {"l_full": (lp+at)[:-1], "l_plen": len(lp), "s_full": (sp+at)[:-1], "s_plen": len(sp), "alen": len(at), "t_ids": at} if (at and len(at)<=48) else None

        tr1 = [it for qm, am in q0 for it in [_ep(doc0+qm, lme_short+qm, am)] if it]
        tr2 = [it for qm, am in q1 for it in [_ep(doc01+qm, lme_short+qm, am)] if it]
        for (qm, _), ro in zip(q0, re_o):
            it = _ep(doc01+qm, lme_short+qm, extract_final_short_answer(ro))
            if it:
                tr2.append(it)
        with torch.no_grad():
            for x in tr1 + tr2:
                inp = torch.tensor([x["l_full"]], dtype=torch.long, device=in_dev)
                out = model(input_ids=inp, attention_mask=torch.ones_like(inp), use_cache=False, return_dict=True)
                x["t_logits"] = out.logits[0, x["l_plen"]-1 : x["l_plen"]-1+x["alen"]].detach().to(torch.bfloat16).cpu().clone()
                del out, inp

        sl1 = _train_moe_lora(tr1, 8, 22, 5e-4, 6100+li)
        sl2 = _train_moe_lora(tr2, 8, 26, 5e-4, 6200+li, parent_ad=sl1)
        m12 = append_adapter_rank_slice(sl1, base_alpha=16.0, base_rank=8, new_slice=sl2, slice_alpha=16.0, slice_rank=8, base_rank_positions=[1]*8, slice_position=2)
        ds1 = _train_moe_lora(tr1[:len(q0)], 8, 18, 5e-4, 6300+li)
        dfin = _train_moe_lora(tr2[:len(q1)], 8, 22, 5e-4, 6400+li, init_ad=ds1, init_sc=0.35)

        qlat = orc["question"]
        qinit = f"Before my later update, originally {qlat[0].lower() + qlat[1:]}"
        chks = [f"[Date: {s['date']}]\nUser: {s['turns'][ti]['content']}\nAssistant: {s['turns'][ti+1]['content'] if ti+1<len(s['turns']) else ''}" for s in hit["sessions"] for ti in range(0, len(s["turns"]), 2)]
        ce = _bge_enc(chks, is_q=False)
        qe = _bge_enc([qlat, qinit], is_q=True)
        t2_l = sorted(torch.topk((qe[0:1] @ ce.t())[0], k=min(2, len(chks))).indices.tolist())
        t2_i = sorted(torch.topk((qe[1:2] @ ce.t())[0], k=min(2, len(chks))).indices.tolist())

        ctx_o = _moe_greedy_gen([
            [{"role": "user", "content": f"Based ONLY on Session 1 ({d0}) below, answer concisely ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_t}\n\nQuestion: {qlat}"}],
            [{"role": "user", "content": lme_short + qlat}],
            [{"role": "user", "content": f"Retrieved Chronological Snippets:\n" + "\n---\n".join(chks[i] for i in t2_l) + f"\n\n{lme_short}{qlat}"}],
            [{"role": "user", "content": f"Retrieved Chronological Snippets:\n" + "\n---\n".join(chks[i] for i in t2_i) + f"\n\n{lme_short}{qinit}"}],
            [{"role": "user", "content": doc01 + qlat}],
            [{"role": "user", "content": doc01 + qinit}],
        ], batch_size=2, max_new_tokens=48)

        dec_o = _with_moe_ad(dfin, 8, lambda: _moe_greedy_gen([[{"role": "user", "content": lme_short + qlat}], [{"role": "user", "content": lme_short + qinit}]], batch_size=2, max_new_tokens=48))
        p_lat, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short + qlat}]), emb_w)
        p_ini, _ = router.predict_max_pos_from_token_ids(_chat_ids([{"role": "user", "content": lme_short + qinit}]), emb_w)

        pos_t = torch.tensor(m12["rank_positions"], dtype=torch.long)
        ours_o = []
        for pp_v, qu in ((p_lat, qlat), (p_ini, qinit)):
            cols = torch.nonzero(pos_t <= int(pp_v), as_tuple=False).view(-1)
            sub_ad = {f"{ps}.adapter_a": m12["adapter"][f"{ps}.adapter_a"][cols] for ps, _ in targets_moe}
            for ps, _ in targets_moe:
                sub_ad[f"{ps}.adapter_b"] = m12["adapter"][f"{ps}.adapter_b"][:, cols]
            ours_o.append(_with_moe_ad(sub_ad, int(cols.numel()), lambda q_c=qu: _moe_greedy_gen([[{"role": "user", "content": lme_short + q_c}]], batch_size=1, max_new_tokens=48)[0]))

        lme_rows.append({
            "has_s1": bool(orc["has_session1_prior_belief"]),
            "q_lat": qlat,
            "q_init": qinit,
            "gold_lat": orc["latest_answer"],
            "gold_s1": extract_final_short_answer(ctx_o[0]),
            "preds": {
                "bare": {"lat": ctx_o[1], "init": ctx_o[1]},
                "bge_large_top2": {"lat": ctx_o[2], "init": ctx_o[3]},
                "decay_lora_r8": {"lat": dec_o[0], "init": dec_o[1]},
                "hitep_moe_sliced": {"lat": ours_o[0], "init": ours_o[1]},
                "full_kv": {"lat": ctx_o[4], "init": ctx_o[5]},
            },
        })
        del sl1, sl2, m12, ds1, dfin
        torch.cuda.empty_cache()

    del model, bge_mod
    gc.collect()
    torch.cuda.empty_cache()

    j_tok = AutoTokenizer.from_pretrained(args.judge_8b_path, trust_remote_code=False, local_files_only=True)
    j_mod = AutoModelForCausalLM.from_pretrained(args.judge_8b_path, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True).to(in_dev)
    j_mod.eval()
    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import batched_cached_greedy_generate

    def _jb(qs, gs, ps):
        ms = [[{"role": "user", "content": f"Judge whether Candidate Answer is factually equivalent to Gold Answer.\nQuestion: {q}\nGold Answer: {g}\nCandidate Answer: {extract_final_short_answer(p)}\nOutput ONLY `VERDICT: YES` or `VERDICT: NO`."}] for q, g, p in zip(qs, gs, ps)]
        outs = batched_cached_greedy_generate(j_mod, j_tok, ms, batch_size=20, max_new_tokens=16, device=in_dev)
        return ["VERDICT: YES" in o["text"].upper() for o in outs]

    s1_sub = [r for r in lme_rows if r["has_s1"]]
    lme_arms = {}
    for arm in ("bare", "bge_large_top2", "decay_lora_r8", "hitep_moe_sliced", "full_kv"):
        lj = _jb([r["q_lat"] for r in lme_rows], [r["gold_lat"] for r in lme_rows], [r["preds"][arm]["lat"] for r in lme_rows])
        ij = _jb([r["q_init"] for r in s1_sub], [r["gold_s1"] for r in s1_sub], [r["preds"][arm]["init"] for r in s1_sub])
        lme_arms[arm] = {
            "latest_20_pass": f"{sum(lj)}/20",
            "latest_20_acc": round(sum(lj) / 20.0, 4),
            "init_s1_pass": f"{sum(ij)}/{len(s1_sub)}",
            "init_s1_acc": round(sum(ij) / float(len(s1_sub)), 4),
            "combined_acc": round((sum(lj) + sum(ij)) / float(20 + len(s1_sub)), 4),
        }

    rep = {
        "kind": "QWEN3_30B_A3B_MOE_128EXPERT_SCALING_REPORT",
        "model_architecture": "Qwen3MoeForCausalLM (30.5B total params, 3.3B active/token, 48 layers, 128 routed experts, top-8 routing)",
        "lora_attachment": "Shared Attention Only (q_proj, k_proj, v_proj, o_proj; all 128 routed FFN experts per layer 100% frozen)",
        "download_seconds": dl_sec,
        "eval_elapsed_seconds": round(time.monotonic() - t0, 2),
        "bbh_n120_symbolic_reasoning": {
            "0_shot_base_pass": f"{sum(bbh_base_bool)}/120",
            "0_shot_base_acc": round(sum(bbh_base_bool) / 120.0, 4),
            "12_shot_full_kv_pass": f"{sum(bbh_full_bool)}/120",
            "12_shot_full_kv_acc": round(sum(bbh_full_bool) / 120.0, 4),
            "full_kv_prefix_mib": bbh_full_kv_mib,
            "hitep_moe_shared_attn_r8_pass": f"{sum(bbh_lora_bool)}/120",
            "hitep_moe_shared_attn_r8_acc": round(sum(bbh_lora_bool) / 120.0, 4),
            "moe_lora_r8_mib": moe_r8_mib,
            "compression_vs_full_kv": round(bbh_full_kv_mib / moe_r8_mib, 2),
            "mcnemar_lora_vs_base": exact_mcnemar_two_sided_p(bbh_lora_bool, bbh_base_bool),
        },
        "longmemeval_ku20_moe_temporal_override": lme_arms,
    }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", "utf-8")


if __name__ == "__main__":
    main()
