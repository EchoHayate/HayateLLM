from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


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
    parser.add_argument("--qwen-model-path", required=True)
    parser.add_argument("--llama-model-path", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    gpu = _select_idle_a100()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu["index"])

    repo_root = Path(args.repo_root).resolve()
    sys.path.insert(0, str(repo_root))

    import gc
    import torch
    from torch.nn import functional
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from experiments.cross_domain_prefix_lora.public_bbh_and_kv_compression_study import (
        batched_cached_greedy_generate,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
    )

    torch.cuda.init()
    device = torch.device("cuda:0")
    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_ku78_full")
    blind_list = bundle["blind_contexts"]["longmemeval_ku78_blind_contexts"]
    oracle_list = bundle["sealed_oracles"]["longmemeval_ku78_oracles"]

    def _run_rag_top2_for_model(m_path: str) -> tuple[list[dict], float]:
        tok = AutoTokenizer.from_pretrained(m_path, trust_remote_code=False, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            m_path, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True
        ).to(device)
        model.eval()
        is_qwen3 = "qwen3" in str(getattr(model.config, "model_type", "")).lower()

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
        emb_w = model.model.embed_tokens.weight

        def _chat_ids(messages: list[dict]) -> list[int]:
            kw = {"enable_thinking": False} if is_qwen3 else {}
            pids = tok.apply_chat_template(messages, tokenize=True, truncation=False, add_generation_prompt=True, **kw)
            if hasattr(pids, "get") and "input_ids" in pids:
                pids = pids["input_ids"]
            return [int(x) for x in pids]

        @torch.no_grad()
        def _embed_norm(texts: list[str]) -> torch.Tensor:
            vecs = []
            for t_s in texts:
                ids = tok.encode(t_s, add_special_tokens=False)[:1024] or [pad_id]
                em = functional.embedding(torch.tensor(ids, dtype=torch.long, device=device), emb_w).float()
                v = em.mean(dim=0)
                vecs.append(v / torch.clamp(v.norm(), min=1e-6))
            return torch.stack(vecs, dim=0)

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

        lat_prompts = []
        init_prompts = []
        s0_gold_prompts = []
        prompt_tok_lens = []

        for h_item, orc in zip(blind_list, oracle_list):
            d0 = h_item["sessions"][0]["date"]
            d1 = h_item["sessions"][1]["date"]
            s0_txt = _format_lme_session(h_item["sessions"][0])
            rag_chunks = []
            for sess in h_item["sessions"]:
                turns = sess["turns"]
                for t_i in range(0, len(turns), 2):
                    u_m = turns[t_i]["content"] if t_i < len(turns) else ""
                    a_m = turns[t_i + 1]["content"] if (t_i + 1) < len(turns) else ""
                    rag_chunks.append(f"[Date: {sess['date']}]\nUser: {u_m}\nAssistant: {a_m}")
            c_embs = _embed_norm(rag_chunks)
            q_lat = orc["question"]
            q_init = f"As of our earlier session on {d0} (before {d1}), {q_lat[0].lower() + q_lat[1:] if len(q_lat) > 1 else q_lat}"
            q_embs = _embed_norm([q_lat, q_init])

            t2_lat = sorted(torch.topk(torch.mv(c_embs, q_embs[0]), k=min(2, len(rag_chunks))).indices.tolist())
            t2_init = sorted(torch.topk(torch.mv(c_embs, q_embs[1]), k=min(2, len(rag_chunks))).indices.tolist())

            ctx_lat = "\n---\n".join(rag_chunks[idx] for idx in t2_lat)
            ctx_init = "\n---\n".join(rag_chunks[idx] for idx in t2_init)
            p_lat_str = (
                f"Retrieved Chronological Snippets (later dates override outdated earlier counts/states):\n{ctx_lat}\n\n"
                f"Answer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_lat}"
            )
            p_init_str = (
                f"Retrieved Chronological Snippets:\n{ctx_init}\n\n"
                f"Answer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{q_init}"
            )
            prompt_tok_lens.append(len(_chat_ids([{"role": "user", "content": p_lat_str}])))
            lat_prompts.append([{"role": "user", "content": p_lat_str}])
            init_prompts.append([{"role": "user", "content": p_init_str}])
            s0_gold_prompts.append(
                [{"role": "user", "content": f"Based ONLY on Session 1 ({d0}) below, answer concisely on one line ending with `FINAL_ANSWER: <concise_answer>`.\n\n{s0_txt}\n\nQuestion: {q_lat}"}]
            )

        lat_outs = _greedy_gen(lat_prompts, batch_size=16, max_new_tokens=48)
        init_outs = _greedy_gen(init_prompts, batch_size=16, max_new_tokens=48)
        s0_golds = [extract_final_short_answer(t) for t in _greedy_gen(s0_gold_prompts, batch_size=8, max_new_tokens=48)]

        rows = []
        for h_item, orc, lo, io_t, sg in zip(blind_list, oracle_list, lat_outs, init_outs, s0_golds):
            rows.append({
                "id": orc["id"],
                "has_s1_prior": bool(orc["has_session1_prior_belief"]),
                "question_latest": orc["question"],
                "question_init": f"As of Session 1 ({h_item['sessions'][0]['date']}), {orc['question']}",
                "gold_latest": orc["latest_answer"],
                "gold_s1": sg,
                "pred_latest": lo,
                "pred_init": io_t,
            })
        avg_tok = round(sum(prompt_tok_lens) / float(len(prompt_tok_lens)), 1)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        return rows, avg_tok

    llama_rows, llama_avg_tok = _run_rag_top2_for_model(args.llama_model_path)
    qwen_rows, qwen_avg_tok = _run_rag_top2_for_model(args.qwen_model_path)

    j_tok = AutoTokenizer.from_pretrained(args.qwen_model_path, trust_remote_code=False, local_files_only=True)
    j_mod = AutoModelForCausalLM.from_pretrained(
        args.qwen_model_path, torch_dtype=torch.bfloat16, trust_remote_code=False, local_files_only=True, low_cpu_mem_usage=True
    ).to(device)
    j_mod.eval()

    def _judge(rows: list[dict], avg_tok: float) -> dict:
        def _jb(qs, gs, ps):
            prompts = []
            for q_s, g_s, p_s in zip(qs, gs, ps):
                cand = extract_final_short_answer(p_s)
                jp = (
                    "Judge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
                    "(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\n"
                    f"Question: {q_s}\nGold Answer: {g_s}\nCandidate Answer: {cand}\n"
                    "Output ONLY `VERDICT: YES` or `VERDICT: NO`."
                )
                prompts.append([{"role": "user", "content": jp}])
            outs = batched_cached_greedy_generate(j_mod, j_tok, prompts, batch_size=40, max_new_tokens=16, device=device)
            return ["VERDICT: YES" in o["text"].upper() for o in outs]

        s1_r = [r for r in rows if r["has_s1_prior"]]
        lat_j = _jb([r["question_latest"] for r in rows], [r["gold_latest"] for r in rows], [r["pred_latest"] for r in rows])
        s1_j = _jb([r["question_init"] for r in s1_r], [r["gold_s1"] for r in s1_r], [r["pred_init"] for r in s1_r])
        lat_f1 = sum(compute_token_f1_and_containment(r["pred_latest"], r["gold_latest"])["f1"] for r in rows) / 78.0
        s1_f1 = sum(compute_token_f1_and_containment(r["pred_init"], r["gold_s1"])["f1"] for r in s1_r) / 70.0
        return {
            "avg_rag_top2_prompt_tokens": avg_tok,
            "latest_78_pass": f"{sum(lat_j)}/78",
            "latest_78_acc": round(sum(lat_j) / 78.0, 4),
            "latest_78_token_f1": round(lat_f1, 4),
            "initial_s1_70_pass": f"{sum(s1_j)}/70",
            "initial_s1_70_acc": round(sum(s1_j) / 70.0, 4),
            "initial_s1_70_token_f1": round(s1_f1, 4),
            "combined_148_pass": f"{sum(lat_j) + sum(s1_j)}/148",
            "combined_148_acc": round((sum(lat_j) + sum(s1_j)) / 148.0, 4),
        }

    rep = {
        "kind": "LONGMEMEVAL_KU78_RAG_TOP2_TIMESTAMPED_SUPPLEMENT",
        "gpu_summary": {k: v for k, v in gpu.items() if k != "index"},
        "models": {
            "Meta-Llama-3.1-8B-Instruct": _judge(llama_rows, llama_avg_tok),
            "Qwen3-8B": _judge(qwen_rows, qwen_avg_tok),
        },
    }
    Path(args.out_json).write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
