from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import socket
import statistics
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F


LN2 = math.log(2.0)


def _pick_free_port() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return str(s.getsockname()[1])


def _setup_imports(repo_root: Path) -> None:
    for p in (repo_root, repo_root / "experiments/lora_necessity"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _load_hf_8b(model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(dev)
    model.eval()
    model.requires_grad_(False)

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=dev)

    def chat_ids(messages: list[dict[str, str]]) -> list[int]:
        pids = tok.apply_chat_template(
            messages, tokenize=True, truncation=False, add_generation_prompt=True, enable_thinking=False
        )
        if hasattr(pids, "get") and "input_ids" in pids:
            pids = pids["input_ids"]
        return [int(x) for x in pids]

    @torch.no_grad()
    def batch_gen(
        messages_list: list[list[dict[str, str]]],
        batch_size: int = 16,
        max_new_tokens: int = 48,
    ) -> tuple[list[str], float]:
        if not messages_list:
            return [], 0.0
        results: list[str] = []
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        model.config.use_cache = True
        for off in range(0, len(messages_list), batch_size):
            chunk = messages_list[off : off + batch_size]
            p_lists = [chat_ids(m) for m in chunk]
            max_p = max(len(p) for p in p_lists)
            bsz = len(chunk)
            inp = torch.full((bsz, max_p), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((bsz, max_p), dtype=torch.long, device=dev)
            for r_i, p_ids in enumerate(p_lists):
                plen = len(p_ids)
                inp[r_i, max_p - plen :] = torch.tensor(p_ids, dtype=torch.long, device=dev)
                msk[r_i, max_p - plen :] = 1
            pos = (msk.cumsum(dim=-1) - 1).clamp(min=0)
            out = model(input_ids=inp, attention_mask=msk, position_ids=pos, use_cache=True, logits_to_keep=1, return_dict=True)
            pkv = out.past_key_values
            nxt = torch.argmax(out.logits[:, -1], dim=-1)
            del out
            cols = [nxt.tolist()]
            fin = torch.isin(nxt, stop_tensor)
            cur_m = msk
            for _ in range(max_new_tokens - 1):
                if bool(fin.all()):
                    break
                cur_m = torch.cat([cur_m, torch.ones((bsz, 1), dtype=torch.long, device=dev)], dim=-1)
                sp = (cur_m.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                st = model(
                    input_ids=nxt.unsqueeze(-1),
                    attention_mask=cur_m,
                    position_ids=sp,
                    past_key_values=pkv,
                    use_cache=True,
                    return_dict=True,
                )
                pkv = st.past_key_values
                nxt = torch.argmax(st.logits[:, -1], dim=-1)
                del st
                cols.append(nxt.tolist())
                fin = fin | torch.isin(nxt, stop_tensor)
            del pkv, inp, msk, cur_m
            for r_i in range(bsz):
                t_out = []
                for c in cols:
                    if c[r_i] in stop_set:
                        break
                    t_out.append(c[r_i])
                results.append(tok.decode(t_out, skip_special_tokens=True).strip())
        torch.cuda.synchronize(dev)
        return results, time.perf_counter() - t0

    return dev, tok, model, pad_id, primary_eos, chat_ids, batch_gen


# =============================================================================
# EXPERIMENT 1: Variable-Size Joint Linear LoRA vs Elastic Top-K Sparse Memory
#               Weight Bank on Unseen 2-Hop Relay & Capacity Scaling (S/M/L/XL)
# =============================================================================


def _build_two_hop_suite(scale_kind: str) -> tuple[list[tuple[str, str, list[tuple[str, str]]]], list[tuple[str, str]], list[tuple[str, str, str]]]:
    """Build strictly 0-prior multi-module corpus:
      - `standard_6mod_48facts`: Exact 6-module (48 atomic facts, 24 unseen 2-hop chains) from Problem B!
      - `highload_18mod_180facts`: 3.75x denser 18-module corpus (180 high-entropy atomic facts, 60 1-hop + 30 unseen 2-hop chains)
        testing capacity inflection as fact count scales up!
    Crucially, training ONLY ever sees single-hop atomic facts; 2-hop questions are 100% unseen at train time!
    """
    if scale_kind == "standard_6mod_48facts":
        people = ["Elena Vance", "Marcus Thorne", "Sora Takahashi", "Liam OConnor", "Priya Nair", "Henrik Lind", "Nadia Kouri", "Tomas Vega"]
        roles = ["KESTREL-4", "ORION-9", "LYRA-2", "DRACO-7", "VELA-5", "CYGNUS-8", "CORVUS-3", "HYDRA-6"]
        pins = ["8392", "4716", "9205", "6184", "3529", "7461", "2843", "5917"]

        services = ["Chronos-Auth", "Aegis-Ledger", "Helios-Queue", "Zephyr-Cache", "Titan-Index", "Nyx-Gateway", "Boreas-Sync", "Atlas-Router"]
        shards = ["COBALT-7", "AMBER-3", "QUARTZ-9", "ONYX-5", "JADE-2", "TOPAZ-8", "BERYL-4", "OPAL-6"]
        ports = ["19440", "28310", "37520", "46190", "52840", "61370", "43920", "57260"]

        compounds = ["Nexavirin", "Talozepam", "Corvaline", "Zephromycin", "Lumivastin", "Brevitaxel", "Orixaban", "Pralidox"]
        classes = ["SIGMA-3", "DELTA-8", "KAPPA-5", "THETA-2", "OMEGA-7", "EPSILON-4", "ZETA-9", "LAMBDA-6"]
        antidotes = ["Thaloxime-B", "Folinic-V9", "Glucarpid-K", "Idaruciz-M", "Andexanet-Q", "Sugammad-R", "Protamine-Z", "Deferox-H"]

        modules = [
            (
                "B0_Personnel_Roles",
                "\n".join(f"- Engineer {p} holds primary security role `{r}`." for p, r in zip(people, roles)),
                [
                    (f"What is the primary security role of Engineer {p}?", f"Engineer {p} holds primary security role {r}.")
                    for p, r in zip(people, roles)
                ]
                + [(f"Lookup Engineer {p}'s security role:", f" Engineer {p} holds primary security role {r}.") for p, r in zip(people, roles)],
            ),
            (
                "B1_Role_VaultPINs",
                "\n".join(f"- Security role `{r}` uses master vault PIN `{pin}`." for r, pin in zip(roles, pins)),
                [
                    (f"What master vault PIN does security role {r} use?", f"Security role {r} uses master vault PIN {pin}.")
                    for r, pin in zip(roles, pins)
                ]
                + [(f"Lookup master vault PIN for security role {r}:", f"Security role {r} uses master vault PIN {pin}.") for r, pin in zip(roles, pins)],
            ),
            (
                "B2_Service_Shards",
                "\n".join(f"- Microservice {s} is hosted on mesh shard `{sh}`." for s, sh in zip(services, shards)),
                [
                    (f"Which mesh shard hosts microservice {s}?", f"Microservice {s} is hosted on mesh shard {sh}.")
                    for s, sh in zip(services, shards)
                ]
                + [(f"Lookup mesh shard for microservice {s}:", f"Microservice {s} is hosted on mesh shard {sh}.") for s, sh in zip(services, shards)],
            ),
            (
                "B3_Shard_Ports",
                "\n".join(f"- Mesh shard `{sh}` fails over to emergency TCP port `{pt}`." for sh, pt in zip(shards, ports)),
                [
                    (f"What emergency failover TCP port does mesh shard {sh} use?", f"Mesh shard {sh} fails over to emergency TCP port {pt}.")
                    for sh, pt in zip(shards, ports)
                ]
                + [(f"Lookup emergency TCP port for mesh shard {sh}:", f"Mesh shard {sh} fails over to emergency TCP port {pt}.") for sh, pt in zip(shards, ports)],
            ),
            (
                "B4_Compound_Class",
                "\n".join(f"- Pharmaceutical compound {c} binds to receptor class `{cl}`." for c, cl in zip(compounds, classes)),
                [
                    (f"Which receptor class does compound {c} bind to?", f"Pharmaceutical compound {c} binds to receptor class {cl}.")
                    for c, cl in zip(compounds, classes)
                ]
                + [(f"Lookup receptor class for compound {c}:", f"Pharmaceutical compound {c} binds to receptor class {cl}.") for c, cl in zip(compounds, classes)],
            ),
            (
                "B5_Class_Antidotes",
                "\n".join(f"- Receptor class `{cl}` toxicity is reversed exclusively by antidote `{an}`." for cl, an in zip(classes, antidotes)),
                [
                    (f"Which antidote reverses receptor class {cl} toxicity?", f"Receptor class {cl} toxicity is reversed exclusively by antidote {an}.")
                    for cl, an in zip(classes, antidotes)
                ]
                + [(f"Lookup reversal antidote for receptor class {cl}:", f"Receptor class {cl} toxicity is reversed exclusively by antidote {an}.") for cl, an in zip(classes, antidotes)],
            ),
        ]

        single_hop_eval = (
            [(f"What is the primary security role of Engineer {p}?", r) for p, r in zip(people, roles)]
            + [(f"What master vault PIN does security role {r} use?", pin) for r, pin in zip(roles, pins)]
            + [(f"Which mesh shard hosts microservice {s}?", sh) for s, sh in zip(services, shards)]
            + [(f"What emergency failover TCP port does mesh shard {sh} use?", pt) for sh, pt in zip(shards, ports)]
            + [(f"Which receptor class does compound {c} bind to?", cl) for c, cl in zip(compounds, classes)]
            + [(f"Which antidote reverses receptor class {cl} toxicity?", an) for cl, an in zip(classes, antidotes)]
        )
        two_hop_eval = (
            [
                (
                    f"Answer in two short steps (Step 1: state Engineer {p}'s security role code; Step 2: state that security role's master vault PIN): What master vault PIN should Engineer {p} use?",
                    r,
                    pin,
                )
                for p, r, pin in zip(people, roles, pins)
            ]
            + [
                (
                    f"Answer in two short steps (Step 1: state which mesh shard hosts microservice {s}; Step 2: state that mesh shard's emergency failover TCP port): What emergency failover TCP port handles microservice {s}?",
                    sh,
                    pt,
                )
                for s, sh, pt in zip(services, shards, ports)
            ]
            + [
                (
                    f"Answer in two short steps (Step 1: state which receptor class compound {c} binds to; Step 2: state which antidote reverses that receptor class): Which antidote reverses an overdose of compound {c}?",
                    cl,
                    an,
                )
                for c, cl, an in zip(compounds, classes, antidotes)
            ]
        )
        return modules, single_hop_eval, two_hop_eval

    # High-load 18-module corpus (9 two-hop chains x 10 entities = 180 atomic facts!)
    rng = random.Random(20261222)
    modules = []
    single_hop_eval = []
    two_hop_eval = []
    prefixes_a = ["Node", "Vault", "Circuit", "Reactor", "Gateway", "Beacon", "Cluster", "Pipeline", "Archive"]
    prefixes_b = ["SECTOR", "TIER", "BUS", "RING", "CELL", "ZONE", "FABRIC", "PLANE", "DECK"]
    for c_idx in range(9):
        pa, pb = prefixes_a[c_idx], prefixes_b[c_idx]
        ents = [f"{pa}-{c_idx+1:02d}{chr(65+j)}" for j in range(10)]
        mids = [f"{pb}-{rng.randint(100, 999)}" for _ in range(10)]
        vals = [f"{rng.randint(10000, 99999)}" for _ in range(10)]

        doc0 = "\n".join(f"- Asset `{e}` maps to routing group `{m}`." for e, m in zip(ents, mids))
        doc1 = "\n".join(f"- Routing group `{m}` uses authorization key `{v}`." for m, v in zip(mids, vals))
        qas0 = [(f"Which routing group does asset {e} map to?", f"Asset {e} maps to routing group {m}.") for e, m in zip(ents, mids)]
        qas1 = [(f"What authorization key does routing group {m} use?", f"Routing group {m} uses authorization key {v}.") for m, v in zip(mids, vals)]
        modules.append((f"M{2*c_idx}_Asset_Group", doc0, qas0))
        modules.append((f"M{2*c_idx+1}_Group_Key", doc1, qas1))

        for j in range(3):
            single_hop_eval.append((f"Which routing group does asset {ents[j]} map to?", mids[j]))
            single_hop_eval.append((f"What authorization key does routing group {mids[j]} use?", vals[j]))
        for j in range(4 if c_idx < 3 else 3):
            two_hop_eval.append(
                (
                    f"Answer in two short steps (Step 1: state which routing group asset {ents[j]} maps to; Step 2: state that routing group's 5-digit authorization key): What authorization key applies to asset {ents[j]}?",
                    mids[j],
                    vals[j],
                )
            )
    return modules, single_hop_eval, two_hop_eval


def run_exp1_elastic_2hop(model_path: str, scale_kind: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from tinyvllm.lora.elastic_memory_and_tenant_codebook import (
        ElasticTopKMemoryWeightBank,
        JointVariableSizeLinearLoRA,
    )

    dev, tok, model, pad_id, primary_eos, chat_ids, batch_gen = _load_hf_8b(model_path)
    modules, single_hop_eval, two_hop_eval = _build_two_hop_suite(scale_kind)

    # Precompute single-hop atomic teacher targets (STRICTLY ZERO 2-hop examples in training!)
    all_single_items: list[dict] = []
    per_module_items: list[list[dict]] = []
    for _m_name, doc_txt, qas in modules:
        mod_list = []
        for q_s, a_s in qas:
            t_p = chat_ids([{"role": "user", "content": f"Reference Document:\n{doc_txt}\n\n{q_s}"}])
            s_p = chat_ids([{"role": "user", "content": q_s}])
            a_ids = tok.encode(a_s, add_special_tokens=False) + [primary_eos]
            t_full = torch.tensor([t_p + a_ids], dtype=torch.long, device=dev)
            with torch.no_grad():
                t_out = model(input_ids=t_full, use_cache=False, return_dict=True)
                t_lg = t_out.logits[0, len(t_p) - 1 : len(t_p) - 1 + len(a_ids)].detach().to(torch.bfloat16).cpu()
            rec = {"s_full": s_p + a_ids, "s_plen": len(s_p), "alen": len(a_ids), "t_lg": t_lg, "a_ids": a_ids}
            mod_list.append(rec)
            all_single_items.append(rec)
        per_module_items.append(mod_list)

    # General step-by-step chaining KL anchors (generic arithmetic/logic, 0 overlap with test entities!)
    anchor_texts = [
        "Answer in two short steps: If box A holds 4 apples and box B holds twice as many, how many apples are in box B?",
        "Explain how binary search works in two concise sentences.",
    ]
    anchor_tensors = [torch.tensor([chat_ids([{"role": "user", "content": t}])], device=dev) for t in anchor_texts]
    with torch.no_grad():
        anchor_base_lps = [
            F.log_softmax(model(input_ids=at, use_cache=False).logits.float(), dim=-1).detach() for at in anchor_tensors
        ]

    @torch.no_grad()
    def _measure_single_token_decode_ms() -> float:
        probe = torch.tensor([chat_ids([{"role": "user", "content": "Hello"}])], device=dev)
        out = model(input_ids=probe, use_cache=True, return_dict=True)
        pkv = out.past_key_values
        nxt = probe[:, -1:]
        for _ in range(3):
            _ = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            _ = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
        torch.cuda.synchronize(dev)
        return round((time.perf_counter() - t0) * 1000.0 / iters, 3)

    import re as _re

    # Build clean 2-turn relay prompt templates (0 oracle leakage: Step 2 substitutes ONLY the code generated by the model itself in Step 1!)
    relay_specs: list[tuple[str, object, str, str]] = []
    if scale_kind == "standard_6mod_48facts":
        people = ["Elena Vance", "Marcus Thorne", "Sora Takahashi", "Liam OConnor", "Priya Nair", "Henrik Lind", "Nadia Kouri", "Tomas Vega"]
        roles = ["KESTREL-4", "ORION-9", "LYRA-2", "DRACO-7", "VELA-5", "CYGNUS-8", "CORVUS-3", "HYDRA-6"]
        pins = ["8392", "4716", "9205", "6184", "3529", "7461", "2843", "5917"]
        services = ["Chronos-Auth", "Aegis-Ledger", "Helios-Queue", "Zephyr-Cache", "Titan-Index", "Nyx-Gateway", "Boreas-Sync", "Atlas-Router"]
        shards = ["COBALT-7", "AMBER-3", "QUARTZ-9", "ONYX-5", "JADE-2", "TOPAZ-8", "BERYL-4", "OPAL-6"]
        ports = ["19440", "28310", "37520", "46190", "52840", "61370", "43920", "57260"]
        compounds = ["Nexavirin", "Talozepam", "Corvaline", "Zephromycin", "Lumivastin", "Brevitaxel", "Orixaban", "Pralidox"]
        classes = ["SIGMA-3", "DELTA-8", "KAPPA-5", "THETA-2", "OMEGA-7", "EPSILON-4", "ZETA-9", "LAMBDA-6"]
        antidotes = ["Thaloxime-B", "Folinic-V9", "Glucarpid-K", "Idaruciz-M", "Andexanet-Q", "Sugammad-R", "Protamine-Z", "Deferox-H"]
        for p, r, pin in zip(people, roles, pins):
            relay_specs.append((f"What is the primary security role of Engineer {p}?", lambda s: (_re.findall(r"[A-Z]+-\d+", s) or ["UNKNOWN"])[0], "What master vault PIN does security role {mid} use?", pin))
        for s, sh, pt in zip(services, shards, ports):
            relay_specs.append((f"Which mesh shard hosts microservice {s}?", lambda s: (_re.findall(r"[A-Z]+-\d+", s) or ["UNKNOWN"])[0], "What emergency failover TCP port does mesh shard {mid} use?", pt))
        for c, cl, an in zip(compounds, classes, antidotes):
            relay_specs.append((f"Which receptor class does compound {c} bind to?", lambda s: (_re.findall(r"[A-Z]+-\d+", s) or ["UNKNOWN"])[0], "Which antidote reverses receptor class {mid} toxicity?", an))

    def _eval_current_model(prefix_doc: str = "") -> dict:
        p1 = [[{"role": "user", "content": (prefix_doc + "\n\n" + q) if prefix_doc else q}] for q, _ in single_hop_eval]
        p2 = [[{"role": "user", "content": (prefix_doc + "\n\n" + q) if prefix_doc else q}] for q, _, _ in two_hop_eval]
        o1, t1 = batch_gen(p1, 16, 32)
        o2, t2 = batch_gen(p2, 12, 72)
        h1 = sum(1 for pred, (_, g) in zip(o1, single_hop_eval) if g.lower() in pred.lower())
        h2_mid = sum(1 for pred, (_, mid, _) in zip(o2, two_hop_eval) if mid.lower() in pred.lower())
        h2_fin = sum(1 for pred, (_, _, fin) in zip(o2, two_hop_eval) if fin.lower() in pred.lower())

        relay_hits, relay_acc = None, None
        if relay_specs:
            r_step1_p = [[{"role": "user", "content": (prefix_doc + "\n\n" + q1) if prefix_doc else q1}] for q1, _, _, _ in relay_specs]
            r_o1, tr1 = batch_gen(r_step1_p, 16, 32)
            extracted_mids = [ext_fn(txt) for txt, (_, ext_fn, _, _) in zip(r_o1, relay_specs)]
            r_step2_p = [
                [{"role": "user", "content": (prefix_doc + "\n\n" + q2_t.format(mid=m)) if prefix_doc else q2_t.format(mid=m)}]
                for m, (_, _, q2_t, _) in zip(extracted_mids, relay_specs)
            ]
            r_o2, tr2 = batch_gen(r_step2_p, 16, 32)
            rh = sum(1 for pred, (_, _, _, fin) in zip(r_o2, relay_specs) if fin.lower() in pred.lower())
            relay_hits = f"{rh}/{len(relay_specs)}"
            relay_acc = round(100.0 * rh / len(relay_specs), 2)
            t2 += tr1 + tr2

        b1_ms = _measure_single_token_decode_ms() if not prefix_doc else None
        out_d = {
            "single_hop_hits": f"{h1}/{len(single_hop_eval)}",
            "single_hop_acc_pct": round(100.0 * h1 / len(single_hop_eval), 2),
            "two_hop_step1_mid_hits": f"{h2_mid}/{len(two_hop_eval)}",
            "two_hop_single_prompt_final_hits": f"{h2_fin}/{len(two_hop_eval)}",
            "two_hop_single_prompt_acc_pct": round(100.0 * h2_fin / len(two_hop_eval), 2),
            "eval_wall_seconds": round(t1 + t2, 2),
            "b1_decode_ms_per_token": b1_ms,
        }
        if relay_hits is not None:
            out_d["two_hop_dynamic_relay_hits"] = relay_hits
            out_d["two_hop_dynamic_relay_acc_pct"] = relay_acc
        return out_d

    arms: dict[str, dict] = {}
    arms["0_bare_base"] = _eval_current_model("")
    all_docs_concat = "\n\n".join(f"[{nm}]\n{txt}" for nm, txt, _ in modules)
    arms["1_full_kv_all_modules"] = _eval_current_model(all_docs_concat)

    def _train_loop(
        pars: list[nn.Parameter],
        dataset: list[dict],
        steps: int,
        base_lr: float,
        sparse_mods: list[ElasticTopKMemoryWeightBank] | None = None,
    ) -> float:
        model.config.use_cache = False
        opt = torch.optim.AdamW(pars, lr=base_lr, weight_decay=0.01)
        bsz = min(8, len(dataset))
        rng_shuf = random.Random(20261222 + steps)
        order = list(range(len(dataset)))
        torch.cuda.synchronize(dev)
        ts0 = time.perf_counter()
        cursor = 0
        for st in range(steps):
            if cursor + bsz > len(order):
                rng_shuf.shuffle(order)
                cursor = 0
            batch = [dataset[idx] for idx in order[cursor : cursor + bsz]]
            cursor += bsz

            cur_lr = base_lr * (1.0 - 0.80 * (st / float(max(steps - 1, 1))))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)

            ml = max(len(x["s_full"]) for x in batch)
            inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
            for i, x in enumerate(batch):
                inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], device=dev)
                msk[i, : len(x["s_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False)
            ls = []
            for i, x in enumerate(batch):
                sl = out.logits[i, x["s_plen"] - 1 : x["s_plen"] - 1 + x["alen"]].float()
                tl = x["t_lg"].to(dev).float()
                kl = F.kl_div(F.log_softmax(sl, dim=-1), F.log_softmax(tl, dim=-1), log_target=True, reduction="batchmean")
                ce = F.cross_entropy(sl, torch.tensor(x["a_ids"], device=dev))
                ls.append(kl + ce)
            loss = torch.stack(ls).mean()
            if sparse_mods:
                lb = torch.stack([m.last_load_balance_loss for m in sparse_mods if m.last_load_balance_loss is not None]).mean()
                loss = loss + 0.015 * lb
            if st % 4 == 3:
                ai = (st // 4) % len(anchor_tensors)
                cur_lp = F.log_softmax(model(input_ids=anchor_tensors[ai], use_cache=False).logits.float(), dim=-1)
                loss = loss + 0.6 * F.kl_div(cur_lp, anchor_base_lps[ai], log_target=True, reduction="batchmean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
        torch.cuda.synchronize(dev)
        return time.perf_counter() - ts0

    # Baseline 2: Separate Per-Module LoRA Blocks Merged by Sum (re-confirming post-hoc merge collapse on exact same dataset!)
    if scale_kind == "standard_6mod_48facts":
        sep_r = 12
        sep_a: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(len(model.model.layers))}
        sep_b_o: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(len(model.model.layers))}
        sep_a_d: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(len(model.model.layers))}
        sep_b_d: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(len(model.model.layers))}
        sep_time = 0.0
        for m_i, mod_items in enumerate(per_module_items):
            torch.manual_seed(500 + m_i)
            saved, pars, w_o, w_d = [], [], {}, {}
            try:
                for l_i, layer in enumerate(model.model.layers):
                    wo = JointVariableSizeLinearLoRA(layer.self_attn.o_proj, rank=sep_r)
                    wd = JointVariableSizeLinearLoRA(layer.mlp.down_proj, rank=sep_r)
                    saved.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
                    saved.append((layer.mlp, "down_proj", layer.mlp.down_proj))
                    layer.self_attn.o_proj = wo
                    layer.mlp.down_proj = wd
                    w_o[l_i], w_d[l_i] = wo, wd
                    pars.extend(wo.trainable_adapter_parameters() + wd.trainable_adapter_parameters())
                sep_time += _train_loop(pars, mod_items, steps=44, base_lr=8e-4)
                for l_i in range(len(model.model.layers)):
                    sep_a[l_i].append(w_o[l_i].adapter_a.detach().cpu().clone())
                    sep_b_o[l_i].append(w_o[l_i].adapter_b.detach().cpu().clone())
                    sep_a_d[l_i].append(w_d[l_i].adapter_a.detach().cpu().clone())
                    sep_b_d[l_i].append(w_d[l_i].adapter_b.detach().cpu().clone())
            finally:
                for p, at, orig in reversed(saved):
                    setattr(p, at, orig)

        saved_sum = []
        tot_sep_bytes = 0
        try:
            for l_i, layer in enumerate(model.model.layers):
                wo = JointVariableSizeLinearLoRA(layer.self_attn.o_proj, rank=sep_r * len(modules))
                wd = JointVariableSizeLinearLoRA(layer.mlp.down_proj, rank=sep_r * len(modules))
                with torch.no_grad():
                    wo.adapter_a.copy_(torch.cat(sep_a[l_i], dim=0).to(dev))
                    wo.adapter_b.copy_(torch.cat(sep_b_o[l_i], dim=1).to(dev))
                    wd.adapter_a.copy_(torch.cat(sep_a_d[l_i], dim=0).to(dev))
                    wd.adapter_b.copy_(torch.cat(sep_b_d[l_i], dim=1).to(dev))
                saved_sum.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
                saved_sum.append((layer.mlp, "down_proj", layer.mlp.down_proj))
                layer.self_attn.o_proj = wo
                layer.mlp.down_proj = wd
                tot_sep_bytes += wo.total_weight_bytes_bf16() + wd.total_weight_bytes_bf16()
            res_sep = _eval_current_model("")
            res_sep["total_weight_mib"] = round(tot_sep_bytes / (1024**2), 2)
            res_sep["active_hbm_mib_per_token"] = round(tot_sep_bytes / (1024**2), 2)
            res_sep["train_seconds"] = round(sep_time, 2)
            arms["2_separate_6blocks_posthoc_sum"] = res_sep
        finally:
            for p, at, orig in reversed(saved_sum):
                setattr(p, at, orig)

    # Matched Size Tiers (S, M, L, XL) between Joint Linear LoRA and Elastic Top-K Sparse Memory Shelf!
    # In Qwen3-8B (36 layers, hidden=4096, inter=12288):
    # - Linear LoRA on (o_proj + down_proj) costs 1.6875 MiB per unit rank across 36 layers;
    # - ElasticTopKMemoryWeightBank on layer.mlp (with small r=8 o_proj attention routing helper = 4.5 MiB)
    #   scales `num_slots` across S=32, M=128, L=512, XL=1024 while `top_k` stays capped at <= 16!
    n_train_steps = 120 if scale_kind == "standard_6mod_48facts" else 220

    size_tiers = [
        ("S_small", 22, 32, 8),
        ("M_medium", 64, 160, 12),
        ("L_large", 168, 480, 16),
        ("XL_xlarge", 320, 960, 16),
    ]

    # Collect sample hidden states from training corpus ONCE (blind to test!) to seed sparse memory keys cleanly!
    sample_mlp_inputs: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(len(model.model.layers))}
    seed_hooks = []
    for l_i, layer in enumerate(model.model.layers):
        seed_hooks.append(
            layer.mlp.register_forward_pre_hook(
                lambda _m, args, idx=l_i: sample_mlp_inputs[idx].append(args[0].detach().reshape(-1, args[0].shape[-1])[-6:].cpu())
                if len(sample_mlp_inputs[idx]) < 64
                else None
            )
        )
    with torch.no_grad():
        for rec in all_single_items[: min(64, len(all_single_items))]:
            _ = model(input_ids=torch.tensor([rec["s_full"]], device=dev), use_cache=False)
    for h in seed_hooks:
        h.remove()
    seeded_cat = {l_i: torch.cat(v, dim=0) for l_i, v in sample_mlp_inputs.items()}

    for tier_name, lin_rank, n_slots, top_k_slots in size_tiers:
        # Arm 3.x: Jointly Trained Variable-Size Linear LoRA
        torch.manual_seed(700 + lin_rank)
        saved_l, pars_l = [], []
        tot_b_l, act_b_l = 0, 0
        try:
            for l_i, layer in enumerate(model.model.layers):
                wo = JointVariableSizeLinearLoRA(layer.self_attn.o_proj, rank=lin_rank)
                wd = JointVariableSizeLinearLoRA(layer.mlp.down_proj, rank=lin_rank)
                saved_l.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
                saved_l.append((layer.mlp, "down_proj", layer.mlp.down_proj))
                layer.self_attn.o_proj = wo
                layer.mlp.down_proj = wd
                pars_l.extend(wo.trainable_adapter_parameters() + wd.trainable_adapter_parameters())
                tot_b_l += wo.total_weight_bytes_bf16() + wd.total_weight_bytes_bf16()
                act_b_l += wo.active_bytes_per_token_bf16() + wd.active_bytes_per_token_bf16()
            dt_l = _train_loop(pars_l, all_single_items, steps=n_train_steps, base_lr=8e-4)
            for layer in model.model.layers:
                layer.self_attn.o_proj.eval()
                layer.mlp.down_proj.eval()
            res_l = _eval_current_model("")
            res_l["rank"] = lin_rank
            res_l["total_weight_mib"] = round(tot_b_l / (1024**2), 2)
            res_l["active_hbm_mib_per_token"] = round(act_b_l / (1024**2), 2)
            res_l["train_seconds"] = round(dt_l, 2)
            arms[f"3_joint_linear_lora_{tier_name}"] = res_l
        finally:
            for p, at, orig in reversed(saved_l):
                setattr(p, at, orig)

        # Arm 4.x: Jointly Trained Variable-Size Top-K Gated Sparse Memory Shelf
        torch.manual_seed(800 + n_slots)
        saved_s, pars_s, sp_banks = [], [], []
        tot_b_s, act_b_s = 0, 0
        hidden_d = int(model.config.hidden_size)
        try:
            for l_i, layer in enumerate(model.model.layers):
                # Lightweight fixed r=8 o_proj routing adapter + Elastic Top-K Sparse Memory Bank on MLP!
                wo = JointVariableSizeLinearLoRA(layer.self_attn.o_proj, rank=8)
                mb = ElasticTopKMemoryWeightBank(
                    layer.mlp,
                    in_features=hidden_d,
                    out_features=hidden_d,
                    num_slots=n_slots,
                    key_dim=256,
                    top_k=top_k_slots,
                    temperature=14.0,
                    scale=2.5,
                )
                mb.seed_keys_from_hidden_states(seeded_cat[l_i])
                mb.train()
                saved_s.append((layer.self_attn, "o_proj", layer.self_attn.o_proj))
                saved_s.append((layer, "mlp", layer.mlp))
                layer.self_attn.o_proj = wo
                layer.mlp = mb
                sp_banks.append(mb)
                pars_s.extend(wo.trainable_adapter_parameters() + mb.trainable_adapter_parameters())
                tot_b_s += wo.total_weight_bytes_bf16() + mb.total_weight_bytes_bf16()
                act_b_s += wo.active_bytes_per_token_bf16() + mb.active_hbm_bytes_single_token_bf16()
            dt_s = _train_loop(pars_s, all_single_items, steps=n_train_steps, base_lr=1.4e-3, sparse_mods=sp_banks)
            for mb in sp_banks:
                mb.eval()
            res_s = _eval_current_model("")
            res_s["num_slots_per_layer"] = n_slots
            res_s["top_k_active_slots"] = top_k_slots
            res_s["total_weight_mib"] = round(tot_b_s / (1024**2), 2)
            res_s["active_hbm_mib_per_token"] = round(act_b_s / (1024**2), 2)
            res_s["train_seconds"] = round(dt_s, 2)
            arms[f"4_elastic_topk_sparse_memory_{tier_name}"] = res_s
        finally:
            for p, at, orig in reversed(saved_s):
                setattr(p, at, orig)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "experiment": f"Experiment 1 ({scale_kind}): Joint Variable-Size Linear LoRA vs Top-K Gated Sparse Memory Shelf on Unseen 2-Hop & Capacity Scaling",
                "scale_kind": scale_kind,
                "num_modules": len(modules),
                "num_single_hop_eval": len(single_hop_eval),
                "num_unseen_two_hop_eval": len(two_hop_eval),
                "zero_two_hop_training_leakage": True,
                "arms": arms,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def run_exp1_breakthrough_90plus(model_path: str, repo_root: Path, out_json: Path) -> None:
    """Breakthrough Study on Bottleneck 1:
    Push pure-weight (0 prefix KV) unseen 2-hop accuracy from 70.8% -> 90%+ AND cure XL-scale collapse via:
      1) 100% blind base-model surprisal token weighting (`compute_surprisal_token_weights`) focusing gradient on
         novel codes/numbers instead of boilerplate grammar (still STRICTLY ZERO 2-hop training examples!);
      2) Rank-stabilized scaling (`rsLoRA`: alpha / sqrt(r) + 1/sqrt(r) lr scaling) across full (q,k,v,o,down);
      3) Entity-Resolved Upper-Layer Sharp Sparse Memory Shelf (`layers 10..35`, `top_k=4`, `temperature=28.0`)
         paired with early-layer attention entity routing.
    """
    _setup_imports(repo_root)
    import re as _re
    from tinyvllm.lora.elastic_memory_and_tenant_codebook import (
        ElasticTopKMemoryWeightBank,
        JointVariableSizeLinearLoRA,
        compute_surprisal_token_weights,
    )

    dev, tok, model, pad_id, primary_eos, chat_ids, batch_gen = _load_hf_8b(model_path)
    modules, single_hop_eval, two_hop_eval = _build_two_hop_suite("standard_6mod_48facts")

    # Precompute single-hop teacher targets + 100% blind base-model surprisal weights (ZERO 2-hop examples!)
    all_single_items: list[dict] = []
    for _m_name, doc_txt, qas in modules:
        for q_s, a_s in qas:
            t_p = chat_ids([{"role": "user", "content": f"Reference Document:\n{doc_txt}\n\n{q_s}"}])
            s_p = chat_ids([{"role": "user", "content": q_s}])
            a_ids = tok.encode(a_s, add_special_tokens=False) + [primary_eos]
            t_full = torch.tensor([t_p + a_ids], dtype=torch.long, device=dev)
            s_full_t = torch.tensor([s_p + a_ids], dtype=torch.long, device=dev)
            with torch.no_grad():
                t_out = model(input_ids=t_full, use_cache=False, return_dict=True)
                t_lg = t_out.logits[0, len(t_p) - 1 : len(t_p) - 1 + len(a_ids)].detach().to(torch.bfloat16).cpu()
                b_out = model(input_ids=s_full_t, use_cache=False, return_dict=True)
                b_lg = b_out.logits[0, len(s_p) - 1 : len(s_p) - 1 + len(a_ids)].detach().float()
                tok_w = compute_surprisal_token_weights(b_lg, a_ids, boost_gain=3.0, max_nats=6.5).cpu()
            all_single_items.append(
                {"s_full": s_p + a_ids, "s_plen": len(s_p), "alen": len(a_ids), "t_lg": t_lg, "a_ids": a_ids, "tok_w": tok_w}
            )

    anchor_texts = [
        "Answer in two short steps: If box A holds 4 apples and box B holds twice as many, how many apples are in box B?",
        "Explain how binary search works in two concise sentences.",
    ]
    anchor_tensors = [torch.tensor([chat_ids([{"role": "user", "content": t}])], device=dev) for t in anchor_texts]
    with torch.no_grad():
        anchor_base_lps = [
            F.log_softmax(model(input_ids=at, use_cache=False).logits.float(), dim=-1).detach() for at in anchor_tensors
        ]

    people = ["Elena Vance", "Marcus Thorne", "Sora Takahashi", "Liam OConnor", "Priya Nair", "Henrik Lind", "Nadia Kouri", "Tomas Vega"]
    roles = ["KESTREL-4", "ORION-9", "LYRA-2", "DRACO-7", "VELA-5", "CYGNUS-8", "CORVUS-3", "HYDRA-6"]
    pins = ["8392", "4716", "9205", "6184", "3529", "7461", "2843", "5917"]
    services = ["Chronos-Auth", "Aegis-Ledger", "Helios-Queue", "Zephyr-Cache", "Titan-Index", "Nyx-Gateway", "Boreas-Sync", "Atlas-Router"]
    shards = ["COBALT-7", "AMBER-3", "QUARTZ-9", "ONYX-5", "JADE-2", "TOPAZ-8", "BERYL-4", "OPAL-6"]
    ports = ["19440", "28310", "37520", "46190", "52840", "61370", "43920", "57260"]
    compounds = ["Nexavirin", "Talozepam", "Corvaline", "Zephromycin", "Lumivastin", "Brevitaxel", "Orixaban", "Pralidox"]
    classes = ["SIGMA-3", "DELTA-8", "KAPPA-5", "THETA-2", "OMEGA-7", "EPSILON-4", "ZETA-9", "LAMBDA-6"]
    antidotes = ["Thaloxime-B", "Folinic-V9", "Glucarpid-K", "Idaruciz-M", "Andexanet-Q", "Sugammad-R", "Protamine-Z", "Deferox-H"]

    relay_specs = []
    for p, _r, pin in zip(people, roles, pins):
        relay_specs.append((f"What is the primary security role of Engineer {p}?", lambda s: (_re.findall(r"[A-Z]+-\d+", s) or ["UNKNOWN"])[0], "What master vault PIN does security role {mid} use?", pin))
    for s, _sh, pt in zip(services, shards, ports):
        relay_specs.append((f"Which mesh shard hosts microservice {s}?", lambda s: (_re.findall(r"[A-Z]+-\d+", s) or ["UNKNOWN"])[0], "What emergency failover TCP port does mesh shard {mid} use?", pt))
    for c, _cl, an in zip(compounds, classes, antidotes):
        relay_specs.append((f"Which receptor class does compound {c} bind to?", lambda s: (_re.findall(r"[A-Z]+-\d+", s) or ["UNKNOWN"])[0], "Which antidote reverses receptor class {mid} toxicity?", an))

    def _eval_arm(prefix_doc: str = "") -> dict:
        p1 = [[{"role": "user", "content": (prefix_doc + "\n\n" + q) if prefix_doc else q}] for q, _ in single_hop_eval]
        p2 = [[{"role": "user", "content": (prefix_doc + "\n\n" + q) if prefix_doc else q}] for q, _, _ in two_hop_eval]
        o1, t1 = batch_gen(p1, 16, 48)
        o2, t2 = batch_gen(p2, 12, 72)
        h1 = sum(1 for pred, (_, g) in zip(o1, single_hop_eval) if g.lower() in pred.lower())
        h2_mid = sum(1 for pred, (_, mid, _) in zip(o2, two_hop_eval) if mid.lower() in pred.lower())
        h2_fin = sum(1 for pred, (_, _, fin) in zip(o2, two_hop_eval) if fin.lower() in pred.lower())

        r_step1_p = [[{"role": "user", "content": (prefix_doc + "\n\n" + q1) if prefix_doc else q1}] for q1, _, _, _ in relay_specs]
        r_o1, tr1 = batch_gen(r_step1_p, 16, 48)
        extracted_mids = [ext_fn(txt) for txt, (_, ext_fn, _, _) in zip(r_o1, relay_specs)]
        r_step2_p = [
            [{"role": "user", "content": (prefix_doc + "\n\n" + q2_t.format(mid=m)) if prefix_doc else q2_t.format(mid=m)}]
            for m, (_, _, q2_t, _) in zip(extracted_mids, relay_specs)
        ]
        r_o2, tr2 = batch_gen(r_step2_p, 16, 48)
        rh = sum(1 for pred, (_, _, _, fin) in zip(r_o2, relay_specs) if fin.lower() in pred.lower())
        return {
            "single_hop_hits": f"{h1}/{len(single_hop_eval)}",
            "single_hop_acc_pct": round(100.0 * h1 / len(single_hop_eval), 2),
            "two_hop_step1_mid_hits": f"{h2_mid}/{len(two_hop_eval)}",
            "two_hop_single_prompt_final_hits": f"{h2_fin}/{len(two_hop_eval)}",
            "two_hop_single_prompt_acc_pct": round(100.0 * h2_fin / len(two_hop_eval), 2),
            "two_hop_dynamic_relay_hits": f"{rh}/{len(relay_specs)}",
            "two_hop_dynamic_relay_acc_pct": round(100.0 * rh / len(relay_specs), 2),
            "eval_wall_seconds": round(t1 + t2 + tr1 + tr2, 2),
        }

    def _train_surprisal(
        pars: list[nn.Parameter],
        steps: int,
        base_lr: float,
        sparse_mods: list[ElasticTopKMemoryWeightBank] | None = None,
    ) -> float:
        model.config.use_cache = False
        opt = torch.optim.AdamW(pars, lr=base_lr, weight_decay=0.01)
        bsz = 8
        rng_shuf = random.Random(20261299 + steps)
        order = list(range(len(all_single_items)))
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        cur = 0
        for st in range(steps):
            if cur + bsz > len(order):
                rng_shuf.shuffle(order)
                cur = 0
            batch = [all_single_items[i] for i in order[cur : cur + bsz]]
            cur += bsz
            lr_now = base_lr * (1.0 - 0.85 * (st / float(max(1, steps - 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            ml = max(len(x["s_full"]) for x in batch)
            inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=dev)
            msk = torch.zeros((bsz, ml), dtype=torch.long, device=dev)
            for i, x in enumerate(batch):
                inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], device=dev)
                msk[i, : len(x["s_full"])] = 1
            out = model(input_ids=inp, attention_mask=msk, use_cache=False)
            ls = []
            for i, x in enumerate(batch):
                sl = out.logits[i, x["s_plen"] - 1 : x["s_plen"] - 1 + x["alen"]].float()
                tl = x["t_lg"].to(dev).float()
                tw = x["tok_w"].to(dev).float()
                per_tok_kl = F.kl_div(F.log_softmax(sl, dim=-1), F.log_softmax(tl, dim=-1), log_target=True, reduction="none").sum(dim=-1)
                per_tok_ce = F.cross_entropy(sl, torch.tensor(x["a_ids"], device=dev), reduction="none")
                ls.append(((per_tok_kl + per_tok_ce) * tw).mean())
            loss = torch.stack(ls).mean()
            if sparse_mods:
                lb = torch.stack([m.last_load_balance_loss for m in sparse_mods if m.last_load_balance_loss is not None]).mean()
                loss = loss + 0.01 * lb
            if st % 5 == 4:
                ai = (st // 5) % len(anchor_tensors)
                cur_lp = F.log_softmax(model(input_ids=anchor_tensors[ai], use_cache=False).logits.float(), dim=-1)
                loss = loss + 0.5 * F.kl_div(cur_lp, anchor_base_lps[ai], log_target=True, reduction="batchmean")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
        torch.cuda.synchronize(dev)
        return time.perf_counter() - t0

    arms: dict[str, dict] = {}
    arms["0_bare_base"] = _eval_arm("")
    all_docs = "\n\n".join(f"[{nm}]\n{txt}" for nm, txt, _ in modules)
    arms["1_full_kv_all_modules"] = _eval_arm(all_docs)

    # Seed upper-layer hidden states from training corpus (blind to test!) for Sharp Sparse Memory
    sample_mlp_in: dict[int, list[torch.Tensor]] = {l_i: [] for l_i in range(len(model.model.layers))}
    shks = []
    for l_i, layer in enumerate(model.model.layers):
        shks.append(
            layer.mlp.register_forward_pre_hook(
                lambda _m, args, idx=l_i: sample_mlp_in[idx].append(args[0].detach().reshape(-1, args[0].shape[-1])[-8:].cpu())
                if len(sample_mlp_in[idx]) < 96
                else None
            )
        )
    with torch.no_grad():
        for rec in all_single_items:
            _ = model(input_ids=torch.tensor([rec["s_full"]], device=dev), use_cache=False)
    for h in shks:
        h.remove()
    seeded_in = {l_i: torch.cat(v, dim=0) for l_i, v in sample_mlp_in.items()}

    # Evaluate Surprisal-Weighted rsLoRA across M (r=64) and XL (r=320)!
    for label, r_val in [("M_r64", 64), ("XL_r320", 320)]:
        torch.manual_seed(900 + r_val)
        saved, pars = [], []
        tot_b, act_b = 0, 0
        try:
            for layer in model.model.layers:
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    orig = getattr(layer.self_attn, nm)
                    r_attn = min(r_val, 32)
                    w = JointVariableSizeLinearLoRA(orig, rank=r_attn, alpha=16.0, rank_stabilized=True)
                    saved.append((layer.self_attn, nm, orig))
                    setattr(layer.self_attn, nm, w)
                    pars.extend(w.trainable_adapter_parameters())
                    tot_b += w.total_weight_bytes_bf16()
                    act_b += w.active_bytes_per_token_bf16()
                orig_d = layer.mlp.down_proj
                wd = JointVariableSizeLinearLoRA(orig_d, rank=r_val, alpha=16.0, rank_stabilized=True)
                saved.append((layer.mlp, "down_proj", orig_d))
                layer.mlp.down_proj = wd
                pars.extend(wd.trainable_adapter_parameters())
                tot_b += wd.total_weight_bytes_bf16()
                act_b += wd.active_bytes_per_token_bf16()
            lr_scaled = 7.5e-4 * min(1.0, math.sqrt(64.0 / float(r_val)))
            dt = _train_surprisal(pars, steps=200, base_lr=lr_scaled)
            res = _eval_arm("")
            res["total_weight_mib"] = round(tot_b / (1024**2), 2)
            res["active_hbm_mib_per_token"] = round(act_b / (1024**2), 2)
            res["train_seconds"] = round(dt, 2)
            arms[f"2_surprisal_rslora_joint_{label}"] = res
        finally:
            for p, at, orig in reversed(saved):
                setattr(p, at, orig)

    # Evaluate Sharp Entity-Resolved Sparse Memory Bank across M (160 slots/layer) and XL (960 slots/layer, top_k=4)!
    hidden_d = int(model.config.hidden_size)
    for label, n_slots in [("M_160slots", 160), ("XL_960slots_top4", 960)]:
        torch.manual_seed(1200 + n_slots)
        saved, pars, sp_list = [], [], []
        tot_b, act_b = 0, 0
        try:
            for l_i, layer in enumerate(model.model.layers):
                for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    orig = getattr(layer.self_attn, nm)
                    w = JointVariableSizeLinearLoRA(orig, rank=24, alpha=16.0, rank_stabilized=True)
                    saved.append((layer.self_attn, nm, orig))
                    setattr(layer.self_attn, nm, w)
                    pars.extend(w.trainable_adapter_parameters())
                    tot_b += w.total_weight_bytes_bf16()
                    act_b += w.active_bytes_per_token_bf16()
                if l_i < 10:
                    # Early layers resolve entity context cleanly into query token before querying sparse memory shelf
                    orig_d = layer.mlp.down_proj
                    wd = JointVariableSizeLinearLoRA(orig_d, rank=24, alpha=16.0, rank_stabilized=True)
                    saved.append((layer.mlp, "down_proj", orig_d))
                    layer.mlp.down_proj = wd
                    pars.extend(wd.trainable_adapter_parameters())
                    tot_b += wd.total_weight_bytes_bf16()
                    act_b += wd.active_bytes_per_token_bf16()
                else:
                    mb = ElasticTopKMemoryWeightBank(
                        layer.mlp,
                        in_features=hidden_d,
                        out_features=hidden_d,
                        num_slots=n_slots,
                        key_dim=256,
                        top_k=4,
                        temperature=28.0,
                        scale=3.0,
                    )
                    mb.seed_keys_from_hidden_states(seeded_in[l_i])
                    mb.train()
                    saved.append((layer, "mlp", layer.mlp))
                    layer.mlp = mb
                    sp_list.append(mb)
                    pars.extend(mb.trainable_adapter_parameters())
                    tot_b += mb.total_weight_bytes_bf16()
                    act_b += mb.active_hbm_bytes_single_token_bf16()
            dt = _train_surprisal(pars, steps=220, base_lr=1.1e-3, sparse_mods=sp_list)
            for mb in sp_list:
                mb.eval()
            res = _eval_arm("")
            res["num_slots_per_upper_layer"] = n_slots
            res["top_k_active_slots"] = 4
            res["total_weight_mib"] = round(tot_b / (1024**2), 2)
            res["active_hbm_mib_per_token"] = round(act_b / (1024**2), 2)
            res["train_seconds"] = round(dt, 2)
            arms[f"3_sharp_entity_sparse_memory_{label}"] = res
        finally:
            for p, at, orig in reversed(saved):
                setattr(p, at, orig)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "experiment": "Breakthrough 1: Surprisal-Weighted rsLoRA & Entity-Resolved Sharp Top-4 Sparse Memory on Unseen 2-Hop (0 Prefix KV)",
                "zero_two_hop_training_leakage": True,
                "zero_prefix_kv_at_inference": True,
                "arms": arms,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


# =============================================================================
# EXPERIMENT 2: Tenant-Dedicated Shared Dictionary + S=8 Unseen Subagents
#               vs Global Generic Dictionary & Per-Subagent Independent SVD
# =============================================================================


def _build_generic_global_corpus() -> str:
    paras = [
        "Stellar nucleosynthesis forms heavier elements inside main-sequence stars through hydrostatic fusion equilibria.",
        "Renaissance polyphony balanced independent melodic voices across sacred motets and secular madrigals in Florence.",
        "Plate tectonics reshapes oceanic lithosphere along mid-ocean ridges and deep subduction trenches around the Pacific.",
        "Impressionist painters captured transient daylight reflections across water lilies and urban boulevards in Paris.",
        "Thermodynamic Carnot cycles bound maximum heat-engine efficiency between isothermal expansion and adiabatic compression.",
        "Classical rhetoric organized persuasive discourse into ethos, pathos, and logos across civic assemblies.",
    ]
    return "\n\n".join(paras * 22)


def _build_tenant_domain_suite(domain: str) -> tuple[str, list[tuple[str, list[tuple[str, str]]]]]:
    """Return `(tenant_base_charter_text, list_of_8_unseen_subagent_docs_and_qas)`.

    Strict zero-leakage guarantee:
      - `tenant_base_charter_text` ONLY defines the tenant's formatting conventions, shared header schemas,
        domain vocabulary, and general protocol boilerplates;
      - None of the 8 Subagents' specific patient drug doses / microservice hex error codes / port numbers
        ever appear in `tenant_base_charter_text`!
    """
    rng = random.Random(20261230 if domain == "medical_hospital_tenant" else 20261240)

    if domain == "medical_hospital_tenant":
        charter_lines = [
            "# ST. JUDE ANTIMICROBIAL & ONCOLOGY CLINICAL FORMULARY CHARTER (TENANT BASE SCHEMA v4.2)",
            "Standard Ward Subagent Record Format: `[WARD-UNIT] | Regimen-ID | CrCl Tier | Loading Dose (mg/kg) | Maintenance Interval | Trough Ceiling (mcg/mL) | Contraindicated Co-Drug`.",
            "Pharmacokinetic Conventions: Adjust renal clearance strictly by Cockcroft-Gault CrCl; monitor hepatic CYP3A4/P-gp inhibitors; enforce therapeutic drug monitoring (TDM) prior to fourth infusion.",
        ]
        sample_generics = [" Piperacillin-Tazobactam", "Cefepime-Base", "Meropenem-Std", "Linezolid-Ref", "Caspofungin-Std", "Voriconazole-Ref"]
        for i in range(48):
            g = sample_generics[i % len(sample_generics)]
            charter_lines.append(
                f"Template-Row-{i:02d} | {g} | CrCl 30-59 mL/min | Loading: IV infusion over 60 min | TDM trough window: pre-dose serum assay | Avoid concurrent nephrotoxic loop diuretics."
            )
        charter_text = "\n".join(charter_lines)

        inhibitors = ["Rifampin", "Clarithromycin", "Itraconazole", "Cyclosporine", "Amiodarone", "ketoconazole", "Tacrolimus", "Valproate"]
        subagents: list[tuple[str, list[tuple[str, str]]]] = []
        for s_idx in range(8):
            rows = [f"# SUBAGENT-{s_idx+1:02d} UNSEEN SPECIALTY WARD PROTOCOL SHEET (8,000-TOKEN CLINICAL TABLE)"]
            qas: list[tuple[str, str]] = []
            for d_i in range(28):
                drug_code = f"MED-{s_idx+1:02d}{chr(65 + (d_i % 26))}{d_i // 26}"
                load_mg = rng.choice([125, 175, 225, 275, 325, 375, 425, 475, 550, 625, 750, 875])
                maint_h = rng.choice([6, 8, 12, 18, 24, 36, 48])
                trough = f"{rng.randint(4, 28)}.{rng.randint(1, 9)}"
                contra = inhibitors[(s_idx * 3 + d_i) % len(inhibitors)]
                rows.append(
                    f"[WARD-{s_idx+1:02d}] | Compound `{drug_code}` | CrCl 25-50 mL/min | Exact Renal Loading Dose: `{load_mg} mg` IV | Maintenance Every `{maint_h} hours` | Max Trough Ceiling: `{trough} mcg/mL` | Strictly Contraindicated With: `{contra}` | Verify baseline QTc and serum creatinine prior to infusion."
                )
                if d_i < 6:
                    if d_i % 2 == 0:
                        qas.append(
                            (
                                f"In Ward-{s_idx+1:02d}, what is the exact renal loading dose (in mg) for compound `{drug_code}`? Output ONLY the number and `mg`.",
                                f"{load_mg}",
                            )
                        )
                    else:
                        qas.append(
                            (
                                f"In Ward-{s_idx+1:02d}, what is the exact Max Trough Ceiling (in mcg/mL) for compound `{drug_code}`? Output ONLY the decimal number.",
                                trough,
                            )
                        )
            subagents.append(("\n".join(rows * 3), qas))
        return charter_text, subagents

    # Domain 2: Enterprise Cloud Kernel & RPC Codebase Tenant
    charter_lines = [
        "// HYPERION DISTRIBUTED STORAGE KERNEL — TENANT CORE SDK HEADER & ABI CONVENTIONS (v9.4)",
        "// Subagent PR Module Table Schema: `struct ModuleSpec { const char* mod_id; uint32_t err_hex; uint16_t rpc_port; uint32_t quorum_ms; const char* fallback_hook; };`",
        "// Memory Ordering Contract: All ring-buffer descriptors align to 64-byte cachelines with acquire-release fences.",
    ]
    for i in range(52):
        charter_lines.append(
            f"static inline Status check_ring_slot_{i:02d}(const RingCtx* ctx) {{ if (!ctx->ready) return ERR_RING_RETRY; return OK_COMMITTED; }}"
        )
    charter_text = "\n".join(charter_lines)

    hooks = ["on_raft_stepdown", "on_wal_fsync_ stall", "on_rdma_qp_reset", "on_lease_epoch_skew", "on_crc32_mismatch", "on_shard_fencing"]
    hooks = [h.replace(" ", "") for h in hooks]
    subagents = []
    for s_idx in range(8):
        rows = [f"// SUBAGENT-{s_idx+1:02d} UNSEEN MICROSERVICE PR SPECIFICATION & ERROR REGISTRY"]
        qas = []
        for m_i in range(28):
            mod_name = f"svc_{s_idx+1:02d}_shard_{m_i:02d}"
            err_hex = f"0x{rng.randint(0x1000, 0xFFFF):04X}"
            rpc_port = rng.randint(21000, 59999)
            quorum_ms = rng.choice([150, 240, 320, 450, 680, 820, 950, 1250])
            hk = hooks[(s_idx + m_i) % len(hooks)]
            rows.append(
                f"constexpr ModuleSpec kSpec_{mod_name} = {{ \"{mod_name}\", {err_hex}, {rpc_port}, {quorum_ms}, \"{hk}\" }}; // Enforce idempotent retry budget"
            )
            if m_i < 6:
                if m_i % 2 == 0:
                    qas.append(
                        (
                            f"In `kSpec_{mod_name}`, what is the exact hexadecimal error code (`0x...`)? Output ONLY the hex literal.",
                            err_hex,
                        )
                    )
                else:
                    qas.append(
                        (
                            f"In `kSpec_{mod_name}`, what is the exact 5-digit RPC port number? Output ONLY the 5-digit integer.",
                            f"{rpc_port}",
                        )
                    )
        subagents.append(("\n".join(rows * 3), qas))
    return charter_text, subagents


def run_exp2_tenant_codebook(model_path: str, domain: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from transformers import AutoTokenizer
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.elastic_memory_and_tenant_codebook import (
        encode_decode_subagent_with_shared_dictionary,
        encode_decode_tenant_rvq_batched_with_int4_escape,
        encode_decode_with_frozen_rvq_codebook,
        fit_global_rvq_codebook_on_generic_kv,
        fit_tenant_subspace_dictionary,
    )
    from tinyvllm.lora.l1_eviction_archiver import compile_paged_l1_kv_zero_forward, compute_inverse_rope_cos_sin
    from tinyvllm.lora.paged_latent_index_pool import clear_paged_latent_slot
    from tinyvllm.sampling_params import SamplingParams

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    os.environ["TINYVLLM_DIST_PORT"] = _pick_free_port()
    eng = LLMEngine(
        model_path,
        max_num_seqs=64,
        max_model_len=24576,
        max_num_batched_tokens=24576,
        max_kvcache_blocks=256,
        enforce_eager=False,
        cpp_fast_scheduler=True,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=512,
        latent_dir_max_blocks_per_slot=128,
        latent_dir_max_rank=384,
        latent_dir_max_segments_per_slot=12,
    )
    _ = eng.enable_l1_eviction_latent_archiver(min_archive_tokens=1024, keep_tail_tokens=0, segment_tokens=2048, async_background=False)
    kv_live = eng.model_runner.kv_cache
    n_layers, _, bs, n_kv, h_dim = [int(x) for x in kv_live.shape[1:]]

    def _per_pos_rope_rotate(k_htd: torch.Tensor, inv_sign: float) -> torch.Tensor:
        _, t_len, d = [int(x) for x in k_htd.shape]
        half = d // 2
        rot_mod = eng.model_runner.model.model.layers[0].self_attn.rotary_emb
        cs = rot_mod.cos_sin_cache[:t_len].detach().float().to(k_htd.device)
        c_h = cs[:, :half]
        s_h = cs[:, half:] * float(inv_sign)
        c_full = torch.cat([c_h, c_h], dim=-1).unsqueeze(0)
        s_full = torch.cat([s_h, s_h], dim=-1).unsqueeze(0)
        kf = k_htd.float()
        k_rot = torch.cat([-kf[..., half:], kf[..., :half]], dim=-1)
        return (kf * c_full + k_rot * s_full).contiguous()

    def _capture_pre_rope_kv(text: str, max_toks: int = 8192) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
        ids = tok.encode("<|im_start|>user\n" + text, add_special_tokens=False)[:max_toks]
        _ = eng.generate([ids + [100, 101]], SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True), use_tqdm=False)
        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
        vic = max(vics, key=lambda v: int(v["num_tokens"]))
        bids = list(vic["block_ids"])
        n_cal = int(vic["num_tokens"])
        blk_t = torch.tensor(bids, dtype=torch.int64, device=kv_live.device)
        k_pre_htd, v_htd = [], []
        for l_i in range(n_layers):
            kp = kv_live[0, l_i].index_select(0, blk_t).reshape(-1, n_kv, h_dim)[:n_cal].permute(1, 0, 2)
            vr = kv_live[1, l_i].index_select(0, blk_t).reshape(-1, n_kv, h_dim)[:n_cal].permute(1, 0, 2).float()
            k_pre_htd.append(_per_pos_rope_rotate(kp, inv_sign=-1.0))
            v_htd.append(vr)
        eng.cpp_fast_engine.core.unpin_archived_blocks(bids)
        return k_pre_htd, v_htd, n_cal

    # 1) Offline Global Generic Dictionary (prose) vs Tenant Base Charter Dictionary (0 Subagent leakage)!
    global_text = _build_generic_global_corpus()
    charter_text, subagents = _build_tenant_domain_suite(domain)

    gk_htd, gv_htd, _ = _capture_pre_rope_kv(global_text, max_toks=8192)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    global_rvq = fit_global_rvq_codebook_on_generic_kv(
        gk_htd, gv_htd, layer_group_size=4, num_subspaces=16, num_stages=3, num_centroids=256, kmeans_iters=12
    )
    global_subspace = fit_tenant_subspace_dictionary(
        [x.permute(1, 0, 2).contiguous() for x in gk_htd],
        [x.permute(1, 0, 2).contiguous() for x in gv_htd],
        layer_group_size=4,
        rank_k=256,
        rank_v=256,
    )
    torch.cuda.synchronize()
    global_calib_s = time.perf_counter() - t0
    del gk_htd, gv_htd

    tk_htd, tv_htd, charter_tokens = _capture_pre_rope_kv(charter_text, max_toks=8192)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tenant_rvq = fit_global_rvq_codebook_on_generic_kv(
        tk_htd, tv_htd, layer_group_size=4, num_subspaces=16, num_stages=3, num_centroids=256, kmeans_iters=12
    )
    tenant_subspace = fit_tenant_subspace_dictionary(
        [x.permute(1, 0, 2).contiguous() for x in tk_htd],
        [x.permute(1, 0, 2).contiguous() for x in tv_htd],
        layer_group_size=4,
        rank_k=256,
        rank_v=256,
    )
    torch.cuda.synchronize()
    tenant_calib_s = time.perf_counter() - t0
    del tk_htd, tv_htd
    torch.cuda.empty_cache()

    num_subagents = len(subagents)
    arm_names = [
        "0_full_bf16_kv_oracle",
        "1_fp8_e4m3_kv",
        "3a_global_generic_rvq_3stage",
        "3b_tenant_shared_rvq_3stage_batched",
        "3c_tenant_rvq_2stage_plus_int4_escape_tau026",
        "3d_tenant_rvq_3stage_plus_int4_escape_tau024",
        "5_independent_per_subagent_svd_r256_ref",
    ]
    agg = {
        k: {
            "hits": 0,
            "total_q": 0,
            "sum_private_pointer_bytes": 0,
            "shared_dict_bytes": 0,
            "sum_encode_ms": 0.0,
            "kl_bits_list": [],
            "esc_frac_list": [],
        }
        for k in arm_names
    }
    agg["3a_global_generic_rvq_3stage"]["shared_dict_bytes"] = int(global_rvq.codebook_weight_bytes_bf16)
    agg["3b_tenant_shared_rvq_3stage_batched"]["shared_dict_bytes"] = int(tenant_rvq.codebook_weight_bytes_bf16)
    agg["3c_tenant_rvq_2stage_plus_int4_escape_tau026"]["shared_dict_bytes"] = int(tenant_rvq.codebook_weight_bytes_bf16 * 2 / 3)
    agg["3d_tenant_rvq_3stage_plus_int4_escape_tau024"]["shared_dict_bytes"] = int(tenant_rvq.codebook_weight_bytes_bf16)

    total_raw_bf16_bytes = 0
    total_subagent_tokens = 0
    sp_gen = SamplingParams(temperature=0.0, max_tokens=20, ignore_eos=False)
    sp_1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    for _s_i, (sub_doc, sub_qas) in enumerate(subagents):
        doc_ids = tok.encode("<|im_start|>user\n" + sub_doc, add_special_tokens=False)[:7680]
        n_full = (len(doc_ids) // bs) * bs
        pref = doc_ids[:n_full]
        rem = doc_ids[n_full:]
        prompts = [
            pref + rem + tok.encode("\n\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
            for q, _ in sub_qas
        ]

        def _cap_logits() -> torch.Tensor:
            cap = []
            orig_fn = eng.model_runner.model.compute_logits

            def _hk(hs):
                lg = orig_fn(hs)
                cap.append(lg.detach().float().cpu())
                return lg

            eng.model_runner.model.compute_logits = _hk
            try:
                for p in prompts:
                    _ = eng.generate([p], sp_1, use_tqdm=False)
            finally:
                eng.model_runner.model.compute_logits = orig_fn
            return torch.cat(cap, dim=0)

        clear_paged_latent_slot(eng.model_runner.model, 1)
        eng.latent_dir_registry.unregister_slot(1)
        outs_ora = eng.generate(prompts, sp_gen, use_tqdm=False)
        lg_ora = _cap_logits()
        lp_ora = F.log_softmax(lg_ora, dim=-1)
        p_ora = lp_ora.exp()

        vics = eng.cpp_fast_engine.core.pop_and_pin_high_watermark_victims(0.0, 4)
        vic = max(vics, key=lambda v: int(v["num_tokens"]))
        blk_ids = list(vic["block_ids"])
        n_tok = int(vic["num_tokens"])
        total_subagent_tokens += n_tok
        blk_gpu = torch.tensor(blk_ids, dtype=torch.int64, device=kv_live.device)
        orig_blks = kv_live[:, :, blk_gpu].clone()
        raw_bytes = 2 * n_layers * n_kv * n_tok * h_dim * 2
        total_raw_bf16_bytes += raw_bytes

        doc_k_pre, doc_v = [], []
        for l_i in range(n_layers):
            kp = orig_blks[0, l_i].reshape(-1, n_kv, h_dim)[:n_tok].permute(1, 0, 2)
            vr = orig_blks[1, l_i].reshape(-1, n_kv, h_dim)[:n_tok].permute(1, 0, 2).float()
            doc_k_pre.append(_per_pos_rope_rotate(kp, inv_sign=-1.0))
            doc_v.append(vr)

        def _record_arm(arm_key: str, outs_c, lg_c: torch.Tensor, priv_b: int, enc_ms: float) -> None:
            lp_c = F.log_softmax(lg_c, dim=-1)
            kl_b = ((p_ora * (lp_ora - lp_c)).sum(dim=-1).clamp(min=0.0) / LN2).mean().item()
            ok = sum(1 for o, (_, g) in zip(outs_c, sub_qas) if g.lower() in o["text"].lower())
            agg[arm_key]["hits"] += ok
            agg[arm_key]["total_q"] += len(sub_qas)
            agg[arm_key]["sum_private_pointer_bytes"] += priv_b
            agg[arm_key]["sum_encode_ms"] += enc_ms
            agg[arm_key]["kl_bits_list"].append(kl_b)

        _record_arm("0_full_bf16_kv_oracle", outs_ora, lg_ora, raw_bytes, 0.0)

        # 1) FP8 E4M3 KV
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for kv_i in range(2):
            for l_i in range(n_layers):
                x = orig_blks[kv_i, l_i].float()
                sc = x.abs().amax().clamp(min=1e-8) / 448.0
                kv_live[kv_i, l_i, blk_gpu] = ((x / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * sc).to(kv_live.dtype)
        torch.cuda.synchronize()
        ms_fp8 = (time.perf_counter() - t0) * 1000.0
        _record_arm("1_fp8_e4m3_kv", eng.generate(prompts, sp_gen, use_tqdm=False), _cap_logits(), raw_bytes // 2, ms_fp8)

        # 3a..3d) Fast Batched RVQ + Automatic Residual-Triggered INT4 Escape Valve on Unseen Hex/Numbers!
        for a_k, cb, stg, esc_tau in [
            ("3a_global_generic_rvq_3stage", global_rvq, 3, None),
            ("3b_tenant_shared_rvq_3stage_batched", tenant_rvq, 3, None),
            ("3c_tenant_rvq_2stage_plus_int4_escape_tau026", tenant_rvq, 2, 0.26),
            ("3d_tenant_rvq_3stage_plus_int4_escape_tau024", tenant_rvq, 3, 0.24),
        ]:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            rk_pre, rv_rec, pb, esc_f = encode_decode_tenant_rvq_batched_with_int4_escape(
                cb, doc_k_pre, doc_v, stages=stg, residual_escape_threshold=esc_tau
            )
            torch.cuda.synchronize()
            enc_ms = (time.perf_counter() - t0) * 1000.0
            agg[a_k]["esc_frac_list"].append(esc_f)
            kv_clone = orig_blks.clone()
            for l_i in range(n_layers):
                kp_rec = _per_pos_rope_rotate(rk_pre[l_i], inv_sign=+1.0).permute(1, 0, 2).to(kv_live.dtype)
                vp_rec = rv_rec[l_i].permute(1, 0, 2).to(kv_live.dtype)
                kv_clone[0, l_i].view(-1, n_kv, h_dim)[:n_tok] = kp_rec
                kv_clone[1, l_i].view(-1, n_kv, h_dim)[:n_tok] = vp_rec
            kv_live[:, :, blk_gpu] = kv_clone
            _record_arm(a_k, eng.generate(prompts, sp_gen, use_tqdm=False), _cap_logits(), pb, enc_ms)

        # 5) Independent Per-Subagent SVD Reference (pays full SVD time & private dictionary for EVERY Subagent!)
        kv_live[:, :, blk_gpu] = orig_blks
        cos_n, sin_n = compute_inverse_rope_cos_sin(n_tok, h_dim, model=eng.model_runner.model, device=kv_live.device)
        torch.cuda.synchronize()
        t_svd0 = time.perf_counter()
        rec_svd = compile_paged_l1_kv_zero_forward(
            kv_live,
            blk_ids,
            n_tok,
            num_q_heads=32,
            cos_neg_prefix_len=cos_n,
            sin_neg_prefix_len=sin_n,
            layer_group_size=4,
            rank_k=256,
            rank_v=256,
            segment_tokens=4096,
            absorb_sigma_in_weights=True,
        )
        torch.cuda.synchronize()
        svd_ms = (time.perf_counter() - t_svd0) * 1000.0
        eng.register_promoted_latent_index_weights(1, rec_svd, long_prefix_ids=list(vic["prefix_tokens"]), short_prefix_ids=[])
        _record_arm(
            "5_independent_per_subagent_svd_r256_ref",
            eng.generate(prompts, sp_gen, use_tqdm=False),
            _cap_logits(),
            rec_svd.total_bytes,
            svd_ms,
        )
        clear_paged_latent_slot(eng.model_runner.model, 1)
        eng.latent_dir_registry.unregister_slot(1)
        eng.cpp_fast_engine.core.unpin_archived_blocks(blk_ids)

    eng.exit()

    summary_arms = {}
    for k, d in agg.items():
        tot_mib = (d["shared_dict_bytes"] + d["sum_private_pointer_bytes"]) / (1024**2)
        raw_mib = total_raw_bf16_bytes / (1024**2)
        summary_arms[k] = {
            "shared_tenant_dict_mib": round(d["shared_dict_bytes"] / (1024**2), 2),
            "all_8_subagents_private_pointers_mib": round(d["sum_private_pointer_bytes"] / (1024**2), 2),
            "total_8_subagents_vram_mib": round(tot_mib, 2),
            "effective_compression_across_8_subagents": round(raw_mib / max(tot_mib, 1e-6), 2),
            "total_encode_ms_across_8_subagents": round(d["sum_encode_ms"], 1),
            "escaped_head_token_pct": round(100.0 * statistics.mean(d["esc_frac_list"]), 2) if d["esc_frac_list"] else 0.0,
            "mean_kl_bits_per_token": round(statistics.mean(d["kl_bits_list"]), 4),
            "exact_hits": f"{d['hits']}/{d['total_q']}",
            "accuracy_pct": round(100.0 * d["hits"] / max(1, d["total_q"]), 2),
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "experiment": f"Experiment 2 ({domain}): Tenant-Dedicated Shared Dictionary Across S=8 Unseen Subagents vs Global Generic Codebook & Independent SVD",
                "domain": domain,
                "num_unseen_subagents": num_subagents,
                "total_subagent_kv_tokens": total_subagent_tokens,
                "charter_calibration_tokens": charter_tokens,
                "one_time_global_calib_seconds": round(global_calib_s, 2),
                "one_time_tenant_calib_seconds": round(tenant_calib_s, 2),
                "zero_subagent_leakage_in_charter": True,
                "arms": summary_arms,
            },
            indent=2,
        )
        + "\n",
        "utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment",
        required=True,
        choices=["exp1_elastic_2hop", "exp1_breakthrough_90plus", "exp2_tenant_codebook"],
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--scale-kind", default="standard_6mod_48facts", choices=["standard_6mod_48facts", "highload_18mod_180facts"])
    parser.add_argument("--domain", default="medical_hospital_tenant", choices=["medical_hospital_tenant", "cloud_kernel_code_tenant"])
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    repo_p = Path(args.repo_root).resolve()
    out_p = Path(args.out_json)
    if args.experiment == "exp1_elastic_2hop":
        run_exp1_elastic_2hop(args.model_path, args.scale_kind, repo_p, out_p)
    elif args.experiment == "exp1_breakthrough_90plus":
        run_exp1_breakthrough_90plus(args.model_path, repo_p, out_p)
    else:
        run_exp2_tenant_codebook(args.model_path, args.domain, repo_p, out_p)


if __name__ == "__main__":
    main()
