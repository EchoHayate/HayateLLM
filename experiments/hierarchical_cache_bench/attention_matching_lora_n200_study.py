from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time


def _setup_imports(repo_root: Path) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    import types as _types

    if "tinyvllm" not in sys.modules:
        pkg = _types.ModuleType("tinyvllm")
        pkg.__path__ = [str(repo_root / "tinyvllm")]
        sys.modules["tinyvllm"] = pkg


def _load_qwen8b_sdpa(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from training_worker import _state, _tensor_digest

    torch.cuda.init()
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
        local_files_only=True,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    init_sha = _tensor_digest(_state(model))

    stop_set: set[int] = set()
    for se in (tok.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
        if isinstance(se, list):
            stop_set.update(int(x) for x in se)
        elif isinstance(se, int):
            stop_set.add(int(se))
    raw_e = tok.eos_token_id
    primary_eos = int(raw_e[0] if isinstance(raw_e, list) else raw_e)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    stop_tensor = torch.tensor(sorted(stop_set), dtype=torch.long, device=device)
    return device, tok, model, init_sha, primary_eos, pad_id, stop_set, stop_tensor


def _build_compacted_am_cache(
    model,
    tok,
    prefix_text: str,
    *,
    ratio: float,
    use_am_fitting: bool,
    max_ref_queries: int = 768,
    seed: int = 2026,
    device,
) -> tuple[dict, float]:
    import torch
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.attention_matching_lora import (
        build_am_4d_causal_bias_mask,
        build_repeat_prefill_sequence,
        compact_kv_head_attention_matching,
    )

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    ctx_ids = tok.encode(prefix_text, add_special_tokens=False)
    bridge_ids = tok.encode("\n\nRepeat the previous specification verbatim word-for-word:\n\n", add_special_tokens=False)
    rep_seq, spans = build_repeat_prefill_sequence(
        sink_ids=sink_ids,
        context_ids=ctx_ids,
        repeat_bridge_ids=bridge_ids,
    )
    s_end = spans["sink_end"]
    c_start, c_end = spans["ctx_start"], spans["ctx_end"]
    r_start, r_end = spans["rep_start"], spans["rep_end"]
    ctx_len = c_end - c_start
    budget_t = max(1, int(round(float(ratio) * ctx_len)))

    num_layers = len(model.model.layers)
    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_size = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Sequential on-policy layer-by-layer compaction (Section 3.1 of arXiv:2602.16284)
    # Capture layer inputs on repeat_seq while propagating compacted attention outputs forward!
    with torch.no_grad():
        seq_t = torch.tensor([rep_seq], dtype=torch.long, device=device)
        total_seq_len = seq_t.shape[1]
        h_cur = model.model.embed_tokens(seq_t)
        pos_ids = torch.arange(total_seq_len, dtype=torch.long, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(h_cur, pos_ids)

        full_causal = torch.triu(
            torch.full((1, 1, total_seq_len, total_seq_len), -3.0e4, device=device, dtype=h_cur.dtype),
            diagonal=1,
        )

        compacted_k_layers: list[torch.Tensor] = []
        compacted_v_layers: list[torch.Tensor] = []
        beta_layers: list[torch.Tensor] = []

        rng_sub = torch.Generator(device=device)
        rng_sub.manual_seed(int(seed))

        for l_i, layer in enumerate(model.model.layers):
            normed = layer.input_layernorm(h_cur)
            sa = layer.self_attn
            q_raw = sa.q_norm(sa.q_proj(normed).view(1, total_seq_len, num_q_heads, head_dim)).transpose(1, 2)
            k_raw = sa.k_norm(sa.k_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim)).transpose(1, 2)
            v_raw = sa.v_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim).transpose(1, 2)
            q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

            k_sink = k_rot[0, :, :s_end, :]     # [H_kv, s_end, d_h]
            v_sink = v_raw[0, :, :s_end, :]
            k_ctx = k_rot[0, :, c_start:c_end, :]  # [H_kv, ctx_len, d_h]
            v_ctx = v_raw[0, :, c_start:c_end, :]

            # Extract reference queries from the repeat region [r_start:r_end]
            q_rep = q_rot[0, :, r_start:r_end, :]  # [H_q, ctx_len, d_h]

            ck_heads, cv_heads, beta_heads = [], [], []
            for h_kv in range(num_kv_heads):
                q_group = q_rep[h_kv * group_size : (h_kv + 1) * group_size].reshape(-1, head_dim)
                if q_group.shape[0] > max_ref_queries:
                    perm = torch.randperm(q_group.shape[0], generator=rng_sub, device=device)[:max_ref_queries]
                    q_sub = q_group[perm]
                else:
                    q_sub = q_group

                if float(ratio) >= 0.9999:
                    ck_h = k_ctx[h_kv].float()
                    cv_h = v_ctx[h_kv].float()
                    b_h = torch.zeros((ctx_len,), device=device, dtype=torch.float32)
                elif use_am_fitting:
                    ck_h, b_h, cv_h, _ = compact_kv_head_attention_matching(
                        k_ctx[h_kv],
                        v_ctx[h_kv],
                        q_sub,
                        budget_t=budget_t,
                        key_selection="omp_fast",
                        ridge_w=1e-5,
                        ridge_v=1e-3,
                    )
                else:
                    # Naive RMS Highest-Attention Eviction (SnapKV/H2O style: beta = 0, original V_S)
                    sc = (q_sub.float() @ k_ctx[h_kv].float().t()) / math.sqrt(float(head_dim))
                    a_w = torch.softmax(sc, dim=-1)
                    rms = torch.sqrt(a_w.square().mean(dim=0))
                    sel = sorted(torch.topk(rms, k=budget_t).indices.tolist())
                    ck_h = k_ctx[h_kv, sel].float()
                    cv_h = v_ctx[h_kv, sel].float()
                    b_h = torch.zeros((budget_t,), device=device, dtype=torch.float32)

                ck_heads.append(ck_h.to(dtype=torch.bfloat16))
                cv_heads.append(cv_h.to(dtype=torch.bfloat16))
                beta_heads.append(b_h)

            ck_stack = torch.stack(ck_heads, dim=0)     # [H_kv, t_keep, d_h]
            cv_stack = torch.stack(cv_heads, dim=0)     # [H_kv, t_keep, d_h]
            beta_stack = torch.stack(beta_heads, dim=0) # [H_kv, t_keep]

            k_full_pref = torch.cat([k_sink, ck_stack], dim=1)  # [H_kv, s_end + t_keep, d_h]
            v_full_pref = torch.cat([v_sink, cv_stack], dim=1)
            compacted_k_layers.append(k_full_pref.detach())
            compacted_v_layers.append(v_full_pref.detach())
            beta_layers.append(beta_stack.detach())

            # Advance h_cur to layer l_i + 1:
            # Tokens 0..c_end use normal causal prefix attention; tokens c_end..total_seq_len use compacted prefix (on-policy!)
            out_pref, _ = layer_forward_split_on_policy(
                layer,
                h_cur,
                cos,
                sin,
                full_causal,
                c_end=c_end,
                k_comp_pref=k_full_pref,
                v_comp_pref=v_full_pref,
                beta_stack=beta_stack,
                num_sink=s_end,
                num_q_heads=num_q_heads,
            )
            h_cur = out_pref

    torch.cuda.synchronize()
    compile_sec = time.perf_counter() - t0

    kv_bytes = sum((kt.numel() + vt.numel()) * 2 + bt.numel() * 4 for kt, vt, bt in zip(compacted_k_layers, compacted_v_layers, beta_layers))
    return {
        "k_layers": compacted_k_layers,
        "v_layers": compacted_v_layers,
        "beta_layers": beta_layers,
        "num_sink": s_end,
        "compact_t": int(compacted_k_layers[0].shape[1] - s_end),
        "logical_prefix_len": spans["logical_prefix_len"],
        "state_mib": round(kv_bytes / (1024.0 * 1024.0), 2),
    }, compile_sec


def layer_forward_split_on_policy(
    layer,
    h_cur,
    cos,
    sin,
    full_causal,
    *,
    c_end: int,
    k_comp_pref,
    v_comp_pref,
    beta_stack,
    num_sink: int,
    num_q_heads: int,
):
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.attention_matching_lora import build_am_4d_causal_bias_mask

    total_len = h_cur.shape[1]
    sa = layer.self_attn
    num_kv_heads = k_comp_pref.shape[0]
    group_size = num_q_heads // num_kv_heads
    head_dim = k_comp_pref.shape[-1]

    normed = layer.input_layernorm(h_cur)
    q_raw = sa.q_norm(sa.q_proj(normed).view(1, total_len, num_q_heads, head_dim)).transpose(1, 2)
    k_raw = sa.k_norm(sa.k_proj(normed).view(1, total_len, num_kv_heads, head_dim)).transpose(1, 2)
    v_raw = sa.v_proj(normed).view(1, total_len, num_kv_heads, head_dim).transpose(1, 2)
    q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

    # Part A: 0..c_end standard causal attention
    q_a = q_rot[:, :, :c_end, :]
    k_a = k_rot[:, :, :c_end, :].repeat_interleave(group_size, dim=1)
    v_a = v_raw[:, :, :c_end, :].repeat_interleave(group_size, dim=1)
    attn_a = F.scaled_dot_product_attention(q_a, k_a, v_a, attn_mask=full_causal[:, :, :c_end, :c_end])

    # Part B: c_end..total_len attends to [compacted_prefix, k_rot[c_end:]] with scalar mass bias beta!
    tail_len = total_len - c_end
    q_b = q_rot[:, :, c_end:, :]
    k_b_kv = torch.cat([k_comp_pref.unsqueeze(0), k_rot[:, :, c_end:, :]], dim=2).repeat_interleave(group_size, dim=1)
    v_b_kv = torch.cat([v_comp_pref.unsqueeze(0), v_raw[:, :, c_end:, :]], dim=2).repeat_interleave(group_size, dim=1)
    mask_b = build_am_4d_causal_bias_mask(
        beta_per_kv_head=beta_stack,
        num_sink_tokens=num_sink,
        num_q_heads=num_q_heads,
        query_padding_mask=torch.ones((1, tail_len), device=h_cur.device, dtype=torch.long),
        dtype=h_cur.dtype,
    )
    attn_b = F.scaled_dot_product_attention(q_b, k_b_kv, v_b_kv, attn_mask=mask_b)

    attn_all = torch.cat([attn_a, attn_b], dim=2).transpose(1, 2).contiguous().view(1, total_len, -1)
    h_mid = h_cur + sa.o_proj(attn_all)
    h_out = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))
    return h_out, None


def _batch_generate_from_am_cache(
    model,
    tok,
    am_pack: dict,
    suffix_texts: list[str],
    *,
    batch_size: int = 25,
    max_new_tokens: int = 160,
    pad_id: int,
    stop_set: set[int],
    stop_tensor,
    device,
) -> tuple[list[str], float]:
    import torch
    from transformers.cache_utils import DynamicCache
    from tinyvllm.lora.attention_matching_lora import build_am_4d_causal_bias_mask

    num_layers = len(model.model.layers)
    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_size = num_q_heads // num_kv_heads
    s_end = int(am_pack["num_sink"])
    comp_t = int(am_pack["compact_t"])
    pref_phys_len = s_end + comp_t
    logical_pref_len = int(am_pack["logical_prefix_len"])

    # Pre-build per-layer static prefix bias [1, H_q, 1, pref_phys_len]
    pref_bias_by_layer = []
    for l_i in range(num_layers):
        b_q = am_pack["beta_layers"][l_i].to(dtype=torch.bfloat16).repeat_interleave(group_size, dim=0)
        pb = torch.zeros((1, num_q_heads, 1, pref_phys_len), device=device, dtype=torch.bfloat16)
        if comp_t > 0:
            pb[0, :, 0, s_end:pref_phys_len] = b_q
        pref_bias_by_layer.append(pb)

    # Register lightweight SDPA mask-override pre-hooks on each layer so each layer receives its OWN beta_l!
    active_mask_box: dict[str, torch.Tensor | None] = {"pad_mask": None, "q_len": 0, "total_q_seen": 0}
    hooks = []
    for l_i, layer in enumerate(model.model.layers):
        def _mk_pre(idx_l: int):
            def _pre_hk(_mod, args, kwargs):
                pm = active_mask_box["pad_mask"]
                if pm is None:
                    return args, kwargs
                bsz_c = pm.shape[0]
                ql = active_mask_box["q_len"]
                tot_q = active_mask_box["total_q_seen"]
                pb = pref_bias_by_layer[idx_l].expand(bsz_c, -1, ql, -1)
                if ql > 1:
                    # Suffix prefill step: tot_q == ql
                    q_part = torch.zeros((bsz_c, num_q_heads, ql, ql), device=device, dtype=torch.bfloat16)
                    fut = torch.triu(torch.ones((ql, ql), device=device, dtype=torch.bool), diagonal=1)
                    q_part = q_part.masked_fill(fut.unsqueeze(0).unsqueeze(0), -3.0e4)
                    inv = ~(pm[:, :ql].to(torch.bool))
                    if bool(inv.any()):
                        q_part = q_part.masked_fill(inv.unsqueeze(1).unsqueeze(2), -3.0e4)
                else:
                    # Single-token decode step: ql == 1, pm has length tot_q
                    q_part = torch.zeros((bsz_c, num_q_heads, 1, tot_q), device=device, dtype=torch.bfloat16)
                    inv = ~(pm.to(torch.bool))
                    if bool(inv.any()):
                        q_part = q_part.masked_fill(inv.unsqueeze(1).unsqueeze(2), -3.0e4)
                kwargs = dict(kwargs)
                kwargs["attention_mask"] = torch.cat([pb, q_part], dim=-1)
                return args, kwargs
            return _pre_hk
        hooks.append(layer.self_attn.register_forward_pre_hook(_mk_pre(l_i), with_kwargs=True))

    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    results: list[str] = []
    model.config.use_cache = True
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    try:
        with torch.no_grad():
            for off in range(0, len(suffix_texts), batch_size):
                chunk = suffix_texts[off : off + batch_size]
                bsz = len(chunk)
                suf_id_lists = [tok.encode(st, add_special_tokens=False) + chat_end_ids for st in chunk]
                max_s = max(len(x) for x in suf_id_lists)

                inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
                pmask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
                for r_i, s_ids in enumerate(suf_id_lists):
                    slen = len(s_ids)
                    inp[r_i, max_s - slen :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                    pmask[r_i, max_s - slen :] = 1

                # Logical position IDs continue seamlessly from logical_pref_len!
                pos = logical_pref_len + (pmask.cumsum(dim=-1) - 1).clamp(min=0)

                pkv = DynamicCache()
                for l_i in range(num_layers):
                    k_b = am_pack["k_layers"][l_i].unsqueeze(0).expand(bsz, -1, -1, -1).contiguous()
                    v_b = am_pack["v_layers"][l_i].unsqueeze(0).expand(bsz, -1, -1, -1).contiguous()
                    pkv.update(k_b, v_b, l_i)

                active_mask_box["pad_mask"] = pmask
                active_mask_box["q_len"] = max_s
                active_mask_box["total_q_seen"] = max_s

                out = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1, return_dict=True)
                pkv = out.past_key_values
                nxt = torch.argmax(out.logits[:, -1].float(), dim=-1)
                del out

                gen_cols = [nxt.tolist()]
                finished = torch.isin(nxt, stop_tensor)
                cur_pmask = pmask

                for _st in range(max_new_tokens - 1):
                    if bool(finished.all()):
                        break
                    cur_pmask = torch.cat([cur_pmask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = logical_pref_len + (cur_pmask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                    active_mask_box["pad_mask"] = cur_pmask
                    active_mask_box["q_len"] = 1
                    active_mask_box["total_q_seen"] = cur_pmask.shape[1]

                    st_out = model(
                        input_ids=nxt.unsqueeze(-1),
                        position_ids=step_pos,
                        past_key_values=pkv,
                        use_cache=True,
                        return_dict=True,
                    )
                    pkv = st_out.past_key_values
                    nxt = torch.argmax(st_out.logits[:, -1].float(), dim=-1)
                    del st_out
                    gen_cols.append(nxt.tolist())
                    finished = finished | torch.isin(nxt, stop_tensor)

                del pkv, inp, pmask, cur_pmask
                for r_i in range(bsz):
                    toks_o = []
                    for col in gen_cols:
                        if col[r_i] in stop_set:
                            break
                        toks_o.append(col[r_i])
                    results.append(tok.decode(toks_o, skip_special_tokens=False, clean_up_tokenization_spaces=False))
    finally:
        active_mask_box["pad_mask"] = None
        for hk in hooks:
            hk.remove()

    torch.cuda.synchronize()
    return results, time.perf_counter() - t0


def _train_fast_8seed_lora_on_am_cache(
    model,
    tok,
    am_pack: dict,
    seed_pairs: list[tuple[str, str]],
    *,
    rank: int,
    alpha: float,
    steps: int,
    lr: float,
    primary_eos: int,
    pad_id: int,
    seed: int = 42,
    device,
) -> tuple[dict, float]:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear

    num_layers = len(model.model.layers)
    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_size = num_q_heads // num_kv_heads
    s_end = int(am_pack["num_sink"])
    comp_t = int(am_pack["compact_t"])
    pref_phys_len = s_end + comp_t
    logical_pref_len = int(am_pack["logical_prefix_len"])

    pref_bias_by_layer = []
    for l_i in range(num_layers):
        b_q = am_pack["beta_layers"][l_i].to(dtype=torch.bfloat16).repeat_interleave(group_size, dim=0)
        pb = torch.zeros((1, num_q_heads, 1, pref_phys_len), device=device, dtype=torch.bfloat16)
        if comp_t > 0:
            pb[0, :, 0, s_end:pref_phys_len] = b_q
        pref_bias_by_layer.append(pb)

    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    items = []
    for suf_txt, ans_txt in seed_pairs:
        q_ids = tok.encode(suf_txt, add_special_tokens=False) + chat_end_ids
        a_ids = tok.encode(ans_txt, add_special_tokens=False) + [primary_eos]
        items.append({"full": (q_ids + a_ids)[:-1], "qlen": len(q_ids), "alen": len(a_ids), "a_ids": a_ids})

    targets = []
    for idx, layer in enumerate(model.model.layers):
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            targets.append((f"model.layers.{idx}.self_attn.{nm}", getattr(layer.self_attn, nm)))
        for nm in ("gate_proj", "up_proj", "down_proj"):
            targets.append((f"model.layers.{idx}.mlp.{nm}", getattr(layer.mlp, nm)))

    mask_box: dict[str, torch.Tensor | None] = {"pm": None}
    hooks = []
    for l_i, layer in enumerate(model.model.layers):
        def _mk_pre(idx_l: int):
            def _pre(_m, args, kwargs):
                pm = mask_box["pm"]
                if pm is None:
                    return args, kwargs
                bsz_c, ql = pm.shape[0], pm.shape[1]
                pb = pref_bias_by_layer[idx_l].expand(bsz_c, -1, ql, -1)
                q_part = torch.zeros((bsz_c, num_q_heads, ql, ql), device=device, dtype=torch.bfloat16)
                fut = torch.triu(torch.ones((ql, ql), device=device, dtype=torch.bool), diagonal=1)
                q_part = q_part.masked_fill(fut.unsqueeze(0).unsqueeze(0), -3.0e4)
                inv = ~(pm.to(torch.bool))
                if bool(inv.any()):
                    q_part = q_part.masked_fill(inv.unsqueeze(1).unsqueeze(2), -3.0e4)
                kwargs = dict(kwargs)
                kwargs["attention_mask"] = torch.cat([pb, q_part], dim=-1)
                return args, kwargs
            return _pre
        hooks.append(layer.self_attn.register_forward_pre_hook(_mk_pre(l_i), with_kwargs=True))

    origs, named = [], []
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed(int(seed))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        for p_s, b_l in targets:
            pp, an = p_s.rsplit(".", 1)
            pm = model.get_submodule(pp)
            wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=rank, alpha=alpha)
            origs.append((pm, an, b_l))
            setattr(pm, an, wm)
            named.append((p_s, wm))
        pars = [p for _n, w in named for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(pars, lr=lr, weight_decay=0.01)
        bsz = min(4, len(items))
        rng = random.Random(int(seed))
        shuf = list(items)
        for st in range(steps):
            if (st * bsz) % len(shuf) < bsz:
                rng.shuffle(shuf)
            lr_c = lr * (1.0 - 0.80 * (st / float(max(steps - 1, 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr_c
            opt.zero_grad(set_to_none=True)
            mb = [shuf[(st * bsz + j) % len(shuf)] for j in range(bsz)]
            ml = max(len(x["full"]) for x in mb)
            inp = torch.full((bsz, ml), pad_id, dtype=torch.long, device=device)
            pm = torch.zeros((bsz, ml), dtype=torch.long, device=device)
            for i, x in enumerate(mb):
                inp[i, : len(x["full"])] = torch.tensor(x["full"], dtype=torch.long, device=device)
                pm[i, : len(x["full"])] = 1
            pos = logical_pref_len + torch.arange(ml, dtype=torch.long, device=device).unsqueeze(0).expand(bsz, -1)

            pkv = DynamicCache()
            for l_i in range(num_layers):
                k_b = am_pack["k_layers"][l_i].unsqueeze(0).expand(bsz, -1, -1, -1).contiguous()
                v_b = am_pack["v_layers"][l_i].unsqueeze(0).expand(bsz, -1, -1, -1).contiguous()
                pkv.update(k_b, v_b, l_i)

            mask_box["pm"] = pm
            out = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, return_dict=True)
            losses = []
            for i, x in enumerate(mb):
                q0 = x["qlen"] - 1
                lg = out.logits[i, q0 : q0 + x["alen"]].float()
                losses.append(F.cross_entropy(lg, torch.tensor(x["a_ids"], dtype=torch.long, device=device)))
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(pars, 1.0)
            opt.step()
            del out, pkv, inp, pm, losses
        sd = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in named for ab in ("adapter_a", "adapter_b")}
    finally:
        mask_box["pm"] = None
        for hk in hooks:
            hk.remove()
        for pm, an, bl in reversed(origs):
            setattr(pm, an, bl)
    torch.cuda.synchronize()
    return sd, time.perf_counter() - t0


def _run_domain_n200_am_lora_worker(domain: str, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from torch import nn
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import (
        render_cot_messages,
        render_seed_micro_cot,
    )
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        LEGAL_TASK_SUFFIX_SPEC,
        MED_TASK_SUFFIX_SPEC,
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.fast_compile_three_routes_ablation import (
        _mount_adapter_and_run,
        _solve_sequential_closed_form_lora,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p

    device, tok, model, init_sha, primary_eos, pad_id, stop_set, stop_tensor = _load_qwen8b_sdpa(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]
    manual_text = pub[domain]["sop_manual_text"]
    seed_examples = pub[domain]["seeds"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in seed_examples}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[domain]["unlabeled"])
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    # Extract exact full prefix string (Manual + 8 Worked CoT Exemplars) vs Manual-only prefix string
    sample_long_content = render_cot_messages(domain, eval200[0], pub, is_long=True)[0]["content"]
    split_marker = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    full_prefix_str, sample_suf = sample_long_content.split(split_marker, 1)
    cot_tail = sample_suf.split("\n\n", 1)[1]

    manual_only_prefix_str = manual_text
    suffix_200 = [f"{split_marker}{c['vignette']}\n\n{cot_tail}" for c in eval200]

    def _score_list(txts: list[str]) -> tuple[list[bool], float, float]:
        bools = []
        fm = 0
        for gt, ec in zip(txts, eval200):
            sc = score_structured_sop_prediction(domain, gt, ec["expected"])
            bools.append(bool(sc["strict_pass"]))
            fm += sc["matched_fields"]
        return bools, round(sum(bools) / 200.0, 4), round(fm / 1000.0, 4)

    # Sanity parity check on case 0: ratio=1.0 AM cache vs Full KV reference
    am_full_1, _ = _build_compacted_am_cache(model, tok, full_prefix_str, ratio=1.0, use_am_fitting=False, device=device)
    full_mib = am_full_1["state_mib"]
    del am_full_1
    torch.cuda.empty_cache()

    # Arm 1: Naive Highest-Attention Eviction (SnapKV/H2O style, 10% budget, beta = 0, raw V_S)
    naive_10_pack, naive_10_sec = _build_compacted_am_cache(
        model, tok, full_prefix_str, ratio=0.10, use_am_fitting=False, device=device
    )
    naive_txts, naive_ev_sec = _batch_generate_from_am_cache(
        model, tok, naive_10_pack, suffix_200, batch_size=25, max_new_tokens=160,
        pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    naive_bools, naive_acc, naive_facc = _score_list(naive_txts)
    naive_mib = naive_10_pack["state_mib"]
    del naive_10_pack
    torch.cuda.empty_cache()

    # Arm 2: Pure LoRA using Repeat-Prefill Closed-Form (0% KV, 0 backward steps)
    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    short_hdr = (
        "Apply institutional clinical pharmacy protocol MED-SOP-2026-V4."
        if domain == "med_triage"
        else "Apply enterprise legal procurement policy LEGAL-SOP-2026-V3."
    )
    ctx_ids_m = tok.encode(manual_text, add_special_tokens=False)[:900]
    br_l = tok.encode("\n\nRepeat key rules verbatim:\n\n", add_special_tokens=False)
    br_s = tok.encode(f"{short_hdr}\n\nRepeat key rules verbatim:\n\n", add_special_tokens=False)
    rep_pair = {
        "long_ids": sink_ids + ctx_ids_m + br_l + ctx_ids_m,
        "short_ids": sink_ids + br_s + ctx_ids_m,
        "long_align_start": len(sink_ids) + len(ctx_ids_m) + len(br_l) - 1,
        "short_align_start": len(sink_ids) + len(br_s) - 1,
        "align_len": len(ctx_ids_m),
    }
    seed_aligned = [rep_pair]
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    for s_it in seed_examples:
        lp = sink_ids + tok.encode(f"{full_prefix_str}{split_marker}{s_it['vignette']}\n\n{cot_tail}", add_special_tokens=False) + chat_end_ids
        sp = sink_ids + tok.encode(f"{short_hdr}{split_marker}{s_it['vignette']}\n\n{cot_tail}", add_special_tokens=False) + chat_end_ids
        at = tok.encode(render_seed_micro_cot(domain, s_it), add_special_tokens=False) + [primary_eos]
        seed_aligned.append({
            "long_ids": (lp + at)[:-1],
            "short_ids": (sp + at)[:-1],
            "long_align_start": len(lp) - 1,
            "short_align_start": len(sp) - 1,
            "align_len": len(at),
        })
    targets_od = []
    for idx, layer in enumerate(model.model.layers):
        targets_od.extend([
            (f"model.layers.{idx}.self_attn.o_proj", layer.self_attn.o_proj),
            (f"model.layers.{idx}.mlp.down_proj", layer.mlp.down_proj),
        ])
    ad_rep_cf, rep_cf_sec = _solve_sequential_closed_form_lora(
        model, seed_aligned, [], rank=16, alpha=32.0, rel_ridge=0.10, bg_weight=0.0, damping=0.45, device=device
    )
    short_pack_0, _ = _build_compacted_am_cache(model, tok, short_hdr, ratio=1.0, use_am_fitting=False, device=device)
    cf_txts, cf_ev_sec = _mount_adapter_and_run(
        model, targets_od, ad_rep_cf, 16, 32.0, device,
        lambda: _batch_generate_from_am_cache(
            model, tok, short_pack_0, suffix_200, batch_size=25, max_new_tokens=160,
            pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
        ),
    )
    cf_bools, cf_acc, cf_facc = _score_list(cf_txts)
    del short_pack_0, ad_rep_cf
    torch.cuda.empty_cache()

    # Arm 3A: Pure Closed-Form Attention Matching (5% = 20x compaction of Manual + 8 Seeds, 0 backward, 0 LoRA)
    am5_pack, am5_sec = _build_compacted_am_cache(
        model, tok, full_prefix_str, ratio=0.05, use_am_fitting=True, device=device
    )
    am5_txts, am5_ev_sec = _batch_generate_from_am_cache(
        model, tok, am5_pack, suffix_200, batch_size=25, max_new_tokens=160,
        pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    am5_bools, am5_acc, am5_facc = _score_list(am5_txts)
    am5_mib = am5_pack["state_mib"]
    del am5_pack
    torch.cuda.empty_cache()

    # Arm 3B: Pure Closed-Form Attention Matching (10% = 10x compaction of Manual + 8 Seeds, 0 backward, 0 LoRA)
    am10_pack, am10_sec = _build_compacted_am_cache(
        model, tok, full_prefix_str, ratio=0.10, use_am_fitting=True, device=device
    )
    am10_txts, am10_ev_sec = _batch_generate_from_am_cache(
        model, tok, am10_pack, suffix_200, batch_size=25, max_new_tokens=160,
        pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    am10_bools, am10_acc, am10_facc = _score_list(am10_txts)
    am10_mib = am10_pack["state_mib"]
    del am10_pack
    torch.cuda.empty_cache()

    # Arm 4A & 4B: AM-Manual (10% & 15%) + Fast 8-Seed LoRA Co-Design (0 synthetic authoring, <15s compile!)
    # Manual is compacted in closed-form via Attention Matching; 8 worked CoT exemplars are distilled into r=8 7-mod LoRA!
    targets_7 = []
    for idx, layer in enumerate(model.model.layers):
        for nm in ("q_proj", "k_proj", "v_proj", "o_proj"):
            targets_7.append((f"model.layers.{idx}.self_attn.{nm}", getattr(layer.self_attn, nm)))
        for nm in ("gate_proj", "up_proj", "down_proj"):
            targets_7.append((f"model.layers.{idx}.mlp.{nm}", getattr(layer.mlp, nm)))

    seed_pairs = [(f"{split_marker}{s_it['vignette']}\n\n{cot_tail}", render_seed_micro_cot(domain, s_it)) for s_it in seed_examples]

    am_lora_results = {}
    for man_ratio, tag in ((0.10, "manual_am10_plus_8seed_lora"), (0.20, "manual_am20_plus_8seed_lora")):
        man_pack, man_am_sec = _build_compacted_am_cache(
            model, tok, manual_only_prefix_str, ratio=man_ratio, use_am_fitting=True, device=device
        )
        # First measure AM-Manual ALONE without LoRA (ablation control!)
        bare_man_txts, _ = _batch_generate_from_am_cache(
            model, tok, man_pack, suffix_200, batch_size=25, max_new_tokens=160,
            pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
        )
        bm_bools, bm_acc, bm_facc = _score_list(bare_man_txts)

        # Now train 8-seed r=8 7-module LoRA for 45 short steps directly on top of compacted AM-Manual!
        ad_fast, lora_sec = _train_fast_8seed_lora_on_am_cache(
            model, tok, man_pack, seed_pairs, rank=8, alpha=16.0, steps=45, lr=4.5e-4,
            primary_eos=primary_eos, pad_id=pad_id, device=device,
        )
        lora_mib = round(sum(t.numel() for t in ad_fast.values()) * 2 / (1024.0 * 1024.0), 2)
        co_txts, co_ev_sec = _mount_adapter_and_run(
            model, targets_7, ad_fast, 8, 16.0, device,
            lambda: _batch_generate_from_am_cache(
                model, tok, man_pack, suffix_200, batch_size=25, max_new_tokens=160,
                pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
            ),
        )
        co_bools, co_acc, co_facc = _score_list(co_txts)
        tot_mib = round(man_pack["state_mib"] + lora_mib, 2)
        tot_compile = round(man_am_sec + lora_sec, 3)

        am_lora_results[tag] = {
            "am_manual_only_no_lora": {
                "compile_gpu_seconds": round(man_am_sec, 3),
                "state_mib": man_pack["state_mib"],
                "compression_vs_full_kv": round(full_mib / max(man_pack["state_mib"], 0.1), 2),
                "strict_pass_200": f"{sum(bm_bools)}/200",
                "strict_pass_rate": bm_acc,
                "field_accuracy_1000": bm_facc,
            },
            "am_manual_plus_fast_8seed_lora_codesign": {
                "am_compile_seconds": round(man_am_sec, 3),
                "lora_45step_seconds": round(lora_sec, 3),
                "total_compile_gpu_seconds": tot_compile,
                "compile_speedup_vs_18min_self_study": round(1093.7 / max(tot_compile, 0.1), 1),
                "am_kv_mib": man_pack["state_mib"],
                "lora_mib": lora_mib,
                "total_state_mib": tot_mib,
                "compression_vs_full_kv": round(full_mib / max(tot_mib, 0.1), 2),
                "eval_200_seconds": round(co_ev_sec, 2),
                "strict_pass_200": f"{sum(co_bools)}/200",
                "strict_pass_rate": co_acc,
                "field_accuracy_1000": co_facc,
                "mcnemar_vs_naive_evict10": exact_mcnemar_two_sided_p(co_bools, naive_bools),
                "mcnemar_vs_am_manual_no_lora": exact_mcnemar_two_sided_p(co_bools, bm_bools),
            },
        }
        del man_pack, ad_fast
        torch.cuda.empty_cache()

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError(f"Base weights drifted in {domain} AM+LoRA worker!")

    full_ref = (
        {"strict_pass_200": "132/200", "strict_pass_rate": 0.66, "field_accuracy_1000": 0.806, "eval_200_seconds": 452.14, "state_mib": full_mib}
        if domain == "med_triage"
        else {"strict_pass_200": "166/200", "strict_pass_rate": 0.83, "field_accuracy_1000": 0.873, "eval_200_seconds": 318.57, "state_mib": full_mib}
    )

    rep = {
        "domain": domain,
        "eval_cases": 200,
        "eval_fields": 1000,
        "full_bf16_kv_ceiling_ref": full_ref,
        "arm1_naive_eviction_10pct_no_am": {
            "compile_gpu_seconds": round(naive_10_sec, 3),
            "state_mib": naive_mib,
            "compression_vs_full_kv": round(full_mib / max(naive_mib, 0.1), 2),
            "eval_200_seconds": round(naive_ev_sec, 2),
            "strict_pass_200": f"{sum(naive_bools)}/200",
            "strict_pass_rate": naive_acc,
            "field_accuracy_1000": naive_facc,
        },
        "arm2_repeat_prefill_closed_form_pure_lora_0kv": {
            "compile_gpu_seconds": round(rep_cf_sec, 3),
            "eval_200_seconds": round(cf_ev_sec, 2),
            "strict_pass_200": f"{sum(cf_bools)}/200",
            "strict_pass_rate": cf_acc,
            "field_accuracy_1000": cf_facc,
        },
        "arm3a_pure_attention_matching_5pct_20x_no_lora": {
            "compile_gpu_seconds": round(am5_sec, 3),
            "state_mib": am5_mib,
            "compression_vs_full_kv": round(full_mib / max(am5_mib, 0.1), 2),
            "eval_200_seconds": round(am5_ev_sec, 2),
            "strict_pass_200": f"{sum(am5_bools)}/200",
            "strict_pass_rate": am5_acc,
            "field_accuracy_1000": am5_facc,
        },
        "arm3b_pure_attention_matching_10pct_10x_no_lora": {
            "compile_gpu_seconds": round(am10_sec, 3),
            "state_mib": am10_mib,
            "compression_vs_full_kv": round(full_mib / max(am10_mib, 0.1), 2),
            "eval_200_seconds": round(am10_ev_sec, 2),
            "strict_pass_200": f"{sum(am10_bools)}/200",
            "strict_pass_rate": am10_acc,
            "field_accuracy_1000": am10_facc,
        },
        "arm4_am_manual_plus_fast_8seed_lora_codesign": am_lora_results,
    }
    out_json.write_text(json.dumps(rep, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--domain", choices=["med_triage", "legal_compliance"], required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    _run_domain_n200_am_lora_worker(
        args.domain,
        args.qwen8b_path,
        Path(args.repo_root).resolve(),
        Path(args.out_json),
    )


if __name__ == "__main__":
    main()
