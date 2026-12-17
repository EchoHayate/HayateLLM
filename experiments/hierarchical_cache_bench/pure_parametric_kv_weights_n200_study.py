from __future__ import annotations

import argparse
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


def _make_parametric_kv_attn_wrapper(torch_mod, nn_mod, base_attn, kv_bank, apply_rotary_fn):
    class _Qwen3ParametricKVAttention(nn_mod.Module):
        def __init__(self):
            super().__init__()
            self.base_attn = base_attn
            self.kv_bank = kv_bank
            self.active_local_pad_mask = None

        def forward(
            self,
            hidden_states,
            position_embeddings,
            attention_mask=None,
            past_key_values=None,
            **kwargs,
        ):
            input_shape = hidden_states.shape[:-1]
            head_dim = self.base_attn.head_dim
            hidden_shape = (*input_shape, -1, head_dim)

            q_states = self.base_attn.q_norm(self.base_attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k_states = self.base_attn.k_norm(self.base_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v_states = self.base_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            q_states, k_states = apply_rotary_fn(q_states, k_states, cos, sin)

            if past_key_values is not None:
                k_states, v_states = past_key_values.update(k_states, v_states, self.base_attn.layer_idx)

            is_causal_loc = q_states.shape[2] > 1
            attn_out = self.kv_bank.forward_fused_attention(
                q_states,
                k_states,
                v_states,
                local_padding_mask=self.active_local_pad_mask,
                is_causal_local=is_causal_loc,
                scale=self.base_attn.scaling,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(*input_shape, -1)
            return self.base_attn.o_proj(attn_out), None

    return _Qwen3ParametricKVAttention()


def _compile_entire_kv_cache_to_pure_weights(
    model,
    tok,
    raw_prefix_text: str,
    *,
    ratio: float,
    max_ref_queries: int = 768,
    seed: int = 42,
    device,
) -> tuple[list, int, float]:
    """Convert 100% of raw_prefix_text's KV cache (including BOS/header sink) into pure ParametricSoftmaxKVBank weights.

    At inference time, past_key_values starts COMPLETELY EMPTY (0 prefix tokens!) and position_ids start at 0!
    """
    import torch
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.attention_matching_lora import (
        build_repeat_prefill_sequence,
        compact_kv_head_attention_matching,
    )
    from tinyvllm.lora.parametric_kv_weights import (
        ParametricSoftmaxKVBank,
        fold_inverse_rope_into_keys,
    )
    from experiments.hierarchical_cache_bench.attention_matching_lora_n200_study import (
        layer_forward_split_on_policy,
    )

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    ctx_ids = tok.encode(raw_prefix_text, add_special_tokens=False)
    bridge_ids = tok.encode("\n\nRepeat the previous context verbatim word-for-word:\n\n", add_special_tokens=False)
    rep_seq, spans = build_repeat_prefill_sequence(
        sink_ids=sink_ids,
        context_ids=ctx_ids,
        repeat_bridge_ids=bridge_ids,
    )
    s_end = spans["sink_end"]
    c_start, c_end = spans["ctx_start"], spans["ctx_end"]
    r_start, r_end = spans["rep_start"], spans["rep_end"]
    ctx_len = c_end - c_start
    logical_T = spans["logical_prefix_len"]  # s_end + ctx_len
    budget_t = ctx_len if float(ratio) >= 0.9999 else max(1, int(round(float(ratio) * ctx_len)))

    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_size = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    banks = []
    total_weight_bytes = 0

    with torch.no_grad():
        seq_t = torch.tensor([rep_seq], dtype=torch.long, device=device)
        total_seq_len = seq_t.shape[1]
        h_cur = model.model.embed_tokens(seq_t)
        pos_ids = torch.arange(total_seq_len, dtype=torch.long, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(h_cur, pos_ids)

        # Compute exact inverse RoPE(-logical_T) phase once for folding into W_K!
        neg_pos = torch.tensor([[-logical_T]], dtype=torch.long, device=device)
        dummy_h = h_cur[:, :1, :]
        cos_neg_t, sin_neg_t = model.model.rotary_emb(dummy_h, neg_pos)  # [1, 1, head_dim]

        full_causal = torch.triu(
            torch.full((1, 1, total_seq_len, total_seq_len), -3.0e4, device=device, dtype=h_cur.dtype),
            diagonal=1,
        )
        rng_sub = torch.Generator(device=device)
        rng_sub.manual_seed(int(seed))

        for _l_i, layer in enumerate(model.model.layers):
            normed = layer.input_layernorm(h_cur)
            sa = layer.self_attn
            q_raw = sa.q_norm(sa.q_proj(normed).view(1, total_seq_len, num_q_heads, head_dim)).transpose(1, 2)
            k_raw = sa.k_norm(sa.k_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim)).transpose(1, 2)
            v_raw = sa.v_proj(normed).view(1, total_seq_len, num_kv_heads, head_dim).transpose(1, 2)
            q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

            k_sink = k_rot[0, :, :s_end, :].float()     # [H_kv, s_end, d_h]
            v_sink = v_raw[0, :, :s_end, :].float()
            k_ctx = k_rot[0, :, c_start:c_end, :]       # [H_kv, ctx_len, d_h]
            v_ctx = v_raw[0, :, c_start:c_end, :]
            q_rep = q_rot[0, :, r_start:r_end, :]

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
                else:
                    ck_h, b_h, cv_h, _ = compact_kv_head_attention_matching(
                        k_ctx[h_kv],
                        v_ctx[h_kv],
                        q_sub,
                        budget_t=budget_t,
                        key_selection="omp_fast",
                        ridge_w=1e-5,
                        ridge_v=1e-3,
                    )
                ck_heads.append(ck_h)
                cv_heads.append(cv_h)
                beta_heads.append(b_h)

            ck_stack = torch.stack(ck_heads, dim=0)     # [H_kv, budget_t, d_h]
            cv_stack = torch.stack(cv_heads, dim=0)
            beta_stack = torch.stack(beta_heads, dim=0)

            # Absorb BOTH sink tokens (beta=0) AND compacted body tokens into ONE pure weight bank (s_end + budget_t rows)!
            all_k_post_rope = torch.cat([k_sink, ck_stack], dim=1)  # [H_kv, s_end + budget_t, d_h]
            all_v = torch.cat([v_sink, cv_stack], dim=1)
            all_beta = torch.cat([torch.zeros((num_kv_heads, s_end), device=device, dtype=torch.float32), beta_stack], dim=1)

            # Fold RoPE(-logical_T) directly into static weight W_K!
            w_k_static = fold_inverse_rope_into_keys(all_k_post_rope, cos_neg_t[0, 0], sin_neg_t[0, 0])

            bank = ParametricSoftmaxKVBank(
                num_q_heads=num_q_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rank_slots=int(w_k_static.shape[1]),
                init_w_k=w_k_static,
                init_beta=all_beta,
                init_w_v=all_v,
                device=device,
            )
            banks.append(bank)
            total_weight_bytes += bank.byte_footprint()

            # On-policy propagation to next layer during compilation
            k_full_pref = all_k_post_rope.to(dtype=h_cur.dtype)
            v_full_pref = all_v.to(dtype=h_cur.dtype)
            h_cur, _ = layer_forward_split_on_policy(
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

    torch.cuda.synchronize()
    return banks, total_weight_bytes, time.perf_counter() - t0


def _generate_with_pure_weights_zero_prefix_kv(
    model,
    tok,
    banks: list,
    mlp_adapter: dict | None,
    mlp_rank: int,
    suffix_only_texts: list[str],
    *,
    batch_size: int = 25,
    max_new_tokens: int = 160,
    pad_id: int,
    stop_set: set[int],
    stop_tensor,
    device,
) -> tuple[list[str], float, int]:
    """Run generation with 0 prefix KV cache tokens (DynamicCache starts at seq_len=0!) and local position_ids = 0, 1, 2..."""
    import torch
    from torch import nn
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear

    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    orig_attns = []
    orig_mlps = []
    wrappers = []

    try:
        for l_i, layer in enumerate(model.model.layers):
            banks[l_i].eval()
            banks[l_i].requires_grad_(False)
            wrap = _make_parametric_kv_attn_wrapper(torch, nn, layer.self_attn, banks[l_i], apply_rotary_pos_emb)
            orig_attns.append((layer, layer.self_attn))
            layer.self_attn = wrap
            wrappers.append(wrap)

            if mlp_adapter is not None:
                for nm in ("gate_proj", "up_proj", "down_proj"):
                    p_s = f"model.layers.{l_i}.mlp.{nm}"
                    ka, kb = f"{p_s}.adapter_a", f"{p_s}.adapter_b"
                    if ka in mlp_adapter and kb in mlp_adapter:
                        b_l = getattr(layer.mlp, nm)
                        wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=mlp_rank, alpha=2.0 * mlp_rank)
                        with torch.no_grad():
                            wm.adapter_a.copy_(mlp_adapter[ka].to(device=device, dtype=torch.float32))
                            wm.adapter_b.copy_(mlp_adapter[kb].to(device=device, dtype=torch.float32))
                        wm.requires_grad_(False)
                        wm.eval()
                        orig_mlps.append((layer.mlp, nm, b_l))
                        setattr(layer.mlp, nm, wm)

        results: list[str] = []
        observed_init_cache_len = -1
        model.config.use_cache = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            for off in range(0, len(suffix_only_texts), batch_size):
                chunk = suffix_only_texts[off : off + batch_size]
                bsz = len(chunk)
                suf_lists = [tok.encode(st, add_special_tokens=False) + chat_end_ids for st in chunk]
                max_s = max(len(x) for x in suf_lists)

                inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
                pmask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
                for r_i, s_ids in enumerate(suf_lists):
                    slen = len(s_ids)
                    inp[r_i, max_s - slen :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                    pmask[r_i, max_s - slen :] = 1

                # STRICT ZERO-PREFIX-KV CHECK: DynamicCache starts at length 0, position_ids start at 0!
                pkv = DynamicCache()
                if observed_init_cache_len < 0:
                    observed_init_cache_len = int(pkv.get_seq_length())
                    if observed_init_cache_len != 0:
                        raise RuntimeError(f"Expected 0 initial KV cache tokens, got {observed_init_cache_len}")

                pos = (pmask.cumsum(dim=-1) - 1).clamp(min=0)  # Starts strictly at 0!
                for w in wrappers:
                    w.active_local_pad_mask = pmask

                out = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1, return_dict=True)
                pkv = out.past_key_values
                if off == 0 and int(pkv.get_seq_length()) != max_s:
                    raise RuntimeError(f"Expected KV cache length == short query length {max_s}, got {pkv.get_seq_length()}")

                nxt = torch.argmax(out.logits[:, -1].float(), dim=-1)
                del out
                gen_cols = [nxt.tolist()]
                finished = torch.isin(nxt, stop_tensor)
                cur_pmask = pmask

                for _st in range(max_new_tokens - 1):
                    if bool(finished.all()):
                        break
                    cur_pmask = torch.cat([cur_pmask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                    step_pos = (cur_pmask.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
                    for w in wrappers:
                        w.active_local_pad_mask = cur_pmask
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
        for w in wrappers:
            w.active_local_pad_mask = None
        for mod_m, nm, bl in reversed(orig_mlps):
            setattr(mod_m, nm, bl)
        for layer, orig_sa in reversed(orig_attns):
            layer.self_attn = orig_sa

    torch.cuda.synchronize()
    return results, time.perf_counter() - t0, observed_init_cache_len


def _joint_refine_pure_weights_uniform_no_splitting(
    model,
    tok,
    banks: list,
    raw_prefix_text: str,
    *,
    mlp_rank: int = 8,
    steps: int = 45,
    primary_eos: int,
    pad_id: int,
    stop_set: set[int],
    stop_tensor,
    seed: int = 42,
    device,
) -> tuple[dict, float]:
    """Refine ParametricSoftmaxKVBank weights + MLP LoRA jointly using ONLY raw_prefix_text uniformly.

    ZERO manual splitting of 'manual' vs 'examples'! Uses:
      1) Uniform contiguous 280-token chunks sliced evenly across raw_prefix_text;
      2) One generic domain-agnostic 4-item self-probe batch conditioned on raw_prefix_text.
    """
    import torch
    from torch import nn
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from experiments.hierarchical_cache_bench.run_hierarchical_cache_a100_suite import ComposableLoRALinear
    from tinyvllm.lora.fast_compile_routes import compress_topk_teacher_logits, sparse_topk_kl_loss

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    pref_ids = tok.encode(raw_prefix_text, add_special_tokens=False)
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    # 1. Generate 1 fast generic 6-prompt batch of on-policy applications from raw_prefix_text (domain-agnostic!)
    generic_prompts = [
        "\n\nBased on the entire context above, create one realistic new scenario and demonstrate the exact step-by-step response format.",
        "\n\nBased on the entire context above, create an edge-case scenario involving threshold adjustments and show the exact output.",
        "\n\nBased on the entire context above, create a high-priority override scenario and show the exact output.",
        "\n\nBased on the entire context above, create a standard compliant scenario and show the exact output.",
        "\n\nBased on the entire context above, create a scenario testing secondary table values and show the exact output.",
        "\n\nBased on the entire context above, create a boundary-value scenario and show the exact output.",
    ]

    # Run 1 batched Teacher generation on raw_prefix_text
    model.config.use_cache = True
    full_p_lists = [sink_ids + pref_ids + tok.encode(gp, add_special_tokens=False) + chat_end_ids for gp in generic_prompts]
    max_fp = max(len(x) for x in full_p_lists)
    bsz_g = len(generic_prompts)
    with torch.no_grad():
        inp_g = torch.full((bsz_g, max_fp), pad_id, dtype=torch.long, device=device)
        msk_g = torch.zeros((bsz_g, max_fp), dtype=torch.long, device=device)
        for i, pl in enumerate(full_p_lists):
            inp_g[i, max_fp - len(pl) :] = torch.tensor(pl, dtype=torch.long, device=device)
            msk_g[i, max_fp - len(pl) :] = 1
        pos_g = (msk_g.cumsum(dim=-1) - 1).clamp(min=0)
        torch.manual_seed(seed)
        out_g = model(input_ids=inp_g, attention_mask=msk_g, position_ids=pos_g, use_cache=True, logits_to_keep=1, return_dict=True)
        pkv_g = out_g.past_key_values
        l0_g = out_g.logits[:, -1].float()
        nxt_g = torch.multinomial(torch.softmax(l0_g / 0.6, dim=-1), num_samples=1).squeeze(-1)
        step_l_g = [[l0_g[r_i].detach()] for r_i in range(bsz_g)]
        gen_cols_g = [nxt_g.tolist()]
        fin_g = torch.isin(nxt_g, stop_tensor)
        cur_m_g = msk_g
        del out_g
        for _st in range(220):
            if bool(fin_g.all()):
                break
            cur_m_g = torch.cat([cur_m_g, torch.ones((bsz_g, 1), dtype=torch.long, device=device)], dim=-1)
            sp_g = (cur_m_g.sum(dim=-1, keepdim=True) - 1).clamp(min=0)
            so_g = model(input_ids=nxt_g.unsqueeze(-1), attention_mask=cur_m_g, position_ids=sp_g, past_key_values=pkv_g, use_cache=True, return_dict=True)
            pkv_g = so_g.past_key_values
            ls_g = so_g.logits[:, -1].float()
            for r_i in range(bsz_g):
                step_l_g[r_i].append(ls_g[r_i].detach())
            nxt_g = torch.multinomial(torch.softmax(ls_g / 0.6, dim=-1), num_samples=1).squeeze(-1)
            del so_g
            gen_cols_g.append(nxt_g.tolist())
            fin_g = fin_g | torch.isin(nxt_g, stop_tensor)
        del pkv_g, inp_g, msk_g, cur_m_g

    distill_episodes = []
    for r_i, gp in enumerate(generic_prompts):
        resp_ids = []
        for col in gen_cols_g:
            tid = col[r_i]
            if tid in stop_set:
                resp_ids.append(primary_eos)
                break
            resp_ids.append(tid)
        if len(resp_ids) < 8:
            continue
        n_k = min(len(resp_ids), len(step_l_g[r_i]))
        idx_k, lp_k = compress_topk_teacher_logits(torch.stack(step_l_g[r_i][:n_k], dim=0), top_k=64)
        q_short_ids = tok.encode(gp, add_special_tokens=False) + chat_end_ids
        r_trim = resp_ids[:n_k]
        distill_episodes.append({
            "s_full": (q_short_ids + r_trim)[:-1],
            "qlen": len(q_short_ids),
            "alen": len(r_trim),
            "t_ids": r_trim,
            "topk_idx": idx_k,
            "topk_lp": lp_k,
        })

    # 2. Also slice 8 uniform contiguous 240-token chunks across raw_prefix_text from start to finish!
    chunk_w = 240
    n_chunks = 8
    max_start = max(0, len(pref_ids) - chunk_w)
    starts = [int(round(i * max_start / max(n_chunks - 1, 1))) for i in range(n_chunks)]
    bridge_c = tok.encode("\n\nReproduce the exact passage and rules verbatim:\n", add_special_tokens=False) + chat_end_ids
    with torch.no_grad():
        for st_idx in starts:
            c_slice = pref_ids[st_idx : st_idx + chunk_w]
            if len(c_slice) < 16:
                continue
            l_seq = (sink_ids + pref_ids + bridge_c + c_slice)[:-1]
            q_len_l = len(sink_ids) + len(pref_ids) + len(bridge_c)
            inp_c = torch.tensor([l_seq], dtype=torch.long, device=device)
            out_c = model(input_ids=inp_c, attention_mask=torch.ones_like(inp_c), use_cache=False, return_dict=True)
            tl_c = out_c.logits[0, q_len_l - 1 : q_len_l - 1 + len(c_slice)].detach().float()
            idx_k, lp_k = compress_topk_teacher_logits(tl_c, top_k=64)
            distill_episodes.append({
                "s_full": (bridge_c + c_slice)[:-1],
                "qlen": len(bridge_c),
                "alen": len(c_slice),
                "t_ids": c_slice,
                "topk_idx": idx_k,
                "topk_lp": lp_k,
            })
            del out_c, inp_c

    # 3. Jointly optimize ParametricSoftmaxKVBank (weight_k, weight_beta, weight_v) + MLP LoRA (gate, up, down)!
    orig_attns = []
    orig_mlps = []
    wrappers = []
    mlp_named = []
    model.config.use_cache = False

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    try:
        for l_i, layer in enumerate(model.model.layers):
            banks[l_i].requires_grad_(True)
            banks[l_i].train()
            wrap = _make_parametric_kv_attn_wrapper(torch, nn, layer.self_attn, banks[l_i], apply_rotary_pos_emb)
            orig_attns.append((layer, layer.self_attn))
            layer.self_attn = wrap
            wrappers.append(wrap)

            for nm in ("gate_proj", "up_proj", "down_proj"):
                p_s = f"model.layers.{l_i}.mlp.{nm}"
                b_l = getattr(layer.mlp, nm)
                wm = ComposableLoRALinear.wrap_trainable_with_frozen_parent(torch, nn, b_l, rank=mlp_rank, alpha=2.0 * mlp_rank)
                orig_mlps.append((layer.mlp, nm, b_l))
                setattr(layer.mlp, nm, wm)
                mlp_named.append((p_s, wm))

        kv_params = [p for b in banks for p in (b.weight_k, b.weight_beta, b.weight_v)]
        mlp_params = [p for _n, w in mlp_named for p in (w.adapter_a, w.adapter_b)]
        opt = torch.optim.AdamW(
            [
                {"params": kv_params, "lr": 1.5e-3, "weight_decay": 0.0},
                {"params": mlp_params, "lr": 4.5e-4, "weight_decay": 0.01},
            ]
        )

        bsz_t = min(4, len(distill_episodes))
        rng = random.Random(seed)
        shuf = list(distill_episodes)

        for st in range(steps):
            if (st * bsz_t) % len(shuf) < bsz_t:
                rng.shuffle(shuf)
            decay = 1.0 - 0.80 * (st / float(max(steps - 1, 1)))
            opt.param_groups[0]["lr"] = 1.5e-3 * decay
            opt.param_groups[1]["lr"] = 4.5e-4 * decay
            opt.zero_grad(set_to_none=True)

            mb = [shuf[(st * bsz_t + j) % len(shuf)] for j in range(bsz_t)]
            ml = max(len(x["s_full"]) for x in mb)
            inp = torch.full((bsz_t, ml), pad_id, dtype=torch.long, device=device)
            pm = torch.zeros((bsz_t, ml), dtype=torch.long, device=device)
            for i, x in enumerate(mb):
                inp[i, : len(x["s_full"])] = torch.tensor(x["s_full"], dtype=torch.long, device=device)
                pm[i, : len(x["s_full"])] = 1
            pos = torch.arange(ml, dtype=torch.long, device=device).unsqueeze(0).expand(bsz_t, -1)
            for w in wrappers:
                w.active_local_pad_mask = pm

            out = model(input_ids=inp, position_ids=pos, use_cache=False, return_dict=True)
            losses = []
            for i, x in enumerate(mb):
                q0 = x["qlen"] - 1
                ssl = out.logits[i, q0 : q0 + x["alen"]].float()
                kl_l = sparse_topk_kl_loss(ssl, x["topk_idx"], x["topk_lp"])
                ce_l = F.cross_entropy(ssl, torch.tensor(x["t_ids"], dtype=torch.long, device=device))
                losses.append(1.1 * kl_l + 0.9 * ce_l)
            torch.stack(losses).mean().backward()
            torch.nn.utils.clip_grad_norm_(kv_params + mlp_params, 1.0)
            opt.step()
            del out, inp, pm, losses

        mlp_sd = {f"{p_s}.{ab}": getattr(w, ab).detach().cpu().clone() for p_s, w in mlp_named for ab in ("adapter_a", "adapter_b")}
        for b in banks:
            b.requires_grad_(False)
            b.eval()
    finally:
        for w in wrappers:
            w.active_local_pad_mask = None
        for mod_m, nm, bl in reversed(orig_mlps):
            setattr(mod_m, nm, bl)
        for layer, orig_sa in reversed(orig_attns):
            layer.self_attn = orig_sa

    torch.cuda.synchronize()
    return mlp_sd, time.perf_counter() - t0


def _run_domain_pure_kv_weights_worker(domain: str, model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    import torch
    from training_worker import _state, _tensor_digest
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.attention_matching_lora_n200_study import _load_qwen8b_sdpa
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p

    device, tok, model, init_sha, primary_eos, pad_id, stop_set, stop_tensor = _load_qwen8b_sdpa(model_path)
    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]

    forb = {json.dumps(s["input"], sort_keys=True) for s in pub[domain]["seeds"]}
    forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[domain]["unlabeled"])
    forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[domain]["blind_test_inputs"])
    eval200 = _build_sealed_n200_eval_suite(domain, forb)

    # Split ONLY between [Entire Cached Context Prefix] and [Incoming User Query] — ZERO splitting inside the prefix!
    sample_long_content = render_cot_messages(domain, eval200[0], pub, is_long=True)[0]["content"]
    query_boundary = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    raw_entire_prefix_str, sample_q_suf = sample_long_content.split(query_boundary, 1)
    q_tail = sample_q_suf.split("\n\n", 1)[1]
    query_only_200 = [f"{query_boundary}{c['vignette']}\n\n{q_tail}" for c in eval200]

    def _score200(txts: list[str]) -> tuple[list[bool], str, float, float]:
        bools = []
        fm = 0
        for gt, ec in zip(txts, eval200):
            sc = score_structured_sop_prediction(domain, gt, ec["expected"])
            bools.append(bool(sc["strict_pass"]))
            fm += sc["matched_fields"]
        return bools, f"{sum(bools)}/200", round(sum(bools) / 200.0, 4), round(fm / 1000.0, 4)

    # Arm W4 (Mathematical Equivalence Verification on first 20 items + full MiB): 100% KV -> Pure Weights (0 KV cache!)
    banks_100, bytes_100, _ = _compile_entire_kv_cache_to_pure_weights(
        model, tok, raw_entire_prefix_str, ratio=1.0, seed=42, device=device
    )
    full_mib = round(bytes_100 / (1024.0 * 1024.0), 2)
    txts_100_sub, _, init_kv_100 = _generate_with_pure_weights_zero_prefix_kv(
        model, tok, banks_100, None, 8, query_only_200[:20],
        batch_size=20, max_new_tokens=160, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    ok_20_uncomp = sum(int(bool(score_structured_sop_prediction(domain, g, e["expected"])["strict_pass"])) for g, e in zip(txts_100_sub, eval200[:20]))
    del banks_100
    torch.cuda.empty_cache()

    # Arm W1: Closed-Form KV-to-Softmax-Weights (10% = 10x Compression, 0 Backward Steps, 0 Prefix KV Cache!)
    banks_10, bytes_10, sec_w1 = _compile_entire_kv_cache_to_pure_weights(
        model, tok, raw_entire_prefix_str, ratio=0.10, seed=42, device=device
    )
    w1_mib = round(bytes_10 / (1024.0 * 1024.0), 2)
    w1_txts, w1_ev_sec, w1_init_kv = _generate_with_pure_weights_zero_prefix_kv(
        model, tok, banks_10, None, 8, query_only_200,
        batch_size=25, max_new_tokens=160, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w1_bools, w1_sp, w1_rate, w1_facc = _score200(w1_txts)

    # Also test Joint Refinement on top of 10% Bank (Arm W1_Refined: 10% Softmax-KV Weights + r=8 MLP LoRA, 0 Prefix KV!)
    mlp_ad_10, ref10_sec = _joint_refine_pure_weights_uniform_no_splitting(
        model, tok, banks_10, raw_entire_prefix_str, mlp_rank=8, steps=45,
        primary_eos=primary_eos, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, seed=42, device=device,
    )
    mlp_mib = round(sum(t.numel() for t in mlp_ad_10.values()) * 2 / (1024.0 * 1024.0), 2)
    w1r_txts, w1r_ev_sec, w1r_init_kv = _generate_with_pure_weights_zero_prefix_kv(
        model, tok, banks_10, mlp_ad_10, 8, query_only_200,
        batch_size=25, max_new_tokens=160, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w1r_bools, w1r_sp, w1r_rate, w1r_facc = _score200(w1r_txts)
    del banks_10, mlp_ad_10
    torch.cuda.empty_cache()

    # Arm W2: Closed-Form KV-to-Softmax-Weights (20% = 5x Compression, 0 Backward Steps, 0 Prefix KV Cache!)
    banks_20, bytes_20, sec_w2 = _compile_entire_kv_cache_to_pure_weights(
        model, tok, raw_entire_prefix_str, ratio=0.20, seed=42, device=device
    )
    w2_mib = round(bytes_20 / (1024.0 * 1024.0), 2)
    w2_txts, w2_ev_sec, w2_init_kv = _generate_with_pure_weights_zero_prefix_kv(
        model, tok, banks_20, None, 8, query_only_200,
        batch_size=25, max_new_tokens=160, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w2_bools, w2_sp, w2_rate, w2_facc = _score200(w2_txts)

    # Arm W3: Closed-Form 20% + Uniform End-to-End Weight Refinement (0 Prefix KV, 0 Manual Splitting!)
    mlp_ad_20, ref20_sec = _joint_refine_pure_weights_uniform_no_splitting(
        model, tok, banks_20, raw_entire_prefix_str, mlp_rank=8, steps=45,
        primary_eos=primary_eos, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, seed=42, device=device,
    )
    w3_txts, w3_ev_sec, w3_init_kv = _generate_with_pure_weights_zero_prefix_kv(
        model, tok, banks_20, mlp_ad_20, 8, query_only_200,
        batch_size=25, max_new_tokens=160, pad_id=pad_id, stop_set=stop_set, stop_tensor=stop_tensor, device=device,
    )
    w3_bools, w3_sp, w3_rate, w3_facc = _score200(w3_txts)
    del banks_20, mlp_ad_20
    torch.cuda.empty_cache()

    if _tensor_digest(_state(model)) != init_sha:
        raise RuntimeError(f"Base weights drifted in {domain} pure KV-to-Weight worker!")

    full_ref = (
        {"strict_pass_200": "132/200", "strict_pass_rate": 0.66, "field_accuracy_1000": 0.806, "eval_200_seconds": 452.14, "kv_cache_mib": full_mib}
        if domain == "med_triage"
        else {"strict_pass_200": "166/200", "strict_pass_rate": 0.83, "field_accuracy_1000": 0.873, "eval_200_seconds": 318.57, "kv_cache_mib": full_mib}
    )

    rep = {
        "domain": domain,
        "eval_cases": 200,
        "eval_fields": 1000,
        "inference_prefix_kv_cache_tokens": 0,
        "verified_initial_dynamic_cache_len": max(init_kv_100, w1_init_kv, w1r_init_kv, w2_init_kv, w3_init_kv),
        "used_manual_example_splitting": False,
        "uncompressed_100pct_kv_to_weights_20case_sanity": f"{ok_20_uncomp}/20",
        "full_kv_cache_reference": full_ref,
        "old_pure_linear_lora_18min_reference": (
            {"strict_pass_rate": 0.185, "field_accuracy_1000": 0.508, "compile_seconds": 1093.7, "weight_mib": 83.25}
            if domain == "med_triage"
            else {"strict_pass_rate": 0.630, "field_accuracy_1000": 0.722, "compile_seconds": 1093.7, "weight_mib": 83.25}
        ),
        "arm_w1_closed_form_kv2weights_10pct_0backward": {
            "compile_gpu_seconds": round(sec_w1, 3),
            "pure_weight_mib": w1_mib,
            "compression_vs_full_kv": round(full_mib / max(w1_mib, 0.1), 2),
            "eval_200_seconds": round(w1_ev_sec, 2),
            "strict_pass_200": w1_sp,
            "strict_pass_rate": w1_rate,
            "field_accuracy_1000": w1_facc,
        },
        "arm_w1_refined_kv2weights_10pct_plus_uniform_kl": {
            "compile_gpu_seconds": round(sec_w1 + ref10_sec, 3),
            "pure_weight_mib": round(w1_mib + mlp_mib, 2),
            "compression_vs_full_kv": round(full_mib / max(w1_mib + mlp_mib, 0.1), 2),
            "eval_200_seconds": round(w1r_ev_sec, 2),
            "strict_pass_200": w1r_sp,
            "strict_pass_rate": w1r_rate,
            "field_accuracy_1000": w1r_facc,
            "mcnemar_vs_closed_form_10pct": exact_mcnemar_two_sided_p(w1r_bools, w1_bools),
        },
        "arm_w2_closed_form_kv2weights_20pct_0backward": {
            "compile_gpu_seconds": round(sec_w2, 3),
            "pure_weight_mib": w2_mib,
            "compression_vs_full_kv": round(full_mib / max(w2_mib, 0.1), 2),
            "eval_200_seconds": round(w2_ev_sec, 2),
            "strict_pass_200": w2_sp,
            "strict_pass_rate": w2_rate,
            "field_accuracy_1000": w2_facc,
        },
        "arm_w3_refined_kv2weights_20pct_plus_uniform_kl": {
            "compile_gpu_seconds": round(sec_w2 + ref20_sec, 3),
            "pure_weight_mib": round(w2_mib + mlp_mib, 2),
            "compression_vs_full_kv": round(full_mib / max(w2_mib + mlp_mib, 0.1), 2),
            "eval_200_seconds": round(w3_ev_sec, 2),
            "strict_pass_200": w3_sp,
            "strict_pass_rate": w3_rate,
            "field_accuracy_1000": w3_facc,
            "mcnemar_vs_closed_form_20pct": exact_mcnemar_two_sided_p(w3_bools, w2_bools),
        },
    }
    out_json.write_text(json.dumps(rep, indent=2) + "\n", "utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen8b-path", required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--domain", choices=["med_triage", "legal_compliance"], required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    _run_domain_pure_kv_weights_worker(
        args.domain,
        args.qwen8b_path,
        Path(args.repo_root).resolve(),
        Path(args.out_json),
    )


if __name__ == "__main__":
    main()
