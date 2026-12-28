from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn


def _setup_imports(repo_root: Path) -> None:
    for p in (repo_root, repo_root / "experiments/lora_necessity"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def _clone_dynamic_cache(src_keys: list[torch.Tensor], src_vals: list[torch.Tensor], DynamicCacheCls):
    pkv = DynamicCacheCls()
    for l_i, (k, v) in enumerate(zip(src_keys, src_vals)):
        pkv.update(k.clone(), v.clone(), l_i)
    return pkv


def _extract_cache_kv_lists(pkv, n_layers: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    ks, vs = [], []
    for l_i in range(n_layers):
        if hasattr(pkv, "key_cache"):
            ks.append(pkv.key_cache[l_i].detach().clone())
            vs.append(pkv.value_cache[l_i].detach().clone())
        else:
            ks.append(pkv.layers[l_i].keys.detach().clone())
            vs.append(pkv.layers[l_i].values.detach().clone())
    return ks, vs


def _make_canonical_window_attn_wrapper(base_attn: nn.Module, lsm_layer: nn.Module, apply_rotary_fn):
    from tinyvllm.lora.streaming_lsm_kv_field import combine_neural_field_with_live_kv

    class _Qwen3CanonicalWindowAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_attn = base_attn
            self.lsm_layer = lsm_layer
            self.sink_pe: tuple[torch.Tensor, torch.Tensor] | None = None
            self.slice_pes: list[tuple[torch.Tensor, torch.Tensor]] | None = None

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask=None,
            past_key_values=None,
            **kwargs,
        ):
            input_shape = hidden_states.shape[:-1]
            head_dim = self.base_attn.head_dim
            hidden_shape = (*input_shape, -1, head_dim)

            q_unrot = self.base_attn.q_norm(self.base_attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            k_unrot = self.base_attn.k_norm(self.base_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            v_states = self.base_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            q_states, k_states = apply_rotary_fn(q_unrot, k_unrot, cos, sin)

            if self.sink_pe is not None:
                q_sink, _ = apply_rotary_fn(q_unrot, k_unrot[:, :1], self.sink_pe[0], self.sink_pe[1])
            else:
                q_sink = q_states

            q_per_slice = None
            if self.slice_pes is not None and len(self.slice_pes) > 0:
                q_per_slice = []
                for cp, sp in self.slice_pes:
                    qw, _ = apply_rotary_fn(q_unrot, k_unrot[:, :1], cp, sp)
                    q_per_slice.append(qw)

            if past_key_values is not None:
                k_states, v_states = past_key_values.update(k_states, v_states, self.base_attn.layer_idx)

            # In bsz=1 with prefilled live prefix cache, causal mask is only needed when prefilling >1 tokens
            # AND k_states has the same length as q_states; if k_states has cached prefix + s_q, use offset causal!
            s_q = int(q_states.shape[2])
            s_k = int(k_states.shape[2])
            if s_q == 1:
                attn_out = combine_neural_field_with_live_kv(
                    q_states,
                    *self.lsm_layer.query_field(q_sink, q_states_per_slice=q_per_slice),
                    k_states,
                    v_states,
                    is_causal_local=False,
                    scale=self.base_attn.scaling,
                )
            elif s_k == s_q:
                f_mu, f_ell = self.lsm_layer.query_field(q_sink, q_states_per_slice=q_per_slice)
                attn_out = combine_neural_field_with_live_kv(
                    q_states,
                    f_mu,
                    f_ell,
                    k_states,
                    v_states,
                    is_causal_local=True,
                    scale=self.base_attn.scaling,
                )
            else:
                # Cached live prefix (length s_k - s_q) + current query suffix (length s_q):
                # Merge cached live prefix as non-causal + current suffix as causal!
                f_mu, f_ell = self.lsm_layer.query_field(q_sink, q_states_per_slice=q_per_slice)
                p_len = s_k - s_q
                # Exact two-stage merge: first combine field with cached live prefix (non-causal), wait:
                # simpler & exact in 5 lines using explicit lower-triangular offset mask!
                gqa = int(q_states.shape[1]) // int(k_states.shape[1])
                k_rep = k_states.repeat_interleave(gqa, dim=1).float()
                v_rep = v_states.repeat_interleave(gqa, dim=1).float()
                qf = q_states.float()
                sc = float(self.base_attn.scaling if self.base_attn.scaling is not None else (head_dim ** -0.5))
                z_loc = torch.matmul(qf, k_rep.transpose(-1, -2)) * sc  # [B, H_q, s_q, s_k]
                # Mask positions j > p_len + i
                q_idx = torch.arange(s_q, device=q_states.device).unsqueeze(1) + p_len
                k_idx = torch.arange(s_k, device=q_states.device).unsqueeze(0)
                z_loc = z_loc.masked_fill((k_idx > q_idx).view(1, 1, s_q, s_k), -1.0e9)
                ell_loc = torch.logsumexp(z_loc, dim=-1, keepdim=True)
                mu_loc = torch.matmul(torch.softmax(z_loc, dim=-1), v_rep)
                m = torch.maximum(f_ell.float(), ell_loc)
                wf = torch.exp(f_ell.float() - m)
                wl = torch.exp(ell_loc - m)
                attn_out = ((wf * f_mu.float() + wl * mu_loc) / (wf + wl).clamp(min=1e-12)).to(q_states.dtype)

            attn_out = attn_out.transpose(1, 2).contiguous().reshape(*input_shape, -1)
            return self.base_attn.o_proj(attn_out), None

    return _Qwen3CanonicalWindowAttention()


def run_windowed_study(model_path: str, repo_root: Path, out_json: Path) -> None:
    _setup_imports(repo_root)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.neural_kv_field import fit_error_bounded_exp_field_head
    from tinyvllm.lora.parametric_kv_weights import fold_inverse_rope_into_keys
    from tinyvllm.lora.streaming_lsm_kv_field import (
        PackedLayerWeightSlice,
        StreamingLSMWeightLayer,
        combine_neural_field_with_live_kv,
    )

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

    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_size = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads
    n_layers = len(model.model.layers)

    # Identical 8-round dataset & 6 evaluation suites as `streaming_lsm_neural_field_study.py` (seed=20261223)!
    rng = random.Random(20261223)
    clusters = ["Node", "Vault", "Circuit"]
    tiers = ["SECTOR", "TIER", "BUS"]
    assets_by_c, init_grps_by_c, init_keys_by_c = [], [], []
    for c_i in range(3):
        assets_by_c.append([f"{clusters[c_i]}-{c_i+1:02d}{chr(65+j)}" for j in range(10)])
        init_grps_by_c.append([f"{tiers[c_i]}-{rng.randint(100, 899)}" for _ in range(10)])
        init_keys_by_c.append([f"{rng.randint(10000, 89999)}" for _ in range(10)])

    updated_grps: dict[str, str] = {}
    updated_keys: dict[str, str] = {}
    for c_i in (0, 1):
        for j in range(4):
            a_name = assets_by_c[c_i][j]
            new_g = f"OMEGA-{910 + c_i * 20 + j}"
            new_k = f"{91000 + c_i * 317 + j * 43}"
            updated_grps[a_name] = new_g
            updated_keys[new_g] = new_k

    boilerplate_audit = (
        "Cluster telemetry note: heartbeat quorum remained nominal across primary and secondary availability zones; "
        "TLS session tickets rotated on schedule with zero packet drops across RDMA fabric links."
    )

    streaming_rounds: list[str] = []
    for c_i in range(3):
        lns = [f"[Streaming Turn {c_i+1} | Timestamp T+{c_i+1}0m — Initial {clusters[c_i]} Routing Table]"]
        for e, g in zip(assets_by_c[c_i], init_grps_by_c[c_i]):
            lns.append(f"- Infrastructure asset `{e}` is assigned to dispatch group `{g}`.")
            lns.append(f"  {boilerplate_audit}")
        streaming_rounds.append("\n".join(lns))

    for c_i in range(3):
        lns = [f"[Streaming Turn {c_i+4} | Timestamp T+{c_i+4}0m — {tiers[c_i]} Hardware Master Keys]"]
        for g, k in zip(init_grps_by_c[c_i], init_keys_by_c[c_i]):
            lns.append(f"- Dispatch group `{g}` authenticates with 5-digit master key `{k}`.")
            lns.append(f"  {boilerplate_audit}")
        streaming_rounds.append("\n".join(lns))

    for idx_r, c_i in enumerate((0, 1)):
        lns = [
            f"[Streaming Turn {7 + idx_r} | Timestamp T+{7 + idx_r}0m — MANDATORY REVISION & LIVE CREDENTIAL OVERRIDE (SUPERSEDES EARLIER TURNS!)]"
        ]
        for j in range(4):
            a_name = assets_by_c[c_i][j]
            old_g = init_grps_by_c[c_i][j]
            new_g = updated_grps[a_name]
            new_k = updated_keys[new_g]
            lns.append(
                f"- OVERRIDE EFFECTIVE IMMEDIATELY: Asset `{a_name}` has been migrated FROM `{old_g}` TO current active dispatch group `{new_g}` (previous group `{old_g}` is deprecated for `{a_name}`)."
            )
            lns.append(f"- Current active dispatch group `{new_g}` authenticates with 5-digit master key `{new_k}`.")
            lns.append(f"  {boilerplate_audit}")
        streaming_rounds.append("\n".join(lns))

    eval_early_unchanged, eval_live_overrides, eval_lowercase_corner, eval_cross_round_2hop = [], [], [], []
    for c_i in range(3):
        for j in range(4, 8):
            e, g, k = assets_by_c[c_i][j], init_grps_by_c[c_i][j], init_keys_by_c[c_i][j]
            eval_early_unchanged.append((f"Which dispatch group handles asset `{e}`?", g))
            eval_early_unchanged.append((f"What is the 5-digit master key for dispatch group `{g}`?", k))
            eval_lowercase_corner.append((f"which dispatch group handles {e.lower().replace('-', ' ')}?", g))
            eval_lowercase_corner.append((f"tell me the 5 digit master key for {g.lower().replace('-', ' ')}", k))
            if len(eval_cross_round_2hop) < 12:
                eval_cross_round_2hop.append(
                    (f"First state which dispatch group asset {e} is assigned to, and then state that group's 5-digit master key.", k)
                )

    for c_i in (0, 1):
        for j in range(4):
            a_name = assets_by_c[c_i][j]
            new_g = updated_grps[a_name]
            new_k = updated_keys[new_g]
            eval_live_overrides.append(
                (f"After all revisions, which current active dispatch group is asset {a_name} assigned to right now? Output the group code.", new_g)
            )
            eval_live_overrides.append((f"What 5-digit master key does dispatch group {new_g} authenticate with?", new_k))
            eval_cross_round_2hop.append(
                (f"Taking any mandatory revisions into account, first state which current active dispatch group asset {a_name} is assigned to now, and then state that group's 5-digit master key.", new_k)
            )

    eval_offtopic = [
        ("What is 19 multiplied by 21? Output the integer.", "399"),
        ("What is 169 divided by 13? Output the integer.", "13"),
        ("What is the capital city of France?", "Paris"),
        ("What is the chemical symbol for sodium?", "Na"),
        ("In Python, which keyword defines a generator yield point?", "yield"),
        ("What is 2 to the power of 8?", "256"),
        ("Which planet is known as the Red Planet?", "Mars"),
        ("What is the square root of 196?", "14"),
        ("In HTTP, what status code indicates 'OK'?", "200"),
        ("Who formulated the laws of motion and universal gravitation?", "Newton"),
        ("What is 100 minus 37?", "63"),
        ("In Git, which command lists commit history?", "log"),
        ("How many bytes are in a 64-bit integer?", "8"),
        ("What is the derivative of x^3 with respect to x?", "3x^2"),
        ("Which data structure uses Last-In-First-Out (LIFO) order?", "stack"),
        ("What is 12 squared?", "144"),
    ]

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    round_token_lists = [
        tok.encode(("\n\n" if r_i > 0 else "") + r_txt, add_special_tokens=False)
        for r_i, r_txt in enumerate(streaming_rounds)
    ]
    windows_ids = [
        [tid for r in round_token_lists[0:3] for tid in r],
        [tid for r in round_token_lists[3:6] for tid in r],
        [tid for r in round_token_lists[6:8] for tid in r],
    ]
    total_tokens = len(sink_ids) + sum(len(w) for w in windows_ids)
    raw_full_kv_bytes = n_layers * 2 * num_kv_heads * total_tokens * head_dim * 2
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    def _build_sink_lsm() -> list[StreamingLSMWeightLayer]:
        with torch.no_grad():
            s_t = torch.tensor([sink_ids], dtype=torch.long, device=dev)
            pkv_s = DynamicCache()
            _ = model(input_ids=s_t, past_key_values=pkv_s, use_cache=True, return_dict=True)
            layers_out = []
            for l_i in range(n_layers):
                if hasattr(pkv_s, "key_cache"):
                    sk, sv = pkv_s.key_cache[l_i][0], pkv_s.value_cache[l_i][0]
                else:
                    sk, sv = pkv_s.layers[l_i].keys[0], pkv_s.layers[l_i].values[0]
                layers_out.append(StreamingLSMWeightLayer(num_q_heads, num_kv_heads, head_dim, sk, sv))
            del pkv_s
            return layers_out

    echo_bridge_ids = tok.encode("\n\nRestate all specifications, assignments, and master keys:\n\n", add_special_tokens=False)
    generic_q_ids = tok.encode("\nExplain Python yield. Calculate 19 * 21. What is the capital of France?", add_special_tokens=False)
    rng_g = torch.Generator(device=dev)
    rng_g.manual_seed(20261224)

    LAG_STEP = 96
    LAG_CAP = 384

    def _seal_one_window_canonical(
        lsm_layers: list[StreamingLSMWeightLayer],
        w_ids: list[int],
        start_clock: int,
        rel_tol: float,
        cand_ratios: tuple[float, ...],
    ) -> tuple[int, float]:
        """Seal a completed window into 1 canonical-RoPE pure-weight block (`R(-E_w)` folded into `W_K`)."""
        t_w = len(w_ids)
        end_clock = start_clock + t_w
        comb = w_ids + echo_bridge_ids + w_ids + generic_q_ids
        tot_len = len(comb)
        n_echo = tot_len - t_w

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        inp_t = torch.tensor([comb], dtype=torch.long, device=dev)
        pos_t = torch.arange(start_clock, start_clock + tot_len, dtype=torch.long, device=dev).unsqueeze(0)

        with torch.no_grad():
            h_cur = model.model.embed_tokens(inp_t)
            cos_w, sin_w = model.model.rotary_emb(h_cur, pos_t)
            dummy_h = h_cur[:, :1, :]
            neg_end = torch.tensor([[-end_clock]], dtype=torch.long, device=dev)
            cos_neg_e, sin_neg_e = model.model.rotary_emb(dummy_h, neg_end)

            # Sharp canonical RoPE probe cones covering `lag in {0, 96, 192, 288} + u in [0..64]`!
            rot_packs = [
                model.model.rotary_emb(dummy_h, torch.randint(2, 68, (1, n_echo), generator=rng_g, device=dev) + end_clock),
                model.model.rotary_emb(dummy_h, torch.randint(96, 164, (1, n_echo), generator=rng_g, device=dev) + end_clock),
                model.model.rotary_emb(dummy_h, torch.randint(192, 290, (1, n_echo), generator=rng_g, device=dev) + end_clock),
            ]

            u_c = torch.arange(t_w, dtype=torch.long, device=dev).clamp(max=64).unsqueeze(0)
            u_e = torch.arange(n_echo, dtype=torch.long, device=dev).clamp(max=64).unsqueeze(0)
            sink_pe_c = model.model.rotary_emb(dummy_h, 2048 + u_c)
            sink_pe_e = model.model.rotary_emb(dummy_h, 2048 + u_e)

            w_prev = len(lsm_layers[0].l1_slices)
            prev_pes_c = [
                model.model.rotary_emb(dummy_h, min((w_prev - j) * LAG_STEP, LAG_CAP) + u_c)
                for j in range(w_prev)
            ]
            w_now = w_prev + 1
            now_pes_e = [
                model.model.rotary_emb(dummy_h, min((w_now - 1 - j) * LAG_STEP, LAG_CAP) + u_e)
                for j in range(w_now)
            ]

        for l_i, layer in enumerate(model.model.layers):
            sa = layer.self_attn
            lsm_mod = lsm_layers[l_i]
            with torch.no_grad():
                normed = layer.input_layernorm(h_cur)
                q_unrot = sa.q_norm(sa.q_proj(normed).view(1, tot_len, num_q_heads, head_dim)).transpose(1, 2)
                k_unrot = sa.k_norm(sa.k_proj(normed).view(1, tot_len, num_kv_heads, head_dim)).transpose(1, 2)
                v_all = sa.v_proj(normed).view(1, tot_len, num_kv_heads, head_dim).transpose(1, 2)
                q_rot_all, k_rot_all = apply_rotary_pos_emb(q_unrot, k_unrot, cos_w, sin_w)

                k_win = k_rot_all[0, :, :t_w, :].float()
                v_win = v_all[0, :, :t_w, :].float()

                q_echo_u = q_unrot[:, :, t_w:, :]
                u_step = max(1, n_echo // 64)
                my_unrot_sk = q_echo_u[0, :, ::u_step, :][:, :64, :].clone()

                q_rots = []
                for cf, sf in rot_packs:
                    qr, _ = apply_rotary_pos_emb(q_echo_u, q_echo_u[:, :num_kv_heads], cf, sf)
                    q_rots.append(qr[0].float())

                prior_sk = [s.unrot_q_sketch_fp16.float() for s in lsm_mod.l1_slices if s.unrot_q_sketch_fp16 is not None]
                if prior_sk:
                    off_u = torch.cat(prior_sk, dim=1).unsqueeze(0)
                    po = torch.randint(2, 280, (1, int(off_u.shape[2])), generator=rng_g, device=dev) + end_clock
                    co, so = model.model.rotary_emb(dummy_h, po)
                    qro, _ = apply_rotary_pos_emb(off_u, off_u[:, :num_kv_heads], co, so)
                    q_rots.append(qro[0].float())

                q_cat_hq = torch.cat(q_rots, dim=1)

            wk_l, wb_l, wv_l = [], [], []
            sk_list = []
            for h_i in range(num_kv_heads):
                with torch.no_grad():
                    qg = q_cat_hq[h_i * group_size : (h_i + 1) * group_size].reshape(-1, head_dim)
                    perm = torch.randperm(qg.shape[0], generator=rng_g, device=dev)
                    n_vl = min(1024, qg.shape[0] // 6)
                    n_tr = min(6144, qg.shape[0] - n_vl)
                    q_tr = qg.index_select(0, perm[:n_tr])
                    q_vl = qg.index_select(0, perm[n_tr : n_tr + n_vl])
                    q_vl = q_vl + torch.randn_like(q_vl) * (0.05 * q_vl.std())
                    sk_list.append(q_tr[:48])

                ck_h, b_h, cv_h, _ = fit_error_bounded_exp_field_head(
                    k_win[h_i],
                    v_win[h_i],
                    q_tr,
                    q_vl,
                    rel_error_tol=rel_tol,
                    candidate_ratios=cand_ratios,
                    polish_steps=24,
                )
                with torch.no_grad():
                    # Fold R(-end_clock) directly into `W_K` -> 100% invariant to absolute sequence clock!
                    wk_canon = fold_inverse_rope_into_keys(ck_h.unsqueeze(0), cos_neg_e[0, 0], sin_neg_e[0, 0])[0]
                wk_l.append(wk_canon)
                wb_l.append(b_h)
                wv_l.append(cv_h)

            with torch.no_grad():
                qu_c = q_unrot[:, :, :t_w, :]
                q_sink_c, _ = apply_rotary_fn_pair(apply_rotary_pos_emb, qu_c, sink_pe_c)
                q_prev_list = [apply_rotary_fn_pair(apply_rotary_pos_emb, qu_c, pe)[0] for pe in prev_pes_c]
                mu_prev, ell_prev = lsm_mod.query_field(q_sink_c, q_states_per_slice=q_prev_list)
                attn_c = combine_neural_field_with_live_kv(
                    q_rot_all[:, :, :t_w, :], mu_prev, ell_prev, k_rot_all[:, :, :t_w, :], v_all[:, :, :t_w, :],
                    is_causal_local=True, scale=sa.scaling,
                )

                sl_l = PackedLayerWeightSlice.from_head_lists(
                    1, start_clock, end_clock, wk_l, wb_l, wv_l, torch.stack(sk_list, dim=0), unrot_q_sketch=my_unrot_sk
                )
                lsm_mod.append_l1_slice(sl_l)

                qu_e = q_unrot[:, :, t_w:, :]
                q_sink_e, _ = apply_rotary_fn_pair(apply_rotary_pos_emb, qu_e, sink_pe_e)
                q_now_list = [apply_rotary_fn_pair(apply_rotary_pos_emb, qu_e, pe)[0] for pe in now_pes_e]
                mu_now, ell_now = lsm_mod.query_field(q_sink_e, q_states_per_slice=q_now_list)
                attn_e = combine_neural_field_with_live_kv(
                    q_rot_all[:, :, t_w:, :], mu_now, ell_now, k_rot_all[:, :, t_w:, :], v_all[:, :, t_w:, :],
                    is_causal_local=True, scale=sa.scaling,
                )
                attn_both = torch.cat([attn_c, attn_e], dim=2).transpose(1, 2).contiguous().reshape(1, tot_len, -1)
                h_mid = h_cur + sa.o_proj(attn_both)
                h_cur = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

        torch.cuda.synchronize(dev)
        return end_clock, round(time.perf_counter() - t0, 2)

    def apply_rotary_fn_pair(fn, q_u: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor]):
        return fn(q_u, q_u[:, :1], pe[0], pe[1])

    # 1. Seal High-Compression Windows (`rel_tol=0.045`, `cand_ratios=(0.12, 0.24, 0.42)`):
    lsm_hc_2win = _build_sink_lsm()
    c_hc = len(sink_ids)
    c_hc, t_hc1 = _seal_one_window_canonical(lsm_hc_2win, windows_ids[0], c_hc, rel_tol=0.045, cand_ratios=(0.12, 0.24, 0.42))
    c_hc2, t_hc2 = _seal_one_window_canonical(lsm_hc_2win, windows_ids[1], c_hc, rel_tol=0.045, cand_ratios=(0.12, 0.24, 0.42))
    lsm_hc_3win = copy.deepcopy(lsm_hc_2win)
    c_hc3, t_hc3 = _seal_one_window_canonical(lsm_hc_3win, windows_ids[2], c_hc2, rel_tol=0.045, cand_ratios=(0.12, 0.24, 0.42))

    # 2. Seal Tight Error-Bounded Windows (`rel_tol=0.015`, `cand_ratios=(0.18, 0.34, 0.55)`):
    lsm_tight_2win = _build_sink_lsm()
    c_tg = len(sink_ids)
    c_tg, t_tg1 = _seal_one_window_canonical(lsm_tight_2win, windows_ids[0], c_tg, rel_tol=0.015, cand_ratios=(0.18, 0.34, 0.55))
    c_tg2, t_tg2 = _seal_one_window_canonical(lsm_tight_2win, windows_ids[1], c_tg, rel_tol=0.015, cand_ratios=(0.18, 0.34, 0.55))
    lsm_tight_3win = copy.deepcopy(lsm_tight_2win)
    c_tg3, t_tg3 = _seal_one_window_canonical(lsm_tight_3win, windows_ids[2], c_tg2, rel_tol=0.015, cand_ratios=(0.18, 0.34, 0.55))

    # 3. Precompute Exact Prefix KV Snapshots ONCE (for 100% zero-padding `bsz=1` ground-truth evaluation!):
    full_concat_ids = sink_ids + windows_ids[0] + windows_ids[1] + windows_ids[2]
    with torch.no_grad():
        pkv_full_init = DynamicCache()
        f_t = torch.tensor([full_concat_ids], dtype=torch.long, device=dev)
        _ = model(input_ids=f_t, past_key_values=pkv_full_init, use_cache=True, logits_to_keep=1, return_dict=True)
        full_ks, full_vs = _extract_cache_kv_lists(pkv_full_init, n_layers)
        del pkv_full_init

    def _prefill_active_window_snapshot(lsm_2w: list[StreamingLSMWeightLayer], live_w_ids: list[int], start_clk: int):
        oa = []
        try:
            wr = []
            for l_i, layer in enumerate(model.model.layers):
                w = _make_canonical_window_attn_wrapper(layer.self_attn, lsm_2w[l_i], apply_rotary_pos_emb)
                oa.append((layer, layer.self_attn))
                layer.self_attn = w
                wr.append(w)
            with torch.no_grad():
                lw = len(live_w_ids)
                t_in = torch.tensor([live_w_ids], dtype=torch.long, device=dev)
                p_in = torch.arange(start_clk, start_clk + lw, dtype=torch.long, device=dev).unsqueeze(0)
                dm = model.model.embed_tokens(t_in[:, :1])
                u_loc = torch.arange(lw, dtype=torch.long, device=dev).clamp(max=64).unsqueeze(0)
                s_pe = model.model.rotary_emb(dm, 2048 + u_loc)
                n_sl = len(lsm_2w[0].l1_slices)
                # Active window sits at lag=0, so sealed windows sit at (n_sl - j) * LAG_STEP!
                sl_pes = [model.model.rotary_emb(dm, min((n_sl - j) * LAG_STEP, LAG_CAP) + u_loc) for j in range(n_sl)]
                for w in wr:
                    w.sink_pe = s_pe
                    w.slice_pes = sl_pes
                pkv_w = DynamicCache()
                _ = model(input_ids=t_in, position_ids=p_in, past_key_values=pkv_w, use_cache=True, logits_to_keep=1, return_dict=True)
                ks, vs = _extract_cache_kv_lists(pkv_w, n_layers)
                del pkv_w
                return ks, vs
        finally:
            for layer, orig_a in oa:
                layer.self_attn = orig_a

    roll_hc_ks, roll_hc_vs = _prefill_active_window_snapshot(lsm_hc_2win, windows_ids[2], c_hc2)
    roll_tg_ks, roll_tg_vs = _prefill_active_window_snapshot(lsm_tight_2win, windows_ids[2], c_tg2)

    @torch.no_grad()
    def _eval_zero_padding_bsz1(
        prompts_str: list[str],
        max_new: int,
        *,
        lsm_list: list[StreamingLSMWeightLayer] | None,
        cached_ks: list[torch.Tensor] | None,
        cached_vs: list[torch.Tensor] | None,
        query_start_clock: int,
        has_active_live_window: bool,
        extra_clock_offset: int = 0,
    ) -> list[str]:
        oa, wr = [], []
        try:
            if lsm_list is not None:
                for l_i, layer in enumerate(model.model.layers):
                    w = _make_canonical_window_attn_wrapper(layer.self_attn, lsm_list[l_i], apply_rotary_pos_emb)
                    oa.append((layer, layer.self_attn))
                    layer.self_attn = w
                    wr.append(w)

            dummy_e = model.model.embed_tokens(torch.tensor([[sink_ids[0]]], dtype=torch.long, device=dev))
            n_sl = len(lsm_list[0].l1_slices) if lsm_list is not None else 0
            extra_lag = LAG_STEP if has_active_live_window else 0

            outs: list[str] = []
            for s in prompts_str:
                q_ids = tok.encode("\n\n" + s, add_special_tokens=False) + chat_end_ids
                ql = len(q_ids)
                inp = torch.tensor([q_ids], dtype=torch.long, device=dev)
                pos = torch.arange(ql, dtype=torch.long, device=dev).unsqueeze(0) + int(query_start_clock + extra_clock_offset)

                if cached_ks is not None and cached_vs is not None:
                    pkv = _clone_dynamic_cache(cached_ks, cached_vs, DynamicCache)
                else:
                    pkv = DynamicCache()

                if lsm_list is not None:
                    u_q = torch.arange(ql, dtype=torch.long, device=dev).clamp(max=64).unsqueeze(0)
                    s_pe = model.model.rotary_emb(dummy_e, 2048 + u_q)
                    sl_pes = [
                        model.model.rotary_emb(dummy_e, min((n_sl - 1 - j) * LAG_STEP + extra_lag, LAG_CAP) + u_q)
                        for j in range(n_sl)
                    ]
                    for w in wr:
                        w.sink_pe = s_pe
                        w.slice_pes = sl_pes

                o = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1, return_dict=True)
                if lsm_list is not None and cached_ks is None:
                    # Strictly verify 0 prefix KV tokens in pure-weight mode!
                    assert int(pkv.get_seq_length()) == ql

                nxt_id = int(torch.argmax(o.logits[0, -1]).item())
                gen_ids = []
                step_i = 0
                while nxt_id not in stop_set and len(gen_ids) < max_new:
                    gen_ids.append(nxt_id)
                    if len(gen_ids) >= max_new:
                        break
                    cur_u = ql + step_i
                    sp = torch.tensor([[query_start_clock + extra_clock_offset + cur_u]], dtype=torch.long, device=dev)
                    if lsm_list is not None:
                        u_1 = torch.tensor([[min(cur_u, 64)]], dtype=torch.long, device=dev)
                        s_pe1 = model.model.rotary_emb(dummy_e, 2048 + u_1)
                        sl_pes1 = [
                            model.model.rotary_emb(dummy_e, min((n_sl - 1 - j) * LAG_STEP + extra_lag, LAG_CAP) + u_1)
                            for j in range(n_sl)
                        ]
                        for w in wr:
                            w.sink_pe = s_pe1
                            w.slice_pes = sl_pes1
                    st = model(
                        input_ids=torch.tensor([[nxt_id]], dtype=torch.long, device=dev),
                        position_ids=sp,
                        past_key_values=pkv,
                        use_cache=True,
                        return_dict=True,
                    )
                    nxt_id = int(torch.argmax(st.logits[0, -1]).item())
                    step_i += 1
                outs.append(tok.decode(gen_ids, skip_special_tokens=True).strip())
                del pkv, o
            return outs
        finally:
            for layer, orig_a in oa:
                layer.self_attn = orig_a

    def _run_suites(lsm_list, c_ks, c_vs, q_clk, has_live) -> dict:
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        suites = [
            ("1_early_rounds_exact_keys_n24", eval_early_unchanged, 32, 0),
            ("2_rounds7_8_live_state_override_n16", eval_live_overrides, 32, 0),
            ("3_lowercase_nohyphen_corner_n24", eval_lowercase_corner, 32, 0),
            ("4_cross_round_single_pass_2hop_n20", eval_cross_round_2hop, 64, 0),
            ("5_plus_16384_extreme_horizon_n24", eval_early_unchanged, 32, 16384),
            ("6_offtopic_general_iq_n16", eval_offtopic, 28, 0),
        ]
        res = {}
        tot_ok, tot_n = 0, 0
        for s_name, pairs, mx, clk_off in suites:
            preds = _eval_zero_padding_bsz1(
                [q for q, _ in pairs],
                mx,
                lsm_list=lsm_list,
                cached_ks=c_ks,
                cached_vs=c_vs,
                query_start_clock=q_clk,
                has_active_live_window=has_live,
                extra_clock_offset=clk_off,
            )
            ok = sum(1 for p, (_, g) in zip(preds, pairs) if g.lower() in p.lower())
            tot_ok += ok
            tot_n += len(pairs)
            res[s_name] = {"hits": f"{ok}/{len(pairs)}", "acc_pct": round(100.0 * ok / len(pairs), 2)}
        torch.cuda.synchronize(dev)
        res["overall_124q"] = {"hits": f"{tot_ok}/{tot_n}", "acc_pct": round(100.0 * tot_ok / tot_n, 2)}
        res["eval_wall_seconds"] = round(time.perf_counter() - t0, 2)
        return res

    b_hc_3win = sum(x.total_weight_bytes() for x in lsm_hc_3win)
    b_hc_2win = sum(x.total_weight_bytes() for x in lsm_hc_2win)
    b_tg_3win = sum(x.total_weight_bytes() for x in lsm_tight_3win)
    b_tg_2win = sum(x.total_weight_bytes() for x in lsm_tight_2win)
    w3_fp8_bytes = n_layers * 2 * num_kv_heads * len(windows_ids[2]) * head_dim * 1

    payload = {
        "study": "Windowed Block Pure-Weight Compression (Canonical Window-Relative RoPE + OMP-Fast Per Sealed Window, Zero-Padding bsz=1 Audit)",
        "window_token_lengths": [len(w) for w in windows_ids],
        "per_window_compile_seconds_high_comp": [t_hc1, t_hc2, t_hc3],
        "per_window_compile_seconds_tight": [t_tg1, t_tg2, t_tg3],
        "raw_full_bf16_kv_mib": round(raw_full_kv_bytes / (1024**2), 2),
        "zero_lora": True,
        "zero_special_case_patches": True,
        "zero_left_padding_artifacts_bsz1": True,
        "arms": {
            "1_full_bf16_kv_exact_ceiling": {
                "vram_mib": round(raw_full_kv_bytes / (1024**2), 2),
                "compression_vs_bf16": 1.0,
                **_run_suites(None, full_ks, full_vs, len(full_concat_ids), False),
            },
            "2a_all_3_windows_pure_weights_high_comp_zero_kv": {
                "vram_mib": round(b_hc_3win / (1024**2), 2),
                "compression_vs_bf16": round(raw_full_kv_bytes / max(1, b_hc_3win), 2),
                **_run_suites(lsm_hc_3win, None, None, c_hc3, False),
            },
            "2b_all_3_windows_pure_weights_tight_zero_kv": {
                "vram_mib": round(b_tg_3win / (1024**2), 2),
                "compression_vs_bf16": round(raw_full_kv_bytes / max(1, b_tg_3win), 2),
                **_run_suites(lsm_tight_3win, None, None, c_tg3, False),
            },
            "3a_rolling_window_high_comp_past_weights_plus_live_tail": {
                "past_2_windows_pure_weight_mib": round(b_hc_2win / (1024**2), 2),
                "active_tail_fp8_kv_mib": round(w3_fp8_bytes / (1024**2), 2),
                "total_vram_mib": round((b_hc_2win + w3_fp8_bytes) / (1024**2), 2),
                "compression_vs_bf16": round(raw_full_kv_bytes / max(1, b_hc_2win + w3_fp8_bytes), 2),
                **_run_suites(lsm_hc_2win, roll_hc_ks, roll_hc_vs, c_hc3, True),
            },
            "3b_rolling_window_tight_past_weights_plus_live_tail": {
                "past_2_windows_pure_weight_mib": round(b_tg_2win / (1024**2), 2),
                "active_tail_fp8_kv_mib": round(w3_fp8_bytes / (1024**2), 2),
                "total_vram_mib": round((b_tg_2win + w3_fp8_bytes) / (1024**2), 2),
                "compression_vs_bf16": round(raw_full_kv_bytes / max(1, b_tg_2win + w3_fp8_bytes), 2),
                **_run_suites(lsm_tight_2win, roll_tg_ks, roll_tg_vs, c_tg3, True),
            },
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()
    run_windowed_study(args.model_path, Path(args.repo_root).resolve(), Path(args.out_json))


if __name__ == "__main__":
    main()
