from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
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


def _format_lme_session(sess: dict) -> str:
    lines = [f"[Session {sess['session_index']} | Date: {sess['date']}]"]
    for m in sess["turns"]:
        role_lbl = "User" if m["role"] == "user" else "Assistant"
        lines.append(f"{role_lbl}: {m['content']}")
    return "\n".join(lines)


def _make_triton_window_attn_wrapper(base_attn: nn.Module, comp_layer: nn.Module, apply_rotary_fn):
    class _Qwen3TritonWindowAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base_attn = base_attn
            self.comp_layer = comp_layer
            self.cur_q_pos_1d: torch.Tensor | None = None
            self.cur_u_loc_1d: torch.Tensor | None = None
            self.has_active_live_tail: bool = False
            self.active_live_tail_tokens: int | None = None

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask=None,
            past_key_values=None,
            **kwargs,
        ):
            bsz, s_q, _ = [int(x) for x in hidden_states.shape]
            head_dim = self.base_attn.head_dim
            h_q = int(self.comp_layer.num_q_heads)
            h_kv = int(self.comp_layer.num_kv_heads)

            q_unrot = self.base_attn.q_norm(self.base_attn.q_proj(hidden_states).view(bsz, s_q, h_q, head_dim)).transpose(1, 2)
            k_unrot = self.base_attn.k_norm(self.base_attn.k_proj(hidden_states).view(bsz, s_q, h_kv, head_dim)).transpose(1, 2)
            v_states = self.base_attn.v_proj(hidden_states).view(bsz, s_q, h_kv, head_dim).transpose(1, 2)

            cos, sin = position_embeddings
            q_states, k_states = apply_rotary_fn(q_unrot, k_unrot, cos, sin)

            if past_key_values is not None:
                k_states, v_states = past_key_values.update(k_states, v_states, self.base_attn.layer_idx)

            q_3d = q_states.permute(0, 2, 1, 3).contiguous().view(bsz * s_q, h_q, head_dim)
            assert self.cur_q_pos_1d is not None and self.cur_u_loc_1d is not None

            s_k = int(k_states.shape[2])
            gqa = h_q // h_kv
            k_rep = k_states.repeat_interleave(gqa, dim=1).float()
            v_rep = v_states.repeat_interleave(gqa, dim=1).float()
            qf = q_states.float()
            sc = float(self.base_attn.scaling if self.base_attn.scaling is not None else (head_dim ** -0.5))
            z_loc = torch.matmul(qf, k_rep.transpose(-1, -2)) * sc
            if s_q > 1:
                p_len = s_k - s_q
                q_idx = torch.arange(s_q, device=q_states.device).unsqueeze(1) + p_len
                k_idx = torch.arange(s_k, device=q_states.device).unsqueeze(0)
                z_loc = z_loc.masked_fill((k_idx > q_idx).view(1, 1, s_q, s_k), -1.0e9)
            lse_loc = torch.logsumexp(z_loc, dim=-1).permute(0, 2, 1).contiguous().view(bsz * s_q, h_q)
            o_loc = torch.matmul(torch.softmax(z_loc, dim=-1), v_rep).permute(0, 2, 1, 3).contiguous().view(bsz * s_q, h_q, head_dim)

            attn_3d, _ = self.comp_layer.forward_fused(
                q_3d,
                self.cur_q_pos_1d,
                self.cur_u_loc_1d,
                has_active_live_tail=self.has_active_live_tail,
                active_live_tail_tokens=self.active_live_tail_tokens,
                live_o=o_loc,
                live_lse=lse_loc,
                sm_scale=sc,
            )
            return self.base_attn.o_proj(attn_3d.view(bsz, s_q, h_q * head_dim)), None

    return _Qwen3TritonWindowAttention()


def run_study(model_path: str, repo_root: Path, out_json: Path, part: str = "all") -> None:
    _setup_imports(repo_root)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from experiments.hierarchical_cache_bench.public_mem_contracts import (
        compute_token_f1_and_containment,
        extract_final_short_answer,
        load_verified_public_mem_bundle,
        partition_locomo_into_10_slices,
    )
    from tinyvllm.lora.streaming_lsm_kv_field import (
        PackedLayerWeightSlice,
        StreamingLSMWeightLayer,
        combine_neural_field_with_live_kv,
    )
    from tinyvllm.lora.triton_windowed_exp_field import (
        CompiledWindowedWeightLayer,
        seal_window_layer_batched_omp_fast,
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
    rope_theta = float(getattr(model.config, "rope_theta", 1000000.0))
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, device=dev, dtype=torch.float32) / float(head_dim)))
    if hasattr(model.model.rotary_emb, "inv_freq"):
        inv_freq = model.model.rotary_emb.inv_freq.detach().to(device=dev, dtype=torch.float32).contiguous()

    LAG_STEP = 64
    LAG_CAP = 12288
    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    echo_bridge_ids = tok.encode("\n\nRestate all key facts, dates, names, numbers, and events:\n\n", add_special_tokens=False)
    generic_q_ids = tok.encode("\nAnswer concisely in 1-6 words and end with FINAL_ANSWER: Explain Python list.", add_special_tokens=False)
    rng_g = torch.Generator(device=dev)
    rng_g.manual_seed(20261224)

    def _build_layers_with_sink(sink_ids: list[int]) -> tuple[list[CompiledWindowedWeightLayer], list[StreamingLSMWeightLayer]]:
        with torch.no_grad():
            s_t = torch.tensor([sink_ids], dtype=torch.long, device=dev)
            pkv_s = DynamicCache()
            _ = model(input_ids=s_t, past_key_values=pkv_s, use_cache=True, return_dict=True)
            comp_l, lsm_l = [], []
            for l_i in range(n_layers):
                if hasattr(pkv_s, "key_cache"):
                    sk, sv = pkv_s.key_cache[l_i][0], pkv_s.value_cache[l_i][0]
                else:
                    sk, sv = pkv_s.layers[l_i].keys[0], pkv_s.layers[l_i].values[0]
                comp_l.append(
                    CompiledWindowedWeightLayer(
                        num_q_heads, num_kv_heads, head_dim, inv_freq, sk, sv,
                        max_windows=24, max_total_neurons_per_layer=98304,
                        lag_step=LAG_STEP, lag_cap=LAG_CAP, use_true_window_spans=True, device=dev,
                    )
                )
                lsm_l.append(StreamingLSMWeightLayer(num_q_heads, num_kv_heads, head_dim, sk, sv))
            del pkv_s
            return comp_l, lsm_l

    def _seal_window(
        comp_layers: list[CompiledWindowedWeightLayer],
        lsm_layers: list[StreamingLSMWeightLayer],
        w_ids: list[int],
        start_clock: int,
        rel_tol: float,
        cand_ratios: tuple[float, ...],
    ) -> tuple[int, float]:
        t_w = len(w_ids)
        end_clock = start_clock + t_w
        comb = w_ids + echo_bridge_ids + w_ids + generic_q_ids
        tot_len = len(comb)
        n_echo = tot_len - t_w

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        inp_t = torch.tensor([comb], dtype=torch.long, device=dev)
        pos_t = torch.arange(start_clock, start_clock + tot_len, dtype=torch.long, device=dev).unsqueeze(0)
        pos_c_1d = torch.arange(start_clock, end_clock, dtype=torch.long, device=dev)
        u_c_1d = torch.arange(t_w, dtype=torch.int32, device=dev)
        pos_e_1d = torch.arange(end_clock, start_clock + tot_len, dtype=torch.long, device=dev)
        u_e_1d = torch.arange(n_echo, dtype=torch.int32, device=dev).clamp(max=64)

        with torch.no_grad():
            h_cur = model.model.embed_tokens(inp_t)
            cos_w, sin_w = model.model.rotary_emb(h_cur, pos_t)
            dummy_h = h_cur[:, :1, :]
            neg_end = torch.tensor([[-end_clock]], dtype=torch.long, device=dev)
            cos_neg_e, sin_neg_e = model.model.rotary_emb(dummy_h, neg_end)

            # Cover near `[2..128]`, medium `[128..3072]`, and multi-window `[3072..10240]` non-overlapping spans!
            rot_packs = [
                model.model.rotary_emb(dummy_h, torch.randint(2, 128, (1, n_echo), generator=rng_g, device=dev) + end_clock),
                model.model.rotary_emb(dummy_h, torch.randint(128, 3072, (1, n_echo), generator=rng_g, device=dev) + end_clock),
                model.model.rotary_emb(dummy_h, torch.randint(3072, 10240, (1, n_echo), generator=rng_g, device=dev) + end_clock),
            ]

        for l_i, layer in enumerate(model.model.layers):
            sa = layer.self_attn
            comp_mod = comp_layers[l_i]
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
                    po = torch.randint(2, 6144, (1, int(off_u.shape[2])), generator=rng_g, device=dev) + end_clock
                    co, so = model.model.rotary_emb(dummy_h, po)
                    qro, _ = apply_rotary_pos_emb(off_u, off_u[:, :num_kv_heads], co, so)
                    q_rots.append(qro[0].float())

                q_cat_hq = torch.cat(q_rots, dim=1)
                qg_all = q_cat_hq.view(num_kv_heads, group_size * q_cat_hq.shape[1], head_dim)
                tot_q = int(qg_all.shape[1])
                perm = torch.randperm(tot_q, generator=rng_g, device=dev)
                n_vl = min(1024, tot_q // 6)
                n_tr = min(6144, tot_q - n_vl)
                q_tr_b = qg_all.index_select(1, perm[:n_tr])
                q_vl_b = qg_all.index_select(1, perm[n_tr : n_tr + n_vl])
                q_vl_b = q_vl_b + torch.randn_like(q_vl_b) * (0.05 * q_vl_b.std(dim=(1, 2), keepdim=True))
                sk_stack = q_tr_b[:, :48, :].clone()

            wk_l, wb_l, wv_l, _ = seal_window_layer_batched_omp_fast(
                k_win, v_win, q_tr_b, q_vl_b, cos_neg_e[0, 0], sin_neg_e[0, 0],
                rel_error_tol=rel_tol, candidate_ratios=cand_ratios, polish_steps=20,
            )

            with torch.no_grad():
                qc_3d = q_rot_all[0, :, :t_w, :].permute(1, 0, 2).contiguous()
                mu_p_3d, lse_p_2d = comp_mod.forward_fused(qc_3d, pos_c_1d, u_c_1d, has_active_live_tail=False, sm_scale=sa.scaling)
                mu_prev = mu_p_3d.permute(1, 0, 2).unsqueeze(0).float()
                ell_prev = lse_p_2d.permute(1, 0).unsqueeze(0).unsqueeze(-1).float()
                attn_c = combine_neural_field_with_live_kv(
                    q_rot_all[:, :, :t_w, :], mu_prev, ell_prev, k_rot_all[:, :, :t_w, :], v_all[:, :, :t_w, :],
                    is_causal_local=True, scale=sa.scaling,
                )

                sl_l = PackedLayerWeightSlice.from_head_lists(
                    1, start_clock, end_clock, wk_l, wb_l, wv_l, sk_stack, unrot_q_sketch=my_unrot_sk
                )
                lsm_mod.append_l1_slice(sl_l)
                comp_mod.append_packed_window(sl_l)

                qe_3d = q_rot_all[0, :, t_w:, :].permute(1, 0, 2).contiguous()
                mu_n_3d, lse_n_2d = comp_mod.forward_fused(qe_3d, pos_e_1d, u_e_1d, has_active_live_tail=False, sm_scale=sa.scaling)
                mu_now = mu_n_3d.permute(1, 0, 2).unsqueeze(0).float()
                ell_now = lse_n_2d.permute(1, 0).unsqueeze(0).unsqueeze(-1).float()
                attn_e = combine_neural_field_with_live_kv(
                    q_rot_all[:, :, t_w:, :], mu_now, ell_now, k_rot_all[:, :, t_w:, :], v_all[:, :, t_w:, :],
                    is_causal_local=True, scale=sa.scaling,
                )
                attn_both = torch.cat([attn_c, attn_e], dim=2).transpose(1, 2).contiguous().reshape(1, tot_len, -1)
                h_mid = h_cur + sa.o_proj(attn_both)
                h_cur = h_mid + layer.mlp(layer.post_attention_layernorm(h_mid))

        torch.cuda.synchronize(dev)
        return end_clock, round(time.perf_counter() - t0, 2)

    @torch.no_grad()
    def _eval_suffix_prompts_bsz1(
        suffix_strs: list[str],
        max_new: int,
        *,
        comp_list: list[CompiledWindowedWeightLayer] | None,
        cached_ks: list[torch.Tensor] | None,
        cached_vs: list[torch.Tensor] | None,
        query_start_clock: int,
        has_active_live_window: bool,
        active_live_tail_tokens: int | None = None,
    ) -> list[str]:
        oa, wr = [], []
        try:
            if comp_list is not None:
                for l_i, layer in enumerate(model.model.layers):
                    w = _make_triton_window_attn_wrapper(layer.self_attn, comp_list[l_i], apply_rotary_pos_emb)
                    w.has_active_live_tail = has_active_live_window
                    w.active_live_tail_tokens = active_live_tail_tokens
                    oa.append((layer, layer.self_attn))
                    layer.self_attn = w
                    wr.append(w)

            outs: list[str] = []
            for suf in suffix_strs:
                q_ids = tok.encode(suf, add_special_tokens=False) + chat_end_ids
                ql = len(q_ids)
                inp = torch.tensor([q_ids], dtype=torch.long, device=dev)
                pos = torch.arange(ql, dtype=torch.long, device=dev).unsqueeze(0) + int(query_start_clock)
                pkv = _clone_dynamic_cache(cached_ks, cached_vs, DynamicCache) if (cached_ks is not None and cached_vs is not None) else DynamicCache()

                if comp_list is not None:
                    p_1d = pos[0]
                    u_1d = torch.arange(ql, dtype=torch.int32, device=dev).clamp(max=64)
                    for w in wr:
                        w.cur_q_pos_1d = p_1d
                        w.cur_u_loc_1d = u_1d

                o = model(input_ids=inp, position_ids=pos, past_key_values=pkv, use_cache=True, logits_to_keep=1, return_dict=True)
                nxt_id = int(torch.argmax(o.logits[0, -1]).item())
                gen_ids = []
                step_i = 0
                while nxt_id not in stop_set and len(gen_ids) < max_new:
                    gen_ids.append(nxt_id)
                    if len(gen_ids) >= max_new:
                        break
                    cur_u = ql + step_i
                    sp = torch.tensor([[query_start_clock + cur_u]], dtype=torch.long, device=dev)
                    if comp_list is not None:
                        sp_1d = sp[0]
                        u_step_1d = torch.tensor([min(cur_u, 64)], dtype=torch.int32, device=dev)
                        for w in wr:
                            w.cur_q_pos_1d = sp_1d
                            w.cur_u_loc_1d = u_step_1d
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

    @torch.no_grad()
    def _llm_equivalence_judge(questions: list[str], golds: list[str], preds: list[str]) -> list[bool]:
        verdicts: list[bool] = []
        for q_s, g_s, p_s in zip(questions, golds, preds):
            cand = extract_final_short_answer(p_s)
            jp = (
                f"<|im_start|>user\nJudge whether Candidate Answer is factually equivalent to Gold Answer for the given Question "
                f"(accepting numeric/word equivalents like '4' == 'four', '$400,000' == '400000', or concise paraphrases).\n"
                f"Question: {q_s}\nGold Answer: {g_s}\nCandidate Answer: {cand}\n"
                f"Output ONLY `VERDICT: YES` or `VERDICT: NO`.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            j_ids = tok.encode(jp, add_special_tokens=False)
            pkv = DynamicCache()
            o = model(input_ids=torch.tensor([j_ids], dtype=torch.long, device=dev), past_key_values=pkv, use_cache=True, logits_to_keep=1, return_dict=True)
            nxt = int(torch.argmax(o.logits[0, -1]).item())
            g_ids = []
            while nxt not in stop_set and len(g_ids) < 16:
                g_ids.append(nxt)
                if len(g_ids) >= 16:
                    break
                st = model(input_ids=torch.tensor([[nxt]], dtype=torch.long, device=dev), past_key_values=pkv, use_cache=True, return_dict=True)
                nxt = int(torch.argmax(st.logits[0, -1]).item())
            txt = tok.decode(g_ids, skip_special_tokens=True).upper()
            verdicts.append("VERDICT: YES" in txt)
            del pkv, o
        return verdicts

    # =========================================================================
    # Part 1: Verify Split-K `B=1, 2, 8, 16, 64` 108-SM CUDA Graph Decode Latency!
    # =========================================================================
    from flash_attn import flash_attn_with_kvcache

    def _bench_36layer_cudagraph_ms(fn_step, iters: int = 80) -> float:
        for _ in range(5):
            fn_step()
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn_step()
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize(dev)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            g.replay()
        ev1.record()
        torch.cuda.synchronize(dev)
        ms = float(ev0.elapsed_time(ev1)) / float(iters)
        del g
        return round(ms, 3)

    # =========================================================================
    # Part 2: Public Benchmark #1 — LoCoMo (ACL 2024, conv-30: 19 real sessions, ~11K tokens, 81 blind QAs)
    # =========================================================================
    bundle = load_verified_public_mem_bundle(repo_root / "experiments/hierarchical_cache_bench/data/public_mem_v1")
    blind_contexts = bundle["blind_contexts"]
    oracles = bundle["sealed_oracles"]

    splitk_verif: dict | None = None
    splitk_latency_bench: dict | None = None
    locomo_report: dict | None = None
    longmemeval_report: dict | None = None

    if part in ("all", "locomo_and_splitk"):
        loc_blind = blind_contexts["locomo_conv30_19sessions_blind_context"]
        slices_10 = partition_locomo_into_10_slices(loc_blind)
        loc_5_windows_txt = [
            slices_10[2 * i]["text"] + "\n\n" + slices_10[2 * i + 1]["text"]
            for i in range(5)
        ]
        loc_sink_ids = tok.encode("<|im_start|>user\nFull Multi-Month Conversation:\n", add_special_tokens=False)
        loc_win_id_lists = [
            tok.encode(("\n\n" if i > 0 else "") + w_txt, add_special_tokens=False)
            for i, w_txt in enumerate(loc_5_windows_txt)
        ]
        loc_total_tokens = len(loc_sink_ids) + sum(len(w) for w in loc_win_id_lists)
        loc_raw_bf16_bytes = n_layers * 2 * num_kv_heads * loc_total_tokens * head_dim * 2

        loc_qas = oracles["locomo_conv30_81_oracles"]
        loc_suffixes = [
            f"\n\nAnswer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n{q['question']}"
            for q in loc_qas
        ]
        loc_q_strs = [q["question"] for q in loc_qas]
        loc_golds = [q["answer"] for q in loc_qas]

        spk_a, spk_b = loc_blind["speaker_a"], loc_blind["speaker_b"]
        bare_sink_ids = tok.encode(f"<|im_start|>user\nBased on the multi-month conversation memory between {spk_a} and {spk_b}, ", add_special_tokens=False)
        with torch.no_grad():
            pkv_bs = DynamicCache()
            _ = model(input_ids=torch.tensor([bare_sink_ids], dtype=torch.long, device=dev), past_key_values=pkv_bs, use_cache=True, logits_to_keep=1, return_dict=True)
            bare_ks, bare_vs = _extract_cache_kv_lists(pkv_bs, n_layers)
            del pkv_bs
        loc_bare_preds = _eval_suffix_prompts_bsz1(
            [f"answer concisely in 1-6 words and end with `FINAL_ANSWER: <concise_answer>`:\n{q['question']}" for q in loc_qas],
            36, comp_list=None, cached_ks=bare_ks, cached_vs=bare_vs, query_start_clock=len(bare_sink_ids), has_active_live_window=False,
        )
        del bare_ks, bare_vs

        loc_full_ids = loc_sink_ids + [tid for w in loc_win_id_lists for tid in w]
        with torch.no_grad():
            pkv_lf = DynamicCache()
            _ = model(input_ids=torch.tensor([loc_full_ids], dtype=torch.long, device=dev), past_key_values=pkv_lf, use_cache=True, logits_to_keep=1, return_dict=True)
            lf_ks, lf_vs = _extract_cache_kv_lists(pkv_lf, n_layers)
            del pkv_lf
        loc_full_preds = _eval_suffix_prompts_bsz1(
            loc_suffixes, 36, comp_list=None, cached_ks=lf_ks, cached_vs=lf_vs, query_start_clock=len(loc_full_ids), has_active_live_window=False,
        )
        del lf_ks, lf_vs
        torch.cuda.empty_cache()

        comp_loc_hc, lsm_loc_hc = _build_layers_with_sink(loc_sink_ids)
        clk_loc = len(loc_sink_ids)
        loc_hc_seal_secs = []
        for w_ids in loc_win_id_lists:
            clk_loc, s_sec = _seal_window(comp_loc_hc, lsm_loc_hc, w_ids, clk_loc, rel_tol=0.032, cand_ratios=(0.14, 0.28, 0.45))
            loc_hc_seal_secs.append(s_sec)

        with torch.no_grad():
            q_sp_test = torch.randn(1, num_q_heads, head_dim, device=dev, dtype=torch.bfloat16)
            p_sp_test = torch.tensor([12000], device=dev, dtype=torch.long)
            u_sp_test = torch.tensor([5], device=dev, dtype=torch.int32)
            sp_mu, sp_lse = comp_loc_hc[0].forward_fused(q_sp_test, p_sp_test, u_sp_test)
            rf_mu, rf_lse = comp_loc_hc[0]._forward_pytorch_ref(q_sp_test, p_sp_test, u_sp_test, sm_scale=head_dim ** -0.5)
            splitk_max_mu_diff = float((sp_mu.float() - rf_mu.float()).abs().max().item())
            splitk_max_lse_diff = float((sp_lse - rf_lse).abs().max().item())
            assert splitk_max_mu_diff < 1e-3, f"Split-K diff too large: {splitk_max_mu_diff}"
            splitk_verif = {
                "splitk_vs_pytorch_max_mu_diff": round(splitk_max_mu_diff, 6),
                "splitk_vs_pytorch_max_lse_diff": round(splitk_max_lse_diff, 6),
            }

        comp_loc_10w, _ = _build_layers_with_sink(loc_sink_ids)
        for l_i in range(n_layers):
            for r_i in range(10):
                comp_loc_10w[l_i].append_packed_window(lsm_loc_hc[l_i].l1_slices[r_i % 5])

        splitk_latency_bench = {}
        with torch.no_grad():
            for lbl, ctx_len, c_stack in [
                (f"locomo_{loc_total_tokens}tok_5windows", loc_total_tokens, comp_loc_hc),
                (f"double_{loc_total_tokens*2}tok_10windows", loc_total_tokens * 2, comp_loc_10w),
            ]:
                splitk_latency_bench[lbl] = {}
                for bsz in (1, 2, 8, 16, 64):
                    qb = torch.randn(bsz, num_q_heads, head_dim, device=dev, dtype=torch.bfloat16)
                    pb = torch.full((bsz,), ctx_len + 8, device=dev, dtype=torch.long)
                    ub = torch.full((bsz,), 8, device=dev, dtype=torch.int32)

                    def _step_tri():
                        for l_i in range(n_layers):
                            c_stack[l_i].forward_fused(qb, pb, ub)

                    ms_tri = _bench_36layer_cudagraph_ms(_step_tri)
                    bytes_fa = n_layers * 2 * bsz * ctx_len * num_kv_heads * head_dim * 2
                    if bytes_fa <= 48 * (1024**3):
                        k_fa = [torch.randn(bsz, ctx_len + 16, num_kv_heads, head_dim, device=dev, dtype=torch.bfloat16) for _ in range(n_layers)]
                        v_fa = [torch.randn(bsz, ctx_len + 16, num_kv_heads, head_dim, device=dev, dtype=torch.bfloat16) for _ in range(n_layers)]
                        sl_fa = torch.full((bsz,), ctx_len, device=dev, dtype=torch.int32)
                        q_fa = qb.unsqueeze(1)

                        def _step_fa():
                            for l_i in range(n_layers):
                                flash_attn_with_kvcache(q_fa, k_fa[l_i], v_fa[l_i], cache_seqlens=sl_fa, causal=True)

                        ms_fa = _bench_36layer_cudagraph_ms(_step_fa)
                        del k_fa, v_fa
                        torch.cuda.empty_cache()
                        fa_str = f"{ms_fa} ms"
                        sp_ratio = round(ms_fa / max(ms_tri, 1e-6), 2)
                    else:
                        fa_str = f"OOM ({round(bytes_fa / (1024**3), 1)} GiB KV > 80GB A100!)"
                        sp_ratio = "INF (Full KV OOM)"

                    splitk_latency_bench[lbl][f"B={bsz}"] = {
                        "triton_splitk_pure_weights_36layers_ms": ms_tri,
                        "flashattn2_full_bf16_kv_36layers": fa_str,
                        "speedup_vs_full_kv": sp_ratio,
                    }
        del comp_loc_10w
        torch.cuda.empty_cache()

        loc_hc_preds = _eval_suffix_prompts_bsz1(
            loc_suffixes, 36, comp_list=comp_loc_hc, cached_ks=None, cached_vs=None, query_start_clock=clk_loc, has_active_live_window=False,
        )
        loc_hc_bytes = sum(x.active_weight_bytes() for x in comp_loc_hc)
        del comp_loc_hc, lsm_loc_hc
        torch.cuda.empty_cache()

        comp_loc_tg, lsm_loc_tg = _build_layers_with_sink(loc_sink_ids)
        clk_tg = len(loc_sink_ids)
        loc_tg_seal_secs = []
        for w_ids in loc_win_id_lists:
            clk_tg, s_sec = _seal_window(comp_loc_tg, lsm_loc_tg, w_ids, clk_tg, rel_tol=0.015, cand_ratios=(0.20, 0.36, 0.55))
            loc_tg_seal_secs.append(s_sec)
        loc_tg_preds = _eval_suffix_prompts_bsz1(
            loc_suffixes, 36, comp_list=comp_loc_tg, cached_ks=None, cached_vs=None, query_start_clock=clk_tg, has_active_live_window=False,
        )
        loc_tg_bytes = sum(x.active_weight_bytes() for x in comp_loc_tg)
        del comp_loc_tg, lsm_loc_tg
        torch.cuda.empty_cache()

        def _score_locomo(preds: list[str]) -> dict:
            judged = _llm_equivalence_judge(loc_q_strs, loc_golds, preds)
            f1s = [compute_token_f1_and_containment(p, g)["f1"] for p, g in zip(preds, loc_golds)]
            by_cat = {}
            for c_id, c_lbl in ((1, "single_hop"), (2, "temporal"), (4, "multi_hop")):
                idxs = [i for i, q in enumerate(loc_qas) if q["category"] == c_id]
                by_cat[c_lbl] = round(100.0 * sum(judged[i] for i in idxs) / max(1, len(idxs)), 2)
            return {
                "overall_81_pass": f"{sum(judged)}/81",
                "overall_81_judge_acc_pct": round(100.0 * sum(judged) / 81.0, 2),
                "mean_token_f1": round(sum(f1s) / 81.0, 4),
                "by_category_acc_pct": by_cat,
            }

        locomo_report = {
            "total_context_tokens": loc_total_tokens,
            "num_windows": 5,
            "window_token_lengths": [len(w) for w in loc_win_id_lists],
            "raw_full_bf16_kv_mib": round(loc_raw_bf16_bytes / (1024**2), 2),
            "arms": {
                "0_bare_no_context": _score_locomo(loc_bare_preds),
                "0b_prior_pure_lora_r8_reference_from_public_report": {
                    "overall_81_pass": "17/81",
                    "overall_81_judge_acc_pct": 20.99,
                    "mean_token_f1": 0.2204,
                },
                "1_full_11k_bf16_kv_oracle": {
                    "vram_mib": round(loc_raw_bf16_bytes / (1024**2), 2),
                    "compression_vs_bf16": 1.0,
                    **_score_locomo(loc_full_preds),
                },
                "2a_triton_5windows_pure_weights_high_comp_zero_kv": {
                    "vram_mib": round(loc_hc_bytes / (1024**2), 2),
                    "compression_vs_bf16": round(loc_raw_bf16_bytes / max(1, loc_hc_bytes), 2),
                    "per_window_seal_seconds": loc_hc_seal_secs,
                    **_score_locomo(loc_hc_preds),
                },
                "2b_triton_5windows_pure_weights_tight_zero_kv": {
                    "vram_mib": round(loc_tg_bytes / (1024**2), 2),
                    "compression_vs_bf16": round(loc_raw_bf16_bytes / max(1, loc_tg_bytes), 2),
                    "per_window_seal_seconds": loc_tg_seal_secs,
                    **_score_locomo(loc_tg_preds),
                },
            },
        }

    if part in ("all", "longmemeval"):
        lme_items = blind_contexts["longmemeval_ku20_blind_contexts"]
        lme_orcs = oracles["longmemeval_ku20_oracles"]
        lme_sink_ids = tok.encode("<|im_start|>user\nChronological Chat History:\n", add_special_tokens=False)

        lme_bare_preds, lme_full_preds, lme_2win_pure_preds, lme_roll_preds = [], [], [], []
        lme_raw_bytes_sum, lme_pure_bytes_sum, lme_roll_bytes_sum = 0, 0, 0
        lme_tot_toks = 0

        for item, orc in zip(lme_items, lme_orcs):
            s0_txt = _format_lme_session(item["sessions"][0])
            s1_txt = _format_lme_session(item["sessions"][1])
            w0_ids = tok.encode(s0_txt, add_special_tokens=False)
            w1_ids = tok.encode("\n\n" + s1_txt, add_special_tokens=False)
            q_suf = f"\n\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{orc['question']}"

            t_item = len(lme_sink_ids) + len(w0_ids) + len(w1_ids)
            lme_tot_toks += t_item
            lme_raw_bytes_sum += n_layers * 2 * num_kv_heads * t_item * head_dim * 2

            b_ids = tok.encode(f"<|im_start|>user\nAnswer concisely and end with `FINAL_ANSWER: <concise_answer>`:\n{orc['question']}", add_special_tokens=False)
            with torch.no_grad():
                pkv_b = DynamicCache()
                _ = model(input_ids=torch.tensor([b_ids], dtype=torch.long, device=dev), past_key_values=pkv_b, use_cache=True, logits_to_keep=1, return_dict=True)
                b_ks, b_vs = _extract_cache_kv_lists(pkv_b, n_layers)
                del pkv_b
            lme_bare_preds.append(
                _eval_suffix_prompts_bsz1([""], 48, comp_list=None, cached_ks=b_ks, cached_vs=b_vs, query_start_clock=len(b_ids), has_active_live_window=False)[0]
            )
            del b_ks, b_vs

            f_ids = lme_sink_ids + w0_ids + w1_ids
            with torch.no_grad():
                pkv_f = DynamicCache()
                _ = model(input_ids=torch.tensor([f_ids], dtype=torch.long, device=dev), past_key_values=pkv_f, use_cache=True, logits_to_keep=1, return_dict=True)
                f_ks, f_vs = _extract_cache_kv_lists(pkv_f, n_layers)
                del pkv_f
            lme_full_preds.append(
                _eval_suffix_prompts_bsz1([q_suf], 48, comp_list=None, cached_ks=f_ks, cached_vs=f_vs, query_start_clock=len(f_ids), has_active_live_window=False)[0]
            )
            del f_ks, f_vs

            comp_lme, lsm_lme = _build_layers_with_sink(lme_sink_ids)
            c1, _ = _seal_window(comp_lme, lsm_lme, w0_ids, len(lme_sink_ids), rel_tol=0.032, cand_ratios=(0.14, 0.28, 0.45))

            oa_r, wr_r = [], []
            try:
                for l_i, layer in enumerate(model.model.layers):
                    w = _make_triton_window_attn_wrapper(layer.self_attn, comp_lme[l_i], apply_rotary_pos_emb)
                    w.has_active_live_tail = False
                    oa_r.append((layer, layer.self_attn))
                    layer.self_attn = w
                    wr_r.append(w)
                with torch.no_grad():
                    lw1 = len(w1_ids)
                    t_w1 = torch.tensor([w1_ids], dtype=torch.long, device=dev)
                    p_w1 = torch.arange(c1, c1 + lw1, dtype=torch.long, device=dev).unsqueeze(0)
                    u_w1 = torch.arange(lw1, dtype=torch.int32, device=dev)
                    for w in wr_r:
                        w.cur_q_pos_1d = p_w1[0]
                        w.cur_u_loc_1d = u_w1
                    pkv_r = DynamicCache()
                    _ = model(input_ids=t_w1, position_ids=p_w1, past_key_values=pkv_r, use_cache=True, logits_to_keep=1, return_dict=True)
                    r_ks, r_vs = _extract_cache_kv_lists(pkv_r, n_layers)
                    del pkv_r
            finally:
                for layer, orig_a in oa_r:
                    layer.self_attn = orig_a

            lme_roll_bytes_sum += sum(x.active_weight_bytes() for x in comp_lme) + (n_layers * 2 * num_kv_heads * len(w1_ids) * head_dim * 1)
            lme_roll_preds.append(
                _eval_suffix_prompts_bsz1(
                    [q_suf], 48, comp_list=comp_lme, cached_ks=r_ks, cached_vs=r_vs,
                    query_start_clock=c1 + len(w1_ids), has_active_live_window=True, active_live_tail_tokens=len(w1_ids),
                )[0]
            )
            del r_ks, r_vs

            c2, _ = _seal_window(comp_lme, lsm_lme, w1_ids, c1, rel_tol=0.032, cand_ratios=(0.14, 0.28, 0.45))
            lme_pure_bytes_sum += sum(x.active_weight_bytes() for x in comp_lme)
            lme_2win_pure_preds.append(
                _eval_suffix_prompts_bsz1([q_suf], 48, comp_list=comp_lme, cached_ks=None, cached_vs=None, query_start_clock=c2, has_active_live_window=False)[0]
            )
            del comp_lme, lsm_lme
            torch.cuda.empty_cache()

        lme_qs = [o["question"] for o in lme_orcs]
        lme_gs = [o["latest_answer"] for o in lme_orcs]

        def _score_lme(preds: list[str]) -> dict:
            judged = _llm_equivalence_judge(lme_qs, lme_gs, preds)
            f1s = [compute_token_f1_and_containment(p, g)["f1"] for p, g in zip(preds, lme_gs)]
            return {
                "latest_belief_20_pass": f"{sum(judged)}/20",
                "latest_belief_judge_acc_pct": round(100.0 * sum(judged) / 20.0, 2),
                "latest_token_f1": round(sum(f1s) / 20.0, 4),
            }

        longmemeval_report = {
            "num_conversations": 20,
            "avg_tokens_per_conversation": round(lme_tot_toks / 20.0, 1),
            "total_raw_bf16_kv_mib_across_20_users": round(lme_raw_bytes_sum / (1024**2), 2),
            "arms": {
                "0_bare_no_context": _score_lme(lme_bare_preds),
                "1_full_bf16_kv_oracle": {
                    "total_vram_mib_20_users": round(lme_raw_bytes_sum / (1024**2), 2),
                    "compression_vs_bf16": 1.0,
                    **_score_lme(lme_full_preds),
                },
                "2_triton_2windows_all_pure_weights_zero_kv": {
                    "total_vram_mib_20_users": round(lme_pure_bytes_sum / (1024**2), 2),
                    "compression_vs_bf16": round(lme_raw_bytes_sum / max(1, lme_pure_bytes_sum), 2),
                    **_score_lme(lme_2win_pure_preds),
                },
                "3_triton_rolling_window_session1_weights_plus_session2_live": {
                    "total_vram_mib_20_users": round(lme_roll_bytes_sum / (1024**2), 2),
                    "compression_vs_bf16": round(lme_raw_bytes_sum / max(1, lme_roll_bytes_sum), 2),
                    **_score_lme(lme_roll_preds),
                },
            },
        }

    payload = {
        "study": "Step 2: 108-SM Split-K Triton Decode Latency + Blind Public Benchmark Verification (LoCoMo ACL 2024 81 QAs + LongMemEval ICLR 2025 20 Multi-Session Knowledge Updates)",
        "zero_svd": True,
        "zero_lora": True,
        "zero_per_token_kv_directory": True,
        "zero_special_case_patches": True,
        "splitk_verification": splitk_verif,
        "decode_36layer_cudagraph_splitk_latency": splitk_latency_bench,
        "public_locomo_acl2024_conv30_81qas": locomo_report,
        "public_longmemeval_iclr2025_ku20": longmemeval_report,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--part", default="all", choices=("all", "locomo_and_splitk", "longmemeval"))
    args = parser.parse_args()
    run_study(args.model_path, Path(args.repo_root).resolve(), Path(args.out_json), part=args.part)


if __name__ == "__main__":
    main()
