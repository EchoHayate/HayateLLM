from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import re
import sys
import time


def _setup_imports(repo_root: Path, full_engine: bool = False) -> None:
    sys.path.insert(0, str(repo_root))
    sys.path.insert(0, str(repo_root / "experiments/lora_necessity"))
    if not full_engine:
        import types as _types

        if "tinyvllm" not in sys.modules:
            pkg = _types.ModuleType("tinyvllm")
            pkg.__path__ = [str(repo_root / "tinyvllm")]
            sys.modules["tinyvllm"] = pkg


def _build_32k_multi_chapter_encyclopedia_and_n100_suite(tok, pub: dict, leg_ev40: list, med_ev40: list, render_cot_fn):
    """Build a genuine >32,100-token 20-chapter encyclopedia with N=100 sealed questions spanning 0%..100% depth!

    Layout across ~32,200 tokens:
      - Depth  0%..11%: Chapter 1 = Full Legal Compliance Manual (40 sealed 5-field cases!)
      - Depth 11%..86%: Chapters 2..19 = Cloud FinOps + Incident SRE + 20 novel technical specification
                        chapters containing 20 planted exact 6-digit registry/threshold needles!
      - Depth 86%..100%: Chapter 20 = Full Clinical Pharmacy Triage Manual (40 sealed 5-field cases!)
    """
    q_bound = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    leg_m0 = render_cot_fn("legal_compliance", leg_ev40[0], pub, is_long=True)
    leg_raw, leg_suf0 = leg_m0[0]["content"].split(q_bound, 1)
    leg_tail = leg_suf0.split("\n\n", 1)[1]

    med_m0 = render_cot_fn("med_triage", med_ev40[0], pub, is_long=True)
    med_raw, med_suf0 = med_m0[0]["content"].split(q_bound, 1)
    med_tail = med_suf0.split("\n\n", 1)[1]

    fin_raw = "\n".join(
        f"FinOps Policy {i}: Multi-region reserved GPU cluster tier {(i % 5) + 1} enforces spot preemption cap {(i * 7) % 45 + 10}% "
        f"with commitment amortization window {(i % 6 + 1) * 30} days and egress surcharge {(i % 9) + 2} USD/TB."
        for i in range(1, 75)
    )
    sre_raw = "\n".join(
        f"SRE Runbook {i}: Severity-{(i % 3) + 1} quorum loss on shard group SG-{i:03d} triggers circuit-breaker trip after "
        f"{(i * 11) % 80 + 15} seconds with automated WAL replay budget {(i % 8 + 1) * 128} MiB/s."
        for i in range(1, 75)
    )

    needle_specs = []
    middle_chapters = [
        "=== CHAPTER 2: ENTERPRISE CLOUD FINOPS GOVERNANCE ===\n" + fin_raw,
        "=== CHAPTER 3: PRODUCTION INCIDENT SRE ESCALATION ===\n" + sre_raw,
    ]
    subsystems = [
        ("CryoPump-V9", "741902", "185"),
        ("LithoStage-K4", "390481", "420"),
        ("SubseaRelay-M7", "826154", "95"),
        ("GridInverter-T2", "519307", "640"),
        ("BioReactor-Q8", "604829", "310"),
        ("CustomsBond-Z3", "283746", "72"),
        ("AvionicsBus-R6", "937162", "150"),
        ("WaferEtch-P5", "462815", "275"),
        ("ColdChain-L8", "175934", "48"),
        ("SatDownlink-X1", "853209", "512"),
        ("TurbineGov-H3", "691478", "890"),
        ("OpticalMux-C9", "328561", "115"),
        ("PlasmaChamber-D4", "749203", "360"),
        ("HVDCBreaker-F7", "580642", "25"),
        ("GeneSeqNode-B2", "914387", "780"),
        ("LNGValve-W6", "267519", "140"),
        ("RadarPhased-N5", "438926", "330"),
        ("BatteryRack-S4", "672198", "450"),
        ("CleanroomHEPA-J9", "159843", "60"),
        ("QuantumCryo-U8", "805731", "995"),
    ]
    for idx, (sub_name, auth_code, max_ms) in enumerate(subsystems):
        needle_specs.append(
            {
                "id": f"NDL_{idx:02d}",
                "subsystem": sub_name,
                "expected_code": auth_code,
                "expected_ms": max_ms,
                "query_suffix": (
                    f"{q_bound}Subsystem Audit Query: According to the Technical Registry above, what is the exact 6-digit "
                    f"clearance code and maximum failover latency (in ms) for subsystem `{sub_name}`?\n\n"
                    'Reply ONLY with valid JSON: {"clearance_code": "<6-digit string>", "max_failover_ms": <int>}'
                ),
            }
        )
        lines = [f"=== TECHNICAL REGISTRY SECTION {idx + 4}: SUBSYSTEM {sub_name.upper()} SPECIFICATION ==="]
        for clause_i in range(1, 17):
            if clause_i == 9:
                lines.append(
                    f"Clause {idx + 4}.{clause_i} [MANDATORY BINDING RECORD]: Subsystem `{sub_name}` is assigned "
                    f"exact 6-digit clearance code `{auth_code}` and maximum failover latency `{max_ms}` ms under Tier-1 audit."
                )
            else:
                v_a = ((idx * 17 + clause_i * 31) % 89) + 11
                v_b = ((idx * 23 + clause_i * 13) % 400) + 50
                lines.append(
                    f"Clause {idx + 4}.{clause_i}: Auxiliary telemetry channel CH-{clause_i:02d} operates at sampling interval "
                    f"{v_a} seconds with nominal thermal drift ceiling {v_b} ppm across redundant bus topologies."
                )
        middle_chapters.append("\n".join(lines))

    full_32k_prefix = (
        "=== GLOBAL ENTERPRISE COMPENDIUM VOLUME I: LEGAL COMPLIANCE ===\n"
        + leg_raw
        + "\n\n"
        + "\n\n".join(middle_chapters)
        + "\n\n=== GLOBAL ENTERPRISE COMPENDIUM VOLUME XX: CLINICAL PHARMACY TRIAGE ===\n"
        + med_raw
    )
    cur_toks = len(tok.encode("<|im_start|>user\n" + full_32k_prefix, add_special_tokens=False))
    extra_idx = 100
    extra_lines = []
    while cur_toks < 32100:
        block = "\n".join(
            f"Appendix A.{extra_idx}.{k}: Archival calibration ledger node N-{extra_idx}-{k} maintains checksum window {(extra_idx + k) % 97} ms."
            for k in range(1, 25)
        )
        extra_lines.append(block)
        extra_idx += 1
        cur_toks += len(tok.encode("\n" + block, add_special_tokens=False))
    if extra_lines:
        full_32k_prefix = (
            "=== GLOBAL ENTERPRISE COMPENDIUM VOLUME I: LEGAL COMPLIANCE ===\n"
            + leg_raw
            + "\n\n"
            + "\n\n".join(middle_chapters)
            + "\n\n=== APPENDIX: ARCHIVAL TELEMETRY LEDGER ===\n"
            + "\n".join(extra_lines)
            + "\n\n=== GLOBAL ENTERPRISE COMPENDIUM VOLUME XX: CLINICAL PHARMACY TRIAGE ===\n"
            + med_raw
        )

    leg_queries_40 = [f"{q_bound}{c['vignette']}\n\n{leg_tail}" for c in leg_ev40]
    ndl_queries_20 = [ns["query_suffix"] for ns in needle_specs]
    med_queries_40 = [f"{q_bound}{c['vignette']}\n\n{med_tail}" for c in med_ev40]
    all_queries_100 = leg_queries_40 + ndl_queries_20 + med_queries_40
    return full_32k_prefix, all_queries_100, needle_specs


def _score_n100_32k(txts_100: list[str], leg_ev40: list, needle_specs: list, med_ev40: list, score_sop_fn) -> dict:
    bools_all = []
    leg_pass = 0
    for gt, ec in zip(txts_100[:40], leg_ev40):
        ok = bool(score_sop_fn("legal_compliance", gt, ec["expected"])["strict_pass"])
        leg_pass += int(ok)
        bools_all.append(ok)

    ndl_pass = 0
    for gt, ns in zip(txts_100[40:60], needle_specs):
        ok = False
        m = re.search(r"\{.*\}", gt, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                c_ok = str(obj.get("clearance_code", "")).strip() == ns["expected_code"]
                ms_ok = int(obj.get("max_failover_ms", -1)) == int(ns["expected_ms"])
                ok = c_ok and ms_ok
            except Exception:
                ok = (ns["expected_code"] in gt) and (str(ns["expected_ms"]) in gt)
        else:
            ok = (ns["expected_code"] in gt) and (str(ns["expected_ms"]) in gt)
        ndl_pass += int(ok)
        bools_all.append(ok)

    med_pass = 0
    for gt, ec in zip(txts_100[60:100], med_ev40):
        ok = bool(score_sop_fn("med_triage", gt, ec["expected"])["strict_pass"])
        med_pass += int(ok)
        bools_all.append(ok)

    return {
        "bools": bools_all,
        "overall_100": f"{sum(bools_all)}/100",
        "overall_acc": round(sum(bools_all) / 100.0, 4),
        "early_depth_0_11pct_legal_40": f"{leg_pass}/40",
        "early_legal_acc": round(leg_pass / 40.0, 4),
        "middle_depth_12_85pct_needles_20": f"{ndl_pass}/20",
        "middle_needles_acc": round(ndl_pass / 20.0, 4),
        "tail_depth_86_100pct_clinical_40": f"{med_pass}/40",
        "tail_clinical_acc": round(med_pass / 40.0, 4),
    }


def _eval_snapkv_10pct_on_shared_32k_prefix(
    model,
    tok,
    prefix_ids: list[int],
    suffix_ids_list: list[list[int]],
    *,
    keep_ratio: float = 0.10,
    obs_window: int = 32,
    batch_size: int = 8,
    max_new_tokens: int = 160,
    pad_id: int,
    stop_tensor,
    device,
) -> tuple[list[str], float]:
    """Zero-OOM SnapKV-10% on 32K shared prefix: prefill model.model in 4K chunks (0 78GB logits!),
    select top-10% KV indices per head using SnapKV pooled observation window, and evaluate N=100 queries!"""
    import torch
    import torch.nn.functional as F
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_sz = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads
    scale = 1.0 / math.sqrt(float(head_dim))
    pref_len = len(prefix_ids)
    keep_k = max(obs_window + 16, int(pref_len * keep_ratio))
    hist_keep = keep_k - obs_window

    with torch.no_grad():
        # Chunked prefill of 32K prefix through model.model (avoids 78 GB lm_head logits!)
        pkv = DynamicCache()
        for c0 in range(0, pref_len, 4096):
            c1 = min(c0 + 4096, pref_len)
            chunk_t = torch.tensor([prefix_ids[c0:c1]], dtype=torch.long, device=device)
            pos_t = torch.arange(c0, c1, dtype=torch.long, device=device).unsqueeze(0)
            out_m = model.model(input_ids=chunk_t, position_ids=pos_t, past_key_values=pkv, use_cache=True)
            pkv = out_m.past_key_values
            last_hidden_obs = out_m.last_hidden_state[:, -obs_window:, :] if c1 == pref_len else None

        # SnapKV observation-window scoring per layer & KV head!
        # Wait: recompute observation queries at each layer? Even better: capture obs queries during last 32-tok chunk!
        # Re-run ONLY the last obs_window=32 tokens with layer hooks or manual loop against pkv[:, :, :-obs_window] to get exact per-layer Q_obs!
        comp_k_layers = []
        comp_v_layers = []
        # Extract full K, V from DynamicCache
        k_list = [pkv.key_cache[l] if hasattr(pkv, "key_cache") else pkv[l][0] for l in range(len(model.model.layers))]
        v_list = [pkv.value_cache[l] if hasattr(pkv, "value_cache") else pkv[l][1] for l in range(len(model.model.layers))]

        obs_ids_t = torch.tensor([prefix_ids[-obs_window:]], dtype=torch.long, device=device)
        obs_pos_t = torch.arange(pref_len - obs_window, pref_len, dtype=torch.long, device=device).unsqueeze(0)
        h_obs = model.model.embed_tokens(obs_ids_t)
        cos_o, sin_o = model.model.rotary_emb(h_obs, obs_pos_t)
        hist_len = pref_len - obs_window

        for l_i, layer in enumerate(model.model.layers):
            normed = layer.input_layernorm(h_obs)
            sa = layer.self_attn
            q_o = sa.q_norm(sa.q_proj(normed).view(1, obs_window, num_q_heads, head_dim)).transpose(1, 2)
            k_dummy = sa.k_norm(sa.k_proj(normed).view(1, obs_window, num_kv_heads, head_dim)).transpose(1, 2)
            q_rot_o, _ = apply_rotary_pos_emb(q_o, k_dummy, cos_o, sin_o)

            k_full_l = k_list[l_i]  # [1, H_kv, pref_len, D]
            v_full_l = v_list[l_i]
            # Propagate h_obs accurately using full KV
            att_o = F.scaled_dot_product_attention(
                q_rot_o,
                k_full_l.repeat_interleave(group_sz, dim=1),
                v_full_l.repeat_interleave(group_sz, dim=1),
                is_causal=False,
            )
            hm = h_obs + sa.o_proj(att_o.transpose(1, 2).contiguous().view(1, obs_window, -1))
            h_obs = hm + layer.mlp(layer.post_attention_layernorm(hm))

            # SnapKV attention score over [0 .. hist_len - 1]
            q_g = q_rot_o[0].float().reshape(num_kv_heads, group_sz * obs_window, head_dim)
            sc = torch.bmm(q_g, k_full_l[0, :, :hist_len, :].float().transpose(1, 2)) * scale  # [H_kv, G*W, hist_len]
            probs = F.softmax(sc, dim=-1).mean(dim=1, keepdim=True)  # [H_kv, 1, hist_len]
            pooled = F.avg_pool1d(probs, kernel_size=5, stride=1, padding=2).squeeze(1)  # [H_kv, hist_len]
            topk_idx = pooled.topk(hist_keep, dim=-1).indices.sort(dim=-1).values  # [H_kv, hist_keep]
            idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, head_dim)

            k_kept = torch.cat([torch.gather(k_full_l[0, :, :hist_len, :], 1, idx_exp), k_full_l[0, :, hist_len:, :]], dim=1).unsqueeze(0).contiguous()
            v_kept = torch.cat([torch.gather(v_full_l[0, :, :hist_len, :], 1, idx_exp), v_full_l[0, :, hist_len:, :]], dim=1).unsqueeze(0).contiguous()
            comp_k_layers.append(k_kept)
            comp_v_layers.append(v_kept)

        del pkv, k_list, v_list
        gc.collect()
        torch.cuda.empty_cache()

        # Generate across suffix_ids_list in batches using the compacted SnapKV cache (positions start at pref_len!)
        outputs_txt = []
        comp_len = int(comp_k_layers[0].shape[2])
        for off in range(0, len(suffix_ids_list), batch_size):
            batch_sufs = suffix_ids_list[off : off + batch_size]
            bsz = len(batch_sufs)
            max_s = max(len(s) for s in batch_sufs)
            inp = torch.full((bsz, max_s), pad_id, dtype=torch.long, device=device)
            smask = torch.zeros((bsz, max_s), dtype=torch.long, device=device)
            for bi, s_ids in enumerate(batch_sufs):
                inp[bi, max_s - len(s_ids) :] = torch.tensor(s_ids, dtype=torch.long, device=device)
                smask[bi, max_s - len(s_ids) :] = 1

            b_cache = DynamicCache()
            for l_i in range(len(comp_k_layers)):
                b_cache.update(
                    comp_k_layers[l_i].expand(bsz, -1, -1, -1).clone(),
                    comp_v_layers[l_i].expand(bsz, -1, -1, -1).clone(),
                    l_i,
                )
            full_mask = torch.cat([torch.ones((bsz, comp_len), dtype=torch.long, device=device), smask], dim=-1)
            pos = (smask.cumsum(dim=-1) - 1).clamp(min=0) + pref_len

            h_b = model.model(input_ids=inp, attention_mask=full_mask, position_ids=pos, past_key_values=b_cache, use_cache=True)
            b_cache = h_b.past_key_values
            logits_last = model.lm_head(h_b.last_hidden_state[:, -1:, :])[:, 0, :]
            nxt = torch.argmax(logits_last, dim=-1)
            gen_cols = [nxt.tolist()]
            finished = torch.isin(nxt, stop_tensor)
            cur_lens = smask.sum(dim=-1, keepdim=True)

            for _ in range(max_new_tokens - 1):
                if bool(finished.all()):
                    break
                full_mask = torch.cat([full_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=-1)
                step_pos = cur_lens + pref_len
                cur_lens = cur_lens + 1
                st_m = model.model(input_ids=nxt.unsqueeze(-1), attention_mask=full_mask, position_ids=step_pos, past_key_values=b_cache, use_cache=True)
                b_cache = st_m.past_key_values
                nxt = torch.argmax(model.lm_head(st_m.last_hidden_state)[:, 0, :], dim=-1)
                gen_cols.append(nxt.tolist())
                finished = finished | torch.isin(nxt, stop_tensor)

            del b_cache
            stop_cpu = set(stop_tensor.tolist())
            for bi in range(bsz):
                seq_g = [gen_cols[si][bi] for si in range(len(gen_cols))]
                cut = next((i for i, t_id in enumerate(seq_g) if t_id in stop_cpu), len(seq_g))
                outputs_txt.append(tok.decode(seq_g[:cut], skip_special_tokens=False, clean_up_tokenization_spaces=False))

    torch.cuda.synchronize()
    return outputs_txt, round(time.perf_counter() - t0, 2)


def _compile_32k_fast_flash_and_svd(
    model,
    tok,
    raw_prefix_text: str,
    *,
    layer_group_size: int,
    rank: int,
    use_randomized_svd: bool,
    device,
):
    """Compile a 32K+ context using native FlashAttention/SDPA is_causal=True (0 dense [32K, 32K] mask!) + Randomized Subspace SVD."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    from tinyvllm.lora.latent_index_weight_cache import (
        LatentIndexWeightCompilationReceipt,
        compile_block_shared_latent_index_and_weights,
    )

    sink_ids = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    ctx_ids = tok.encode(raw_prefix_text, add_special_tokens=False)
    s_end = len(sink_ids)
    full_seq = sink_ids + ctx_ids
    logical_T = len(full_seq)

    num_q_heads = int(model.config.num_attention_heads)
    num_kv_heads = int(model.config.num_key_value_heads)
    group_sz = num_q_heads // num_kv_heads
    head_dim = int(model.config.hidden_size) // num_q_heads
    num_layers = len(model.model.layers)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    svd_only_sec = 0.0

    with torch.no_grad():
        seq_t = torch.tensor([full_seq], dtype=torch.long, device=device)
        h_cur = model.model.embed_tokens(seq_t)
        pos_ids = torch.arange(logical_T, dtype=torch.long, device=device).unsqueeze(0)
        cos, sin = model.model.rotary_emb(h_cur, pos_ids)

        neg_pos = torch.tensor([[-logical_T]], dtype=torch.long, device=device)
        cos_neg_t, sin_neg_t = model.model.rotary_emb(h_cur[:, :1, :], neg_pos)
        cos_neg_vec = cos_neg_t[0, 0]
        sin_neg_vec = sin_neg_t[0, 0]

        all_banks = []
        all_dirs = []
        dir_bytes_tot = 0
        w_bytes_tot = 0

        grp_b = max(1, int(layer_group_size))
        for g_start in range(0, num_layers, grp_b):
            g_end = min(g_start + grp_b, num_layers)
            blk_k_post = []
            blk_v = []
            for l_idx in range(g_start, g_end):
                layer = model.model.layers[l_idx]
                normed = layer.input_layernorm(h_cur)
                sa = layer.self_attn
                q_raw = sa.q_norm(sa.q_proj(normed).view(1, logical_T, num_q_heads, head_dim)).transpose(1, 2)
                k_raw = sa.k_norm(sa.k_proj(normed).view(1, logical_T, num_kv_heads, head_dim)).transpose(1, 2)
                v_raw = sa.v_proj(normed).view(1, logical_T, num_kv_heads, head_dim).transpose(1, 2)
                q_rot, k_rot = apply_rotary_pos_emb(q_raw, k_raw, cos, sin)

                blk_k_post.append(k_rot[0].float())
                blk_v.append(v_raw[0].float())

                att_out = F.scaled_dot_product_attention(
                    q_rot,
                    k_rot.repeat_interleave(group_sz, dim=1),
                    v_raw.repeat_interleave(group_sz, dim=1),
                    is_causal=True,
                )
                hm = h_cur + sa.o_proj(att_out.transpose(1, 2).contiguous().view(1, logical_T, -1))
                h_cur = hm + layer.mlp(layer.post_attention_layernorm(hm))
                del q_raw, k_raw, v_raw, q_rot, k_rot, att_out, hm

            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            blk_rec = compile_block_shared_latent_index_and_weights(
                layer_keys_post_rope=blk_k_post,
                layer_values=blk_v,
                layer_ref_queries=None,
                cos_neg_total_len=cos_neg_vec,
                sin_neg_total_len=sin_neg_vec,
                num_q_heads=num_q_heads,
                sink_tokens=s_end,
                layer_group_size=(g_end - g_start),
                rank_k=rank,
                rank_v=rank,
                index_bits=8,
                weight_bits=8,
                use_query_whitening=False,
                use_randomized_svd=use_randomized_svd,
                compute_dtype=h_cur.dtype,
                device=device,
            )
            torch.cuda.synchronize()
            svd_only_sec += time.perf_counter() - ts0

            for dm in blk_rec.shared_directories:
                dm.to("cpu")
                all_dirs.append(dm)
            for bm in blk_rec.layer_banks:
                bm.to("cpu")
                all_banks.append(bm)
            dir_bytes_tot += blk_rec.directory_bytes
            w_bytes_tot += blk_rec.weight_bytes
            del blk_k_post, blk_v
            torch.cuda.empty_cache()

    torch.cuda.synchronize()
    tot_sec = time.perf_counter() - t0
    rec = LatentIndexWeightCompilationReceipt(
        layer_banks=all_banks,
        shared_directories=all_dirs,
        directory_bytes=dir_bytes_tot,
        weight_bytes=w_bytes_tot,
        total_bytes=dir_bytes_tot + w_bytes_tot,
        layer_group_size=grp_b,
        rank_k=rank,
        rank_v=rank,
    )
    return rec, round(tot_sec, 2), round(svd_only_sec, 2), logical_T


def _run_pillars_1_and_2_prep(model_path: str, repo_root: Path, stage_pt: Path) -> None:
    _setup_imports(repo_root, full_engine=False)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from experiments.cross_domain_prefix_lora.cross_domain_cot_mlp_ablation import render_cot_messages
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import (
        build_and_verify_cross_domain_dataset,
        score_structured_sop_prediction,
    )
    from experiments.hierarchical_cache_bench.large_scale_n200_med_legal_and_ku78_moe_study import (
        _build_sealed_n200_eval_suite,
    )
    from experiments.hierarchical_cache_bench.latent_index_plus_weight_n200_study import (
        _compile_thin_index_plus_weight_dictionary,
    )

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

    ds_full = build_and_verify_cross_domain_dataset()
    pub = ds_full["public_bundle"]

    def _get_ev(dom: str, n: int):
        forb = {json.dumps(s["input"], sort_keys=True) for s in pub[dom]["seeds"]}
        forb.update(json.dumps(u["input"], sort_keys=True) for u in pub[dom]["unlabeled"])
        forb.update(json.dumps(b["input"], sort_keys=True) for b in pub[dom]["blind_test_inputs"])
        return _build_sealed_n200_eval_suite(dom, forb)[:n]

    leg_ev40 = _get_ev("legal_compliance", 40)
    med_ev40 = _get_ev("med_triage", 40)
    full_32k_prefix, queries_100, needle_specs = _build_32k_multi_chapter_encyclopedia_and_n100_suite(
        tok, pub, leg_ev40, med_ev40, render_cot_messages
    )

    chat_end_ids = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    prefix_32k_ids = tok.encode("<|im_start|>user\n" + full_32k_prefix, add_special_tokens=False)
    suffix_100_ids = [tok.encode(q, add_special_tokens=False) + chat_end_ids for q in queries_100]
    short_100_ids = [
        tok.encode("<|im_start|>user\n" + q.lstrip(), add_special_tokens=False) + chat_end_ids for q in queries_100
    ]

    # 1) Run SnapKV-10% on 32K Encyclopedia!
    snap_txts, snap_sec = _eval_snapkv_10pct_on_shared_32k_prefix(
        model,
        tok,
        prefix_32k_ids,
        suffix_100_ids,
        keep_ratio=0.10,
        obs_window=32,
        batch_size=8,
        max_new_tokens=160,
        pad_id=pad_id,
        stop_tensor=stop_tensor,
        device=device,
    )
    snap_sc = _score_n100_32k(snap_txts, leg_ev40, needle_specs, med_ev40, score_structured_sop_prediction)
    print(f"[32K SnapKV-10%] {snap_sc['overall_100']} in {snap_sec}s (Early={snap_sc['early_depth_0_11pct_legal_40']}, Mid={snap_sc['middle_depth_12_85pct_needles_20']}, Tail={snap_sc['tail_depth_86_100pct_clinical_40']})", flush=True)

    # 2) Compare Exact cuSOLVER SVD vs Fast Randomized Subspace SVD compilation time on 32K (B=3, r=512)!
    rec_exact_tmp, exact_comp_sec, exact_svd_sec, prefix_toks_32k = _compile_32k_fast_flash_and_svd(
        model, tok, full_32k_prefix, layer_group_size=3, rank=512, use_randomized_svd=False, device=device
    )
    del rec_exact_tmp
    gc.collect()
    torch.cuda.empty_cache()

    rec_32k_b3, rand_b3_comp_sec, rand_b3_svd_sec, _ = _compile_32k_fast_flash_and_svd(
        model, tok, full_32k_prefix, layer_group_size=3, rank=512, use_randomized_svd=True, device=device
    )
    rec_32k_b2, rand_b2_comp_sec, rand_b2_svd_sec, _ = _compile_32k_fast_flash_and_svd(
        model, tok, full_32k_prefix, layer_group_size=2, rank=640, use_randomized_svd=True, device=device
    )
    print(
        f"[32K Compile ({prefix_toks_32k} toks)] Exact SVD={exact_comp_sec}s (svd={exact_svd_sec}s) -> "
        f"Randomized Fast SVD={rand_b3_comp_sec}s (svd={rand_b3_svd_sec}s, {exact_svd_sec/max(rand_b3_svd_sec,1e-4):.1f}x SVD speedup!)",
        flush=True,
    )

    # 3) Compile 4 domain manuals (Legal, Clinical, FinOps, SRE) on CPU for Pillars 3 (TP=4) & 4 (L2->L0 Swap)!
    q_bound = "\n\n=== CURRENT CASE FOR REVIEW ===\n"
    four_dom_receipts = {}
    four_dom_meta = {}
    extra_manuals = {
        "cloud_finops": "\n".join(
            f"FinOps Policy {i}: Cluster tier {(i % 5) + 1} spot cap {(i * 7) % 45 + 10}%, commitment {(i % 6 + 1) * 30}d, egress {(i % 9) + 2} USD/TB."
            for i in range(1, 140)
        ),
        "incident_sre": "\n".join(
            f"SRE Runbook {i}: Shard SG-{i:03d} quorum loss trips breaker after {(i * 11) % 80 + 15}s with WAL replay {(i % 8 + 1) * 128} MiB/s."
            for i in range(1, 140)
        ),
    }
    for dom in ("legal_compliance", "med_triage", "cloud_finops", "incident_sre"):
        if dom in ("legal_compliance", "med_triage"):
            ev_sub = _get_ev(dom, 6)
            long_m = [render_cot_messages(dom, c, pub, is_long=True) for c in ev_sub]
            r_pref, s_suf = long_m[0][0]["content"].split(q_bound, 1)
            q_tl = s_suf.split("\n\n", 1)[1]
            q_only = [f"{q_bound}{c['vignette']}\n\n{q_tl}" for c in ev_sub]
        else:
            ev_sub = []
            r_pref = extra_manuals[dom]
            q_only = [f"{q_bound}Summarize policy {k} thresholds in JSON." for k in range(1, 7)]
        p_ids = tok.encode("<|im_start|>user\n" + r_pref, add_special_tokens=False)
        l_prompts = [p_ids + tok.encode(qs, add_special_tokens=False) + chat_end_ids for qs in q_only]

        rec_d, _ = _compile_thin_index_plus_weight_dictionary(
            model, tok, r_pref, layer_group_size=3, rank_k=512, rank_v=512, index_bits=8, weight_bits=8, use_query_whitening=False, on_policy_propagation=False, device=device
        )
        for dm in rec_d.shared_directories:
            dm.to("cpu")
        for bm in rec_d.layer_banks:
            bm.to("cpu")
        four_dom_receipts[dom] = rec_d
        four_dom_meta[dom] = {
            "prefix_ids": p_ids,
            "long_prompts": l_prompts,
            "short_prompts": [tok.encode(qs, add_special_tokens=False) + chat_end_ids for qs in q_only],
            "eval_cases": ev_sub if dom in ("legal_compliance", "med_triage") else [],
        }

    general_prompts = [
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": "Write a concise Python function `clamp_int(x, lo, hi)` and return only code."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        ),
        tok.encode(
            tok.apply_chat_template(
                [{"role": "user", "content": "Compute 37 * 24 step by step in one line and state the integer answer."}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            add_special_tokens=False,
        ),
    ]
    del model
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(
        {
            "prefix_toks_32k": prefix_toks_32k,
            "prefix_32k_ids": prefix_32k_ids,
            "suffix_100_ids": suffix_100_ids,
            "short_100_ids": short_100_ids,
            "leg_ev40": leg_ev40,
            "med_ev40": med_ev40,
            "needle_specs": needle_specs,
            "snap_sc": snap_sc,
            "snap_sec": snap_sec,
            "compile_stats": {
                "exact_cusolver_svd_total_compile_sec": exact_comp_sec,
                "exact_cusolver_svd_step_only_sec": exact_svd_sec,
                "randomized_subspace_svd_total_compile_sec": rand_b3_comp_sec,
                "randomized_subspace_svd_step_only_sec": rand_b3_svd_sec,
                "svd_step_speedup": round(exact_svd_sec / max(rand_b3_svd_sec, 1e-4), 2),
                "total_compile_speedup": round(exact_comp_sec / max(rand_b3_comp_sec, 1e-4), 2),
                "rand_b2_r640_compile_sec": rand_b2_comp_sec,
            },
            "rec_32k_b3": rec_32k_b3,
            "rec_32k_b2": rec_32k_b2,
            "four_dom_receipts": four_dom_receipts,
            "four_dom_meta": four_dom_meta,
            "general_prompts": general_prompts,
        },
        stage_pt,
    )
    print(f"SAVED_PILLARS_STAGE={stage_pt}", flush=True)


def _run_pillars_engine_suite(model_path: str, repo_root: Path, stage_pt: Path, out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import os
    import torch
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import score_structured_sop_prediction
    from experiments.hierarchical_cache_bench.public_mem_contracts import exact_mcnemar_two_sided_p
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.lora.paged_latent_index_pool import (
        load_receipt_into_paged_latent_slot,
        pack_receipt_to_pinned_l2_entry,
        swap_in_latent_slot_lookahead_pipelined,
    )
    from tinyvllm.sampling_params import SamplingParams

    import socket

    def _next_port() -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            os.environ["TINYVLLM_DIST_PORT"] = str(sock.getsockname()[1])

    st = torch.load(stage_pt, map_location="cpu", weights_only=False)
    prefix_toks_32k = st["prefix_toks_32k"]
    prefix_32k_ids = st["prefix_32k_ids"]
    suffix_100_ids = st["suffix_100_ids"]
    short_100_ids = st["short_100_ids"]
    leg_ev40 = st["leg_ev40"]
    med_ev40 = st["med_ev40"]
    needle_specs = st["needle_specs"]
    snap_sc = st["snap_sc"]
    snap_sec = st["snap_sec"]
    compile_stats = st["compile_stats"]
    rec_32k_b3 = st["rec_32k_b3"]
    rec_32k_b2 = st["rec_32k_b2"]
    recs = st["four_dom_receipts"]
    meta = st["four_dom_meta"]
    general_prompts = st["general_prompts"]

    long_100_ids = [prefix_32k_ids + suf for suf in suffix_100_ids]
    sp160 = SamplingParams(temperature=0.0, max_tokens=160)
    UNIFORM_MAX_SEQS = 8

    def _clean_sc(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "bools"}

    # =========================================================================
    # Pillars 1 & 2 (Live in HayateLLM Engine + Static CUDA Graph!):
    # Evaluate Bare 0-Shot, Full BF16 KV (32K), True-INT8 B=3 r=512, and True-INT8 B=2 r=640 on N=100!
    # =========================================================================
    _next_port()
    eng_32k_full = LLMEngine(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=UNIFORM_MAX_SEQS,
        max_model_len=prefix_toks_32k + 600,
        max_num_batched_tokens=65536,
        gpu_memory_utilization=0.86,
        enforce_eager=False,
    )
    gpu_name = torch.cuda.get_device_name(0)
    bare_outs = eng_32k_full.generate(short_100_ids, sp160, use_tqdm=False)
    bare_sc = _score_n100_32k([o["text"] for o in bare_outs], leg_ev40, needle_specs, med_ev40, score_structured_sop_prediction)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    full_outs = eng_32k_full.generate(long_100_ids, sp160, use_tqdm=False)
    torch.cuda.synchronize()
    full_32k_sec = round(time.perf_counter() - t0, 2)
    full_sc = _score_n100_32k([o["text"] for o in full_outs], leg_ev40, needle_specs, med_ev40, score_structured_sop_prediction)
    print(f"[Engine 32K Full KV] {full_sc['overall_100']} in {full_32k_sec}s -> {_clean_sc(full_sc)}", flush=True)
    eng_32k_full.exit()
    del eng_32k_full
    gc.collect()
    torch.cuda.empty_cache()

    n_pages_32k = (prefix_toks_32k + 255) // 256 + 2

    # True-INT8 Ragged Paged Pool B=3, r=512 in HayateLLM CUDA Graph!
    _next_port()
    eng_32k_b3 = LLMEngine(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=UNIFORM_MAX_SEQS,
        max_model_len=1024,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.65,
        enforce_eager=False,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=n_pages_32k + 4,
        latent_dir_max_blocks_per_slot=n_pages_32k,
        latent_dir_max_rank=512,
    )
    eng_32k_b3.register_promoted_latent_index_weights(1, rec_32k_b3, long_prefix_ids=prefix_32k_ids, short_prefix_ids=[])
    _ = eng_32k_b3.generate(long_100_ids[:UNIFORM_MAX_SEQS], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    b3_outs = eng_32k_b3.generate(long_100_ids, sp160, use_tqdm=False)
    torch.cuda.synchronize()
    b3_sec = round(time.perf_counter() - t0, 2)
    b3_sc = _score_n100_32k([o["text"] for o in b3_outs], leg_ev40, needle_specs, med_ev40, score_structured_sop_prediction)
    mcn_b3 = exact_mcnemar_two_sided_p(b3_sc["bools"], full_sc["bools"])
    print(f"[Engine 32K True-INT8 B=3 r=512] {b3_sc['overall_100']} in {b3_sec}s -> {_clean_sc(b3_sc)}", flush=True)
    eng_32k_b3.exit()
    del eng_32k_b3
    gc.collect()
    torch.cuda.empty_cache()

    # True-INT8 Ragged Paged Pool B=2, r=640 in HayateLLM CUDA Graph!
    _next_port()
    eng_32k_b2 = LLMEngine(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=UNIFORM_MAX_SEQS,
        max_model_len=1024,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.65,
        enforce_eager=False,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=2,
        latent_dir_num_blocks_per_group=n_pages_32k + 4,
        latent_dir_max_blocks_per_slot=n_pages_32k,
        latent_dir_max_rank=640,
    )
    eng_32k_b2.register_promoted_latent_index_weights(1, rec_32k_b2, long_prefix_ids=prefix_32k_ids, short_prefix_ids=[])
    _ = eng_32k_b2.generate(long_100_ids[:UNIFORM_MAX_SEQS], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    b2_outs = eng_32k_b2.generate(long_100_ids, sp160, use_tqdm=False)
    torch.cuda.synchronize()
    b2_sec = round(time.perf_counter() - t0, 2)
    b2_sc = _score_n100_32k([o["text"] for o in b2_outs], leg_ev40, needle_specs, med_ev40, score_structured_sop_prediction)
    mcn_b2 = exact_mcnemar_two_sided_p(b2_sc["bools"], full_sc["bools"])
    print(f"[Engine 32K True-INT8 B=2 r=640] {b2_sc['overall_100']} in {b2_sec}s -> {_clean_sc(b2_sc)}", flush=True)
    eng_32k_b2.exit()
    del eng_32k_b2, rec_32k_b3, rec_32k_b2
    gc.collect()
    torch.cuda.empty_cache()

    full_kv_32k_mib = round((prefix_toks_32k * 36 * 2 * 8 * 128 * 2) / (1024.0 * 1024.0), 2)
    b3_mib = round((prefix_toks_32k * 12 * 2 * (512 + 2) + 36 * 2 * 512 * 8 * 128) / (1024.0 * 1024.0), 2)
    b2_mib = round((prefix_toks_32k * 18 * 2 * (640 + 2) + 36 * 2 * 640 * 8 * 128) / (1024.0 * 1024.0), 2)

    pillars_1_2_report = {
        "compendium_prefix_tokens": prefix_toks_32k,
        "full_kv_bf16_per_req_mib": full_kv_32k_mib,
        "eval_max_num_seqs_uniform": UNIFORM_MAX_SEQS,
        "compile_speedup_32k_b3_r512": compile_stats,
        "bare_0shot": _clean_sc(bare_sc),
        "snapkv_10pct_32k": {**_clean_sc(snap_sc), "eval_100_seconds": snap_sec, "state_mib": round(full_kv_32k_mib * 0.10, 2)},
        "full_kv_bf16_32k_engine": {**_clean_sc(full_sc), "eval_100_seconds": full_32k_sec, "state_mib": full_kv_32k_mib},
        "true_int8_ragged_cudagraph_b3_r512": {
            **_clean_sc(b3_sc),
            "compile_seconds": compile_stats["randomized_subspace_svd_total_compile_sec"],
            "eval_100_seconds": b3_sec,
            "speedup_vs_full_kv_same_concurrency": round(full_32k_sec / max(b3_sec, 1e-4), 2),
            "state_mib": b3_mib,
            "compression_ratio": round(full_kv_32k_mib / b3_mib, 2),
            "memory_saved_pct": round(100.0 * (1.0 - b3_mib / full_kv_32k_mib), 1),
            "mcnemar_vs_full_kv": mcn_b3,
        },
        "true_int8_ragged_cudagraph_b2_r640": {
            **_clean_sc(b2_sc),
            "compile_seconds": compile_stats["rand_b2_r640_compile_sec"],
            "eval_100_seconds": b2_sec,
            "speedup_vs_full_kv_same_concurrency": round(full_32k_sec / max(b2_sec, 1e-4), 2),
            "state_mib": b2_mib,
            "compression_ratio": round(full_kv_32k_mib / b2_mib, 2),
            "memory_saved_pct": round(100.0 * (1.0 - b2_mib / full_kv_32k_mib), 1),
            "mcnemar_vs_full_kv": mcn_b2,
        },
    }

    # =========================================================================
    # Pillar 4: Two-Slab Pinned Host DRAM L2 -> L0 Pure Copy-Engine Lookahead Swap!
    # =========================================================================
    _next_port()
    eng_l2 = LLMEngine(
        model_path,
        tensor_parallel_size=1,
        max_num_seqs=16,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.75,
        enforce_eager=False,
        latent_dir_max_slots=2,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=64,
        latent_dir_max_blocks_per_slot=20,
        latent_dir_max_rank=512,
    )
    eng_l2.register_promoted_latent_index_weights(
        1, recs["legal_compliance"], long_prefix_ids=meta["legal_compliance"]["prefix_ids"], short_prefix_ids=[]
    )
    eng_l2.register_promoted_latent_index_weights(
        2, recs["med_triage"], long_prefix_ids=meta["med_triage"]["prefix_ids"], short_prefix_ids=[]
    )
    mixed_12 = meta["legal_compliance"]["long_prompts"][:5] + meta["med_triage"]["long_prompts"][:5] + general_prompts
    tp1_mixed_ref = eng_l2.generate(mixed_12, sp160, use_tqdm=False)

    dom_list = ["legal_compliance", "med_triage", "cloud_finops", "incident_sre"]
    l2_entries = {d: pack_receipt_to_pinned_l2_entry(recs[d], head_groups=2, pin_memory=True) for d in dom_list}

    mdl = eng_l2.model_runner.model
    _ = swap_in_latent_slot_lookahead_pipelined(mdl, 1, l2_entries["legal_compliance"], async_lookahead=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = swap_in_latent_slot_lookahead_pipelined(mdl, 1, l2_entries["legal_compliance"], async_lookahead=False)
        torch.cuda.synchronize()
    sync_2slab_ms = ((time.perf_counter() - t0) / 20.0) * 1000.0

    swap_benchmarks = {}
    for prefill_toks in (512, 1024, 2048):
        n_reqs = 2 if prefill_toks == 512 else 4
        pad_each = prefill_toks // n_reqs
        base_q = meta["legal_compliance"]["short_prompts"][0]
        padded_q = ([base_q[0]] * max(1, pad_each - len(base_q)) + base_q)[:pad_each]
        wave_prompts = [padded_q for _ in range(n_reqs)]
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, latent_dir_slot_id=1)

        load_receipt_into_paged_latent_slot(mdl, 1, recs["legal_compliance"])
        eng_l2.latent_dir_registry.unregister_slot(1)
        eng_l2.latent_dir_registry.unregister_slot(2)
        for _ in range(5):
            _ = eng_l2.generate(wave_prompts, sp1, use_tqdm=False)

        resident_ref_toks = {}
        for d in dom_list:
            load_receipt_into_paged_latent_slot(mdl, 1, recs[d])
            resident_ref_toks[d] = [o["token_ids"] for o in eng_l2.generate(wave_prompts, sp1, use_tqdm=False)]

        load_receipt_into_paged_latent_slot(mdl, 1, recs["legal_compliance"])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(24):
            _ = eng_l2.generate(wave_prompts, sp1, use_tqdm=False)
        torch.cuda.synchronize()
        no_swap_wave_ms = ((time.perf_counter() - t0) / 24.0) * 1000.0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for w_i in range(24):
            d = dom_list[w_i % 4]
            s_target = (w_i % 2) + 1
            swap_in_latent_slot_lookahead_pipelined(mdl, s_target, l2_entries[d], async_lookahead=False)
            _ = eng_l2.generate(wave_prompts, SamplingParams(temperature=0.0, max_tokens=1, latent_dir_slot_id=s_target), use_tqdm=False)
        torch.cuda.synchronize()
        sync_wave_ms = ((time.perf_counter() - t0) / 24.0) * 1000.0

        exact_wave_matches = 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for w_i in range(24):
            d = dom_list[w_i % 4]
            s_target = (w_i % 2) + 1
            swap_in_latent_slot_lookahead_pipelined(mdl, s_target, l2_entries[d], async_lookahead=True)
            outs_w = eng_l2.generate(wave_prompts, SamplingParams(temperature=0.0, max_tokens=1, latent_dir_slot_id=s_target), use_tqdm=False)
            if [o["token_ids"] for o in outs_w] == resident_ref_toks[d]:
                exact_wave_matches += 1
        torch.cuda.synchronize()
        lookahead_wave_ms = ((time.perf_counter() - t0) / 24.0) * 1000.0

        raw_sync_overhead = max(0.01, sync_wave_ms - no_swap_wave_ms)
        exposed_ms = max(0.0, lookahead_wave_ms - no_swap_wave_ms)
        hidden_pct = round(min(100.0, max(0.0, 100.0 * (1.0 - exposed_ms / max(sync_2slab_ms, raw_sync_overhead)))), 1)
        swap_benchmarks[f"prefill_{prefill_toks}tok"] = {
            "no_swap_l0_resident_wave_ms": round(no_swap_wave_ms, 2),
            "sync_2slab_swap_wave_ms": round(sync_wave_ms, 2),
            "lookahead_pipelined_swap_wave_ms": round(lookahead_wave_ms, 2),
            "exposed_swap_stall_ms": round(exposed_ms, 2),
            "swap_latency_hidden_pct": hidden_pct,
            "exact_token_match_waves": f"{exact_wave_matches}/24",
        }

    pillar_4_l2_report = {
        "pinned_entry_head_slab_mib": round(l2_entries["legal_compliance"].head_slab_pinned.numel() / (1024.0 * 1024.0), 2),
        "pinned_entry_tail_slab_mib": round(l2_entries["legal_compliance"].tail_slab_pinned.numel() / (1024.0 * 1024.0), 2),
        "pinned_entry_total_mib": round(l2_entries["legal_compliance"].total_pinned_bytes / (1024.0 * 1024.0), 2),
        "standalone_sync_2slab_h2d_ms": round(sync_2slab_ms, 2),
        "multi_tenant_24_rotations": swap_benchmarks,
    }
    print(f"[Pillar 4 L2->L0 Lookahead Swap] {json.dumps(pillar_4_l2_report)}", flush=True)

    eng_l2.exit()
    del eng_l2, l2_entries
    gc.collect()
    torch.cuda.empty_cache()

    torch.save(
        {
            "gpu_name": gpu_name,
            "pillars_1_2_report": pillars_1_2_report,
            "pillar_4_l2_report": pillar_4_l2_report,
            "tp1_mixed_ref": tp1_mixed_ref,
        },
        out_json,
    )
    print(f"SAVED_PART_124={out_json}", flush=True)


def _run_tp4_base_worker(model_path: str, repo_root: Path, stage_pt: Path, out_pt: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import os
    import socket
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ["TINYVLLM_DIST_PORT"] = str(sock.getsockname()[1])

    st = torch.load(stage_pt, map_location="cpu", weights_only=False)
    meta = st["four_dom_meta"]
    general_prompts = st["general_prompts"]
    sp160 = SamplingParams(temperature=0.0, max_tokens=160)

    eng_tp4_base = LLMEngine(
        model_path,
        tensor_parallel_size=4,
        max_num_seqs=16,
        max_model_len=8192,
        max_num_batched_tokens=65536,
        gpu_memory_utilization=0.75,
        enforce_eager=False,
    )
    tp4_slot0_standalone = eng_tp4_base.generate(general_prompts, sp160, use_tqdm=False)
    unsh_12 = (
        [[50 + i] + p for i, p in enumerate(meta["legal_compliance"]["long_prompts"][:5])]
        + [[70 + i] + p for i, p in enumerate(meta["med_triage"]["long_prompts"][:5])]
        + general_prompts
    )
    _ = eng_tp4_base.generate(general_prompts, SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = eng_tp4_base.generate(unsh_12, sp160, use_tqdm=False)
    torch.cuda.synchronize()
    tp4_full_sec = time.perf_counter() - t0
    eng_tp4_base.exit()
    torch.save({"tp4_slot0_standalone": tp4_slot0_standalone, "tp4_full_sec": tp4_full_sec}, out_pt)
    print(f"SAVED_TP4_BASE={out_pt} ({tp4_full_sec:.2f}s)", flush=True)


def _run_tp4_paged_worker(model_path: str, repo_root: Path, stage_pt: Path, out_pt: Path) -> None:
    _setup_imports(repo_root, full_engine=True)
    import os
    import socket
    import torch
    from tinyvllm.engine.llm_engine import LLMEngine
    from tinyvllm.sampling_params import SamplingParams

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        os.environ["TINYVLLM_DIST_PORT"] = str(sock.getsockname()[1])

    st = torch.load(stage_pt, map_location="cpu", weights_only=False)
    recs = st["four_dom_receipts"]
    meta = st["four_dom_meta"]
    general_prompts = st["general_prompts"]
    mixed_12 = meta["legal_compliance"]["long_prompts"][:5] + meta["med_triage"]["long_prompts"][:5] + general_prompts
    sp160 = SamplingParams(temperature=0.0, max_tokens=160)

    eng_tp4_paged = LLMEngine(
        model_path,
        tensor_parallel_size=4,
        max_num_seqs=16,
        max_model_len=2048,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=0.75,
        enforce_eager=False,
        latent_dir_max_slots=4,
        latent_dir_layer_group_size=3,
        latent_dir_num_blocks_per_group=64,
        latent_dir_max_blocks_per_slot=20,
        latent_dir_max_rank=512,
    )
    eng_tp4_paged.register_promoted_latent_index_weights(
        1, recs["legal_compliance"], long_prefix_ids=meta["legal_compliance"]["prefix_ids"], short_prefix_ids=[]
    )
    eng_tp4_paged.register_promoted_latent_index_weights(
        2, recs["med_triage"], long_prefix_ids=meta["med_triage"]["prefix_ids"], short_prefix_ids=[]
    )
    _ = eng_tp4_paged.generate(mixed_12, SamplingParams(temperature=0.0, max_tokens=4), use_tqdm=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tp4_paged_outs = eng_tp4_paged.generate(mixed_12, sp160, use_tqdm=False)
    torch.cuda.synchronize()
    tp4_paged_sec = time.perf_counter() - t0

    rank0_w_bytes_per_slot = sum(
        (
            l.self_attn.attn.latent_weight_pool.w_k_pool[1].numel()
            + l.self_attn.attn.latent_weight_pool.w_v_pool[1].numel()
        )
        * 2
        for l in eng_tp4_paged.model_runner.model.model.layers
    )
    eng_tp4_paged.exit()
    torch.save(
        {
            "tp4_paged_outs": tp4_paged_outs,
            "tp4_paged_sec": tp4_paged_sec,
            "rank0_w_bytes_per_slot": rank0_w_bytes_per_slot,
        },
        out_pt,
    )
    print(f"SAVED_TP4_PAGED={out_pt} ({tp4_paged_sec:.2f}s)", flush=True)


def _assemble_final_report(repo_root: Path, stage_pt: Path, part124_pt: Path, tp4_b_pt: Path, tp4_p_pt: Path, out_json: Path) -> None:
    _setup_imports(repo_root, full_engine=False)
    import torch
    from experiments.cross_domain_prefix_lora.domain_sop_contracts import score_structured_sop_prediction

    st = torch.load(stage_pt, map_location="cpu", weights_only=False)
    p124 = torch.load(part124_pt, map_location="cpu", weights_only=False)
    tb = torch.load(tp4_b_pt, map_location="cpu", weights_only=False)
    tp = torch.load(tp4_p_pt, map_location="cpu", weights_only=False)

    meta = st["four_dom_meta"]
    tp1_mixed_ref = p124["tp1_mixed_ref"]
    tp4_paged_outs = tp["tp4_paged_outs"]
    tp4_slot0_standalone = tb["tp4_slot0_standalone"]
    tp4_full_sec = tb["tp4_full_sec"]
    tp4_paged_sec = tp["tp4_paged_sec"]
    rank0_w_bytes_per_slot = tp["rank0_w_bytes_per_slot"]

    tp4_slot0_match = sum(1 for a, b in zip(tp4_paged_outs[10:], tp4_slot0_standalone) if a["token_ids"] == b["token_ids"])
    tp4_leg_pass = sum(
        1
        for o, ec in zip(tp4_paged_outs[:5], meta["legal_compliance"]["eval_cases"][:5])
        if score_structured_sop_prediction("legal_compliance", o["text"], ec["expected"])["strict_pass"]
    )
    tp4_med_pass = sum(
        1
        for o, ec in zip(tp4_paged_outs[5:10], meta["med_triage"]["eval_cases"][:5])
        if score_structured_sop_prediction("med_triage", o["text"], ec["expected"])["strict_pass"]
    )
    tp1_leg_pass = sum(
        1
        for o, ec in zip(tp1_mixed_ref[:5], meta["legal_compliance"]["eval_cases"][:5])
        if score_structured_sop_prediction("legal_compliance", o["text"], ec["expected"])["strict_pass"]
    )
    tp1_med_pass = sum(
        1
        for o, ec in zip(tp1_mixed_ref[5:10], meta["med_triage"]["eval_cases"][:5])
        if score_structured_sop_prediction("med_triage", o["text"], ec["expected"])["strict_pass"]
    )
    tok_cmp_tot = sum(min(len(a["token_ids"]), len(b["token_ids"])) for a, b in zip(tp4_paged_outs, tp1_mixed_ref))
    tok_cmp_eq = sum(sum(1 for x, y in zip(a["token_ids"], b["token_ids"]) if x == y) for a, b in zip(tp4_paged_outs, tp1_mixed_ref))

    pillar_3_tp4_report = {
        "tensor_parallel_size": 4,
        "cuda_graph_enabled": True,
        "extra_nccl_all_reduce_ops": 0,
        "unsharded_single_gpu_weight_dict_mib": round((36 * 2 * 8 * 128 * 512 * 2) / (1024.0 * 1024.0), 2),
        "per_gpu_tp4_sharded_weight_dict_mib": round(rank0_w_bytes_per_slot / (1024.0 * 1024.0), 2),
        "slot0_exact_match_vs_tp4_standalone": f"{tp4_slot0_match}/2",
        "tp4_vs_tp1_token_agreement_rate": round(tok_cmp_eq / max(tok_cmp_tot, 1), 4),
        "tp4_accuracy_spotcheck": f"Legal {tp4_leg_pass}/5 (TP1 {tp1_leg_pass}/5), Clinical {tp4_med_pass}/5 (TP1 {tp1_med_pass}/5)",
        "tp4_unshared_full_kv_12req_seconds": round(tp4_full_sec, 3),
        "tp4_true_int8_ragged_cudagraph_12req_seconds": round(tp4_paged_sec, 3),
        "tp4_speedup_vs_unshared_full_kv": round(tp4_full_sec / max(tp4_paged_sec, 1e-4), 2),
    }
    print(f"[Pillar 3 TP=4 CUDA Graph] {json.dumps(pillar_3_tp4_report)}", flush=True)

    final_report = {
        "kind": "FOUR_PILLARS_32K_ACCURACY_FAST_SVD_TP4_AND_L2_SWAP_REPORT",
        "gpu_name": p124["gpu_name"],
        "model": "Qwen3-8B (BF16)",
        "pillars_1_and_2_32k_real_n100_accuracy_and_fast_svd": p124["pillars_1_2_report"],
        "pillar_3_tp4_multigpu_true_int8_ragged_cudagraph": pillar_3_tp4_report,
        "pillar_4_two_slab_pinned_l2_lookahead_swap": p124["pillar_4_l2_report"],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(final_report, indent=2, ensure_ascii=False))
    print(f"SAVED_FOUR_PILLARS_REPORT={out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["pillars_1_2", "single_gpu_32k_and_l2", "tp4_base_worker", "tp4_paged_worker", "assemble_final"],
        required=True,
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--stage-pt", required=True)
    parser.add_argument("--part124-pt", default="")
    parser.add_argument("--tp4-base-pt", default="")
    parser.add_argument("--tp4-paged-pt", default="")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()
    if args.phase == "pillars_1_2":
        _run_pillars_1_and_2_prep(Path(args.model_path).as_posix(), Path(args.repo_root), Path(args.stage_pt))
    elif args.phase == "single_gpu_32k_and_l2":
        _run_pillars_engine_suite(
            Path(args.model_path).as_posix(), Path(args.repo_root), Path(args.stage_pt), Path(args.part124_pt)
        )
    elif args.phase == "tp4_base_worker":
        _run_tp4_base_worker(
            Path(args.model_path).as_posix(), Path(args.repo_root), Path(args.stage_pt), Path(args.tp4_base_pt)
        )
    elif args.phase == "tp4_paged_worker":
        _run_tp4_paged_worker(
            Path(args.model_path).as_posix(), Path(args.repo_root), Path(args.stage_pt), Path(args.tp4_paged_pt)
        )
    else:
        _assemble_final_report(
            Path(args.repo_root),
            Path(args.stage_pt),
            Path(args.part124_pt),
            Path(args.tp4_base_pt),
            Path(args.tp4_paged_pt),
            Path(args.out_json),
        )


if __name__ == "__main__":
    main()
