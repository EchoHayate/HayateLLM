"""Three-Stage Automatic Compressibility Gatekeeper for HayateLLM.

Replaces hand-tuned regex heuristics (`0.14` numeric density) with a zero-silent-failure
information-theoretic pipeline:
  - Stage 1 (Prefill Self-Information Gate): Piggybacks on L1 prefill logits to measure
    high-surprise spike bits (-log2 P(x_t | x_<t)), catching digit-free high-entropy chat
    (e.g., LoCoMo) while letting repetitive numeric boilerplate logs pass to O(1) LoRA.
  - Stage 2 (SVD Singular-Value Energy Spectrum Gate): Measures Frobenius energy capture
    sum(sigma_i^2) / ||X_cen||_F^2 during KV SVD, automatically splitting into Dual-Elastic
    segments when single-dictionary energy decays, or rejecting back to L1 if incompressible.
  - Stage 3 (Micro-Probe KL Circuit Breaker): Evaluates forward KL(P_full || P_compressed)
    on the document's highest-surprise spans before releasing L1 KV; trips and falls back to
    lossless L1 Paged KV whenever KL exceeds threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

from tinyvllm.lora.latent_index_weight_cache import (
    ElasticSegmentedLatentReceipt,
    LatentIndexWeightCompilationReceipt,
    _randomized_or_exact_svd,
)
from tinyvllm.lora.l1_eviction_archiver import compile_paged_l1_kv_zero_forward
from tinyvllm.lora.parametric_kv_weights import fold_inverse_rope_into_keys
from tinyvllm.lora.surprise_needle_hybrid import compute_token_self_information_nats


LN2: float = math.log(2.0)


@dataclass(frozen=True)
class Stage1EntropyRouteDecision:
    recommended_route: str  # "keep_l1_paged_kv" | "temporal_lora" | "latent_index_weight"
    num_tokens: int
    mean_bits_per_token: float
    high_surprise_token_fraction: float
    high_surprise_spike_bits: float
    lora_capacity_budget_bits: float
    reason: str


@dataclass(frozen=True)
class Stage2SVDSpectrumDecision:
    accepted: bool
    chosen_segment_tokens: int
    num_segments: int
    single_dict_energy_ratio: float
    final_energy_ratio: float
    reason: str
    receipt: LatentIndexWeightCompilationReceipt | ElasticSegmentedLatentReceipt | None


@dataclass(frozen=True)
class Stage3KLCircuitDecision:
    passed: bool
    circuit_tripped: bool
    mean_kl_nats: float
    max_kl_nats: float
    top1_agreement_ratio: float
    num_probe_tokens: int
    kl_threshold_nats: float
    fallback_action: str  # "commit_compressed" | "fallback_to_l1_kv"


@torch.no_grad()
def compute_chunked_lm_head_surprisal_nats(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    token_ids: torch.Tensor,
    *,
    lm_head_bias: torch.Tensor | None = None,
    prev_last_hidden: torch.Tensor | None = None,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute exact per-token self-information -ln P(x_t | x_<t) in bounded O(chunk_size * V) memory.

    Eliminates the ~10 GiB full-sequence [32768, 151936] logits allocation during online prefill,
    and supports seamless boundary stitching across Chunked Prefill steps via `prev_last_hidden`.
    """
    h = hidden_states.reshape(-1, hidden_states.shape[-1])
    toks = token_ids.reshape(-1).to(device=h.device, dtype=torch.long)
    if h.shape[0] != toks.shape[0]:
        raise ValueError(f"hidden_states rows ({h.shape[0]}) != token_ids len ({toks.shape[0]})")

    if prev_last_hidden is not None:
        p_h = prev_last_hidden.reshape(1, h.shape[-1]).to(device=h.device, dtype=h.dtype)
        pred_h = torch.cat([p_h, h[:-1]], dim=0)
        targets = toks
    else:
        if h.shape[0] <= 1:
            return torch.empty((0,), device=h.device, dtype=torch.float32)
        pred_h = h[:-1]
        targets = toks[1:]

    total = int(pred_h.shape[0])
    step = max(1, int(chunk_size))
    out = torch.empty((total,), device=h.device, dtype=torch.float32)
    w = lm_head_weight.to(device=h.device)
    b = lm_head_bias.to(device=h.device) if lm_head_bias is not None else None

    for start in range(0, total, step):
        end = min(total, start + step)
        logits_tile = F.linear(pred_h[start:end].to(dtype=w.dtype), w, b).float()
        out[start:end] = F.cross_entropy(logits_tile, targets[start:end], reduction="none")
        del logits_tile
    return out


@torch.no_grad()
def diagnose_stage1_self_information_route(
    token_surprises_nats: torch.Tensor | None = None,
    *,
    shift_logits: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    num_tokens: int | None = None,
    min_compress_tokens: int = 4096,
    surprise_spike_threshold_nats: float = 2.2,
    lora_rank: int = 16,
    bits_per_lora_rank_unit: float = 90.0,
    max_lora_spike_fraction: float = 0.085,
) -> Stage1EntropyRouteDecision:
    """Stage 1: Route L1 prefix using actual base-model token self-information (-log P(x_t | x_<t))."""
    if token_surprises_nats is None:
        if shift_logits is None or shift_labels is None:
            raise ValueError("Provide either token_surprises_nats or (shift_logits, shift_labels)")
        surprises = compute_token_self_information_nats(shift_logits, shift_labels).float()
    else:
        surprises = token_surprises_nats.detach().float().reshape(-1)

    n_tok = int(num_tokens if num_tokens is not None else surprises.numel())
    if n_tok <= 0 or surprises.numel() == 0:
        return Stage1EntropyRouteDecision(
            recommended_route="keep_l1_paged_kv",
            num_tokens=0,
            mean_bits_per_token=0.0,
            high_surprise_token_fraction=0.0,
            high_surprise_spike_bits=0.0,
            lora_capacity_budget_bits=float(lora_rank) * float(bits_per_lora_rank_unit),
            reason="empty_context",
        )

    bits = surprises / LN2
    thresh_bits = float(surprise_spike_threshold_nats) / LN2
    spike_mask = surprises > float(surprise_spike_threshold_nats)
    excess_spike_bits = float(torch.clamp(bits - thresh_bits, min=0.0).sum().item())
    spike_frac = float(spike_mask.float().mean().item())
    mean_bits = float(bits.mean().item())
    lora_budget_bits = float(lora_rank) * float(bits_per_lora_rank_unit)

    if n_tok < int(min_compress_tokens):
        return Stage1EntropyRouteDecision(
            recommended_route="keep_l1_paged_kv",
            num_tokens=n_tok,
            mean_bits_per_token=round(mean_bits, 4),
            high_surprise_token_fraction=round(spike_frac, 4),
            high_surprise_spike_bits=round(excess_spike_bits, 2),
            lora_capacity_budget_bits=round(lora_budget_bits, 2),
            reason=f"short_context_below_{min_compress_tokens}_stay_in_l1",
        )

    if excess_spike_bits <= lora_budget_bits and spike_frac <= float(max_lora_spike_fraction):
        return Stage1EntropyRouteDecision(
            recommended_route="temporal_lora",
            num_tokens=n_tok,
            mean_bits_per_token=round(mean_bits, 4),
            high_surprise_token_fraction=round(spike_frac, 4),
            high_surprise_spike_bits=round(excess_spike_bits, 2),
            lora_capacity_budget_bits=round(lora_budget_bits, 2),
            reason="low_novel_entropy_fits_fixed_rank_o1_lora",
        )

    return Stage1EntropyRouteDecision(
        recommended_route="latent_index_weight",
        num_tokens=n_tok,
        mean_bits_per_token=round(mean_bits, 4),
        high_surprise_token_fraction=round(spike_frac, 4),
        high_surprise_spike_bits=round(excess_spike_bits, 2),
        lora_capacity_budget_bits=round(lora_budget_bits, 2),
        reason="high_surprise_fact_entropy_exceeds_o1_lora_route_to_ot_latent_dir",
    )


@torch.no_grad()
def measure_kv_group_svd_energy_ratio(
    kv_cache: torch.Tensor,
    block_ids: list[int] | tuple[int, ...],
    num_tokens: int,
    *,
    cos_neg_prefix_len: torch.Tensor,
    sin_neg_prefix_len: torch.Tensor,
    rank: int = 384,
    segment_tokens: int = 32768,
    sink_tokens: int = 4,
    probe_layer_group_start: int | None = None,
    layer_group_size: int = 4,
) -> float:
    """Measure exact Frobenius variance explained by rank-r SVD on a representative KV layer group."""
    _, num_layers, _, bs, n_kv, h_dim = [int(x) for x in kv_cache.shape]
    n_tok = int(num_tokens)
    s_toks = min(int(sink_tokens), max(0, n_tok - 1))
    grp_b = max(1, min(int(layer_group_size), num_layers))
    g0 = (num_layers // 2) if probe_layer_group_start is None else int(probe_layer_group_start)
    g0 = max(0, min(g0, num_layers - grp_b))
    g1 = min(num_layers, g0 + grp_b)

    dev = kv_cache.device
    blk_idx = torch.tensor(list(block_ids), dtype=torch.int64, device=dev)
    cap = len(block_ids) * bs
    c_neg = cos_neg_prefix_len.to(device=dev, dtype=torch.float32)
    s_neg = sin_neg_prefix_len.to(device=dev, dtype=torch.float32)

    grp_k: list[torch.Tensor] = []
    grp_v: list[torch.Tensor] = []
    for l_idx in range(g0, g1):
        k_raw = kv_cache[0, l_idx].index_select(0, blk_idx).reshape(cap, n_kv, h_dim)[:n_tok].permute(1, 0, 2)
        v_raw = kv_cache[1, l_idx].index_select(0, blk_idx).reshape(cap, n_kv, h_dim)[:n_tok].permute(1, 0, 2).float()
        grp_k.append(fold_inverse_rope_into_keys(k_raw, c_neg, s_neg))
        grp_v.append(v_raw)

    seg_sz = max(64, int(segment_tokens)) if int(segment_tokens) > 0 else n_tok
    spans: list[tuple[int, int, int]] = []
    cur = s_toks + seg_sz
    if cur >= n_tok:
        spans.append((0, n_tok, s_toks))
    else:
        spans.append((0, cur, s_toks))
        while cur < n_tok:
            nxt = min(n_tok, cur + seg_sz)
            if n_tok - nxt < 64:
                nxt = n_tok
            spans.append((cur, nxt, 0))
            cur = nxt

    feat = n_kv * h_dim
    tot_energy = 0.0
    cap_energy = 0.0
    for t0, t1, sk_cnt in spans:
        ctx_len = (t1 - t0) - sk_cnt
        if ctx_len <= 0:
            continue
        kb_list = []
        vb_list = []
        for sub_i in range(g1 - g0):
            kc = grp_k[sub_i][:, t0 + sk_cnt : t1, :]
            vc = grp_v[sub_i][:, t0 + sk_cnt : t1, :]
            kc_cen = kc - kc.mean(dim=1, keepdim=True)
            vc_cen = vc - vc.mean(dim=1, keepdim=True)
            kb_list.append(kc_cen.permute(1, 0, 2).reshape(ctx_len, feat))
            vb_list.append(vc_cen.permute(1, 0, 2).reshape(ctx_len, feat))
        kj = torch.cat(kb_list, dim=1)
        vj = torch.cat(vb_list, dim=1)
        eff_r = min(int(rank), int(kj.shape[0]), int(kj.shape[1]))

        e_k_tot = float((kj * kj).sum().item())
        e_v_tot = float((vj * vj).sum().item())
        _, sk_vals, _ = _randomized_or_exact_svd(kj, eff_r, use_randomized_svd=True)
        _, sv_vals, _ = _randomized_or_exact_svd(vj, eff_r, use_randomized_svd=True)
        e_k_cap = float((sk_vals.float() ** 2).sum().item())
        e_v_cap = float((sv_vals.float() ** 2).sum().item())

        tot_energy += e_k_tot + e_v_tot
        cap_energy += min(e_k_tot, e_k_cap) + min(e_v_tot, e_v_cap)

    if tot_energy <= 1e-12:
        return 1.0
    return float(min(1.0, cap_energy / tot_energy))


@torch.no_grad()
def diagnose_stage2_svd_energy_and_compile(
    kv_cache: torch.Tensor,
    block_ids: list[int] | tuple[int, ...],
    num_tokens: int,
    *,
    num_q_heads: int,
    cos_neg_prefix_len: torch.Tensor,
    sin_neg_prefix_len: torch.Tensor,
    rank: int = 384,
    layer_group_size: int = 4,
    sink_tokens: int = 4,
    single_dict_energy_threshold: float = 0.968,
    min_accept_energy_threshold: float = 0.82,
    candidate_segment_sizes: tuple[int, ...] = (8192, 4096, 2048, 1024),
    max_segments: int = 20,
    absorb_sigma_in_weights: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> Stage2SVDSpectrumDecision:
    """Stage 2: 4-Gear Automatic SVD Energy Gearbox — shifts from 1-dict (94% saved) -> 8K/4K/2K (85% saved) -> 1K (75% lossless) or rejects to L1."""
    n_tok = int(num_tokens)
    max_s = max(1, int(max_segments))
    min_allowed_seg = max(256, (n_tok + max_s - 1) // max_s)

    single_e = measure_kv_group_svd_energy_ratio(
        kv_cache,
        block_ids,
        n_tok,
        cos_neg_prefix_len=cos_neg_prefix_len,
        sin_neg_prefix_len=sin_neg_prefix_len,
        rank=rank,
        segment_tokens=n_tok,
        sink_tokens=sink_tokens,
        layer_group_size=layer_group_size,
    )

    chosen_seg = n_tok
    final_e = single_e
    reason = "gear1_single_dictionary_energy_sufficient"

    if single_e < float(single_dict_energy_threshold) and max_s > 1:
        valid_cands = [c for c in sorted(candidate_segment_sizes, reverse=True) if min_allowed_seg <= c < n_tok]
        if not valid_cands and min_allowed_seg < n_tok:
            valid_cands = [min_allowed_seg]
        for seg_cand in valid_cands:
            cand_e = measure_kv_group_svd_energy_ratio(
                kv_cache,
                block_ids,
                n_tok,
                cos_neg_prefix_len=cos_neg_prefix_len,
                sin_neg_prefix_len=sin_neg_prefix_len,
                rank=rank,
                segment_tokens=seg_cand,
                sink_tokens=sink_tokens,
                layer_group_size=layer_group_size,
            )
            chosen_seg = seg_cand
            final_e = cand_e
            if cand_e >= float(single_dict_energy_threshold):
                reason = f"auto_gear_shift_seg_{seg_cand}_met_target_energy"
                break
            reason = f"auto_gear_shift_seg_{seg_cand}_max_precision_gear"

    if final_e < float(min_accept_energy_threshold):
        return Stage2SVDSpectrumDecision(
            accepted=False,
            chosen_segment_tokens=chosen_seg,
            num_segments=0,
            single_dict_energy_ratio=round(single_e, 4),
            final_energy_ratio=round(final_e, 4),
            reason=f"svd_energy_{final_e:.3f}_below_floor_{min_accept_energy_threshold:.3f}_reject_to_l1",
            receipt=None,
        )

    receipt = compile_paged_l1_kv_zero_forward(
        kv_cache,
        block_ids,
        n_tok,
        num_q_heads=num_q_heads,
        cos_neg_prefix_len=cos_neg_prefix_len,
        sin_neg_prefix_len=sin_neg_prefix_len,
        layer_group_size=layer_group_size,
        rank_k=rank,
        rank_v=rank,
        sink_tokens=sink_tokens,
        segment_tokens=chosen_seg,
        absorb_sigma_in_weights=absorb_sigma_in_weights,
        compute_dtype=compute_dtype,
    )
    n_segs = len(receipt.segments) if isinstance(receipt, ElasticSegmentedLatentReceipt) else 1
    return Stage2SVDSpectrumDecision(
        accepted=True,
        chosen_segment_tokens=chosen_seg,
        num_segments=n_segs,
        single_dict_energy_ratio=round(single_e, 4),
        final_energy_ratio=round(final_e, 4),
        reason=reason,
        receipt=receipt,
    )


def select_high_surprise_probe_spans(
    prefix_token_ids: list[int] | tuple[int, ...],
    token_surprises_nats: torch.Tensor | None = None,
    *,
    num_probes: int = 4,
    span_len: int = 24,
) -> list[list[int]]:
    """Pick M non-overlapping high-surprise token spans from the prefix as micro-probe continuations."""
    n = len(prefix_token_ids)
    if n <= span_len + 8:
        return [list(prefix_token_ids[-min(n, span_len) :])]

    if token_surprises_nats is not None and int(token_surprises_nats.numel()) == n:
        s = token_surprises_nats.detach().float().cpu()
        # Smooth with window=span_len to locate information-dense fact spans
        kern = torch.ones((1, 1, min(span_len, n)), dtype=torch.float32) / float(min(span_len, n))
        win_scores = F.conv1d(s.view(1, 1, -1), kern).view(-1)
        order = torch.argsort(win_scores, descending=True).tolist()
        chosen_starts: list[int] = []
        for idx in order:
            start = max(4, min(int(idx), n - span_len))
            if all(abs(start - prev) >= span_len * 2 for prev in chosen_starts):
                chosen_starts.append(start)
                if len(chosen_starts) >= int(num_probes):
                    break
        chosen_starts.sort()
    else:
        chosen_starts = [
            max(4, min(n - span_len, int((i + 1) * n / (num_probes + 1))))
            for i in range(int(num_probes))
        ]

    return [list(prefix_token_ids[st : st + span_len]) for st in chosen_starts]


@torch.no_grad()
def verify_stage3_micro_probe_kl_circuit_breaker(
    full_kv_logits: torch.Tensor,
    compressed_logits: torch.Tensor,
    *,
    max_safe_kl_nats: float = 0.18,
    min_top1_agreement: float = 0.85,
) -> Stage3KLCircuitDecision:
    """Stage 3: Compare Full-KV vs Compressed-State logits on high-surprise micro-probes; trip circuit on drift."""
    if full_kv_logits.shape != compressed_logits.shape or full_kv_logits.ndim < 2:
        raise ValueError(
            f"Logit shape mismatch in KL circuit breaker: {tuple(full_kv_logits.shape)} vs {tuple(compressed_logits.shape)}"
        )
    f_flat = full_kv_logits.detach().float().reshape(-1, full_kv_logits.shape[-1])
    c_flat = compressed_logits.detach().float().reshape(-1, compressed_logits.shape[-1])

    log_p_full = F.log_softmax(f_flat, dim=-1)
    log_p_comp = F.log_softmax(c_flat, dim=-1)
    p_full = log_p_full.exp()

    per_tok_kl = (p_full * (log_p_full - log_p_comp)).sum(dim=-1).clamp(min=0.0)
    mean_kl = float(per_tok_kl.mean().item())
    max_kl = float(per_tok_kl.max().item())

    top1_full = f_flat.argmax(dim=-1)
    top1_comp = c_flat.argmax(dim=-1)
    agree = float((top1_full == top1_comp).float().mean().item())

    passed = (mean_kl <= float(max_safe_kl_nats)) and (agree >= float(min_top1_agreement))
    return Stage3KLCircuitDecision(
        passed=passed,
        circuit_tripped=not passed,
        mean_kl_nats=round(mean_kl, 5),
        max_kl_nats=round(max_kl, 5),
        top1_agreement_ratio=round(agree, 4),
        num_probe_tokens=int(f_flat.shape[0]),
        kl_threshold_nats=float(max_safe_kl_nats),
        fallback_action="commit_compressed" if passed else "fallback_to_l1_kv",
    )
