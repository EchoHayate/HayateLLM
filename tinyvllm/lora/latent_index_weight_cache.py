from __future__ import annotations

from dataclasses import dataclass
import math
import re
import threading
import torch
from torch import nn
import torch.nn.functional as F

from tinyvllm.lora.parametric_kv_weights import fold_inverse_rope_into_keys

_CUSOLVER_LOCK = threading.Lock()


def classify_context_compression_route(
    prefix_text: str = "",
    *,
    token_surprises_nats: torch.Tensor | None = None,
    shift_logits: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    min_compress_tokens: int = 0,
    numeric_density_threshold: float = 0.14,
) -> dict:
    """Route a long context between Keep-L1, Fixed-Rank O(1) Temporal LoRA, or O(T) Paged Latent-Directory.

    When prefill token self-information (`token_surprises_nats` or `shift_logits` + `shift_labels`)
    is supplied, routes via Stage 1 of the information-theoretic Compressibility Gatekeeper
    (`-log2 P(x_t | x_<t)` spike bits vs O(1) LoRA capacity), eliminating regex misclassifications
    on digit-free episodic chat (e.g., LoCoMo) and repetitive numeric server logs.
    """
    if token_surprises_nats is not None or (shift_logits is not None and shift_labels is not None):
        from tinyvllm.lora.compressibility_gatekeeper import diagnose_stage1_self_information_route

        d1 = diagnose_stage1_self_information_route(
            token_surprises_nats,
            shift_logits=shift_logits,
            shift_labels=shift_labels,
            min_compress_tokens=max(0, int(min_compress_tokens)),
        )
        return {
            "recommended_route": d1.recommended_route,
            "routing_mode": "stage1_self_information",
            "num_tokens": d1.num_tokens,
            "mean_bits_per_token": d1.mean_bits_per_token,
            "high_surprise_token_fraction": d1.high_surprise_token_fraction,
            "high_surprise_spike_bits": d1.high_surprise_spike_bits,
            "lora_capacity_budget_bits": d1.lora_capacity_budget_bits,
            "reason": d1.reason,
        }

    words = prefix_text.split()
    n_words = max(len(words), 1)
    # Discount repetitive boilerplate lines (e.g., duplicated timestamp server logs) via unique-shingle ratio
    shingles = [" ".join(words[i : i + 5]) for i in range(0, max(1, len(words) - 4), 5)]
    uniqueness_ratio = len(set(shingles)) / float(max(len(shingles), 1))

    num_tokens = len(re.findall(r"\b\d+(?:\.\d+)?(?:%|mg|g|kg|ml|h|hr|hrs|x|usd|eur|ms|s|gb|mb)?\b", prefix_text.lower()))
    table_markers = sum(prefix_text.count(ch) for ch in ("|", ":", "=", ">=", "<=", "->", ";"))
    # Capture non-sentence-initial capitalized proper nouns / episodic named entities (e.g., LoCoMo chats)
    proper_entities = len(re.findall(r"(?<=[a-z,;]\s)[A-Z][a-z]{2,}", prefix_text))

    num_density = (num_tokens / float(n_words)) * uniqueness_ratio
    struct_density = (table_markers / float(n_words)) * uniqueness_ratio
    entity_density = (proper_entities / float(n_words)) * uniqueness_ratio
    score = num_density + 0.35 * struct_density + 1.8 * entity_density
    route = "latent_index_weight" if score >= float(numeric_density_threshold) else "temporal_lora"
    return {
        "recommended_route": route,
        "routing_mode": "text_entropy_fallback",
        "uniqueness_ratio": round(uniqueness_ratio, 4),
        "numeric_token_density": round(num_density, 4),
        "structural_marker_density": round(struct_density, 4),
        "named_entity_density": round(entity_density, 4),
        "composite_tabular_score": round(score, 4),
        "threshold": float(numeric_density_threshold),
    }


@torch.no_grad()
def quantize_int8_per_row(tensor_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric per-row INT8 quantization returning (q_int8, scale_fp16, byte_count)."""
    tf = tensor_2d.detach().float()
    max_abs = tf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales_fp16 = (max_abs / 127.0).to(dtype=torch.float16)
    q_int8 = torch.clamp(torch.round(tf / scales_fp16.float().clamp(min=1e-8)), -127, 127).to(torch.int8)
    total_bytes = int(q_int8.numel()) + int(scales_fp16.numel()) * 2
    return q_int8.contiguous(), scales_fp16.contiguous(), total_bytes


@torch.no_grad()
def compute_query_whitening_factors(
    queries_nhd: torch.Tensor,
    *,
    damping_rel: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-KV-head query covariance square-root L_Q and inverse L_Q^{-1}.

    queries_nhd: [num_kv_heads, num_queries, head_dim]
    Returns:
      chol_l: [num_kv_heads, head_dim, head_dim] such that E[q^T q] + eps I = L_Q L_Q^T
      chol_inv: [num_kv_heads, head_dim, head_dim] = L_Q^{-1}
    """
    qf = queries_nhd.detach().float()
    n_kv, n_q, d = qf.shape
    cov = torch.bmm(qf.transpose(1, 2), qf) / float(max(n_q, 1))
    tr_mean = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
    eye = torch.eye(d, device=qf.device, dtype=torch.float32).unsqueeze(0)
    cov_reg = 0.5 * (cov + cov.transpose(1, 2)) + float(damping_rel) * tr_mean * eye

    eigvals, eigvecs = torch.linalg.eigh(cov_reg)
    eigvals = eigvals.clamp(min=1e-7)
    sqrt_ev = torch.sqrt(eigvals)
    inv_sqrt_ev = 1.0 / sqrt_ev
    # L_Q = V diag(sqrt_ev), so L_Q L_Q^T = cov_reg, and L_Q^{-1} = diag(1/sqrt_ev) V^T
    l_mat = eigvecs * sqrt_ev.unsqueeze(1)
    l_inv = inv_sqrt_ev.unsqueeze(-1) * eigvecs.transpose(1, 2)
    return l_mat.contiguous(), l_inv.contiguous()


class SharedLatentDirectory(nn.Module):
    """Thin per-token KV directory shared across a block of B consecutive layers.

    Stores ONLY compact latent coordinates Z_K, Z_V in [ctx_len, rank] (quantized to INT8),
    acting as a lightweight 'table-of-contents / address directory' without materializing
    per-layer full [ctx_len, num_kv_heads * head_dim] KV caches.
    """

    def __init__(
        self,
        z_k: torch.Tensor,
        z_v: torch.Tensor,
        *,
        storage_bits: int = 8,
        compute_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if int(storage_bits) not in (8, 16, 32):
            raise ValueError("storage_bits must be 8, 16, or 32")
        self.storage_bits = int(storage_bits)
        self.ctx_len, self.rank_k = int(z_k.shape[0]), int(z_k.shape[1])
        self.rank_v = int(z_v.shape[1])
        if int(z_v.shape[0]) != self.ctx_len:
            raise ValueError("z_k and z_v must have identical token count")

        if self.storage_bits == 8:
            qk, sk, bk = quantize_int8_per_row(z_k)
            qv, sv, bv = quantize_int8_per_row(z_v)
            zk_eff = (qk.float() * sk.float()).to(device=device, dtype=compute_dtype).contiguous()
            zv_eff = (qv.float() * sv.float()).to(device=device, dtype=compute_dtype).contiguous()
            self.register_buffer("z_k_int8", qk.to(device=device).contiguous(), persistent=False)
            self.register_buffer("z_k_scale", sk.squeeze(-1).to(device=device).contiguous(), persistent=False)
            self.register_buffer("z_v_int8", qv.to(device=device).contiguous(), persistent=False)
            self.register_buffer("z_v_scale", sv.squeeze(-1).to(device=device).contiguous(), persistent=False)
            self._packed_bytes = bk + bv
        elif self.storage_bits == 16:
            zk_eff = z_k.detach().to(device=device, dtype=compute_dtype).contiguous()
            zv_eff = z_v.detach().to(device=device, dtype=compute_dtype).contiguous()
            self.z_k_int8 = None
            self.z_k_scale = None
            self.z_v_int8 = None
            self.z_v_scale = None
            self._packed_bytes = (zk_eff.numel() + zv_eff.numel()) * 2
        else:
            zk_eff = z_k.detach().to(device=device, dtype=torch.float32).contiguous()
            zv_eff = z_v.detach().to(device=device, dtype=torch.float32).contiguous()
            self.z_k_int8 = None
            self.z_k_scale = None
            self.z_v_int8 = None
            self.z_v_scale = None
            self._packed_bytes = (zk_eff.numel() + zv_eff.numel()) * 4

        self.register_buffer("z_k", zk_eff, persistent=False)
        self.register_buffer("z_v", zv_eff, persistent=False)

    def directory_byte_footprint(self) -> int:
        return int(self._packed_bytes)


class LayerWeightDictionaryBank(nn.Module):
    """Per-layer fixed-size O(1) dictionary weights (W_K, W_V) + exact sink anchor.

    Performs Matrix-Absorbed Zero-Decompression Lookup against a SharedLatentDirectory:
      1. Absorbs W_K into the incoming Query: q_latent = q_rot @ W_K^T ([B*H_q*S_q, rank_k]);
      2. Scores directly against the thin shared directory Z_K^T without ever decompressing [T, 1024] keys;
      3. Aggregates thin value coordinates probs @ Z_V ([B*H_q*S_q, rank_v]), then projects once via W_V!
    """

    def __init__(
        self,
        shared_dir: SharedLatentDirectory,
        *,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        w_k: torch.Tensor,
        mu_k: torch.Tensor,
        w_v: torch.Tensor,
        mu_v: torch.Tensor,
        sink_k_shifted: torch.Tensor,
        sink_v: torch.Tensor,
        weight_bits: int = 16,
        compute_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ):
        super().__init__()
        if int(weight_bits) not in (8, 16, 32):
            raise ValueError("weight_bits must be 8, 16, or 32")
        self.shared_dir = shared_dir
        self.num_q_heads = int(num_q_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.group_size = self.num_q_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.rank_k = int(w_k.shape[0])
        self.rank_v = int(w_v.shape[0])
        self.num_sink = int(sink_k_shifted.shape[1])
        self.weight_bits = int(weight_bits)
        self.compute_dtype = compute_dtype if int(weight_bits) != 32 else torch.float32

        # w_k, w_v input shape: [rank, num_kv_heads, head_dim]
        wk_2d = w_k.detach().float().reshape(self.rank_k, self.num_kv_heads * self.head_dim)
        wv_2d = w_v.detach().float().reshape(self.rank_v, self.num_kv_heads * self.head_dim)
        if self.weight_bits == 8:
            qwk, swk, b_wk = quantize_int8_per_row(wk_2d)
            qwv, swv, b_wv = quantize_int8_per_row(wv_2d)
            wk_eff = (qwk.float() * swk.float()).view(self.rank_k, self.num_kv_heads, self.head_dim)
            wv_eff = (qwv.float() * swv.float()).view(self.rank_v, self.num_kv_heads, self.head_dim)
            w_bytes = b_wk + b_wv
        elif self.weight_bits == 16:
            wk_eff = wk_2d.view(self.rank_k, self.num_kv_heads, self.head_dim)
            wv_eff = wv_2d.view(self.rank_v, self.num_kv_heads, self.head_dim)
            w_bytes = (wk_eff.numel() + wv_eff.numel()) * 2
        else:
            wk_eff = wk_2d.view(self.rank_k, self.num_kv_heads, self.head_dim)
            wv_eff = wv_2d.view(self.rank_v, self.num_kv_heads, self.head_dim)
            w_bytes = (wk_eff.numel() + wv_eff.numel()) * 4

        # Store [num_kv_heads, head_dim, rank_k] and [num_kv_heads, rank_v, head_dim] for fast batched bmm!
        wk_kdr = wk_eff.permute(1, 2, 0).to(device=device, dtype=self.compute_dtype).contiguous()
        wv_krd = wv_eff.permute(1, 0, 2).to(device=device, dtype=self.compute_dtype).contiguous()
        muk_kd = mu_k.detach().to(device=device, dtype=self.compute_dtype).contiguous()
        muv_kd = mu_v.detach().to(device=device, dtype=self.compute_dtype).contiguous()
        sk_ksd = sink_k_shifted.detach().to(device=device, dtype=self.compute_dtype).contiguous()
        sv_ksd = sink_v.detach().to(device=device, dtype=self.compute_dtype).contiguous()

        self.register_buffer("w_k_kdr", wk_kdr, persistent=False)
        self.register_buffer("w_v_krd", wv_krd, persistent=False)
        self.register_buffer("mu_k_kd", muk_kd, persistent=False)
        self.register_buffer("mu_v_kd", muv_kd, persistent=False)
        self.register_buffer("sink_k", sk_ksd, persistent=False)
        self.register_buffer("sink_v", sv_ksd, persistent=False)

        aux_elem_bytes = 4 if self.weight_bits == 32 else 2
        self._weight_bytes = int(w_bytes) + (muk_kd.numel() + muv_kd.numel() + sk_ksd.numel() + sv_ksd.numel()) * aux_elem_bytes

    def weight_byte_footprint(self) -> int:
        return int(self._weight_bytes)

    @torch.no_grad()
    def rotate_keys_in_place(self, cos_neg_dt: torch.Tensor, sin_neg_dt: torch.Tensor) -> None:
        """Rotate ONLY the compact dictionary weights (W_K, mu_K, sink_K) by RoPE(-dT) in <0.1 ms!

        Leaves all historical thin INT8 directory pages Z_K, Z_V 100% untouched!
        """
        c = cos_neg_dt.reshape(-1)
        s = sin_neg_dt.reshape(-1)
        wk_rkh = self.w_k_kdr.float().permute(2, 0, 1).contiguous()
        wk_rot = fold_inverse_rope_into_keys(wk_rkh, c, s).permute(1, 2, 0).to(dtype=self.compute_dtype).contiguous()
        self.w_k_kdr.copy_(wk_rot)
        muk_rot = fold_inverse_rope_into_keys(self.mu_k_kd.float(), c, s).to(dtype=self.compute_dtype).contiguous()
        self.mu_k_kd.copy_(muk_rot)
        if self.num_sink > 0:
            sk_rot = fold_inverse_rope_into_keys(self.sink_k.float(), c, s).to(dtype=self.compute_dtype).contiguous()
            self.sink_k.copy_(sk_rot)

    def compute_prefix_out_and_lse(
        self,
        q_g: torch.Tensor,
        eff_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute prefix-only (out_pref [bsz, K, G, s_q, D], lse_pref [bsz, K, G, s_q, 1]) in FP32."""
        bsz, _, _, s_q, _ = q_g.shape
        cdtype = self.compute_dtype
        m_rows = bsz * self.group_size * s_q
        q_kmd = q_g.to(dtype=cdtype).permute(1, 0, 2, 3, 4).reshape(self.num_kv_heads, m_rows, self.head_dim)

        q_lat_kmr = torch.bmm(q_kmd, self.w_k_kdr)
        q_lat_2d = q_lat_kmr.reshape(self.num_kv_heads * m_rows, self.rank_k)
        ctx_bias = torch.bmm(q_kmd, self.mu_k_kd.unsqueeze(-1))
        scores_ctx = (
            torch.matmul(q_lat_2d, self.shared_dir.z_k.t()).view(self.num_kv_heads, m_rows, self.shared_dir.ctx_len)
            + ctx_bias
        ).float() * eff_scale

        if self.num_sink > 0:
            scores_sink = torch.bmm(q_kmd, self.sink_k.transpose(1, 2)).float() * eff_scale
            scores_pref = torch.cat([scores_sink, scores_ctx], dim=-1)
        else:
            scores_pref = scores_ctx

        lse_pref = torch.logsumexp(scores_pref, dim=-1, keepdim=True)
        probs_pref = F.softmax(scores_pref, dim=-1)

        if self.num_sink > 0:
            probs_sink = probs_pref[:, :, : self.num_sink].to(dtype=cdtype)
            probs_ctx = probs_pref[:, :, self.num_sink :].to(dtype=cdtype)
            out_sink_kmd = torch.bmm(probs_sink, self.sink_v)
        else:
            probs_ctx = probs_pref.to(dtype=cdtype)
            out_sink_kmd = None

        v_lat_kmr = torch.matmul(
            probs_ctx.reshape(self.num_kv_heads * m_rows, self.shared_dir.ctx_len), self.shared_dir.z_v
        ).view(self.num_kv_heads, m_rows, self.rank_v)
        ctx_mass = probs_ctx.float().sum(dim=-1, keepdim=True).to(dtype=cdtype)
        out_ctx_kmd = torch.bmm(v_lat_kmr, self.w_v_krd) + ctx_mass * self.mu_v_kd.unsqueeze(1)
        out_pref_f32 = (out_ctx_kmd + out_sink_kmd).float() if out_sink_kmd is not None else out_ctx_kmd.float()
        out_pref = out_pref_f32.view(self.num_kv_heads, bsz, self.group_size, s_q, self.head_dim).permute(1, 0, 2, 3, 4)
        lse_pref_5d = lse_pref.view(self.num_kv_heads, bsz, self.group_size, s_q, 1).permute(1, 0, 2, 3, 4)
        return out_pref, lse_pref_5d

    def forward_fused_attention(
        self,
        q_local: torch.Tensor,
        k_local: torch.Tensor,
        v_local: torch.Tensor,
        *,
        local_padding_mask: torch.Tensor | None = None,
        is_causal_local: bool = True,
        scale: float | None = None,
    ) -> torch.Tensor:
        orig_dtype = q_local.dtype
        bsz, _, s_q, _ = q_local.shape
        s_k = k_local.shape[2]
        eff_scale = float(scale if scale is not None else (1.0 / math.sqrt(float(self.head_dim))))
        cdtype = self.compute_dtype

        # q_grouped: [bsz, num_kv_heads, group_size, s_q, head_dim] -> [num_kv_heads, bsz * group_size * s_q, head_dim]
        q_g = q_local.to(dtype=cdtype).view(bsz, self.num_kv_heads, self.group_size, s_q, self.head_dim)
        m_rows = bsz * self.group_size * s_q
        q_kmd = q_g.permute(1, 0, 2, 3, 4).reshape(self.num_kv_heads, m_rows, self.head_dim)

        # 1) Absorb W_K into Query (NO decompression of Z_K!): [K, M, D] @ [K, D, R_k] -> [K, M, R_k]
        q_lat_kmr = torch.bmm(q_kmd, self.w_k_kdr)
        # Shared directory lookup across all 32 Q heads in 1 single Tensor-Core GEMM!
        q_lat_2d = q_lat_kmr.reshape(self.num_kv_heads * m_rows, self.rank_k)
        # [K * M, R_k] @ [R_k, T_ctx] -> [K * M, T_ctx]
        ctx_Bias = torch.bmm(q_kmd, self.mu_k_kd.unsqueeze(-1))  # [K, M, 1]
        scores_ctx = (
            torch.matmul(q_lat_2d, self.shared_dir.z_k.t()).view(self.num_kv_heads, m_rows, self.shared_dir.ctx_len)
            + ctx_Bias
        ).float() * eff_scale

        # 2) Exact attention sink scores (tiny S=4 tokens): [K, M, D] @ [K, D, S] -> [K, M, S]
        if self.num_sink > 0:
            scores_sink = torch.bmm(q_kmd, self.sink_k.transpose(1, 2)).float() * eff_scale
            scores_pref = torch.cat([scores_sink, scores_ctx], dim=-1)  # [K, M, S + T_ctx]
        else:
            scores_pref = scores_ctx

        lse_pref = torch.logsumexp(scores_pref, dim=-1, keepdim=True)  # [K, M, 1]
        probs_pref = F.softmax(scores_pref, dim=-1)  # [K, M, S + T_ctx]

        if self.num_sink > 0:
            probs_sink = probs_pref[:, :, : self.num_sink].to(dtype=cdtype)
            probs_ctx = probs_pref[:, :, self.num_sink :].to(dtype=cdtype)
            out_sink_kmd = torch.bmm(probs_sink, self.sink_v)  # [K, M, D]
        else:
            probs_ctx = probs_pref.to(dtype=cdtype)
            out_sink_kmd = None

        # 3) Read from thin Value Directory Z_V, THEN project tiny [K, M, R_v] via W_V (NO decompression of Z_V!)
        # [K * M, T_ctx] @ [T_ctx, R_v] -> [K, M, R_v]
        v_lat_kmr = torch.matmul(probs_ctx.reshape(self.num_kv_heads * m_rows, self.shared_dir.ctx_len), self.shared_dir.z_v).view(
            self.num_kv_heads, m_rows, self.rank_v
        )
        ctx_mass = probs_ctx.float().sum(dim=-1, keepdim=True).to(dtype=cdtype)  # [K, M, 1]
        out_ctx_kmd = torch.bmm(v_lat_kmr, self.w_v_krd) + ctx_mass * self.mu_v_kd.unsqueeze(1)
        out_pref_f32 = (out_ctx_kmd + out_sink_kmd).float() if out_sink_kmd is not None else out_ctx_kmd.float()
        out_pref = out_pref_f32.view(self.num_kv_heads, bsz, self.group_size, s_q, self.head_dim).permute(1, 0, 2, 3, 4)
        lse_pref_5d = lse_pref.view(self.num_kv_heads, bsz, self.group_size, s_q, 1).permute(1, 0, 2, 3, 4)

        # 4) Local suffix attention (question + newly generated tokens)
        qf_5d = q_g.float()
        kf_4d = k_local.float()
        vf_4d = v_local.float()
        scores_loc = torch.einsum("bkgsd,bktd->bkgst", qf_5d, kf_4d) * eff_scale

        valid_mask = torch.ones((bsz, 1, 1, s_q, s_k), device=q_local.device, dtype=torch.bool)
        if is_causal_local and s_q > 1:
            offset = s_k - s_q
            q_idx = torch.arange(s_q, device=q_local.device).unsqueeze(1) + offset
            k_idx = torch.arange(s_k, device=q_local.device).unsqueeze(0)
            valid_mask = valid_mask & (k_idx <= q_idx).view(1, 1, 1, s_q, s_k)
        if local_padding_mask is not None:
            valid_k = local_padding_mask.to(device=q_local.device, dtype=torch.bool).view(bsz, 1, 1, 1, s_k)
            valid_mask = valid_mask & valid_k

        has_any_loc = valid_mask.any(dim=-1, keepdim=True)
        scores_loc_masked = scores_loc.masked_fill(~valid_mask, -1e9)
        scores_loc_safe = torch.where(has_any_loc, scores_loc_masked, torch.zeros_like(scores_loc_masked))
        raw_lse_loc = torch.logsumexp(scores_loc_safe, dim=-1, keepdim=True)
        lse_loc = torch.where(has_any_loc, raw_lse_loc, torch.full_like(raw_lse_loc, -1e9))
        probs_loc = torch.where(has_any_loc, F.softmax(scores_loc_safe, dim=-1), torch.zeros_like(scores_loc_safe))
        out_loc = torch.einsum("bkgst,bktd->bkgsd", probs_loc, vf_4d)

        # 5) Exact log-sum-exp online softmax merge between prefix directory+weights and local KV
        m_max = torch.maximum(lse_pref_5d, lse_loc)
        alpha_pref = torch.exp(lse_pref_5d - m_max)
        alpha_loc = torch.where(has_any_loc, torch.exp(lse_loc - m_max), torch.zeros_like(lse_loc))
        denom = (alpha_pref + alpha_loc).clamp(min=1e-12)
        out_fused = (alpha_pref * out_pref + alpha_loc * out_loc) / denom
        return out_fused.reshape(bsz, self.num_q_heads, s_q, self.head_dim).to(dtype=orig_dtype)


@dataclass
class LatentIndexWeightCompilationReceipt:
    layer_banks: list[LayerWeightDictionaryBank]
    shared_directories: list[SharedLatentDirectory]
    directory_bytes: int
    weight_bytes: int
    total_bytes: int
    layer_group_size: int
    rank_k: int
    rank_v: int


@torch.no_grad()
def _randomized_or_exact_svd(
    mat: torch.Tensor,
    eff_r: int,
    *,
    use_randomized_svd: bool | None = None,
    oversample: int = 32,
    n_iter: int = 2,
    seed: int = 2026,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """QR-stabilized Halko-Martinsson-Tropp Randomized Subspace Iteration SVD for 16K-64K+ contexts!

    When max(M, N) >= 2048 and min(M, N) > eff_r + oversample, avoids O(M^2 N) full cuSOLVER gesvd
    and computes top-eff_r factors in milliseconds via 2-step QR subspace iteration in FP32.
    """
    m_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
    k_sub = min(int(eff_r) + int(oversample), m_rows, n_cols)
    auto_rand = max(m_rows, n_cols) >= 2048 and min(m_rows, n_cols) > k_sub + 16
    run_rand = auto_rand if use_randomized_svd is None else (bool(use_randomized_svd) and min(m_rows, n_cols) > k_sub)

    if not run_rand:
        with _CUSOLVER_LOCK:
            u_full, s_full, vt_full = torch.linalg.svd(mat, full_matrices=False)
        return u_full[:, :eff_r], s_full[:eff_r], vt_full[:eff_r, :]

    gen = torch.Generator(device=mat.device)
    gen.manual_seed(int(seed))
    if m_rows >= n_cols:
        omega = torch.randn((n_cols, k_sub), generator=gen, device=mat.device, dtype=torch.float32)
        with _CUSOLVER_LOCK:
            q_mat, _ = torch.linalg.qr(torch.matmul(mat, omega), mode="reduced")
            for _ in range(max(0, int(n_iter))):
                z_mat, _ = torch.linalg.qr(torch.matmul(mat.t(), q_mat), mode="reduced")
                q_mat, _ = torch.linalg.qr(torch.matmul(mat, z_mat), mode="reduced")
            b_small = torch.matmul(q_mat.t(), mat)
            u_b, s_b, vt_b = torch.linalg.svd(b_small, full_matrices=False)
        return torch.matmul(q_mat, u_b[:, :eff_r]), s_b[:eff_r], vt_b[:eff_r, :]
    else:
        omega = torch.randn((m_rows, k_sub), generator=gen, device=mat.device, dtype=torch.float32)
        with _CUSOLVER_LOCK:
            q_mat, _ = torch.linalg.qr(torch.matmul(mat.t(), omega), mode="reduced")
            for _ in range(max(0, int(n_iter))):
                z_mat, _ = torch.linalg.qr(torch.matmul(mat, q_mat), mode="reduced")
                q_mat, _ = torch.linalg.qr(torch.matmul(mat.t(), z_mat), mode="reduced")
            b_small = torch.matmul(mat, q_mat)
            u_b, s_b, vt_b = torch.linalg.svd(b_small, full_matrices=False)
        return u_b[:, :eff_r], s_b[:eff_r], torch.matmul(vt_b[:eff_r, :], q_mat.t())


@torch.no_grad()
def compile_block_shared_latent_index_and_weights(
    *,
    layer_keys_post_rope: list[torch.Tensor],
    layer_values: list[torch.Tensor],
    layer_ref_queries: list[torch.Tensor] | None,
    cos_neg_total_len: torch.Tensor,
    sin_neg_total_len: torch.Tensor,
    num_q_heads: int,
    sink_tokens: int = 4,
    layer_group_size: int = 4,
    rank_k: int = 384,
    rank_v: int = 384,
    index_bits: int = 8,
    weight_bits: int = 16,
    use_centering: bool = True,
    use_query_whitening: bool = True,
    use_randomized_svd: bool | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> LatentIndexWeightCompilationReceipt:
    """Decompose multi-layer post-RoPE KV cache into Thin Shared Directories + Per-Layer O(1) Weight Dictionaries.

    Each element of layer_keys_post_rope / layer_values has shape [num_kv_heads, total_prefix_len, head_dim].
    Each element of layer_ref_queries (if provided) has shape [num_kv_heads, num_queries, head_dim].
    """
    num_layers = len(layer_keys_post_rope)
    if num_layers == 0 or len(layer_values) != num_layers:
        raise ValueError("layer_keys_post_rope and layer_values must be non-empty and match in length")

    n_kv, total_len, h_dim = layer_keys_post_rope[0].shape
    c_tot = cos_neg_total_len.reshape(-1) if cos_neg_total_len.numel() == h_dim else cos_neg_total_len
    s_tot = sin_neg_total_len.reshape(-1) if sin_neg_total_len.numel() == h_dim else sin_neg_total_len
    s_toks = min(max(int(sink_tokens), 0), max(total_len - 1, 0))
    ctx_len = total_len - s_toks
    if ctx_len <= 0:
        raise ValueError("total_prefix_len must exceed sink_tokens")

    grp_b = max(1, int(layer_group_size))
    shared_dirs: list[SharedLatentDirectory] = []
    layer_banks: list[LayerWeightDictionaryBank] = []
    dir_bytes_sum = 0
    w_bytes_sum = 0

    for g_start in range(0, num_layers, grp_b):
        g_end = min(g_start + grp_b, num_layers)
        b_cur = g_end - g_start

        k_blocks_whitened = []
        v_blocks_centered = []
        per_layer_meta = []

        for l_idx in range(g_start, g_end):
            k_full_shifted = fold_inverse_rope_into_keys(
                layer_keys_post_rope[l_idx], c_tot, s_tot
            )  # [n_kv, total_len, h_dim]
            v_full = layer_values[l_idx].detach().float()

            sk = k_full_shifted[:, :s_toks, :]
            sv = v_full[:, :s_toks, :]
            kc = k_full_shifted[:, s_toks:, :]  # [n_kv, ctx_len, h_dim]
            vc = v_full[:, s_toks:, :]

            if use_centering:
                mu_k = kc.mean(dim=1)  # [n_kv, h_dim]
                mu_v = vc.mean(dim=1)  # [n_kv, h_dim]
                kc_cen = kc - mu_k.unsqueeze(1)
                vc_cen = vc - mu_v.unsqueeze(1)
            else:
                mu_k = torch.zeros((n_kv, h_dim), dtype=kc.dtype, device=kc.device)
                mu_v = torch.zeros((n_kv, h_dim), dtype=vc.dtype, device=vc.device)
                kc_cen = kc
                vc_cen = vc

            if use_query_whitening and layer_ref_queries is not None and layer_ref_queries[l_idx] is not None:
                l_mat, l_inv = compute_query_whitening_factors(layer_ref_queries[l_idx].to(kc_cen.device))
                kc_w = torch.bmm(kc_cen, l_mat)  # [n_kv, ctx_len, h_dim]
            else:
                l_inv = None
                kc_w = kc_cen

            # Reshape [n_kv, ctx_len, h_dim] -> [ctx_len, n_kv * h_dim]
            k_blocks_whitened.append(kc_w.permute(1, 0, 2).reshape(ctx_len, n_kv * h_dim))
            v_blocks_centered.append(vc_cen.permute(1, 0, 2).reshape(ctx_len, n_kv * h_dim))
            per_layer_meta.append((sk, sv, mu_k, mu_v, l_inv))

        k_joint = torch.cat(k_blocks_whitened, dim=1)  # [ctx_len, b_cur * n_kv * h_dim]
        v_joint = torch.cat(v_blocks_centered, dim=1)

        eff_rk = min(int(rank_k), k_joint.shape[0], k_joint.shape[1])
        eff_rv = min(int(rank_v), v_joint.shape[0], v_joint.shape[1])

        uk, sk_vals, vkt = _randomized_or_exact_svd(k_joint, eff_rk, use_randomized_svd=use_randomized_svd)
        uv, sv_vals, vvt = _randomized_or_exact_svd(v_joint, eff_rv, use_randomized_svd=use_randomized_svd)

        # Balance singular values equally between Directory (sqrt(S)) and Weight Dictionary (sqrt(S))
        # so INT8 dynamic ranges of both Z and W are well-conditioned!
        sqrt_sk = torch.sqrt(sk_vals.clamp(min=1e-10))
        sqrt_sv = torch.sqrt(sv_vals.clamp(min=1e-10))

        z_k_grp = uk * sqrt_sk.unsqueeze(0)  # [ctx_len, eff_rk]
        w_k_joint = sqrt_sk.unsqueeze(1) * vkt  # [eff_rk, b_cur * n_kv * h_dim]

        z_v_grp = uv * sqrt_sv.unsqueeze(0)  # [ctx_len, eff_rv]
        w_v_joint = sqrt_sv.unsqueeze(1) * vvt  # [eff_rv, b_cur * n_kv * h_dim]

        s_dir = SharedLatentDirectory(
            z_k_grp, z_v_grp, storage_bits=index_bits, compute_dtype=compute_dtype, device=device
        )
        shared_dirs.append(s_dir)
        dir_bytes_sum += s_dir.directory_byte_footprint()

        feat_per_layer = n_kv * h_dim
        for sub_i in range(b_cur):
            sk, sv, mu_k, mu_v, l_inv = per_layer_meta[sub_i]
            wk_sub = w_k_joint[:, sub_i * feat_per_layer : (sub_i + 1) * feat_per_layer].view(eff_rk, n_kv, h_dim)
            wv_sub = w_v_joint[:, sub_i * feat_per_layer : (sub_i + 1) * feat_per_layer].view(eff_rv, n_kv, h_dim)

            if l_inv is not None:
                # Un-whiten W_K: wk_sub [eff_rk, n_kv, h_dim] -> per head [eff_rk, h_dim] @ l_inv [h_dim, h_dim]
                wk_unw = torch.bmm(wk_sub.permute(1, 0, 2), l_inv).permute(1, 0, 2).contiguous()
            else:
                wk_unw = wk_sub.contiguous()

            bank = LayerWeightDictionaryBank(
                s_dir,
                num_q_heads=num_q_heads,
                num_kv_heads=n_kv,
                head_dim=h_dim,
                w_k=wk_unw,
                mu_k=mu_k,
                w_v=wv_sub,
                mu_v=mu_v,
                sink_k_shifted=sk,
                sink_v=sv,
                weight_bits=weight_bits,
                compute_dtype=compute_dtype,
                device=device,
            )
            layer_banks.append(bank)
            w_bytes_sum += bank.weight_byte_footprint()

    return LatentIndexWeightCompilationReceipt(
        layer_banks=layer_banks,
        shared_directories=shared_dirs,
        directory_bytes=dir_bytes_sum,
        weight_bytes=w_bytes_sum,
        total_bytes=dir_bytes_sum + w_bytes_sum,
        layer_group_size=grp_b,
        rank_k=int(rank_k),
        rank_v=int(rank_v),
    )


def _brand_incremental_centered_svd(
    z_old: torch.Tensor,
    w_old: torch.Tensor,
    mu_old: torch.Tensor,
    delta_raw: torch.Tensor,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Brand block-incremental centered SVD without touching raw [T_old, F] history!

    z_old: [T_old, r_old], w_old: [r_old, F], mu_old: [F], delta_raw: [dT, F]
    Returns (z_new [T_old + dT, eff_r], w_new [eff_r, F], mu_comb [F]).
    """
    t_old = int(z_old.shape[0])
    dt = int(delta_raw.shape[0])
    feat_dim = int(w_old.shape[1])
    r_old = int(z_old.shape[1])
    dev = delta_raw.device

    zf = z_old.to(device=dev, dtype=torch.float32)
    wf = w_old.to(device=dev, dtype=torch.float32)
    muf = mu_old.to(device=dev, dtype=torch.float32)
    df = delta_raw.to(device=dev, dtype=torch.float32)

    mu_comb = (float(t_old) * muf + df.sum(dim=0)) / float(t_old + dt)
    mean_shift = (muf - mu_comb).unsqueeze(0)  # [1, F]
    delta_cen = df - mu_comb.unsqueeze(0)  # [dT, F]

    # Build compact factor matrices L: [T_old + dT, r_old + 1 + dT], R_rhs: [r_old + 1 + dT, F]
    inner_k = r_old + 1 + dt
    l_mat = torch.zeros((t_old + dt, inner_k), device=dev, dtype=torch.float32)
    l_mat[:t_old, :r_old] = zf
    l_mat[:t_old, r_old] = 1.0
    l_mat[t_old:, r_old + 1 :] = torch.eye(dt, device=dev, dtype=torch.float32)

    r_rhs = torch.cat([wf, mean_shift, delta_cen], dim=0)  # [inner_k, F]

    q_l, r_l = torch.linalg.qr(l_mat, mode="reduced")
    q_r, r_r = torch.linalg.qr(r_rhs.t(), mode="reduced")
    core = torch.matmul(r_l, r_r.t())  # [<= inner_k, <= inner_k] tiny core!

    u_c, s_c, vt_c = torch.linalg.svd(core, full_matrices=False)
    eff_r = min(int(rank), int(s_c.shape[0]), t_old + dt, feat_dim)
    sqrt_s = torch.sqrt(s_c[:eff_r].clamp(min=1e-10))

    z_new = torch.matmul(q_l, u_c[:, :eff_r]) * sqrt_s.unsqueeze(0)
    w_new = sqrt_s.unsqueeze(1) * torch.matmul(vt_c[:eff_r, :], q_r.t())
    return z_new.contiguous(), w_new.contiguous(), mu_comb.contiguous()


@torch.no_grad()
def append_streaming_chunk_incremental_svd(
    prev_receipt: LatentIndexWeightCompilationReceipt,
    *,
    delta_layer_keys_post_rope: list[torch.Tensor],
    delta_layer_values: list[torch.Tensor],
    cos_neg_delta_len: torch.Tensor,
    sin_neg_delta_len: torch.Tensor,
    cos_neg_new_total_len: torch.Tensor | None = None,
    sin_neg_new_total_len: torch.Tensor | None = None,
    delta_keys_global_positions: bool = True,
    index_bits: int = 8,
    weight_bits: int = 16,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> LatentIndexWeightCompilationReceipt:
    """Streamingly append a new chunk of dT tokens to an existing Thin-Directory + Weight-Dictionary cache!

    Never touches or stores historical raw [T_old, F] KV cache:
      1. Shifts all historical keys by -dT positions in O(1) time by applying RoPE(-dT) ONLY to W_K, mu_K, and sink_K;
      2. Folds RoPE(-T_new) (if delta_keys_global_positions=True) or RoPE(-dT) (if chunk ran at local 0..dT-1
         against the shifted directory) into the new dT chunk keys;
      3. Updates Z and W in milliseconds via Brand's exact block-incremental centered SVD!
    """
    num_layers = len(prev_receipt.layer_banks)
    if len(delta_layer_keys_post_rope) != num_layers or len(delta_layer_values) != num_layers:
        raise ValueError("delta_layer_keys_post_rope and delta_layer_values must match prev_receipt layers")

    c_dt = cos_neg_delta_len.reshape(-1)
    s_dt = sin_neg_delta_len.reshape(-1)
    if delta_keys_global_positions:
        if cos_neg_new_total_len is None or sin_neg_new_total_len is None:
            raise ValueError("cos_neg_new_total_len and sin_neg_new_total_len required when delta_keys_global_positions=True")
        c_dk = cos_neg_new_total_len.reshape(-1)
        s_dk = sin_neg_new_total_len.reshape(-1)
    else:
        c_dk, s_dk = c_dt, s_dt

    grp_b = prev_receipt.layer_group_size
    rk = prev_receipt.rank_k
    rv = prev_receipt.rank_v
    first_bank = prev_receipt.layer_banks[0]
    n_q = first_bank.num_q_heads
    n_kv = first_bank.num_kv_heads
    h_dim = first_bank.head_dim
    feat_per_layer = n_kv * h_dim
    dt = int(delta_layer_keys_post_rope[0].shape[1])

    new_dirs: list[SharedLatentDirectory] = []
    new_banks: list[LayerWeightDictionaryBank] = []
    dir_bytes_sum = 0
    w_bytes_sum = 0

    for g_idx, g_start in enumerate(range(0, num_layers, grp_b)):
        g_end = min(g_start + grp_b, num_layers)
        b_cur = g_end - g_start
        old_dir = prev_receipt.shared_directories[g_idx]

        old_wk_parts, old_wv_parts = [], []
        old_muk_parts, old_muv_parts = [], []
        delta_k_parts, delta_v_parts = [], []
        shifted_sinks = []

        for l_idx in range(g_start, g_end):
            ob = prev_receipt.layer_banks[l_idx]
            # ob.w_k_kdr: [n_kv, h_dim, r_old] -> [r_old, n_kv, h_dim] -> apply RoPE(-dT) along last dim!
            wk_rkh = ob.w_k_kdr.float().permute(2, 0, 1).contiguous()
            wk_shifted = fold_inverse_rope_into_keys(wk_rkh, c_dt, s_dt)
            muk_shifted = fold_inverse_rope_into_keys(ob.mu_k_kd.float(), c_dt, s_dt)
            sk_shifted = (
                fold_inverse_rope_into_keys(ob.sink_k.float(), c_dt, s_dt)
                if ob.num_sink > 0
                else ob.sink_k.float()
            )
            sv_kept = ob.sink_v.float()
            shifted_sinks.append((sk_shifted, sv_kept))

            old_wk_parts.append(wk_shifted.reshape(wk_shifted.shape[0], feat_per_layer))
            old_muk_parts.append(muk_shifted.reshape(feat_per_layer))

            wv_rkh = ob.w_v_krd.float().permute(1, 0, 2).contiguous()
            old_wv_parts.append(wv_rkh.reshape(wv_rkh.shape[0], feat_per_layer))
            old_muv_parts.append(ob.mu_v_kd.float().reshape(feat_per_layer))

            dk_shifted = fold_inverse_rope_into_keys(
                delta_layer_keys_post_rope[l_idx], c_dk, s_dk
            )  # [n_kv, dT, h_dim]
            dv_raw = delta_layer_values[l_idx].detach().float()
            delta_k_parts.append(dk_shifted.permute(1, 0, 2).reshape(dt, feat_per_layer))
            delta_v_parts.append(dv_raw.permute(1, 0, 2).reshape(dt, feat_per_layer))

        z_k_new, w_k_new, mu_k_new = _brand_incremental_centered_svd(
            old_dir.z_k.float(),
            torch.cat(old_wk_parts, dim=1),
            torch.cat(old_muk_parts, dim=0),
            torch.cat(delta_k_parts, dim=1),
            rk,
        )
        z_v_new, w_v_new, mu_v_new = _brand_incremental_centered_svd(
            old_dir.z_v.float(),
            torch.cat(old_wv_parts, dim=1),
            torch.cat(old_muv_parts, dim=0),
            torch.cat(delta_v_parts, dim=1),
            rv,
        )

        s_dir = SharedLatentDirectory(
            z_k_new, z_v_new, storage_bits=index_bits, compute_dtype=compute_dtype, device=device
        )
        new_dirs.append(s_dir)
        dir_bytes_sum += s_dir.directory_byte_footprint()

        eff_rk, eff_rv = z_k_new.shape[1], z_v_new.shape[1]
        for sub_i in range(b_cur):
            sk_s, sv_s = shifted_sinks[sub_i]
            f0, f1 = sub_i * feat_per_layer, (sub_i + 1) * feat_per_layer
            bank = LayerWeightDictionaryBank(
                s_dir,
                num_q_heads=n_q,
                num_kv_heads=n_kv,
                head_dim=h_dim,
                w_k=w_k_new[:, f0:f1].view(eff_rk, n_kv, h_dim),
                mu_k=mu_k_new[f0:f1].view(n_kv, h_dim),
                w_v=w_v_new[:, f0:f1].view(eff_rv, n_kv, h_dim),
                mu_v=mu_v_new[f0:f1].view(n_kv, h_dim),
                sink_k_shifted=sk_s,
                sink_v=sv_s,
                weight_bits=weight_bits,
                compute_dtype=compute_dtype,
                device=device,
            )
            new_banks.append(bank)
            w_bytes_sum += bank.weight_byte_footprint()

    return LatentIndexWeightCompilationReceipt(
        layer_banks=new_banks,
        shared_directories=new_dirs,
        directory_bytes=dir_bytes_sum,
        weight_bytes=w_bytes_sum,
        total_bytes=dir_bytes_sum + w_bytes_sum,
        layer_group_size=grp_b,
        rank_k=rk,
        rank_v=rv,
    )


class ElasticSegmentedLatentLayerBank(nn.Module):
    """Dual-Elastic per-layer bank where BOTH thin directories AND weight dictionaries grow by segment!"""

    def __init__(self, segment_banks: list[LayerWeightDictionaryBank]):
        super().__init__()
        self.segment_banks = nn.ModuleList(segment_banks)
        first = segment_banks[0]
        self.num_q_heads = first.num_q_heads
        self.num_kv_heads = first.num_kv_heads
        self.group_size = first.group_size
        self.head_dim = first.head_dim
        self.compute_dtype = first.compute_dtype

    def forward_fused_attention(
        self,
        q_local: torch.Tensor,
        k_local: torch.Tensor,
        v_local: torch.Tensor,
        *,
        local_padding_mask: torch.Tensor | None = None,
        is_causal_local: bool = True,
        scale: float | None = None,
    ) -> torch.Tensor:
        orig_dtype = q_local.dtype
        bsz, _, s_q, _ = q_local.shape
        s_k = k_local.shape[2]
        eff_scale = float(scale if scale is not None else (1.0 / math.sqrt(float(self.head_dim))))
        q_g = q_local.to(dtype=self.compute_dtype).view(bsz, self.num_kv_heads, self.group_size, s_q, self.head_dim)

        # Online LogSumExp merge across ALL elastic segments 0 .. C-1!
        run_o, run_lse = self.segment_banks[0].compute_prefix_out_and_lse(q_g, eff_scale)
        for seg_b in list(self.segment_banks)[1:]:
            seg_o, seg_lse = seg_b.compute_prefix_out_and_lse(q_g, eff_scale)
            m_new = torch.maximum(run_lse, seg_lse)
            w1 = torch.exp(run_lse - m_new)
            w2 = torch.exp(seg_lse - m_new)
            z_sum = (w1 + w2).clamp(min=1e-12)
            run_o = (w1 * run_o + w2 * seg_o) / z_sum
            run_lse = m_new + torch.log(z_sum)

        # Local suffix attention
        scores_loc = torch.einsum("bkgsd,bktd->bkgst", q_g.float(), k_local.float()) * eff_scale
        valid_mask = torch.ones((bsz, 1, 1, s_q, s_k), device=q_local.device, dtype=torch.bool)
        if is_causal_local and s_q > 1:
            offset = s_k - s_q
            q_idx = torch.arange(s_q, device=q_local.device).unsqueeze(1) + offset
            k_idx = torch.arange(s_k, device=q_local.device).unsqueeze(0)
            valid_mask = valid_mask & (k_idx <= q_idx).view(1, 1, 1, s_q, s_k)
        if local_padding_mask is not None:
            valid_mask = valid_mask & local_padding_mask.to(device=q_local.device, dtype=torch.bool).view(bsz, 1, 1, 1, s_k)

        has_any_loc = valid_mask.any(dim=-1, keepdim=True)
        scores_loc_masked = scores_loc.masked_fill(~valid_mask, -1e9)
        scores_loc_safe = torch.where(has_any_loc, scores_loc_masked, torch.zeros_like(scores_loc_masked))
        raw_lse_loc = torch.logsumexp(scores_loc_safe, dim=-1, keepdim=True)
        lse_loc = torch.where(has_any_loc, raw_lse_loc, torch.full_like(raw_lse_loc, -1e9))
        probs_loc = torch.where(has_any_loc, F.softmax(scores_loc_safe, dim=-1), torch.zeros_like(scores_loc_safe))
        out_loc = torch.einsum("bkgst,bktd->bkgsd", probs_loc, v_local.float())

        m_max = torch.maximum(run_lse, lse_loc)
        a_pref = torch.exp(run_lse - m_max)
        a_loc = torch.where(has_any_loc, torch.exp(lse_loc - m_max), torch.zeros_like(lse_loc))
        out_fused = (a_pref * run_o + a_loc * out_loc) / (a_pref + a_loc).clamp(min=1e-12)
        return out_fused.reshape(bsz, self.num_q_heads, s_q, self.head_dim).to(dtype=orig_dtype)


@dataclass
class ElasticSegmentedLatentReceipt:
    """Receipt where BOTH thin INT8 directories AND per-segment weight dictionaries scale elastically!"""

    segments: list[LatentIndexWeightCompilationReceipt]
    layer_banks: list[ElasticSegmentedLatentLayerBank]
    directory_bytes: int
    weight_bytes: int
    total_bytes: int
    layer_group_size: int
    segment_rank_k: int
    segment_rank_v: int
    num_segments: int


def _rebuild_elastic_receipt_from_segments(segments: list[LatentIndexWeightCompilationReceipt]) -> ElasticSegmentedLatentReceipt:
    n_layers = len(segments[0].layer_banks)
    ebanks = [
        ElasticSegmentedLatentLayerBank([seg.layer_banks[l_i] for seg in segments]) for l_i in range(n_layers)
    ]
    d_b = sum(s.directory_bytes for s in segments)
    w_b = sum(s.weight_bytes for s in segments)
    return ElasticSegmentedLatentReceipt(
        segments=segments,
        layer_banks=ebanks,
        directory_bytes=d_b,
        weight_bytes=w_b,
        total_bytes=d_b + w_b,
        layer_group_size=segments[0].layer_group_size,
        segment_rank_k=segments[0].rank_k,
        segment_rank_v=segments[0].rank_v,
        num_segments=len(segments),
    )


@torch.no_grad()
def compile_elastic_segmented_latent_cache(
    *,
    layer_keys_post_rope: list[torch.Tensor],
    layer_values: list[torch.Tensor],
    cos_neg_total_len: torch.Tensor,
    sin_neg_total_len: torch.Tensor,
    num_q_heads: int,
    sink_tokens: int = 4,
    segment_tokens: int = 4096,
    layer_group_size: int = 3,
    segment_rank_k: int = 384,
    segment_rank_v: int = 384,
    index_bits: int = 8,
    weight_bits: int = 8,
    use_centering: bool = True,
    use_randomized_svd: bool | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> ElasticSegmentedLatentReceipt:
    """Compile a context of arbitrary length into Elastic Segments (both Directory AND Weight Dictionary grow per segment!)."""
    total_len = int(layer_keys_post_rope[0].shape[1])
    s_toks = min(max(int(sink_tokens), 0), max(total_len - 1, 0))
    seg_sz = max(64, int(segment_tokens))

    # Build boundaries: Segment 0 includes [0 .. min(total_len, s_toks + seg_sz)], subsequent segments take seg_sz each
    spans = []
    cur = s_toks + seg_sz
    if cur >= total_len:
        spans.append((0, total_len, s_toks))
    else:
        spans.append((0, cur, s_toks))
        while cur < total_len:
            nxt = min(total_len, cur + seg_sz)
            # Merge tiny trailing tail (< 64 tokens) into previous segment
            if total_len - nxt < 64:
                nxt = total_len
            spans.append((cur, nxt, 0))
            cur = nxt

    seg_receipts = []
    for t0, t1, sk_cnt in spans:
        seg_rec = compile_block_shared_latent_index_and_weights(
            layer_keys_post_rope=[lk[:, t0:t1, :] for lk in layer_keys_post_rope],
            layer_values=[lv[:, t0:t1, :] for lv in layer_values],
            layer_ref_queries=None,
            cos_neg_total_len=cos_neg_total_len,
            sin_neg_total_len=sin_neg_total_len,
            num_q_heads=num_q_heads,
            sink_tokens=sk_cnt,
            layer_group_size=layer_group_size,
            rank_k=segment_rank_k,
            rank_v=segment_rank_v,
            index_bits=index_bits,
            weight_bits=weight_bits,
            use_centering=use_centering,
            use_query_whitening=False,
            use_randomized_svd=use_randomized_svd,
            compute_dtype=compute_dtype,
            device=device,
        )
        seg_receipts.append(seg_rec)
    return _rebuild_elastic_receipt_from_segments(seg_receipts)


@torch.no_grad()
def append_streaming_segment_elastic_dictionary(
    prev_elastic: ElasticSegmentedLatentReceipt,
    *,
    delta_layer_keys_post_rope: list[torch.Tensor],
    delta_layer_values: list[torch.Tensor],
    cos_neg_delta_len: torch.Tensor,
    sin_neg_delta_len: torch.Tensor,
    cos_neg_new_total_len: torch.Tensor | None = None,
    sin_neg_new_total_len: torch.Tensor | None = None,
    delta_keys_global_positions: bool = False,
    skip_rotate_old: bool = False,
    index_bits: int = 8,
    weight_bits: int = 8,
    use_randomized_svd: bool | None = None,
    compute_dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> ElasticSegmentedLatentReceipt:
    """O(dT) Zero-Re-SVD Streaming Append: rotate old segment dictionaries in <0.5 ms and append a fresh dictionary segment!

    Historical INT8 directory pages and singular subspaces are 100% preserved with ZERO superposition dilution!
    """
    if not skip_rotate_old:
        for seg in prev_elastic.segments:
            for bank in seg.layer_banks:
                bank.rotate_keys_in_place(cos_neg_delta_len, sin_neg_delta_len)

    c_dk = cos_neg_new_total_len if (delta_keys_global_positions and cos_neg_new_total_len is not None) else cos_neg_delta_len
    s_dk = sin_neg_new_total_len if (delta_keys_global_positions and sin_neg_new_total_len is not None) else sin_neg_delta_len
    first_b = prev_elastic.segments[0].layer_banks[0]

    new_seg = compile_block_shared_latent_index_and_weights(
        layer_keys_post_rope=delta_layer_keys_post_rope,
        layer_values=delta_layer_values,
        layer_ref_queries=None,
        cos_neg_total_len=c_dk,
        sin_neg_total_len=s_dk,
        num_q_heads=first_b.num_q_heads,
        sink_tokens=0,
        layer_group_size=prev_elastic.layer_group_size,
        rank_k=prev_elastic.segment_rank_k,
        rank_v=prev_elastic.segment_rank_v,
        index_bits=index_bits,
        weight_bits=weight_bits,
        use_query_whitening=False,
        use_randomized_svd=use_randomized_svd,
        compute_dtype=compute_dtype,
        device=device,
    )
    return _rebuild_elastic_receipt_from_segments([*prev_elastic.segments, new_seg])
