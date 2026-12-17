from __future__ import annotations

import torch
from torch import nn


class Sampler(nn.Module):
    """Production batched sampler supporting Greedy, Temperature, Top-K, Top-P, Min-P, Repetition Penalty, and Seeds."""

    def __init__(self):
        super().__init__()
        self._gumbel_buf: torch.Tensor | None = None
        self._rank_grid_cache: dict[tuple[torch.device, int], torch.Tensor] = {}

    def _get_rank_grid(self, device: torch.device, k_eff: int) -> torch.Tensor:
        key = (device, int(k_eff))
        grid = self._rank_grid_cache.get(key)
        if grid is None:
            grid = torch.arange(int(k_eff), device=device, dtype=torch.int64).unsqueeze(0)
            self._rank_grid_cache[key] = grid
        return grid

    @torch.no_grad()
    def forward_cudagraph_safe(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        min_ps: torch.Tensor,
        top_ks: torch.Tensor,
        gumbel_buf: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        k_cap: int = 512,
    ) -> torch.Tensor:
        """Static-shape branch-free GPU sampler (Greedy + Temperature + Top-K + Min-P + Top-P) for CUDA Graph capture.

        Supports heterogeneous batches mixing greedy (temperature <= 0) and stochastic requests in a single graph replay
        using device-side Philox RNG state increments (`exponential_`) with zero CPU-GPU synchronization.
        """
        bsz, vocab_size = logits.shape
        k_eff = min(int(k_cap), int(vocab_size))
        greedy_tokens = logits.argmax(dim=-1)

        top_vals, top_idx = torch.topk(logits, k=k_eff, dim=-1, largest=True, sorted=True)
        scores = top_vals.to(torch.float32)

        safe_temps = torch.where(temperatures > 1.0e-6, temperatures, torch.ones_like(temperatures)).unsqueeze(1)
        scores = scores / safe_temps

        rank_grid = self._get_rank_grid(logits.device, k_eff)
        eff_k = torch.where((top_ks > 0) & (top_ks < k_eff), top_ks, torch.full_like(top_ks, k_eff)).unsqueeze(1)
        scores = scores.masked_fill(rank_grid >= eff_k, float("-inf"))

        probs = torch.softmax(scores, dim=-1)

        # Min-P filter (scores/probs are already sorted descending so probs[:, :1] == max_p!)
        probs = probs.masked_fill(probs < (min_ps.unsqueeze(1) * probs[:, :1]), 0.0)

        # Top-P nucleus filter on pre-sorted candidates
        cum_p = torch.cumsum(probs, dim=-1)
        remove = ((cum_p - probs) >= top_ps.unsqueeze(1)) & (rank_grid > 0)
        probs = probs.masked_fill(remove, 0.0)

        gumbel = gumbel_buf[:bsz, :k_eff].exponential_(1.0)
        sampled_pos = (probs / (gumbel + 1.0e-10)).argmax(dim=-1, keepdim=True)
        sampled_tokens = top_idx.gather(1, sampled_pos).squeeze(1)

        torch.where(temperatures <= 1.0e-6, greedy_tokens, sampled_tokens, out=out_tokens)
        return out_tokens

    def _get_gumbel_buf(self, ref: torch.Tensor) -> torch.Tensor:
        buf = self._gumbel_buf
        if buf is None or buf.shape != ref.shape or buf.dtype != ref.dtype or buf.device != ref.device:
            buf = torch.empty_like(ref)
            self._gumbel_buf = buf
        return buf

    @torch.no_grad()
    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        *,
        top_ps: list[float] | None = None,
        top_ks: list[int] | None = None,
        min_ps: list[float] | None = None,
        repetition_penalties: list[float] | None = None,
        token_histories: list[list[int]] | None = None,
        seeds: list[int | None] | None = None,
    ) -> torch.Tensor:
        bsz, vocab_size = logits.shape
        scores = logits.to(torch.float32)

        # 1) Optional per-sequence Repetition Penalty
        if repetition_penalties is not None and token_histories is not None:
            for i in range(bsz):
                pen = float(repetition_penalties[i])
                if pen != 1.0 and pen > 0.0 and token_histories[i]:
                    uniq = torch.tensor(list(set(token_histories[i])), dtype=torch.long, device=scores.device)
                    uniq = uniq[(uniq >= 0) & (uniq < vocab_size)]
                    if uniq.numel() > 0:
                        vals = scores[i, uniq]
                        scores[i, uniq] = torch.where(vals < 0.0, vals * pen, vals / pen)

        greedy_tokens = scores.argmax(dim=-1)
        if bool((temperatures <= 0.0).all()):
            return greedy_tokens

        safe_temps = torch.where(temperatures > 0.0, temperatures, torch.ones_like(temperatures))
        scores = scores / safe_temps.unsqueeze(1)

        # 2) Optional Top-K filtering (O(V) partial topk, no full sort!)
        if top_ks is not None and any(0 < int(k) < vocab_size for k in top_ks):
            for i, k_raw in enumerate(top_ks):
                k = int(k_raw)
                if 0 < k < vocab_size:
                    kth_val = torch.topk(scores[i], k).values[-1]
                    scores[i] = scores[i].masked_fill(scores[i] < kth_val, float("-inf"))

        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)

        # 3) Optional Min-P filtering
        if min_ps is not None and any(float(mp) > 0.0 for mp in min_ps):
            mp_t = torch.tensor([float(m) for m in min_ps], dtype=torch.float32, device=probs.device).unsqueeze(1)
            max_p = probs.amax(dim=-1, keepdim=True)
            probs = probs.masked_fill(probs < (mp_t * max_p), 0.0)

        # 4) Optional Top-P (nucleus) filtering
        if top_ps is not None and any(0.0 < float(tp) < 1.0 for tp in top_ps):
            for i, tp_raw in enumerate(top_ps):
                tp = float(tp_raw)
                if 0.0 < tp < 1.0:
                    sorted_p, sorted_idx = torch.sort(probs[i], descending=True)
                    cum_p = torch.cumsum(sorted_p, dim=-1)
                    remove = (cum_p - sorted_p) >= tp
                    remove[0] = False
                    sorted_p = sorted_p.masked_fill(remove, 0.0)
                    probs[i].zero_()
                    probs[i].scatter_(0, sorted_idx, sorted_p)

        # Normalize if filtered
        if (top_ps is not None and any(0.0 < float(tp) < 1.0 for tp in top_ps)) or (
            min_ps is not None and any(float(mp) > 0.0 for mp in min_ps)
        ):
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        # 5) Sample via Gumbel-Max (or per-row seeded multinomial if seeds provided)
        if seeds is not None and any(s is not None for s in seeds):
            out = greedy_tokens.clone()
            for i in range(bsz):
                if float(temperatures[i].item()) <= 0.0:
                    continue
                if seeds[i] is not None:
                    gen = torch.Generator(device=probs.device)
                    gen.manual_seed(int(seeds[i]))
                    out[i] = torch.multinomial(probs[i], num_samples=1, generator=gen).squeeze(0)
                else:
                    out[i] = torch.multinomial(probs[i], num_samples=1).squeeze(0)
            return out

        gumbel = self._get_gumbel_buf(probs).exponential_(1.0)
        sample_tokens = (probs / (gumbel + 1e-10)).argmax(dim=-1)
        return torch.where(temperatures <= 0.0, greedy_tokens, sample_tokens)
