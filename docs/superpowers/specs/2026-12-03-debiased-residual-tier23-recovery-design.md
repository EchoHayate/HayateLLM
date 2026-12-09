# Offline De-Biased Parametric Compression & Blind Self-Audit Residual Recovery (Tier 2 & Tier 3)

Date: 2026-12-03  
Branch: `feat/hierarchical-parametric-cache`

---

## 1. Problem Statement & Motivation

While HiTeP achieves near-lossless parity with Full-Context KV on multi-step symbolic reasoning (`BIG-Bench Hard`), modular code libraries (`PrivateSDK`), and state-override histories (`LongMemEval`), two specialized regimes still exhibit substantial accuracy degradation when compressed into low-rank weights:

1. **Tier 2 — Multi-Branch Exact Tabular & Threshold Specifications (`Legal Compliance N=40`)**:
   - Full BF16 KV (`496.55 MiB`) achieves `72.5%` (`29/40`) strict 5-field JSON accuracy (`78.0%` field accuracy).
   - Pure `rank=16` LoRA (`32.62 MiB`) drops to `27.5%` (`11/40`), and hand-stubbed 75-token micro-table LoRA (`50.77 MiB`) reaches only `42.5%` (`17/40`) because rule-priority boundary conditions and minority outcomes suffer from both **majority-label compression bias** and **rank-subspace truncation**.
2. **Tier 3 — Long Multi-Month Episodic Details & Dates (`LoCoMo ACL 2024 conv-30`, `11,610` tokens, `N=81` QAs)**:
   - Full BF16 KV (`1,632.61 MiB`) achieves `44.4%` (`36/81`, Token-F1 `0.398`).
   - Light 3-question/window self-study LoRA (`r=40`, `81.56 MiB`) reaches only `17.3%–21.0%` due to sparse atomic-fact coverage during self-study, output prior drift, and high-entropy date blurring.

---

## 2. Core Architectural Design

All calibration and residual construction occur **strictly offline during cache compilation** using **only the raw source document or blind conversation transcript** (zero access to evaluation queries or ground-truth oracles). Online serving incurs zero extra model forward passes.

### 2.1 Dense Blind Self-Study & Teacher Self-Verification
- **Tier 2 (Structured Domain Manuals)**: Generate disjoint synthetic input cases (`0%` signature overlap with held-out `eval40_legal`) and run a two-turn blind teacher pass on `[Manual, case]`: Turn 1 produces step-by-step CoT + candidate JSON; Turn 2 asks the frozen base model with `[Manual, case, candidate_json]` to audit rule-precedence and threshold arithmetic against the manual text before sealing target logits.
- **Tier 3 (Multi-Session Transcripts)**: Extract dense atomic fact/date/event QA pairs (`up to 6 per turn-window`) across all 10 chronological slices and compute full-vocabulary teacher logits conditioned on each dated session segment.

### 2.2 Offline Neutral-Shell Prior De-Biasing (`0.00 ms` Extra Forward Cost)
- Compressing skewed rule outcomes or frequent entity names into $\Delta W_1$ induces an unconditional output logit drift $\Delta b_{\text{prior}} \in \mathbb{R}^V$ even before conditioning on specific query facts.
- During offline compilation, construct $M$ **content-free neutral shell prompts** $\{u_1, \dots, u_M\}$ (query formatting shells with concrete case/entity values masked to `[UNSPECIFIED]`) and measure the exact parameter-induced prior shift:
  $$\Delta b_{\text{prior}} = \frac{1}{M} \sum_{m=1}^{M} \left( z_{W_0 + \Delta W_1}(u_m) - z_{W_0}(u_m) \right) \in \mathbb{R}^V.$$
- Select calibration strength $\beta^* \in \{0.0, 0.20, 0.35, 0.50\}$ solely by maximizing accuracy on the **blind self-audit probe pool**. At inference time, subtract $\beta^* \Delta b_{\text{prior}}$ from output logits in-place (`< 0.005 ms` single-vector broadcast, zero extra forward pass).

### 2.3 Dual-Route Blind Self-Audit Recovery (Evaluated Head-to-Head)
Evaluate the de-biased primary adapter $(\Delta W_1, \beta^*)$ on the **blind self-study probe pool** against the raw-context teacher answers to isolate the unmemorized hard subset $\mathcal{E}_{\text{miss}}$:

1. **Route A — Pure-Weight Orthogonal Error Slice (`0` Extra Prompt Tokens)**:
   - Freeze $\Delta W_1$ (`adapter_a` = $A_1$). Compute the row-orthonormal basis $\hat{Q}_1 = \mathrm{orth}(A_1) \in \mathbb{R}^{r_1 \times d_{\text{in}}}$ for every adapted linear layer.
   - Train a dedicated hard-error residual slice $\Delta W_{\text{err}}$ (`rank` $r_{\text{err}}$) focused on $\mathcal{E}_{\text{miss}}$ (with replay anchoring on mastered probes and background null-space KL $\lambda_{\text{bg}}$), projecting $A_{\text{err}}$ onto $\mathrm{null}(A_1)$ after every optimizer step:
     $$A_{\text{err}} \leftarrow A_{\text{err}} - (A_{\text{err}} \hat{Q}_1^\top) \hat{Q}_1.$$
   - Concatenate $(\Delta W_1, \Delta W_{\text{err}})$ into a single `HayateLLM` slot via `append_adapter_rank_slice`. Prompt length remains identical to pure LoRA.

2. **Route B — Hybrid De-Biased Weights + Blind Errata Micro-Book (`~90%+` Memory Savings)**:
   - Discard the `65%–85%` of self-study probes already mastered by $(\Delta W_1, \beta^*)$ and store **only** compact errata entries derived from $\mathcal{E}_{\text{miss}}$ (plus automatically extracted blind rule-summary clauses for static SOP manuals).
   - At inference time, retrieve at most Top-$k$ (`k=3` on `LoCoMo`, compact blind rule-errata block on `Legal`) ultra-short errata lines alongside $(\Delta W_1, \beta^*)$, preserving `88%–94%` KV memory savings while restoring exact numerical/date fidelity.

---

## 3. Anti-Leakage & Evaluation Contract

- **Zero Oracle Leakage**: `eval40_legal` (`40` cases, `200` fields) and `locomo_conv30_81_oracles` (`81` QAs) are never accessed during probe generation, teacher verification, $\beta^*$ selection, orthogonal slice distillation, or errata construction. Programmatic signature/substring assertions verify strict separation.
- **5-Way Head-to-Head Ablation on NVIDIA A100 (`Qwen3-8B`)**:
  1. `Full BF16 KV` (Lossless ceiling)
  2. `Previous HiTeP Baseline` (`Legal`: `27.5%` pure / `42.5%` old micro-table; `LoCoMo`: `17.3%`)
  3. `Dense Primary LoRA (Pre-Debias)`
  4. `Dense Primary LoRA + Offline Prior De-Biasing` (Isolates bias cancellation)
  5. **Route A**: `De-Biased + Orthogonal Error Slice (100% Pure Weights)`
  6. **Route B**: `De-Biased + Blind Self-Audit Errata Micro-Book (Hybrid)`
- **Metrics**: Strict pass rate / LLM-judge factual accuracy, field accuracy / Token-F1, off-domain general retention (`8` unrelated code/math tasks), total per-tenant state (`MiB`), compression ratio vs. BF16 KV, and end-to-end batch wall-clock latency (`seconds`).
