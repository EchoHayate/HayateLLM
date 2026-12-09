# Offline De-Biased Parametric Compression & Blind Self-Audit Residual Recovery Plan

> **For agentic workers:** Execute inline with strict TDD verification and blind anti-leakage checks.

**Goal:** Recover exact tabular/threshold fidelity (Tier 2: `Legal Compliance N=40`) and fine-grained multi-session episodic dates/facts (Tier 3: `LoCoMo N=81`) via offline neutral-shell prior de-biasing plus dual-route blind self-audit recovery (Route A: pure-weight orthogonal error slice; Route B: blind self-audit errata micro-book).

**Architecture:** Offline compilation computes an unconditional output logit drift vector $\Delta b_{\text{prior}} \in \mathbb{R}^V$ on neutral content-free shell prompts (`0.00 ms` extra forward pass online), audits $(\Delta W_1, \beta^*)$ strictly on blind self-study probes generated from the raw source context, and builds both an orthogonal residual slice ($A_{\text{err}} \perp A_1$) and a compact errata micro-index storing only self-audit misses.

**Tech Stack:** Python 3.11/3.12, PyTorch, HuggingFace Transformers (`Qwen3-8B`, `BAAI/bge-large-en-v1.5`), `tinyvllm/lora`.

## Global Constraints

- Zero evaluation-oracle access during compilation (`0%` overlap with `eval40_legal` and `locomo_conv30_81_oracles`).
- Online inference must require zero extra model forward passes for de-biasing.
- Zero hostnames, usernames, IPs, UIDs, GPU UUIDs, or remote paths in any repository file.

---

### Task 1: Core De-Biasing, Orthogonal Projection, & Blind Errata Compiler (`tinyvllm/lora/debiased_residual_compiler.py`)

**Files:**
- Create: `tinyvllm/lora/debiased_residual_compiler.py`
- Modify: `tinyvllm/lora/__init__.py`
- Test: `tools/test_debiased_residual_compiler.py`

- [x] **Step 1:** Write failing unit tests in `tools/test_debiased_residual_compiler.py` covering `compute_orthonormal_row_basis`, `project_rows_orthogonal_to_basis`, `compute_prior_logit_drift`, `apply_logit_debiasing`, and `BlindErrataMicroIndex`.
- [x] **Step 2:** Run unittest to confirm failure before implementation.
- [x] **Step 3:** Implement `tinyvllm/lora/debiased_residual_compiler.py` and export symbols in `tinyvllm/lora/__init__.py`.
- [x] **Step 4:** Verify all unit tests pass locally.

### Task 2: End-to-End Blind Ablation & Systems Study (`experiments/hierarchical_cache_bench/tier23_debiased_exact_memory_study.py`)

**Files:**
- Create: `experiments/hierarchical_cache_bench/tier23_debiased_exact_memory_study.py`

- [ ] **Step 1:** Implement Tier 2 (`Legal Compliance N=40`, 200 fields, + `8` off-domain retention tasks) and Tier 3 (`LoCoMo conv-30`, `K=10` slices, `81` blind QAs) 6-arm comparison with strict programmatic anti-leakage assertions.
- [ ] **Step 2:** Run `py_compile` locally to verify syntax cleanliness.

### Task 3: Live A100 Execution & Verification

**Files:**
- Create: `artifacts/hierarchical_cache_v1/tier23-debiased-exact-memory-recovery-report.json`

- [ ] **Step 1:** Execute Tier 2 and Tier 3 studies on idle NVIDIA A100 80GB GPUs.
- [ ] **Step 2:** Scan all modified/created files for zero sensitive leaks and report full accuracy, memory (`MiB`), compression ratio, and wall-clock latency comparison.
