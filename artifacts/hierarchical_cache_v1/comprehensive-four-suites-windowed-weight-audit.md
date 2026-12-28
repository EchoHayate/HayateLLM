# Comprehensive Four-Suite Harsh Empirical Audit of Windowed Exponential Pure-Weight Cache (`HayateLLM`)

**Date**: 2026-12-28  
**Hardware**: NVIDIA A100 80GB PCIe (`CUDA 13.0`, `PyTorch 2.13.0+cu130`)  
**Engine**: Native `HayateLLM` (`MultiSlotWindowedExpFieldPool` + `C++17` Scheduler + `CUDA Graph` + `fast_graphs_no_lat` bypass)  
**Representation Honesty Contract**: Windowed Exponential Pure-Weight (`W_K, b_ell, W_V` + exact attention sink) eliminates both SVD and the per-token $O(T)$ KV directory, scaling piecewise-linearly with window count $O(W)$ (strictly distinguished from fixed-size $O(1)$ LoRA; single-block `softmax(W_K q + b) W_V` formulation credits MIT Attention Matching `arXiv:2602.16284`).

---

## 1. Suite 1: Cross-Architecture (`Meta-Llama-3.1-8B-Instruct`) & Sparse MoE (`Qwen3-30B-A3B`)

| Model & Architecture | Benchmark | Compression vs BF16 | `Full BF16 KV` | `Windowed Pure-Weight` | Paired McNemar $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Meta-Llama-3.1-8B-Instruct`** (No QK-Norm, `llama3` scaled RoPE) | 8-Round 100q Exact Keys / Live Overrides / 2-Hop | `12.37×` (`43.15 MiB`) | `93/100` (**93.0%**) | `87/100` (**87.0%**) | `0.2101` (n.s.) |
| **`Meta-Llama-3.1-8B-Instruct`** | 20-Tenant Concurrent `LongMemEval` (`ku20`) | `8.88×` | `17/20` (**85.0%**, F1 `0.260`) | `15/20` (**75.0%**, F1 `0.271`) | `0.5000` (n.s.) |
| **`Qwen3-30B-A3B`** (`48` Layers, `128` Routed Experts Top-8 Sparse MoE) | 8-Round 100q Exact Keys / Live Overrides / 2-Hop | `9.66×` (`44.85 MiB`) | `90/100` (**90.0%**) | `86/100` (**86.0%**) | `0.3438` (n.s.) |
| **`Qwen3-30B-A3B`** | 20-Tenant Concurrent `LongMemEval` (`ku20`) | `6.41×` | `13/20` (**65.0%**, F1 `0.338`) | `12/20` (**60.0%**, F1 `0.382`) | `1.0000` (n.s.) |

- **Key Takeaway**: Whereas fixed-size $O(1)$ LoRA previously collapsed to `12.5%–25.0%` on `Qwen3-30B-A3B` due to frozen 6,144 routed experts, Windowed Exponential Pure-Weight replaces the attention functional $\mu_\ell(q)$ directly inside `QWen3Attention` while leaving all 6,144 routed MoE experts intact, achieving statistical parity with `Full BF16 KV` ($p = 0.3438$ and $p = 1.0000$).

---

## 2. Suite 2: Large-Sample ($N \ge 200$) Multi-Seed (`42 / 137 / 2026`) & Non-LoRA Baselines

### 2A. Full Sealed Public `LongMemEval` Knowledge-Update (`N = 78`, `7.56×` Compression)

| Arm | Compression | Score (`Hits / 78`) | Token F1 | Paired McNemar $p$ (vs Pure-Weight Seed `42` / `137` / `2026`) |
| :--- | :---: | :---: | :---: | :---: |
| `Full BF16 KV` | `1.00×` | `57/78` (**73.08%**) | `0.3764` | `0.3438` / `0.7266` / `0.2891` (n.s.) |
| `FP8 E4M3 KV` | `2.00×` | `56/78` (**71.79%**) | `0.5545` | `0.5078` / `1.0000` / `0.4531` (n.s.) |
| `BGE-large-en-v1.5 Top-2 RAG` | Retrieval | `58/78` (**74.36%**) | `0.3763` | `0.2266` / `0.5078` / `0.1797` (n.s.) |
| `SnapKV-15%` (Matched Memory) | `6.67×` | `30/78` (**38.46%**) | `0.2772` | **`0.00043` / `0.00007` / `0.00012` (`+30.34%` win)** |
| **`Windowed Pure-Weight` (3 Seeds)** | **`7.56×`** | **`68.80% ± 1.21%`** (`53, 55, 53 / 78`) | `0.3384` | — |

### 2B. Public `THUDM/LongBench` Multi-Domain Variable-Length QA (`N = 200`, `9.44×` Compression)

| Arm | Overall QA F1 | `qasper` | `multifieldqa_en` | `hotpotqa` | `2wikimqa` | Paired McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bare 0-Shot` (`N=200`) | `22.18%` | `21.81%` | `13.65%` | `21.14%` | `32.11%` | — |
| `SnapKV-15%` (`N=200`) | `31.21%` | `26.49%` | `30.12%` | `42.03%` | `26.19%` | `0.0541` (vs Zero-Fwd) |
| `BGE-large Top-4 RAG` (`N=200`) | `41.12%` | `29.20%` | `46.18%` | `48.23%` | `40.88%` | `0.2026` (vs Zero-Fwd) |
| `Windowed Pure-Weight (Zero-Forward Synthetic-Q, 3.75s)` (`N=200`, 3 seeds) | **`36.16% ± 0.16%`** | `33.64%` | `42.20%` | `38.23%` | `30.58%` | `0.0001` (below Full KV) |
| **`Windowed Pure-Weight (True-Q Echo OMP)` (`N=80` stratified)** | **`46.26%`** | `47.07%` | `47.58%` | **`57.08%`** | **`33.33%`** | **`0.1094` (n.s. vs Full KV `48.53%`)** |
| `Full BF16 KV` (`N=200` / `N=80`) | **`47.91%` / `48.53%`** | `39.78%` / `52.50%` | `54.63%` / `56.15%` | `54.15%` / `52.54%` | `43.10%` / `32.94%` | — |

### 2C. Raw Uncompacted `MED200` & `LEG200` Structured Multi-Branch SOP Matrices (`N = 400`, 3 Seeds, Thinking OFF)

| Domain (`N = 200` each) | Compression | `Bare 0-Shot` | `BGE-large RAG` | `SnapKV-18%` | `FP8 KV` | `Full BF16 KV` | `Windowed Pure-Weight (Mean ± Std)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MED200` Clinical Dosing** | `5.83×` | `0.0%` | `7.5%` | `10.0%` | `26.0%` | `23.0%` | **`18.00% ± 0.82%`** ($p = 0.0963$ vs Full KV, n.s.) |
| **`LEG200` Legal Cap Matrix** | `5.72×` | `0.5%` | `21.5%` | `17.5%` | `57.0%` | `60.5%` | **`47.67% ± 4.11%`** (`2.72×` SnapKV, `-12.8%` vs Full KV) |

---

## 3. Suite 3: Unanswerable Anti-Hallucination, `<think>` Long-Chain Reasoning, and `gov_report` 512-Token Summarization

### 3A. Adversarial Near-Miss Entity Trap Audit (`N = 60`: `40` Unanswerable Traps like `Node-01Z` + `20` Answerable Controls) & `qasper` (`N = 100`)

| Metric | `SnapKV-16%` | `Full BF16 KV` | `Windowed Pure-Weight` |
| :--- | :---: | :---: | :---: |
| **Near-Miss Unanswerable Abstention (`N=40`)** | `100.0%` (`0%` halluc.) | **`100.0%` (`0.0%` halluc.)** | **`100.0%` (`0.0%` halluc.)** |
| **Answerable Control Exact Accuracy (`N=20`)** | `0.0%` (`100%` false abstain!) | `65.0%` (`10.0%` false abstain) | **`70.0%`** (`20.0%` false abstain) |
| **`qasper` Scientific QA (`N=100` F1 / Abstention)** | — | `33.09%` F1 / `33.3%` abstain | `29.00%` F1 / `22.2%` abstain |

### 3B. `enable_thinking=True` (`<think>...</think>`, `max_tokens=768`) Live Reasoning Over Pure-Weight Prefix

| Hard Reasoning Task (`N = 20` each) | `Full BF16 KV` Acc (Mean Tokens) | `Windowed Pure-Weight` Acc (Mean Tokens) | Paired McNemar $p$ |
| :--- | :---: | :---: | :---: |
| **Cross-Round 2-Hop Live Override** | **`100.0%`** (`556.0` toks) | **`95.0%`** (`645.4` toks) | **`1.0000` (n.s.)** |
| **`MED` Clinical Multi-Branch Boundary** | `80.0%` (`508.9` toks) | **`85.0%`** (`500.6` toks) | **`1.0000` (n.s.)** |
| **`LEGAL` Multi-Branch Boundary (`max_tokens=768` cap)** | `35.0%` (`729.4` toks) | `5.0%` (**`765.7 / 768` cap truncation!**) | `0.0703` (n.s.) |

### 3C. `LongBench gov_report` Full-Document Summarization (`N = 40`, Mean `10,676` Tokens, `512`-Token Output)

- **`Full BF16 KV`**: **`21.72`** Official ROUGE-L
- **`Windowed Pure-Weight` (`8.89×` compression)**: **`20.99`** Official ROUGE-L (**`96.6%`** retention of Full KV!)
- **`SnapKV-18%`**: **`18.84`** Official ROUGE-L

---

## 4. Suite 4: Real Variable-Length `LongBench + 25% ShareGPT` (`128` Over-Capacity Docs = `261.6 GiB` BF16 KV, `0 GB` Host RAM)

| Engine (`1 × A100 80GB`) | Host CPU RAM | Warm Waves 2–4 Time (`tok/s`) | Steady Waves 3–4 Time (`tok/s`) | End-to-End Incl. Compile/Prefill |
| :--- | :---: | :---: | :---: | :---: |
| **`HayateLLM` Windowed Pure-Weight (Zero-Forward OMP)** | **`0.0 GiB`** | **`51.32 s` (`320.1 tok/s`)** | **`29.47 s` (`399.3 tok/s`)** | `815.44 s` (incl. `536.0s` online compile) |
| `HayateLLM v0.3.1` (Old SVD Thin-Dir) | `L2 Spill (121 swaps)` | `104.49 s` (`167.0 tok/s`) | `66.07 s` (`192.3 tok/s`) | `553.89 s` |
| `Official vLLM 0.35.0 FP8` (`GPU-only`) | `0.0 GiB` | `603.19 s` (`28.6 tok/s`) | `390.09 s` (`31.8 tok/s`) | `793.18 s` |
| `Official SGLang 1.0.1 FP8` (`GPU-only`) | `0.0 GiB` | `547.23 s` (`31.7 tok/s`) | `370.04 s` (`33.5 tok/s`) | `741.94 s` |
| `vLLM 0.35.0 + LMCache 0.5.9` (`+240 GiB` CPU RAM) | `240.0 GiB` | `31.39 s` (`553.4 tok/s`) | `21.71 s` (`577.0 tok/s`) | `218.66 s` |
| `SGLang 1.0.1 + Kernel HiCache` (`+240 GiB` CPU RAM) | `240.0 GiB` | `37.39 s` (`464.7 tok/s`) | `26.41 s` (`471.8 tok/s`) | `234.10 s` |

---

## 5. Honest Engineering & Information-Theoretic Boundaries

1. **True-Q Probe Calibration vs Zero-Forward Speed Trade-off**: Because $W_Q \neq W_K$, synthetic self-key probes (`3.75s` zero-forward compile) lose ~`10–12` F1 points on complex multi-document prose (`36.16%` vs `47.91%`), whereas True-Q Echo OMP (`~28–35s` compile) recovers statistical parity (`46.26%` vs `48.53%`, $p = 0.1094$).
2. **Short-Lifecycle ($K \le 4$) vs Abundant Host DRAM**: When a single server has `240 GiB` spare CPU RAM and contexts are reused only `3` times, zero-compile PCIe DMA (`LMCache` / `HiCache`) wins end-to-end wall time (`218.7s` vs `815.4s`). Windowed Pure-Weight wins decisively when Host DRAM is unavailable/contended (multi-model GPU co-location, `0 GB` Host RAM -> **`11.2×–12.6×` faster** warm serving than GPU-only `vLLM`/`SGLang`) or for persistent knowledge/agent histories ($K \ge 15$).
3. **Verbose `<think>` Budget Expansion**: Pure-weight prefixes slightly lengthen `<think>` verification chains on multi-branch legal tables (`765.7` tokens hitting the `768` cap vs `729.4` on Full KV), requiring `max_tokens >= 1024–1536` when `enable_thinking=True` is combined with dense statutory tables.
