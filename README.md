# HayateLLM

[![CI](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-PyTorch_%7C_C%2B%2B17_%7C_Triton-059669.svg)](tinyvllm/)

**[English](README.md) | [简体中文](README_ZH.md)**

HayateLLM is a high-throughput LLM inference engine written in **PyTorch, C++17, and Triton** (originally inspired by [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)), built around **Windowed Exponential Pure-Weight Caching (`v0.4`, Zero SVD & Zero Per-Token KV Directory)** alongside **Hierarchical Parametric & Paged Latent-Weight Pools** (`L0–L3`).

Instead of storing multi-gigabyte raw KV caches per long-context user or hauling gigabytes of evicted KV blocks back and forth across PCIe, HayateLLM `v0.4` compiles coarse context windows directly into **per-layer `INT8` exponential associative weight blocks $(W_K, b_\ell, W_V)$** (`~296 MiB` per 32K slot, scaling piecewise-linearly with window count $O(W)$ rather than fixed-size $O(1)$ LoRA; `0` SVD, `0` per-token $O(T)$ directory, `0 GB` Host DRAM during serving; extending single-block [Attention Matching, `arXiv:2602.16284`](https://arxiv.org/abs/2602.16284) with chronological inverse-RoPE window lags, batched Block-OMP, and 4-request cohort BF16 Tensor-Core `tl.dot` + 108-SM Split-K Triton kernels).

---

## Headline Showdown — Full-80GB A100 Saturation vs Latest SOTA `vLLM 0.35.0 (+ LMCache 0.5.9)` & `SGLang 1.0.1 (+ Kernel HiCache)`

All engines are evaluated head-to-head on dedicated **NVIDIA A100-PCIE-80GB** GPUs (`CUDA 13.0/13.2`), pitted against the **strongest official December 2026 SOTA releases** (`vLLM 0.35.0` V1 Async + `FlashInfer 0.7.6.post1` + Piecewise/Full CUDA Graphs, `LMCache 0.5.9` Zero-Copy CUDA-IPC MP Server, and `SGLang 1.0.1` with 58-shape Piecewise Prefill CUDA Graphs + `FlashInfer 0.7.7` + zero-copy GPU `hicache_io_backend="kernel"`), with **320–420 GB Host DRAM 100% pre-warmed** before timing and dedicated NUMA-local PCIe 4.0 x16 bandwidth.
Receipts & scripts: [v0.4.2 FP8 L1 + 3-Tier NVMe + Incremental Window + DeepSeek MLA JSON](artifacts/hierarchical_cache_v1/fast28-fp8-l1-three-tier-nvme-incremental-and-mla-report.json) · [v0.4 Pure-Weight SOTA Showdown JSON](artifacts/hierarchical_cache_v1/hayate-windowed-pure-weight-sota-showdown.json) · [v0.4 Comprehensive 4-Suite Harsh Audit JSON](artifacts/hierarchical_cache_v1/comprehensive-four-suites-windowed-weight-audit.json) · [v0.4 Unified Compiler & 1K Bypass JSON](artifacts/hierarchical_cache_v1/hayate-engine-unified-compiler-and-1k-verify.json) · [Dec-2026 SOTA Showdown JSON](artifacts/hierarchical_cache_v1/sota_vllm035_sglang101_showdown.json) · [Real-World Mooncake + LongBench + ShareGPT JSON](artifacts/hierarchical_cache_v1/real_world_mooncake_and_longbench_sota_showdown.json)

### 0. New in `v0.4` — Windowed Exponential Pure-Weight Engine (`Zero SVD` · `Zero Token Directory` · `BF16 Tensor-Core + 108-SM Split-K`)

| Workload on `1× A100 80GB` (`0 GB` Host DRAM for `HayateLLM`) | **`HayateLLM v0.4` (Windowed Pure-Weight)** | `HayateLLM v0.3.1` (Thin-Dir SVD) | `vLLM 0.35.0 FP8` (`GPU-only` / `+320–420G LMCache 0.5.9`) | `SGLang 1.0.1 FP8` (`GPU-only` / `+320G Kernel HiCache`) |
| :--- | :---: | :---: | :---: | :---: |
| **`16 × 32K` Resident Tenants** (`B=128`, Interleaved / Grouped) | **`2,743.4 / 2,747.0 tok/s`** | `479.3 / 563.3 tok/s` | `558.3 / 570.2 tok/s` *(GPU)* | `518.1 / 533.4 tok/s` *(GPU)* |
| **`48 × 32K` Resident Tenants** (`B=128`, Interleaved / Grouped) | **`2,344.8 / 2,217.0 tok/s`** | `444.2 / 535.6 tok/s` | `31.8` *(GPU)* / `360.8` *(LMCache)* | `31.7` *(GPU)* / `296.0` *(HiCache)* |
| **`128 × 32K` Distinct Tenants (`4.10M` toks)** | **`1,470.0 tok/s` (`11.15s`)** | `304.8 tok/s` (`53.75s`) | `26.6` *(GPU)* / `359.7` *(420G LMCache)* | `26.5` *(GPU)* / `294.8` *(320G HiCache)* |
| **Same-Card `3× 8B` Model Co-Location (`48 × 32K` Tenants)** | **`1,126.1 tok/s` (`10.91s`)** | `405.2 tok/s` (`30.33s`) | `23.7` *(GPU)* / `124.0` *(240G LMCache)* | `24.3` *(GPU)* / `107.4` *(192G HiCache)* |
| **`32K` Single-User `B=1` Decode `TPOT` / `B=32` Throughput** | **`13.67 ms/tok` (`70.7 tok/s`) · `1,217.4 tok/s`** | `17.14 ms/tok` · `388.6 tok/s` | `13.42 ms/tok` · `387.3 tok/s` | `13.89 ms/tok` · `346.0 tok/s` |
| **Short `1K` Prompts (`128` Tenants, `no_lat` CUDA Graph Bypass)** | **`1,473.1 tok/s`** (`0` weight-pool launches) | `1,490.9 tok/s` | `1,698.5 tok/s` | `1,636.9 tok/s` |

- **Harsh 4-Suite Empirical Accuracy & Trade-Off Audit ([full report](artifacts/hierarchical_cache_v1/comprehensive-four-suites-windowed-weight-audit.md))**:
  - **Cross-Architecture & Sparse MoE (`Suite 1`)**: Resolves the fixed-$O(1)$-LoRA Sparse-MoE collapse (`12.5%–25.0%`) by leaving all 6,144 routed experts untouched — inside native `HayateLLM`, **`Qwen3-30B-A3B` (128-expert Sparse MoE)** reaches **`86.0%`** vs `Full BF16 KV` `90.0%` on 8-round exact keys/overrides/2-hop ($p = 0.3438$) and **`60.0%` (`F1=0.382`)** vs `Full KV` `65.0%` (`F1=0.338`) on 20-tenant concurrent `LongMemEval` ($p = 1.0000$); **`Meta-Llama-3.1-8B-Instruct`** (no QK-Norm, `llama3` scaled RoPE) hits **`87.0%`** vs `Full KV` `93.0%` ($p = 0.2101$) and **`75.0%`** vs `85.0%` on `LongMemEval` ($p = 0.5000$).
  - **3-Seed (`42 / 137 / 2026`) Large-Sample Significance (`Suite 2`)**: On full sealed **`LongMemEval` (`N=78`, `7.56×` compression)**, 3-seed mean reaches **`68.80% ± 1.21%`** (`53, 55, 53 / 78`), statistically indistinguishable from `Full BF16 KV` (`73.08%`, $p = 0.34–0.73$) and `FP8 KV` (`71.79%`, $p = 0.45–1.00$) while beating matched-memory `SnapKV-15%` (`38.46%`) by **`+30.34` points ($p < 0.0005$)**. On **`THUDM/LongBench` (`9.44×` compression)**, True-Q Echo OMP reaches **`46.26%`** vs `Full KV` `48.53%` ($p = 0.1094$, `hotpotqa` `57.08%` vs `52.54%`).
  - **Anti-Hallucination, `<think>` Reasoning, & 512-tok Summarization (`Suite 3`)**: **`100.0%` abstention (`0.0%` hallucination)** on 40 near-miss entity traps (`Node-01Z`) with **`70.0%`** answerable control accuracy (vs `SnapKV-16%` `0.0%` due to `100%` false abstention); `enable_thinking=True` (`max_tokens=768`) lifts `MED` clinical multi-branch accuracy to **`85.0%`** vs `Full KV` `80.0%` ($p = 1.0000$) and cross-round 2-hop overrides to **`95.0%`** vs `100.0%` ($p = 1.0000$); `gov_report` 512-token full summarization retains **`96.6%` ROUGE-L** (`20.99` vs `21.72` Full KV, beating `SnapKV-18%` `18.84`).
  - **Honest Boundary Disclosure (`True-Q` vs `Zero-Forward Synthetic-Q` & Short Lifecycles)**: Because $W_Q \neq W_K$, fast zero-forward synthetic-key compilation (`3.75s/doc`) drops `LongBench N=200` QA F1 to `36.16% ± 0.16%` (still above `SnapKV-15%` `31.21%`, but `-11.75` points below True-Q Echo OMP `46.26%`), whereas True-Q Echo OMP costs `~28–35s` per prefix (`~15.6s` with single-pass Turbo Echo, and **`3.53s`/window** with `v0.4.2` rolling `O(1)` `IncrementalWindowedAgentSession`: **`6.87×`** lower turn latency than monolithic re-compile and **`95/100 = 95.0%`** vs `Full KV` `94.0%`, $p = 1.0000$). Thus `v0.4` pure weights are ideal for **persistent multi-turn agents, shared domain manuals ($K \ge 10$), and zero-Host-DRAM / multi-model GPU servers** (`320.1–399.3 tok/s` warm on 128 over-capacity `LongBench` docs vs `28.6–33.5 tok/s` GPU-only `vLLM`/`SGLang`), not short-lived $K \le 4$ sessions on machines with `240+ GiB` idle Host DRAM.
  - **New in `v0.4.2` — Native `FP8 (E4M3)` `L1` Hot KV, Byte-Bounded `HBM–DRAM–NVMe` 3-Tier Prefetch, & Empirical `DeepSeek MLA` Audit ([JSON receipt](artifacts/hierarchical_cache_v1/fast28-fp8-l1-three-tier-nvme-incremental-and-mla-report.json))**:
    1. **Native 1-Byte `FP8` `L1` Paged KV (`--kv-cache-dtype fp8`)**: Doubles visible `L1` HBM capacity **`1.99×` (`605.2K` vs `303.6K` tokens)** on all 78 `LongMemEval` sessions (`480.2K` active tokens), cutting Wave-2 reuse latency **`6.48×` (`8.22s` vs `53.32s`, `1.74×` total speedup)** and `16K B=1 TPOT` to **`15.93 ms` (`1.31×` faster)** with statistical accuracy parity (`70.51%` vs `74.36%`, McNemar $p = 0.375$);
    2. **Byte-Bounded Compressed 3-Tier `L0–L2–L3` Async NVMe Pool (`--max-l2-gb 1.5 --l3-cache-dir ...`)**: Under a strict `1.5 GiB` Host DRAM cap across `36 × 8.25K` tenants (`22.1 GiB` raw `FP8` KV) on physical NVMe SSD, compressed thin-directories hold **`9` vs `2` tenants in DRAM (`4.5×`)**, cut NVMe disk footprint **`3.65×` (`5.74` vs `20.92 GiB`)**, and run **`1.75×` faster warm than raw `FP8` DRAM+NVMe offload** (`28.05s` vs `49.18s`, **`2.48×`** vs GPU recompute) with **`36/36 (100%)`** exact key recall (breaking even including cold SVD archival at Wave `K = 5`);
    3. **Real `DeepSeek-V2-Lite-Chat` (`MLA`, `kv_lora_rank=512`) Headroom**: Post-hoc `INT8` (`1.79×`, `0.0057 bits/tok` KL, `96.88%` top-1 identity) and `SVD+INT8 r=256` (`2.46×`, `0.0432 bits/tok` KL) remain near-lossless, while `r=128` (`3.85×`) spikes KL `8.2×` (`0.3557 bits/tok`), confirming a **`1.8×–2.5×` post-hoc ceiling** on pre-compressed `MLA`.

### 1. Single-Model Full-80GB Saturation: Up to **128 Resident 32K Tenants (4.10M Tokens)** on 1× A100 (`Qwen3-8B`, `B=128`, `16,384` Output Tokens)

| Engine (`CUDA 13` · Full-80GB Card Saturated) | GPU HBM (`nvidia-smi`) | Host DRAM Used | Max HBM-Resident 32K Tenants | 16 Tenants Interleaved / Grouped (`tok/s`) | 48 Tenants Interleaved / Grouped (`tok/s`) | 128 Distinct 32K Tenants (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM v0.3.1` (C++17 Chunked + 108-SM Split-K)** | **80,428 MiB** | **`0 GB`** | **128 (4.10M toks)** | 479.3 / 563.3 | **444.2** / **535.6** | **304.8** (`53.75s`) |
| `Official vLLM 0.35.0 (FP8) + LMCache 0.5.9` *(zero-copy IPC, pre-warmed)* | 74,424 MiB | `320 / 420 GiB` | ~23 in HBM (+RAM) | — | 360.8 / 428.3 | 58.3 *(320GiB)* / **359.7** *(420GiB, `45.55s`)* |
| `Official vLLM 0.35.0 (FP8) + Native V1 Offload` *(pre-warmed)* | 74,072 MiB | `320 GiB` | ~23 in HBM (+RAM) | — | 306.7 / 414.5 | **304.8** (`53.75s`) |
| `Official SGLang 1.0.1 (FP8) + Kernel HiCache` *(pre-warmed)* | 74,669 MiB | `320 GB` | ~22 in HBM (+RAM) | — | 296.0 / 431.1 | 294.8 (`55.57s`) |
| `Official vLLM 0.35.0 (FP8, GPU-only)` | 73,434 MiB | `0 GB` | ~23 (0.76M toks) | **558.3** / **570.2** | 31.8 / 70.0 | 26.6 (`615.58s`) |
| `Official SGLang 1.0.1 (FP8, GPU-only)` | 76,195 MiB | `0 GB` | ~22 (0.72M toks) | 518.1 / 533.4 | 31.7 / 85.3 | 26.5 (`618.88s`) |
| `Official SGLang 1.0.1 / vLLM 0.35.0 (BF16, GPU-only)` | 76,085 / 79,977 MiB | `0 GB` | ~11 (0.37M toks) | 37.1 / 160.6 · 27.5 / 142.4 | 29.1 / 61.4 · 26.3 / 66.3 | 29.0 / 27.4 |

> **Takeaway**: When `16 × 32K` tenants fit entirely in GPU HBM without eviction, native `FP8` kernels in `vLLM 0.35.0` (`558.3 / 570.2 tok/s`) lead by `1.01×–1.16×` (hence `HayateLLM`'s lazy `L1` policy keeps non-evicted hot prefixes in native `L1` KV). Once active tenants exceed GPU KV capacity (`48–128` tenants), GPU-only `vLLM 0.35.0` and `SGLang 1.0.1` collapse by `18×`, giving **`HayateLLM v0.3.1` an `11.5×–14.0×` speedup**. Even when competitors are given **`320 GiB` of pre-warmed pinned Host DRAM + uncontended PCIe 4.0 x16**, `HayateLLM` (`0 GB` Host RAM, `0` PCIe bytes) beats **all three SOTA offload engines** on 48-tenant interleaved **and** grouped traffic (**`1.23×–1.50×` faster** than `LMCache 0.5.9`, `vLLM 0.35.0 Native Offload`, and `SGLang 1.0.1 Kernel HiCache`), matches `320 GiB` `vLLM` / `SGLang` offload at 128 tenants (`304.8` vs `304.8` / `294.8 tok/s`), and saves **100% of `320–420 GiB` Host DRAM per GPU** (`2.5–3.3 TB` per 8-GPU node; only `LMCache 0.5.9` provisioned with `420 GiB` Host DRAM edges ahead by `1.18×` on a single-model 128-tenant sweep).

### 2. Same-Card **3-Model Co-Location** on **ONE Physical 80GB A100** (`2× Qwen3-8B + 1× Llama-3.1-8B`, 48 Active 32K Tenants, 96 Simultaneous Requests)

Co-locating 3 independent 8B models consumes `~45.8 GiB` for weights alone, leaving `< 30 GiB` HBM across all 3 engines and forcing all 3 processes to contend for **one shared PCIe 4.0 x16 root complex (`~22 GB/s`)** if offloading to Host RAM:

| Same-Card 3-Model Co-Location (`1× A100 80GB`) | Peak Card HBM | Host DRAM Used | Per-Instance Wall Time (`Qwen-A / Qwen-B / Llama-C`) | Simultaneous Card Time | Aggregate Card Throughput | `HayateLLM` Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM v0.3.1` (48/48 32K Tenants Resident in HBM)** | **76,048 MiB** | **`0 GB`** | **30.18s / 30.23s / 28.93s** | **30.33s** | **405.2 tok/s** | — |
| `Official vLLM 0.35.0 FP8 + LMCache 0.5.9` *(pre-warmed)* | 71,517 MiB | `240 GiB` | 99.08s / 99.05s / 76.93s | 99.12s | 124.0 tok/s | **3.27× faster** |
| `Official vLLM 0.35.0 FP8 + Native V1 Offload` *(pre-warmed)* | 72,102 MiB | `192 GiB` | 104.76s / 105.27s / 104.48s | 112.31s | 109.4 tok/s | **3.70× faster** |
| `Official SGLang 1.0.1 FP8 + Kernel HiCache` *(pre-warmed)* | 72,668 MiB | `192 GB` | 114.15s / 114.10s / 113.32s | 114.44s | 107.4 tok/s | **3.77× faster** |
| `Official SGLang 1.0.1 FP8` *(GPU-only)* | 72,106 MiB | `0 GB` | 505.23s / 505.23s / 487.91s | 505.33s | 24.3 tok/s | **16.67× faster** |
| `Official vLLM 0.35.0 FP8` *(GPU-only)* | 71,716 MiB | `0 GB` | 517.37s / 517.39s / 492.66s | 517.49s | 23.7 tok/s | **17.10× faster** |

> **Hardware Roofline Verification**: Notice how all three SOTA Host-DRAM offload stacks (`LMCache 0.5.9`, `vLLM 0.35.0 OffloadingConnector`, `SGLang 1.0.1 Kernel HiCache`) converge tightly onto the **exact physical PCIe 4.0 x16 bandwidth wall (`107.4–124.0 tok/s`, `99–114s` to haul `96 × 2.25 GiB` across a single `~22 GB/s` bus)** regardless of software implementation, whereas `HayateLLM` keeps all 48 long-context tenants inside `1,555–2,039 GB/s` A100 HBM (`405.2 tok/s`).

### 3. Real-World Open-Source Variable-Length Traces & Corpora (`Mooncake FAST'25` + `THUDM/LongBench` + `ShareGPT`, Natural `<eos>`)

To eliminate fixed-length (`32K` / `ignore_eos=True`) benchmark bias, we replay **five genuine open-source variable-length workloads** (`98` to `32,128` input tokens, `ignore_eos=False` natural `<eos>` on `LongBench` + `ShareGPT`, and official `LongBench` QA F1):
- **Suite 1 (`Mooncake FAST'25` untouched `toolagent_trace`)**: First 512 contiguous online agent requests (`892–29,265` toks, median `6,453`, `30.1% < 4K`).
- **Suite 2 (`Mooncake FAST'25` `conversation_trace` + `25% ShareGPT`)**: 512 timestamp-ordered multi-turn & cold requests interleaved with `<2.2K` human chats (`98–32,128` toks, median `12,287`).
- **Suite 3 (Under-HBM-Capacity `LongBench` 64 Variable-Length Docs + `ShareGPT`)**: `64` real QA articles (`7,595–17,785` toks, `657.6K` unique toks = `~44 GiB` FP8 KV < `58 GiB` HBM), 4 waves (`340` reqs), natural `<eos>` + official QA F1.
- **Suite 4 (Over-80GB-Capacity `LongBench` 128 Variable-Length Docs + `ShareGPT`)**: `128` real QA articles across `hotpotqa`/`musique`/`2wikimqa`/`multifieldqa_en`/`qasper` (`10,561–21,897` toks, **`1.91M` unique toks = `130.8 GiB` FP8 KV > `2.25×` 80GB HBM**), 4 waves (`640` reqs, `~24`-tok short QA answers), **100% cold start + live online SVD included**.
- **Suite 5 (Same-GPU `3× 8B` Co-Location on Real Variable-Length `LongBench` + `ShareGPT`)**: `2× Qwen3-8B + 1× Meta-Llama-3.1-8B-Instruct` on `1× 80GB A100` serving **`72` real `LongBench` documents (`10,970–21,309` toks, `1.02M` real toks)** + `ShareGPT` short chats (`168` simultaneous requests, `max_tokens=128`, natural `<eos>`, real-KV zero-forward SVD).

| Engine (`CUDA 13` · Variable-Length Real Corpora) | Extra Host RAM | Suite 1 `Mooncake` ToolAgent (`512` reqs) | Suite 2 `Mooncake` + `ShareGPT` (`512` reqs) | Suite 3 `LongBench` 64 Docs (`<58G` Fit · QA F1) | Suite 4 `LongBench` 128 Docs (`130.8G` KV > HBM)<br>Total (incl. Cold/SVD) · Warm W2–4 · Steady F1 | Suite 5 `3× 8B` Co-Loc Real `LongBench` (`72` Docs)<br>Card Wall Time (`Aggregate tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM v0.3.1` (`2-Hit` Scan-Resistant)** | **`0 GB`** | `353.6s` (`94.0 tok/s`)<br>*(**`2.08×`** vs 1-Hit)* | `858.3s` (`57.1 tok/s`) | `318.4s` · F1 `47.3 / 43.3` | `722.0s` · Steady W3–4 `67.4s` (`189.1 tok/s`) · F1 **`44.78`** | **`60.09s` (`357.8 tok/s`)** |
| **`HayateLLM v0.3.1` (`1-Hit` Eager Archive)** | **`0 GB`** | `736.7s` (`45.1 tok/s`) | `1,105.4s` (`44.3 tok/s`) | `257.1s` · Warm `48.3s` · F1 `48.5 / 43.0` | **`553.9s`** *(incl. 241.9s SVD)* · Warm **`104.5s`** (`66.1s` W3–4) · F1 **`44.78`** | *(Identical `60.09s` resident L0)* |
| `vLLM 0.35.0 FP8 + LMCache 0.5.9` *(IPC)* | `240 GiB` | `256.9s` (`129.4`) | `267.7s` (`183.0`) | `71.8s` · Warm `11.9s` · F1 `49.2 / 44.1` | **`218.7s`** · Warm **`31.4s`** (`553.4 tok/s`) · F1 `49.23` | `68.32s` (`314.8 tok/s`, Ours **`1.14×`**) |
| `vLLM 0.35.0 FP8 + Native V1 Offload` | `192–240 GiB` | **`254.4s` (`130.7`)** | **`265.1s` (`184.8`)** | **`71.4s`** · Warm **`11.7s`** · F1 `49.0 / 44.4` | `224.8s` · Warm `38.6s` (`445.6 tok/s`) · F1 `49.23` | `72.52s` (`296.5 tok/s`, Ours **`1.21×`**) |
| `SGLang 1.0.1 FP8 + Kernel HiCache` | `192–240 GB` | `272.5s` (`122.0`) | `282.3s` (`173.5`) | `74.7s` · Warm `13.0s` · F1 `48.7 / 43.8` | `234.1s` · Warm `37.4s` (`464.7 tok/s`) · F1 `45.96` | `79.97s` (`268.9 tok/s`, Ours **`1.33×`**) |
| `vLLM 0.35.0 FP8` *(GPU-only)* | `0 GB` | `268.4s` (`123.9`) | `271.7s` (`180.3`) | `72.1s` · Warm **`11.7s`** · F1 `49.2 / 44.4` | `793.2s` · Warm `603.2s` (`28.6 tok/s`) · F1 `49.23` | `266.76s` (`80.6 tok/s`, Ours **`4.44×`**) |
| `SGLang 1.0.1 FP8` *(GPU-only)* | `0 GB` | `279.0s` (`119.2`) | `281.2s` (`174.2`) | `72.5s` · Warm `11.9s` · F1 `48.7 / 43.8` | `741.9s` · Warm `547.2s` (`31.7 tok/s`) · F1 `47.35` | `292.21s` (`73.6 tok/s`, Ours **`4.86×`**) |

> **Honest Real-Trace Regime Map**:
> 1. **When active working set fits inside `58 GiB` FP8 HBM (Suites 1–3)**: Adjacent turns in `Mooncake` traces have short temporal reuse distance, and 64 `LongBench` docs (`44 GiB` FP8 KV) fit in HBM without eviction — native `FP8` prefix caching wins (`1.28×–3.24×`), while our **C++17 2-Hit Scan-Resistant Ghost Filter** cuts wasted `K=1` SVD compilation on `Mooncake` by **`15.6×` (`401.7s → 25.8s`, `2.08×` faster)**.
> 2. **When real variable-length corpora exceed 80GB HBM (`Suite 4`, `130.8 GiB` FP8 KV, `0 GB` Host RAM)**: Even starting **100% cold and charging `241.9s` of live online SVD compilation**, `HayateLLM` (`553.9s` total, **`104.5s` warm / `66.1s` steady**) beats pure-GPU `vLLM 0.35.0` & `SGLang 1.0.1` by **`1.34×–1.43×` end-to-end** and **`5.24×–5.90×` on warm multi-turn reuse**; if a single model monopolizes `240 GiB` Host RAM for short `~24`-token answers (`K=4`), `LMCache 0.5.9` / `HiCache` DMA leads (`31.4–38.6s` warm).
> 3. **When 3 models co-locate on one 80GB GPU serving real variable-length `LongBench` + `ShareGPT` (`Suite 5`, `72` real docs, natural `<eos>`)**: `HayateLLM` (`0 GB` Host RAM, **`357.8 tok/s`**) outperforms **`LMCache 0.5.9` (`+240 GiB`), `vLLM Native Offload` (`+192 GiB`), and `SGLang Kernel HiCache` (`+192 GB`) by `1.14×–1.33×`** and pure-GPU baselines by **`4.44×–4.86×`**.

---

## When NOT to Use Latent-Weight Caching (Adversarial & Negative Benchmarks)

We explicitly benchmark regimes designed to **penalize** `HayateLLM` against `vLLM 0.35.0 (+ LMCache 0.5.9)` and `SGLang 1.0.1 (+ Kernel HiCache)` ([SOTA showdown report](artifacts/hierarchical_cache_v1/sota_vllm035_sglang101_showdown.json) · [adversarial report](artifacts/hierarchical_cache_v1/adversarial-hicache-coldstart-short1k-and-entropy-report.json)):

1. **Pure One-Shot Cold Queries (`K = 1`, Zero Reuse) — Do NOT Eagerly Compile**:
   - Starting **100% cold** across `32` unseen `32K` tenants and charging **100% of zero-forward SVD archival (`91.29s` = `2.85s` per 32K tenant)** to foreground wall time:
   - At **`K = 1`** (ask once and discard), eager compilation **loses by `1.50×–1.69×`** vs `vLLM 0.35.0 FP8` (`235.74s` vs `156.88s` GPU-only / `139.17s` w/ `LMCache 0.5.9`). Keeping un-evicted `K = 1` prompts in lazy `L1` KV takes **`144.45s`** (faster than GPU-only `vLLM 0.35.0`'s `156.88s`!).
   - **Exact Cold-Start Break-Even Curve** (cumulative wall seconds including 100% compile tax across 32 × 32K tenants):
     - **`K = 1`**: `vLLM 0.35 + LMCache 0.5.9` **`139.2s`** · `SGLang 1.0.1 Kernel HiCache` `142.1s` · `vLLM 0.35 GPU` `156.9s` < `HayateLLM (incl. compile)` `235.7s` *(loss if eagerly compiled; `144.5s` lazy L1)*
     - **`K = 2` (1st follow-up)**: **`HayateLLM` (`266.2s`, incl. 100% compile) overtakes GPU-only `vLLM 0.35.0 FP8` (`301.9s`, `1.13×` faster)**! (`LMCache 0.5.9` `151.3s`, `SGLang 1.0.1 HiCache` `155.0s`)
     - **`K = 4`**: `HayateLLM` **`300.5s`** vs `vLLM 0.35.0 FP8` **`627.9s` (`2.09×` faster)** (`SGLang 1.0.1 HiCache` `184.0s`, `LMCache 0.5.9` `205.1s`)
     - **`K = 8`**: `HayateLLM` **`369.2s`** vs `vLLM 0.35.0 FP8` **`1,222.4s` (`3.31×` faster)** (`SGLang 1.0.1 HiCache` `242.0s`, `LMCache 0.5.9` `253.0s`)
   - *Rule of thumb*: If a single model has `160–420 GB` of dedicated uncontended Host RAM and short session lifetimes (`K <= 8`), raw PCIe DMA (`Kernel HiCache` / `LMCache 0.5.9`) avoids the `2.85s` SVD archival cost. `HayateLLM` is built for **persistent multi-turn contexts (`K >= 2` without Host DRAM bloat), high-density cloud GPUs, and multi-model co-location**.
2. **Short Contexts (`<= 2K–4K` Tokens) — Stay in Native `L1` Paged KV**:
   - On `128` tenants × `1,024`-token short prompts (`256` interleaved requests; all `131K` tokens fit trivially in HBM), `vLLM 0.35.0 FP8` / `SGLang 1.0.1 FP8` lead by `~10%–14%` over `HayateLLM` Native BF16 `L1` KV (`1,698.5` / `1,636.9` vs `1,490.9 tok/s` at 64-token output; `4,435.4` / `4,262.9` vs `3,889.5 tok/s` at 128-token output), whereas forcing `rank=384` latent projection onto `1K` tokens drops throughput by `1.80×–2.20×`. Hence HayateLLM enforces `min_archive_tokens >= 4096`.
3. **Quantitative Information-Loss & `FP8-Equivalent` Lossless Parity Frontier** ([information-loss report](artifacts/hierarchical_cache_v1/quantitative-information-loss-and-fp8-parity-report.json) · [3-stage gatekeeper report](artifacts/hierarchical_cache_v1/three-stage-compressibility-gatekeeper-report.json)):
   - Over-compressing zero-redundancy random strings into a single unsegmented dictionary drops information (`23.3K` 40-drug clinical manual unsegmented `18×` drops to `11/40`; `16K` 240-row random 12-char cryptographic keys at `r=192` `33.5×` drops to `23/48`, though rescuing top `3%` extreme residual spikes `L+S` lifts `r=192` to `40/48 = 83.3%`).
   - Using our **3-Stage Automatic Compressibility Gatekeeper** ([`compressibility_gatekeeper.py`](tinyvllm/lora/compressibility_gatekeeper.py): Stage 1 prefill self-information entropy $-\log_2 P(x_t|x_{<t})$ -> Stage 2 SVD singular-value energy auto-segmentation -> Stage 3 micro-probe KL circuit breaker with `L1` fallback), `HayateLLM` spans a transparent **3-Gear Rate-Distortion Curve** up to **`FP8-Equivalent` Operational Lossless Parity at half the VRAM of `FP8 KV`**:

| Compression Tier (`Qwen3-8B` on A100) | Compression Ratio (VRAM Saved) | Random 12-Char Keys (`16K`, `N=48`)<br>KL Loss · Token Identity · Exact Acc | Clinical Dosing Manual (`23.3K`, `N=40`)<br>KL Loss · Seq Match · Exact Acc |
| :--- | :---: | :---: | :---: |
| **`Full BF16 KV` (Uncompressed Oracle)** | `1.00×` (`0%`) | `0.000 bits/tok` · `100.0%` · **`47/48 (97.9%)`** | `0.000 bits/tok` · `40/40` · **`35/40 (87.5%)`** |
| **`Official FP8 E4M3 KV` (Industry Ref)** | `2.00×` (`-50.0%`) | `0.037 bits/tok` · `98.09%` · **`47/48 (97.9%)`** | `0.038 bits/tok` · `39/40` · **`34/40 (85.0%)`** |
| **`HayateLLM` Lossless-Grade (`G=2, seg=2048, r=512`)** | **`3.98×` (`-74.9%`)** | **`0.040 bits/tok` · `98.09%` · `47/48 (97.9%)`** | **`0.110 bits/tok` · `39/40` · `36/40 (90.0%)`** |
| **`HayateLLM` Balanced Elastic (`G=4, seg=2048, r=384`)** | **`7.05×` (`-85.8%`)** | `0.200 bits/tok` · `92.16%` · `44–46/48` | `0.514 bits/tok` · `36/40` · **`34/40 (85.0%)`** |
| **`HayateLLM` Max-Density (`G=4, single, r=384`)** | **`16.9–18.0×` (`-94.4%`)** | `0.466 bits/tok` · `93.86%` · `43/48 (89.6%)` | *Auto-split by Stage-2 SVD Gate (`90.1% < 92%`)* |

4. **`TTFT` / `TPOT` Latency Crossover: Single-User (`B = 1`) vs Multi-Tenant Concurrency (`B = 32+`)** ([Dec-2026 SOTA latency receipt](artifacts/hierarchical_cache_v1/sota_vllm035_sglang101_showdown.json) · [auto-gearbox report](artifacts/hierarchical_cache_v1/auto-gearbox-and-3way-latency-ttft-tpot-report.json)):
   - When a **single user (`B = 1`)** monopolizes an 80GB A100 and the 32K KV cache is 100% hot in HBM, raw HBM bandwidth (`2,039 GB/s`) is underutilized; our 108-SM Split-K decode kernel achieves **`17.14 ms/tok` `TPOT`** (`54.6 tok/s`, or `94–135 tok/s` with zero-memory N-gram speculation), within **`3.7 ms/tok`** of `vLLM 0.35.0` (`13.42 ms`) / `SGLang 1.0.1` (`13.89 ms`).
   - Once concurrency reaches **`B = 32+`** or active tenants exceed `23`, `HayateLLM` eliminates both GPU recomputation stalls (`65.8–66.6s` batch `TTFT`) and `3.2–3.4s` PCIe `H2D` stalls (`72 GiB` per `B = 32` wave):

| `32K` Latency & Throughput Regime (`Qwen3-8B` · `CUDA 13` · 1× A100 80GB) | Engine | `TTFT` (Lower = Better) | `TPOT` (Lower = Better) | Throughput (`tok/s`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`B = 1` Single User (Hot HBM Hit)** | `SGLang 1.0.1` / `vLLM 0.35.0 FP8`<br>**`HayateLLM v0.3.1` (108-SM Split-K)** | **29.6 / 30.7 ms**<br>169.2 ms *(127.9ms @ 48-slot)* | **13.89 / 13.42 ms/tok**<br>17.14 ms/tok | **71.4 / 73.8**<br>54.6 *(94–135 w/ Spec)* | **Competitors win `1.30×`**<br>*(Uncontended HBM; `3.7 ms` dict tax)* |
| **`B = 1` Single User (>23 Active Tenants, Evicted / Offloaded)** | `SGLang 1.0.1` / `vLLM 0.35.0` *(GPU)*<br>`Kernel HiCache` / `LMCache 0.5.9` / `vLLM Offload` *(+320GB RAM)*<br>**`HayateLLM v0.3.1` (`0 GB` RAM)** | 4,087.4 / 4,145.3 ms<br>**110.5 / 141.6 / 166.0 ms**<br>**169.2 ms** | 13.85 / 13.45 ms/tok<br>**13.84 / 13.32 / 13.22 ms**<br>**17.14 ms/tok** | 21.9 / 21.9<br>**68.5 / 69.8 / 69.4**<br>**54.6** | **`24.2×–24.5×` lower `TTFT` vs GPU**<br>*(Matches 320GB PCIe `TTFT` w/ `0 GB` RAM)* |
| **`B = 32` Concurrent (`16` Tenants, Hot HBM)** | `SGLang 1.0.1` / `vLLM 0.35.0 FP8`<br>**`HayateLLM v0.3.1`** | **505.9 / 603.2 ms**<br>2,291.6 ms *(1,146ms @ 48-slot)* | 89.24 / 78.53 ms/step<br>**64.94 ms/step** | 346.0 / 387.3<br>**388.6** | **`HayateLLM` wins `TPOT` (`64.9 ms`)**<br>*(10× lower HBM decode bandwidth)* |
| **`B = 32` Concurrent (`48–128` Active Tenants)** | `SGLang 1.0.1` / `vLLM 0.35.0` *(GPU)*<br>`Kernel HiCache` / `vLLM Offload` / `LMCache 0.5.9` *(+320GB RAM)*<br>**`HayateLLM v0.3.1` (`0 GB` RAM)** | 65,778 / 66,624 ms<br>3,358.2 / 3,425.5 / 3,218.0 ms<br>**2,258.3 ms** | 92.18 / 87.21 ms/step<br>89.22 / 83.43 / 72.75 ms<br>**97.83 ms/step** | 52.9 / 52.7<br>278.9 / 292.1 / **328.8**<br>279.0 *(**`444.2`** @ B=128)* | **`29.5×` faster `TTFT` vs GPU;**<br>**`1.42×–1.52×` faster `TTFT` vs 320GB RAM** |

5. **Architectural & Hardware Boundaries (`GQA` vs `DeepSeek MLA`, `A100` vs `Hopper H100` / `RDMA` Pools)**:
   - **Native `GQA` (7B–72B+ `Qwen` / `Llama` / `Qwen3-MoE`) vs `MLA`**: On `70B+` GQA models (e.g., 80-layer `Qwen2.5-72B` where raw KV reaches `10 GiB/32K` in BF16 and `5 GiB` in FP8), memory pressure is `2.2×` worse than `8B`, making `TP=4` zero-`all_reduce` latent pools even more impactful (`4.02×` speedup on `BBH`). Conversely, architectures with pre-compressed latent KV at pretraining (such as `DeepSeek-V2/V3` `MLA`, `512`-dim latent) already capture most low-rank redundancy natively, shrinking post-hoc SVD gains to `~1.5×–2×`.
   - **Hardware Generation**: All GPU numbers above are measured on `NVIDIA A100 80GB PCIe` (PCIe 4.0); on `Hopper H100 SXM` with native FP8 Tensor Cores, PCIe 5.0, or dedicated TB-scale RDMA DRAM pools (`Mooncake`), raw FP8 / DMA baselines narrow the gap at low query reuse (`K <= 5`).

---

## Quickstart

```bash
pip install -e .

# 1. Launch Detached Multi-Process OpenAI-Compatible HTTP/SSE Server
#    (--windowed-pure-weight: v0.4 O(W) Pure-Weight Pool + Stage-3 KL Guard + optional --l3-cache-dir)
#    (--auto-tiered-hybrid: unified 2-Hit Thin-Dir SVD -> Hot O(W) Pure-Weight promotion in one engine)
hayate-serve --model Qwen/Qwen3-8B --port 8000 --multiprocess-engine --latent-slots 32 --enable-auto-l1-archiver --windowed-pure-weight
hayate-serve --model Qwen/Qwen3-8B --port 8000 --multiprocess-engine --latent-slots 16 --enable-auto-l1-archiver --auto-tiered-hybrid --l3-cache-dir ./l3_cache

# 2. Run Offline Demos (Basic | JSON Schema + Speculative | v0.4 Windowed Pure-Weight | Thin-Dir Archive)
python example.py --model Qwen/Qwen3-8B --demo basic
python example.py --model Qwen/Qwen3-8B --demo json-speculative
python example.py --model Qwen/Qwen3-8B --demo windowed-pure-weight
python example.py --model Qwen/Qwen3-8B --demo latent-archive
```

---

## Core Architecture & Features

- **C++17 Native Paged Scheduler, Online `Chunked Prefill`, & Multi-GPU `TP=2/4/8` Auto-Archival** ([`hayate_fast_scheduler.cpp`](tinyvllm/csrc/hayate_fast_scheduler.cpp), [`multiprocess_engine.py`](tinyvllm/engine/multiprocess_engine.py), [`openai_server.py`](tinyvllm/entrypoints/openai_server.py)): Single contiguous pinned-memory arena with zero Python boxing, fair ping-pong `Chunked Prefill` (`--chunked-prefill-size 2048`, eliminating long-prefill ITL stalls for active streaming users with bit-exact parity), lockstep `TP=2/4/8` online `L1→L2→L0` eviction archival & wakeup (`887.5 decode tok/s` on `4× A100`), detached `EngineCore` IPC frontend (`429.7 tok/s` at 128 concurrent SSE streams, instant TCP-EOF client-disconnect `abort_request` KV reclamation, and `/metrics`), and native `Qwen2/2.5/3`, `Qwen3-MoE` ([`qwen3_moe.py`](tinyvllm/models/qwen3_moe.py)), `Llama-3/3.1`, plus community `FP8 (E4M3)` checkpoint loading ([`loader.py`](tinyvllm/utils/loader.py)).
- **Decompression-Free `INT8` Paged Latent-Directory + 3-Stage Online Gatekeeper** ([`paged_latent_index_pool.py`](tinyvllm/lora/paged_latent_index_pool.py), [`compressibility_gatekeeper.py`](tinyvllm/lora/compressibility_gatekeeper.py), [`l1_eviction_archiver.py`](tinyvllm/lora/l1_eviction_archiver.py)): Online 512-token tiled `Stage-1` self-information entropy (`0` OOM logits spike) -> `Stage-2` SVD spectral-energy auto-gearbox -> `Stage-3` attention-KL circuit breaker; folds `RoPE(-T)` into `TP`-sharded per-head dictionaries $W_K, W_V$ (`0` extra `all_reduce`), stores 1-byte `INT8` paged coordinates $Z_K, Z_V$ in HBM, executes 1-pass Triton prefill and 108-SM ragged Split-K `INT8` decode inside static `CUDA Graph`s, and supports `~55 ms` streaming appends + `0.0000s` foreground-stall background archival.
- **`L0–L3` Temporal Prefix-to-LoRA Hierarchy** ([`hierarchical_cache.py`](tinyvllm/lora/hierarchical_cache.py), [`prefix_lora_manager.py`](tinyvllm/lora/prefix_lora_manager.py)): Fixed-size $O(1)$ multi-slot adapters with online geometric rank expansion (`r = 4 → 8 → 16 → 32`), causal temporal slice routing (`0/7 → 7/7` on multi-turn state overrides; `67.9%` vs `37.2%` RAG on `LongMemEval` `N=78`), and `0.00 ms` exposed `L2→L0` lookahead PCIe Copy-Engine swap.
- **In-Graph Philox Stochastic Sampler, JSON Schema Bitmask Decoding & Zero-Memory Speculative Decoding** ([`sampler.py`](tinyvllm/layers/sampler.py), [`structured_output.py`](tinyvllm/layers/structured_output.py)): Branchless shared-memory `Temperature + Top-K + Top-P + Min-P` sampling inside `CUDA Graph`s; vocabulary `Trie × DFA` compiled JSON Schema Triton bitmask (`0.072 ms` cached compile, `32/32 = 100%` compliance at `1,995.7 tok/s` vs `SGLang XGrammar` `1,983.4 tok/s`); C++17 suffix N-Gram drafting (`1.64×` speedup on code refactoring, `1.88×` on `32K L0` grounded extraction with `0` draft-model VRAM).

---

## Comprehensive Benchmark Summary

| Benchmark Suite | Workload & Models | Key Verified Results |
| :--- | :--- | :--- |
| **Full-80GB Card Saturation & 3-Model Co-Location (vs SOTA `vLLM 0.35.0` / `LMCache 0.5.9` / `SGLang 1.0.1`)** | `Qwen3-8B` & `Llama-3.1-8B` · `1× A100 80GB` (`CUDA 13`) | **128 resident 32K tenants (`4.10M` toks, `0 GB` Host RAM)**: `48` tenants **`444.2 / 535.6 tok/s`** (`14.0×` vs GPU-only `vLLM 0.35` / `SGLang 1.0.1`, **`1.23×–1.50×`** faster than `320GB` `LMCache 0.5.9`, `vLLM Native Offload`, & `SGLang Kernel HiCache`); **Same-GPU 3×8B Models**: **`405.2 tok/s`** (**`3.27×–3.77×`** vs `LMCache 0.5.9` / `vLLM Offload` / `Kernel HiCache`, **`16.7×–17.1×`** vs GPU-only) |
| **55%-VRAM Iso-Budget 3-Way Showdown** | `Qwen3-8B` & `Llama-3.1-8B` · `1× A100` (`55%` HBM) · `8 / 16` × 32K Tenants | **100% sweep win**: `Qwen3-8B` 8-tenant **`516.7 / 515.9 tok/s`** (beats `vLLM 0.26.0 FP8` `170.8 / 487.8` & `SGLang FP8` `98.8 / 398.3`), 16-tenant **`501.4 / 504.3 tok/s`** (`15.7×–18.4×` interleaved); `Llama-3.1-8B` **`560.3 / 561.6 tok/s`** |
| **Multi-GPU `TP=4` C++17 + Detached 128-Stream SSE** | `Qwen3-8B` · `4× A100` `TP=4` & `128` Concurrent SSE Clients | `TP=4` cold graph init **`25.21s`**, pure decode **`887.5 tok/s`**, end-to-end 32K **`808.3 tok/s`** (`804.7 tok/s` with Philox `Top-P/Top-K`); detached IPC SSE **`429.7 tok/s`** (`−21.4%` median TTFT) |
| **JSON Schema Bitmask & C++17 N-Gram Speculative** | `Qwen3-8B` · `N=32` Clinical JSON (`temp=0.85`) & `B=1` Refactor / 32K L0 | `100%` (`32/32`) schema + field accuracy at **`1,995.7 tok/s`** (vs `SGLang XGrammar` `1,983.4 tok/s`); lossless `K=5` speculative **`82.8 → 135.8 tok/s` (`1.64×`)** and **`1.88×`** on 32K `L0` contexts |
| **Public `LongBench` (`N=630`) & Hallucination Audit** | `Qwen3-8B` & `Llama-3.1-8B` · `multifieldqa` + `qasper` + `hotpotqa` + `gov_report` | `Llama-3.1-8B` QA **`50.09`** vs Full KV `50.33` (**`99.5%`** retained); multi-doc `hotpotqa` (`N=200`) **`59.47`** vs Full KV `59.34` (beats `BGE-large` `53.43` & `SnapKV-20%` `47.47`, `−84.5%` VRAM); `gov_report` ROUGE-L **`21.35`** vs `21.47`; `0%` extra hallucination on unanswerable `qasper` |
| **32K Full-Depth `N=100` & `N=200` Legal/Medical** | `Qwen3-8B` · `32.1K` Compendium (`N=100`) & Zero-Train Lookup (`N=200`) | Dual-Elastic 4-segment **`66.0% (66/100)`** matches Full KV **`66.0%`** (`p=1.000`, `20/20 = 100%` mid-context 6-digit passkeys vs `SnapKV-10%` `0/20`, `−88.4%` VRAM); Legal `N=200` **`83.5%`** vs Full KV `83.0%` (`2.31×` faster) |
| **Cross-Scale `30.5B MoE` & `72.7B Dense TP=4`** | `Qwen3-30B-A3B` & `Qwen2.5-72B` (`TP=4` + CUDA Graph) · `BBH N=120` | `30.5B MoE` with `12.8 MiB` shared-attn LoRA hits **`65.0%`** (vs Full KV `67.5%`); `72.7B` `TP=4` hits **`77.5%`** vs Full KV `79.2%` (`p=0.625`, `0` extra `all_reduce`, **`4.02×` faster**) |
| **Public `LongMemEval` (`N=78`, ICLR'25)** | `Llama-3.1-8B` & `Qwen3-8B` · Full 78-Session Knowledge-Update Split | Temporal slices reach **`67.9%`** latest accuracy vs `BGE-large RAG` **`37.2%`** (`p=1.8e-4`) while retaining **`70.0%`** initial-session recall vs `Decay-LoRA` **`10.0%`** (`p=5.1e-12`) |

---

## Repository Navigation

| Module / Directory | Description |
| :--- | :--- |
| [`tinyvllm/csrc/`](tinyvllm/csrc/hayate_fast_scheduler.cpp) & [`tinyvllm/engine/`](tinyvllm/engine/) | C++17 zero-boxing paged scheduler, `TP=2/4/8` `SharedMemory` runtime, detached `MultiprocessAsyncLLMEngine`, CUDA Graph runner |
| [`tinyvllm/lora/`](tinyvllm/lora/) | `INT8` paged latent-directory & dual-elastic weight pools, zero-forward `L1→L2→L0` eviction archiver, `L0–L3` temporal Prefix-to-LoRA |
| [`tinyvllm/layers/`](tinyvllm/layers/) | In-graph Philox sampler, `Trie × DFA` JSON Schema Triton bitmask, Quest sparse attention, W4A8 / SmoothQuant |
| [`tinyvllm/entrypoints/`](tinyvllm/entrypoints/openai_server.py) | Zero-dependency OpenAI-compatible `/v1/chat/completions` & `/v1/completions` async HTTP/SSE server (`hayate-serve`) |
| [`experiments/hierarchical_cache_bench/`](experiments/hierarchical_cache_bench/) | Full-80GB saturation, 3-model co-location, `HiCache`/`CPU-offload` adversarial suite, `LongBench`/`LongMemEval` benchmarks |
| [`artifacts/hierarchical_cache_v1/`](artifacts/hierarchical_cache_v1/) | Raw JSON benchmark receipts across `1×–4× A100 80GB` |
| [`docs/research_chronicle/`](docs/research_chronicle/2026-12-09-thought-evolution-and-continuation-handoff.md) | Complete experiment chronicles: [Stages 1–12](docs/research_chronicle/2026-12-09-thought-evolution-and-continuation-handoff.md) · [Stages 13–28](docs/research_chronicle/2026-12-18-stages-13-to-26-engine-showdown-gatekeeper-and-lossless-chronicle.md) · [Stages 29–35 (v0.4 Windowed Pure-Weight)](docs/research_chronicle/2026-12-28-stages-29-to-35-pure-weight-windowed-exp-field-chronicle.md) |

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
