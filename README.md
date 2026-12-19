# HayateLLM

[![CI](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-PyTorch_%7C_C%2B%2B17_%7C_Triton-059669.svg)](tinyvllm/)

**[English](README.md) | [简体中文](README_ZH.md)**

HayateLLM is a high-throughput LLM inference engine written in **PyTorch, C++17, and Triton** (originally inspired by [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)), built around **Dual-Modal Hierarchical Parametric & Latent-Weight Caching** (`L0–L3` Temporal Prefix-to-LoRA + Decompression-Free `INT8` Paged Latent-Directory Weight Pools).

Instead of storing multi-gigabyte raw KV caches per long-context user or hauling gigabytes of evicted KV blocks back and forth across PCIe, HayateLLM compresses idle long prefixes (`>= 4K–32K+` tokens) directly from `L1` Paged KV into **`~250 MiB` HBM-resident `INT8` latent directories + per-layer weight dictionaries** (`0` extra model forward passes, `0 GB` Host DRAM required during serving), turning saved GPU memory directly into **5.6×–11.6× higher single-card tenant capacity** and **same-GPU multi-model co-location**.

---

## Headline Showdown — Full-80GB A100 Saturation vs `vLLM 0.26.0` & `SGLang` (Including `320 GB` Host-DRAM Offload)

All engines are evaluated on the **same physical NVIDIA A100-PCIE-80GB** saturated to `88%–95%` HBM (`nvidia-smi`), tested against **both** GPU-only `vLLM 0.26.0` / `SGLang` **and** Host-DRAM KV offloading (`SGLang HiCache` & `vLLM Native CPU Offload` with **320 GB Host RAM 100% pre-warmed** before timing).
Receipts & scripts: [Full-Card Saturation JSON](artifacts/hierarchical_cache_v1/full-80gb-card-saturation-and-3model-colocation-report.json) · [Host-DRAM & Adversarial Audit JSON](artifacts/hierarchical_cache_v1/adversarial-hicache-coldstart-short1k-and-entropy-report.json) · [ saturation script](experiments/hierarchical_cache_bench/full_80gb_card_saturation_showdown.py) · [adversarial script](experiments/hierarchical_cache_bench/adversarial_hicache_coldstart_and_negative_suite.py)

### 1. Single-Model Full-80GB Saturation: Up to **128 Resident 32K Tenants (4.10M Tokens)** on 1× A100 (`Qwen3-8B`, `B=128`, `16,384` Output Tokens)

| Engine (`~91%–95%` Card HBM Saturated) | GPU HBM (`nvidia-smi`) | Host DRAM Used | Max HBM-Resident 32K Tenants | 16 Tenants Interleaved / Grouped (`tok/s`) | 48 Tenants Interleaved / Grouped (`tok/s`) | 128 Distinct 32K Tenants (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM` (Persistent L0 Latent-Weight Pool)** | **77,629 MiB** | **`0 GB`** | **128 (4.10M toks)** | **529.7** / 538.2 | **401.6** / 331.2 | 250.3 (`65.5s`) |
| `Official SGLang (FP8) + HiCache` *(pre-warmed in RAM)* | 75,961 MiB | `320 GB` | ~22 in HBM (+RAM) | — | 229.1 / **401.4** | **272.1** (`60.2s`) |
| `Official vLLM 0.26.0 (FP8) + Native CPU Offload` *(pre-warmed)* | 77,103 MiB | `320 GiB` | ~23 in HBM (+RAM) | — | 88.3 / 206.2 | 144.4 (`113.5s`) |
| `Official vLLM 0.26.0 (FP8, GPU-only)` | 75,969 MiB | `0 GB` | ~23 (0.75M toks) | 518.5 / **538.8** | 32.6 / 70.9 | 28.9 (`567.6s`) |
| `Official SGLang (FP8, GPU-only)` | 76,733 MiB | `0 GB` | ~22 (0.72M toks) | 460.1 / 464.1 | 27.9 / 47.2 | 24.7 (`663.5s`) |
| `Official vLLM 0.26.0 (BF16, GPU-only)` | 74,727 MiB | `0 GB` | ~11 (0.37M toks) | 27.4 / 137.0 | 27.3 / 65.1 | 27.3 (`599.9s`) |

> **Takeaway**: On an 80GB GPU without hundreds of gigabytes of spare Host RAM per card (note: `8× A100 × 300 GB = 2.4 TB` Host DRAM), `HayateLLM` delivers **8.66×–14.71×** higher throughput than GPU-only `vLLM 0.26.0 FP8` / `SGLang FP8`. Even when competitors are given **320 GB of pre-warmed Host DRAM**, `HayateLLM` (`0 GB` Host RAM, `0` PCIe traffic) beats `vLLM CPU Offload` by **1.73×–4.55×** and beats `SGLang HiCache` by **1.75×** on realistic interleaved 48-tenant traffic (while `SGLang HiCache` wins by `1.09×–1.21×` on grouped / single-pass pre-warmed DMA when uncontended Host RAM is available).

### 2. Same-Card **3-Model Co-Location** on **ONE Physical 80GB A100** (`2× Qwen3-8B + 1× Llama-3.1-8B`, 48 Active 32K Tenants, 96 Simultaneous Requests)

Co-locating 3 independent 8B models consumes `~45.6 GiB` for weights alone, leaving `< 30 GiB` HBM across all 3 engines and forcing all 3 processes to contend for a single PCIe 4.0 x16 link if offloading to Host RAM:

| Same-Card 3-Model Co-Location (`1× A100 80GB`) | Peak Card HBM | Host DRAM Used | Per-Instance Wall Time (`Qwen-A / Qwen-B / Llama-C`) | Simultaneous Card Time | Aggregate Card Throughput | `HayateLLM` Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM` (48/48 32K Tenants Resident in HBM)** | **76,830 MiB** | **`0 GB`** | **34.62s / 34.62s / 33.09s** | **34.70s** | **354.2 tok/s** | — |
| `Official SGLang FP8 + HiCache` *(pre-warmed in RAM)* | 71,510 MiB | `192 GB` | 116.71s / 116.68s / 116.09s | 116.76s | 105.2 tok/s | **3.37× faster** |
| `Official vLLM 0.26.0 FP8` *(GPU-only)* | 72,140 MiB | `0 GB` | 501.68s / 501.68s / 481.78s | 501.72s | 24.5 tok/s | **14.46× faster** |
| `Official SGLang FP8` *(GPU-only)* | 75,186 MiB | `0 GB` | 570.15s / 570.10s / 547.73s | 570.19s | 21.6 tok/s | **16.40× faster** |

---

## When NOT to Use Latent-Weight Caching (Adversarial & Negative Benchmarks)

We explicitly benchmark regimes designed to **penalize** `HayateLLM` so users know the exact engineering trade-offs ([raw adversarial report](artifacts/hierarchical_cache_v1/adversarial-hicache-coldstart-short1k-and-entropy-report.json)):

1. **Pure One-Shot Cold Queries (`K = 1`, Zero Reuse) — Do NOT Eagerly Compile**:
   - Starting **100% cold** across `32` unseen `32K` tenants and charging **100% of zero-forward SVD archival (`99.34s` = `3.10s` per 32K tenant)** to foreground wall time:
   - At **`K = 1`** (ask once and discard), eager compilation **loses by `1.75×`** vs `vLLM 0.26.0 FP8` (`244.67s` vs `139.78s`). Keeping un-evicted `K = 1` prompts in `L1` KV takes `145.33s` (tied within `4%`).
   - **Exact Cold-Start Break-Even Curve** (cumulative wall seconds including 100% compile tax across 32 × 32K tenants):
     - **`K = 1`**: `vLLM FP8` **`139.8s`** < `SGLang HiCache (160GB RAM)` `177.5s` < `HayateLLM (incl. compile)` `244.7s` *(loss)*
     - **`K = 2` (1st follow-up)**: **`HayateLLM` `280.0s` overtakes GPU-only `vLLM FP8` `283.6s`**! (`SGLang HiCache` `192.9s`)
     - **`K = 4`**: `HayateLLM` **`325.5s`** vs `vLLM FP8` **`592.1s` (`1.82×` faster)** (`SGLang HiCache` `223.9s`)
     - **`K = 8`**: `HayateLLM` **`416.6s`** vs `vLLM FP8` **`1,202.5s` (`2.89×` faster)** (`SGLang HiCache` `285.5s`)
   - *Rule of thumb*: If a single model has `160–320 GB` of dedicated uncontended Host RAM and low query reuse (`K <= 8`), raw DMA (`HiCache`) avoids SVD compilation cost. `HayateLLM` is built for **persistent multi-turn contexts (`K >= 2` without Host DRAM bloat), high-density cloud GPUs, and multi-model co-location**.
2. **Short Contexts (`<= 2K–4K` Tokens) — Stay in Native `L1` Paged KV**:
   - On `128` tenants × `1,024`-token short prompts (`256` interleaved requests × `128` tokens; all `131K` tokens fit trivially in HBM), `vLLM 0.26.0 FP8` hits **`4,435.4 tok/s`**, `SGLang FP8` hits **`4,262.9 tok/s`**, and `HayateLLM` Native BF16 `L1` KV hits **`3,889.5 tok/s`**. Forcing `rank=384` latent projection onto `1K` tokens drops throughput to **`2,156.9 tok/s` (`1.80×` slower)**. Hence HayateLLM enforces `min_archive_tokens >= 4096`.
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

4. **`TTFT` / `TPOT` Latency Crossover: Single-User (`B = 1`) vs Multi-Tenant Concurrency (`B = 32+`)** ([3-way latency & auto-gearbox report](artifacts/hierarchical_cache_v1/auto-gearbox-and-3way-latency-ttft-tpot-report.json)):
   - When a **single user (`B = 1`)** monopolizes an 80GB A100 and the 32K KV cache is 100% hot in HBM, raw HBM bandwidth (`2,039 GB/s`) is underutilized; even with our 128-block 108-SM Split-K decode grid + cross-layer L2 scratch reuse (`24.01 → 18.26 ms/tok`), per-layer dictionary projections (`Q @ W_K`, Split-K `INT8` lookup, LSE merge + `@ W_V`) still add `~4.6 ms/tok` over fused `FlashInfer FP8` (`18.26 ms` vs `13.65 ms` TPOT).
   - Once concurrency reaches **`B = 32+`** (where HBM bandwidth bottlenecks raw KV) or active tenants exceed `23` (triggering KV eviction), `HayateLLM` wins on **both `TTFT` and `TPOT`**:

| `32K` Latency & Throughput Regime (`Qwen3-8B` · 1× A100 80GB) | Engine | `TTFT` (Lower = Better) | `TPOT` (Lower = Better) | Throughput (`tok/s`) | Verdict |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`B = 1` Single User (Hot HBM Hit)** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM` (108-SM Split-K)** | **47.7 / 57.1 ms**<br>127.9 ms | **13.75 / 13.65 ms/tok**<br>18.26 ms/tok | **71.4 / 71.5**<br>52.3 *(94–135 w/ Spec)* | **Competitors win `1.34×`**<br>*(Uncontended HBM; `4.6 ms` dict tax)* |
| **`B = 1` Single User (>23 Active Tenants, Evicted)** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM`** | 5,236.5 / 4,126.5 ms<br>**127.9 ms** | —<br>**18.26 ms/tok** | 18.3 / 21.8<br>**52.3** | **`HayateLLM` `TTFT` 32.3×–41.0× faster** |
| **`B = 32` Concurrent (`16` Tenants, Hot HBM)** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM`** | **877.7** / 1,297.1 ms<br>1,146.2 ms | 101.69 / 79.15 ms/step<br>**74.73 ms/step** | 297.0 / 360.9<br>**385.1** | **`HayateLLM` wins `TPOT` & `tok/s`**<br>*(10× lower HBM bandwidth wins)* |
| **`B = 32` Concurrent (`48` Active Tenants)** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM`** | 78,118 / 65,875 ms<br>**1,229.3 ms** | —<br>**116.85 ms/step** | 45.2 / 53.2<br>**254.9** *(`401.6` @ B=128)* | **`HayateLLM` `TTFT` 53.6×–63.5× faster** |

5. **Architectural & Hardware Boundaries (`GQA` vs `DeepSeek MLA`, `A100` vs `Hopper H100` / `RDMA` Pools)**:
   - **Native `GQA` (7B–72B+ `Qwen` / `Llama` / `Qwen3-MoE`) vs `MLA`**: On `70B+` GQA models (e.g., 80-layer `Qwen2.5-72B` where raw KV reaches `10 GiB/32K` in BF16 and `5 GiB` in FP8), memory pressure is `2.2×` worse than `8B`, making `TP=4` zero-`all_reduce` latent pools even more impactful (`4.02×` speedup on `BBH`). Conversely, architectures with pre-compressed latent KV at pretraining (such as `DeepSeek-V2/V3` `MLA`, `512`-dim latent) already capture most low-rank redundancy natively, shrinking post-hoc SVD gains to `~1.5×–2×`.
   - **Hardware Generation**: All GPU numbers above are measured on `NVIDIA A100 80GB PCIe` (PCIe 4.0); on `Hopper H100 SXM` with native FP8 Tensor Cores, PCIe 5.0, or dedicated TB-scale RDMA DRAM pools (`Mooncake`), raw FP8 / DMA baselines narrow the gap at low query reuse (`K <= 5`).

---

## Quickstart

```bash
pip install -e .

# 1. Launch Detached Multi-Process OpenAI-Compatible HTTP/SSE Server
#    (Automatically enables background zero-stall L1 -> L2 -> L0 eviction archival)
hayate-serve --model Qwen/Qwen3-8B --port 8000 --multiprocess-engine --latent-slots 32 --enable-auto-l1-archiver

# 2. Run Offline Demos (Basic Philox CUDA Graph | JSON Schema + Speculative | Auto L1->L2->L0 Archive)
python example.py --model Qwen/Qwen3-8B --demo basic
python example.py --model Qwen/Qwen3-8B --demo json-speculative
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
| **Full-80GB Card Saturation & 3-Model Co-Location** | `Qwen3-8B` & `Llama-3.1-8B` · `1× A100 80GB` (`91%–95%` HBM) | **128 resident 32K tenants (`4.10M` toks, `0 GB` Host RAM)**: `48` tenants **`401.6 tok/s`** (`12.3×` vs `vLLM FP8`, `14.4×` vs `SGLang FP8`, `1.75×` vs `320GB SGLang HiCache`, `4.55×` vs `320GiB vLLM CPU Offload`); **Same-GPU 3×8B Models**: **`354.2 tok/s`** (`3.37×` vs `SGLang HiCache`, `14.46×` vs `vLLM FP8`, `16.40×` vs `SGLang FP8`) |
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
| [`docs/research_chronicle/`](docs/research_chronicle/2026-12-09-thought-evolution-and-continuation-handoff.md) | Complete experiment chronicles: [Stages 1–12](docs/research_chronicle/2026-12-09-thought-evolution-and-continuation-handoff.md) · [Stages 13–26 (Engine Showdown, Gatekeeper, Lossless & Latency)](docs/research_chronicle/2026-12-18-stages-13-to-26-engine-showdown-gatekeeper-and-lossless-chronicle.md) |

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
