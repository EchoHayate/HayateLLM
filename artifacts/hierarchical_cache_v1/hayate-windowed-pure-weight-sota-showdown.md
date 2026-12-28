# HayateLLM Pure-Weight Windowed v0.4 vs vLLM 0.35.0 & SGLang 1.0.1 (Locked Workload SOTA Showdown)

- **Architecture**: Zero SVD, Zero Per-Token KV Directory (`zero_svd=true`, `zero_per_token_kv_directory=true`). Each `32,000`-token tenant is stored as `8` sealed pure-weight exponential blocks (`296.44 MiB` per 32K tenant vs `4,500 MiB` BF16 KV = **`15.18×` pure-weight compression**), executed via 4-request cohort BF16 Tensor-Core `tl.dot` + Split-K inside `HayateLLM` C++17 scheduler + CUDA Graphs.
- **Hardware**: NVIDIA A100 80GB PCIe (`0 GB` Host DRAM Swap used by `HayateLLM`, vs up to `320–420 GiB` Host DRAM for `LMCache 0.5.9` / `HiCache`).

## 1. Full-80GB Single-Model Saturation (`Qwen3-8B`, `32,000`-token contexts, `128 reqs × 128 out = 16,384 tok`)

| Engine | Host RAM | GPU VRAM | 16 Tenants Interleaved | 48 Tenants Interleaved | 128 Distinct Tenants | B=1 Resident TPOT | B=32 (48 Tenants) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HayateLLM Pure-Weight v0.4 (Ours)** | **`0 GB`** | **`70,265 MiB`** | **`2,743.4 tok/s` (`5.97s`)** | **`2,344.8 tok/s` (`6.99s`)** | **`1,470.0 tok/s` (`11.15s`)** | **`13.67 ms`** (`TTFT 73.9 ms`) | **`941.3 tok/s`** |
| HayateLLM v0.3.1 (Old SVD Dir) | `0 GB` | `80,428 MiB` | `479.3 tok/s` (`34.18s`) | `444.2 tok/s` (`36.89s`) | `304.8 tok/s` (`53.75s`) | `17.14 ms` (`TTFT 169.2 ms`) | `279.0 tok/s` |
| Official `vLLM 0.35.0` FP8 (GPU Only) | `0 GB` | `73,434 MiB` | `558.3 tok/s` (`29.35s`) | `31.8 tok/s` (`515.96s`) | `26.6 tok/s` (`615.58s`) | `13.42 ms` (hit) / `5.85s` (miss) | `52.7 tok/s` |
| Official `SGLang 1.0.1` FP8 (GPU Only) | `0 GB` | `76,195 MiB` | `518.1 tok/s` (`31.62s`) | `31.7 tok/s` (`517.16s`) | `26.5 tok/s` (`618.88s`) | `13.89 ms` (hit) / `5.85s` (miss) | `52.9 tok/s` |
| `vLLM 0.35.0` FP8 + `LMCache 0.5.9` | `320 GiB` | `74,424 MiB` | — | `360.8 tok/s` (`45.42s`) | `58.3 tok/s` (`281.17s`) | `13.30 ms` (`TTFT 4,115 ms`) | `328.8 tok/s` |
| `SGLang 1.0.1` FP8 + `Kernel HiCache` | `320 GB` | `74,669 MiB` | — | `296.0 tok/s` (`55.36s`) | `294.8 tok/s` (`55.57s`) | `13.84 ms` (`TTFT 110.5 ms`) | `278.9 tok/s` |

## 2. Same-Card 3-Model Co-Location (`2× Qwen3-8B + 1× Llama-3.1-8B-Instruct` on 1× 80GB A100, `48 × 32K` Tenants)
- **HayateLLM Pure-Weight v0.4 (`0 GB` Host RAM, `70,382 MiB` VRAM)**: **`10.91s` (`1,126.1 tok/s`)** — **`9.08×` faster** than `vLLM 0.35.0 + LMCache 0.5.9` (`99.12s`, `124.0 tok/s`), **`10.49×` faster** than `SGLang 1.0.1 + Kernel HiCache` (`114.44s`, `107.4 tok/s`), and **`46.3× ~ 47.4×` faster** than GPU-only `SGLang` (`505.33s`) / `vLLM` (`517.49s`).

## 3. Cold-Start Amortization (`32` Unseen `32K` Tenants, Counting 100% of Live L1-KV -> Pure-Weight Sealing Cost)
- Live L1-KV -> 8-Window Pure-Weight sealing time: **`2.42s` per 32K tenant** (`77.58s` across all 32 tenants; subsequent warm wave = **`4.37s`** for 32 requests!).
- Cumulative E2E wall-clock (100% compilation included):
  - `K = 1`: `225.82s` (if lazy L1 no-compile: `148.24s` vs `vLLM FP8` `156.88s`)
  - **`K = 2`**: **`231.89s`** vs `vLLM 0.35.0 FP8` `301.85s` (**`1.30×` faster already at `K = 2`**)
  - **`K = 4`**: **`240.61s`** vs `vLLM 0.35.0 FP8` `627.92s` (**`2.61×` faster**)
  - **`K = 8`**: **`258.08s`** vs `vLLM 0.35.0 FP8` `1,222.39s` (**`4.74×` faster**, matching `320 GiB` DRAM `LMCache` `253.03s` with **`0 GB` Host RAM**).

## 4. Honest Regime Where Competitors Still Win (`1K` Short Prompts)
- On `1,024`-token short prompts (`128` tenants × `256` reqs × `64` out, all fitting in L1 KV without compression): `vLLM 0.35.0 FP8` (`1,698.5 tok/s`, `9.65s`) and `SGLang 1.0.1 FP8` (`1,636.9 tok/s`, `10.01s`) remain faster than `HayateLLM` BF16 L1 (`677.7 ~ 1,490.9 tok/s`) due to FP8 L1 KV + FlashInfer ragged short-context kernels.
