# Engine Step 1 Report: Zero-Sync Batched Window Sealing + Single-Launch Ragged INT8 Triton Kernel

## Architectural Verification (Zero SVD, Zero Token Directory, Zero LoRA)
- `zero_svd = true`, `zero_lora = true`, `zero_per_token_kv_directory = true`, `zero_special_case_patches = true`.
- Triton vs PyTorch Reference numerical parity on A100: `max_mu_diff = 3.1e-5`, `max_lse_diff = 4.0e-6`.
- Dynamic window append (`2 -> 3` windows) inside a captured `torch.cuda.CUDAGraph` **without graph recapture**: `max_diff = 0.0` (exact match).

## 1. Window Sealing Speedup (`Qwen3-8B` 36 Layers)
- Serial per-head Python `omp_fast`: `[35.34s, 37.92s, 43.94s]` (total `117.20s`).
- Batched zero-sync cross-head `seal_window_layer_batched_omp_fast`: **`[11.63s, 11.32s, 12.37s]`** (total **`35.32s`**, **`3.32×` faster**).

## 2. 124-Question Zero-Padding End-to-End Accuracy & Wall-Clock (`Qwen3-8B`)
- **Full BF16 KV (`649.69 MiB`, `1.00×`)**: **`100/124 (80.65%)`**, `149.51s`.
- **Triton 3-Window Pure Weights · High Comp (`50.32 MiB`, `12.91×` compression, `0` prefix KV)**:
  - Suite 1 (Early Random 5-Digit Keys): **`24/24 (100.0%)`**
  - Suite 2 (Rounds 7–8 Live Overrides): **`16/16 (100.0%)`**
  - Suite 3 (Lowercase No-Hyphen `node 01e`): **`21/24 (87.50%)`**
  - Suite 4 (Cross-Window Single-Pass 2-Hop): **`20/20 (100.0%)`**
  - Suite 5 (`+16,384` Extreme Future Horizon): **`24/24 (100.0%)`**
  - Suite 6 (Off-Topic General IQ): **`14/16 (87.50%)`**
  - **Overall**: **`119/124 (95.97%)`**, wall-clock **`208.76s`** (**`5.90×` faster** than Python loop `1,231.59s`).
- **Triton Rolling Window (`37.03 MiB` pure weights + `74.67 MiB` active FP8 KV = `111.70 MiB`, `5.82×`)**: **`111/124 (89.52%)`**, `198.14s` (`4.68×` faster than Python loop `927.22s`).

## 3. 36-Layer CUDA Graph Attention Decode Step Latency (`ms/step`)
- **`4,620` tokens (3 windows)**:
  - `B=64`: **`32.31 ms`** (Triton Pure Weights) vs `36.88 ms` (FlashAttention-2 Full BF16 KV) -> **`1.14×` faster**.
  - `B=16`: `10.00 ms` vs `7.25 ms` (`0.72×`).
  - `B=1` (no Split-K yet, only 32/108 SMs active): `4.45 ms` vs FlashAttention-2 Split-K `0.94 ms`.
- **`16,384` tokens (10 windows)**:
  - `B=64`: **`105.45 ms`** (Triton Pure Weights) vs **FlashAttention-2 Full BF16 KV OOM (`144.0 GiB > 80 GB A100`)**.
