# Step 2 Report: 108-SM Split-K Decode Latency & Public Benchmark Blind Verification (`LoCoMo` + `LongMemEval`)

## 1. Root-Cause Bug Caught & Fixed on Real Public Data
- **Bug Caught in `r1` (`public-locomo-longmemeval-windowed-weight-report.json`)**: Using a fixed `LAG_STEP = 64` across `~2,500`-token real conversation windows caused consecutive windows (`[-2564..-65]` and `[-2500..-1]`) to overlap by **97%** in RoPE position space, inverting chronology between the tail of Session 1 and the body of Session 2 (`LongMemEval` dropped to `11/20 = 55.0%` vs Full KV `16/20 = 80.0%`).
- **First-Principles Fix in `r2` (`public-locomo-longmemeval-windowed-weight-r2-report.json`)**: `CompiledWindowedWeightLayer` (`use_true_window_spans=True`) records each sealed window's exact token span `L_w = end_pos - start_pos` and sets `win_lags[w] = min(sum_{k>w} L_k, 12288)`, guaranteeing **zero inter-window RoPE overlap** while keeping future horizon bounded.

## 2. Public Benchmark #1: `LongMemEval` (ICLR 2025, `ku20` Multi-Session Knowledge Updates, `~5,196` tok/conv)
- **Bare (No Context)**: `1/20 (5.0%)`, `F1 = 0.0989`
- **Full BF16 KV (`14,613.8 MiB` across 20 users, `1.00×`)**: **`16/20 (80.0%)`**, `F1 = 0.6091`
- **Triton 2-Window Pure Weights (`2,150.8 MiB`, `6.79×` compression, `0` prefix KV)**: **`16/20 (80.0%)`**, `F1 = 0.5935` (**100% exact tie with Full BF16 KV**)
- **Triton Rolling Window (`Session 1` Pure Weights + Active `Session 2` Live KV)**: **`16/20 (80.0%)`**, `F1 = 0.5935` (**100% exact tie with Full BF16 KV**)

## 3. Public Benchmark #2: `LoCoMo` (ACL 2024, `conv-30`, 19 Real Sessions, `11,570` tokens, 81 Blind QAs)
- **Bare (No Context)**: `16/81 (19.75%)`, `F1 = 0.2022`
- **Prior Pure LoRA (`r=8`)**: `17/81 (20.99%)`, `F1 = 0.2204`
- **Full 11.5K BF16 KV (`1,627.0 MiB`, `1.00×`)**: **`36/81 (44.44%)`**, `F1 = 0.4073` (`single_hop: 45.45%`, `temporal: 23.08%`, `multi_hop: 56.82%`)
- **Triton 5-Window Pure Weights · Tight (`329.6 MiB`, `4.94×` compression, `0` prefix KV)**: **`32/81 (39.51%)`** (`single_hop: 45.45%` exact tie, `multi_hop: 52.27%`, `temporal: 15.38%`)
- **Triton 5-Window Pure Weights · High Comp (`243.9 MiB`, `6.67×` compression, `0` prefix KV)**: `27/81 (33.33%)`

## 4. 36-Layer CUDA Graph Split-K Decode Latency (`Qwen3-8B`)
- Split-K vs PyTorch Reference parity: `max_mu_diff = 6.1e-5`, `max_lse_diff = 2.0e-6`.
- **`11,570` tokens (5 windows)**: `B=1: 4.48 ms` (vs FlashAttn-2 `1.66 ms`), `B=16: 26.68 ms` (vs `17.04 ms`), **`B=64: 88.34 ms` (vs FlashAttn-2 OOM `101.7 GiB > 80GB`)**.
- **`23,140` tokens (10 windows)**: `B=1: 8.57 ms` (cut nearly 2× from non-Split-K, vs FlashAttn-2 `2.73 ms`), **`B=16: 52.29 ms` (vs FlashAttn-2 OOM `50.8 GiB`)**, **`B=64: 173.28 ms` (vs FlashAttn-2 OOM `203.4 GiB`)**.
