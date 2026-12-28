# Windowed Block Pure-Weight Compression Report

## Bottom Line
Coarse **Windowed Block Compression** (~1,750 tokens per sealed window) paired with **Canonical Window-Relative RoPE (`R(-E_w)` folded directly into each window's `W_K` weight matrix)** and exact `omp_fast` (`fit_error_bounded_exp_field_head`) completely breaks through the fine-grained 578-token streaming Pareto wall (`70.8%` @ `2.57×`):

- **All 3 Windows Sealed into Pure Weights — High Compression (`0` Prefix KV Tokens)**:
  - Footprint: **`49.89 MiB`** vs **`649.69 MiB`** Full BF16 KV (**`13.02×` compression**, **`92.3%` VRAM saved**).
  - Exact Early-Round Random 5-Digit Keys (`N=24`): **`21/24 (87.50%)`** (surpassing both zero-pad `bsz=1` Full KV `15/24 = 62.50%` and earlier batched Full KV `19/24 = 79.17%`).
  - Rounds 7–8 Live State Overrides (`N=16`): **`16/16 (100.0%)`**.
  - Lowercase No-Hyphen (`node 01e`, `N=24`, zero string/regex patches): **`20/24 (83.33%)`** (matching Full KV `20/24`).
  - Cross-Window Single-Pass 2-Hop (`N=20`): **`19/20 (95.0%)`**.
  - `+16,384` Extreme Future Horizon (`N=24`): **`20/24 (83.33%)`**.
  - Overall (`124` queries): **`110/124 (88.71%)`** vs Full BF16 KV **`100/124 (80.65%)`**.

- **All 3 Windows Sealed into Pure Weights — Tight Error Bound (`0` Prefix KV Tokens)**:
  - Footprint: **`85.27 MiB`** (**`7.62×` compression**, **`86.9%` VRAM saved**).
  - Exact Early-Round Random 5-Digit Keys (`N=24`): **`22/24 (91.67%)`**.
  - Rounds 7–8 Live State Overrides (`N=16`): **`16/16 (100.0%)`**.
  - `+16,384` Extreme Future Horizon (`N=24`): **`22/24 (91.67%)`**.
  - Overall (`124` queries): **`113/124 (91.13%)`**.

- **Dynamic Rolling Window (`Windows 1 & 2` Sealed Pure Weights + Active `Window 3` Live KV)**:
  - High-Comp Rolling (`36.74 MiB` pure weights + `74.67 MiB` active FP8 KV = **`111.41 MiB`**, **`5.83×`**): **`111/124 (89.52%)`**, `20/20 (100%)` 2-hop, `24/24 (100%)` at `+16,384`.
  - Tight Rolling (`63.16 MiB` pure weights + `74.67 MiB` active FP8 KV = **`137.83 MiB`**, **`4.71×`**): **`23/24 (95.83%)`** exact early keys, **`16/16 (100%)`** live overrides, **`24/24 (100%)`** at `+16,384`, **`114/124 (91.94%)`** overall.
