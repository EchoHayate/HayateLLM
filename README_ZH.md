# HayateLLM（中文文档）

[![CI](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-PyTorch_%7C_C%2B%2B17_%7C_Triton-059669.svg)](tinyvllm/)

**[English](README.md) | [简体中文](README_ZH.md)**

HayateLLM 是一个用 **PyTorch、C++17 和 Triton** 构建的高性能 LLM 推理引擎（起步参考 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)），核心围绕 **按窗口纯权重指数场缓存（`v0.4`，零 SVD、零逐词 KV 目录）** 与 **分级参数化/分页潜空间权重池**（`L0–L3`）。

不同于传统推理引擎为每个 32K 长上下文用户常驻数 GiB 原始 KV Cache、或频繁通过 PCIe 总线从主机内存搬运数 GiB 块数据，HayateLLM `v0.4` 将长上下文按粗粒度时间窗直接编译为**逐层 `INT8` 指数关联纯权重块 $(W_K, b_\ell, W_V)$**（单 32K 槽位约 `296 MiB`，大小随窗口数 $O(W)$ 阶梯增长，严禁混同于固定大小 $O(1)$ LoRA；**`0` SVD、`0` 逐词 $O(T)$ 目录、服务期 `0 GB` 主机内存**；在单块 [Attention Matching (`arXiv:2602.16284`)](https://arxiv.org/abs/2602.16284) 基础上扩展了非重叠时序窗口反 RoPE 锚定 `win_lags`、跨头并行 `Block-OMP` 以及 4 请求同槽打包 BF16 Tensor-Core `tl.dot` + 108-SM Split-K Triton 内核）。

---

## Headline Showdown — 单张 80GB A100 满载对决最新 SOTA `vLLM 0.35.0 (+ LMCache 0.5.9)` 与 `SGLang 1.0.1 (+ Kernel HiCache)`

在独占物理 **NVIDIA A100-PCIE-80GB**（`CUDA 13.0/13.2`）上硬碰硬对决 **2026 年 12 月最新官方 SOTA 正式版**——包括 `vLLM 0.35.0`、`LMCache 0.5.9` 与 `SGLang 1.0.1 (+ Kernel HiCache)`，并为对手开启 **320–420 GB 预热锁页主机内存与独占 PCIe 4.0 x16 总线**：
实测回执与复现脚本：[v0.4.2 FP8 L1 + 三级 NVMe + 增量秒封 + DeepSeek MLA 回执 JSON](artifacts/hierarchical_cache_v1/fast28-fp8-l1-three-tier-nvme-incremental-and-mla-report.json) · [v0.4 纯权重 SOTA 对决回执 JSON](artifacts/hierarchical_cache_v1/hayate-windowed-pure-weight-sota-showdown.json) · [v0.4 四大严苛套件全量审计 JSON](artifacts/hierarchical_cache_v1/comprehensive-four-suites-windowed-weight-audit.json) · [v0.4 统一编译器与 1K 旁路验证 JSON](artifacts/hierarchical_cache_v1/hayate-engine-unified-compiler-and-1k-verify.json) · [2026-12 SOTA 对决回执 JSON](artifacts/hierarchical_cache_v1/sota_vllm035_sglang101_showdown.json) · [真实开源 Mooncake + LongBench + ShareGPT 回执 JSON](artifacts/hierarchical_cache_v1/real_world_mooncake_and_longbench_sota_showdown.json)

### 0. `v0.4` 全新突破 — 按窗口指数纯权重引擎（`零 SVD` · `零逐词目录` · `BF16 Tensor-Core + 108-SM Split-K`）

| 单张 `A100 80GB` 实测场景（`HayateLLM` 主机内存 `0 GB`） | **`HayateLLM v0.4`（按窗口纯权重）** | `HayateLLM v0.3.1`（SVD 薄目录） | `vLLM 0.35.0 FP8`（纯 GPU / `+320–420G LMCache 0.5.9`） | `SGLang 1.0.1 FP8`（纯 GPU / `+320G Kernel HiCache`） |
| :--- | :---: | :---: | :---: | :---: |
| **`16 × 32K` 常驻租户**（`B=128`，穿插 / 分组） | **`2,743.4 / 2,747.0 tok/s`** | `479.3 / 563.3 tok/s` | `558.3 / 570.2 tok/s` *(纯 GPU)* | `518.1 / 533.4 tok/s` *(纯 GPU)* |
| **`48 × 32K` 常驻租户**（`B=128`，穿插 / 分组） | **`2,344.8 / 2,217.0 tok/s`** | `444.2 / 535.6 tok/s` | `31.8` *(纯 GPU)* / `360.8` *(LMCache)* | `31.7` *(纯 GPU)* / `296.0` *(HiCache)* |
| **`128 × 32K` 独立租户（410 万词）** | **`1,470.0 tok/s` (`11.15s`)** | `304.8 tok/s` (`53.75s`) | `26.6` *(纯 GPU)* / `359.7` *(420G LMCache)* | `26.5` *(纯 GPU)* / `294.8` *(320G HiCache)* |
| **同卡混部 `3× 8B` 大模型（`48 × 32K` 租户）** | **`1,126.1 tok/s` (`10.91s`)** | `405.2 tok/s` (`30.33s`) | `23.7` *(纯 GPU)* / `124.0` *(240G LMCache)* | `24.3` *(纯 GPU)* / `107.4` *(192G HiCache)* |
| **`32K` 单并发 `B=1` 解码 `TPOT` / `B=32` 吞吐** | **`13.67 ms/词` (`70.7 tok/s`) · `1,217.4 tok/s`** | `17.14 ms/词` · `388.6 tok/s` | `13.42 ms/词` · `387.3 tok/s` | `13.89 ms/词` · `346.0 tok/s` |
| **短文本 `1K` 对话（`128` 租户，`no_lat` 静态图旁路）** | **`1,473.1 tok/s`**（`0` 权重池核发射） | `1,490.9 tok/s` | `1,698.5 tok/s` | `1,636.9 tok/s` |

- **四大套件严苛实测与真实物理边界披露（[完整报告](artifacts/hierarchical_cache_v1/comprehensive-four-suites-windowed-weight-audit.md)）**：
  - **跨架构与稀疏 MoE 攻克（Suite 1）**：不冻结下游 6,144 个路由专家，彻底解决此前固定秩 $O(1)$ LoRA 在 `Qwen3-30B-A3B`（128 专家稀疏 MoE）上 `12.5%–25.0%` 的崩盘——原生引擎内 100 题精确密码/动态改口/双跳达 **`86.0%`** vs `Full BF16 KV` `90.0%`（$p = 0.3438$），20 租户并发 `LongMemEval` 达 **`60.0%` (`F1=0.382`)** vs `Full KV` `65.0%` (`F1=0.338`, $p = 1.0000$)；无 QK-Norm 的 `Meta-Llama-3.1-8B-Instruct` 达 **`87.0%`** vs `93.0%`（$p = 0.2101$）。
  - **大样本 3 随机种子（`42 / 137 / 2026`）显著性检验（Suite 2）**：全量公开 **`LongMemEval (N=78, 7.56× 压缩)`** 3 种子均值 **`68.80% ± 1.21%`**，与 `Full BF16 KV`（`73.08%`, $p = 0.34 \sim 0.73$）和 `FP8 KV`（`71.79%`, $p = 0.45 \sim 1.00$）统计无显著差异，比同显存 `SnapKV-15%`（`38.46%`）高出 **`+30.34` 个百分点（$p < 0.0005$）**；公开 **`THUDM/LongBench`（`9.44×` 压缩）** 真-Q 回声快编达 **`46.26%`** vs `Full KV` `48.53%`（$p = 0.1094$，多跳 `hotpotqa` `57.08%` vs `52.54%`）。
  - **拒答防幻觉、`<think>` 慢思考与 512 词长摘要（Suite 3）**：40 道近邻实体陷阱（`Node-01Z`）**拒答率 `100.0%`（幻觉率 `0.0%`）**、可答对照 `70.0%`（`SnapKV-16%` 因 `100%` 盲目误拒跌至 `0.0%`）；开启 `<think>`（`768` 词）后 `MED` 医疗多分支达 **`85.0%`** vs `Full KV` `80.0%`（$p = 1.0000$），双跳覆盖 **`95.0%`** vs `100.0%`；`gov_report` 512 词长摘要保住 **`96.6%` ROUGE-L**（`20.99` vs `21.72`）。
  - **诚实边界披露（真-Q 编译耗时 vs 0 前向合成探针掉点）**：因 $W_Q \neq W_K$，0 前向合成键快编（`3.75s/篇`）在 `LongBench N=200` 上 F1 会降至 `36.16% ± 0.16%`（仍高于 `SnapKV-15%` `31.21%`，但低于真-Q 快编 `46.26%`），而真-Q 快编单篇约需 `28–35s`（单趟 `Turbo Echo` `15.6s`，且 `v0.4.2` 新增滚动 $O(1)$ 增量单窗秒封 `IncrementalWindowedAgentSession` 每满新窗仅需 **`3.53s`**，末轮延迟降 **`6.87×`**，100 题达 **`95/100 = 95.0%`** vs `Full KV` `94.0%`, $p = 1.0000$）。因此 `v0.4` 纯权重定位于**多轮高频复用 Agent 记忆（$K \ge 10$）、共享领域知识库与无海量主机内存/多模型混部 GPU 节点**（128 篇超显存变长 `LongBench` 0 GB 主机内存下热态 `320.1–399.3 tok/s`，比纯 GPU `vLLM/SGLang` 快 `10×–12.6×`），而非富裕 `240+ GiB` 主机内存下的短命 $K \le 4$ 会话。
  - **`v0.4.2` 四项系统补齐实测（[完整 JSON 回执](artifacts/hierarchical_cache_v1/fast28-fp8-l1-three-tier-nvme-incremental-and-mla-report.json)）**：
    1. **原生 1 字节 `FP8 (E4M3)` `L1` 热缓存（`--kv-cache-dtype fp8`）**：全量 78 组 `LongMemEval`（`48.0 万` 活跃词元）同显存预算下热缓存容量翻倍 **`1.99×`（`60.5 万` vs `30.4 万`词）**，消除跨波淘汰抖动使 Wave-2 提速 **`6.48×`（`8.22s` vs `53.32s`，端到端快 `1.74×`）**，`16K B=1 TPOT` 降至 **`15.93 ms`（快 `1.31×`）**，精度统计无损（`70.51%` vs `74.36%`, $p = 0.375$）；
    2. **字节限额压缩态 `HBM–DRAM–NVMe` 三级异步预取（`--max-l2-gb 1.5 --l3-cache-dir ...`）**：物理 NVMe 盘严卡 `1.5 GiB` 主机内存承载 `36 × 8.25K` 租户（原始 `FP8 KV` `22.1 GiB`），压缩薄目录在内存常驻 **`9` vs `2` 租户（`4.5×`）**、NVMe 占用缩减 **`3.65×`（`5.74` vs `20.92 GiB`）**，4 线程波次异步预取热态比原始 `FP8` NVMe 卸载快 **`1.75×`（`28.05s` vs `49.18s`，快纯 GPU 重算 `2.48×`）**，精确密钥召回 **`36/36 (100%)`**（计入首轮冷启 SVD 归档约在 `K = 5` 波回本）；
    3. **真实 `DeepSeek-V2-Lite-Chat`（`MLA`, `kv_lora_rank=512`）实证天花板**：事后 `INT8`（`1.79×`，KL `0.0057 bits/tok`，一致率 `96.88%`）与 `SVD+INT8 r=256`（`2.46×`，KL `0.0432 bits/tok`）保持近无损，继续砍至 `r=128`（`3.85×`）KL 陡增 `8.2×`（`0.3557 bits/tok`），实证定界原生 `MLA` 的事后无损压缩空间为 **`1.8×–2.5×`**。

### 1. 单模型把 80GB 整卡打满：单卡常驻 **128 个 32K 租户（410 万词）**（`Qwen3-8B`，`B=128`，输出 `16,384` 词）

| 引擎（`CUDA 13` · 整卡满载） | 实测显存 (`nvidia-smi`) | 额外占用主机内存 | 单卡 HBM 常驻 32K 租户 | 16 租户穿插 / 分组 (`tok/s`) | 48 租户穿插 / 分组 (`tok/s`) | 128 独立 32K 租户 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM v0.3.1`（C++17 分块 + 108-SM Split-K）** | **80,428 MiB** | **`0 GB`** | **128 个（410 万词）** | 479.3 / 563.3 | **444.2** / **535.6** | **304.8** (`53.75s`) |
| `Official vLLM 0.35.0 (FP8) + LMCache 0.5.9` *(零拷贝 IPC 预热)* | 74,424 MiB | `320 / 420 GiB` | HBM ~23 个 (+RAM) | — | 360.8 / 428.3 | 58.3 *(320GiB)* / **359.7** *(420GiB, `45.55s`)* |
| `Official vLLM 0.35.0 (FP8) + Native V1 Offload` *(预热)* | 74,072 MiB | `320 GiB` | HBM ~23 个 (+RAM) | — | 306.7 / 414.5 | **304.8** (`53.75s`) |
| `Official SGLang 1.0.1 (FP8) + Kernel HiCache` *(预热)* | 74,669 MiB | `320 GB` | HBM ~22 个 (+RAM) | — | 296.0 / 431.1 | 294.8 (`55.57s`) |
| `Official vLLM 0.35.0 (FP8, 纯 GPU)` | 73,434 MiB | `0 GB` | ~23 个（76 万词） | **558.3** / **570.2** | 31.8 / 70.0 | 26.6 (`615.58s`) |
| `Official SGLang 1.0.1 (FP8, 纯 GPU)` | 76,195 MiB | `0 GB` | ~22 个（72 万词） | 518.1 / 533.4 | 31.7 / 85.3 | 26.5 (`618.88s`) |
| `Official SGLang 1.0.1 / vLLM 0.35.0 (BF16, 纯 GPU)` | 76,085 / 79,977 MiB | `0 GB` | ~11 个（37 万词） | 37.1 / 160.6 · 27.5 / 142.4 | 29.1 / 61.4 · 26.3 / 66.3 | 29.0 / 27.4 |

> **核心结论**：当 16 个 32K 租户完全装进显存无需淘汰时，`vLLM 0.35.0 FP8` 原生核领先 `1.01×–1.16×`（因此 `HayateLLM` 默认对未淘汰热前缀保持原生 `L1` KV）；一旦活跃租户超过显存上限（48–128 租户），纯 GPU 版 `vLLM 0.35.0` 与 `SGLang 1.0.1` 吞吐暴跌 `18×`，**`HayateLLM v0.3.1` 快 `11.5× ~ 14.0×`**。即便给对手配齐 **`320 GiB` 预热锁页主机内存 + 独占 PCIe 4.0 x16**，`HayateLLM`（**`0 GB` 主机内存、`0` PCIe 流量**）在 48 租户穿插**与**分组两种模式下仍全面击败全部三套 SOTA 卸载引擎（比 `LMCache 0.5.9`、`vLLM 0.35.0 Native Offload`、`SGLang 1.0.1 Kernel HiCache` **快 `1.23× ~ 1.50×`**），在 128 租户下追平 `320 GiB` 版 `vLLM/SGLang`（`304.8` vs `304.8 / 294.8 tok/s`）并省下每卡 `320–420 GiB` 主机内存（8 卡节点省 `2.5–3.3 TB` 主机内存；仅给单模型独占 `420 GiB` 内存的 `LMCache 0.5.9` 在 128 租户单轮扫描下快 `1.18×`）。

### 2. 同一张 80GB A100 同时塞进 **3 个独立 8B 大模型**混部（`2× Qwen3-8B + 1× Llama-3.1-8B`，48 个 32K 租户、96 并发）

3 份 8B 底座权重占去 `~45.8 GiB` 后，若走主机内存卸载，3 个引擎进程必须争抢**同一根物理 PCIe 4.0 x16 总线（`~22 GB/s` 物理上限）**；而 `HayateLLM` 将全卡 48 个 32K 租户 **100% 常驻显存**：

| 单卡三模型混部方案（1× A100 80GB） | 整卡峰值显存 | 额外占用主机内存 | 各实例耗时（Qwen-A / Qwen-B / Llama-C） | 整卡并发总耗时 | 整卡聚合吞吐 | `HayateLLM` 领先倍数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM v0.3.1`（全卡 48 租户常驻 HBM）** | **76,048 MiB** | **`0 GB`** | **30.18s / 30.23s / 28.93s** | **30.33s** | **405.2 tok/s** | — |
| `Official vLLM 0.35.0 FP8 + LMCache 0.5.9` *(预热)* | 71,517 MiB | `240 GiB` | 99.08s / 99.05s / 76.93s | 99.12s | 124.0 tok/s | **快 3.27×** |
| `Official vLLM 0.35.0 FP8 + Native V1 Offload` *(预热)* | 72,102 MiB | `192 GiB` | 104.76s / 105.27s / 104.48s | 112.31s | 109.4 tok/s | **快 3.70×** |
| `Official SGLang 1.0.1 FP8 + Kernel HiCache` *(预热)* | 72,668 MiB | `192 GB` | 114.15s / 114.10s / 113.32s | 114.44s | 107.4 tok/s | **快 3.77×** |
| `Official SGLang 1.0.1 FP8` *(纯 GPU)* | 72,106 MiB | `0 GB` | 505.23s / 505.23s / 487.91s | 505.33s | 24.3 tok/s | **快 16.67×** |
| `Official vLLM 0.35.0 FP8` *(纯 GPU)* | 71,716 MiB | `0 GB` | 517.37s / 517.39s / 492.66s | 517.49s | 23.7 tok/s | **快 17.10×** |

> **物理带宽铁律验证**：可以看到无论采用多进程 CUDA-IPC（`LMCache 0.5.9`）、异步 DMA（`vLLM 0.35.0 OffloadingConnector`）还是 UVA 核级直拷（`SGLang 1.0.1 Kernel HiCache`），三套顶级主机内存卸载引擎在同卡三模型混部下全部撞上**同一堵物理 PCIe 4.0 x16 带宽墙（`107.4–124.0 tok/s`，搬运 `96 × 2.25 GiB` 耗时 `99–114s`）**；而 `HayateLLM` 全程运行在 `1,555–2,039 GB/s` 显存内（`405.2 tok/s`）。

### 3. 真实开源线上变长轨迹与自然语言语料实测（`Mooncake FAST'25` + `THUDM/LongBench` + `ShareGPT`，自然 `<eos>`）

为彻底消除“固定 32K 长度 + 固定吐词长度”评测偏差，我们直接使用**五组真实开源变长工作负载**（输入长度横跨 `98 ~ 32,128` 词元，`LongBench` + `ShareGPT` 开启 `ignore_eos=False` 自然 `<eos>` 结束并计算官方 `LongBench` QA F1）：
- **Suite 1（`Mooncake FAST'25` 原生连续 `toolagent_trace`）**：前 512 条未改动线上 Agent 请求（`892 ~ 29,265` 词，中位 `6,453`，`30.1% < 4K`）。
- **Suite 2（`Mooncake FAST'25` 多轮 `conversation_trace` + `25% ShareGPT`）**：按真实时间戳排序的长会话与冷启动请求穿插 `<2.2K` 人类短对话（512 条，`98 ~ 32,128` 词，中位 `12,287`）。
- **Suite 3（未爆 FP8 显存边界：`LongBench` 64 篇真实变长文档 + `ShareGPT`）**：64 篇真实问答长文（`7,595 ~ 17,785` 词，共 `65.8 万` 唯一词元 = `~44 GiB` FP8 KV < `58 GiB` 显存池），4 波次共 `340` 请求，自然 `<eos>` + 官方 QA F1。
- **Suite 4（超 80GB 显存容量：`LongBench` 128 篇真实变长文档 + `ShareGPT`）**：横跨 `hotpotqa` / `musique` / `2wikimqa` / `multifieldqa_en` / `qasper` 的 128 篇真实长文（`10,561 ~ 21,897` 词，**`190.5 万` 唯一词元 = `130.8 GiB` FP8 KV > 80GB 显存 `2.25×`**），4 波次 `640` 请求（短答案平均仅 `~24` 词），**100% 从零冷启动并将在线 SVD 编译耗时全额计入总时间**。
- **Suite 5（单卡 `3× 8B` 多模型混部跑真实变长 `LongBench` + `ShareGPT`）**：单张 80GB A100 同时混部 `2× Qwen3-8B + 1× Meta-Llama-3.1-8B-Instruct`，承载 **72 篇真实变长 `LongBench` 文档（`10,970 ~ 21,309` 词，共 `102.2 万` 真实词元）** + `ShareGPT` 短对话（`168` 并发请求，`max_tokens=128` 自然 `<eos>`，由真实模型 KV 经免前向 SVD 编译常驻 HBM）。

| 引擎（`CUDA 13` · 真实变长自然语言负载） | 额外主机内存 | Suite 1 `Mooncake` ToolAgent (`512` 条) | Suite 2 `Mooncake` + `ShareGPT` (`512` 条) | Suite 3 `LongBench` 64 篇 (`<58G` · QA F1) | Suite 4 `LongBench` 128 篇 (`130.8G` KV 超显存)<br>含冷启/编译总耗时 · 热态 W2–4 · 稳态 F1 | Suite 5 单卡 `3× 8B` 混部真实 `LongBench` (`72` 篇)<br>整卡并发耗时（聚合 `tok/s`） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM v0.3.1`（`2-Hit` 抗扫描过滤）** | **`0 GB`** | `353.6s` (`94.0 tok/s`)<br>*(比 1-Hit **快 `2.08×`**)* | `858.3s` (`57.1 tok/s`) | `318.4s` · F1 `47.3 / 43.3` | `722.0s` · 稳态 W3–4 `67.4s` (`189.1 tok/s`) · F1 **`44.78`** | **`60.09s` (`357.8 tok/s`)** |
| **`HayateLLM v0.3.1`（`1-Hit` 首次驱逐即压）** | **`0 GB`** | `736.7s` (`45.1 tok/s`) | `1,105.4s` (`44.3 tok/s`) | `257.1s` · 热态 `48.3s` · F1 `48.5 / 43.0` | **`553.9s`** *(含 241.9s SVD)* · 热态 **`104.5s`** (`66.1s` W3–4) · F1 **`44.78`** | *(常驻 L0 同为 `60.09s`)* |
| `vLLM 0.35.0 FP8 + LMCache 0.5.9` *(IPC)* | `240 GiB` | `256.9s` (`129.4`) | `267.7s` (`183.0`) | `71.8s` · 热态 `11.9s` · F1 `49.2 / 44.1` | **`218.7s`** · 热态 **`31.4s`** (`553.4 tok/s`) · F1 `49.23` | `68.32s` (`314.8 tok/s`, 我方**快 `1.14×`**) |
| `vLLM 0.35.0 FP8 + Native V1 Offload` | `192–240 GiB` | **`254.4s` (`130.7`)** | **`265.1s` (`184.8`)** | **`71.4s`** · 热态 **`11.7s`** · F1 `49.0 / 44.4` | `224.8s` · 热态 `38.6s` (`445.6 tok/s`) · F1 `49.23` | `72.52s` (`296.5 tok/s`, 我方**快 `1.21×`**) |
| `SGLang 1.0.1 FP8 + Kernel HiCache` | `192–240 GB` | `272.5s` (`122.0`) | `282.3s` (`173.5`) | `74.7s` · 热态 `13.0s` · F1 `48.7 / 43.8` | `234.1s` · 热态 `37.4s` (`464.7 tok/s`) · F1 `45.96` | `79.97s` (`268.9 tok/s`, 我方**快 `1.33×`**) |
| `vLLM 0.35.0 FP8` *(纯 GPU)* | `0 GB` | `268.4s` (`123.9`) | `271.7s` (`180.3`) | `72.1s` · 热态 **`11.7s`** · F1 `49.2 / 44.4` | `793.2s` · 热态 `603.2s` (`28.6 tok/s`) · F1 `49.23` | `266.76s` (`80.6 tok/s`, 我方**快 `4.44×`**) |
| `SGLang 1.0.1 FP8` *(纯 GPU)* | `0 GB` | `279.0s` (`119.2`) | `281.2s` (`174.2`) | `72.5s` · 热态 `11.9s` · F1 `48.7 / 43.8` | `741.9s` · 热态 `547.2s` (`31.7 tok/s`) · F1 `47.35` | `292.21s` (`73.6 tok/s`, 我方**快 `4.86×`**) |

> **真实变长流量客观分界线（不报喜不报忧）**：
> 1. **活跃工作集未超出 `58 GiB` FP8 显存池时（Suites 1–3）**：`Mooncake` 真实线上轨迹的相邻轮次时间间隔很近、且 64 篇 `LongBench`（`44 GiB` FP8 KV）完全装进显存不触发淘汰，此时原生 `FP8` 前缀缓存直接命中最快（领先 `1.28×–3.24×`）；而我们的 **C++17 `2-Hit` 抗扫描幽灵过滤器**在 `Mooncake` 上把无效单次 `K=1` SVD 编译砍掉 **`15.6×`（`401.7s → 25.8s`，提速 `2.08×`）**。
> 2. **真实变长文档超出单卡 80GB 显存且不配百 GB 主机内存时（Suite 4，`130.8 GiB` FP8 KV，`0 GB` 内存卸载）**：哪怕**从零冷启动并背上全部 `241.9s` 在线 SVD 编译费**，`HayateLLM`（总耗时 `553.9s`，热态 `104.5s` / 稳态 `66.1s`）依然比纯 GPU 版 `vLLM 0.35.0` 和 `SGLang 1.0.1` **端到端快 `1.34×–1.43×`、多轮热态复用快 `5.24×–5.90×`**；若单模型独占 `240 GiB` 主机内存且仅做 `K=4` 极短答案（`~24` 词）问答，则 `LMCache 0.5.9` / `HiCache` 内存 DMA 更快（热态 `31.4–38.6s`）。
> 3. **单卡混部 3 个 8B 模型承载真实变长 `LongBench` + `ShareGPT` 时（Suite 5，72 篇真实长文，自然 `<eos>`）**：`HayateLLM`（**`0 GB` 主机内存，`357.8 tok/s`**）同时击败配齐 `192–240 GB` 主机内存的 **`LMCache 0.5.9`、`vLLM Native Offload`、`SGLang Kernel HiCache`（快 `1.14×–1.33×`）** 与纯 GPU 基线（**快 `4.44×–4.86×`**）。

---

## 何时不要使用潜空间/参数化权重缓存（逆风与诚实负结果披露）

为了杜绝“只挑顺风局测试”，我们直接拿最新 `vLLM 0.35.0 (+ LMCache 0.5.9)` 与 `SGLang 1.0.1 (+ Kernel HiCache)` 实测了对本方案**最不利**的逆风场景（[2026-12 SOTA 对决回执](artifacts/hierarchical_cache_v1/sota_vllm035_sglang101_showdown.json) · [早期逆风审计](artifacts/hierarchical_cache_v1/adversarial-hicache-coldstart-short1k-and-entropy-report.json)）：

1. **只问 1 次就扔的纯冷启动长文档（`K = 1` 零复用）—— 严禁盲目同步编译**：
   - 32 个全新 32K 租户从零冷启动，把全部免前向 SVD 归档耗时（`91.29s`，折合 **`2.85s`/租户**）100% 计入前台总耗时：
   - **`K = 1`（问 1 次即丢弃）**：若强行同步编译全部文档，总耗时 `235.74s`，比 `vLLM 0.35.0`（纯 GPU `156.88s` / `LMCache 0.5.9` `139.17s`）**慢 `1.50×–1.69×`（净亏）**；而按惰性 `L1` 策略对未淘汰单次请求不编译则为 **`144.45s`**（反超纯 GPU `vLLM 0.35.0` 的 `156.88s`）。
   - **完整冷启动含编译累计耗时曲线（32 个 32K 租户）**：
     - **`K = 1`**：`vLLM 0.35 + LMCache 0.5.9` **`139.2s`** · `SGLang 1.0.1 Kernel HiCache` `142.1s` · `vLLM 0.35 纯 GPU` `156.9s` < `HayateLLM (含编译)` `235.7s` *(同步强编亏；惰性 L1 `144.5s`)*
     - **`K = 2`（第 1 次追问）**：**`HayateLLM`（`266.2s`，含 100% 编译费）正式反超纯 GPU `vLLM 0.35.0 FP8`（`301.9s`，快 `1.13×`）！**（`LMCache 0.5.9` `151.3s`，`SGLang 1.0.1 HiCache` `155.0s`）
     - **`K = 4`**：`HayateLLM` **`300.5s`** vs `vLLM 0.35.0 FP8` **`627.9s`（快 `2.09×`）**（`SGLang 1.0.1 HiCache` `184.0s`，`LMCache 0.5.9` `205.1s`）
     - **`K = 8`**：`HayateLLM` **`369.2s`** vs `vLLM 0.35.0 FP8` **`1,222.4s`（快 `3.31×`）**（`SGLang 1.0.1 HiCache` `242.0s`，`LMCache 0.5.9` `253.0s`）
   - *工程选型准则*：如果单机只跑 1 个模型、主机富裕几百 GB 内存且会话很短（`K <= 8`），直接用 `Kernel HiCache` / `LMCache 0.5.9` 内存 DMA 无需付 `2.85s` SVD 归档费；`HayateLLM` 的核心主战场是**多轮常驻长记忆/共享知识库（零主机内存膨胀）、高密度云卡以及单卡多模型混部**。
2. **短上下文场景（`<= 2K–4K` tokens）—— 直接走原生 `L1` 分页 KV**：
   - 在 `128` 租户 × `1,024` 词短对话（256 条并发请求，全部装进显存）下，`vLLM 0.35.0 FP8` / `SGLang 1.0.1 FP8` 相比 `HayateLLM` 原生 BF16 `L1` KV 领先约 `10%–14%`（64 词输出 `1,698.5` / `1,636.9` vs `1,490.9 tok/s`；128 词输出 `4,435.4` / `4,262.9` vs `3,889.5 tok/s`）；若在 `1K` 短句上强开 `rank=384` 薄目录投影则会慢 `1.80×–2.20×`。因此引擎默认强制设定 `min_archive_tokens >= 4096`。
3. **精确信息损失账单与 `FP8` 同级无损边界**（[精确信息损失报告](artifacts/hierarchical_cache_v1/quantitative-information-loss-and-fp8-parity-report.json) · [三关全自动守门员报告](artifacts/hierarchical_cache_v1/three-stage-compressibility-gatekeeper-report.json)）：
   - 对零冗余随机字符串强行单字典极限压缩必然有损（`16K` 随机密码账本压 `33.5×` 至 `r=192` 仅 `23/48`，抠回被砍维度 Top `3%` 极值 `L+S` 可拉回 `40/48 = 83.3%`；`23.3K` 40 药临床手册不切段硬压 `18×` 掉至 `11/40`）。
   - 通过内置**三关全自动可压缩性守门员**（[`compressibility_gatekeeper.py`](tinyvllm/lora/compressibility_gatekeeper.py)：第一关 Prefill 词元自信息熵 $-\log_2 P(x_t|x_{<t})$ 分流 -> 第二关 SVD 奇异值能量谱自动切段 -> 第三关 微探针 KL 散度超标跳闸回退 `L1`），`HayateLLM` 给出清晰的**三档压缩率-失真曲线**，并在 **`~4×` 压缩（省 `75%` 显存，仅占 `FP8 KV` 一半显存）** 档位达到与工业界 `FP8 E4M3 KV` 完全一致的工程无损表现：

| 压缩档位（`Qwen3-8B` · A100 实测） | 压缩倍数（省显存） | 240行纯随机12位密钥（`16K`, `N=48`）<br>KL 损失 · 逐词一致率 · 密码全对 | 40章临床给药规范（`23.3K`, `N=40`）<br>KL 损失 · 整句一致 · 剂量全对 |
| :--- | :---: | :---: | :---: |
| **`Full BF16 KV`（不压缩原版）** | `1.00×` (`0%`) | `0.000 bits/tok` · `100.0%` · **`47/48 (97.9%)`** | `0.000 bits/tok` · `40/40` · **`35/40 (87.5%)`** |
| **`Official FP8 E4M3 KV`（工业标尺）** | `2.00×` (`-50.0%`) | `0.037 bits/tok` · `98.09%` · **`47/48 (97.9%)`** | `0.038 bits/tok` · `39/40` · **`34/40 (85.0%)`** |
| **`HayateLLM` 无损高精档 (`G=2, seg=2048, r=512`)** | **`3.98×` (`-74.9%`)** | **`0.040 bits/tok` · `98.09%` · `47/48 (97.9%)`** | **`0.110 bits/tok` · `39/40` · `36/40 (90.0%)`** |
| **`HayateLLM` 双弹性均衡档 (`G=4, seg=2048, r=384`)** | **`7.05×` (`-85.8%`)** | `0.200 bits/tok` · `92.16%` · `44–46/48` | `0.514 bits/tok` · `36/40` · **`34/40 (85.0%)`** |
| **`HayateLLM` 极密百租户档 (`G=4, single, r=384`)** | **`16.9–18.0×` (`-94.4%`)** | `0.466 bits/tok` · `93.86%` · `43/48 (89.6%)` | *第二关检出能量 `90.1% < 92%` 自动切段拦截* |

4. **首字延时 `TTFT` 与每词间隔 `TPOT` 分水岭：单人独占（`B = 1`）vs 多租户并发（`B = 32+`）**（[2026-12 SOTA 延时回执](artifacts/hierarchical_cache_v1/sota_vllm035_sglang101_showdown.json) · [自动换挡回执](artifacts/hierarchical_cache_v1/auto-gearbox-and-3way-latency-ttft-tpot-report.json)）：
   - 当**仅 1 个用户（`B = 1`）独占整张 80GB A100** 且缓存热驻显存时，我们的 108-SM Split-K 解码核在 `CUDA 13` 下达到 **`17.14 ms/词` `TPOT`**（`54.6 tok/s`，开零显存投机 `94–135 tok/s`），与 `vLLM 0.35.0`（`13.42 ms`）/ `SGLang 1.0.1`（`13.89 ms`）仅差 **`3.7 ms/词`**；
   - 一旦进入**多用户并发（`B = 32+`）**或活跃租户超过 `23` 个，`HayateLLM` 同时消除了纯 GPU 重算卡顿（`65.8–66.6s` 首字）与 `320 GB` 主机内存 PCIe 搬运卡顿（每批 `B = 32` 搬 `72 GiB` 需 `3.2–3.4s` 首字）：

| `32K` 延时与吞吐场景（`Qwen3-8B` · `CUDA 13` · 1× A100 80GB） | 引擎 | 首字延时 `TTFT`（越低越好） | 每词间隔 `TPOT`（越低越好） | 总吞吐 (`tok/s`) | 客观结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`B = 1` 单人独占（热驻 HBM）** | `SGLang 1.0.1` / `vLLM 0.35.0 FP8`<br>**`HayateLLM v0.3.1` (108-SM Split-K)** | **29.6 / 30.7 ms**<br>169.2 ms *(48槽 `127.9ms`)* | **13.89 / 13.42 ms/词**<br>17.14 ms/词 | **71.4 / 73.8**<br>54.6 *(开投机 94–135)* | **对手快 `1.30×`**<br>*(单流带宽过剩，`3.7 ms` 字典投影差)* |
| **`B = 1` 单人提问（>23 活跃租户，淘汰/卸载）** | `SGLang 1.0.1` / `vLLM 0.35.0` *(纯 GPU)*<br>`Kernel HiCache` / `LMCache 0.5.9` / `vLLM Offload` *(+320GB RAM)*<br>**`HayateLLM v0.3.1` (`0 GB` RAM)** | 4,087.4 / 4,145.3 ms<br>**110.5 / 141.6 / 166.0 ms**<br>**169.2 ms** | 13.85 / 13.45 ms/词<br>**13.84 / 13.32 / 13.22 ms**<br>**17.14 ms/词** | 21.9 / 21.9<br>**68.5 / 69.8 / 69.4**<br>**54.6** | **首字比纯 GPU 快 `24.2×–24.5×`**<br>*(以 `0 GB` 内存追平 320GB PCIe 首字)* |
| **`B = 32` 并发（16 租户未爆显存舒适区）** | `SGLang 1.0.1` / `vLLM 0.35.0 FP8`<br>**`HayateLLM v0.3.1`** | **505.9 / 603.2 ms**<br>2,291.6 ms *(48槽 `1,146ms`)* | 89.24 / 78.53 ms/步<br>**64.94 ms/步** | 346.0 / 387.3<br>**388.6** | **`HayateLLM` 并发 `TPOT` 最快 (`64.9ms`)** |
| **`B = 32` 并发（48–128 活跃租户真实并发）** | `SGLang 1.0.1` / `vLLM 0.35.0` *(纯 GPU)*<br>`Kernel HiCache` / `vLLM Offload` / `LMCache 0.5.9` *(+320GB RAM)*<br>**`HayateLLM v0.3.1` (`0 GB` RAM)** | 65,778 / 66,624 ms<br>3,358.2 / 3,425.5 / 3,218.0 ms<br>**2,258.3 ms** | 92.18 / 87.21 ms/步<br>89.22 / 83.43 / 72.75 ms<br>**97.83 ms/步** | 52.9 / 52.7<br>278.9 / 292.1 / **328.8**<br>279.0 *(**`444.2`** @ B=128)* | **首字比纯 GPU 快 `29.5×`；**<br>**比 320GB 内存卸载快 `1.42×–1.52×`** |

5. **模型架构与硬件代际边界（`70B+ GQA` vs `DeepSeek MLA`、`A100` vs `H100 / RDMA` 内存池）**：
   - **主流 `GQA` 大模型更刚需，但原生 `MLA` 红利缩水**：在 80 层 `Qwen2.5-72B` 等 GQA 大模型上，单条 32K BF16/FP8 KV 高达 `10 GiB / 5 GiB`（比 8B 膨胀 `2.2×`），`TP=4` 零额外通信薄目录与参数化缓存在大模型多租户场景收益更显著（`BBH` 同批快 `4.02×`）；反之，像 `DeepSeek-V2/V3` 这类预训练阶段已将 KV 压入 `512` 维潜向量的 `MLA` 架构，事后 SVD 的额外压缩空间会收窄至 `~1.5×–2×`。
   - **硬件代际**：当前 GPU 实测均基于 `NVIDIA A100 80GB PCIe`（PCIe 4.0）；在具备原生 FP8 Tensor Core、PCIe 5.0 或专属 TB 级 RDMA 远端内存池（如 `Mooncake`）的 `H100 SXM` 集群上，低复用（`K <= 5`）场景下原生 FP8 / RDMA 卸载与本方案的差距会相应收窄。

---

## Quickstart（快速开始）

```bash
pip install -e .

# 1. 启动前后端分离多进程 OpenAI HTTP/SSE 流式服务（自动开启高水位后台零停顿 L1->L2->L0 驱逐归档）
# 1. 启动多进程分离 OpenAI 兼容 HTTP/SSE 服务（--windowed-pure-weight 开启纯权重；--auto-tiered-hybrid 开启薄目录->纯权重按热度自动升档）
hayate-serve --model Qwen/Qwen3-8B --port 8000 --multiprocess-engine --latent-slots 32 --enable-auto-l1-archiver --windowed-pure-weight
hayate-serve --model Qwen/Qwen3-8B --port 8000 --multiprocess-engine --latent-slots 16 --enable-auto-l1-archiver --auto-tiered-hybrid --l3-cache-dir ./l3_cache

# 2. 运行四合一离线演示（基础生成 | JSON Schema 位掩码 + 投机 | v0.4 按窗口纯权重自动归档 | 薄目录归档）
python example.py --model Qwen/Qwen3-8B --demo basic
python example.py --model Qwen/Qwen3-8B --demo json-speculative
python example.py --model Qwen/Qwen3-8B --demo windowed-pure-weight
python example.py --model Qwen/Qwen3-8B --demo latent-archive
```

---

## Spotlight — 架构与信息论边界

引擎按上下文结构密度（`classify_context_route`）自动将长前缀分流至两类互补槽位池，并与原生 `L1` Paged KV 协同：
- **推理范式与多轮改口会话 → 固定秩 $O(1)$ 时序参数化缓存（`L0–L3` Prefix-to-LoRA）**：支持 $O(1)$ 多槽位静态图算子、在线几何扩秩（`r = 4 → 8 → 16 → 32`）、因果时序分片门控（7 道中途改口 `0/7 → 7/7`，`LongMemEval` 全集 `67.9%` vs RAG `37.2%`）以及 `0.00 ms` 暴露延迟的纯硬件 Copy-Engine 前瞻换页；在 `Qwen2.5-72B` `TP=4` 下 `0` 额外 `all_reduce`。
- **高密度数字手册、长篇论文与多轮工程文档 → 免解压 `INT8` 分页薄目录 + 双弹性权重字典池（`PagedSharedLatentDirectoryPool`）**：将 `RoPE(-T)` 预折叠进各段字典权重 $W_K, W_V$，显存仅驻留 1 字节 `INT8` 分页坐标块 $Z_K, Z_V$（`32K` 压缩 `18.8×`），通过按层组缓存 cuBLAS + 单趟在线 Softmax Prefill 与 Ragged Split-K `INT8` Triton 解码核在 `CUDA Graph` 内直查；流式追加新段仅需 `~55 ms` 旋转旧字典。
- **跨入自进化的信息论边界**：单段纯压缩受数据处理不等式约束（上限 `<=` 原文 Full KV）；唯有引入 **`Pass@K` 沙箱验真筛选** 或 **超窗口持续经验累积** 注入额外信息比特时，参数化权重才能突破单次长提示词上限。

[C++17 原生调度与分块预填充](tinyvllm/csrc/hayate_fast_scheduler.cpp) ·
[原生 Qwen3-MoE 与 FP8 加载](tinyvllm/models/qwen3_moe.py) ·
[在线流式引擎与 OpenAI 服务](tinyvllm/entrypoints/openai_server.py) ·
[TP 多卡免前向驱逐归档器](tinyvllm/lora/l1_eviction_archiver.py) ·
[三关全自动守门员](tinyvllm/lora/compressibility_gatekeeper.py) ·
[多槽位 LoRA 池](tinyvllm/lora/prefix_lora_manager.py) ·
[分页薄目录与流式增量更新](tinyvllm/lora/latent_index_weight_cache.py) ·
[分级缓存与前瞻换页](tinyvllm/lora/hierarchical_cache.py) ·
[研究演进全档案 (Stages 1–12)](docs/research_chronicle/2026-12-09-thought-evolution-and-continuation-handoff.md) ·
[引擎对决与守门员记录 (Stages 13–28)](docs/research_chronicle/2026-12-18-stages-13-to-26-engine-showdown-gatekeeper-and-lossless-chronicle.md) ·
[v0.4 按窗口纯权重演进与严苛审计 (Stages 29–35)](docs/research_chronicle/2026-12-28-stages-29-to-35-pure-weight-windowed-exp-field-chronicle.md)

---

## 历史与专项基准总表

| 实验 | 工作负载 | 对照与结果 |
| :--- | :--- | :--- |
| **单卡 80GB 满载百租户 + 最新 SOTA 对决 & 同卡三模型混部** | Qwen3-8B & Llama-3.1-8B · 1× A100 80GB (`CUDA 13`) | **常驻 128 个 32K 租户（410 万词，`0 GB` 主机内存）**：48 租户 **`444.2 / 535.6 tok/s`**（快纯 GPU `vLLM 0.35.0` / `SGLang 1.0.1` **`14.0×`**，快 `320GB` `LMCache 0.5.9` / `vLLM Native Offload` / `SGLang Kernel HiCache` **`1.23× ~ 1.50×`**）；**同卡 3×8B 模型混部**：**`405.2 tok/s`**（快三套主机内存卸载 **`3.27× ~ 3.77×`**、快纯 GPU **`16.7× ~ 17.1×`**） |
| **55% 等显存三方同台 & 在线 SSE 流式** | Qwen3-8B & Llama-3.1-8B · A100 55% 显存 · 8/16 租户 32K + 128 并发 SSE | **全格子胜出**：Qwen3-8B 8 租户 **`516.7 / 515.9 tok/s`**（超 `vLLM 0.26.0 FP8` `170.8 / 487.8` 与 `SGLang FP8` `98.8 / 398.3`），Llama-3.1-8B **`560.3 / 561.6 tok/s`**；多进程分离 128 并发 SSE **`429.7 tok/s`**（中位 `TTFT −21.4%`） |
| **`4× A100` 原生 `TP=4` C++17 + 图内 Philox 随机采样** | Qwen3-8B · 4× A100 80GB · `temp=0.7, top_p=0.9, top_k=50` | 冷启建图 **`25.21s`**，纯解码 **`887.5 tok/s`**，32K 端到端 **`808.3 tok/s`**（开随机采样 **`804.7 tok/s`**） |
| **JSON Schema 位掩码解码 & C++17 零显存投机** | Qwen3-8B · 32 例临床抽取 + `B=1` 代码重构 & 32K `L0` 引用 | 合规率与精确提取 **`32/32 = 100%`**，吞吐 **`1,995.7 tok/s`**（略超 `SGLang XGrammar` `1,983.4`）；`K=5` 零显存投机 **`1.64×`**（32K `L0` 引用快 **`1.88×`**） |
| **双模型公开 LongBench (`N=630`) & 拒答幻觉审计** | Qwen3-8B & Llama-3.1-8B · 四类任务 | Llama-3.1 问答 **`50.09`** vs Full KV `50.33`（**`99.5%`** 保留）；多跳 `hotpotqa` (`N=200`) **`59.47`** vs Full KV `59.34`（超 `BGE-large` `53.43` 与 `SnapKV-20%` `47.47`）；`gov_report` 长摘要 **`21.35`** vs `21.47`；无解拒答 **`0%` 额外幻觉** |
| **32K 全深度 `N=100` 与医/法 `N=200` 查表** | Qwen3-8B · 32.1K 百科 (`N=100`) & 医/法 (`N=200`) | 4 段双弹性 **`66.0% (66/100)`** 打平 Full KV **`66.0%`**（中段密码针尖 **`20/20 = 100%`** vs `SnapKV-10%` `0/20`）；法律 `N=200` **`83.5%`** vs Full KV `83.0%`（快 `2.31×`） |
| **跨 121× 尺度多卡服务 & 公开 `LongMemEval` (`N=78`)** | Qwen3-30B-A3B / Qwen2.5-72B (`TP=4`) / Llama-3.1-8B | `72.7B` `TP=4` **`77.5%`** vs Full KV `79.2%`（同批快 **`4.02×`**）；`LongMemEval` 全集最新态 **`67.9%`** vs RAG `37.2%`（首会话保留 **`70.0%`** vs 衰减 LoRA `10.0%`） |

相关早期专项记录：[Decode Burst 审计](docs/superpowers/audits/2026-08-24-context-gated-elastic-exact-burst-audit.md) · [KV 稀疏 Attention](docs/kv-sparse-attention.md) · [Qwen3-8B 量化工程日志](docs/qwen3-8b-fixes.md) · [Prefix-to-LoRA 边界与负结果](experiments/lora_necessity/20261125-hybrid-mlp-and-kv-serving-results.md) · [六大边界闭环](experiments/cross_domain_prefix_lora/20261126-six-vulnerabilities-resolution-report.md) · [全流程实验编年史](docs/2026-11-29-parametric-cache-full-experiment-chronicle.md) · [Cohort Burst 失败复盘](artifacts/slo_cohort_burst/20260914-canonical-960fde15-r1/final_bundle/report.md) · [推测解码阶段审计](docs/superpowers/audits/2026-08-16-phase1-completion-audit.md)

## License

Apache License 2.0 — 详见 [`LICENSE`](LICENSE)。
