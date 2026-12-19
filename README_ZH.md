# HayateLLM（中文文档）

[![CI](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/EchoHayate/HayateLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-PyTorch_%7C_C%2B%2B17_%7C_Triton-059669.svg)](tinyvllm/)

**[English](README.md) | [简体中文](README_ZH.md)**

HayateLLM 是一个用 **PyTorch、C++17 和 Triton** 构建的高性能 LLM 推理引擎（起步参考 [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)），核心围绕**双模态分级参数化与潜空间权重缓存**（`L0–L3` 时序 Prefix-to-LoRA + 免解压 `INT8` 分页薄目录权重池）。

不同于传统推理引擎为每个 32K 长上下文用户常驻数 GiB 原始 KV Cache、或频繁通过 PCIe 总线从主机内存搬运数 GiB 块数据，HayateLLM 在 `L1` 分页 KV 驱逐时**免额外模型前向（Zero-Forward）**直接将其压缩为约 **`~250 MiB` 常驻显存的 `INT8` 薄目录 + 逐层权重字典**（服务期占用 **`0 GB` 主机内存**、`0` PCIe 搬运），把节省下来的显存直接转化为**单卡 5.6×–11.6× 的常驻租户容量**与**同卡多大模型混部吞吐**。

---

## Headline Showdown — 单张 80GB A100 满载对决 `vLLM 0.26.0` 与 `SGLang`（含 `320 GB` 主机内存卸载基线）

在同一张物理 **NVIDIA A100-PCIE-80GB** 上将各家显存全部打满（`88%–95%` `nvidia-smi` 实测占用），同时对比 **纯 GPU 模式** 与 **开启 `320 GB` 主机内存卸载且 100% 预热进内存的最强基线**（`SGLang HiCache` 与 `vLLM 0.26.0 Native CPU Offload`）：
实测回执与复现脚本：[满卡与混部回执 JSON](artifacts/hierarchical_cache_v1/full-80gb-card-saturation-and-3model-colocation-report.json) · [HiCache 与逆风对抗审计 JSON](artifacts/hierarchical_cache_v1/adversarial-hicache-coldstart-short1k-and-entropy-report.json) · [满卡压测脚本](experiments/hierarchical_cache_bench/full_80gb_card_saturation_showdown.py) · [逆风对抗脚本](experiments/hierarchical_cache_bench/adversarial_hicache_coldstart_and_negative_suite.py)

### 1. 单模型把 80GB 整卡打满：单卡常驻 **128 个 32K 租户（410 万词）**（`Qwen3-8B`，`B=128`，输出 `16,384` 词）

| 引擎（整卡 ~91%–95% 显存满载） | 实测显存 (`nvidia-smi`) | 额外占用主机内存 | 单卡 HBM 常驻 32K 租户 | 16 租户穿插 / 分组 (`tok/s`) | 48 租户穿插 / 分组 (`tok/s`) | 128 独立 32K 租户 (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM`（常驻 L0 薄目录 + 权重字典）** | **77,629 MiB** | **`0 GB`** | **128 个（410 万词）** | **529.7** / 538.2 | **401.6** / 331.2 | 250.3 (`65.5s`) |
| `Official SGLang (FP8) + HiCache` *(100% 预热进内存)* | 75,961 MiB | `320 GB` | HBM ~22 个 (+RAM) | — | 229.1 / **401.4** | **272.1** (`60.2s`) |
| `Official vLLM 0.26.0 (FP8) + Native CPU Offload` *(预热)* | 77,103 MiB | `320 GiB` | HBM ~23 个 (+RAM) | — | 88.3 / 206.2 | 144.4 (`113.5s`) |
| `Official vLLM 0.26.0 (FP8, 纯 GPU)` | 75,969 MiB | `0 GB` | ~23 个（75 万词） | 518.5 / **538.8** | 32.6 / 70.9 | 28.9 (`567.6s`) |
| `Official SGLang (FP8, 纯 GPU)` | 76,733 MiB | `0 GB` | ~22 个（72 万词） | 460.1 / 464.1 | 27.9 / 47.2 | 24.7 (`663.5s`) |
| `Official vLLM 0.26.0 (BF16, 纯 GPU)` | 74,727 MiB | `0 GB` | ~11 个（37 万词） | 27.4 / 137.0 | 27.3 / 65.1 | 27.3 (`599.9s`) |

> **核心结论**：在没有每张卡额外配 300GB 主机内存的标准云容器/多卡节点上（注：8 卡 A100 节点若靠内存卸载装每卡 128 租户需 **`2.4 TB` 主机内存**），`HayateLLM` 吞吐比纯 GPU `vLLM/SGLang FP8` 快 **8.66× ~ 14.71×**；即便给对手开满 **320 GB 预热主机内存**，`HayateLLM`（**`0 GB` 主机内存、`0` PCIe 搬运**）在真实多用户随机穿插（48 租户）下仍比 `SGLang HiCache` 快 **1.75×**、比 `vLLM CPU Offload` 快 **4.55×**（而在人工按同租户排好队的分组批或单轮预热 DMA 下，独占 PCIe 的 `SGLang HiCache` 快 `1.09×–1.21×`）。

### 2. 同一张 80GB A100 同时塞进 **3 个独立 8B 大模型**混部（`2× Qwen3-8B + 1× Llama-3.1-8B`，48 个 32K 租户、96 并发）

3 份 8B 底座权重占去 `~45.6 GiB` 后，若走主机内存卸载，3 个引擎进程会同时争抢同一根 PCIe 4.0 x16 总线带宽；而 `HayateLLM` 将全卡 48 个 32K 租户 **100% 常驻显存**：

| 单卡三模型混部方案（1× A100 80GB） | 整卡峰值显存 | 额外占用主机内存 | 各实例耗时（Qwen-A / Qwen-B / Llama-C） | 整卡并发总耗时 | 整卡聚合吞吐 | `HayateLLM` 领先倍数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`HayateLLM`（全卡 48 租户常驻 HBM）** | **76,830 MiB** | **`0 GB`** | **34.62s / 34.62s / 33.09s** | **34.70s** | **354.2 tok/s** | — |
| `Official SGLang FP8 + HiCache` *(预热进内存)* | 71,510 MiB | `192 GB` | 116.71s / 116.68s / 116.09s | 116.76s | 105.2 tok/s | **快 3.37×** |
| `Official vLLM 0.26.0 FP8` *(纯 GPU)* | 72,140 MiB | `0 GB` | 501.68s / 501.68s / 481.78s | 501.72s | 24.5 tok/s | **快 14.46×** |
| `Official SGLang FP8` *(纯 GPU)* | 75,186 MiB | `0 GB` | 570.15s / 570.10s / 547.73s | 570.19s | 21.6 tok/s | **快 16.40×** |

---

## 何时不要使用潜空间/参数化权重缓存（逆风与诚实负结果披露）

为了杜绝“只挑顺风局测试”，我们专门在 A100 上实测了对本方案**最不利**的四类逆风场景（[原始对抗回执 JSON](artifacts/hierarchical_cache_v1/adversarial-hicache-coldstart-short1k-and-entropy-report.json)）：

1. **只问 1 次就扔的纯冷启动长文档（`K = 1` 零复用）—— 严禁盲目同步编译**：
   - 32 个全新 32K 租户从零冷启动，把全部免前向 SVD 归档耗时（`99.34s`，折合 `3.10s`/租户）100% 计入前台总耗时：
   - **`K = 1`（问 1 次即丢弃）**：若强行同步编译全部文档，总耗时 `244.67s`，比纯 GPU `vLLM 0.26.0 FP8`（`139.78s`）**慢 `1.75×`（净亏）**；而按惰性 `L1` 策略对未淘汰单次请求不编译则为 `145.33s`（基本打平）。
   - **完整冷启动含编译累计耗时曲线（32 个 32K 租户）**：
     - **`K = 1`**：`vLLM FP8` **`139.8s`** < `SGLang HiCache (160GB RAM)` `177.5s` < `HayateLLM (含编译)` `244.7s` *(亏)*
     - **`K = 2`（第 1 次追问）**：**`HayateLLM`（`280.0s`，含全部编译费）正式反超纯 GPU `vLLM FP8`（`283.6s`）！**（`SGLang HiCache` `192.9s`）
     - **`K = 4`**：`HayateLLM` **`325.5s`** vs `vLLM FP8` **`592.1s`（快 `1.82×`）**（`SGLang HiCache` `223.9s`）
     - **`K = 8`**：`HayateLLM` **`416.6s`** vs `vLLM FP8` **`1,202.5s`（快 `2.89×`）**（`SGLang HiCache` `285.5s`）
   - *工程选型准则*：如果单机只跑 1 个模型、主机富裕几百 GB 内存且对话轮数较少（`K <= 8`），直接用 `SGLang HiCache` 主机内存 DMA 无需付 SVD 编译费；`HayateLLM` 的核心主战场是**多轮常驻长记忆/共享知识库（无需耗费 TB 级主机内存）、高密度容器以及单卡多模型混部**。
2. **短上下文场景（`<= 2K–4K` tokens）—— 直接走原生 `L1` 分页 KV**：
   - 在 `128` 租户 × `1,024` 词短对话（256 条并发请求，总 KV 仅 `9.4 GiB`，各引擎 100% 装进显存）下，`vLLM 0.26.0 FP8` 达 **`4,435.4 tok/s`**，`SGLang FP8` 达 **`4,262.9 tok/s`**，`HayateLLM` 原生 BF16 `L1` KV 达 **`3,889.5 tok/s`**；若在 `1K` 短句上强开 `rank=384` 薄目录投影，反而跌至 **`2,156.9 tok/s`（慢 `1.80×`）**。因此引擎默认强制要求 `min_archive_tokens >= 4096`。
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

4. **首字延时 `TTFT` 与每词间隔 `TPOT` 分水岭：单人独占（`B = 1`）vs 多租户并发（`B = 32+`）**（[三方延时与自动换挡回执](artifacts/hierarchical_cache_v1/auto-gearbox-and-3way-latency-ttft-tpot-report.json)）：
   - 当**仅 1 个用户（`B = 1`）独占整张 80GB A100** 且缓存刚好热驻显存时，A100 的 `2,039 GB/s` 带宽严重过剩；经过 128 块细粒度 Split-K 打满 108 个 SM + 跨层 L2 热暂存复用（`24.01 → 18.26 ms/词`）后，每层字典投影相比高度融合的 `FlashInfer FP8` 仍多花约 `~4.6 ms/词`（`18.26 ms` vs `13.65 ms`）；
   - 一旦进入**多用户并发（`B = 32+`）**（显存带宽成为瓶颈）或活跃租户超过 `23` 个触发换出，`HayateLLM` 在 **`TTFT`、`TPOT` 与总吞吐上全面反超**：

| `32K` 延时与吞吐场景（`Qwen3-8B` · 1× A100 80GB） | 引擎 | 首字延时 `TTFT`（越低越好） | 每词间隔 `TPOT`（越低越好） | 总吞吐 (`tok/s`) | 客观结论 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`B = 1` 单人独占（热驻 HBM）** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM` (108-SM Split-K)** | **47.7 / 57.1 ms**<br>127.9 ms | **13.75 / 13.65 ms/词**<br>18.26 ms/词 | **71.4 / 71.5**<br>52.3 *(开投机 94–135)* | **对手快 `1.34×`**<br>*(单流带宽过剩，`4.6 ms` 字典投影差)* |
| **`B = 1` 单人提问（>23 活跃租户，触发淘汰）** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM`** | 5,236.5 / 4,126.5 ms<br>**127.9 ms** | —<br>**18.26 ms/词** | 18.3 / 21.8<br>**52.3** | **`HayateLLM` 首字快 `32.3×–41.0×`** |
| **`B = 32` 并发（16 租户未爆显存舒适区）** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM`** | **877.7** / 1,297.1 ms<br>1,146.2 ms | 101.69 / 79.15 ms/步<br>**74.73 ms/步** | 297.0 / 360.9<br>**385.1** | **`HayateLLM` 并发 `TPOT` 与吞吐双赢** |
| **`B = 32` 并发（48 活跃租户真实并发）** | `SGLang FP8` / `vLLM 0.26 FP8`<br>**`HayateLLM`** | 78,118 / 65,875 ms<br>**1,229.3 ms** | —<br>**116.85 ms/步** | 45.2 / 53.2<br>**254.9** *(`B=128` 达 `401.6`)* | **`HayateLLM` 首字快 `53.6×–63.5×`** |

5. **模型架构与硬件代际边界（`70B+ GQA` vs `DeepSeek MLA`、`A100` vs `H100 / RDMA` 内存池）**：
   - **主流 `GQA` 大模型更刚需，但原生 `MLA` 红利缩水**：在 80 层 `Qwen2.5-72B` 等 GQA 大模型上，单条 32K BF16/FP8 KV 高达 `10 GiB / 5 GiB`（比 8B 膨胀 `2.2×`），`TP=4` 零额外通信薄目录与参数化缓存在大模型多租户场景收益更显著（`BBH` 同批快 `4.02×`）；反之，像 `DeepSeek-V2/V3` 这类预训练阶段已将 KV 压入 `512` 维潜向量的 `MLA` 架构，事后 SVD 的额外压缩空间会收窄至 `~1.5×–2×`。
   - **硬件代际**：当前 GPU 实测均基于 `NVIDIA A100 80GB PCIe`（PCIe 4.0）；在具备原生 FP8 Tensor Core、PCIe 5.0 或专属 TB 级 RDMA 远端内存池（如 `Mooncake`）的 `H100 SXM` 集群上，低复用（`K <= 5`）场景下原生 FP8 / RDMA 卸载与本方案的差距会相应收窄。

---

## Quickstart（快速开始）

```bash
pip install -e .

# 1. 启动前后端分离多进程 OpenAI HTTP/SSE 流式服务（自动开启高水位后台零停顿 L1->L2->L0 驱逐归档）
hayate-serve --model Qwen/Qwen3-8B --port 8000 --multiprocess-engine --latent-slots 32 --enable-auto-l1-archiver

# 2. 运行三合一离线演示（基础并发生成 | JSON Schema 位掩码 + 投机解码 | 自动 L1->L2->L0 驱逐归档唤醒）
python example.py --model Qwen/Qwen3-8B --demo basic
python example.py --model Qwen/Qwen3-8B --demo json-speculative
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
[引擎对决、守门员与无损延时全记录 (Stages 13–26)](docs/research_chronicle/2026-12-18-stages-13-to-26-engine-showdown-gatekeeper-and-lossless-chronicle.md)

---

## 历史与专项基准总表

| 实验 | 工作负载 | 对照与结果 |
| :--- | :--- | :--- |
| **单卡 80GB 满载百租户 + HiCache 对照 & 同卡三模型混部** | Qwen3-8B & Llama-3.1-8B · 1× A100 80GB (`91%–95%` 满载) | **常驻 128 个 32K 租户（410 万词，`0 GB` 主机内存）**：48 租户穿插 **`401.6 tok/s`**（快纯 GPU `vLLM FP8` `12.32×`、`SGLang FP8` `14.39×`、快 `320GB SGLang HiCache` **`1.75×`**、快 `320GiB vLLM CPU Offload` **`4.55×`**）；**同卡 3×8B 模型混部**：**`354.2 tok/s`**（快 `SGLang HiCache` **`3.37×`**、纯 GPU `vLLM/SGLang FP8` **`14.46× / 16.40×`**） |
| **55% 等显存三方同台 & 在线 SSE 流式** | Qwen3-8B & Llama-3.1-8B · A100 55% 显存 · 8/16 租户 32K + 128 并发 SSE | **全格子胜出**：Qwen3-8B 8 租户 **`516.7 / 515.9 tok/s`**（超 `vLLM 0.26.0 FP8` `170.8 / 487.8` 与 `SGLang FP8` `98.8 / 398.3`），Llama-3.1-8B **`560.3 / 561.6 tok/s`**；多进程分离 128 并发 SSE **`429.7 tok/s`**（中位 `TTFT −21.4%`） |
| **`4× A100` 原生 `TP=4` C++17 + 图内 Philox 随机采样** | Qwen3-8B · 4× A100 80GB · `temp=0.7, top_p=0.9, top_k=50` | 冷启建图 **`25.21s`**，纯解码 **`887.5 tok/s`**，32K 端到端 **`808.3 tok/s`**（开随机采样 **`804.7 tok/s`**） |
| **JSON Schema 位掩码解码 & C++17 零显存投机** | Qwen3-8B · 32 例临床抽取 + `B=1` 代码重构 & 32K `L0` 引用 | 合规率与精确提取 **`32/32 = 100%`**，吞吐 **`1,995.7 tok/s`**（略超 `SGLang XGrammar` `1,983.4`）；`K=5` 零显存投机 **`1.64×`**（32K `L0` 引用快 **`1.88×`**） |
| **双模型公开 LongBench (`N=630`) & 拒答幻觉审计** | Qwen3-8B & Llama-3.1-8B · 四类任务 | Llama-3.1 问答 **`50.09`** vs Full KV `50.33`（**`99.5%`** 保留）；多跳 `hotpotqa` (`N=200`) **`59.47`** vs Full KV `59.34`（超 `BGE-large` `53.43` 与 `SnapKV-20%` `47.47`）；`gov_report` 长摘要 **`21.35`** vs `21.47`；无解拒答 **`0%` 额外幻觉** |
| **32K 全深度 `N=100` 与医/法 `N=200` 查表** | Qwen3-8B · 32.1K 百科 (`N=100`) & 医/法 (`N=200`) | 4 段双弹性 **`66.0% (66/100)`** 打平 Full KV **`66.0%`**（中段密码针尖 **`20/20 = 100%`** vs `SnapKV-10%` `0/20`）；法律 `N=200` **`83.5%`** vs Full KV `83.0%`（快 `2.31×`） |
| **跨 121× 尺度多卡服务 & 公开 `LongMemEval` (`N=78`)** | Qwen3-30B-A3B / Qwen2.5-72B (`TP=4`) / Llama-3.1-8B | `72.7B` `TP=4` **`77.5%`** vs Full KV `79.2%`（同批快 **`4.02×`**）；`LongMemEval` 全集最新态 **`67.9%`** vs RAG `37.2%`（首会话保留 **`70.0%`** vs 衰减 LoRA `10.0%`） |

相关早期专项记录：[Decode Burst 审计](docs/superpowers/audits/2026-08-24-context-gated-elastic-exact-burst-audit.md) · [KV 稀疏 Attention](docs/kv-sparse-attention.md) · [Qwen3-8B 量化工程日志](docs/qwen3-8b-fixes.md) · [Prefix-to-LoRA 边界与负结果](experiments/lora_necessity/20261125-hybrid-mlp-and-kv-serving-results.md) · [六大边界闭环](experiments/cross_domain_prefix_lora/20261126-six-vulnerabilities-resolution-report.md) · [全流程实验编年史](docs/2026-11-29-parametric-cache-full-experiment-chronicle.md) · [Cohort Burst 失败复盘](artifacts/slo_cohort_burst/20260914-canonical-960fde15-r1/final_bundle/report.md) · [推测解码阶段审计](docs/superpowers/audits/2026-08-16-phase1-completion-audit.md)

## License

Apache License 2.0 — 详见 [`LICENSE`](LICENSE)。
