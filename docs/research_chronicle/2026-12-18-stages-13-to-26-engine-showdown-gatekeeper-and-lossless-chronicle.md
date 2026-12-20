# HayateLLM 研究与系统演进全记录（Stages 13–26：2026-12-09 至 2026-12-18）

> **衔接说明**：早期阶段（Stages 1–12：Prefix-to-LoRA 起步、KL 零空间锚定、跨领域盲测、L0–L3 四级缓存、时序分片路由、在线几何扩秩、QR-SVD 冷切片瘦身、30.5B MoE、Attention Matching、非均匀纯权重与 NVIDIA Semi-OPD 对比）详见 [`2026-12-09-thought-evolution-and-continuation-handoff.md`](2026-12-09-thought-evolution-and-continuation-handoff.md)。本档案完整记录 **Stages 13–26** 的每一次假设、真机正/负实验数据、复现脚本与原始 JSON 回执路径。

---

## Stage 13：72.7B 稠密大模型 `TP=4 + CUDA Graph` 零额外通信验证
- **核心问题**：参数化缓存跨上 70B+ 稠密大模型及多卡张量并行（`TP=4`）时，是否会引入额外跨卡 `all_reduce` 或因高维隐藏层（`d=8192`）掉点？
- **实测结论**：`Qwen2.5-72B` 在 `4× A100` `TP=4 + CUDA Graph` 下利用主干原有 `RowParallelLinear` 归约实现 **`0` 额外跨卡 `all_reduce`**，`BIG-Bench Hard (N=120)` 准确率 **`77.5%`** vs Full KV `79.2%`（`p=0.625` 统计无显著差异），同批推理提速 **`4.02×`**；同时发现 `d=8192` 下极小固定秩对高密度精确查表存在维度稀释，引出下一阶段“薄目录 + 权重字典”。
- **脚本与回执**：[`qwen25_72b_dense_and_tp4_study.py`](../../experiments/hierarchical_cache_bench/qwen25_72b_dense_and_tp4_study.py) · [`qwen25-72b-dense-and-tp4-cudagraph-report.json`](../../artifacts/hierarchical_cache_v1/qwen25-72b-dense-and-tp4-cudagraph-report.json)

## Stage 14：借鉴 `MFlashKV` 的纯硬件 PCIe Copy-Engine 前瞻流水线换页（`0.00 ms` 暴露延迟）
- **核心问题**：多租户 `L2 (Pinned Host DRAM) → L0 (GPU HBM)` 换页原本有 `4.63–31.1 ms` 同步拷贝停顿，如何彻底藏住？
- **实测结论**：将分散张量预打包为双段连续锁页内存块，并在第 `0–2` 层底座前向的同时通过独立拷贝流 + `CUDA Event` 异步预取后续层权重，将 `7.31–83.25 MiB` 的暴露换页延迟从 **`26.4–31.1 ms` 压至 `0.00 ms`（100% 隐藏）**，48 次换页 100% 逐词一致。
- **脚本与回执**：[`benchmark_lookahead_pipelined_l2_swap.py`](../../tools/benchmark_lookahead_pipelined_l2_swap.py) · [`mflashkv-lookahead-pipelined-l2-swap-report.json`](../../artifacts/hierarchical_cache_v1/mflashkv-lookahead-pipelined-l2-swap-report.json)

## Stage 15：「薄目录存索引 + 权重字典存大头」免训练分解与流式增量更新
- **核心思想**（用户提出）：让极薄的目录充当索引（$Z_K, Z_V$），把共性大头压进逐层权重字典（$W_K, W_V$），并通过中心化减去均值底色（$\mu_K, \mu_V$）把压缩预算全留给词间差异。
- **实测结论**：零反向传播编译（`15–23s`），法律 `N=200` 达 **`83.5%`** vs Full KV `83.0%`（省 `75.1%` 显存，快 `2.31×`），医疗 `N=200` 达 **`61.0%`**（省 `85.7%` 显存，快 `2.60×`）；流式增量追加仅需 `~55 ms` 原地旋转旧字典 `RoPE(-dT)`，无需重算旧段 SVD。
- **脚本与回执**：[`latent_index_plus_weight_n200_study.py`](../../experiments/hierarchical_cache_bench/latent_index_plus_weight_n200_study.py) · [`paged_engine_and_streaming_latent_study.py`](../../experiments/hierarchical_cache_bench/paged_engine_and_streaming_latent_study.py) · [`thin-kv-directory-plus-weight-dictionary-n200-report.json`](../../artifacts/hierarchical_cache_v1/thin-kv-directory-plus-weight-dictionary-n200-report.json) · [`paged-engine-cudagraph-and-streaming-svd-report.json`](../../artifacts/hierarchical_cache_v1/paged-engine-cudagraph-and-streaming-svd-report.json)

## Stage 16–18：真 `INT8` 分页薄目录、Ragged Split-K Triton 核、双弹性扩容与公开 `LongBench (N=630)` 全审
- **核心突破**：
  1. 目录页压至 1 字节 `INT8`，编写单核 Ragged Split-K Triton 解码算子（8 异构租户 36 层算子 `239.3 → 8.13 ms`，**快 `29.45×`**）；`32K` 单租户从 `4,608 MiB` 压至 **`244.9 MiB`（`18.8×` 压缩）**；
  2. 随机化快速 SVD 将 `32K` 分解提速 `5.85×`，4 段双弹性网格并行在 `32.1K` 20 章百科 `N=100` 上拿到 **`66/100`** 严丝合缝打平 Full KV `66/100`（中段 6 位密码针尖 **`20/20 = 100%`** vs `SnapKV-10%` `0/20`）；
  3. 公开 **`LongBench` 四类任务 `N=630`**（单篇问答 `multifieldqa` + `qasper`、多文档多跳 `hotpotqa`、512 词长摘要 `gov_report`）+ 22 道无解拒答题审计：跨家族 `Llama-3.1-8B` 保留 **`99.5%`** 精度，多跳 `hotpotqa` **`59.47`** 超 Full KV `59.34` 与 `BGE-large` `53.43`，`gov_report` ROUGE-L **`21.35`** vs `21.47`，无解拒答 **`0%` 额外幻觉**。
- **脚本与回执**：[`true-int8-ragged-triton-and-32k-isovram-report.json`](../../artifacts/hierarchical_cache_v1/true-int8-ragged-triton-and-32k-isovram-report.json) · [`four-pillars-32k-accuracy-fast-svd-tp4-and-l2-report.json`](../../artifacts/hierarchical_cache_v1/four-pillars-32k-accuracy-fast-svd-tp4-and-l2-report.json) · [`dual-elastic-triton-prefill-and-public-longbench-report.json`](../../artifacts/hierarchical_cache_v1/dual-elastic-triton-prefill-and-public-longbench-report.json) · [`v2-reviewer-controls-rag-ablation-llama31-report.json`](../../artifacts/hierarchical_cache_v1/v2-reviewer-controls-rag-ablation-llama31-report.json) · [`three-blindspots-vllm026-fp8-abstention-summarization-multidoc-report.json`](../../artifacts/hierarchical_cache_v1/three-blindspots-vllm026-fp8-abstention-summarization-multidoc-report.json)

## Stage 19–21：C++17 原生调度器、`L1→L2→L0` 零前向后台驱逐归档与生产级引擎升级（对决 `vLLM 0.26.0` & `SGLang`）
- **核心突破**：
  1. **C++17 零封箱锁页 Arena 调度器 + 免前向 `L1→L2` 驱逐归档**：直接从 `L1` `kv_cache` 抽张量做 SVD（免重跑前向，`9.76s → 2.78s`），高水位后台独立 CUDA Stream 实现 **`0.0000s` 前台停顿**，跨话题重提 **1~2 次即净赚回本**；
  2. **按层组缓存 cuBLAS + 单趟在线 Softmax Prefill**：`55%` 等显存下 `Qwen3-8B` 与 `Llama-3.1-8B` 8/16 租户穿插与分组**全格子 100% 反超 `vLLM 0.26.0 FP8` 与 `SGLang FP8`**；
  3. **三大生产支柱 + Phase 3 解码加速**：图内无分支 Philox `Top-P/Top-K/Min-P` 随机采样、前后端进程分离 `MultiprocessAsyncLLMEngine`（128 并发 SSE `429.7 tok/s`）、`4× A100` 原生 `TP=4` C++17 `SharedMemory`（纯解码 `887.5 tok/s`）、`Trie×DFA` JSON Schema 位掩码解码（`1,995.7 tok/s`）与 C++17 零显存后缀 N-Gram 投机验真（单流提速 `1.64×–1.88×`）。
- **脚本与回执**：[`cpp17-scheduler-and-zero-forward-l1-eviction-report.json`](../../artifacts/hierarchical_cache_v1/cpp17-scheduler-and-zero-forward-l1-eviction-report.json) · [`three-way-hayate-vllm026-sglang-report.json`](../../artifacts/hierarchical_cache_v1/three-way-hayate-vllm026-sglang-report.json) · [`production-three-pillars-stochastic-mp-tp4-report.json`](../../artifacts/hierarchical_cache_v1/production-three-pillars-stochastic-mp-tp4-report.json) · [`phase3-structured-json-and-speculative-report.json`](../../artifacts/hierarchical_cache_v1/phase3-structured-json-and-speculative-report.json)

## Stage 22：单张 80GB A100 95% 满载百租户常驻 & 同卡三模型混部对决
- **核心发现**（用户指出）：锁死小租户数白白浪费了 `HayateLLM` 省下的显存冗余；把整张 80GB 卡打满（`88%–95%`）去承接更多租户或同卡塞更多模型时，代差彻底爆发：
  - **单模型满卡**：单卡同时常驻 **`128` 个独立 32K 租户（410 万词，`0 GB` 主机内存）**（`vLLM/SGLang FP8` 仅 ~22–23 个、`BF16` ~11 个）；48 租户穿插 **`401.6 tok/s`**（快纯 GPU `vLLM FP8` **`12.32×`**、`SGLang FP8` **`14.39×`**），128 独立租户 **`250.3 tok/s`**（快 **`8.66×–10.13×`**）；
  - **同卡混部 3 个独立 8B 模型（`2× Qwen3-8B + 1× Llama-3.1-8B`）**：全卡 48 个 32K 租户 100% 常驻显存，整卡聚合吞吐 **`354.2 tok/s`（`34.70s`）**，快于同卡三模型纯 GPU `vLLM FP8`（`24.5 tok/s`）**`14.46×`**、快于 `SGLang FP8`（`21.6 tok/s`）**`16.40×`**。
- **脚本与回执**：[`full_80gb_card_saturation_showdown.py`](../../experiments/hierarchical_cache_bench/full_80gb_card_saturation_showdown.py) · [`full-80gb-card-saturation-and-3model-colocation-report.json`](../../artifacts/hierarchical_cache_v1/full-80gb-card-saturation-and-3model-colocation-report.json)

## Stage 23：反挑软柿子对抗审计（`320 GB` 主机内存 `HiCache` / `CPU Offload`、`K=1` 冷启亏本点、`1K` 短文本与随机密钥拷打）
- **诚实正负结果全记录**：
  1. **给对手开满 `320 GB` 预热主机内存**：48 租户穿插下 `HayateLLM`（`401.6 tok/s`，`0 GB` 主机内存）仍快于 `SGLang HiCache 320GB`（`229.1 tok/s`）**`1.75×`**、快于 `vLLM CPU Offload 320GiB`（`88.3 tok/s`）**`4.55×`**；同卡三模型混部因 3 进程争抢单根 PCIe 总线，仍快于 `SGLang HiCache`（`105.2 tok/s`）**`3.37×`**。*负向边界*：单模型独占 320GB 主机内存且人工分组批（`401.4` vs `331.2 tok/s`）或单轮预热扫描（`272.1` vs `250.3 tok/s`）时，`SGLang HiCache` 快 `1.09×–1.21×`。
  2. **32 个 32K 租户 100% 冷启动含编译盈亏曲线**：`K=1` 单次问答若强行同步编译耗 `244.7s`，比 `vLLM FP8`（`139.8s`）**慢 `1.75×`（净亏）**；**`K=2`（第 1 次追问）含全部编译耗时 `280.0s` 即正式反超纯 GPU `vLLM FP8`（`283.6s`）**，`K=8` 快 **`2.89×`**（`416.6s` vs `1,202.5s`）。
  3. **`1K` 短上下文逆风测试**：原生 `L1` KV 达 `3,889.5 tok/s`（`vLLM/SGLang FP8` `4,263–4,435 tok/s`），若在 `1K` 短句强开 `r=384` 薄目录反降至 `2,156.9 tok/s`（确立 `min_archive_tokens >= 4096` 铁律）。
- **脚本与回执**：[`adversarial_hicache_coldstart_and_negative_suite.py`](../../experiments/hierarchical_cache_bench/adversarial_hicache_coldstart_and_negative_suite.py) · [`adversarial-hicache-coldstart-short1k-and-entropy-report.json`](../../artifacts/hierarchical_cache_v1/adversarial-hicache-coldstart-short1k-and-entropy-report.json)

## Stage 24–25：极值残差假说验证（`L + S`）、三关全自动可压缩性守门员与 `FP8` 同级无损对账
- **极值残差消融（验证用户“被砍 90% 维度里极值影响信息传递”假说）**：
  - 在 240 行纯随机 12 位密钥账本（`16K` 词，48 题）单字典 `r=192`（`33.5×` 压缩）上：零成本 `W_Q` 检索头提权使准确率从 `23/48 (47.9%)` 升至 **`29/48 (60.4%)`**；仅从被砍维度抠回 Top `1.5% / 3.0%` 极值尖峰（`L + S`），准确率暴涨至 **`38/48 (79.2%) / 40/48 (83.3%)`（`+35.4` 个百分点）**！同时发现稀疏坐标需付 `2/3` 索引字节税，同显存下不如“零成本 `U/(ΣV)` 分离 + 自动分段”划算。
- **三关全自动守门员（替代 `0.14` 正则）**：
  - 第一关（Prefill 词元自信息熵）成功拦截无数字 `LoCoMo` 闲聊（`9,110` 比特 > `1,440` 上限，修正旧正则 `0.0144` 误判），并放行重复数字日志（仅 `70.9` 比特，修正旧正则 `1.21` 误判）；
  - 第二关（SVD 奇异值能量自动换挡）与第三关（微探针 KL 散度熔断器：将故意压坏的 `r=64` 从 `0/48` 自动熔断回退至 `L1` 原生 `47/48`）全部真机闭环。
- **精确比特信息损失与 `FP8` 同级无损边界**：
  - 在 `~4×` 压缩档（`G=2, seg=2048, r=512`，省 `75%` 显存，仅占 `FP8 KV` 一半显存）下，随机密钥信息损失仅 **`0.040 bits/token`**（对标 `FP8 E4M3 KV` 的 `0.037 bits/token`），逐词一致率 **`98.09%`**（与 `FP8` `98.09%` 完全相同），**随机密钥 `47/48 (97.92%)` 零差距追平 `Full BF16 KV`**，临床 40 药手册整句一致 `39/40`、剂量答对 **`36/40 (90.0%)`**。
- **脚本与回执**：[`outlier_svd_lossless_ablation_a100.py`](../../experiments/hierarchical_cache_bench/outlier_svd_lossless_ablation_a100.py) · [`three_stage_gatekeeper_a100_validation.py`](../../experiments/hierarchical_cache_bench/three_stage_gatekeeper_a100_validation.py) · [`true_information_loss_and_zero_gap_study.py`](../../experiments/hierarchical_cache_bench/true_information_loss_and_zero_gap_study.py) · [`outlier-svd-l-plus-s-lossless-ablation-report.json`](../../artifacts/hierarchical_cache_v1/outlier-svd-l-plus-s-lossless-ablation-report.json) · [`three-stage-compressibility-gatekeeper-report.json`](../../artifacts/hierarchical_cache_v1/three-stage-compressibility-gatekeeper-report.json) · [`quantitative-information-loss-and-fp8-parity-report.json`](../../artifacts/hierarchical_cache_v1/quantitative-information-loss-and-fp8-parity-report.json)

## Stage 26：单引擎零开关自动四档换挡、108-SM 单流解码提速 & 生产工程收官
- **单进程自动换挡与三关在线闭环**：将第一关自信息熵分流、第二关 SVD 能量自动四档切分与第三关线程安全注意力 KL 微探针熔断器全链路串入 `L1EvictionLatentArchiver`（平稳日志自动挂高压缩档省 `87.4%` 显存，16K 随机密码本自动降档切 8 段唤醒准确率 `45/48 = 93.8%`，残次压缩自动熔断回退 `L1`）。
- **108-SM `B=1` 解码加速与 `TTFT / TPOT` 延时真相**：
  - **`B=1` 单人独占整卡且对手热命中 HBM**：将 `B=1` Split-K 网格从 `(1, 1, 16) = 16` 块（85% SM 闲置）升级为 `(1, 2, 64) = 128` 块 + 跨 36 层 L2 热暂存复用后，单流 `TPOT` 从 `24.01 ms/词` 压低至 **`18.26 ms/词`（`52.3 tok/s`，`+30.0%`）**，`TTFT = 127.85 ms`，距原生融合 `FlashInfer FP8`（`TPOT 13.65 ms/词`、`TTFT 47.7–57.1 ms`）仅剩 `4.6 ms/词` 字典投影差；
  - **`B=1` 活跃租户 >23 个触发换出**：`HayateLLM` `TTFT` 稳在 **`127.85 ms`**，比 `vLLM FP8`（`4,126.5 ms`）和 `SGLang FP8`（`5,236.5 ms`）**快 `32.3×–41.0×`**；
  - **`B=32` 多租户并发**：即使在 16 租户未爆显存舒适区，`HayateLLM` 每步 `TPOT`（**`74.73 ms`**）也反超 `vLLM FP8`（`79.15 ms`）与 `SGLang FP8`（`101.69 ms`）；到 48 租户并发时，整批首字延时 `TTFT` 从对手的 `65.9–78.1s` 压至 **`1.23s`（快 `53.6×–63.5×`）**。
- **开源生产工程收官**：
  1. 打通多卡 **`TP=2/4/8` 在线自动 `L1 → L2 → L0` 驱逐归档与跨进程槽位同步唤醒**（消除早期 `world_size == 1` 限制）；
  2. 在 C++17 调度器实现 **`Chunked Prefill`（`--chunked-prefill-size 2048`）** 乒乓交替步进，长文冷请求插入时不再阻塞在线流式 Decode 用户，且逐词输出 100% 无损对齐；
  3. 实现 **`512` 词分块零 OOM 的第一关自信息熵在线计算**（`compute_chunked_lm_head_surprisal_nats`，支持跨分块隐状态无缝拼接），打通在线 Prefill 实时三关全闭环；
  4. 原生引擎新增 **`Qwen3MoeForCausalLM` 稀疏 MoE 架构**（静态图安全 3D `index_select + bmm` + 大批量专家分组 GEMM）与社区 **`FP8 (E4M3)` 权重自动反量化加载**（支持标量、逐通道与 `128×128` 二维块缩放），并补齐 CPU/macOS 跨平台无 Triton/FlashAttention 自动回退与 GitHub Actions 78 项单测绿灯 CI（[`test_tp_auto_archive_chunked_prefill_and_moe.py`](../../tools/test_tp_auto_archive_chunked_prefill_and_moe.py)）。
- **脚本与回执**：[`auto_gearbox_and_latency_vs_vllm_sglang.py`](../../experiments/hierarchical_cache_bench/auto_gearbox_and_latency_vs_vllm_sglang.py) · [`auto-gearbox-and-3way-latency-ttft-tpot-report.json`](../../artifacts/hierarchical_cache_v1/auto-gearbox-and-3way-latency-ttft-tpot-report.json)

## Stage 27（2026-12-20）：硬碰硬对决 2026-12 最新官方 SOTA `vLLM 0.35.0 (+ LMCache 0.5.9)` 与 `SGLang 1.0.1 (+ Kernel HiCache)`
- **核心动机**（用户指出）：此前对标的 `vLLM 0.26.0` 与 `SGLang 0.5.x` 并非 2026 年 12 月最新最强 SOTA 版本；必须升级至官方最新正式版 **`vLLM 0.35.0`**（CUDA 13.0 + FlashInfer `0.7.6.post1` + Piecewise/Full CUDA Graph + 重构版异步 `OffloadingConnector`）、**`LMCache 0.5.9`**（CUDA-IPC 零拷贝多进程内存池）与 **`SGLang 1.0.1`**（CUDA 13.2 + 58 档 Piecewise Prefill CUDA Graph + `sglang-kernel 0.4.12` + `FlashInfer 0.7.7` + 零拷贝 UVA `hicache_io_backend="kernel"`），在独占 `A100 80GB PCIe` 上做零水分同台对决。
- **核心实测结果（`CUDA 13` 同台）**：
  1. **单模型 80GB 满卡百租户（`Qwen3-8B`，`B=128`，输出 `16,384` 词）**：
     - 升级后的 **`HayateLLM v0.3.1`**（`0 GB` 主机内存）在 48 租户穿插 / 分组上提升至 **`444.2 / 535.6 tok/s`**，128 独立租户提升至 **`304.8 tok/s`（`53.75s`）**，单流 `B=1` `TPOT` 进一步压至 **`17.14 ms/词`**；
     - 对比纯 GPU 版 `vLLM 0.35.0 FP8`（`31.8 / 70.0` 与 `26.6 tok/s`）与 `SGLang 1.0.1 FP8`（`31.7 / 85.3` 与 `26.5 tok/s`）：**快 `11.5× ~ 14.0×`**；
     - 对比配齐 **`320 GiB` 预热锁页主机内存 + 独占 PCIe 4.0 x16** 的三套最强卸载引擎（`LMCache 0.5.9` `360.8 / 428.3`、`vLLM 0.35.0 Native Offload` `306.7 / 414.5`、`SGLang 1.0.1 Kernel HiCache` `296.0 / 431.1 tok/s`）：**48 租户穿插与分组双双反超 `1.23× ~ 1.50×`**（连此前落后 `1.21×` 的分组模式也一举翻盘反超 `1.24×`！），128 租户追平 `320 GiB` 版 `vLLM/SGLang`（`304.8` vs `304.8 / 294.8 tok/s`），且每卡省下 `320–420 GiB` 主机内存（诚实记录：若额外给单模型 `LMCache 0.5.9` 独占 `420 GiB` 内存，128 租户单轮扫描可达 `359.7 tok/s`，快 `1.18×`）。
  2. **同卡 `3× 8B` 大模型混部物理带宽铁律（`2× Qwen3-8B + 1× Llama-3.1-8B`，48 个 32K 租户）**：
     - 三套不同架构的顶级内存卸载引擎全部撞上单卡单根 PCIe 4.0 x16 物理带宽天花板：`vLLM 0.35.0 + LMCache 0.5.9` **`124.0 tok/s`**（`99.12s`）、`vLLM 0.35.0 + Native Offload` **`109.4 tok/s`**（`112.31s`）、`SGLang 1.0.1 + Kernel HiCache` **`107.4 tok/s`**（`114.44s`），纯 GPU 版仅 **`23.7–24.3 tok/s`**；
     - **`HayateLLM v0.3.1`** 全程在 HBM 内直查，跑出 **`405.2 tok/s`（`30.33s`）**——比全部三套 SOTA 内存卸载混部**快 `3.27× ~ 3.77×`**，比纯 GPU **快 `16.67× ~ 17.10×`**，且省下 `192–240 GiB` 主机内存。
  3. **冷启动含编译盈亏平衡（`32 × 32K` 新租户）**：`HayateLLM v0.3.1` 免前向 SVD 编译降至 **`2.85s`/租户**（`91.29s`），在 **`K = 2`（仅追问 1 次）** 含 100% 编译费（`266.23s`）即反超纯 GPU `vLLM 0.35.0 FP8`（`301.85s`），到 `K = 8` 快 **`3.31×`**（`369.24s` vs `1,222.39s`）；同时如实披露在单模型独占 `160–320 GB` 主机内存且短生命周期 `K <= 8` 下，`SGLang 1.0.1 Kernel HiCache`（`242.02s`）与 `LMCache 0.5.9`（`253.03s`）因免付编译费更快。
- **脚本与回执**：[`sota_vllm035_sglang101_showdown.py`](../../experiments/hierarchical_cache_bench/sota_vllm035_sglang101_showdown.py) · [`sota_vllm035_sglang101_showdown.json`](../../artifacts/hierarchical_cache_v1/sota_vllm035_sglang101_showdown.json)

## Stage 28（2026-12-21）：真实开源线上变长轨迹与自然语言语料实测（`Mooncake FAST'25` + `THUDM/LongBench` + `ShareGPT`）& C++17 `2-Hit` 抗扫描过滤
- **核心动机**（用户追问测试数据集来源并批准扩跑真实变长轨迹）：为排除“固定 `32K` 上下文 + 固定生成长度（`ignore_eos=True`）”带来的基准偏差，直接引入三类真实开源线上轨迹与自然语言语料（`kvcache-ai/Mooncake` FAST'25 生产轨迹 `toolagent_trace.jsonl` / `conversation_trace.jsonl`、`THUDM/LongBench` 真实变长问答/报告语料 `7,595–21,897` 词、`ShareGPT V3` `<2.2K` 人类短对话，开启自然 `<eos>` 结束并统计官方 `LongBench` QA F1），同台对决 `vLLM 0.35.0`（纯 GPU / Native Offload / `LMCache 0.5.9`）与 `SGLang 1.0.1`（纯 GPU / `Kernel HiCache`）。
- **工程升级与真实 Bug 修复**：
  1. **修复真实变长尾段 `L2 → L0` 换页列宽越界 Bug**（[`paged_latent_index_pool.py`](../../tinyvllm/lora/paged_latent_index_pool.py)）：在 `LongBench` 真实变长切段（如 `16,636` 词在 `segment_tokens=16384` 下产生 `252 < rank=384` 尾段）时，`_scatter_slab_into_pools` 现按各段真实秩 `rk_g / rv_g` 拷贝并对多余秩列清零（新增单测验证）。
  2. **C++17 `2-Hit` 抗扫描幽灵过滤器（Scan-Resistant Ghost Filter）**（[`hayate_fast_scheduler.cpp`](../../tinyvllm/csrc/hayate_fast_scheduler.cpp)）：仅记录 `ghost_block_hits_` 指纹，满 `2` 次命中才入队归档，并加入 `head64` $O(1)$ 前缀预筛；在 `Mooncake` 原生连续 `toolagent_trace` 上将无效单次 `K=1` SVD 编译耗时砍掉 **`15.6×`（`401.74s → 25.76s`）**，端到端提速 **`2.08×`（`736.74s → 353.62s`）**。
- **五组真实变长负载完整结果（含胜负边界如实披露）**：
  1. **Suites 1–3（工作集未超 `58 GiB` FP8 显存池）**：`Mooncake` 相邻轮次间隔短、且 64 篇 `LongBench`（`65.8 万` 词 = `44 GiB` FP8 KV）完全装入显存不淘汰，`vLLM 0.35.0` / `SGLang 1.0.1` 原生 FP8 命中领先 `1.28×–3.24×`，而 `HayateLLM` 官方 `LongBench` QA F1 与原版持平（`48.52 / 43.33` vs `49.17 / 44.36`）。
  2. **Suite 4（128 篇真实变长 `LongBench` `190.5 万` 词 = `130.8 GiB` FP8 KV 超 80GB 显存 + `ShareGPT`，自然 `<eos>`）**：无主机内存卸载（`0 GB` Host Swap）下，`HayateLLM` **从零冷启动并计入全部 `241.9s` 在线 SVD 编译**总耗时 **`553.89s`**，反超纯 GPU `SGLang 1.0.1`（`741.94s`）与 `vLLM 0.35.0`（`793.18s`）**`1.34×–1.43×`**，热态多轮（W2–4 `104.49s` / 稳态 W3–4 `66.07s`）**快 `5.24×–5.90×`** 且稳态 QA F1 达 **`44.78`**；若单模型独占 `240 GiB` 主机内存跑 `K=4` 极短答案（`~24` 词），`LMCache 0.5.9`（`218.66s` 总 / `31.39s` 热态）与 `Kernel HiCache`（`234.10s` 总 / `37.39s` 热态）更快。
  3. **Suite 5（单卡 `3× 8B` `2×Qwen3-8B + 1×Llama-3.1-8B` 混部承载 72 篇真实变长 `LongBench` `102.2 万` 词 + `ShareGPT`，自然 `<eos>`）**：`HayateLLM v0.3.1`（`0 GB` 主机内存，全量真实模型 KV 免前向 SVD 编译）整卡并发耗时 **`60.09s`（聚合吞吐 `357.8 tok/s`）**，全面击败配齐 `192–240 GB` 主机内存的 **`LMCache 0.5.9`（`68.32s`, `314.8 tok/s`, 快 `1.14×`）**、**`vLLM Native Offload`（`72.52s`, `296.5 tok/s`, 快 `1.21×`）**、**`SGLang Kernel HiCache`（`79.97s`, `268.9 tok/s`, 快 `1.33×`）** 以及纯 GPU 版 **`vLLM 0.35.0`（`266.76s`, 快 `4.44×`）** 与 **`SGLang 1.0.1`（`292.21s`, 快 `4.86×`）**。
- **脚本与回执**：[`real_world_mooncake_and_longbench_sota_showdown.py`](../../experiments/hierarchical_cache_bench/real_world_mooncake_and_longbench_sota_showdown.py) · [`real_world_mooncake_and_longbench_sota_showdown.json`](../../artifacts/hierarchical_cache_v1/real_world_mooncake_and_longbench_sota_showdown.json)
