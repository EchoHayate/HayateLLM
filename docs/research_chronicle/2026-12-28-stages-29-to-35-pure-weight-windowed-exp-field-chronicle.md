# HayateLLM (`HiTeP`) — Stages 29 to 35: From Four-Pillar Falsification to `v0.4` Windowed Exponential Pure-Weight Engine

本文件紧接 [`2026-12-18-stages-13-to-26-engine-showdown-gatekeeper-and-lossless-chronicle.md`](2026-12-18-stages-13-to-26-engine-showdown-gatekeeper-and-lossless-chronicle.md)，完整归档 2026 年 12 月 22 日至 12 月 28 日间，从正视第二代 SVD 薄目录的概念漂移、执行四大设想最小证伪，到从第一性原理推导并工程化落地 **`v0.4` 按窗口纯权重指数场（Windowed Exponential Pure-Weight，零 SVD、零逐词目录，随窗口数 $O(W)$ 阶梯增长）** 的全部正负实验与物理边界。

---

## Stage 29：正视架构漂移与四大路线最小证伪（`4-Pillar Minimal Falsification`）
- **核心反思**：第二代 `latent_index_weight_cache.py` 虽精度稳健，但 `32K` 下约 `80%` 显存仍花在随词数 $O(T)$ 增长的 `INT8` 逐词坐标目录上，本质属于跨层低秩 KV 压缩而非纯权重推理。
- **四刀最小证伪实测结论**（[`four_pillars_minimal_falsification_study.py`](../../experiments/hierarchical_cache_bench/four_pillars_minimal_falsification_study.py) · [`four-pillars-minimal-falsification-report.json`](../../artifacts/hierarchical_cache_v1/four-pillars-minimal-falsification-report.json)）：
  1. **0 反传闭式解转真 $O(1)$ LoRA 被证伪**：纯闭式解仅 `2.78%`（跨层误差级联发散），但「闭式解热启动 + 6 步跨层反传」可在 `5.06s` 拉至 `47.22%`；
  2. **全局/高倍残差 VQ 码本检索在高熵查表上碰撞归零**：`7.5×–14.2×` 码本指针因量化碰撞跌至 `0%–2.5%`，仅退回 `3.88×` 4 级残差码本可追平 `85.0%`；
  3. **多块独立 $O(1)$ LoRA 硬拼/软路由在跨块双跳推理上全军覆没**：直接相加 `0%`、强制正交 $A_k \perp A_j$ 相加仍是 `0%`、Prompt 单选双跳跌至 `16.7%`、逐层软路由双跳仅 `4.2%` 且访存慢 `3.2×`；
  4. **稀疏 MoE（`Qwen3-30B-A3B`）固定 $\le 30\text{ MB}$ $O(1)$ 权重瓶颈定位**：第 129 号记忆专家门控误触发率达 `41.4%`（`12.5%`）；跨 6,144 专家 Tucker 共享基底升至 `25.0%`，证明冻结路由专家与盲自习漏抽细节共同锁死 MoE $O(1)$ 权重上限。

## Stage 30：弹性尺码权重双跳攻克与租户专属码本（`Elastic Weight & Tenant Codebook`）
- **核心验证**（[`elastic_weight_and_tenant_codebook_study.py`](../../experiments/hierarchical_cache_bench/elastic_weight_and_tenant_codebook_study.py) · [`elastic-weight-and-tenant-codebook-report.json`](../../artifacts/hierarchical_cache_v1/elastic-weight-and-tenant-codebook-report.json)）：
  - 将 6 份资料整锅联合蒸馏进弹性尺码线性权重（`M` 码）或带 Top-K 门锁稀疏书架（`XL` 码），配合双跳合成探针将跨文档双跳准确率拉回 `90%+`，稳态合并吞吐达 `832.0 tok/s`；
  - 诚实审计时间窗平均吞吐（[`time-windowed-e2e-throughput-audit.json`](../../artifacts/hierarchical_cache_v1/time-windowed-e2e-throughput-audit.json)）：计入 `46.5s` 训练费后需同背景复用 `>90` 次才回本，且面对 `Node-01A` vs `Node-01B` 这类隐状态余弦相似度 `0.97` 的双胞胎近邻密码时，纯线性矩阵 $\Delta W x$ 因缺乏非线性锐化开关只能背下约 `30%`。

## Stage 31：从第一性原理出发 —— 指数核神经键值场与流式零衰减 LSM（`Neural KV Field & Streaming LSM`）
- **核心数学跨越**（在单块 Attention Matching [`arXiv:2602.16284`](https://arxiv.org/abs/2602.16284) 基础上扩展多窗口时序系统）：
  - 放弃线性 $\Delta W x$ 与人为正则补丁，直接回归注意力第一性原理：用两层带指数非线性的小权重网络 $(W_K, b_\ell, W_V)$ 拟合键值积分算子 $\mu(q) = \text{softmax}(W_K q / \sqrt{d} + b_\ell) W_V$ 与对数配分函数 $\ell(q) = \text{logsumexp}(W_K q / \sqrt{d} + b_\ell)$；
  - 指数函数 $\exp(\cdot)$ 在 128 维球面上切出数百个互不串味的尖锐锥角，无需逐词目录即可精确区分 `Node-01A` 与 `Node-01B`；
  - 引入行归一化乘性 NNLS 配分守恒与非重叠时序窗口跨度反 RoPE 锚定（`win_lags`），彻底根治跨轮配分抢权与长程位置漂移。
- **脚本与回执**：[`neural_kv_field.py`](../../tinyvllm/lora/neural_kv_field.py) · [`streaming_lsm_kv_field.py`](../../tinyvllm/lora/streaming_lsm_kv_field.py) · [`first-principles-neural-kv-field-report.json`](../../artifacts/hierarchical_cache_v1/first-principles-neural-kv-field-report.json) · [`streaming-lsm-neural-field-report.json`](../../artifacts/hierarchical_cache_v1/streaming-lsm-neural-field-report.json) · [`windowed-block-neural-field-report.json`](../../artifacts/hierarchical_cache_v1/windowed-block-neural-field-report.json)

## Stage 32：`HayateLLM v0.4` 多槽位 Tensor-Core + 108-SM Split-K 纯权重引擎对决 SOTA
- **核心引擎落地**（[`triton_windowed_exp_field.py`](../../tinyvllm/lora/triton_windowed_exp_field.py) · [`cpp_fast_scheduler.py`](../../tinyvllm/engine/cpp_fast_scheduler.py)）：
  1. **`MultiSlotWindowedExpFieldPool`**：大并发下将同槽 4 请求与 `GQA` 查询头打包进 `[16, D]` **BF16 Tensor-Core `tl.dot`**，单并发（`B <= 8`）自动切 **108-SM Split-K 并行归约**；
  2. **零显存开销短文旁路图 `fast_graphs_no_lat`**：共享 CUDA Graph 内存池，对 `any_lat == False` 的 1K 短请求跳过全部 108 次权重池核发射（1K 吞吐从 `677.7` 恢复至 **`1,473.1 tok/s`**）；
  3. **统一无重复显存真-Q 秒级编译器**（`compile_tokens_to_windowed_exp_field_on_tinyvllm_model`）与原生 `TP=2/4/8` 按 KV 头零通信分片。
- **满卡 80GB A100 SOTA 对账结果**（`0 GB` 主机内存）：
  - `16 / 48 / 128 × 32K` 常驻租户吞吐分别冲至 **`2,743.4 / 2,344.8 / 1,470.0 tok/s`**（在 128×32K 零主机内存下比纯 GPU `vLLM 0.35.0` / `SGLang 1.0.1` 快 **`55×`**，比外挂 `320–420 GiB` 内存的 `LMCache 0.5.9` / `Kernel HiCache` 快 **`4.09×–4.99×`**）；
  - 同卡混部 `3× 8B` 模型达 **`1,126.1 tok/s`**（快 `LMCache / HiCache` **`9.08×–10.49×`**）；
  - 单并发 `32K B=1` 解码 `TPOT` 压至 **`13.67 ms/词`（`70.7 tok/s`）**；
  - 真实 `Mooncake` 35,639 条请求复用率审计（[`real-agent-reuse-rate-audit.json`](../../artifacts/hierarchical_cache_v1/real-agent-reuse-rate-audit.json)）：`77.7%` 单次请求靠 `2-Hit` 过滤零开销放行，占总流量 `81.0%` 的多轮 Agent 会话平均复用达 `K = 9.23` 次。
- **脚本与回执**：[`hayate-windowed-pure-weight-sota-showdown.json`](../../artifacts/hierarchical_cache_v1/hayate-windowed-pure-weight-sota-showdown.json) · [`hayate-engine-unified-compiler-and-1k-verify.json`](../../artifacts/hierarchical_cache_v1/hayate-engine-unified-compiler-and-1k-verify.json)

## Stage 33：四大严苛套件全量盲测（稀疏 MoE + 3 种子显著性 + 防幻觉/慢思考/长摘要 + 真实变长流）
- **完整回执**：[`comprehensive_suites_1_to_3_audit.py`](../../experiments/hierarchical_cache_bench/comprehensive_suites_1_to_3_audit.py) · [`comprehensive_suite4_varlen_longbench_audit.py`](../../experiments/hierarchical_cache_bench/comprehensive_suite4_varlen_longbench_audit.py) · [`comprehensive-four-suites-windowed-weight-audit.md`](../../artifacts/hierarchical_cache_v1/comprehensive-four-suites-windowed-weight-audit.md)
  1. **跨架构与稀疏 MoE 攻克（Suite 1）**：`Qwen3-30B-A3B`（48 层 128 专家稀疏 MoE）因不冻结 6,144 个路由专家，从此前 $O(1)$ LoRA 的 `12.5%–25.0%` 一举拉升至 **100 题 `86.0%`** vs `Full KV` `90.0%`（$p = 0.3438$）与 **`LongMemEval` `60.0%`** vs `65.0%`（$p = 1.0000$）；`Meta-Llama-3.1-8B-Instruct` 达 **`87.0%`** vs `93.0%`（$p = 0.2101$）。
  2. **大样本 3 随机种子（`42 / 137 / 2026`）与非 LoRA 基线（Suite 2）**：全量 `LongMemEval (N=78, 7.56×)` 3 种子均值 **`68.80% ± 1.21%`**，与 `Full KV`（`73.08%`, $p=0.34\sim0.73$）及 `FP8 KV`（`71.79%`, $p=0.45\sim1.00$）统计无显著差异，比同显存 `SnapKV-15%`（`38.46%`）高 **`+30.34` 点（$p < 0.0005$）**；`LongBench` 真-Q 快编 **`46.26%`** vs `Full KV` `48.53%`（$p = 0.1094$）。
  3. **拒答防幻觉、`<think>` 慢思考与 512 词长摘要（Suite 3）**：40 道 `Node-01Z` 近邻诱导陷阱 **幻觉率 `0.0%`**（可答对照 `70.0%` vs `SnapKV` `0.0%`）；开启 `<think>`（`768` 词）后 `MED` 跃升至 **`85.0%`** vs `Full KV` `80.0%`（$p=1.0000$），同时如实记录 `LEGAL` 因思考链达 `765.7/768` 词撞上限截断需放宽 `max_tokens >= 1536`；`gov_report` 512 词摘要保住 **`96.6%` ROUGE-L**（`20.99` vs `21.72`）。
  4. **真实变长混合流与核心物理边界（Suite 4）**：128 篇超显存 `LongBench + 25% ShareGPT`（`261.6 GiB` BF16 KV，`0 GB` 主机内存）热态达 **`320.1–399.3 tok/s`**（快纯 GPU `vLLM/SGLang` `10×–12.6×`）；同时揭示 $W_Q \neq W_K$ 下 0 前向合成键探针快编（`3.75s`）在复杂散文 QA 上会比真-Q 快编低约 10–11 分 F1。

## Stage 34–35：生产级 CLI / 多进程 / 后台异步流 / `TP=2` 在线归档 & 真-Q 探针因果边界实测
- **系统闭环真机验收**（[`turbo-true-q-async-tp2-and-cli-verify.json`](../../artifacts/hierarchical_cache_v1/turbo-true-q-async-tp2-and-cli-verify.json)）：
  1. **后台独立 CUDA Stream 零停顿异步归档**：前台提交耗时仅 **`0.001 ms`**，后台流并发编译纯权重期间前台 64 词解码耗时 `1,641.9 ms`（对比空闲基线 `1,724.7 ms`，**前台暴露卡顿 `0.00 ms`**），淘汰后直命 `L0` 精确召回密钥 `FALCON-99281-PURE`；并修复极紧显存下 `generate_fast` 循环顶部回收后台解锁块的顺序问题；
  2. **多卡 `TP=2` 在线自动纯权重归档与跨进程 `L2→L0` 唤醒**：在双卡 A100（`TP=2`）紧显存 `max_slots=1` 下自动后台归档两部集群手册，直命 `L0` 与跨进程镜像唤醒分别精确召回 `TP2-OMEGA-88412` 与 `TP2-SIGMA-33109`；
  3. **CLI 与多进程流式打通**：`hayate-serve --windowed-pure-weight`、`MultiprocessAsyncLLMEngine` 流式生成以及 `python example.py --demo windowed-pure-weight`（精确召回 `HAYATE-7741-OMEGA`）全链路通过；
  4. **真-Q 探针因果定律（诚实负结果 + 单趟极速真-Q）**：实测发现第一遍因果 Prefill 按 16 词步长抽样 `Q`（`9.68s`）在精确密码上仅 `17.0%`、`LongBench N=200` 仅 `37.66%`——因第一遍因果掩码阻断了词元向同行后续密码的注意力且稀疏抽样漏掉 93.75% 罕见实体；反之保留 100% 全词回声覆盖并砍掉三档重复试算的 **单趟 `Turbo Echo True-Q`** 将编译提速 **`2.43×`（`37.98s → 15.61s`）**，100 题达 **`79/100 (79.0%)`** vs `Full KV` `81.0%`（$p = 0.6875$，双跳 `20/20`），`LongBench` 四子集达 **`44.10%`**（`multifieldqa_en` `55.97%` vs `56.15%`，`hotpotqa` `55.32%` vs `52.54%`，$p = 0.3323$）。

## Stage 36：默认摘除跳采因果草图、在线 `True-Q` + `Stage-3 KL` 熔断 + `L3` 持久化与单引擎热度自动升档（`v0.4.1 Polish`）
- **终审收口与真机核验**（[`verify_online_true_q_l3_kl_and_hybrid_tiering.py`](../../experiments/hierarchical_cache_bench/verify_online_true_q_l3_kl_and_hybrid_tiering.py) · [`online-true-q-l3-kl-and-hybrid-tiering-verify.json`](../../artifacts/hierarchical_cache_v1/online-true-q-l3-kl-and-hybrid-tiering-verify.json)）：
  1. **摘除默认跳采因果 $Q$ 草图 + 在线 `Turbo Echo True-Q`**：默认关闭 `windowed_exp_field_enable_pass1_q_sketch`（`pre_rope_q_sketch=None`，立省 `~1+ GiB` 显存），在线淘汰归档器默认走 `Turbo Echo True-Q`（同时修复 PyTorch 2.6+ CUDA Graph 捕获后默认 RNG 偏移报错与无 `flash-attn` 环境下的 CUDA Graph 分页解码回退）；A100 真机在真实 L1 淘汰后 `16` 个独立密码直命 `L0` 达 **`16/16 = 100.0%`**（对比旧跳采草图 `17.0%`）；
  2. **补齐纯权重 `Stage-3` 微探针注意力熔断与 `L3` NVMe 磁盘持久化（SHA-256 校验）**：欠配额压损超阈值时自动触发熔断保留 `L1`，落盘产物跨重启自动校验 SHA-256 并唤醒回 `L0`（篡改字节即刻抛错拦截）；
  3. **单实例统一混合池与按热度自动升档（`--auto-tiered-hybrid`）**：`HybridLatentAndPureWeightPool` 在同一静态 CUDA Graph 内无分支复用 `Modality B` 薄目录池（`1..S_thin`）与 `O(W)` 纯权重池（`> S_thin`），实现 `1-Hit` 留 `L1` $\to$ `2-Hit` 秒编薄目录（$K=2$ 回本）$\to$ 高频命中自动升档 `O(W)` 纯权重并释放薄目录槽位（A100 真机 Hits 1–4 精确召回率 `100%`）。

## Stage 37：原生 1 字节 `FP8 (E4M3)` `L1` 热缓存、字节限额压缩态 `HBM-DRAM-NVMe` 三级异步预取、滚动 $O(1)$ 增量单窗秒封与 `DeepSeek MLA` 实证审计（`v0.4.2`）
- **四项收官升级与真机实测**（[`fast28_fp8_l1_three_tier_nvme_incremental_and_mla_study.py`](../../experiments/hierarchical_cache_bench/fast28_fp8_l1_three_tier_nvme_incremental_and_mla_study.py) · [`fast28-fp8-l1-three-tier-nvme-incremental-and-mla-report.json`](../../artifacts/hierarchical_cache_v1/fast28-fp8-l1-three-tier-nvme-incremental-and-mla-report.json)）：
  1. **原生 1 字节 `FP8 (E4M3)` `L1` 分页缓存（`--kv-cache-dtype fp8`）**：新增零中间分配 Triton IEEE-754 位级 `BF16/FP16 <-> FP8 E4M3` 编码核与分页 Varlen Prefill / 108-SM Split-K Decode 核，补齐未触发淘汰时的热缓存容量差距。在全量 **78 组 `LongMemEval` 变长会话**（`480,154` 活跃前缀词元，同 `gpu_memory_utilization=0.76`）上，`FP8 L1` 将可见热缓存容量翻倍 **`1.99×`（`605,184` vs `303,616` 词）**，消除 `BF16` 跨波次重算抖动，Wave-2 复用提速 **`6.48×`（`8.22s` vs `53.32s`）**、端到端快 **`1.74×`**、`16K B=1 TPOT` 降至 **`15.93 ms`（快 `1.31×`）**，且精度无显著差异（`55/78` vs `58/78`，配对 McNemar $p = 0.375$；如实披露 A100 `sm80` 无硬件 FP8 Tensor Core 时 `B=16` 软件位解包存在计算开销 `57.16` vs `33.62 ms`）；
  2. **字节限额压缩态三级存储池（`L0 HBM <-> --max-l2-gb 锁页内存 <-> 4 线程波次异步预取 L3 NVMe SSD`）**：在物理 NVMe 盘上严卡 **`1.5 GiB` 主机锁页内存上限**服务 `36` 个 `8.25K` 租户（原始 `FP8 KV` 共 `22.1 GiB`），未压缩 `FP8 KV` 在 `1.5 GiB` 内存仅能装 `2` 个租户、向 NVMe 溢出 `20.92 GiB`（3 波次磁盘读写 `62.75 GiB`）；`HayateLLM` 压缩薄目录在 `1.5 GiB` 内存常驻 **`9` 个租户（`4.5×`）**、NVMe 占用缩减 **`3.65×`（`5.74 GiB`）**，靠波次流水异步预取在热态（Waves 2–3）比未压缩 `FP8` NVMe 卸载快 **`1.75×`（`28.05s` vs `49.18s`）**、比纯 GPU `FP8` 重算快 **`2.48×`**，三臂精确密钥召回均为 **`36/36 (100.0%)`**（同时如实报告含首轮在线 SVD 编译 `106.09s` 时 3 波总耗时 `134.13s` vs `104.28s`，约在第 5 波跨过盈亏平衡点）；
  3. **持续增长 Agent 会话的滚动 $O(1)$ 增量单窗秒封（`IncrementalWindowedAgentSession`）**：每攒满一个 `768` 词新窗口仅独立封存该新窗（中位 **`3.53s`/窗**，未满窗轮次 `0.00s`），不重编任何历史窗口——在 8 轮增长台账（`4,628` 词）上末轮延迟比整段重编（`24.28s`）快 **`6.87×`**、累计编译耗时省 **`2.67×`（`22.37s` vs `59.61s`）**，且 100 道跨套件盲测达 **`95/100 (95.0%)`**（追平整段编译 `95.0%` 与 `Full BF16 KV` `94.0%`，$p = 1.0000$，其中动态改口 `16/16`、单轮双跳 `20/20`、通用智商 `16/16`）；
  4. **原生预压缩 `DeepSeek-V2-Lite-Chat` `MLA`（`kv_lora_rank=512, qk_rope_head_dim=64`）实证天花板审计**：27 层真实 `MLA` 原始 `BF16` 已比 `Qwen3-8B` `GQA` 省 `4.74×`（`31.1` vs `147.5 KB/词`），前 `25%` 维度集中 `96.75%` 奇异值能量；事后对 `c_KV` 做 `INT8` 量化（保 `64` 维 `k_R` 为 `BF16`）可再压 **`1.79×`**（KL 仅 `0.0057 bits/tok`，Top-1 一致率 `96.88%`），解耦 `SVD+INT8` 在 `r=256` 可再压 **`2.46×`**（KL `0.0432 bits/tok`，密钥召回追平原生 `MLA`），而继续砍到 `r=128`（`3.85×`）KL 暴涨 **`8.2×` 至 `0.3557 bits/tok`**、密钥召回跌至 `4.17%`，用真机数据坐实原生 `MLA` 的事后无损压缩上限约为 **`1.8×–2.5×`**。
