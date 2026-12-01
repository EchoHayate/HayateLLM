# HayateLLM

HayateLLM 是一个用 PyTorch 和 Triton 写的 LLM 推理引擎，起步参考
[nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)。
主要在 Qwen3-0.6B / 8B 与 Llama-3.1-8B 上做实验：从分页 KV cache 和多卡推理，到量化、
稀疏 attention、连续多步 decode，再到 `L0–L3` 分级时序参数化缓存。Qwen3.5 的混合状态与 MTP 也有单独的实验路径。

## Features

- **Runtime** — Paged KV cache、自动前缀复用、chunked prefill、混合调度、tensor parallel。
- **Decoding** — CUDA Graph、Exact Greedy Decode Burst、n-gram / SAM / learned draft。
- **Attention** — Quest 动态选块、Triton fused scoring、blockwise attention。
- **Memory** — 权重与 KV cache 量化、A8 / SmoothQuant、CPU offload、KV staging、`L0–L3` 分级弹性时序 Prefix-to-LoRA 参数化缓存。

## Spotlight

### 分级弹性时序参数化缓存（`L0–L3` Prefix-to-LoRA）与信息论边界

自动前缀复用（APC）省掉了重复 prefill，但 decode 每生成一个新 token 仍需从 HBM 扫描数千 token 的共享前缀 KV；高并发下容易打满显存带宽甚至触发 OOM，多租户长会话并存也会迅速耗尽块池。

这里把高频复用的规则前缀、父子模块文档与已冷却历史会话蒸馏进 `2.19–81.56 MiB` 的 BF16 LoRA 槽位，并与原生 Paged KV 组成四级分层体系（`L1 Paged KV → L0 GPU 槽位池 ↔ L2 预缩放锁页 DRAM ↔ L3 NVMe`）：
- **运行时融合与弹性扩容**：零显存膨胀融合算子将 `65K` token 大预填充中间缓冲从 `48 GiB` 压至 `12 MiB`，同一套静态 CUDA Graph 同时支持父子双槽位叠加（`Root + Child`）与按轮次坐标 `lora_rank_pos` 的多时间切面混合解码；槽位池支持几何倍增在线无损扩秩（`r = 4 → 8 → 16 → 32` 自动重绑 CUDA Graph），后台 `SharedWeightQwen3CoDistiller` 与前台引擎零拷贝共享同一份底座权重穿插微步蒸馏。
- **因果时序分片消除多轮改口干涉**：按时间阶段冻结前序低秩切片、仅在新增秩通道上训练状态跃迁残差并配合正弦时间门控截断 $\tau_r \le \hat{\tau}(q)$，既解决静态权重下新旧设定叠加抵消的问题，又不销毁早期历史状态。

这套机制有清晰的信息论与系统边界：
- **有损缓存区与适用分工**：单段上下文纯 KL 蒸馏受数据处理不等式约束，工程价值集中在 **`10×–60×` 显存压缩与缩短序列加速区**（`2×–3×` 温和压缩直接用 `INT8 KV` 即可）。在结构化规则与公开 `LongMemEval` 状态更新任务上显著优于 `SnapKV`、稠密 `RAG` 与指数衰减式 LoRA；但在公开 `LoCoMo` 跨月细碎日常闲聊的具体日期原话召回上不及原文片段检索，因此热窗口与细碎漫谈仍应留在 `L1` Paged KV。
- **跨入自进化的条件（`>` 单次长提示词）**：只有引入 **`Pass@K` 沙箱验真筛选**（向权重注入外部裁判提供的淘汰比特）或 **超上下文窗口规模的持续历史经验累积**，参数化权重才能突破单次长提示词上限。

[运行时实现](tinyvllm/lora/prefix_lora_manager.py) ·
[分级缓存与零拷贝合流](tinyvllm/lora/hierarchical_cache.py) ·
[时序分片与扩秩报告](experiments/hierarchical_cache_bench/20261128-temporal-overwrite-and-elastic-rank-results.md) ·
[公开基准双家族盲测报告](experiments/hierarchical_cache_bench/20261129-publication-closure-public-benchmarks-and-coserving-results.md)

### Decode Burst

CUDA Graph 减少了 kernel launch 开销，但普通 decode 仍要在每个 token 后回到
CPU。Decode Burst 把这个往返挪到一组 token 的末尾：GPU 上产生的 token 直接作为
下一步输入，连续执行 K 次，再统一回传结果、提交 KV 和序列状态。

没有 draft model，也没有猜测或接受率：**每个 token 仍然执行一次目标模型 forward**。
实现中包含固定 K8 和按上下文选择 K8 / K16 的策略。它省下的是同步、调度和
元数据处理，代价是 CPU 要等一组 token 算完才能看到结果。
[实现](tinyvllm/engine/exact_greedy_decode_burst.py) ·
[实验记录](docs/superpowers/audits/2026-08-24-context-gated-elastic-exact-burst-audit.md)

### KV8 + Quest

Quest 只读取选中的 KV blocks，但选块本身也要花时间。固定 top-k 在小 batch 下
反而会拖慢 KV8 decode，所以这里加了一个 batch 级判断：预计省下的反量化工作量
够大才选块，否则走 KV8 full attention。评分和 block summary 更新也做了 Triton fusion。
[实验记录](docs/kv-sparse-attention.md)

### W4A8 的长上下文修复

W4A8 + SmoothQuant 最初能生成文字，但长文检索会复读、丢信息。逐层消融后，
在这组 Qwen3-8B 实验里，保留尾部 4 层的浮点激活比保留首部 4 层更有效，
needle 召回达到 96.7%。相关配置和中间失败结果都留在
[量化日志](docs/qwen3-8b-fixes.md)里。

## Benchmarks

以下是几组已记录的对照，不是同一次测试，也不是把所有开关打开后的总收益。

| 实验 | 工作负载 | 对照与结果 |
| :--- | :--- | :--- |
| **CUDA Graph** | Qwen3-0.6B · A100 · TP1 · B=8 | eager **259.55** → graph **2342.10 tok/s** |
| **Decode Burst** | Qwen3-0.6B · A100 · TP1 · B=1 · context 256 / 2048 | 固定 K8 → 自适应 K8/K16：TPOT 中位数 **−2.85%**，P95 **−2.13%** |
| **Quest + fused score** | Qwen3-8B · 16K needle | 相对 full attention，吞吐 **+4.5%–6.8%**，召回 **100%** |
| **KV8 + 自适应 Quest** | Qwen3-8B · A100 · TP1 · eager · context 8192 · B=8–19 | 相对 KV8 full，decode step 延迟 **−26.7%–43.5%** |
| **W4A8 + SmoothQuant** | Qwen3-8B · 长上下文 needle | 尾部 4 层保留浮点激活，召回 **96.7%** |
| **Prefix-to-LoRA (SDPA 并发)** | Qwen3-8B · A100 · prefix 3050 + query 450 · B=32 / 64 | B=32 额外显存 **23.1 → 3.4 GiB**，吞吐 **+50.6%**；B=64 Warm KV **OOM** → LoRA **1095.6 decode tok/s** |
| **Prefix-to-LoRA (4 领域多槽位)** | Qwen3-8B · tinyvllm CUDA Graph · 32 并发 (代码/医/法/通用) | 相对 3 领域 Warm APC，峰值 Paged KV 块 **−39.8%**（省 **1.30 GiB**），吞吐 **+4.66%**，跨界污染 **0/136** |
| **Prefix-to-LoRA (公开 BBH)** | Qwen3-0.6B / 8B · N=120 × 3 seeds · 12-shot CoT 蒸馏 | 0.6B：**9.2%** (0-shot) → **50.0%±0.8%** (`p<2e-11`，超长提示词 **48.3%**）；8B：**13.3%** → **62.5%±3.0%** (`p<5e-15`) |
| **KV 压缩帕累托对照** | Qwen3-8B · N=40 合同规则 · ~10× 显存压缩档位 | 同为 ~50 MiB 驻留与 ~14.5s 耗时，`SnapKV-10%` **2.5% (1/40)** → `LoRA+微残差` **42.5% (17/40)** |
| **时序分片与在线动态扩秩** | Qwen3-8B · tinyvllm 单槽 CUDA Graph · 24 轮改口 / 4 会话 48 事实 | 7 道中途改口 **0/7 → 7/7**，三时间切面 29 问并发 **96.6% (28/29)**；4 会话固定 `r=1` **37.5%** → 渐进扩秩 `r=8→32` **85.4% (41/48)** |
| **公开 LongMemEval 全集盲测** | Llama-3.1-8B / Qwen3-8B · ICLR'25 全量 78 段状态更新 (148 问/模型) | Llama-3.1 最新态 **67.9%** vs RAG **37.2%** (`p=1.8e-4`)，首会话保留 **70.0%** vs 衰减 LoRA **10.0%** (`p=5.1e-12`)；Qwen3 双切面 **45.3%** vs RAG **29.1%** |
| **L0–L3 多租户换页与合流** | Qwen3-8B · A100 · 11.6K 上下文 81 请求切换 / 160 请求同卡合流 | 单会话状态 **1632.6 → 81.6 MiB (−95%)**，吞吐 **2.45 req/s**（官方 `vLLM v0.11.2` 冷驱逐 **0.86**、`LMCache` 换页 **1.23**、RAG **1.42**）；异步微步合流消除 **1.93×** 停机尖峰 |

<details>
<summary>测试条件、代价和没通过的实验</summary>

- **CUDA Graph**：上表输入长度 256、输出长度 64。另一组 B=16、输入 1024、
  输出 256 的对照是 517.19 → 4421.90 tok/s。都是 decode 吞吐，不包含模型初始化。
  [记录：§18](docs/qwen3-8b-fixes.md)
- **Decode Burst**：表中是 K8/K16 对固定 K8 的增量收益，不是相对普通 decode 的收益。
  验证范围为单请求 greedy、非流式、`ignore_eos=True`；K16 最大主机可见间隔约 37 ms，
  当前默认关闭。[记录](docs/superpowers/audits/2026-08-24-context-gated-elastic-exact-burst-audit.md)
- **Quest fusion**：score-only 微基准的 9–22× 加速只属于评分 kernel，
  不能当作端到端加速。[记录：§22](docs/qwen3-8b-fixes.md)
- **KV8 自适应策略**：B=4/6 回退到 KV8 full，仍有约 1%–1.5% 的额外延迟；
  配套固定 needle 测试中，两条路径均为 25/25。[记录](docs/kv-sparse-attention.md)
- **Prefix-to-LoRA 边界与未通过分支**：① 推理前零参数隐藏层路由探针在异类题上关断率 100%，
  但短题干上同机制题召回率仅 25.0%（3/12），已放弃并改走训练期 KL 零空间约束；
  ② 将 `~1e-4` 量级的 $\Delta W$ 原地合并回 BF16 底座权重会被 7-bit 尾数吞噬（代码集 `8/24 → 6/24`），
  因此运行时保留独立 BF16 `(A, B)` 走旁路计算；③ 开启 Warm APC 时离线蒸馏一块 LoRA 需约 2 分钟，
  低并发单请求需万次级复用才摊平训练耗时，一次性冷启动长文档仍应直接走 KV cache；④ 在公开 `LoCoMo` 11.6K 日常闲聊的细碎单次日期问答上，轻量 `r=4`/片自蒸馏（`17.3%`）不及原文检索 `RAG Top-2`（`30.9%`）；单租户 100% 命中 HBM `L1` 前缀缓存时需约 `243` 次查询才收回单切片 `4.49s` 蒸馏算力（多租户换页下 `6–15` 次回本）。
  [记录](experiments/lora_necessity/20261125-hybrid-mlp-and-kv-serving-results.md) ·
  [六大边界闭环](experiments/cross_domain_prefix_lora/20261126-six-vulnerabilities-resolution-report.md) ·
  [全流程实验编年史](docs/2026-11-29-parametric-cache-full-experiment-chronicle.md)
- **Cohort Burst**：多请求版本在正式负载下出现输出不一致和尾延迟回归，未通过。
  [复盘](artifacts/slo_cohort_burst/20260914-canonical-960fde15-r1/final_bundle/report.md)
- **推测解码**：提案、验证、接受前缀提交和拒绝后缀回滚已有实现；adaptive n-gram、
  SAM 和 router 的历史实验没有通过各自门槛，learned drafter 也不能据此宣称整体完成。
  [历史结果](docs/experiment-history.md) ·
  [阶段审计](docs/superpowers/audits/2026-08-16-phase1-completion-audit.md)

历史结果绑定当时的源码和配置，不代表当前 HEAD 已重新跑过整套 GPU 验证。

</details>

## Notes

| 代码 | 记录 |
| :--- | :--- |
| [Engine / Scheduler / KV](tinyvllm/engine/) | [APC 与前缀复用](experiments/prefix_cache/README.md) |
| [Multi-slot Prefix LoRA](tinyvllm/lora/) | [跨领域与帕累托边界报告](experiments/cross_domain_prefix_lora/20261126-six-vulnerabilities-resolution-report.md) |
| [Attention / Triton kernels](tinyvllm/layers/) | [KV 稀疏 Attention](docs/kv-sparse-attention.md) |
| [Models](tinyvllm/models/) | [Qwen3-8B 工程日志](docs/qwen3-8b-fixes.md) |
| [Speculative decoding](tinyvllm/speculative/) | [历史实验汇总](docs/experiment-history.md) |
| [Profiler / tests / verifiers](tools/) | [Light Doc Cache](experiments/light_doc_cache/README.md) |

设计和审计在 [`docs/superpowers/`](docs/superpowers/)，部分实验的原始数据不随仓库分发。
