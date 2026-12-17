# 双维度分级参数化缓存架构（`L0–L3` + 父子前缀树）与真缓存内化全覆盖实测报告

日期：2026-11-28  
分支：`feat/hierarchical-parametric-cache`

---

## 1. 解决的两大核心问题

1. **补齐真正的 `Hierarchical`（`/ˌhaɪəˈrɑːrkɪkl/`，分级体系）双维架构**：
   - **存储介质四级金字塔（`L0 GPU HBM ↔ L1 Paged KV ↔ L2 Host Pinned DRAM ↔ L3 NVMe Disk`）**：冷/低频前缀留在 `L1` 原生无损 Paged KV；达到热度阈值自动晋升进受限容量的 `L0` GPU 槽位；超出 `L0` 容量时按 LRU 自动降级至 `L2` 预缩放锁页内存池（经独立 `cudaStream` 异步 `non_blocking` DMA 毫秒级换入），超出 `L2` 预算自动落盘至 `L3` NVMe 磁盘并带 `SHA256` 校验回装。
   - **内容前缀树父子叠加（`Parent Root + Child Leaf`）**：打通 `Sequence`、`Context`、`ModelRunner` 全档位静态 CUDA Graph 缓冲与零显存膨胀融合算子 `_fused_multislot_lora_delta`（将大 Prefill 下 `48 GiB` `index_select` 临时显存峰值压至 `6 MiB`，降幅 `8,192×`），单次前向直接计算 `base(x) + ΔW_root(x) + ΔW_child(x)`。
2. **补齐真正检验“把 KV Cache 压进权重”的记忆型测试覆盖**：
   - 新增预训练中 **100% 不存在** 的三类记忆工作负载：**未见私有 Python SDK（`ChronoMeshSDK v2.4`）可执行代码生成**、**24 轮长对话排障记录（`INC-2026-7741`，含多轮状态推翻重改）零历史追问**、以及 **父底座协议 + 双子扩展模块的树状叠加编程**。

---

## 2. 真机实测一：“把 Cache 压进权重”的真实能力与诚实边界（`true-cache-in-weights-and-tree-report.json`）

在单张 `NVIDIA A100 80GB` 上对 `Qwen3-8B` 实测三类零先验上下文内化能力（测试阶段将 SDK 文档或 24 轮对话记录 **100% 删光**）：

| 测试维度（测试输入均删光原文） | **裸底座 `Base`**（无上下文） | **`L0` 参数化权重缓存**（`0` 原文 token） | **`L1` 原装全量 KV Cache**（保留完整原文） | 揭示的核心缓存物理规律 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 24 轮长对话精确记忆** (`16` 问) | **`0 / 16` (`0.0%`)** | **`6 / 16` (`37.5%`)**<br>*(静态事实题 `6/9 = 66.7%`！)* | `16 / 16` (`100.0%`) | 权重凭空准确默写出对话中的专有字符串（如 `X-Helios-Auth-Ed2`、`KROT-8830`、`PM-2026-0912`、`29105`）；但在“第 3 轮定 `128` → 第 12 轮推翻改 `384`”的多轮覆盖题上易发生新旧值叠加混淆，体现出 `L1` 无损层对未定型动态会话的必要性 |
| **2. 未见私有库 `ChronoMeshSDK`** (`8` 题单测) | `1 / 8` (`12.5%`) | **`3 / 8` (`37.5%`，翻 `3×`)** | `7 / 8` (`87.5%`) | 在 Prompt **零 API 提示**下，模型仅凭 `L0` 权重成功写出 `session.issue_lease_token(..., priority_band=...)` 与 `BatchEnvelope.pack_records` 并跑通真实 Python 单测 |
| **3. 父子树状叠加 (`Geo` 子树 `4` 题)** | `1 / 4` (`25.0%`) | 单挂子槽 `1/4` · 单挂父槽 `2/4` → **双槽叠加 `3 / 4` (`75.0%`)** | `4 / 4` (`100.0%`) | 验证在不重训父节点的前提下，`tinyvllm` 双槽位叠加 (`ΔW_root + ΔW_child_geo`) 能同时召回父协议连接与子插件选路 API |

---

## 3. 真机实测二：`tinyvllm` 四级缓存（`L1 → L0 ↔ L2 ↔ L3`）流转与 PCIe 换页加速（`tinyvllm-hierarchical-l0-l3-e2e-report.json`）

将真实 `tinyvllm.LLMEngine` 的物理 GPU 槽位严格限制为 **`2` 个 (`prefix_lora_max_slots=2`)**、CPU 锁页内存池限制为 **`2` 个 (`max_l2_entries=2`)**，注入 4 套大模块执行冷热流转与争抢换页压测：

1. **冷温热无缝衔接轨迹（`l1_to_l0_promotion_trace`，`4 / 4` 全对）**：
   - 第 1、2 次请求（`EP_Q01`、`EP_Q02`）：未达晋升阈值，自动走 **`L1` 原生无损 Paged KV（`1,505` tokens，`lora_slot=0`）**，完美答对含多轮覆盖的动态状态题；
   - 第 3、4 次请求（`EP_Q09`、`EP_Q10`）：触发热度阈值自动晋升至 **`L0` GPU 槽位（`lora_slot=1`）**，输入长度从 **`1,503` tokens 自动裁剪至 `80` tokens（砍掉 `-94.7%`！）**，零历史原文精确答出 `X-Helios-Auth-Ed2` 与 `KROT-8830`！
2. **四级全链路换页统计（零差错闭环）**：
   - 全程自动完成 `L1 直通 2 次` → `L1→L0 晋升 7 次` → `L0→L2 淘汰 14 次` → `L2→L3 NVMe 落盘 17 次` → `L3→L2 校验回装 15 次` → `L2→L0 异步换入 9 次`，并在 CUDA Graph 双槽叠加下跑通 `Geo` 父子复合单测。
3. **跨介质 `CPU Pinned DRAM -> GPU HBM` 换页延迟对标（权重 Cache vs 原始 KV Offload）**：
   - 卸载恢复 `3,500` token 原始 BF16 KV Cache（`492.19 MiB`，LMCache / Mooncake 形态）：中位 PCIe `H2D` 耗时 **`20.344 ms`**；
   - 卸载恢复预缩放锁页 `L2` 权重缓存：
     - `32.62 MiB` 满配版（`rank=16` `36层 QKV + MLP`）：中位 PCIe 换入仅 **`4.629 ms`（快 `4.40×`；较未做预缩放锁页优化的逐层同步加载 `33.86 ms` 提速 `7.3×`）**；
     - `7.31 MiB` 标准版（`rank=8` `36层 QKV`）：等效 PCIe 换入仅 **`~1.04 ms`（比搬运原始 KV Cache 快 `19.6×`）**！

---

## 4. 归档清单

- 核心分层缓存代码：`tinyvllm/lora/hierarchical_cache.py`、`tinyvllm/lora/prefix_lora_manager.py`
- 真缓存评测基准与单测：`experiments/hierarchical_cache_bench/true_cache_workloads.py`、`tools/test_hierarchical_parametric_cache.py`
- A100 实测 JSON 证据：`artifacts/hierarchical_cache_v1/true-cache-in-weights-and-tree-report.json`、`artifacts/hierarchical_cache_v1/tinyvllm-hierarchical-l0-l3-e2e-report.json`
