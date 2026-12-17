# 多级参数化缓存架构（L0–L3 + 父子前缀树）与真缓存内化全维度评测设计规范

日期：2026-11-28  
分支：`feat/hierarchical-parametric-cache`

---

## 1. 设计背景与两大核心补齐目标

此前已合入 `main` 的 Prefix-to-LoRA 运行时仍存在两块明显短板：

1. **架构侧是扁平单层（Flat Slot Pool），缺乏真正的 `Hierarchy`（分层体系）**：
   - 存储上只有“全量 GPU KV”和“手工预装 GPU LoRA 槽”两档，缺少**冷热自动晋升（`L1 Paged KV -> L0 GPU LoRA`）**以及槽位满载时的 **`L0 GPU HBM <-> L2 Host Pinned DRAM <-> L3 NVMe Disk` 多级 LRU 换页机制**；
   - 内容上每条请求只能挂载单个扁平槽位，不支持企业场景常见的**树状前缀继承（`Root 全院/全司通用底座规范 + Child 科室/子服务增量细则`，即 `ΔW = ΔW_root + ΔW_child`）**。
2. **评测侧缺少最直观体现“把真实 KV Cache 压进权重”的记忆型测试覆盖**：
   - 先前的评测偏重通用算法题或规则判断，未能充分回答一个核心质疑：**“如果一段上下文是预训练里 100% 不存在的全新私有 Python SDK 文档，或者一段包含『第 4 轮定方案、第 17 轮推翻重改』的 24 轮长对话历史，把原文彻底删光（0 历史 token）之后，模型仅靠那几 MB 权重还能不能写出可运行的私有 API 调用代码、准确回忆起多轮状态变迁？”**

---

## 2. 双维度 `Hierarchical` 参数化缓存架构设计

### 2.1 存储介质四级金字塔（Storage Hierarchy：`L0 ↔ L1 ↔ L2 ↔ L3`）

在 `tinyvllm/lora/hierarchical_cache.py` 中实现 `HierarchicalParametricCacheManager` 并接入 `LLMEngine`：

- **`L1`（温热无损层：Native Paged Prefix KV + 热度观测器）**：
  - 首次或低频到达的长前缀（`hit_count < promote_threshold`）不触发任何权重加载开销，直接走引擎原生 Paged Prefix KV 块共享（100% 无损服务冷启动流量）；
  - 当某前缀命中次数达到 `promote_threshold` 且存在已编译的参数化包时，自动触发 **`L1 -> L0` 热度晋升**：将其激活进 `L0` GPU 槽位并重写裁剪后续请求输入。
- **`L0`（极热极速层：GPU HBM Active LoRA Slot Pool，受限槽位数 + LRU 淘汰）**：
  - 仅在 GPU 显存中保留少量最活跃槽位（如 `max_gpu_slots = 2 ~ 8`）；
  - 维护精确访问时钟；当新热前缀晋升而 `L0` 已满时，自动挑出最久未使用的槽位（且非当前活跃父槽位）降级换出至 `L2`。
- **`L2`（次冷高速换页层：Host Pinned Memory Pool）**：
  - 在 CPU 锁页内存（`pin_memory=True`）中保存预切分、预缩放的 BF16 `(A, B)` 连续张量块；
  - 当请求命中位于 `L2` 的前缀时，通过专用 `torch.cuda.Stream` 执行 `non_blocking=True` PCIe `H2D` 拷贝升入 `L0`（`7.31 MiB` 实测 PCIe 换入仅需亚毫秒至 1 毫秒级，相比从 CPU 内存拉回 `450 MiB` 原始 KV Cache 快 **`30× ~ 60×`**）。
- **`L3`（极冷归档层：NVMe Disk Store）**：
  - 当 `L2` 锁页内存达到上限或执行持久化归档时，将预打包张量与 `SHA256` 摘要落盘至 `L3` 目录；再次命中时自动按 `L3 -> L2 -> L0` 链路恢复。

### 2.2 内容前缀树继承（Content Tree Hierarchy：`Parent Root + Child Leaf` 双槽位叠加）

- **运行时双槽位叠加通道**：
  - `SamplingParams` 与 `Sequence` 新增 `lora_parent_slot_id: int = 0`；
  - `Context` 与 `ModelRunner`（含 `[1..64]` 全部 CUDA Graph 静态捕获缓冲区 `graph_vars["lora_parent_token_slot_ids"]`）同步传递每个 token 的父槽位 ID；
  - `QKVLoRASlotPool.apply` 与 `LinearLoRASlotPool.apply` 在 `parent_slot_ids` 存在非零槽位时，在单次前向中无分支计算 `base(x) + ΔW_parent(x) + ΔW_child(x)`。
- **前缀树匹配器（`register_hierarchical_prefix`）**：
  - 支持注册 `[Root 长前缀] + [Child 子前缀]` 组合规则，入口一次性剥离父子两段静态长文（如 `3,400 -> 80` tokens），自动为 `Sequence` 同时绑定 `(lora_parent_slot_id, lora_slot_id)`。

---

## 3. 全维度“真 Cache 压入权重”评测基准设计（`experiments/hierarchical_cache_bench/`）

专门设计 **裸模型必然得 `0%`（预训练绝对未见过）** 的四组硬核测试，全面覆盖 KV Cache 的核心记忆形态：

1. **测试集一：全新未见私有代码库 API 记忆（`PrivateSDK-KV`，16 道可执行编程题）**
   - 构造一套现实世界不存在的内部分布式协调库 **`ChronoMeshSDK v2.4`**（`~3,200` tokens 文档，含 `ChronoClient`、`EpochTicket`、`FencedBatch`、`LeaseConflictError` 等专有类名、非直觉必选关键字参数、状态码与返回值结构）及真实可运行的 Python 参考库实现；
   - **裸底座无文档必为 `0 / 16`**；删除全部 SDK 文档后，检验挂载 `L0` LoRA 的模型能否仅凭权重记忆写出通过真实 Python 单元测试的 SDK 调用代码。
2. **测试集二：24 轮长对话多跳状态与推翻记忆（`EpisodicSession-KV`，20 道追问题）**
   - 构造一段 `~3,600` tokens 的 24 轮双工程师线上排障与架构变更对话记录（包含早期第 3/6/9 轮设定的端口、超时阈值、负责人，以及第 15/19/22 轮因压测故障**推翻并修改**后的新参数）；
   - **清空全部 24 轮历史对话（0 历史 token）**，直接提问第 25 轮的精确状态题与推翻原因题（裸底座 `0 / 20`），检验权重对会话演进状态的真实保留度。
3. **测试集三：树状前缀父子叠加组合能力（`HierarchicalTree-KV`，16 道跨层组合题）**
   - **父节点 `Slot_Root`**：`ChronoMesh` 核心连接与票据协议（训练一次，固定不动）；
   - **子节点 `Slot_ChildA`**：`QuotaLedger` 计费配额子模块增量文档；
   - **子节点 `Slot_ChildB`**：`GeoFailover` 跨区容灾子模块增量文档；
   - 测试同时依赖“父协议 API + 子模块 API”的复合编程任务，对比单挂父槽、单挂子槽与 **`tinyvllm` 双槽叠加 (`ΔW_root + ΔW_child`)** 的真实通过率。
4. **测试集四：真实 `tinyvllm` 6 租户 `L1 -> L0 -> L2 -> L3 -> L0` 生命周期与 PCIe 换页压测**
   - 将 GPU `L0` 严格限制为仅 `2` 个物理槽位，模拟 6 个不同专有前缀租户交替突发请求：
     - 验证冷请求（第 1~2 次）走 `L1` 原生 KV Cache 零编译开销，第 3 次自动晋升 `L0`；
     - 验证多租户争抢 `2` 个 GPU 槽位时，`L0 <-> L2 (Pinned DRAM) <-> L3 (NVMe)` 自动 LRU 换入换出 **100% 数值无损**；
     - 实测 **`L2 -> L0` 权重 Cache PCIe 换入延迟（`~0.5 ms`）** 正面对标 **CPU 内存池卸载 `450 MiB` 原始 KV Cache 的 PCIe H2D 传输延迟（`~25–35 ms`）**，量化多级架构下的跨介质换页加速比。
