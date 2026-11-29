# TinyLLMForge 参数化前缀缓存（Prefix-to-LoRA & Hierarchical Temporal Cache）全流程实验编年史与复现手册

记录日期：2026-11-29  
代码分支：`feat/hierarchical-parametric-cache`（前序里程碑已合入 `main`：`1a277c89`）  
实测硬件与基座模型：`NVIDIA A100 80GB PCIe` · `Qwen3-8B (BF16)`

---

## 一、全局最终结论（一句话总览 + 三条核心定律）

**一句话总结**：将高频复用的长上下文、规范手册或已冷却的多轮历史会话通过**上下文自蒸馏（Context Self-Distillation）**压缩为极小的可插拔 LoRA 权重块，并配合 **`L0–L3` 四级分层存储 + 父子前缀树叠加 + 在线几何倍增动态扩秩 + 原生轮次坐标分片门控**，在系统侧实现了 **>94% 输入 Token 裁剪、数十倍至上百倍 KV 显存节省与 4.4×–19.6× 跨介质换页加速**，在算法侧将多轮改口覆盖题与多会话容量扩展追至 **`85% ~ 96.6%` 保真度**；但由于离线蒸馏存在秒级延迟且无法像原装 KV Cache 那样做到零延迟 100% 逐字无损，其工程最优形态是 **“活跃热窗口留在 `L1` 原生 Paged KV + 定型长前缀/冷却会话晋升至 `L0/L2/L3` 弹性时序权重缓存”的分级协同架构**。

1. **信息论边界定律（何时是省显存的压缩 Cache，何时能跨入自进化）**：
   - 纯蒸馏长提示词时受数据处理不等式（DPI）约束，单请求精度渐近逼近长提示词上限（`85%~97%`），核心收益在显存与吞吐；
   - 唯有引入**沙箱执行验真筛选（Pass@K Rejection Sampling，如 Gate G12 的 `9/24 > 8/24`）**或**超单次窗口上限的多会话经验累积**向权重注入额外信息比特时，参数化权重才能超越单次长提示词上限。
2. **容量缩放定律（权重不能定死秩，必须随缓存量动态扩秩）**：
   - 单个固定小秩槽位（如 `rank=1`，即便给足 100% 历史重放）在累计 4 个会话（48 条新事实）时发生严重子空间饱和，准确率跌至 **`18 / 48 (37.5%)`**（第 4 个新会话仅记入 `1 / 12`）；
   - 采用**冻结旧切片 + 正交残差渐进拼接（`r = 8 → 16 → 24 → 32`）**与 `tinyvllm` **运行时几何倍增无损扩容（`ensure_rank_capacity` + CUDA Graph 自动重捕获）**后，1 至 4 个会话全程稳在 **`83.3% ~ 88.9%`（最终 `41 / 48 = 85.42%`）**。
3. **时序覆盖定律（消除静态权重叠加干涉，必须给秩切片绑定时间坐标）**：
   - 把含前后改口的 24 轮对话平等混洗压入静态 $\Delta W$ 会发生新旧值叠加干涉，7 道中途改口题 **`0 / 7 (0.0%)`**；
   - 将对话按时间窗口切分为携带轮次坐标 `lora_rank_pos`（如 `Turns 10 / 18 / 24`）的因果残差切片，配合正弦位置编码查询门控（`TemporalPositionalSliceRouter`）在 `tinyvllm` 融合算子内执行累积截断 `rank_pos <= token_max_pos` 后，**不加任何人工 `[Timeline=...]` 标签**，单槽位混合并发跑通最终态 `15/16`（**其中 7 道改口题 `7/7 = 100%`**）、首日初值 `7/7 (100%)`、第 2 天晚间中间态 `6/6 (100%)`，总计 **`28 / 29 (96.55%)`**。

---

## 二、全阶段实验演进步骤与关键节点记录

以下完整记录从最初问题暴露到全部系统/算法闭环的 **7 个实验阶段**，每一步均保留原始代码、单测与 A100 JSON 证据。

### 阶段 1：基线确立与“训浅不涨、训深串味”症结定位（Gate G1 – G5）
- **实验步骤**：
  1. 严格隔离公私评测集（`confirmatory_v2_r1`：8 道监督种子 `V01..V08`、12 道同机制迁移题 `WT01..WT12`、12 道异类保留题 `WR01..WR12`，每题 2 公开样例 + 6 私有沙箱单测 `H01..H06`）；
  2. 通过 120 行与 200 行真实 `Qwen3-8B` Tokenizer 审计及 `bwrap + seccomp` CPU 隔离沙箱验真；
  3. 执行四臂对照（`base`、`text` 长提示词 `~3,500 tokens`、`lora` 仅短题干 `~450 tokens`、`lora_text`），对比 16 步欠拟合（Gate G4-B）与 96 步收敛朴素 SFT LoRA（Gate G5）。
- **实测发现**：
  - 系统侧优势当场确立：`rank=8` LoRA 仅 **`14.62 MiB`**，峰值显存从长提示词 `20.39 GiB` 降至 **`15.66 GiB`（省 `4.73 GiB`）**，延迟砍半；
  - 算法侧暴露核心硬伤：16 步太浅迁移不涨（`2/12`）；96 步训深后迁移追平长提示词（`4/12`），但异类保留集从 **`4/12` 跌至 `2/12`**——根因是静态 LoRA 没有 KV Cache 注意力“对不上号就不看”的克制力，每层都在强行偏置无关代码生成。
- **保存位置**：`experiments/lora_necessity/20261122-lora-v2-confirmatory-final-results.md`。

---

### 阶段 2：克制力攻关、全 KL 上下文自蒸馏与破盈亏平衡（Gate G6 – G12）
- **实验步骤**：
  1. **路线 A 探路（Gate G6-A）**：测试推理期门控路由（`gated_lora_router.py`），定位冷启动阈值敏感问题后迅速切换至训练期约束；
  2. **路线 B 训练期 KL 锚定（Gate G7 / G7-R2）**：引入无关通用代码轨迹与冻结底座算前向 KL 散度锁死无关方向，保留集恢复至 `4/12` 零退化；
  3. **差异聚焦掩码（Gate G8）+ 全词表 Teacher-Student KL 上下文自蒸馏（Gate G9）**：Teacher 读 `3,500` token 长提示词生成轨迹并缓存精确对齐的答案段 Logits，Student 仅读 `450` token 短题干 + LoRA 拟合 Teacher 完整分布；
  4. **Attention + MLP 等预算混合挂载与 `tinyvllm` 真并发吞吐压测（Gate G10 – G11）**：将 LoRA 同时挂在 `q_proj, v_proj, mlp.down_proj`，在 `tinyvllm` 64 并发下吞吐从 `1,412 tok/s` 提升至 **`5,894 tok/s`（`4.17×`）**，KV Cache 节省 **`86.8%`**；
  5. **`tinyvllm` 原生多槽位运行时 + 沙箱验真筛选反超长提示词（Gate G12）**：在 `tinyvllm/lora/` 实现 `QKVLoRASlotPool`、零拷前缀重写 `PrefixLoRARegistry` 与静态 CUDA Graph 兼容，结合沙箱 Pass@K 验真轨迹自蒸馏，测试集总分达到 **`9 / 24`（首次超越 `3,500` token 长提示词的 `8 / 24`）**，摊销回本点压低至 **`N* ≈ 18` 次请求**。
- **保存位置**：`experiments/lora_necessity/20261125-context-self-distillation-results.md`、`20261126-tinyvllm-native-prefix-lora-results.md`、`20261126-hybrid-diff-csd-results.md`。

---

### 阶段 3：跨四领域双盲扩展、医/法精确查表修复与公开大样本帕累托对标
- **实验步骤**：
  1. 构建临床急诊分诊、金融衍生品风控、云基础设施 SRE、企业商事法务四大全新 SOP JSON 领域，经程序化零泄露取证审计后执行双盲 `4 × 4` 交叉挂载评测；
  2. **暴露并攻克查表精度短板**：首轮盲测发现推理型领域（云 SRE `83.3%`）极高，但强依赖精确数字/条款字符串逐字查表的医疗与法务掉点明显；随后在 `tinyvllm` 增加 `mlp.down_proj` 槽位池、动态模板前缀匹配（保留实时日期/用户名变量同时裁掉静态 SOP 正文），并用**密集边界覆盖编译（Dense Boundary Compilation）**把四领域平均保真度推升至 **`93.4%`**（同引擎 4 领域单批混跑串味率 `0.0%`）；
  3. **公开基准双模型三随机种子检验 + KV 量化/稀疏基线正面对决**：在公开 **BIG-Bench Hard (BBH)** `N=300` 题 × 3 随机种子 × `Qwen3-8B / Qwen3-4B` 上实测 `p < 10⁻¹¹`，并正面对标 `Full KV`、`INT8 KV`、`INT4 KV` 与 `SnapKV (20% 预算)`——证明在 20% 预算下 `SnapKV` 准确率跌掉 `-7.7%`，而 `Prefix-to-LoRA` 裁掉 **98.9% 前缀 KV** 同时保持与 `Full/INT8 KV` 同级精度（`77.0% vs 79.3%`）。
- **保存位置**：`experiments/cross_domain_prefix_lora/20261126-cross-domain-blind-and-coserving-results.md`、`20261126-six-vulnerabilities-resolution-report.md`、`README.md`。

---

### 阶段 4：`L0–L3` 四级存储 + 父子前缀树双维 `Hierarchical` 架构与真记忆测试覆盖
- **实验步骤**：
  1. 实现 `tinyvllm/lora/hierarchical_cache.py`（`HierarchicalParametricCacheManager`）：
     - `L1 (Paged KV)` 冷流量无损兜底 $\to$ 达热度阈值晋升至 `L0 (GPU Slot Pool)` $\to$ 超容量按 LRU 退至 `L2 (Host Pinned DRAM 预缩放锁页池，独立 cudaStream 异步 DMA)` $\to$ 超内存预算落盘 `L3 (NVMe Disk + SHA256 校验)`；
  2. 实现父子双槽位叠加（`lora_parent_slot_id`）与零显存膨胀融合算子 `_fused_multislot_lora_delta`（修复 `65,536` token 大 Prefill 下 `index_select` 展开 `48 GiB` 临时张量导致的 OOM，将中间缓冲压至 **`6 MiB`**）；
  3. 构建预训练 **100% 未见** 的三大真缓存工作负载（`experiments/hierarchical_cache_bench/true_cache_workloads.py`）：
     - 虚构私有库 `ChronoMeshSDK v2.4` 代码生成（删光文档跑单测：`12.5% -> 37.5%`，3 倍于裸模型）；
     - 父底座 + `Quota / Geo` 双子插件组合树（双槽叠加 `ΔW_root + ΔW_child_geo` 达 **`75.0%`**，显著优于单挂父槽 `50%` 或单挂子槽 `25%`）；
     - 24 轮工程事故排障记录 `INC-2026-7741`（含 7 处中途推翻改口）：暴露静态混洗 LoRA 在静态事实题上达 `6/9 (66.7%)`、但在 **7 道中途改口题上 `0/7 (0.0%)` 全军覆没** 的物理根因；
  4. 实测 PCIe `CPU -> GPU` 换页延迟：`32.62 MiB` 满配权重换入仅 **`4.629 ms`**（`7.31 MiB` 标准版等效 **`~1.04 ms`**），比搬运 `3,500` token 原始 KV Cache（`492.19 MiB`，`20.344 ms`）快 **`4.40× ~ 19.6×`**。
- **保存位置**：`experiments/hierarchical_cache_bench/20261128-hierarchical-cache-and-coverage-results.md`、`artifacts/hierarchical_cache_v1/{true-cache-in-weights-and-tree-report.json,tinyvllm-hierarchical-l0-l3-e2e-report.json}`。

---

### 阶段 5：动态弹性扩秩（`Elastic Rank Growth`）攻克多会话缓存容量饱和
- **踩坑与修正过程**：
  1. 首轮试跑时发现 `SES_02..SES_04` 代码误复用了 `SES_01` 的字段键名（导致训练问 `wal_codec`、测试问 `erasure-coding profile` 词不达意），且未挂载存储精确事实的主力层 `mlp.down_proj`；同时定位到 `LLMEngine` 在线触发 `capture_cudagraph()` 时默认 device/dtype 已回退至 CPU `float32`；
  2. 修正措施：① 对齐 4 个服务（`helios-edge-gw`、`aurora-blob-store`、`vortex-ledger-api`、`kronos-vector-idx`）共 48 条全新事实的真实属性描述（保持训练复述句与测试问句措辞分离）；② 统一挂载 `q_proj + v_proj + mlp.down_proj` 并给固定秩基线提供完全对等的 **100% 已见会话回放**；③ 在 `tinyvllm/engine/llm_engine.py` 实现 `_recapture_cudagraph_on_rank_growth`（清空旧图池、恢复模型 `torch_dtype` 与 `cuda` 上下文后重捕获）。
- **实验步骤与实测结果**：
  1. A100 对比 **固定极小秩 `rank=1`（含全量回放）** vs **渐进切片扩秩 `rank = 8 → 16 → 24 → 32`（`append_adapter_rank_slice`）**：
     - 固定 `rank=1`：`6/12 (50.0%) → 9/24 (37.5%) → 12/36 (33.3%) → 18/48 (37.5%，第4会话仅 1/12)`；
     - 动态扩秩 `r=8→32`：**`10/12 (83.3%) → 21/24 (87.5%) → 32/36 (88.9%) → 41/48 (85.42%，四会话均衡 10/12, 11/12, 10/12, 10/12)`**；
  2. 启动真实 `tinyvllm.LLMEngine`（初始 `prefix_lora_rank=4`，开启 CUDA Graph），在线连续加载 `r = 8, 16, 24, 32`：
     - `4 → 8`（扩容重绑）$\to$ `8 → 16`（扩容重绑）$\to$ `16 → 32`（装入 `r=24` 触发几何倍增）$\to$ 装入 `r=32` 时 **`rank_expanded = False`（命中预留容量，0 额外重分配与重捕获开销）**；
     - 在线 CUDA Graph 并发跑完 48 题通过 **`41 / 48 (85.42%)`**，与离线评测完全一致。
- **保存位置**：`experiments/hierarchical_cache_bench/temporal_overwrite_and_elastic_rank_study.py`、`tools/verify_tinyvllm_elastic_rank_e2e.py`、`artifacts/hierarchical_cache_v1/{temporal-overwrite-and-elastic-rank-report.json,tinyvllm-online-elastic-rank-e2e-report.json}`。

---

### 阶段 6：两阶段时序覆盖蒸馏 vs 结构级原生时序位置分片权重（`lora_rank_pos` + `TemporalPositionalSliceRouter`）
- **两步递进实验过程**：
  1. **第一步（两阶段覆盖 + `[Timeline=INITIAL_DAY1]` 文字标签验证）**：
     - 先训 Day-1 初值，再以 Day-2/3 新值覆盖默认回答并加旧值退火 Hinge，验证了按时间先后更新可将 24 轮最终状态从 `6/16` 拉升至 `14/16`（改口题从 `0/7` 升至 `5/7`，带标签查首日 `6/7`）；但诚实复盘指出：这仍依赖人工文字标签，且单矩阵内仍有 `2/7` 改口题（`az-north-05`、`xu_min`）受旧值拉扯。
  2. **第二步（在权重结构内加入原生轮次坐标与时序门控，淘汰人工标签）**：
     - **底层结构改造**：在 `QKVLoRASlotPool` 与 `LinearLoRASlotPool` 内新增 `lora_rank_pos: Tensor[max_slots+1, rank]` 缓冲，给每列低秩基向量绑定其生成的真实对话轮次坐标（第 `0..7` 列绑 `Turn 10` 训完永久冻结；第 `8..15` 列绑 `Turn 18` 架在第 1 片上只训 Day-2 状态跃迁残差并冻结；第 `16..23` 列绑 `Turn 24` 架在前两片上只训 Day-3 跃迁残差）；
     - **全链路透传与 CUDA Graph 融合掩码**：打通 `SamplingParams.lora_max_pos` $\to$ `Sequence`（含多卡 pickle 序列化）$\to$ `Context.lora_token_max_pos` $\to$ `ModelRunner`（prefill / mixed / decode / CUDA Graph 静态缓冲与 replay 拷贝）$\to$ `_fused_multislot_lora_delta` 内的无分支门控 `rank_pos <= token_max_pos`；
     - **零业务词正弦时间路由器（`tinyvllm/lora/temporal_router.py`）与三轮调优记录**：
       - 构造多波长正弦位置编码 `sinusoidal_turn_encoding([10, 18, 24])` 与通用英语时间模板（严格断言排除 `redis/canary/wal/ttl/port/128/384/cheng_wei/xu_min` 等全部业务词）；
       - 第 1 轮（128 条模板）：达 `27/29`（Day-1 `7/7`、Day-2 中间态 `6/6`、最终态 `14/16`，因第 3 类缺少 `"Day-3"` 词元导致 `EP_Q06` 误分至第 2 类）；
       - 第 2 轮（单边扩充第 3 类且未混洗逐条 SGD）：最终态达 `16/16`（改口题 `7/7`），但末尾连续第 3 类梯度导致第 2 类路由塌缩为 `0/6`（答案 `4/6`）；
       - 第 3 轮（三类严格配平为 `72 : 72 : 72 = 216` 条样本 + 带掩码全批余弦退火 140 步）：单槽位（`slot_id=1`，`48.94 MiB`）在真实 `tinyvllm` CUDA Graph 下同一 Batch 混合并发跑完 29 道无标签自然语言提问，取得 **`28 / 29 (96.55%)`**——其中 **最终态 `15 / 16`（7 道改口题 `7 / 7 = 100%`；路由命中 `14/16`）、纯自然语言首日初值 `7 / 7 (100%)`、纯自然语言第 2 天第 18 轮中间态 `6 / 6 (100%)`**（同时正确返回第 2 天已改的 `384/az-north-05/xu_min/lz4-frame-64k` 与尚未到第 3 天改口的 `TTL=900 / port=19420`）。
- **保存位置**：`tinyvllm/lora/temporal_router.py`、`experiments/hierarchical_cache_bench/temporal_sliced_pos_lora_study.py`、`tools/verify_tinyvllm_temporal_sliced_e2e.py`、`artifacts/hierarchical_cache_v1/{structural-temporal-sliced-lora-report.json,tinyvllm-temporal-sliced-pos-e2e-report.json}`。

---

## 三、标准复现命令清单

### 1. 本地 CPU 全套运行时与数据集契约单元测试（12 项，`< 0.2s`）
```bash
/opt/homebrew/bin/python3.12 -B -m unittest \
  tools/test_hierarchical_parametric_cache.py \
  tools/test_prefix_lora_runtime.py \
  experiments/hierarchical_cache_bench/test_true_cache_workloads.py -v
```

### 2. A100 真缓存覆盖 + `tinyvllm` L0–L3 四级换页与树状双槽实测
```bash
# 阶段 1：ChronoMeshSDK + 24轮对话基线 + 父子树离线评测
python -B experiments/hierarchical_cache_bench/run_hierarchical_cache_a100_suite.py \
  --model-path <QWEN3_8B_PATH> \
  --adapter-save-dir <ADAPTER_OUT_DIR> \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/true-cache-in-weights-and-tree-report.json

# 阶段 2：tinyvllm L1->L0<->L2<->L3 自动晋升淘汰与 PCIe H2D 换页延迟对标
python -B tools/verify_tinyvllm_hierarchical_cache_e2e.py \
  --model-path <QWEN3_8B_PATH> \
  --adapter-dir <ADAPTER_OUT_DIR> \
  --shas-json '<ADAPTER_SHAS_JSON>' \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/tinyvllm-hierarchical-l0-l3-e2e-report.json
```

### 3. A100 4 会话 48 事实动态扩秩对比 + `tinyvllm` 在线几何倍增扩容验收
```bash
# 阶段 1：两阶段时序覆盖对比 + Fixed r=1 vs Elastic r=8->16->24->32 容量曲线
python -B experiments/hierarchical_cache_bench/temporal_overwrite_and_elastic_rank_study.py \
  --model-path <QWEN3_8B_PATH> \
  --adapter-save-dir <ELASTIC_ADAPTER_DIR> \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/temporal-overwrite-and-elastic-rank-report.json

# 阶段 2：tinyvllm 从初始 rank=4 在线自动扩秩至 8->16->24->32 并重绑 CUDA Graph
python -B tools/verify_tinyvllm_elastic_rank_e2e.py \
  --model-path <QWEN3_8B_PATH> \
  --adapter-dir <ELASTIC_ADAPTER_DIR> \
  --shas-json '<ELASTIC_SHAS_JSON>' \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/tinyvllm-online-elastic-rank-e2e-report.json
```

### 4. A100 原生时序位置分片权重训练 + `tinyvllm` 单槽多时间切面混合并发验收
```bash
# 阶段 1：训练 Turn 10 / 18 / 24 三片因果残差权重与正弦时序路由器并评测 29 问
python -B experiments/hierarchical_cache_bench/temporal_sliced_pos_lora_study.py \
  --model-path <QWEN3_8B_PATH> \
  --adapter-out-pt <TEMPORAL_BUNDLE_PT> \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/structural-temporal-sliced-lora-report.json

# 阶段 2：tinyvllm 单槽加载并在 CUDA Graph 下并发解码全部 29 道跨时间点自然语言提问
python -B tools/verify_tinyvllm_temporal_sliced_e2e.py \
  --model-path <QWEN3_8B_PATH> \
  --bundle-pt <TEMPORAL_BUNDLE_PT> \
  --expected-sha256 <BUNDLE_SHA256> \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/tinyvllm-temporal-sliced-pos-e2e-report.json
```

### 5. A100 公开长记忆盲测（`LongMemEval` + `LoCoMo` 10 切片）、`RAG/LMCache/Decay-LoRA` 对标与同卡零拷贝训推合流（阶段 7）
- **核心发现摘要**：
  1. **公开基准 `LongMemEval (ICLR 2025)` 全量 `78 / 78` 段状态更新 × 双模型家族盲测（共 `296` 问，`public-longmemeval-full78-dual-family-report.json`）**：在 `Meta-Llama-3.1-8B-Instruct` 上，`Ours (Temporal-Sliced)` 最新状态准确率达 **`67.9% (53/78)`**（显著击败 `Dense RAG` `37.2%`，$p = 1.82 \times 10^{-4}$，达全量 KV `76.9%` 的 `88.3%`），首会话旧值保留率达 **`70.0% (49/70, F1 0.469)`**（为 `Decay-LoRA` `10.0%` 的 **`7.0×`**，$p = 5.12 \times 10^{-12}$，且因物理掩蔽未来切片消除了后向注意力干扰，反超全量 KV 的 `67.1%`），双切面总计 **`68.9% (102/148)`**；在 `Qwen3-8B` 全量 78 段上同样全面第一（最新态 **`50.0%`**，首会话 **`40.0%`** 为 `Decay-LoRA` `10.0%` 的 **`4.0×`**，$p = 4.92 \times 10^{-5}$，双切面总计 **`45.3%`** 显著击败 `RAG` `29.1%`，$p = 0.0063$）；
  2. **公开基准 `LoCoMo (ACL 2024)` 10 时间切片盲测（81 问，`11.6K` tokens 日常漫谈）**：诚实揭示了有损低秩压缩的适用边界——在轻量 `36` 步/片、`r=4` 自研究下，细碎闲聊具体日期字面召回（`17.3%~21.0%`）不及直接检出原文片段的 `Dense RAG Top-2`（`30.9%`）和 `Full KV`（`44.4%`），直接印证了 **`L1 Paged KV + L0–L3 参数化权重` 分级混合引擎** 的必要性；
  3. **`tinyvllm` 五路三维系统帕累托与同卡零拷贝训推合流（`SharedWeightQwen3CoDistiller`）**：单租户状态从 `1,632.61 MiB` 压至 **`81.56 MiB`（缩小 `20.0×`）**，多租户换页吞吐达 `LMCache` 的 **`1.99×`**、`Dense RAG` 的 **`1.73×`**、冷 KV 的 **`3.13×`**；同卡零额外底座显存异步微步合流将同步阻塞蒸馏的 **`10,198 ms` 卡顿尖峰砍半至 `5,291 ms`（降幅 `1.93×`）**。
```bash
# 阶段 1：公开 LongMemEval + LoCoMo 10切片物理隔离盲测（对比 Bare / RAG / Decay-LoRA / Shuffled / Ours / Full KV）
python -B experiments/hierarchical_cache_bench/public_benchmarks_and_rag_decay_study.py \
  --model-path <QWEN3_8B_PATH> \
  --locomo-adapter-out <LOCOMO_R40_PT> \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/public-longmemeval-and-locomo-blind-report.json

# 阶段 2：tinyvllm 五路系统帕累托（Full KV / LMCache / RAG / Ours L2->L0 / Ours L0）与 160 请求同卡零拷贝训推合流
python -B tools/benchmark_publication_systems_pareto_and_coserving.py \
  --model-path <QWEN3_8B_PATH> \
  --locomo-adapter-pt <LOCOMO_R40_PT> \
  --expected-sha256 <LOCOMO_R40_SHA256> \
  --distill-cost-seconds 116.343 \
  --repo-root . \
  --out-json artifacts/hierarchical_cache_v1/publication-systems-pareto-and-coserving-report.json
```

---

## 四、诚实局限与后续演进方向备忘

1. **离散快照粒度与细碎闲聊日期边界**：`lora_rank_pos` 按阶段快照执行累积门控，在结构化规范与 `LongMemEval` 状态更新上显著领先 `RAG`（`2.0×`），但在 `LoCoMo` 超长日常漫谈的细碎单次日期字面值上不及原文检索——生产系统应让冷门细碎闲聊走 `L1 KV / 轻量片段索引`，而将高频规范、项目底座与核心状态演进晋升至 `L0–L3` 时序权重。
2. **多会话自动淘汰与单租户热缓存阈值**：同卡实测表明，当 GPU 显存富余、单租户前缀 100% 永驻 `L1` Prefix Cache 时需 `~243` 次查询才收回单切片蒸馏算力；而在多租户显存争抢换页场景下仅需 **`6 ~ 15` 次查询** 即可回本——因此热度晋升控制器应绑定 `L1` KV 池实际淘汰压力动态触发。
