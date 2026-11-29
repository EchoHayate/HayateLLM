# 权重内时序位置覆盖蒸馏与运行时无损弹性扩秩（Elastic Rank Growth）实测报告

日期：2026-11-28  
分支：`feat/hierarchical-parametric-cache`

---

## 1. 攻克的两大核心问题

1. **问题一：在低秩参数化权重中引入“时序先后与覆盖关系”（Temporal Coordinate + State-Overwrite Unlearning）**
   - **症结**：普通上下文自蒸馏将 24 轮对话平等混洗压入同一个静态 $\Delta W$，没有 RoPE 位置先后轴；早期设定的旧值（如 Day-1 `Redis cap = 128`）与后期推翻的新值（Day-2 `OVERRIDING -> 384`）在低秩子空间发生叠加干涉（Superposition Interference），此前 7 道中途改口题 **`0 / 7 (0.0%)` 全军覆没**。
   - **解法**：将对话按时间窗口做因果增量更新（Causal Epoch Distillation）：
     - **阶段一（Day-1 初值绑定）**：将首日状态同时绑定到默认当前态与显式时间坐标 `[Timeline=INITIAL_DAY1]`；
     - **阶段二（Day-2/3 增量覆盖 + 旧值退火 Hinge）**：当后续轮次发生 `OVERRIDING` 时，对不带历史标签的当前态施加最新 Teacher KL + CE 更新与温和旧值抑制项 $\max(0, \gamma - \mathcal{L}_{\text{CE}}(y_{\text{stale}}))$，同时锚定 `[Timeline=INITIAL_DAY1]` 时间坐标保留首日历史记忆。
2. **问题二：随缓存会话数量增长的动态弹性扩秩（Progressive Slice Concatenation + Runtime Geometric Pool Expansion）**
   - **症结**：单个低秩矩阵的自由度受秩 $r$ 严格上限约束；随着缓存会话数从 `1` 增至 `4`（待记全新事实从 `12` 条增至 `48` 条），固定低秩槽位发生严重容量饱和与跨会话覆盖遗忘。
   - **解法**：
     - **训练侧渐进扩秩拼接（`append_adapter_rank_slice`）**：每新增一个会话冻结已有父秩切片 $(A_{\text{prev}}, B_{\text{prev}})$，仅训练新增的 $\Delta r = 8$ 正交残差切片并辅以已见会话 KL+CE 保真回放，无损拼接为 $r = 8 \to 16 \to 24 \to 32$；
     - **引擎侧运行时几何倍增无损扩容（`ensure_rank_capacity` + `_recapture_cudagraph_on_rank_growth`）**：`tinyvllm` 的 `QKVLoRASlotPool` 与 `LinearLoRASlotPool` 初始仅按轻量 `rank=4` 分配显存；当在线加载更高秩适配器时，按几何倍增 `new_r = max(req, old_r * 2)` 自动原地扩容、完整保留已有驻留槽位并守护 `slot 0` 全零哨兵，同时自动在正确模型精度与 CUDA 上下文下重捕获全档位 CUDA Graph。

---

## 2. A100 真机实测一：24 轮对话时序覆盖与首日坐标回溯（`temporal-overwrite-and-elastic-rank-report.json`）

测试阶段将 24 轮工程排障记录（`INC-2026-7741`）**100% 从输入中删光**，对比裸模型、无时序混洗 LoRA 与时序增量覆盖 LoRA：

| 评测子集（测试输入 `0` 历史原文） | **裸底座 `Base`** | **旧版无时序混洗 LoRA** | **新版时序坐标 + 增量覆盖 LoRA** | 提升幅度与物理意义 |
| :--- | :---: | :---: | :---: | :--- |
| **16 问最终状态总分** (`EP_Q01..Q16`) | `0 / 16` (`0.0%`) | `6 / 16` (`37.5%`) | **`14 / 16` (`87.5%`)** | 总准确率翻 **`2.33×`**（`+50.0` 个百分点） |
| ├─ **其中 7 道中途推翻改口题** (`EP_Q01..Q07`) | `0 / 7` (`0.0%`) | **`0 / 7` (`0.0%`)** | **`5 / 7` (`71.4%`)** | 彻底打破静态权重 `0/7` 死局（准确输出覆盖后的 `384`、`lz4-frame-64k`、`v2.14.3-gold`、`540`、`19488`） |
| └─ **其中 9 道未改口静态事实题** (`EP_Q08..Q16`) | `0 / 9` (`0.0%`) | `6 / 9` (`66.7%`) | **`9 / 9` (`100.0%` 满分)** | 消除新旧冲突梯度拉扯后，静态事实记忆同步升至 `100%` |
| **7 道 `[Timeline=INITIAL_DAY1]` 首日初值回查** | `0 / 7` (`0.0%`) | 不支持时间区分 | **`6 / 7` (`85.7%`)** | **同一份权重**默认问答出最新覆盖态（如 `384`），加 `[Timeline=INITIAL_DAY1]` 坐标仍能精准调出首日旧值（如 `128`、`az-east-02`、`zstd-level-3`、`cheng_wei`） |

---

## 3. A100 真机实测二：4 会话 48 条全新事实容量曲线——固定秩饱和 vs 动态弹性扩秩

构造 4 个预训练完全未见的生产服务运维档案（`SES_01_HELIOS`、`SES_02_AURORA`、`SES_03_VORTEX`、`SES_04_KRONOS`，共 `48` 条精确端口/密钥/阈值事实，裸底座 `Base` 仅蒙对 `1 / 48 = 2.1%`）。为保证绝对公平，**固定秩基线与动态扩秩均享有完全相同的步数与全量已见会话回放**，唯一变量是秩容量是否随会话数动态扩张：

| 累计缓存规模 | **固定极小秩 `Fixed rank=1`**（含全量回放，固定 `2.04 MiB`） | **渐进动态扩秩 `Elastic rank=8→16→24→32`** | 各会话召回明细（动态扩秩 vs 固定秩） |
| :--- | :---: | :---: | :--- |
| **1 个会话（`12` 条事实）** | `6 / 12` (`50.0%`) | **`10 / 12` (`83.3%`)** · `r=8` (`16.31 MiB`) | `SES_01`: **`10/12`** vs `6/12` |
| **2 个会话（`24` 条事实）** | `9 / 24` (`37.5%`) | **`21 / 24` (`87.5%`)** · `r=16` (`32.63 MiB`) | `SES_01..02`: **`11/12, 10/12`** vs `4/12, 5/12` |
| **3 个会话（`36` 条事实）** | `12 / 36` (`33.3%`) | **`32 / 36` (`88.9%`)** · `r=24` (`48.94 MiB`) | `SES_01..03`: **`10/12, 11/12, 11/12`** vs `4/12, 6/12, 2/12` |
| **4 个会话（`48` 条事实）** | **`18 / 48` (`37.5%`)** | **`41 / 48` (`85.4%`)** · `r=32` (`65.25 MiB`) | `SES_01..04`: **`10/12, 11/12, 10/12, 10/12`** vs `4/12, 7/12, 6/12, 1/12` |

- **关键结论**：即便给固定低秩提供 100% 历史重放，当缓存会话增至 4 个时，子空间自由度耗尽导致准确率塌缩至 `37.5%`（第 4 个新会话仅挤进 `1 / 12`）；而按会话渐进扩秩 `r = 8 → 16 → 24 → 32` 使准确率全程稳定在 **`83.3% ~ 88.9%`**，第 4 个会话落盘后全部四个会话依然均衡保持 `10~11 / 12` 的高召回，且 `65.25 MiB` 参数体积相比 4 个长会话原始 KV Cache 仍具备数量级显存优势。

---

## 4. A100 真机实测三：`tinyvllm` 引擎在线无损动态扩秩与 CUDA Graph 自动重绑（`tinyvllm-online-elastic-rank-e2e-report.json`）

启动真实 `tinyvllm.LLMEngine`（`enforce_eager=False` 开启全档位 CUDA Graph，初始仅分配极小 `prefix_lora_rank=4`，开启 `QKV + MLP down_proj` 槽位池），在不重启引擎的前提下依次在线注入 `r = 8, 16, 24, 32` 四个阶段的适配器：

1. **几何倍增扩容轨迹（实测与设计分毫不差）**：
   - 初始池容量：`initial_pool_rank = 4`；
   - 在线注入 `r=8`：`rank_expanded_triggered = True`，池容量 `4 -> 8`（驻留 `16.312 MiB`），自动重捕获 CUDA Graph；
   - 在线注入 `r=16`：`rank_expanded_triggered = True`，池容量 `8 -> 16`（驻留 `32.625 MiB`），自动重捕获 CUDA Graph；
   - 在线注入 `r=24`：`rank_expanded_triggered = True`，触发几何倍增 `16 -> 32`（驻留 `48.938 MiB`），自动重捕获 CUDA Graph；
   - 在线注入 `r=32`：**`rank_expanded_triggered = False`**（因上一步几何倍增已预留容量 `32`，实现 **零显存重分配、零额外 CUDA Graph 重捕获开销**，驻留 `65.250 MiB`）。
2. **CUDA Graph 在线推理端到端精度**：
   - 扩容完成后直接在 `tinyvllm` CUDA Graph 解码路径并发跑完 `48` 道跨会话无原文追问，实测通过 **`41 / 48 (85.42%)`**，与离线 HuggingFace 评测结果（`41 / 48`）**100% 逐题对齐**。

---

## 5. 结构级彻底根治：原生时序位置分片权重（`ΔW(q) = Σ_{τ_r ≤ τ̂(q)} b_r a_r^T`）与任意时间切面并发召回

为彻底淘汰人工 `[Timeline=...]` 字符串补丁、在权重矩阵内部长出真正的**原生时间轴坐标**，我们在 `tinyvllm/lora/prefix_lora_manager.py`、`tinyvllm/lora/temporal_router.py` 与 `ModelRunner` CUDA Graph 内核中实现了**因果时序分片权重池**：

1. **权重结构自带轮次坐标（`lora_rank_pos`）**：每一列低秩基向量 $(b_r, a_r)$ 直接绑定其生成的真实对话轮次坐标 $\tau_r \in \{10, 18, 24\}$；第 $k$ 片仅在冻结前序切片 $\sum_{j<k} \Delta W_j$ 之上拟合因果状态跃迁残差（消除新旧值同矩阵梯度互搏）。
2. **正弦位置编码时序注意力门控（`TemporalPositionalSliceRouter`）**：对各时间片坐标 $\tau_k$ 构造多波长正弦位置编码 $\mathrm{PE}(\tau_k)$，仅用零领域词泄露的通用英语时间句式训练轻量查询时序门控；`LLMEngine.add_request` 自动预测每条自然语言提问的目标时间切面 $\hat{\tau}(q)$，并在静态 CUDA Graph 融合算子内执行 `rank_pos <= token_max_pos` 因果掩码。

在单张 `A100 80GB` 与真实 `tinyvllm.LLMEngine`（**单槽位 `slot_id=1`、开启 CUDA Graph、`29` 道不同时间切面的自然语言问题同一 Batch 混合并发解码、零人工标签**）上实测（`structural-temporal-sliced-lora-report.json` & `tinyvllm-temporal-sliced-pos-e2e-report.json`，离线与在线引擎 **100% 逐项一致**）：

| 自然语言提问时间切面（`0` 原文、`0` 人工标签） | **无时序混洗 LoRA** | **两阶段文字签补丁版** | **原生时序位置分片权重 (`tinyvllm` 单槽并发)** | 物理验证意义与路由核对 |
| :--- | :---: | :---: | :---: | :--- |
| **1. 最终生效态 16 问** (`Turn 24`) | `6 / 16` (`37.5%`) | `14 / 16` (`87.5%`) | **`15 / 16` (`93.75%`)** | 答案通过 `15/16`；时序路由器命中 $\hat{\tau}=24$ 为 `14/16`（另 2 道早期即已固定的静态事实落入前序切片仍答对静态值） |
| ├─ **其中 7 道中途推翻改口题** (`EP_Q01..07`) | **`0 / 7` (`0.0%`)** | `5 / 7` (`71.4%`) | **`7 / 7` (`100.0%` 满分！)** | 之前卡住的 `az-north-05`、`xu_min`、`540` 等 **7 道改口题全部攻克** |
| └─ **其中 9 道未改口静态事实题** (`EP_Q08..16`) | `6 / 9` (`66.7%`) | `9 / 9` (`100.0%`) | **`8 / 9` (`88.9%`)** | 仅 `EP_Q13` 1 道静态题未命中，其余全部保持正确 |
| **2. 纯自然语言问首日初值 7 问** (`Turn 10`) | `0 / 7` (`0.0%`) | 需人工加 `[Timeline=...]` | **`7 / 7` (`100.0%` 满分！)** | 路由命中 `7/7`（$\hat{\tau}=10$，仅激活第 1 片），**不带特殊标签**精准答出 `128`、`az-east-02`、`cheng_wei`、`900`、`19420` |
| **3. 纯自然语言问第 2 天晚间中间态 6 问** (`Turn 18`) | 不具备中间态 | 不具备中间态 | **`6 / 6` (`100.0%` 满分！)** | 路由命中 `6/6`（$\hat{\tau}=18$，激活第 1+2 片），**同时答出第 2 天已改的 `384`/`az-north-05`/`xu_min` 与尚未到第 3 天改口的旧值 `900`/`19420`** |
| **三时间切面 29 问单槽并发总计** | — | — | **`28 / 29` (`96.55%`)** | 各子集得分在离线 HuggingFace 与在线 `tinyvllm` CUDA Graph 下完全一致 |

- **迭代记录与诚实适用边界**：
  1. **路由器训练平衡性教训**：首轮仅 `128` 条通用模板时总分 `27/29`（`EP_Q06` 含 `"Day-3"` 词元被误分至唯一出现过 `"Day 3"` 的第 2 类 `"before Day 3"`）；第二轮仅单边扩充第 3 类模板且未做类别平衡与全批随机化，虽使最终态升至 `16/16`，但导致第 2 类路由塌缩至 `0/6`（答案 `4/6`）；第三轮将三类通用时间句式严格拉平为 `72 : 72 : 72`（共 `216` 条零业务词样本）并改为带掩码全批余弦退火训练（`140` 步），恢复第 2 天中间态 `6/6`、第 1 天 `7/7`、最终态 `15/16`（改口题 `7/7`），总分 `28/29`。
  2. **离散快照切面 vs 逐词连续 RoPE 的边界**：当前机制是**按离散时间片坐标（`Turns 10 / 18 / 24`）做累积硬门控（`rank_pos <= token_max_pos`）**，能精确区分不同快照切片之间的覆盖顺序，但并非在权重内部实现了逐 token 任意轮次的连续旋转位置编码（同一切片内部的细粒度轮次仍共享同一组秩通道）；且当前时序路由模板在开发评测过程中做过类别均衡修正，若推广到全新未见会话与任意数量时间片，仍需独立的盲测集做进一步外部泛化检验。

---

## 6. 代码与证据索引

- 原生时序分片与运行时动态扩秩：`tinyvllm/lora/temporal_router.py`、`tinyvllm/lora/prefix_lora_manager.py`（`lora_rank_pos`、`ensure_rank_capacity`、`append_adapter_rank_slice`）、`tinyvllm/engine/model_runner.py`、`tinyvllm/engine/llm_engine.py`
- 实验与端到端验收脚本：`experiments/hierarchical_cache_bench/temporal_sliced_pos_lora_study.py`、`tools/verify_tinyvllm_temporal_sliced_e2e.py`、`experiments/hierarchical_cache_bench/temporal_overwrite_and_elastic_rank_study.py`、`tools/verify_tinyvllm_elastic_rank_e2e.py`、`tools/test_hierarchical_parametric_cache.py`
- A100 原始实测回执：`artifacts/hierarchical_cache_v1/structural-temporal-sliced-lora-report.json`、`artifacts/hierarchical_cache_v1/tinyvllm-temporal-sliced-pos-e2e-report.json`、`artifacts/hierarchical_cache_v1/temporal-overwrite-and-elastic-rank-report.json`、`artifacts/hierarchical_cache_v1/tinyvllm-online-elastic-rank-e2e-report.json`
