# HayateLLM 对标 vLLM 与 SGLang 生产级推理引擎演进路线图（2026-12-16）

## 一、核心定位与差异化护城河

- **vLLM (V1)**：PagedAttention + Chunked Prefill + C++/Python V1 异步流水 + 广泛模型生态。痛点：长上下文多租户一旦超出 `L1` HBM KV 容量（哪怕开启 `FP8 KV`），只能重算 Prefill 或走 PCIe 全量 KV 换页，吞吐从 `487.8 tok/s` 断崖式暴跌至 `27–32 tok/s`。
- **SGLang**：RadixAttention 基数树前缀共享 + Zero-Overhead 重叠调度 + XGrammar 结构化解码。痛点：同样受限于原文 KV 物理体积（`O(L \cdot T \cdot d)`），跨话题长文并发受 HBM 容量死锁。
- **HayateLLM**：以 **C++17 零封箱持久锁页调度器 + `L1(原生热 KV) → L2(驱逐前零前向秒压双段锁页) → L0(真 INT8 分页薄目录 + 双弹性权重字典)`** 为核心引擎底座，在保持 `99.5%+` 长文精度保留率的同时，将每租户 `32K` 状态压小 **`10×–20×`**。

---

## 二、分阶段攻坚里程碑与硬性验收门禁

### Phase 1：全场景吞吐清零盲区 + 后台零停顿归档（已完成验收 ✅）
1. **按层组缓存 `cuBLAS` + 单趟寄存器驻留 Triton 在线 Softmax Prefill**：消除 `merge_prefill_varlen` 的 `1024×` 重复 INT8 反量化与寄存器溢出，将 8 槽位 32K `64×64` Prefill 从 `5.80s` 压至 **`2.235s`（快 `2.60×`）**，`Qwen3-8B` 达 **`516.7 / 515.9 tok/s`**、`Llama-3.1-8B` 达 **`560.3 / 561.6 tok/s`**，在全部 16 个对比格子里 100% 反超 `vLLM 0.26.0`（BF16/FP8）与 `SGLang`（BF16/FP8）。
2. **高水位线（High-Watermark）后台独立 CUDA Stream 零停顿异步 `L1 → L2` 驱逐守护线程**：C++ 块池支持 `pop_and_pin_high_watermark_victims / unpin_archived_blocks` 引用保护，12 个 32K 话题连续切换 **前台停顿 `0.0000 s`**，重提 3 个已驱逐话题仅 **`0.935 s`**（密码召回 `3/3 = 100%`）。

### Phase 2：生产级在线引擎完备性与多卡扩展（已完成验收 ✅）
3. **原生跨模型架构引擎支持（`Qwen2/3/3.5` + `Llama-3/3.1/3.2`）**：实现 Llama-3 分段频率缩放 RoPE 与原生 `LlamaForCausalLM` 并行层加载，`LLMEngine` 根据 `hf_config.model_type` 自动分发。
4. **图内融合 GPU 随机采样核（`fast_sample_graphs`）**：将 per-request `temperature / top_p / top_k / min_p` 装入双缓冲持久锁页 Arena，共享图内存池捕获无分支 Philox Gumbel-Max CUDA Graph；`temperature=0.7, top_p=0.9, top_k=50, min_p=0.02` 下 8 租户达 **`507.0 / 509.1 tok/s`**（击败全热态 `vLLM 0.26.0 FP8` `495.4 tok/s` 与 `SGLang FP8` `400.5 tok/s`），16 租户达 **`483.5 / 491.5 tok/s`**。
5. **前后端多进程分离 `MultiprocessAsyncLLMEngine` + OpenAI HTTP/SSE 服务**：API/Tokenizer 进程零 GPU 显存占用，独立 GPU `EngineCore` 子进程独占 C++17 连续批处理循环；`64 / 128` 并发 32K SSE 客户端流式吞吐达 **`421.6 / 429.7 tok/s`**（64 并发 `TTFT` 降低 **`21.4%`**，128 并发中位 `TPOT` 从 `238.95 ms` 降至 **`200.29 ms`**）。
6. **C++17 调度器原生多卡 `TP=2/4/8` 共享内存广播与多卡 CUDA Graph**：零 `Sequence` 序列化 POSIX `SharedMemory` Arena + 多卡 NCCL CUDA Graph；`4× A100` (`TP=4`) 冷启建图仅 **`25.21s`**，64×64 Prefill 压至 **`0.977s`**，纯解码步达 **`887.5 tok/s`**，8/16 租户端到端达 **`808.3 / 795.1 tok/s`**（含 Top-P/Top-K 随机采样达 **`804.7 tok/s`**）。

### Phase 3：结构化约束解码与零显存投机加速（已完成验收 ✅）
7. **零外部依赖结构化 JSON Schema 状态机 + Triton 位掩码约束解码（`tinyvllm/layers/structured_output.py`）**：将 `json_schema` / `json_object` 编译为确定性字符 DFA 并与词表 Trie 求交生成压缩 `int32` 位掩码表（缓存命中编译 **`0.072 ms`**），配合共享内存池主干 CUDA Graph 与 `~8 us` Triton 位掩码核，`temperature=0.85` 诱惑提示下合法率从 **`0/32 (0%)` 提至 `32/32 (100.0%)`**、字段精确提取率 **`32/32 (100.0%)`**，批吞吐达 **`1995.7 tok/s`**（追平并略超官方 `SGLang XGrammar` `1983.4 tok/s`）。
8. **C++17 零额外显存后缀 N-Gram 投机起草 + 单步多词无损验真（含 32K `L0` 压缩协同）**：`0 MB` 草稿模型显存开销，`B=1` 代码重构 `8/8` 序列 `100%` 逐词无损一致（接受率 **`87.9%`**），单流吞吐从 `82.8` 跃升至 **`135.8 tok/s`**（快 **`1.64×`**，比官方 `SGLang` `87.8 tok/s` 快 **`1.55×`**）；配合 `tot_q <= 32` Split-K 微批验证核，在 **32K `L0` 压缩长文原文摘录**上单流提速 **`1.88×`**（`2.55s → 1.36s`）。
