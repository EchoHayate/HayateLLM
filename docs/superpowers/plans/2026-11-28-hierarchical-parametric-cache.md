# Hierarchical Parametric Cache (L0–L3 & Tree Composition) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `tinyvllm` from a flat LoRA slot pool into a full `L0 (GPU) ↔ L1 (Paged KV) ↔ L2 (Pinned Host DRAM) ↔ L3 (Disk)` + `Parent/Child Tree-Composable` Hierarchical Parametric Cache, and evaluate it on unseen private SDK coding, 24-turn episodic dialogue recall, hierarchical `Root+Child` composition, and multi-tenant PCIe swap latency on A100.

**Architecture:** `HierarchicalParametricCacheManager` orchestrates prefix hit counting in `L1`, automatic promotion into LRU-managed `L0` GPU slots, demotion/prefetch with `L2` pinned host memory (`non_blocking` CUDA stream copy), and `L3` disk serialization. Simultaneously, `QKVLoRASlotPool`, `LinearLoRASlotPool`, and `ModelRunner` CUDA Graphs gain a zero-branch `lora_parent_token_slot_ids` channel computing `base(x) + ΔW_parent(x) + ΔW_child(x)`.

**Tech Stack:** Python 3.12, PyTorch 2.4+ (`bfloat16`, CUDA Streams, Pinned Memory), `tinyvllm` (`LLMEngine`, `ModelRunner`, `PrefixLoRARegistry`), `Qwen3-8B`.

## Global Constraints

- Work on branch `feat/hierarchical-parametric-cache` inside `/Users/bytedance/dev/TinyLLMForge/.trae/worktrees/cross-domain-prefix-lora`.
- Maintain 100% backward compatibility when `lora_parent_slot_id == 0` and when `HierarchicalParametricCacheManager` is disabled.
- All unseen benchmark suites (`ChronoMeshSDK` and `24-Turn Episodic Session`) must verify `0%` bare-model accuracy so positive scores strictly measure true context-to-weight internalization.
- Zero internal hostnames, usernames, IPs, GPU UUIDs, or user paths in committed files.

---

### Task 1: `tinyvllm` L0–L3 Hierarchical Cache Manager & Parent-Child Dual-Slot Runtime

**Files:**
- Create: `tinyvllm/lora/hierarchical_cache.py`
- Modify: `tinyvllm/lora/prefix_lora_manager.py`
- Modify: `tinyvllm/lora/__init__.py`
- Modify: `tinyvllm/sampling_params.py`
- Modify: `tinyvllm/engine/sequence.py`
- Modify: `tinyvllm/utils/context.py`
- Modify: `tinyvllm/layers/linear.py`
- Modify: `tinyvllm/engine/model_runner.py`
- Modify: `tinyvllm/engine/llm_engine.py`
- Test: `tools/test_hierarchical_parametric_cache.py`

- [ ] **Step 1: Write failing unit tests in `tools/test_hierarchical_parametric_cache.py` covering:**
  1) `L1 -> L0` hit-threshold promotion (`promote_threshold=3`),
  2) `L0 <-> L2 (Pinned Memory) <-> L3 (Disk)` LRU eviction & lossless reload across 5 tenants on a 2-slot GPU pool,
  3) `Root + Child` (`lora_parent_slot_id=1, lora_slot_id=2`) exact additive math `base(x) + ΔW_root(x) + ΔW_child(x)` on both `QKVParallelLinear` and `RowParallelLinear`, and hierarchical prefix tree rewriting.
- [ ] **Step 2: Run test to verify failure**
- [ ] **Step 3: Implement `hierarchical_cache.py` and dual-slot runtime hooks across `tinyvllm/`**
- [ ] **Step 4: Run `tools/test_hierarchical_parametric_cache.py` and `tools/test_prefix_lora_runtime.py` to verify all pass**

---

### Task 2: True Cache-in-Weights Benchmark Suites (`PrivateSDK`, `24-Turn Dialogue`, `Root+Child Tree`)

**Files:**
- Create: `experiments/hierarchical_cache_bench/__init__.py`
- Create: `experiments/hierarchical_cache_bench/true_cache_workloads.py`
- Create: `experiments/hierarchical_cache_bench/test_true_cache_workloads.py`

- [ ] **Step 1: Write unit tests verifying:**
  - Executable mock `ChronoMeshSDK` (`Root Core + QuotaLedger Child A + GeoFailover Child B`) passes reference solutions on all `16` SDK tasks + `16` hierarchical `Root+Child` tasks and rejects naive Python guesses;
  - `24-Turn Episodic Session` (`~3,600` tokens) has 20 exact-match multi-hop / state-override QA pairs whose answers never appear in the bare question prompt.
- [ ] **Step 2: Implement `true_cache_workloads.py` and verify unit tests pass**

---

### Task 3: End-to-End A100 Execution (True Cache Internalization + Live `tinyvllm` L0–L3 & PCIe Swap Benchmark)

**Files:**
- Create: `experiments/hierarchical_cache_bench/run_hierarchical_cache_a100_suite.py`
- Create: `tools/verify_tinyvllm_hierarchical_l0_l3_e2e.py`
- Create: `experiments/hierarchical_cache_bench/20261128-hierarchical-cache-and-coverage-results.md`

- [ ] **Step 1: Implement A100 training & evaluation runner for `PrivateSDK-16`, `EpisodicChat-20`, and `Root+Child-16` (`base` vs `L1 Full KV` vs `L0 Parametric Cache` vs `Root-Only / Child-Only / Composed Root+Child`)**
- [ ] **Step 2: Implement real `tinyvllm` 6-tenant `L1 -> L0 -> L2 -> L3 -> L0` lifecycle & PCIe swap benchmark (`L2->L0` LoRA swap vs `CPU->GPU` 450 MiB Raw KV offload)**
- [ ] **Step 3: Run on idle A100, verify zero sensitive leaks, archive JSON artifacts & final report**
