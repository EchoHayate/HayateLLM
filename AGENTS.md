# HayateLLM (`HiTeP`) — Agent Context & Continuation Rules

This file is automatically loaded by **OpenCode**, Codex, Trae, and other coding agents upon opening this repository.

## 1. Session Continuation & Full History

Before answering architectural, experimental, or roadmap questions in a new session on any machine:
1. **Read the complete thought-evolution & experiment chronicles first**:
   - Stages 1–12: `docs/research_chronicle/2026-12-09-thought-evolution-and-continuation-handoff.md`
   - Stages 13–26 (72B TP=4, MFlashKV 0ms swap, Thin-Dir+Weights, INT8 Triton, C++17 Scheduler, Full-80GB & 3-Model Co-Location, HiCache/CPU-Offload Adversarial Audit, 3-Stage Gatekeeper, FP8-Equivalent Lossless Parity, and TTFT/TPOT Latency): `docs/research_chronicle/2026-12-18-stages-13-to-26-engine-showdown-gatekeeper-and-lossless-chronicle.md`
2. **Consult the full sanitized turn-by-turn dialogue transcript on demand** (186 turns of design debates, critiques, negative results, and fixes; search via grep/read rather than loading all `883 KB` at once unless needed):
   - `docs/research_chronicle/2026-12-09-full-sanitized-dialogue-transcript.md`

## 2. Mandatory Collaboration & Scientific Integrity Rules

1. **Plain Chinese & Concrete Repo Examples**:
   - Lead with a clear, plain-Chinese bottom line (`结论先行，说人话`) and high-level system abstractions (`L0–L3` hierarchy) before low-level operator details.
   - Illustrate mechanisms using actual repository code (`tinyvllm/lora/`) and real benchmark items (e.g., `MED200_004`, `LEG200`, `BBH`, `LongMemEval`), never everyday metaphors.
2. **Zero Reward Hacking & Zero Conceptual Conflation**:
   - Strictly distinguish **fixed-size $O(1)$ rank LoRA weights** (size independent of document length $T$) from **$O(T)$ compressed KV representations** (such as non-uniform `INT8 Softmax-KV / AM-KV` banks whose retained slots scale with $T$). Never label an $O(T)$ KV buffer as a fixed-size LoRA adapter.
   - All latency/throughput speedups must use strictly matched `batch_size` and `max_new_tokens` across baselines and test arms.
   - Report negative results, variance across random seeds (`42 / 137 / 2026`), and information-theoretic limits honestly without sugarcoating.
3. **Repository Hygiene & Verification**:
   - Check `git status` before modifying files and preserve unrelated local changes.
   - Never commit internal IPs, jump-host domains, credential paths, or double-blind submission codenames to public branches.
   - Verify changes against the local unit test suite:
     ```bash
     python3 -B -m unittest \
       tools/test_semi_opd_distiller.py \
       tools/test_parametric_kv_weights.py \
       tools/test_paged_am_triton.py \
       tools/test_attention_matching_lora.py \
       tools/test_fast_compile_routes.py \
       tools/test_kl_verified_compaction.py \
       tools/test_moe_quant_and_atomic_blocks.py \
       tools/test_slice_compaction_and_delta.py \
       tools/test_surprise_needle_hybrid.py \
       tools/test_prefix_lora_runtime.py \
       tools/test_hierarchical_parametric_cache.py \
       tools/test_debiased_residual_compiler.py \
       experiments/hierarchical_cache_bench/test_true_cache_workloads.py \
       experiments/hierarchical_cache_bench/test_public_mem_contracts.py
     ```
