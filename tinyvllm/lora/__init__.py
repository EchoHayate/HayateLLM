from tinyvllm.lora.async_co_distiller import (
    SharedWeightQwen3CoDistiller,
    SlackBoundedCoServingDistiller,
)
from tinyvllm.lora.attention_matching_lora import (
    build_am_4d_causal_bias_mask,
    build_repeat_prefill_sequence,
    compact_kv_head_attention_matching,
    solve_nnls_fista,
)
from tinyvllm.lora.debiased_residual_compiler import (
    BlindErrataMicroIndex,
    apply_logit_debiasing,
    compute_orthonormal_row_basis,
    compute_prior_logit_drift,
    project_adapter_a_orthogonal,
)
from tinyvllm.lora.fast_compile_routes import (
    CrossLayerHyperLoRAProjector,
    PiggybackTrafficBuffer,
    PiggybackTrajectory,
    compress_topk_teacher_logits,
    project_prefix_kv_spectral_lora,
    solve_reduced_rank_ridge_lora,
    sparse_topk_kl_loss,
)
from tinyvllm.lora.hierarchical_cache import (
    HierarchicalCacheEntry,
    HierarchicalParametricCacheManager,
)
from tinyvllm.lora.kl_verified_compaction import (
    VerifiedSymbolicCore,
    build_discrepancy_repair_prompt,
    build_initial_symbolic_compaction_prompt,
    select_best_verified_core,
)
from tinyvllm.lora.latent_index_weight_cache import (
    ElasticSegmentedLatentLayerBank,
    ElasticSegmentedLatentReceipt,
    LatentIndexWeightCompilationReceipt,
    LayerWeightDictionaryBank,
    SharedLatentDirectory,
    append_streaming_chunk_incremental_svd,
    append_streaming_segment_elastic_dictionary,
    classify_context_compression_route,
    compile_block_shared_latent_index_and_weights,
    compile_elastic_segmented_latent_cache,
    compute_query_whitening_factors,
)
from tinyvllm.lora.paged_latent_index_pool import (
    MultiSlotLayerWeightDictionaryPool,
    PagedSharedLatentDirectoryPool,
    PinnedLatentDirectoryHostEntry,
    clear_paged_latent_slot,
    install_paged_latent_index_weight_pools,
    load_receipt_into_paged_latent_slot,
    pack_receipt_to_pinned_l2_entry,
    swap_in_latent_slot_lookahead_pipelined,
)
from tinyvllm.lora.compressibility_gatekeeper import (
    Stage1EntropyRouteDecision,
    Stage2SVDSpectrumDecision,
    Stage3KLCircuitDecision,
    diagnose_stage1_self_information_route,
    diagnose_stage2_svd_energy_and_compile,
    measure_kv_group_svd_energy_ratio,
    select_high_surprise_probe_spans,
    verify_stage3_micro_probe_kl_circuit_breaker,
)
from tinyvllm.lora.l1_eviction_archiver import (
    ArchivedTopicEntry,
    L1EvictionLatentArchiver,
    compile_paged_l1_kv_zero_forward,
    compute_inverse_rope_cos_sin,
    extract_post_rope_kv_from_paged_cache,
)
from tinyvllm.lora.moe_quant_and_atomic_blocks import (
    AtomicBlockSelection,
    SharedSwiGLUMoEBypass,
    concat_moe_swiglu_slices,
    extract_atomic_block_surprise_prefix,
    quantize_linear_weight_w8a16_per_channel,
    select_atomic_blocks_from_surprises,
    split_document_into_atomic_blocks,
)
from tinyvllm.lora.outlier_svd_latent_cache import (
    SparseOutlierResidualStats,
    compile_outlier_aware_paged_l1_kv,
    extract_rope_invariant_query_importance,
    reconstruct_kv_with_sparse_outlier_bypass,
)
from tinyvllm.lora.paged_am_triton import (
    paged_decode_attention_with_beta,
    paged_prefill_attention_with_beta,
    reset_beta_for_new_slots,
    write_compacted_am_blocks,
)
from tinyvllm.lora.parametric_kv_weights import (
    ParametricSoftmaxKVBank,
    allocate_nonuniform_head_budgets,
    fold_inverse_rope_into_keys,
    polish_compact_kv_head_continuous,
    quantize_dequantize_per_slot_int8,
)
from tinyvllm.lora.prefix_lora_manager import (
    GateUpLoRASlotPool,
    LayerH2DLookaheadBarrier,
    LinearLoRASlotPool,
    PrefixLoRARegistry,
    QKVLoRASlotPool,
    append_adapter_rank_slice,
    clear_tinyvllm_lora_slot,
    install_full_7module_lora_pools,
    install_mlp_down_lora_pools,
    install_qkv_lora_pools,
    load_hf_lora_into_tinyvllm_slot,
)
from tinyvllm.lora.slice_compaction_and_delta import (
    build_dual_horizon_probe_and_synthesis_prompts,
    compact_oldest_slices_qr_svd,
    detect_comparative_delta_intent,
    format_dual_horizon_synthesis_prompt,
)
from tinyvllm.lora.semi_opd_distiller import (
    compute_pivotal_token_weights,
    compute_token_overlap_ratio,
    semi_opd_weighted_kl_loss,
)
from tinyvllm.lora.surprise_needle_hybrid import (
    SurpriseNeedleSelection,
    compute_token_self_information_nats,
    extract_surprise_needle_prefix,
    select_surprise_needle_lines_from_scores,
)
from tinyvllm.lora.temporal_router import (
    DEFAULT_LORA_MAX_POS,
    TemporalPositionalSliceRouter,
    sinusoidal_turn_encoding,
)
from tinyvllm.lora.triton_windowed_exp_field import (
    AutoTieredHybridArchiver,
    CompiledWindowedWeightLayer,
    HybridLatentAndPureWeightPool,
    IncrementalWindowedAgentSession,
    MultiSlotWindowedExpFieldPool,
    WindowedExpFieldL1EvictionArchiver,
    WindowedExpFieldReceipt,
    build_windowed_exp_field_template_fast,
    compile_paged_l1_kv_to_windowed_exp_field,
    compile_tokens_to_windowed_exp_field_on_tinyvllm_model,
    install_hybrid_thin_and_pure_weight_pools,
    install_windowed_exp_field_pools,
    load_windowed_receipt_from_l3,
    load_windowed_receipt_into_slot,
    save_windowed_receipt_to_l3,
    seal_window_layer_batched_omp_fast,
    verify_windowed_receipt_attention_kl,
)

__all__ = [
    "ArchivedTopicEntry",
    "AutoTieredHybridArchiver",
    "CompiledWindowedWeightLayer",
    "DEFAULT_LORA_MAX_POS",
    "HierarchicalCacheEntry",
    "HierarchicalParametricCacheManager",
    "HybridLatentAndPureWeightPool",
    "IncrementalWindowedAgentSession",
    "L1EvictionLatentArchiver",
    "LinearLoRASlotPool",
    "MultiSlotWindowedExpFieldPool",
    "PrefixLoRARegistry",
    "QKVLoRASlotPool",
    "SharedWeightQwen3CoDistiller",
    "SlackBoundedCoServingDistiller",
    "SparseOutlierResidualStats",
    "Stage1EntropyRouteDecision",
    "Stage2SVDSpectrumDecision",
    "Stage3KLCircuitDecision",
    "TemporalPositionalSliceRouter",
    "WindowedExpFieldL1EvictionArchiver",
    "WindowedExpFieldReceipt",
    "append_adapter_rank_slice",
    "build_windowed_exp_field_template_fast",
    "clear_tinyvllm_lora_slot",
    "compile_outlier_aware_paged_l1_kv",
    "compile_paged_l1_kv_to_windowed_exp_field",
    "compile_paged_l1_kv_zero_forward",
    "compile_tokens_to_windowed_exp_field_on_tinyvllm_model",
    "compute_inverse_rope_cos_sin",
    "diagnose_stage1_self_information_route",
    "diagnose_stage2_svd_energy_and_compile",
    "extract_post_rope_kv_from_paged_cache",
    "extract_rope_invariant_query_importance",
    "install_hybrid_thin_and_pure_weight_pools",
    "install_mlp_down_lora_pools",
    "install_qkv_lora_pools",
    "install_windowed_exp_field_pools",
    "load_hf_lora_into_tinyvllm_slot",
    "load_windowed_receipt_from_l3",
    "load_windowed_receipt_into_slot",
    "measure_kv_group_svd_energy_ratio",
    "reconstruct_kv_with_sparse_outlier_bypass",
    "save_windowed_receipt_to_l3",
    "seal_window_layer_batched_omp_fast",
    "select_high_surprise_probe_spans",
    "sinusoidal_turn_encoding",
    "verify_stage3_micro_probe_kl_circuit_breaker",
    "verify_windowed_receipt_attention_kl",
]
