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
from tinyvllm.lora.moe_quant_and_atomic_blocks import (
    AtomicBlockSelection,
    SharedSwiGLUMoEBypass,
    concat_moe_swiglu_slices,
    extract_atomic_block_surprise_prefix,
    quantize_linear_weight_w8a16_per_channel,
    select_atomic_blocks_from_surprises,
    split_document_into_atomic_blocks,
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

__all__ = [
    "DEFAULT_LORA_MAX_POS",
    "HierarchicalCacheEntry",
    "HierarchicalParametricCacheManager",
    "LinearLoRASlotPool",
    "PrefixLoRARegistry",
    "QKVLoRASlotPool",
    "SharedWeightQwen3CoDistiller",
    "SlackBoundedCoServingDistiller",
    "TemporalPositionalSliceRouter",
    "append_adapter_rank_slice",
    "clear_tinyvllm_lora_slot",
    "install_mlp_down_lora_pools",
    "install_qkv_lora_pools",
    "load_hf_lora_into_tinyvllm_slot",
    "sinusoidal_turn_encoding",
]
