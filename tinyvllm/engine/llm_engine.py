from tinyvllm.sampling_params import SamplingParams
from tinyvllm.config import Config
from tinyvllm.lora import (
    PrefixLoRARegistry,
    classify_context_compression_route,
    clear_paged_latent_slot,
    clear_tinyvllm_lora_slot,
    load_hf_lora_into_tinyvllm_slot,
    load_receipt_into_paged_latent_slot,
    pack_receipt_to_pinned_l2_entry,
    swap_in_latent_slot_lookahead_pipelined,
)
from tinyvllm.engine.model_runner import ModelRunner
from tinyvllm.engine.h2d_slot_reuse_diagnostic import (
    H2D_SLOT_REUSE_SCHEMA,
)
from tinyvllm.engine.scheduler import (
    Scheduler,
    ScheduledOutputRow,
    SchedulerPostprocessRollbackError,
)
from tinyvllm.engine.block_manager import (
    SpeculativeKVCommitRollbackError,
)
from tinyvllm.engine.sequence import Sequence
from tinyvllm.engine.exact_greedy_decode_burst import (
    ExactGreedyDecodeBurstFallback,
    validate_exact_greedy_decode_burst_result,
)
from tinyvllm.engine.exact_greedy_cohort_burst import (
    ExactGreedyCohortBurstFallback,
    ExactGreedyCohortBurstLease,
    ExactGreedyCohortBurstResult,
    ExactGreedyCohortBurstTerminalError,
    build_exact_greedy_cohort_burst_execution_telemetry,
    build_terminal_exact_greedy_cohort_burst_execution_telemetry,
)
from tinyvllm.engine.exact_greedy_decode_burst_split_phase import (
    ExactBurstSplitPhaseTransaction,
    ExactGreedyDecodeBurstSplitResult,
    build_exact_burst_publication_tickets,
    validate_exact_burst_split_result,
)
from tinyvllm.engine.speculative_execution import (
    build_engine_prepared_speculative_commit_rows,
    build_engine_speculative_partition,
    build_speculative_residency_precommit_rows,
    build_speculative_residency_prepare_rows,
)
from tinyvllm.engine.speculative_model_runner import (
    build_model_runner_side_state_callbacks,
    build_model_runner_proposal_provider,
    commit_model_runner_proposal_finalize_batch,
    prepare_model_runner_proposal_finalize_batch,
    release_model_runner_proposal_sequence,
    rollback_model_runner_proposal_finalize_batch,
    run_model_runner_tail_batch,
)
from tinyvllm.engine.speculative_runtime import (
    EngineSpeculativeRuntime,
    build_engine_speculative_selection_config,
    validate_engine_speculative_runtime,
)
from tinyvllm.engine.speculative_residency import (
    build_kv_block_identity_rows,
)
from tinyvllm.speculative import (
    prepare_native_speculative_batch,
    rollback_prepared_native_speculative_batch,
)
from tinyvllm.speculative.batch_runtime import (
    apply_prepared_speculative_side_state,
    build_prepared_proposal_finalize_rows,
    rollback_prepared_speculative_side_state,
    seal_prepared_speculative_side_state,
)
from tinyvllm.engine.model_runner_command_ack import (
    ModelRunnerCommandAckCollector,
)
from tinyvllm.engine.engine_step_timeline import (
    EngineStepTimelineRecorder,
)
from tinyvllm.engine.phase_stitch_profile import (
    PHASE_STITCH_EVENTS,
    PhaseStitchProfileRecorder,
)
from tinyvllm.engine.phase_stitched_exact_graph import (
    PhaseStitchExecutionFallback,
    PhaseStitchExecutionResult,
    build_phase_stitch_source_identity,
)
from tinyvllm.engine.qwen35_hybrid_prefix_engine_restore import (
    Qwen35HybridPrefixEngineRestoreCoordinator,
)
from tinyvllm.engine.qwen35_hybrid_prefix_publication_ticket import (
    Qwen35HybridPrefixPublicationPayload,
)
from tinyvllm.engine.qwen35_hybrid_prefix_engine_publication import (
    Qwen35HybridPrefixEnginePublicationCoordinator,
)
from tinyvllm.engine.qwen35_hybrid_prefix_source_publication import (
    Qwen35HybridPrefixSourcePublisher,
)
from tinyvllm.engine.qwen35_hybrid_prefix_runtime_identity import (
    Qwen35HybridPrefixRuntimeIdentity,
    validate_qwen35_model_fingerprint,
)
from tinyvllm.engine.qwen35_hybrid_prefix_cache import (
    Qwen35HybridPrefixKey,
)
from tinyvllm.engine.hybrid_state import HybridStateSlotAllocator

from dataclasses import fields
from itertools import count

import gc
import hashlib
import json
from time import perf_counter
import time
import atexit
from tqdm.auto import tqdm
import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer


def _try_qwen35_hybrid_prefix_restore(
    engine,
    sequence,
    *,
    key_type=None,
):
    if key_type is None:
        key_type = Qwen35HybridPrefixKey
    coordinator = getattr(
        engine,
        "qwen35_hybrid_prefix_engine_restore_coordinator",
        None,
    )
    identity = getattr(
        engine,
        "qwen35_hybrid_prefix_runtime_identity",
        None,
    )
    if coordinator is None or identity is None:
        return None
    block_manager = engine.scheduler.block_manager
    token_count = block_manager.max_reusable_tokens(sequence)
    if token_count <= 0:
        sequence.hybrid_prefix_restore_attempted = True
        sequence.hybrid_prefix_restore_hit = False
        return False
    token_ids = tuple(sequence.token_ids[:token_count])
    terminal_hash = -1
    for start in range(0, token_count, block_manager.block_size):
        terminal_hash = block_manager.compute_hash(
            list(
                token_ids[
                    start:start + block_manager.block_size
                ]
            ),
            terminal_hash,
        )
    key = key_type(
        token_hash=terminal_hash,
        token_count=token_count,
        terminal_block_hash=terminal_hash,
        block_size=block_manager.block_size,
        model_fingerprint=identity.model_fingerprint,
        layout_fingerprint=identity.layout_fingerprint,
        tensor_parallel_size=engine.model_runner.world_size,
        dtype=identity.dtype,
    )
    engine.flush_pending_hybrid_state_releases(
        timeout_s=coordinator.timeout_s,
    )
    restored = bool(
        engine.acquire_qwen35_hybrid_prefix(
            sequence,
            key,
            token_ids,
        )
    )
    sequence.hybrid_prefix_restore_attempted = True
    sequence.hybrid_prefix_restore_hit = restored
    return restored


def _sequence_ids_sha256(sequence_ids):
    payload = json.dumps(
        [int(sequence_id) for sequence_id in sequence_ids],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _call_speculative_proposal_lifecycle(
    engine,
    method_name,
    *args,
):
    local_result, worker_acks = (
        engine.call_model_runner_acknowledged(
            method_name,
            *args,
            timeout_s=60.0,
        )
    )
    expected_ranks = tuple(
        range(1, engine.model_runner.world_size)
    )
    observed = {}
    for acknowledgement in worker_acks:
        rank = getattr(acknowledgement, "rank", None)
        result = getattr(acknowledgement, "result", None)
        if (
            rank not in expected_ranks
            or rank in observed
            or result != local_result
        ):
            engine._poison_model_runner_ack_collector(
                "proposal lifecycle acknowledgement is invalid"
            )
            raise RuntimeError(
                "proposal lifecycle acknowledgement is invalid"
            )
        observed[rank] = result
    if tuple(sorted(observed)) != expected_ranks:
        engine._poison_model_runner_ack_collector(
            "proposal lifecycle acknowledgement ranks are incomplete"
        )
        raise RuntimeError(
            "proposal lifecycle acknowledgement ranks are incomplete"
        )
    history = getattr(
        engine,
        "speculative_proposal_lifecycle_ack_rows",
        None,
    )
    if history is None:
        history = []
        engine.speculative_proposal_lifecycle_ack_rows = history
    history.append({
        "method_name": method_name,
        "worker_ranks": list(expected_ranks),
    })
    return local_result


def _commit_prepared_speculative_publication(
    engine,
    runtime,
    prepared_runtime,
    kv_plans,
    prepared_scheduler,
    *,
    clock=None,
):
    if clock is None:
        clock = __import__("time").perf_counter
    started_at = clock()
    timeline = getattr(engine, "engine_step_timeline", None)

    if timeline is None or not timeline.enabled:
        disabled_phase = __import__("contextlib").nullcontext()

        def phase(name):
            return disabled_phase
    else:
        phase = timeline.phase

    lifecycle_dispatch = (
        lambda method_name, *args: (
            _call_speculative_proposal_lifecycle(
                engine,
                method_name,
                *args,
            )
        )
    )
    finalize_rows = build_prepared_proposal_finalize_rows(
        prepared_runtime
    )
    finalize_ticket = None
    descriptor = getattr(
        runtime,
        "model_runner_executor",
        None,
    )
    if finalize_rows:
        if descriptor is None:
            raise RuntimeError(
                "proposal finalization rows require a "
                "ModelRunner executor descriptor"
            )
        with phase("proposal_lifecycle_finalize_prepare"):
            finalize_ticket = (
                prepare_model_runner_proposal_finalize_batch(
                    engine.model_runner,
                    descriptor,
                    finalize_rows,
                    dispatch=lifecycle_dispatch,
                )
            )
    side_applied = False
    try:
        apply_prepared_speculative_side_state(
            prepared_runtime
        )
        side_applied = (
            prepared_runtime.side_state_state == "applied"
        )
        if kv_plans:
            prepared_scheduler.snapshot.extend_speculative_kv_plans(
                engine.scheduler,
                kv_plans,
            )
            with phase("proposal_kv_prepare_commit"):
                (
                    engine.scheduler.block_manager
                    .commit_speculative_kv_commit_batch(kv_plans)
                )
        try:
            with phase("scheduler_commit_postprocess"):
                engine.scheduler.commit_prepared_postprocess(
                    prepared_scheduler
                )
        except BaseException:
            for plan in kv_plans:
                if plan.transaction.state == "committed":
                    plan.transaction.state = "materialized"
            raise
    except BaseException as error:
        if isinstance(
            error,
            (
                SpeculativeKVCommitRollbackError,
                SchedulerPostprocessRollbackError,
            ),
        ):
            engine.speculative_runtime_poisoned = True
            engine.speculative_runtime_poison_reason = str(error)
        for plan in kv_plans:
            if plan.transaction.state == "committed":
                plan.transaction.state = "materialized"
        rollback_errors = []
        if finalize_ticket is not None:
            try:
                rollback_model_runner_proposal_finalize_batch(
                    engine.model_runner,
                    descriptor,
                    finalize_ticket,
                    dispatch=lifecycle_dispatch,
                )
            except BaseException as rollback_error:
                rollback_errors.append((
                    "proposal finalization",
                    rollback_error,
                ))
        if (
            prepared_runtime.side_state_callbacks is not None
            and prepared_runtime.side_state_state
            != "rolled_back"
        ):
            try:
                rollback_prepared_speculative_side_state(
                    prepared_runtime
                )
            except BaseException as rollback_error:
                rollback_errors.append((
                    "speculative side state",
                    rollback_error,
                ))
        if rollback_errors:
            name, rollback_error = rollback_errors[0]
            engine.speculative_runtime_poisoned = True
            engine.speculative_runtime_poison_reason = (
                f"{name} rollback failed: {rollback_error}"
            )
            raise rollback_error from error
        raise
    prepared_runtime.state = "committed"
    if finalize_ticket is not None:
        try:
            with phase("proposal_lifecycle_finalize_commit"):
                commit_model_runner_proposal_finalize_batch(
                    engine.model_runner,
                    descriptor,
                    finalize_ticket,
                    dispatch=lifecycle_dispatch,
                )
        except BaseException as error:
            engine.speculative_runtime_poisoned = True
            engine.speculative_runtime_poison_reason = (
                "proposal finalization commit failed: "
                f"{error}"
            )
            raise
    try:
        with phase("side_state_seal"):
            seal_prepared_speculative_side_state(
                prepared_runtime
            )
    except BaseException as error:
        engine.speculative_runtime_poisoned = True
        engine.speculative_runtime_poison_reason = (
            "speculative side-state seal failed: "
            f"{error}"
        )
        raise
    timing_ms = getattr(
        prepared_runtime,
        "timing_ms",
        None,
    )
    if isinstance(timing_ms, dict):
        timing_ms["commit_metadata_ms"] = float(
            timing_ms.get("commit_metadata_ms", 0.0)
        ) + (clock() - started_at) * 1000.0


class LLMEngine:

    def _kv_offload_identity_rows(
        self,
        seqs: tuple[Sequence, ...],
    ):
        if not self.model_runner.config.kv_offload_mvp0:
            return ()
        return build_kv_block_identity_rows(
            self.scheduler.block_manager,
            seqs,
        )

    @staticmethod
    def _create_worker_ack_channels(ctx, worker_count):
        if (
            isinstance(worker_count, bool)
            or not isinstance(worker_count, int)
            or worker_count < 0
        ):
            raise ValueError(
                "worker_count must be a non-negative integer"
            )
        receivers = []
        senders = []
        for rank in range(1, worker_count + 1):
            receiver, sender = ctx.Pipe(duplex=False)
            receivers.append((rank, receiver))
            senders.append((rank, sender))
        return tuple(receivers), tuple(senders)

    def _close_worker_ack_channels(self):
        for _, receiver in getattr(
            self,
            "model_runner_ack_receivers",
            (),
        ):
            receiver.close()
        for _, sender in getattr(
            self,
            "model_runner_ack_parent_senders",
            (),
        ):
            sender.close()

    def _is_worker_rank_alive(self, rank):
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank <= 0
            or rank > len(self.ps)
        ):
            raise ValueError(f"worker rank out of range: {rank}")
        return bool(self.ps[rank - 1].is_alive())

    def __init__(self, model, **kwargs):
        self._clock_ns = kwargs.pop("_clock_ns", time.monotonic_ns)
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}    #过滤掉和config无关的参数
        config  = Config(model, **config_kwargs)
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")                       # 生成全新解释器，继承基本资源，全局变量，打开的文件，线程不会被继承
        (
            self.model_runner_ack_receivers,
            self.model_runner_ack_parent_senders,
        ) = self._create_worker_ack_channels(
            ctx,
            config.tensor_parallel_size - 1,
        )
        ack_senders = dict(
            self.model_runner_ack_parent_senders
        )
        for i in range(1, config.tensor_parallel_size):     # 生成所有的子进程
            event = ctx.Event()                             #进程间同步的“信号量”，用于进程间通信
            sender = ack_senders[i]
            process = ctx.Process(
                target=ModelRunner,
                args=(config, i, event, sender),
            ) #创建子进程对象 modelrunner是子进程要执行的目标函数
            process.start()
            sender.close()
            self.ps.append(process)
            self.events.append(event)

        self.model_runner = ModelRunner(config, 0, self.events)     # 生成主进程
        self.engine_step_timeline = EngineStepTimelineRecorder(
            enabled=config.autoregressive_draft_command_timeline,
            max_steps=(
                config.autoregressive_draft_command_timeline_max_rows
            ),
        )
        self._command_timeline_repeat_index = None
        self._command_timeline_request_set_sha256 = None
        self.phase_stitch_profile = PhaseStitchProfileRecorder(
            enabled=config.phase_stitch_profile,
        )
        self.model_runner_ack_collector = (
            ModelRunnerCommandAckCollector(
                self.model_runner_ack_receivers
            )
            if self.model_runner_ack_receivers
            else None
        )
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast = True)
        config.eos = self.tokenizer.eos_token_id
        qwen35_owner = getattr(
            self.model_runner,
            "qwen35_hybrid_model_owner",
            None,
        )
        state_allocator = (
            HybridStateSlotAllocator(qwen35_owner.pool.capacity)
            if qwen35_owner is not None
            else None
        )
        self.scheduler = Scheduler(
            config,
            hybrid_state_allocator=state_allocator,
        )
        self.qwen35_hybrid_prefix_engine_restore_coordinator = None
        self.qwen35_hybrid_prefix_engine_publication_coordinator = None
        self.qwen35_hybrid_prefix_restore_configuration = None
        self.qwen35_hybrid_prefix_source_publisher = None
        self.qwen35_hybrid_prefix_source_publisher_hook = None
        self.qwen35_hybrid_prefix_source_publisher_configuration = None
        self.qwen35_hybrid_prefix_runtime_identity = None
        self.qwen35_hybrid_prefix_runtime_identity_configuration = None
        self.qwen35_hybrid_prefix_publication_runtime_configuration = None
        self.qwen35_hybrid_prefix_publication_runtime_publisher = None
        self.qwen35_loaded_checkpoint_candidate_binding_configuration = (
            None
        )
        self.qwen35_loaded_checkpoint_candidate_binding_rows = None
        self.last_batch_kind = None
        self.last_scheduled_seqs = []
        self.last_step_observation = None
        self._last_slo_cohort_execution_telemetry = None
        self._last_slo_cohort_telemetry_error = None
        self._exact_burst_split_phase_transaction = None
        self._phase_stitch_transaction = None
        self.speculative_runtime = None
        self.speculative_runtime_poisoned = False
        self.speculative_runtime_poison_reason = None
        self._speculative_residency_ticket_ids = count(1)
        self.prefix_lora_registry = PrefixLoRARegistry(
            int(getattr(config, "prefix_lora_max_slots", 0))
        )
        self.latent_dir_registry = PrefixLoRARegistry(
            int(getattr(config, "latent_dir_max_slots", 0))
        )
        self.hierarchical_parametric_cache = None
        self.l1_eviction_archiver = None
        self.cpp_fast_engine = None
        if (
            bool(getattr(config, "cpp_fast_scheduler", False))
            and getattr(self.model_runner, "qwen35_hybrid_model_owner", None) is None
            and not bool(getattr(config, "kv_offload_mvp0", False))
            and int(getattr(config, "kv_quant_bits", 0)) == 0
            and int(getattr(config, "quest_top_k_blocks", -1)) <= 0
            and int(getattr(config, "am_compact_blocks", 0)) == 0
            and not bool(getattr(config, "cpu_offload", False))
        ):
            try:
                from tinyvllm.engine.cpp_fast_scheduler import CppFastDecodeEngine

                self.cpp_fast_engine = CppFastDecodeEngine(self)
            except Exception:
                self.cpp_fast_engine = None
        atexit.register(self.exit)
        self._exit_handler_registered = True

    def capacity_snapshot(self):
        return {
            "num_kvcache_blocks": int(
                self.model_runner.config.num_kvcache_blocks
            ),
            "block_size": int(self.scheduler.block_manager.block_size),
        }

    def activate_speculative_runtime(
        self,
        runtime: EngineSpeculativeRuntime,
    ) -> None:
        candidate_selection = (
            build_engine_speculative_selection_config(
                runtime,
                model_runner=self.model_runner,
            )
        )
        current_runtime = self.speculative_runtime
        current_selection = (
            self.scheduler.speculative_selection_config
        )
        selection_installed = bool(
            self.scheduler._speculative_selection_installed
        )
        if current_runtime is runtime:
            if (
                selection_installed
                and current_selection == candidate_selection
            ):
                return
            raise RuntimeError(
                "speculative runtime and Scheduler selection "
                "are not atomically active"
            )
        if current_runtime is not None:
            raise RuntimeError(
                "speculative runtime is already installed"
            )
        if (
            selection_installed
            and current_selection != candidate_selection
        ):
            raise RuntimeError(
                "speculative selection config is already installed"
            )

        previous_runtime = current_runtime
        previous_poisoned = (
            self.speculative_runtime_poisoned
        )
        previous_poison_reason = (
            self.speculative_runtime_poison_reason
        )
        previous_selection = current_selection
        previous_selection_installed = selection_installed
        try:
            self.scheduler.install_speculative_selection(
                candidate_selection
            )
            self.install_speculative_runtime(runtime)
        except BaseException:
            self.scheduler.speculative_selection_config = (
                previous_selection
            )
            self.scheduler._speculative_selection_installed = (
                previous_selection_installed
            )
            self.speculative_runtime = previous_runtime
            self.speculative_runtime_poisoned = (
                previous_poisoned
            )
            self.speculative_runtime_poison_reason = (
                previous_poison_reason
            )
            raise

    def install_speculative_runtime(
        self,
        runtime: EngineSpeculativeRuntime,
    ) -> None:
        current = self.speculative_runtime
        if current is runtime:
            return
        if current is not None:
            raise RuntimeError(
                "speculative runtime is already installed"
            )
        validate_engine_speculative_runtime(
            runtime,
            scheduler=self.scheduler,
            model_runner=self.model_runner,
        )
        self.speculative_runtime = runtime
        self.speculative_runtime_poisoned = False
        self.speculative_runtime_poison_reason = None

    def exit(self):
        existing_receipt = getattr(self, "_exit_receipt", None)
        if existing_receipt is not None:
            return dict(existing_receipt)
        if getattr(self, "_exit_handler_registered", False):
            atexit.unregister(self.exit)
            self._exit_handler_registered = False
        drain_releases = getattr(
            self.scheduler,
            "drain_hybrid_state_release_events",
            None,
        )
        released_leases = (
            drain_releases()
            if drain_releases is not None
            else ()
        )
        if released_leases:
            self.model_runner.call(
                "release_hybrid_state",
                released_leases,
            )
        rank_cleanup_receipts = []
        try:
            acknowledged_exit = getattr(
                self,
                "call_model_runner_acknowledged",
                None,
            )
            if acknowledged_exit is None:
                local_receipt = self.model_runner.call("exit")
                worker_receipts = ()
            else:
                local_receipt, worker_acks = acknowledged_exit(
                    "exit",
                    timeout_s=60.0,
                )
                worker_receipts = tuple(
                    ack.result for ack in worker_acks
                )
            if not isinstance(local_receipt, dict):
                raise RuntimeError(
                    "rank 0 cleanup receipt is unavailable"
                )
            rank_cleanup_receipts.append(dict(local_receipt))
            rank_cleanup_receipts.extend(
                dict(receipt)
                for receipt in worker_receipts
                if isinstance(receipt, dict)
            )
            self.cpp_fast_engine = None
            del self.model_runner                           # 显式释放
            for p in self.ps:
                p.join()
            gc.collect()
            torch.cuda.empty_cache()
            rank_exit_codes = [0] + [
                process.exitcode for process in self.ps
            ]
            owned_children_remaining = [
                rank
                for rank, process in enumerate(self.ps, start=1)
                if process.is_alive()
            ]
            expected_ranks = list(range(len(self.ps) + 1))
            receipt_ranks = sorted(
                receipt.get("rank")
                for receipt in rank_cleanup_receipts
                if isinstance(receipt.get("rank"), int)
            )
            process_group_destroyed = (
                receipt_ranks == expected_ranks
                and all(
                    receipt.get("process_group_destroyed") is True
                    for receipt in rank_cleanup_receipts
                )
                and rank_exit_codes == [0] * len(expected_ranks)
                and not owned_children_remaining
            )
            receipt = {
                "process_group_destroyed": process_group_destroyed,
                "rank_exit_codes": rank_exit_codes,
                "owned_children_remaining": owned_children_remaining,
                "rank_cleanup_receipts": sorted(
                    rank_cleanup_receipts,
                    key=lambda row: row["rank"],
                ),
            }
            self._exit_receipt = dict(receipt)
            return receipt
        finally:
            close_ack_channels = getattr(
                self,
                "_close_worker_ack_channels",
                None,
            )
            if close_ack_channels is not None:
                close_ack_channels()

    def call_model_runner_acknowledged(
        self,
        method_name,
        *args,
        timeout_s,
    ):
        collector = self.model_runner_ack_collector
        if self.model_runner.world_size > 1 and collector is None:
            raise RuntimeError(
                "ModelRunner acknowledgement collector is not installed"
            )
        envelope = self.model_runner.dispatch_command(
            method_name,
            *args,
            requires_ack=(self.model_runner.world_size > 1),
        )

        def record_terminal_error(error):
            if envelope.trace_identity is None:
                return
            try:
                self.model_runner.command_timeline.record_terminal_error(
                    envelope.command_id,
                    finished_ns=self._clock_ns(),
                    error_type=type(error).__name__,
                    error_detail=str(error),
                )
            except BaseException:
                pass

        try:
            local_result = (
                self.model_runner.execute_command_envelope(envelope)
            )
        except BaseException as error:
            if collector is not None:
                collector.poison(
                    "rank 0 command failed after dispatch: "
                    f"{type(error).__name__}: {error}"
                )
            record_terminal_error(error)
            raise
        if self.model_runner.world_size == 1:
            return local_result, ()
        ack_wait_started = self._clock_ns()
        if envelope.trace_identity is not None:
            self.model_runner.command_timeline.record_ack_wait_start(
                envelope.command_id,
                started_ns=ack_wait_started,
            )
        try:
            worker_acks = collector.collect(
                envelope.command_id,
                expected_ranks=tuple(
                    range(1, self.model_runner.world_size)
                ),
                timeout_s=timeout_s,
                is_rank_alive=self._is_worker_rank_alive,
            )
        except BaseException as error:
            record_terminal_error(error)
            raise
        ack_wait_finished = self._clock_ns()
        if envelope.trace_identity is not None:
            self.model_runner.command_timeline.record_ack_wait_end(
                envelope.command_id,
                finished_ns=ack_wait_finished,
            )
        return local_result, worker_acks

    def configure_command_timeline(
        self,
        enabled,
        max_rows,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "configure_command_timeline",
                enabled,
                max_rows,
                timeout_s=timeout_s,
            )
        )
        rows = (local_result,) + tuple(
            acknowledgement.result
            for acknowledgement in worker_acks
        )
        expected_ranks = tuple(
            range(self.model_runner.world_size)
        )
        if (
            tuple(row.get("rank") for row in rows) != expected_ranks
            or any(
                row.get("enabled") is not enabled
                or row.get("max_rows") != max_rows
                for row in rows
            )
        ):
            raise ValueError(
                "command timeline configuration rank inventory mismatch"
            )
        from tinyvllm.engine.engine_step_timeline import (
            EngineStepTimelineRecorder as StepTimelineRecorder,
        )
        self.engine_step_timeline = StepTimelineRecorder(
            enabled=enabled,
            max_steps=max_rows,
        )
        self._command_timeline_repeat_index = None
        self._command_timeline_request_set_sha256 = None
        return {
            "enabled": enabled,
            "max_rows": max_rows,
            "rank_inventory": list(expected_ranks),
        }

    def reset_command_timeline(self, timeout_s):
        timeline = self.engine_step_timeline
        if timeline.active:
            raise RuntimeError(
                "cannot reset command timeline during an active step"
            )
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "reset_command_timeline",
                timeout_s=timeout_s,
            )
        )
        rows = (local_result,) + tuple(
            acknowledgement.result
            for acknowledgement in worker_acks
        )
        from tinyvllm.engine.engine_step_timeline import (
            EngineStepTimelineRecorder as StepTimelineRecorder,
        )
        self.engine_step_timeline = StepTimelineRecorder(
            enabled=timeline.enabled,
            max_steps=(
                timeline.max_steps
                if timeline.enabled
                else 1
            ),
        )
        self._command_timeline_repeat_index = None
        self._command_timeline_request_set_sha256 = None
        return rows

    def command_timeline_snapshots(self, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "command_timeline_snapshot",
                timeout_s=timeout_s,
            )
        )
        return (local_result,) + tuple(
            acknowledgement.result
            for acknowledgement in worker_acks
        )

    def qwen38_topology_local_tp2_snapshots(self, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "qwen38_topology_local_tp2_snapshot",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for outer_rank, row in ranked:
            if (
                isinstance(outer_rank, bool)
                or not isinstance(outer_rank, int)
                or not isinstance(row, dict)
                or outer_rank in rows
                or row.get("rank") != outer_rank
            ):
                raise ValueError(
                    "Qwen3.8 topology-local TP2 snapshot rank mismatch"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "Qwen3.8 topology-local TP2 snapshot rank "
                "inventory mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def begin_command_timeline_repeat(
        self,
        repeat_index,
        *,
        request_set_sha256=None,
    ):
        if self._command_timeline_repeat_index is not None:
            raise RuntimeError(
                "command timeline repeat is already active"
            )
        if (
            isinstance(repeat_index, bool)
            or not isinstance(repeat_index, int)
            or repeat_index < 0
        ):
            raise ValueError(
                "repeat_index must be a non-negative integer"
            )
        if request_set_sha256 is not None and (
            not isinstance(request_set_sha256, str)
            or len(request_set_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in request_set_sha256
            )
        ):
            raise ValueError(
                "request_set_sha256 must be a lowercase SHA256 or None"
            )
        self._command_timeline_repeat_index = repeat_index
        self._command_timeline_request_set_sha256 = (
            request_set_sha256
        )
        return {
            "repeat_index": repeat_index,
            "request_set_sha256": request_set_sha256,
        }

    def end_command_timeline_repeat(self):
        repeat_index = self._command_timeline_repeat_index
        if repeat_index is None:
            raise RuntimeError(
                "command timeline repeat is not active"
            )
        if self.engine_step_timeline.active:
            raise RuntimeError(
                "cannot end command timeline repeat during an active step"
            )
        receipt = {
            "repeat_index": repeat_index,
            "request_set_sha256": (
                self._command_timeline_request_set_sha256
            ),
        }
        self._command_timeline_repeat_index = None
        self._command_timeline_request_set_sha256 = None
        return receipt

    def engine_step_timeline_snapshot(self):
        return self.engine_step_timeline.snapshot()

    def configure_phase_stitch_profile(self, enabled):
        if not isinstance(enabled, bool):
            raise ValueError(
                "phase stitch profile enabled must be a bool"
            )
        self.phase_stitch_profile = PhaseStitchProfileRecorder(
            enabled=enabled,
        )
        return {
            "enabled": enabled,
            "schema_version": 1,
        }

    def phase_stitch_profile_snapshot(self):
        return self.phase_stitch_profile.snapshot()

    def _call_speculative_side_state_phase(
        self,
        method_name,
        *args,
    ):
        local_result, _ = self.call_model_runner_acknowledged(
            method_name,
            *args,
            timeout_s=60.0,
        )
        return local_result

    def _call_speculative_residency_phase(
        self,
        method_name,
        ticket_id,
        payload=None,
        *,
        expected_operation,
        expected_status,
        expected_sequence_ids,
        expected_committed_block_identities,
        expected_rejected_block_identities,
        timeout_s,
    ):
        args = (
            (ticket_id,)
            if payload is None
            else (ticket_id, payload)
        )
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                method_name,
                *args,
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        required_fields = {
            "ticket_id",
            "participant_id",
            "operation",
            "status",
            "sequence_ids",
            "committed_block_identities",
            "rejected_block_identities",
            "detail",
        }
        rows = {}
        invalid = False
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != required_fields
                or row.get("ticket_id") != ticket_id
                or row.get("participant_id") != outer_rank
                or row.get("operation")
                != expected_operation
                or row.get("status") != expected_status
                or row.get("sequence_ids")
                != expected_sequence_ids
                or row.get("committed_block_identities")
                != expected_committed_block_identities
                or row.get("rejected_block_identities")
                != expected_rejected_block_identities
                or row.get("detail") != ""
                or outer_rank in rows
            ):
                invalid = True
                break
            rows[outer_rank] = dict(row)
        expected_ranks = tuple(
            range(self.model_runner.world_size)
        )
        if (
            invalid
            or tuple(sorted(rows)) != expected_ranks
        ):
            reason = (
                "speculative residency acknowledgement is invalid"
            )
            collector = getattr(
                self,
                "model_runner_ack_collector",
                None,
            )
            if collector is not None:
                collector.poison(reason)
            raise RuntimeError(reason)
        return tuple(
            rows[rank]
            for rank in expected_ranks
        )

    def kv_offload_summaries(
        self,
        *,
        timeout_s=60.0,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "kv_offload_summary",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for rank, summary in ranked:
            if (
                not isinstance(summary, dict)
                or rank in rows
            ):
                raise RuntimeError(
                    "KV offload summary acknowledgement is invalid"
                )
            rows[rank] = dict(summary)
        expected_ranks = tuple(
            range(self.model_runner.world_size)
        )
        if tuple(sorted(rows)) != expected_ranks:
            raise RuntimeError(
                "KV offload summary ranks are incomplete"
            )
        return tuple(
            rows[rank]
            for rank in expected_ranks
        )

    def configure_decode_internal_profile(
        self,
        enabled,
        profile_label,
        *,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "configure_decode_internal_profile",
                enabled,
                profile_label,
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or row.get("rank") != outer_rank
                or row.get("enabled") is not enabled
                or row.get("profile_label") != profile_label
                or outer_rank in rows
            ):
                raise RuntimeError(
                    "decode internal profile configuration "
                    "acknowledgement is invalid"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise RuntimeError(
                "decode internal profile configuration ranks "
                "are incomplete"
            )
        return {
            "enabled": enabled,
            "rank_inventory": list(expected),
        }

    def reset_decode_internal_profile(self, *, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "reset_decode_internal_profile",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        reference = None
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or row.get("rank") != outer_rank
                or not isinstance(row.get("enabled"), bool)
                or not isinstance(row.get("profile_label"), str)
                or not row.get("profile_label")
                or outer_rank in rows
            ):
                raise RuntimeError(
                    "decode internal profile reset "
                    "acknowledgement is invalid"
                )
            non_rank = {
                key: value
                for key, value in row.items()
                if key != "rank"
            }
            if reference is None:
                reference = non_rank
            elif non_rank != reference:
                raise RuntimeError(
                    "decode internal profile reset ranks disagree"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise RuntimeError(
                "decode internal profile reset ranks are incomplete"
            )
        return tuple(rows[rank] for rank in expected)

    def reset_exact_cuda_graph_cache(self, *, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "reset_exact_cuda_graph_cache",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        reference = None
        expected_summary = {
            "ready_entries": [],
            "rejected": {},
            "capturing": [],
            "observation_counts": {},
            "static_bytes": 0,
            "reserved_delta_bytes": 0,
            "total_capture_ns": 0,
            "cross_lease_replays": 0,
            "lease_manifest_rejections": 0,
            "unique_invocation_identities": 0,
            "unique_program_keys": 0,
            "hits": 0,
            "misses": 0,
            "capture_attempts": 0,
            "capture_successes": 0,
            "capture_failures": 0,
        }
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or row.get("rank") != outer_rank
                or outer_rank in rows
            ):
                raise RuntimeError(
                    "exact CUDA Graph cache reset "
                    "acknowledgement is invalid"
                )
            for field in (
                "released_ready_entries",
                "cleared_observations",
                "cleared_rejections",
            ):
                value = row.get(field)
                if (
                    not isinstance(value, int)
                    or isinstance(value, bool)
                    or value < 0
                ):
                    raise RuntimeError(
                        "exact CUDA Graph cache reset "
                        "acknowledgement is invalid"
                    )
            if row.get("summary") != expected_summary:
                raise RuntimeError(
                    "exact CUDA Graph cache reset post-reset "
                    "summary is not empty"
                )
            non_rank = {
                key: value
                for key, value in row.items()
                if key != "rank"
            }
            if reference is None:
                reference = non_rank
            elif non_rank != reference:
                raise RuntimeError(
                    "exact CUDA Graph cache reset ranks disagree"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise RuntimeError(
                "exact CUDA Graph cache reset ranks are incomplete"
            )
        return tuple(rows[rank] for rank in expected)

    def finalize_decode_internal_profile(
        self,
        *,
        already_synchronized=False,
        already_synchronized_rank=None,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "finalize_decode_internal_profile",
                already_synchronized,
                already_synchronized_rank,
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or type(row.get("rank")) is not int
                or row.get("rank") != outer_rank
                or row.get("enabled") is not True
                or row.get("finalization_status") != "complete"
                or not isinstance(row.get("steps"), list)
                or not isinstance(row.get("collectives"), list)
                or outer_rank in rows
            ):
                raise RuntimeError(
                    "decode internal profile finalization "
                    "acknowledgement is invalid"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise RuntimeError(
                "decode internal profile finalization ranks "
                "are incomplete"
            )
        return {
            "enabled": True,
            "rank_inventory": list(expected),
            "ranks": [rows[rank] for rank in expected],
        }

    def configure_synchronous_collective_census(
        self,
        policy,
        *,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "configure_synchronous_collective_census",
                policy,
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        expected_fields = {
            "rank",
            "enabled",
            "sample_budget",
            "cohort_count",
        }
        rows = {}
        reference = None
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != expected_fields
                or row.get("rank") != outer_rank
                or outer_rank in rows
            ):
                raise RuntimeError(
                    "synchronous collective census configuration "
                    "acknowledgement is invalid"
                )
            non_rank = {
                key: value
                for key, value in row.items()
                if key != "rank"
            }
            if reference is None:
                reference = non_rank
            elif non_rank != reference:
                raise RuntimeError(
                    "synchronous collective census ranks disagree"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise RuntimeError(
                "synchronous collective census ranks are incomplete"
            )
        return dict(reference) | {
            "rank_inventory": list(expected),
        }

    def reset_synchronous_collective_census(self, *, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "reset_synchronous_collective_census",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        expected_fields = {
            "rank",
            "enabled",
            "sample_budget",
            "cohort_count",
        }
        rows = {}
        reference = None
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != expected_fields
                or row.get("rank") != outer_rank
                or outer_rank in rows
            ):
                raise RuntimeError(
                    "synchronous collective census reset "
                    "acknowledgement is invalid"
                )
            non_rank = {
                key: value
                for key, value in row.items()
                if key != "rank"
            }
            if reference is None:
                reference = non_rank
            elif non_rank != reference:
                raise RuntimeError(
                    "synchronous collective census reset ranks disagree"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise RuntimeError(
                "synchronous collective census reset ranks are incomplete"
            )
        return tuple(rows[rank] for rank in expected)

    def finalize_synchronous_collective_census(
        self,
        *,
        already_synchronized=False,
        already_synchronized_rank=None,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "finalize_synchronous_collective_census",
                already_synchronized,
                already_synchronized_rank,
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        enabled = None
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or row.get("schema")
                != "tinyllmforge.synchronous-collective-census.v1"
                or row.get("rank") != outer_rank
                or not isinstance(row.get("enabled"), bool)
                or row.get("finalization_status") != "complete"
                or not isinstance(row.get("steps"), list)
                or not isinstance(row.get("collectives"), list)
                or outer_rank in rows
            ):
                raise RuntimeError(
                    "synchronous collective census finalization "
                    "acknowledgement is invalid"
                )
            if enabled is None:
                enabled = row["enabled"]
            elif enabled is not row["enabled"]:
                raise RuntimeError(
                    "synchronous collective census enabled state "
                    "disagrees across ranks"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise RuntimeError(
                "synchronous collective census finalization ranks "
                "are incomplete"
            )
        return {
            "enabled": enabled,
            "rank_inventory": list(expected),
            "ranks": [rows[rank] for rank in expected],
        }

    def _collect_qwen35_recurrent_capture_rows(
        self,
        method_name,
        expected_fields,
        *args,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                method_name,
                *args,
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        expected_fields = set(expected_fields)
        expected_ranks = tuple(range(self.model_runner.world_size))
        rows = {}
        reference = None
        for outer_rank, row in ranked:
            if (
                type(outer_rank) is not int
                or outer_rank in rows
                or not isinstance(row, dict)
                or set(row) != expected_fields
                or type(row.get("rank")) is not int
                or row.get("rank") != outer_rank
            ):
                raise ValueError(
                    "recurrent capture rank result fields or rank mismatch"
                )
            non_rank = {
                key: value
                for key, value in row.items()
                if key != "rank"
            }
            if reference is None:
                reference = non_rank
            elif non_rank != reference:
                raise ValueError(
                    "recurrent capture rank result mismatch"
                )
            rows[outer_rank] = dict(row)
        if tuple(sorted(rows)) != expected_ranks:
            raise ValueError(
                "recurrent capture rank inventory mismatch"
            )
        return tuple(rows[rank] for rank in expected_ranks)

    def configure_qwen35_recurrent_capture(
        self,
        *,
        capture_root,
        model_manifest_sha256,
        source_tree_sha256,
        workload_manifest_sha256,
        world_size,
        workload_ids,
        timeout_s,
    ):
        if world_size != self.model_runner.world_size:
            raise ValueError(
                "recurrent capture world_size does not match engine"
            )
        configuration = {
            "capture_root": capture_root,
            "model_manifest_sha256": model_manifest_sha256,
            "source_tree_sha256": source_tree_sha256,
            "workload_manifest_sha256": workload_manifest_sha256,
            "world_size": world_size,
            "workload_ids": workload_ids,
        }
        rows = self._collect_qwen35_recurrent_capture_rows(
            "configure_qwen35_recurrent_capture",
            {
                "rank",
                "configured",
                "workload_ids",
                "linear_layer_indices",
            },
            configuration,
            timeout_s=timeout_s,
        )
        if (
            rows[0]["configured"] is not True
            or rows[0]["workload_ids"] != tuple(workload_ids)
        ):
            raise ValueError(
                "recurrent capture configuration acknowledgement mismatch"
            )
        return rows

    def arm_qwen35_recurrent_capture(
        self,
        workload_id,
        *,
        timeout_s,
    ):
        rows = self._collect_qwen35_recurrent_capture_rows(
            "arm_qwen35_recurrent_capture",
            {"rank", "workload_id", "armed"},
            workload_id,
            timeout_s=timeout_s,
        )
        if rows[0]["workload_id"] != workload_id:
            raise ValueError(
                "recurrent capture workload acknowledgement mismatch"
            )
        if rows[0]["armed"] is not True:
            raise ValueError(
                "recurrent capture armed status mismatch"
            )
        return rows

    def finish_qwen35_recurrent_capture_workload(
        self,
        workload_id,
        *,
        timeout_s,
    ):
        rows = self._collect_qwen35_recurrent_capture_rows(
            "finish_qwen35_recurrent_capture_workload",
            {"rank", "workload_id", "complete"},
            workload_id,
            timeout_s=timeout_s,
        )
        if rows[0]["workload_id"] != workload_id:
            raise ValueError(
                "recurrent capture workload acknowledgement mismatch"
            )
        if rows[0]["complete"] is not True:
            raise ValueError(
                "recurrent capture complete status mismatch"
            )
        return rows

    def enable_step_logits_authority_recording(
        self,
        enabled,
        *,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "enable_step_logits_recording",
                bool(enabled),
                timeout_s=timeout_s,
            )
        )
        rows = [local_result]
        rows.extend(ack.result for ack in worker_acks)
        world_size = self.model_runner.world_size
        if (
            len(rows) != world_size
            or any(
                not isinstance(row, dict)
                or set(row) != {"rank", "enabled"}
                or row["enabled"] is not bool(enabled)
                for row in rows
            )
            or sorted(row["rank"] for row in rows)
            != list(range(world_size))
        ):
            raise ValueError(
                "step logits authority rank inventory mismatch"
            )
        return {
            "enabled": bool(enabled),
            "rank_inventory": list(range(world_size)),
        }

    def enable_qwen38_correctness_proof(
        self,
        enabled,
        *,
        timeout_s,
    ):
        local, acknowledgements = self.call_model_runner_acknowledged(
            "enable_qwen38_correctness_proof",
            bool(enabled),
            timeout_s=timeout_s,
        )
        rows = [local]
        rows.extend(
            acknowledgement.result
            for acknowledgement in acknowledgements
        )
        expected_ranks = list(range(self.model_runner.world_size))
        if (
            sorted(row.get("rank") for row in rows) != expected_ranks
            or any(row.get("enabled") is not bool(enabled) for row in rows)
        ):
            raise ValueError(
                "Qwen3.8 correctness proof acknowledgement mismatch"
            )
        return {
            "enabled": bool(enabled),
            "rank_inventory": expected_ranks,
        }

    def qwen38_correctness_step_proofs(self, *, timeout_s):
        local, acknowledgements = self.call_model_runner_acknowledged(
            "qwen38_correctness_step_proof",
            timeout_s=timeout_s,
        )
        rows = [local]
        rows.extend(
            acknowledgement.result
            for acknowledgement in acknowledgements
        )
        rows.sort(key=lambda row: row.get("rank", -1))
        if [row.get("rank") for row in rows] != list(
            range(self.model_runner.world_size)
        ):
            raise ValueError(
                "Qwen3.8 correctness proof rank inventory mismatch"
            )
        return tuple(rows)

    def qwen38_correctness_state_checkpoints(self, *, timeout_s):
        local, acknowledgements = self.call_model_runner_acknowledged(
            "qwen38_correctness_state_checkpoint",
            timeout_s=timeout_s,
        )
        ranked = [(0, local)]
        ranked.extend(
            (acknowledgement.rank, acknowledgement.result)
            for acknowledgement in acknowledgements
        )
        rows = {}
        for outer_rank, row in ranked:
            if (
                isinstance(outer_rank, bool)
                or not isinstance(outer_rank, int)
                or not isinstance(row, dict)
                or outer_rank in rows
                or row.get("rank") != outer_rank
            ):
                raise ValueError(
                    "Qwen3.8 state checkpoint rank mismatch"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "Qwen3.8 state checkpoint rank inventory mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def configure_h2d_slot_reuse_diagnostic(
        self,
        mode,
        *,
        timeout_s,
    ):
        local, acks = self.call_model_runner_acknowledged(
            "configure_h2d_slot_reuse_diagnostic",
            mode,
            timeout_s=timeout_s,
        )
        ranked = [(0, local)]
        ranked.extend((ack.rank, ack.result) for ack in acks)
        world_size = self.model_runner.world_size
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != {"rank", "mode"}
                or row.get("rank") != outer_rank
                or row.get("mode") != mode
                or outer_rank in rows
            ):
                raise ValueError(
                    "H2D slot-reuse configure rank or mode mismatch"
                )
            rows[outer_rank] = row
        expected = list(range(world_size))
        if sorted(rows) != expected:
            raise ValueError(
                "H2D slot-reuse configure rank inventory mismatch"
            )
        return {
            "mode": mode,
            "rank_inventory": expected,
        }

    def set_h2d_slot_reuse_diagnostic_context(
        self,
        engine_step,
        attention_stage="decode",
        *,
        timeout_s,
    ):
        local, acks = self.call_model_runner_acknowledged(
            "set_h2d_slot_reuse_diagnostic_context",
            engine_step,
            attention_stage,
            timeout_s=timeout_s,
        )
        ranked = [(0, local)]
        ranked.extend((ack.rank, ack.result) for ack in acks)
        world_size = self.model_runner.world_size
        rows = {}
        expected_fields = {
            "rank",
            "engine_step",
            "attention_stage",
        }
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != expected_fields
                or row.get("rank") != outer_rank
                or row.get("engine_step") != engine_step
                or row.get("attention_stage")
                != attention_stage
                or outer_rank in rows
            ):
                raise ValueError(
                    "H2D slot-reuse context rank mismatch"
                )
            rows[outer_rank] = row
        expected = list(range(world_size))
        if sorted(rows) != expected:
            raise ValueError(
                "H2D slot-reuse context rank inventory mismatch"
            )
        return {
            "engine_step": engine_step,
            "attention_stage": attention_stage,
            "rank_inventory": expected,
        }

    def drain_h2d_slot_reuse_diagnostic(
        self,
        *,
        timing_epsilon_ms,
        expected_mode,
        timeout_s,
    ):
        local, acks = self.call_model_runner_acknowledged(
            "drain_h2d_slot_reuse_diagnostic",
            timing_epsilon_ms,
            timeout_s=timeout_s,
        )
        ranked = [(0, local)]
        ranked.extend((ack.rank, ack.result) for ack in acks)
        fields = {
            "rank",
            "schema",
            "mode",
            "stream_inventory",
            "read_rows",
            "overwrite_rows",
        }
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != fields
                or row.get("rank") != outer_rank
                or row.get("schema")
                != H2D_SLOT_REUSE_SCHEMA
                or row.get("mode") != expected_mode
                or outer_rank in rows
            ):
                raise ValueError(
                    "H2D slot-reuse drain rank, schema, "
                    "or mode mismatch"
                )
            rows[outer_rank] = row
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "H2D slot-reuse drain rank inventory mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def h2d_slot_reuse_diagnostic_summaries(
        self,
        *,
        timeout_s,
    ):
        local, acks = self.call_model_runner_acknowledged(
            "h2d_slot_reuse_diagnostic_summary",
            timeout_s=timeout_s,
        )
        ranked = [(0, local)]
        ranked.extend((ack.rank, ack.result) for ack in acks)
        fields = {
            "rank",
            "mode",
            "retained_event_count",
            "read_row_count",
            "overwrite_row_count",
        }
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != fields
                or row.get("rank") != outer_rank
                or outer_rank in rows
            ):
                raise ValueError(
                    "H2D slot-reuse summary rank mismatch"
                )
            rows[outer_rank] = row
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "H2D slot-reuse summary rank inventory mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def read_step_logits_authority(self):
        if self.model_runner.rank != 0:
            raise RuntimeError(
                "step logits authority is available only on rank zero"
            )
        logits = self.model_runner.last_step_logits()
        if logits is None:
            raise RuntimeError(
                "step logits authority evidence is unavailable"
            )
        return logits.clone()

    def qwen35_hybrid_prefix_cache_snapshots(self, *, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "qwen35_hybrid_prefix_cache_snapshot",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or row.get("rank") != outer_rank
                or outer_rank in rows
            ):
                raise ValueError(
                    "hybrid prefix cache snapshot rank mismatch"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "hybrid prefix cache snapshot rank inventory mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def autoregressive_draft_authority_snapshots(
        self,
        *,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "autoregressive_draft_authority_snapshot",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        fields = {
            "rank",
            "world_size",
            "registered",
            "registration_consensus_sha256",
            "executor_descriptor",
            "checkpoint_identity",
            "tokenizer_contract",
            "registration_error",
            "executor",
        }
        rows = {}
        world_size = self.model_runner.world_size
        for outer_rank, row in ranked:
            if not isinstance(row, dict) or set(row) != fields:
                raise ValueError(
                    "autoregressive draft authority snapshot "
                    "fields mismatch"
                )
            if row["rank"] != outer_rank or outer_rank in rows:
                raise ValueError(
                    "autoregressive draft authority snapshot "
                    "rank mismatch"
                )
            if row["world_size"] != world_size:
                raise ValueError(
                    "autoregressive draft authority snapshot "
                    "world size mismatch"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "autoregressive draft authority snapshot "
                "rank inventory mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def qwen35_hybrid_prefix_authority_snapshots(self, *, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "qwen35_hybrid_prefix_authority_snapshot",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        fields = {
            "rank",
            "current_entries",
            "hits",
            "misses",
            "publication_commits",
            "invalidations",
            "clears",
            "last_publication_block_identities",
        }
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != fields
                or row["rank"] != outer_rank
                or outer_rank in rows
            ):
                raise ValueError(
                    "hybrid prefix authority snapshot rank mismatch"
                )
            for name in fields - {
                "rank",
                "last_publication_block_identities",
            }:
                value = row[name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value < 0
                ):
                    raise ValueError(
                        "hybrid prefix authority counter is invalid"
                    )
            block_identities = row[
                "last_publication_block_identities"
            ]
            if (
                not isinstance(block_identities, list)
                or any(
                    not isinstance(identity, list)
                    or len(identity) != 3
                    or any(
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < 0
                        for value in identity
                    )
                    for identity in block_identities
                )
            ):
                raise ValueError(
                    "hybrid prefix authority block identity is invalid"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "hybrid prefix authority snapshot rank inventory mismatch"
            )
        reference = {
            name: rows[0][name]
            for name in fields if name != "rank"
        }
        if any(
            {
                name: rows[rank][name]
                for name in fields if name != "rank"
            } != reference
            for rank in expected[1:]
        ):
            raise ValueError(
                "hybrid prefix authority snapshot rank parity mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def _collect_qwen35_hybrid_prefix_cache_mutation(
        self,
        method_name,
        result_field,
        *args,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                method_name,
                *args,
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for outer_rank, row in ranked:
            if (
                not isinstance(row, dict)
                or set(row) != {"rank", result_field}
                or row["rank"] != outer_rank
                or outer_rank in rows
            ):
                raise ValueError(
                    "hybrid prefix cache mutation rank mismatch"
                )
            value = row[result_field]
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    "hybrid prefix cache mutation count is invalid"
                )
            rows[outer_rank] = dict(row)
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError(
                "hybrid prefix cache mutation rank inventory mismatch"
            )
        counts = {rows[rank][result_field] for rank in expected}
        if len(counts) != 1:
            raise ValueError(
                "hybrid prefix cache mutation count parity mismatch"
            )
        return tuple(rows[rank] for rank in expected)

    def clear_qwen35_hybrid_prefix_caches(self, *, timeout_s):
        return self._collect_qwen35_hybrid_prefix_cache_mutation(
            "clear_qwen35_hybrid_prefix_cache",
            "cleared_entries",
            timeout_s=timeout_s,
        )

    def invalidate_qwen35_hybrid_prefix_blocks(
        self,
        block_identities,
        *,
        timeout_s,
    ):
        block_identities = tuple(
            tuple(identity)
            for identity in block_identities
        )
        return self._collect_qwen35_hybrid_prefix_cache_mutation(
            "invalidate_qwen35_hybrid_prefix_blocks",
            "invalidated_entries",
            block_identities,
            timeout_s=timeout_s,
        )

    def memory_snapshots(self, *, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "memory_snapshot",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for outer_rank, row in ranked:
            if not isinstance(row, dict) or outer_rank in rows:
                raise ValueError("memory snapshot rank mismatch")
            inner_rank = row.get("rank", outer_rank)
            if inner_rank != outer_rank:
                raise ValueError("memory snapshot rank mismatch")
            normalized = dict(row)
            normalized["rank"] = outer_rank
            rows[outer_rank] = normalized
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError("memory snapshot rank inventory mismatch")
        return tuple(rows[rank] for rank in expected)

    def reset_peak_memory_stats(self, *, timeout_s):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "reset_peak_memory_stats",
                timeout_s=timeout_s,
            )
        )
        ranked = [(0, local_result)]
        ranked.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        rows = {}
        for outer_rank, row in ranked:
            if not isinstance(row, dict) or outer_rank in rows:
                raise ValueError("peak reset rank mismatch")
            inner_rank = row.get("rank", outer_rank)
            if inner_rank != outer_rank:
                raise ValueError("peak reset rank mismatch")
            normalized = dict(row)
            normalized["rank"] = outer_rank
            rows[outer_rank] = normalized
        expected = tuple(range(self.model_runner.world_size))
        if tuple(sorted(rows)) != expected:
            raise ValueError("peak reset rank inventory mismatch")
        return tuple(rows[rank] for rank in expected)

    def _poison_model_runner_ack_collector(self, reason):
        collector = getattr(
            self,
            "model_runner_ack_collector",
            None,
        )
        if collector is not None:
            collector.poison(reason)

    def _validate_hybrid_prefix_restore_results(
        self,
        payload,
        operation,
        local_result,
        worker_acks,
        *,
        allowed_statuses,
    ):
        if (
            not isinstance(operation, str)
            or operation not in {
                "prepare",
                "validate",
                "commit",
                "rollback",
            }
        ):
            raise ValueError(
                f"unsupported hybrid prefix restore operation: {operation}"
            )
        ranked_rows = [(0, local_result)]
        ranked_rows.extend(
            (
                acknowledgement.rank,
                acknowledgement.result,
            )
            for acknowledgement in worker_acks
        )
        expected_ids = tuple(
            range(self.model_runner.world_size)
        )
        validated = {}
        try:
            for expected_participant_id, row in ranked_rows:
                if not isinstance(row, dict):
                    raise ValueError(
                        "hybrid prefix restore result must be a dict"
                    )
                required = {
                    "ticket_id",
                    "participant_id",
                    "operation",
                    "status",
                    "detail",
                }
                if set(row) != required:
                    raise ValueError(
                        "hybrid prefix restore result fields are invalid"
                    )
                if row["ticket_id"] != payload.ticket_id:
                    raise ValueError(
                        "hybrid prefix restore ticket id mismatch"
                    )
                participant_id = row["participant_id"]
                if (
                    isinstance(participant_id, bool)
                    or not isinstance(participant_id, int)
                    or participant_id not in expected_ids
                ):
                    raise ValueError(
                        "hybrid prefix restore participant id mismatch"
                    )
                if participant_id != expected_participant_id:
                    raise ValueError(
                        "hybrid prefix restore inner participant id "
                        "does not match outer rank"
                    )
                if participant_id in validated:
                    raise ValueError(
                        "duplicate hybrid prefix restore participant result"
                    )
                if row["operation"] != operation:
                    raise ValueError(
                        "hybrid prefix restore operation mismatch"
                    )
                if row["status"] not in allowed_statuses:
                    raise ValueError(
                        "hybrid prefix restore status is invalid"
                    )
                if not isinstance(row["detail"], str):
                    raise ValueError(
                        "hybrid prefix restore detail must be a string"
                    )
                validated[participant_id] = dict(row)
            if tuple(sorted(validated)) != expected_ids:
                raise ValueError(
                    "hybrid prefix restore participant results are incomplete"
                )
        except (ValueError, RuntimeError) as error:
            self._poison_model_runner_ack_collector(
                "invalid hybrid prefix restore nested result: "
                f"{error}"
            )
            raise
        return tuple(
            validated[participant_id]
            for participant_id in expected_ids
        )

    def _validate_hybrid_prefix_publication_payloads(
        self,
        payloads,
    ):
        world_size = self.model_runner.world_size
        if (
            not isinstance(payloads, tuple)
            or len(payloads) != world_size
            or any(
                not isinstance(
                    payload,
                    Qwen35HybridPrefixPublicationPayload,
                )
                for payload in payloads
            )
        ):
            raise ValueError(
                "publication payload matrix must contain one "
                "payload per ModelRunner rank"
            )
        payloads = tuple(sorted(
            payloads,
            key=lambda payload: payload.participant_id,
        ))
        expected_ids = tuple(range(world_size))
        if tuple(
            payload.participant_id for payload in payloads
        ) != expected_ids:
            raise ValueError(
                "publication payload participant ids must match ranks"
            )
        reference = payloads[0]
        for payload in payloads[1:]:
            for name in (
                "ticket_id",
                "request_id",
                "key",
                "token_ids",
                "block_identities",
            ):
                if getattr(payload, name) != getattr(reference, name):
                    raise ValueError(
                        "publication payload identity mismatch across "
                        f"ranks: {name}"
                    )
        if reference.key.tensor_parallel_size != world_size:
            raise ValueError(
                "publication payload tensor parallel size must match "
                "ModelRunner world size"
            )
        return payloads

    def _validate_hybrid_prefix_publication_results(
        self,
        payloads,
        operation,
        local_result,
        worker_acks,
        *,
        allowed_statuses,
    ):
        if operation not in {
            "prepare",
            "precommit",
            "finalize",
            "seal",
            "rollback",
        }:
            raise ValueError(
                "unsupported hybrid prefix publication operation: "
                f"{operation}"
            )
        payloads = self._validate_hybrid_prefix_publication_payloads(
            payloads
        )
        ranked_rows = [(0, local_result)]
        ranked_rows.extend(
            (
                acknowledgement.rank,
                acknowledgement.result,
            )
            for acknowledgement in worker_acks
        )
        expected_ids = tuple(range(self.model_runner.world_size))
        required = {
            "ticket_id",
            "participant_id",
            "operation",
            "status",
            "detail",
        }
        validated = {}
        try:
            for outer_rank, row in ranked_rows:
                if not isinstance(row, dict):
                    raise ValueError(
                        "hybrid prefix publication result must be a dict"
                    )
                if set(row) != required:
                    raise ValueError(
                        "hybrid prefix publication result fields are invalid"
                    )
                participant_id = row["participant_id"]
                if (
                    isinstance(outer_rank, bool)
                    or not isinstance(outer_rank, int)
                    or outer_rank not in expected_ids
                    or isinstance(participant_id, bool)
                    or not isinstance(participant_id, int)
                    or participant_id not in expected_ids
                ):
                    raise ValueError(
                        "hybrid prefix publication participant id mismatch"
                    )
                if participant_id != outer_rank:
                    raise ValueError(
                        "hybrid prefix publication inner participant id "
                        "does not match outer rank"
                    )
                if participant_id in validated:
                    raise ValueError(
                        "duplicate hybrid prefix publication participant "
                        "result"
                    )
                payload = payloads[participant_id]
                if row["ticket_id"] != payload.ticket_id:
                    raise ValueError(
                        "hybrid prefix publication ticket id mismatch"
                    )
                if row["operation"] != operation:
                    raise ValueError(
                        "hybrid prefix publication operation mismatch"
                    )
                if row["status"] not in allowed_statuses:
                    raise ValueError(
                        "hybrid prefix publication status is invalid"
                    )
                if not isinstance(row["detail"], str):
                    raise ValueError(
                        "hybrid prefix publication detail must be a string"
                    )
                validated[participant_id] = dict(row)
            if tuple(sorted(validated)) != expected_ids:
                raise ValueError(
                    "hybrid prefix publication participant results "
                    "are incomplete"
                )
        except (ValueError, RuntimeError) as error:
            self._poison_model_runner_ack_collector(
                "invalid hybrid prefix publication nested result: "
                f"{error}"
            )
            raise
        return tuple(
            validated[participant_id]
            for participant_id in expected_ids
        )

    def _call_model_runner_hybrid_prefix_publication_phase(
        self,
        operation,
        payloads,
        *,
        timeout_s,
    ):
        method_names = {
            "prepare": "prepare_hybrid_prefix_publication",
            "precommit": "precommit_hybrid_prefix_publication",
            "finalize": "finalize_hybrid_prefix_publication",
            "seal": "seal_hybrid_prefix_publication",
            "rollback": "rollback_hybrid_prefix_publication",
        }
        status_matrix = {
            "prepare": {"prepared", "rejected", "error"},
            "precommit": {"precommitted", "error"},
            "finalize": {"finalized", "error"},
            "seal": {"committed", "error"},
            "rollback": {"rolled_back", "error"},
        }
        if operation not in method_names:
            raise ValueError(
                "unsupported hybrid prefix publication operation: "
                f"{operation}"
            )
        payloads = self._validate_hybrid_prefix_publication_payloads(
            payloads
        )
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                method_names[operation],
                payloads,
                timeout_s=timeout_s,
            )
        )
        return self._validate_hybrid_prefix_publication_results(
            payloads,
            operation,
            local_result,
            worker_acks,
            allowed_statuses=status_matrix[operation],
        )

    def prepare_model_runner_hybrid_prefix_publication(
        self,
        payloads,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_publication_phase(
            "prepare",
            payloads,
            timeout_s=timeout_s,
        )

    def precommit_model_runner_hybrid_prefix_publication(
        self,
        payloads,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_publication_phase(
            "precommit",
            payloads,
            timeout_s=timeout_s,
        )

    def finalize_model_runner_hybrid_prefix_publication(
        self,
        payloads,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_publication_phase(
            "finalize",
            payloads,
            timeout_s=timeout_s,
        )

    def seal_model_runner_hybrid_prefix_publication(
        self,
        payloads,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_publication_phase(
            "seal",
            payloads,
            timeout_s=timeout_s,
        )

    def rollback_model_runner_hybrid_prefix_publication(
        self,
        payloads,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_publication_phase(
            "rollback",
            payloads,
            timeout_s=timeout_s,
        )

    def install_qwen35_hybrid_prefix_engine_publication_coordinator(
        self,
        coordinator,
    ):
        if not isinstance(
            coordinator,
            Qwen35HybridPrefixEnginePublicationCoordinator,
        ):
            raise ValueError(
                "coordinator must be a "
                "Qwen35HybridPrefixEnginePublicationCoordinator"
            )
        if coordinator.engine is not self:
            raise ValueError(
                "coordinator must target this LLMEngine"
            )
        current = getattr(
            self,
            "qwen35_hybrid_prefix_engine_publication_coordinator",
            None,
        )
        if current is not None:
            if current is coordinator:
                return
            raise RuntimeError(
                "Engine hybrid prefix publication coordinator "
                "is already installed"
            )
        self.qwen35_hybrid_prefix_engine_publication_coordinator = (
            coordinator
        )

    def publish_qwen35_hybrid_prefix(self, payloads):
        coordinator = getattr(
            self,
            "qwen35_hybrid_prefix_engine_publication_coordinator",
            None,
        )
        if coordinator is None:
            raise RuntimeError(
                "Engine hybrid prefix publication coordinator "
                "is not installed"
            )
        return coordinator.publish(payloads)

    def install_qwen35_hybrid_prefix_source_publisher(
        self,
        *,
        model_fingerprint,
        layout_fingerprint,
        dtype,
    ):
        configuration = (
            model_fingerprint,
            layout_fingerprint,
            dtype,
        )
        current = getattr(
            self,
            "qwen35_hybrid_prefix_source_publisher",
            None,
        )
        if current is not None:
            if getattr(
                self,
                "qwen35_hybrid_prefix_source_publisher_configuration",
                None,
            ) == configuration:
                return current
            raise RuntimeError(
                "Engine hybrid prefix source publisher "
                "is already installed"
            )
        publisher = Qwen35HybridPrefixSourcePublisher(
            self,
            model_fingerprint=model_fingerprint,
            layout_fingerprint=layout_fingerprint,
            dtype=dtype,
        )
        hook = publisher.publish
        self.scheduler.install_prefill_commit_hook(hook)
        self.qwen35_hybrid_prefix_source_publisher = publisher
        self.qwen35_hybrid_prefix_source_publisher_hook = hook
        self.qwen35_hybrid_prefix_source_publisher_configuration = (
            configuration
        )
        return publisher

    def install_configured_qwen35_hybrid_prefix_source_publisher(
        self,
    ):
        identity = getattr(
            self,
            "qwen35_hybrid_prefix_runtime_identity",
            None,
        )
        if not isinstance(
            identity,
            Qwen35HybridPrefixRuntimeIdentity,
        ):
            raise RuntimeError(
                "Qwen3.5 hybrid prefix runtime identity "
                "is not configured"
            )
        return self.install_qwen35_hybrid_prefix_source_publisher(
            model_fingerprint=identity.model_fingerprint,
            layout_fingerprint=identity.layout_fingerprint,
            dtype=identity.dtype,
        )

    def configure_qwen35_hybrid_prefix_publication_runtime(
        self,
        *,
        model_fingerprint,
        max_entries,
        max_bytes,
        representation="exact_restore",
        timeout_s,
    ):
        model_fingerprint = validate_qwen35_model_fingerprint(
            model_fingerprint
        )
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries <= 0
        ):
            raise ValueError("max_entries must be a positive integer")
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError("max_bytes must be a positive integer")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be positive")
        timeout_s = float(timeout_s)
        if representation not in {
            "exact_restore",
            "recurrent_int8_per_row",
        }:
            raise ValueError(
                "unsupported Qwen3.5 hybrid prefix "
                f"representation: {representation}"
            )
        configuration = (
            model_fingerprint,
            max_entries,
            max_bytes,
            representation,
            timeout_s,
        )
        current = getattr(
            self,
            "qwen35_hybrid_prefix_publication_runtime_configuration",
            None,
        )
        if current is not None and current != configuration:
            raise RuntimeError(
                "Qwen3.5 hybrid prefix publication runtime "
                "is already configured"
            )

        restore_configuration = getattr(
            self,
            "qwen35_hybrid_prefix_restore_configuration",
            None,
        )
        if (
            representation == "exact_restore"
            and isinstance(restore_configuration, tuple)
            and len(restore_configuration) == 3
        ):
            restore_configuration = (
                restore_configuration[0],
                restore_configuration[1],
                representation,
                restore_configuration[2],
            )
        expected_restore_configuration = (
            max_entries,
            max_bytes,
            representation,
            timeout_s,
        )
        if (
            restore_configuration is not None
            and restore_configuration
            != expected_restore_configuration
        ):
            raise RuntimeError(
                "Qwen3.5 hybrid prefix restore configuration "
                "conflicts with publication runtime"
            )
        restore_coordinator = getattr(
            self,
            "qwen35_hybrid_prefix_engine_restore_coordinator",
            None,
        )
        if (
            restore_configuration is None
            and restore_coordinator is not None
        ):
            raise RuntimeError(
                "Qwen3.5 hybrid prefix restore coordinator "
                "is installed before restore configuration"
            )
        if restore_configuration is not None and (
            not isinstance(
                restore_coordinator,
                Qwen35HybridPrefixEngineRestoreCoordinator,
            )
            or restore_coordinator.engine is not self
            or restore_coordinator.timeout_s != timeout_s
        ):
            raise RuntimeError(
                "Qwen3.5 hybrid prefix restore state is incomplete"
            )

        identity_configuration = getattr(
            self,
            "qwen35_hybrid_prefix_runtime_identity_configuration",
            None,
        )
        expected_identity_configuration = (
            model_fingerprint,
            timeout_s,
        )
        identity = getattr(
            self,
            "qwen35_hybrid_prefix_runtime_identity",
            None,
        )
        if (
            identity_configuration is None
            and identity is not None
        ):
            raise RuntimeError(
                "Qwen3.5 hybrid prefix runtime identity state "
                "is incomplete"
            )
        if identity_configuration is not None:
            if restore_configuration is None:
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix runtime identity "
                    "is installed before restore configuration"
                )
            if identity_configuration != expected_identity_configuration:
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix runtime identity "
                    "conflicts with publication runtime"
                )
            if not isinstance(
                identity,
                Qwen35HybridPrefixRuntimeIdentity,
            ):
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix runtime identity "
                    "state is incomplete"
                )

        coordinator = getattr(
            self,
            "qwen35_hybrid_prefix_engine_publication_coordinator",
            None,
        )
        if coordinator is not None:
            if identity_configuration is None:
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix publication coordinator "
                    "is installed before runtime identity"
                )
            if (
                not isinstance(
                    coordinator,
                    Qwen35HybridPrefixEnginePublicationCoordinator,
                )
                or coordinator.engine is not self
                or coordinator.timeout_s != timeout_s
            ):
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix publication coordinator "
                    "conflicts with publication runtime"
                )

        publisher = getattr(
            self,
            "qwen35_hybrid_prefix_source_publisher",
            None,
        )
        publisher_configuration = getattr(
            self,
            "qwen35_hybrid_prefix_source_publisher_configuration",
            None,
        )
        if (publisher is None) != (publisher_configuration is None):
            raise RuntimeError(
                "Qwen3.5 hybrid prefix source publisher state "
                "is incomplete"
            )
        if publisher is not None:
            if coordinator is None or identity_configuration is None:
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix source publisher "
                    "is installed before publication dependencies"
                )
            expected_publisher_configuration = (
                identity.model_fingerprint,
                identity.layout_fingerprint,
                identity.dtype,
            )
            if (
                identity.model_fingerprint != model_fingerprint
                or publisher_configuration
                != expected_publisher_configuration
            ):
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix source publisher "
                    "conflicts with publication runtime"
                )

        aggregate_publisher = getattr(
            self,
            "qwen35_hybrid_prefix_publication_runtime_publisher",
            None,
        )
        if current is None and aggregate_publisher is not None:
            raise RuntimeError(
                "Qwen3.5 hybrid prefix publication runtime "
                "completion state is incomplete"
            )
        if current is not None:
            if (
                aggregate_publisher is None
                or aggregate_publisher is not publisher
            ):
                raise RuntimeError(
                    "Qwen3.5 hybrid prefix publication runtime "
                    "completion state is incomplete"
                )
            return aggregate_publisher

        restore_kwargs = {
            "max_entries": max_entries,
            "max_bytes": max_bytes,
            "timeout_s": timeout_s,
        }
        if representation != "exact_restore":
            restore_kwargs["representation"] = representation
        self.configure_qwen35_hybrid_prefix_restore(
            **restore_kwargs,
        )
        self.configure_qwen35_hybrid_prefix_runtime_identity(
            model_fingerprint=model_fingerprint,
            timeout_s=timeout_s,
        )
        if coordinator is None:
            coordinator = (
                Qwen35HybridPrefixEnginePublicationCoordinator(
                    self,
                    timeout_s=timeout_s,
                )
            )
            self.install_qwen35_hybrid_prefix_engine_publication_coordinator(
                coordinator
            )
        publisher = (
            self
            .install_configured_qwen35_hybrid_prefix_source_publisher()
        )
        self.qwen35_hybrid_prefix_publication_runtime_publisher = (
            publisher
        )
        self.qwen35_hybrid_prefix_publication_runtime_configuration = (
            configuration
        )
        return publisher

    def configure_qwen35_hybrid_prefix_runtime_identity(
        self,
        *,
        model_fingerprint,
        timeout_s,
    ):
        model_fingerprint = validate_qwen35_model_fingerprint(
            model_fingerprint
        )
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be positive")
        configuration = (
            model_fingerprint,
            float(timeout_s),
        )
        current = getattr(
            self,
            "qwen35_hybrid_prefix_runtime_identity_configuration",
            None,
        )
        if current is not None:
            if current == configuration:
                return self.qwen35_hybrid_prefix_runtime_identity
            raise RuntimeError(
                "Qwen3.5 hybrid prefix runtime identity "
                "is already configured"
            )
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "bind_qwen35_hybrid_prefix_runtime_identity",
                model_fingerprint,
                timeout_s=timeout_s,
            )
        )
        ranked_rows = [(0, local_result)]
        ranked_rows.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        expected_ranks = tuple(
            range(self.model_runner.world_size)
        )
        required = {
            "participant_id",
            "model_fingerprint",
            "layout_fingerprint",
            "dtype",
        }
        rows = {}
        dtype_by_name = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        try:
            for outer_rank, row in ranked_rows:
                if not isinstance(row, dict) or set(row) != required:
                    raise ValueError(
                        "hybrid prefix runtime identity fields "
                        "are invalid"
                    )
                participant_id = row["participant_id"]
                if (
                    isinstance(outer_rank, bool)
                    or not isinstance(outer_rank, int)
                    or outer_rank not in expected_ranks
                    or participant_id != outer_rank
                ):
                    raise ValueError(
                        "hybrid prefix runtime identity rank "
                        "is invalid"
                    )
                validate_qwen35_model_fingerprint(
                    row["model_fingerprint"]
                )
                if (
                    not isinstance(row["layout_fingerprint"], str)
                    or not row["layout_fingerprint"]
                ):
                    raise ValueError(
                        "hybrid prefix runtime identity layout "
                        "is invalid"
                    )
                if row["dtype"] not in dtype_by_name:
                    raise ValueError(
                        "hybrid prefix runtime identity dtype "
                        "is invalid"
                    )
                if outer_rank in rows:
                    raise ValueError(
                        "duplicate hybrid prefix runtime identity rank"
                    )
                rows[outer_rank] = dict(row)
            if tuple(sorted(rows)) != expected_ranks:
                raise ValueError(
                    "hybrid prefix runtime identity ranks "
                    "are incomplete"
                )
            reference = rows[0]
            for rank in expected_ranks:
                row = rows[rank]
                for name in (
                    "model_fingerprint",
                    "layout_fingerprint",
                    "dtype",
                ):
                    if row[name] != reference[name]:
                        raise ValueError(
                            "hybrid prefix runtime identity "
                            f"mismatch: {name}"
                        )
            if reference["model_fingerprint"] != model_fingerprint:
                raise ValueError(
                    "hybrid prefix runtime identity model "
                    "does not match request"
                )
            identity = Qwen35HybridPrefixRuntimeIdentity(
                model_fingerprint=reference["model_fingerprint"],
                layout_fingerprint=reference["layout_fingerprint"],
                dtype=dtype_by_name[reference["dtype"]],
            )
        except (ValueError, RuntimeError) as error:
            self._poison_model_runner_ack_collector(
                "invalid hybrid prefix runtime identity: "
                f"{error}"
            )
            raise
        self.qwen35_hybrid_prefix_runtime_identity = identity
        self.qwen35_hybrid_prefix_runtime_identity_configuration = (
            configuration
        )
        return identity

    def bind_qwen35_loaded_checkpoint_candidates(
        self,
        *,
        timeout_s,
    ):
        timeout_value = (
            float(timeout_s)
            if (
                not isinstance(timeout_s, bool)
                and isinstance(timeout_s, (int, float))
            )
            else None
        )
        if (
            timeout_value is None
            or timeout_value != timeout_value
            or timeout_value in (float("inf"), float("-inf"))
            or timeout_value <= 0
        ):
            raise ValueError("timeout_s must be positive and finite")
        timeout_s = timeout_value
        current = getattr(
            self,
            "qwen35_loaded_checkpoint_candidate_binding_configuration",
            None,
        )
        rows = getattr(
            self,
            "qwen35_loaded_checkpoint_candidate_binding_rows",
            None,
        )
        if current is not None:
            if (
                not isinstance(current, tuple)
                or len(current) != 4
                or not all(
                    isinstance(value, str) and value
                    for value in current[:3]
                )
            ):
                raise RuntimeError(
                    "Qwen3.5 loaded checkpoint candidate binding "
                    "completion state is incomplete"
                )
            try:
                validate_qwen35_model_fingerprint(current[0])
            except ValueError as error:
                raise RuntimeError(
                    "Qwen3.5 loaded checkpoint candidate binding "
                    "completion state is incomplete"
                ) from error
            if current[2] not in {
                "float16",
                "bfloat16",
                "float32",
            }:
                raise RuntimeError(
                    "Qwen3.5 loaded checkpoint candidate binding "
                    "completion state is incomplete"
                )
            if current[3] != timeout_s:
                raise RuntimeError(
                    "Qwen3.5 loaded checkpoint candidates "
                    "are already configured"
                )
            if (
                not isinstance(rows, tuple)
                or len(rows) != self.model_runner.world_size
            ):
                raise RuntimeError(
                    "Qwen3.5 loaded checkpoint candidate binding "
                    "completion state is incomplete"
                )
            required = {
                "participant_id",
                "operation",
                "status",
                "model_fingerprint",
                "layout_fingerprint",
                "dtype",
                "detail",
            }
            for rank, row in enumerate(rows):
                if (
                    not isinstance(row, dict)
                    or set(row) != required
                    or row["participant_id"] != rank
                    or row["operation"]
                    != "bind_loaded_checkpoint_candidate"
                    or row["status"] != "bound"
                    or row["model_fingerprint"] != current[0]
                    or row["layout_fingerprint"] != current[1]
                    or row["dtype"] != current[2]
                    or row["detail"] != ""
                ):
                    raise RuntimeError(
                        "Qwen3.5 loaded checkpoint candidate binding "
                        "completion state is incomplete"
                    )
            return rows
        if rows is not None:
            raise RuntimeError(
                "Qwen3.5 loaded checkpoint candidate binding "
                "completion state is incomplete"
            )

        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "bind_published_qwen35_loaded_checkpoint_candidate",
                timeout_s=timeout_s,
            )
        )
        ranked_rows = [(0, local_result)]
        ranked_rows.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        expected_ranks = tuple(
            range(self.model_runner.world_size)
        )
        if len(ranked_rows) != len(expected_ranks):
            raise RuntimeError(
                "loaded checkpoint candidate binding result count "
                "is incomplete"
            )
        required = {
            "participant_id",
            "operation",
            "status",
            "model_fingerprint",
            "layout_fingerprint",
            "dtype",
            "detail",
        }
        validated = {}
        for outer_rank, row in ranked_rows:
            if not isinstance(row, dict) or set(row) != required:
                raise RuntimeError(
                    "loaded checkpoint candidate binding result "
                    "fields are invalid"
                )
            participant_id = row["participant_id"]
            if (
                isinstance(outer_rank, bool)
                or not isinstance(outer_rank, int)
                or outer_rank not in expected_ranks
                or participant_id != outer_rank
                or participant_id in validated
            ):
                raise RuntimeError(
                    "loaded checkpoint candidate binding participant "
                    "is invalid"
                )
            if (
                row["operation"]
                != "bind_loaded_checkpoint_candidate"
            ):
                raise RuntimeError(
                    "loaded checkpoint candidate binding operation "
                    "is invalid"
                )
            if row["status"] not in {"bound", "error"}:
                raise RuntimeError(
                    "loaded checkpoint candidate binding status "
                    "is invalid"
                )
            if not isinstance(row["detail"], str):
                raise RuntimeError(
                    "loaded checkpoint candidate binding detail "
                    "is invalid"
                )
            for name in (
                "model_fingerprint",
                "layout_fingerprint",
                "dtype",
            ):
                if not isinstance(row[name], str):
                    raise RuntimeError(
                        "loaded checkpoint candidate binding "
                        f"{name} is invalid"
                    )
            if row["status"] == "error":
                if any(
                    row[name]
                    for name in (
                        "model_fingerprint",
                        "layout_fingerprint",
                        "dtype",
                    )
                ):
                    raise RuntimeError(
                        "loaded checkpoint candidate binding error "
                        "identity must be empty"
                    )
            else:
                if (
                    not row["model_fingerprint"]
                    or not row["layout_fingerprint"]
                    or not row["dtype"]
                    or row["detail"]
                ):
                    raise RuntimeError(
                        "loaded checkpoint candidate bound identity "
                        "is invalid"
                    )
                try:
                    validate_qwen35_model_fingerprint(
                        row["model_fingerprint"]
                    )
                except ValueError as error:
                    raise RuntimeError(
                        "loaded checkpoint candidate binding "
                        "model_fingerprint is invalid"
                    ) from error
                if row["dtype"] not in {
                    "float16",
                    "bfloat16",
                    "float32",
                }:
                    raise RuntimeError(
                        "loaded checkpoint candidate binding "
                        "dtype is invalid"
                    )
            validated[participant_id] = dict(row)
        if tuple(sorted(validated)) != expected_ranks:
            raise RuntimeError(
                "loaded checkpoint candidate binding ranks "
                "are incomplete"
            )
        rows = tuple(
            validated[rank]
            for rank in expected_ranks
        )
        failed = next(
            (row for row in rows if row["status"] == "error"),
            None,
        )
        if failed is not None:
            raise RuntimeError(
                "loaded checkpoint candidate binding failed: "
                f"rank={failed['participant_id']}, "
                f"detail={failed['detail']}"
            )
        reference = rows[0]
        for rank in expected_ranks:
            row = rows[rank]
            for name in (
                "model_fingerprint",
                "layout_fingerprint",
                "dtype",
            ):
                if row[name] != reference[name]:
                    raise RuntimeError(
                        "loaded checkpoint candidate binding "
                        f"mismatch: {name}"
                    )
        configuration = (
            reference["model_fingerprint"],
            reference["layout_fingerprint"],
            reference["dtype"],
            timeout_s,
        )
        self.qwen35_loaded_checkpoint_candidate_binding_rows = rows
        self.qwen35_loaded_checkpoint_candidate_binding_configuration = (
            configuration
        )
        return rows

    def prepare_model_runner_hybrid_prefix_restore(
        self,
        payload,
        *,
        timeout_s,
    ):
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "prepare_hybrid_prefix_restore",
                payload,
                timeout_s=timeout_s,
            )
        )
        return self._validate_hybrid_prefix_restore_results(
            payload,
            "prepare",
            local_result,
            worker_acks,
            allowed_statuses={
                "prepared",
                "miss",
                "error",
            },
        )

    def _call_model_runner_hybrid_prefix_restore_operation(
        self,
        operation,
        payload,
        *,
        timeout_s,
    ):
        if operation not in {
            "validate",
            "commit",
            "rollback",
        }:
            raise ValueError(
                f"unsupported hybrid prefix restore operation: {operation}"
            )
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                f"{operation}_hybrid_prefix_restore",
                payload,
                timeout_s=timeout_s,
            )
        )
        rows = self._validate_hybrid_prefix_restore_results(
            payload,
            operation,
            local_result,
            worker_acks,
            allowed_statuses={"ok", "error"},
        )
        for row in rows:
            if row["status"] != "ok":
                error = RuntimeError(
                    "hybrid prefix restore operation failed: "
                    f"participant={row['participant_id']}, "
                    f"operation={operation}, detail={row['detail']}"
                )
                self._poison_model_runner_ack_collector(str(error))
                raise error
        return rows

    def validate_model_runner_hybrid_prefix_restore(
        self,
        payload,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_restore_operation(
            "validate",
            payload,
            timeout_s=timeout_s,
        )

    def commit_model_runner_hybrid_prefix_restore(
        self,
        payload,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_restore_operation(
            "commit",
            payload,
            timeout_s=timeout_s,
        )

    def rollback_model_runner_hybrid_prefix_restore(
        self,
        payload,
        *,
        timeout_s,
    ):
        return self._call_model_runner_hybrid_prefix_restore_operation(
            "rollback",
            payload,
            timeout_s=timeout_s,
        )

    def install_qwen35_hybrid_prefix_engine_restore_coordinator(
        self,
        coordinator,
    ):
        if not isinstance(
            coordinator,
            Qwen35HybridPrefixEngineRestoreCoordinator,
        ):
            raise ValueError(
                "coordinator must be a "
                "Qwen35HybridPrefixEngineRestoreCoordinator"
            )
        if coordinator.engine is not self:
            raise ValueError(
                "coordinator must target this LLMEngine"
            )
        if coordinator.block_manager is not (
            self.scheduler.block_manager
        ):
            raise ValueError(
                "coordinator must use the Scheduler BlockManager"
            )
        if coordinator.state_allocator is not (
            self.scheduler.hybrid_state_allocator
        ):
            raise ValueError(
                "coordinator must use the Scheduler state allocator"
            )
        current = (
            self.qwen35_hybrid_prefix_engine_restore_coordinator
        )
        if current is not None and current is not coordinator:
            raise RuntimeError(
                "Engine hybrid prefix restore coordinator "
                "is already installed"
            )
        self.qwen35_hybrid_prefix_engine_restore_coordinator = (
            coordinator
        )

    def acquire_qwen35_hybrid_prefix(
        self,
        sequence,
        key,
        token_ids,
    ):
        coordinator = (
            self.qwen35_hybrid_prefix_engine_restore_coordinator
        )
        if coordinator is None:
            raise RuntimeError(
                "Engine hybrid prefix restore coordinator "
                "is not installed"
            )
        return coordinator.acquire(sequence, key, token_ids)

    def configure_qwen35_hybrid_prefix_restore(
        self,
        *,
        max_entries,
        max_bytes,
        representation="exact_restore",
        timeout_s,
    ):
        if (
            isinstance(max_entries, bool)
            or not isinstance(max_entries, int)
            or max_entries <= 0
        ):
            raise ValueError("max_entries must be a positive integer")
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise ValueError("max_bytes must be a positive integer")
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be positive")
        representation_identities = {
            "exact_restore": (
                "qwen35_hybrid_prefix_exact_v1",
                None,
            ),
            "recurrent_int8_per_row": (
                "qwen35_hybrid_prefix_recurrent_int8_v1",
                "qwen35_recurrent_symmetric_int8_per_row_v1",
            ),
        }
        if representation not in representation_identities:
            raise ValueError(
                "unsupported Qwen3.5 hybrid prefix "
                f"representation: {representation}"
            )
        representation_version, codec = (
            representation_identities[representation]
        )
        configuration = (
            max_entries,
            max_bytes,
            representation,
            float(timeout_s),
        )
        current = getattr(
            self,
            "qwen35_hybrid_prefix_restore_configuration",
            None,
        )
        if current is not None:
            if current == configuration:
                return (
                    self
                    .qwen35_hybrid_prefix_engine_restore_coordinator
                )
            raise RuntimeError(
                "Qwen3.5 hybrid prefix restore is already configured"
            )
        allocator = getattr(
            self.scheduler,
            "hybrid_state_allocator",
            None,
        )
        if allocator is None:
            raise RuntimeError(
                "Scheduler hybrid state allocator is not installed"
            )
        local_result, worker_acks = (
            self.call_model_runner_acknowledged(
                "configure_qwen35_hybrid_prefix_restore_owner",
                max_entries,
                max_bytes,
                representation,
                timeout_s=timeout_s,
            )
        )
        ranked_rows = [(0, local_result)]
        ranked_rows.extend(
            (ack.rank, ack.result)
            for ack in worker_acks
        )
        expected_ranks = tuple(
            range(self.model_runner.world_size)
        )
        rows = {}
        required = {
            "participant_id",
            "capacity",
            "layout_fingerprint",
            "bytes_per_slot",
            "max_entries",
            "max_bytes",
            "representation",
            "representation_version",
            "codec",
        }
        try:
            for outer_rank, row in ranked_rows:
                if not isinstance(row, dict):
                    raise ValueError(
                        "hybrid prefix restore owner identity "
                        "fields are invalid"
                    )
                row = dict(row)
                missing = required - set(row)
                if missing:
                    legacy_identity_fields = {
                        "representation",
                        "representation_version",
                        "codec",
                    }
                    if (
                        representation != "exact_restore"
                        or missing != legacy_identity_fields
                        or set(row) != required - legacy_identity_fields
                    ):
                        raise ValueError(
                            "hybrid prefix restore owner identity "
                            "fields are invalid"
                        )
                    row.update({
                        "representation": representation,
                        "representation_version": (
                            representation_version
                        ),
                        "codec": codec,
                    })
                elif set(row) != required:
                    raise ValueError(
                        "hybrid prefix restore owner identity "
                        "fields are invalid"
                    )
                if row["participant_id"] != outer_rank:
                    raise ValueError(
                        "hybrid prefix restore owner inner rank "
                        "does not match outer rank"
                    )
                for name in (
                    "participant_id",
                    "capacity",
                    "bytes_per_slot",
                    "max_entries",
                    "max_bytes",
                ):
                    value = row[name]
                    minimum = 0 if name == "participant_id" else 1
                    if (
                        isinstance(value, bool)
                        or not isinstance(value, int)
                        or value < minimum
                    ):
                        raise ValueError(
                            "hybrid prefix restore owner identity "
                            f"{name} is invalid"
                        )
                if (
                    not isinstance(row["layout_fingerprint"], str)
                    or not row["layout_fingerprint"]
                ):
                    raise ValueError(
                        "hybrid prefix restore owner layout "
                        "fingerprint is invalid"
                    )
                if (
                    row["representation"]
                    != representation
                    or row["representation_version"]
                    != representation_version
                    or row["codec"] != codec
                ):
                    raise ValueError(
                        "hybrid prefix restore owner identity "
                        "mismatch: representation"
                    )
                if outer_rank in rows:
                    raise ValueError(
                        "duplicate hybrid prefix restore owner rank"
                    )
                rows[outer_rank] = row
            if tuple(sorted(rows)) != expected_ranks:
                raise ValueError(
                    "hybrid prefix restore owner ranks are incomplete"
                )
            reference = rows[0]
            for rank in expected_ranks:
                row = rows[rank]
                for name in (
                    "capacity",
                    "layout_fingerprint",
                    "bytes_per_slot",
                    "max_entries",
                    "max_bytes",
                    "representation",
                    "representation_version",
                    "codec",
                ):
                    if row[name] != reference[name]:
                        raise ValueError(
                            "hybrid prefix restore owner identity "
                            f"mismatch: {name}"
                        )
            if reference["capacity"] != allocator.capacity:
                raise RuntimeError(
                    "hybrid prefix restore owner capacity does not "
                    "match Scheduler allocator capacity"
                )
            if (
                reference["max_entries"] != max_entries
                or reference["max_bytes"] != max_bytes
            ):
                raise RuntimeError(
                    "hybrid prefix restore owner cache limits "
                    "do not match request"
                )
        except (ValueError, RuntimeError) as error:
            self._poison_model_runner_ack_collector(
                "invalid hybrid prefix restore owner identity: "
                f"{error}"
            )
            raise
        coordinator = Qwen35HybridPrefixEngineRestoreCoordinator(
            self,
            self.scheduler.block_manager,
            allocator,
            timeout_s=timeout_s,
        )
        self.install_qwen35_hybrid_prefix_engine_restore_coordinator(
            coordinator
        )
        self.qwen35_hybrid_prefix_restore_configuration = (
            configuration
        )
        return coordinator

    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams,
        *,
        arrival_ns: int | None = None,
    ):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        hier_mgr = getattr(self, "hierarchical_parametric_cache", None)
        registry = getattr(self, "prefix_lora_registry", None)
        explicit_slot = int(getattr(sampling_params, "lora_slot_id", 0))
        explicit_parent = int(getattr(sampling_params, "lora_parent_slot_id", 0))
        explicit_lat_dir = int(getattr(sampling_params, "latent_dir_slot_id", 0))
        lat_registry = getattr(self, "latent_dir_registry", None)
        if lat_registry is not None and lat_registry.max_slots > 0 and explicit_slot == 0 and explicit_parent == 0:
            rewritten_lat, resolved_lat = lat_registry.match_and_rewrite(
                list(prompt), explicit_slot_id=explicit_lat_dir
            )
            prompt = rewritten_lat
            if resolved_lat != explicit_lat_dir:
                explicit_lat_dir = resolved_lat
                sampling_params = SamplingParams(
                    temperature=sampling_params.temperature,
                    max_tokens=sampling_params.max_tokens,
                    ignore_eos=sampling_params.ignore_eos,
                    lora_slot_id=explicit_slot,
                    lora_parent_slot_id=explicit_parent,
                    lora_max_pos=int(getattr(sampling_params, "lora_max_pos", 2147483647)),
                    latent_dir_slot_id=resolved_lat,
                )
        if hier_mgr is not None and explicit_slot == 0 and explicit_parent == 0 and explicit_lat_dir == 0:
            route_res = hier_mgr.route_prompt(self.model_runner.model, list(prompt))
            if route_res.get("rank_expanded") and not self.model_runner.enforce_eager:
                self._recapture_cudagraph_on_rank_growth()
            prompt = route_res["rewritten_ids"]
            if route_res["lora_slot_id"] > 0 or route_res["lora_parent_slot_id"] > 0:
                cur_mp = int(getattr(sampling_params, "lora_max_pos", 2147483647))
                routed_mp = int(route_res.get("lora_max_pos", 2147483647)) if cur_mp == 2147483647 else cur_mp
                sampling_params = SamplingParams(
                    temperature=sampling_params.temperature,
                    max_tokens=sampling_params.max_tokens,
                    ignore_eos=sampling_params.ignore_eos,
                    lora_slot_id=int(route_res["lora_slot_id"]),
                    lora_parent_slot_id=int(route_res["lora_parent_slot_id"]),
                    lora_max_pos=routed_mp,
                    latent_dir_slot_id=explicit_lat_dir,
                )
        elif registry is not None and registry.max_slots > 0 and explicit_lat_dir == 0:
            rewritten_prompt, resolved_slot = registry.match_and_rewrite(
                list(prompt), explicit_slot_id=explicit_slot
            )
            prompt = rewritten_prompt
            if resolved_slot != explicit_slot:
                sampling_params = SamplingParams(
                    temperature=sampling_params.temperature,
                    max_tokens=sampling_params.max_tokens,
                    ignore_eos=sampling_params.ignore_eos,
                    lora_slot_id=resolved_slot,
                    lora_parent_slot_id=explicit_parent,
                    lora_max_pos=int(getattr(sampling_params, "lora_max_pos", 2147483647)),
                    latent_dir_slot_id=explicit_lat_dir,
                )
        slot_routers = getattr(self, "_slot_temporal_routers", None)
        active_slot_id = int(getattr(sampling_params, "lora_slot_id", 0))
        cur_max_pos = int(getattr(sampling_params, "lora_max_pos", 2147483647))
        if slot_routers and active_slot_id in slot_routers and cur_max_pos == 2147483647:
            router_obj = slot_routers[active_slot_id]
            emb_w = self.model_runner.model.model.embed_tokens.weight
            pred_pos, _probs = router_obj.predict_max_pos_from_token_ids(prompt, emb_w)
            sampling_params = SamplingParams(
                temperature=sampling_params.temperature,
                max_tokens=sampling_params.max_tokens,
                ignore_eos=sampling_params.ignore_eos,
                lora_slot_id=active_slot_id,
                lora_parent_slot_id=int(getattr(sampling_params, "lora_parent_slot_id", 0)),
                lora_max_pos=int(pred_pos),
                latent_dir_slot_id=int(getattr(sampling_params, "latent_dir_slot_id", 0)),
            )
        seq = Sequence(prompt, sampling_params)
        runtime = getattr(
            self,
            "speculative_runtime",
            None,
        )
        lifecycle = (
            None
            if runtime is None
            else runtime.lifecycle
        )
        registered = False
        if lifecycle is not None:
            lifecycle.register_sequence(
                seq.seq_id,
                tuple(seq.token_ids),
            )
            registered = True
        try:
            _try_qwen35_hybrid_prefix_restore(self, seq)
            self.scheduler.add(
                seq,
                arrival_ns=(
                    self._clock_ns()
                    if arrival_ns is None
                    else arrival_ns
                ),
            )
        except BaseException:
            if registered:
                lifecycle.release_sequence(seq.seq_id)
            raise
        return seq.seq_id

    def _recapture_cudagraph_on_rank_growth(self) -> None:
        if getattr(self, "cpp_fast_engine", None) is not None:
            self.cpp_fast_engine.capture_fused_decode_graphs()
        else:
            self.model_runner.call("recapture_cudagraph_for_lora")

    def _load_lora_slot_across_tp(
        self,
        slot_id: int,
        adapter_tensors: dict,
        *,
        alpha: float,
        rank: int,
        rank_positions=None,
    ) -> dict:
        if self.model_runner.config.tensor_parallel_size == 1:
            return load_hf_lora_into_tinyvllm_slot(
                self.model_runner.model,
                slot_id,
                adapter_tensors,
                alpha=alpha,
                rank=rank,
                rank_positions=rank_positions,
            )
        import os
        import tempfile
        import torch as _torch

        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
        fd, tmp_pt = tempfile.mkstemp(prefix="hayate_tp_lora_", suffix=".pt", dir=shm_dir)
        os.close(fd)
        try:
            cpu_dict = {k: v.detach().cpu() for k, v in adapter_tensors.items()}
            _torch.save(cpu_dict, tmp_pt)
            return self.model_runner.call(
                "load_lora_slot_from_file",
                int(slot_id),
                tmp_pt,
                float(alpha),
                int(rank),
                rank_positions,
            )
        finally:
            try:
                os.unlink(tmp_pt)
            except OSError:
                pass

    def register_promoted_prefix_lora(
        self,
        slot_id: int,
        adapter_tensors: dict,
        *,
        long_prefix_ids=None,
        short_prefix_ids=(),
        alpha: float = 16.0,
        rank: int = 8,
        name: str = "",
        rank_positions=None,
        temporal_router_state: dict | None = None,
    ) -> dict:
        receipt = self._load_lora_slot_across_tp(
            slot_id,
            adapter_tensors,
            alpha=alpha,
            rank=rank,
            rank_positions=rank_positions,
        )
        if receipt.get("rank_expanded") and not self.model_runner.enforce_eager:
            self._recapture_cudagraph_on_rank_growth()
        if not hasattr(self, "_slot_temporal_routers"):
            self._slot_temporal_routers = {}
        if temporal_router_state is not None:
            from tinyvllm.lora.temporal_router import TemporalPositionalSliceRouter

            self._slot_temporal_routers[int(slot_id)] = TemporalPositionalSliceRouter.from_exported_state(
                temporal_router_state, device="cuda"
            )
        else:
            self._slot_temporal_routers.pop(int(slot_id), None)
        if long_prefix_ids is not None:
            self.prefix_lora_registry.register_promoted_prefix(
                slot_id,
                long_prefix_ids,
                short_prefix_ids,
                name=name,
            )
        return receipt

    def register_promoted_template_prefix_lora(
        self,
        slot_id: int,
        adapter_tensors: dict,
        *,
        head_anchor_ids,
        tail_anchor_ids,
        max_var_tokens: int = 64,
        short_prefix_ids=(),
        preserve_var_span: bool = True,
        alpha: float = 16.0,
        rank: int = 8,
        name: str = "",
    ) -> dict:
        receipt = self._load_lora_slot_across_tp(
            slot_id,
            adapter_tensors,
            alpha=alpha,
            rank=rank,
        )
        if receipt.get("rank_expanded") and not self.model_runner.enforce_eager:
            self._recapture_cudagraph_on_rank_growth()
        self.prefix_lora_registry.register_template_prefix(
            slot_id,
            head_anchor_ids,
            tail_anchor_ids,
            max_var_tokens=max_var_tokens,
            short_prefix_ids=short_prefix_ids,
            preserve_var_span=preserve_var_span,
            name=name,
        )
        return receipt

    def clear_promoted_prefix_lora(self, slot_id: int) -> None:
        self.prefix_lora_registry.unregister_slot(slot_id)
        if hasattr(self, "_slot_temporal_routers"):
            self._slot_temporal_routers.pop(int(slot_id), None)
        if self.model_runner.config.tensor_parallel_size == 1:
            clear_tinyvllm_lora_slot(self.model_runner.model, slot_id)
        else:
            self.model_runner.call("clear_lora_slot_on_runner", int(slot_id))

    def classify_context_route(self, prefix_text: str, *, numeric_density_threshold: float = 0.14) -> dict:
        return classify_context_compression_route(
            prefix_text, numeric_density_threshold=numeric_density_threshold
        )

    def register_promoted_latent_index_weights(
        self,
        slot_id: int,
        receipt,
        *,
        long_prefix_ids=None,
        short_prefix_ids=(),
        name: str = "",
    ) -> dict:
        if self.model_runner.config.tensor_parallel_size == 1:
            res = load_receipt_into_paged_latent_slot(self.model_runner.model, int(slot_id), receipt)
        else:
            import os
            import tempfile
            import torch as _torch

            shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
            fd, tmp_pt = tempfile.mkstemp(prefix="hayate_tp_latent_", suffix=".pt", dir=shm_dir)
            os.close(fd)
            try:
                _torch.save(receipt, tmp_pt)
                res = self.model_runner.call("load_latent_slot_from_file", int(slot_id), tmp_pt)
            finally:
                try:
                    os.unlink(tmp_pt)
                except OSError:
                    pass
        if long_prefix_ids is not None:
            self.latent_dir_registry.register_promoted_prefix(
                int(slot_id),
                long_prefix_ids,
                short_prefix_ids,
                name=name,
            )
            if getattr(self, "cpp_fast_engine", None) is not None:
                self.cpp_fast_engine.core.register_latent_prefix(
                    int(slot_id),
                    [int(t) for t in long_prefix_ids],
                    [int(t) for t in short_prefix_ids],
                )
        r_dict = res[0] if isinstance(res, list) else res
        if isinstance(r_dict, dict) and r_dict.get("segments_expanded_graph") and not self.model_runner.enforce_eager:
            self._recapture_cudagraph_on_rank_growth()
        return res

    def register_promoted_windowed_exp_field(
        self,
        slot_id: int,
        receipt,
        *,
        long_prefix_ids=None,
        short_prefix_ids=(),
        name: str = "",
    ) -> dict:
        from tinyvllm.lora.triton_windowed_exp_field import load_windowed_receipt_into_slot

        if self.model_runner.config.tensor_parallel_size == 1:
            res = load_windowed_receipt_into_slot(self.model_runner.model, int(slot_id), receipt)
        else:
            import os
            import tempfile
            import torch as _torch

            shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
            fd, tmp_pt = tempfile.mkstemp(prefix="hayate_tp_win_", suffix=".pt", dir=shm_dir)
            os.close(fd)
            try:
                _torch.save(receipt, tmp_pt)
                res = self.model_runner.call("load_windowed_slot_from_file", int(slot_id), tmp_pt)
            finally:
                try:
                    os.unlink(tmp_pt)
                except OSError:
                    pass
        if long_prefix_ids is not None:
            self.latent_dir_registry.register_promoted_prefix(
                int(slot_id),
                long_prefix_ids,
                short_prefix_ids,
                name=name,
            )
            if getattr(self, "cpp_fast_engine", None) is not None:
                self.cpp_fast_engine.core.register_latent_prefix(
                    int(slot_id),
                    [int(t) for t in long_prefix_ids],
                    [int(t) for t in short_prefix_ids],
                )
        return res

    def clear_promoted_latent_index_weights(self, slot_id: int) -> None:
        self.latent_dir_registry.unregister_slot(int(slot_id))
        bm = getattr(getattr(self, "scheduler", None), "block_manager", None)
        if bm is not None and not self.scheduler.running and not self.scheduler.waiting:
            bm.hash_to_block_id.clear()
            bm.hash_to_block_ids.clear()
        if getattr(self, "cpp_fast_engine", None) is not None:
            self.cpp_fast_engine.core.unregister_latent_slot(int(slot_id))
            self.cpp_fast_engine.core.clear_prefix_block_hashes()
        if self.model_runner.config.tensor_parallel_size == 1:
            clear_paged_latent_slot(self.model_runner.model, int(slot_id))
        else:
            self.model_runner.call("clear_latent_slot_on_runner", int(slot_id))

    def pack_latent_receipt_to_pinned_l2(self, receipt, *, head_groups: int = 1, pin_memory: bool = True):
        return pack_receipt_to_pinned_l2_entry(receipt, head_groups=head_groups, pin_memory=pin_memory)

    def swap_in_latent_l2_lookahead(
        self,
        slot_id: int,
        l2_entry,
        *,
        long_prefix_ids=None,
        short_prefix_ids=(),
        name: str = "",
        async_lookahead: bool = True,
    ) -> dict:
        res = swap_in_latent_slot_lookahead_pipelined(
            self.model_runner.model, int(slot_id), l2_entry, async_lookahead=async_lookahead
        )
        if long_prefix_ids is not None:
            self.latent_dir_registry.register_promoted_prefix(
                int(slot_id), long_prefix_ids, short_prefix_ids, name=name
            )
            if getattr(self, "cpp_fast_engine", None) is not None:
                self.cpp_fast_engine.core.register_latent_prefix(
                    int(slot_id),
                    [int(t) for t in long_prefix_ids],
                    [int(t) for t in short_prefix_ids],
                )
        return res

    def enable_l1_eviction_latent_archiver(
        self,
        *,
        max_l2_entries: int = 64,
        max_l2_bytes: int = 0,
        l3_cache_dir: str | None = None,
        min_archive_tokens: int = 1024,
        keep_tail_tokens: int = 32,
        rank_k: int = 384,
        rank_v: int = 384,
        sink_tokens: int = 4,
        segment_tokens: int = 8192,
        pin_memory: bool = True,
        async_background: bool = False,
        high_watermark_ratio: float = 0.70,
        adaptive_svd_gate: bool = False,
        enable_kl_circuit_breaker: bool = False,
        max_probe_attn_kl_nats: float = 0.25,
        min_reuse_hits: int = 1,
    ):
        from tinyvllm.lora.l1_eviction_archiver import L1EvictionLatentArchiver

        max_slots = int(getattr(self.model_runner.config, "latent_dir_max_slots", 0))
        if max_slots <= 0:
            raise ValueError("enable_l1_eviction_latent_archiver requires latent_dir_max_slots > 0")
        grp_sz = int(getattr(self.model_runner.config, "latent_dir_layer_group_size", 4))
        archiver = L1EvictionLatentArchiver(
            max_l0_slots=max_slots,
            max_l2_entries=max_l2_entries,
            max_l2_bytes=max_l2_bytes,
            l3_cache_dir=l3_cache_dir,
            min_archive_tokens=min_archive_tokens,
            keep_tail_tokens=keep_tail_tokens,
            layer_group_size=grp_sz,
            rank_k=rank_k,
            rank_v=rank_v,
            sink_tokens=sink_tokens,
            segment_tokens=segment_tokens,
            pin_memory=pin_memory,
            async_background=async_background,
            high_watermark_ratio=high_watermark_ratio,
            adaptive_svd_gate=adaptive_svd_gate,
            enable_kl_circuit_breaker=enable_kl_circuit_breaker,
            max_probe_attn_kl_nats=max_probe_attn_kl_nats,
            min_reuse_hits=min_reuse_hits,
        )
        self.l1_eviction_archiver = archiver
        self.model_runner._tp_local_archiver = archiver
        if self.model_runner.world_size > 1:
            self.model_runner.call(
                "init_tp_local_l1_archiver",
                int(max_slots),
                int(max_l2_entries),
                int(min_archive_tokens),
                int(keep_tail_tokens),
                int(grp_sz),
                int(rank_k),
                int(rank_v),
                int(sink_tokens),
                int(segment_tokens),
                bool(pin_memory),
                bool(async_background),
                float(high_watermark_ratio),
            )
        if int(segment_tokens) > 0:
            est_segs = min(
                8,
                max(1, (int(self.model_runner.config.max_model_len) + int(segment_tokens) - 1) // int(segment_tokens)),
            )
            dir_pools = getattr(self.model_runner.model, "_paged_latent_dir_pools", [])
            if dir_pools and est_segs > dir_pools[0]._graph_captured_c_max:
                if self.model_runner.world_size > 1:
                    self.model_runner.call("tp_set_latent_graph_c_max", int(est_segs))
                else:
                    for dp in dir_pools:
                        dp._graph_captured_c_max = est_segs
                        dp._graph_decode_scratch_cache.clear()
                if not self.model_runner.enforce_eager:
                    self._recapture_cudagraph_on_rank_growth()
            # Pre-compile Triton prefill kernel at startup so Wave-1 wakeup has 0s JIT latency!
            if dir_pools and dir_pools[0].pool_device.type == "cuda":
                try:
                    import torch as _t

                    wp0 = self.model_runner.model.model.layers[0].self_attn.attn.latent_weight_pool
                    wp0.has_any_active_slot = True
                    q_w = _t.zeros((32, wp0.num_q_heads, wp0.head_dim), dtype=wp0.dtype, device=dir_pools[0].pool_device)
                    o_w = _t.zeros_like(q_w)
                    l_w = _t.zeros((wp0.num_q_heads, 32), dtype=_t.float32, device=dir_pools[0].pool_device)
                    cu_w = _t.tensor([0, 32], dtype=_t.int32, device=dir_pools[0].pool_device)
                    for b_m in (16, 64):
                        q_n = 2 if b_m == 16 else 8
                        _ = wp0.merge_prefill_varlen(
                            q_w[:q_n],
                            o_w[:q_n],
                            l_w[:, :q_n],
                            _t.tensor([0, q_n], dtype=_t.int32, device=dir_pools[0].pool_device),
                            (1,),
                            1.0 / (wp0.head_dim ** 0.5),
                        )
                    wp0.has_any_active_slot = len(wp0._active_slots) > 0
                    _t.cuda.synchronize(dir_pools[0].pool_device)
                except Exception:
                    pass
        if getattr(self, "cpp_fast_engine", None) is not None:
            self.cpp_fast_engine.core.set_auto_archive_policy(
                True,
                int(min_archive_tokens),
                int(keep_tail_tokens),
            )
        return archiver

    def enable_l1_eviction_windowed_exp_field_archiver(
        self,
        *,
        max_l2_entries: int | None = None,
        min_archive_tokens: int = 4096,
        keep_tail_tokens: int = 48,
        sink_tokens: int = 4,
        window_size: int = 2000,
        neurons_per_window_head: int = 384,
        polish_steps: int = 8,
        use_omp: bool = True,
        adaptive_head_ratios: bool = True,
        use_true_q_echo: bool = True,
        enable_kl_circuit_breaker: bool = False,
        max_probe_kl_bits: float = 0.90,
        l3_cache_dir: str | None = None,
        async_background: bool = False,
        min_reuse_hits: int = 1,
        high_watermark_ratio: float = 0.65,
    ):
        from tinyvllm.lora.triton_windowed_exp_field import WindowedExpFieldL1EvictionArchiver

        max_slots = int(getattr(self.model_runner.config, "latent_dir_max_slots", 0))
        if max_slots <= 0 or not bool(getattr(self.model_runner.config, "windowed_exp_field_mode", False)):
            raise ValueError(
                "enable_l1_eviction_windowed_exp_field_archiver requires latent_dir_max_slots > 0 and windowed_exp_field_mode=True"
            )
        l2_cap = int(max_l2_entries) if max_l2_entries is not None else max_slots
        archiver = WindowedExpFieldL1EvictionArchiver(
            max_l0_slots=max_slots,
            max_l2_entries=l2_cap,
            min_archive_tokens=min_archive_tokens,
            keep_tail_tokens=keep_tail_tokens,
            sink_tokens=sink_tokens,
            window_size=window_size,
            neurons_per_window_head=neurons_per_window_head,
            polish_steps=polish_steps,
            use_omp=use_omp,
            adaptive_head_ratios=adaptive_head_ratios,
            use_true_q_echo=use_true_q_echo,
            enable_kl_circuit_breaker=enable_kl_circuit_breaker,
            max_probe_kl_bits=max_probe_kl_bits,
            l3_cache_dir=l3_cache_dir,
            async_background=async_background,
            min_reuse_hits=min_reuse_hits,
            high_watermark_ratio=high_watermark_ratio,
        )
        self.l1_eviction_archiver = archiver
        self.model_runner._tp_local_archiver = archiver
        if self.model_runner.world_size > 1:
            self.model_runner.call(
                "init_tp_local_windowed_l1_archiver",
                int(max_slots),
                int(l2_cap),
                int(min_archive_tokens),
                int(keep_tail_tokens),
                int(sink_tokens),
                int(window_size),
                int(neurons_per_window_head),
                int(polish_steps),
                bool(use_omp),
                bool(adaptive_head_ratios),
                bool(async_background),
                int(min_reuse_hits),
                float(high_watermark_ratio),
            )
        if getattr(self, "cpp_fast_engine", None) is not None:
            self.cpp_fast_engine.core.set_auto_archive_policy(
                True,
                int(min_archive_tokens),
                int(keep_tail_tokens),
                int(min_reuse_hits),
            )
        return archiver

    def enable_auto_tiered_hybrid_archiver(
        self,
        *,
        max_l2_entries: int = 256,
        min_archive_tokens: int = 4096,
        keep_tail_tokens: int = 48,
        promote_pure_weight_hits: int = 8,
        l3_cache_dir: str | None = None,
        async_background: bool = False,
        min_reuse_hits: int = 2,
        high_watermark_ratio: float = 0.70,
    ):
        from tinyvllm.lora.triton_windowed_exp_field import AutoTieredHybridArchiver

        cfg = self.model_runner.config
        thin_slots = int(getattr(cfg, "latent_dir_max_slots", 0))
        pure_slots = int(getattr(cfg, "windowed_pure_weight_slots", 4))
        if thin_slots <= 0 or not bool(getattr(cfg, "auto_tiered_hybrid_mode", False)):
            raise ValueError(
                "enable_auto_tiered_hybrid_archiver requires latent_dir_max_slots > 0 and auto_tiered_hybrid_mode=True"
            )
        archiver = AutoTieredHybridArchiver(
            thin_max_l0_slots=thin_slots,
            pure_max_l0_slots=pure_slots,
            max_l2_entries=max_l2_entries,
            min_archive_tokens=min_archive_tokens,
            keep_tail_tokens=keep_tail_tokens,
            promote_pure_weight_hits=promote_pure_weight_hits,
            thin_rank=int(getattr(cfg, "latent_dir_max_rank", 384)),
            thin_layer_group_size=int(getattr(cfg, "latent_dir_layer_group_size", 3)),
            l3_cache_dir=l3_cache_dir,
            async_background=async_background,
            min_reuse_hits=min_reuse_hits,
            high_watermark_ratio=high_watermark_ratio,
        )
        self.l1_eviction_archiver = archiver
        self.model_runner._tp_local_archiver = archiver
        if getattr(self, "cpp_fast_engine", None) is not None:
            self.cpp_fast_engine.core.set_auto_archive_policy(
                True,
                int(min_archive_tokens),
                int(keep_tail_tokens),
                int(min_reuse_hits),
            )
        return archiver

    def enable_hierarchical_parametric_cache(
        self,
        *,
        max_l2_entries: int = 16,
        l3_cache_dir: str | None = None,
        pin_host_memory: bool = True,
    ):
        from tinyvllm.lora import HierarchicalParametricCacheManager

        max_slots = int(getattr(self.model_runner.config, "prefix_lora_max_slots", 0))
        if max_slots <= 0:
            raise ValueError("prefix_lora_max_slots must be > 0 to enable hierarchical parametric cache")
        self.hierarchical_parametric_cache = HierarchicalParametricCacheManager(
            max_gpu_slots=max_slots,
            max_l2_entries=max_l2_entries,
            l3_cache_dir=l3_cache_dir,
            pin_host_memory=pin_host_memory,
        )
        return self.hierarchical_parametric_cache

    def flush_pending_hybrid_state_releases(self, *, timeout_s):
        drain_releases = getattr(
            self.scheduler,
            "drain_hybrid_state_release_events",
            None,
        )
        released_leases = (
            drain_releases()
            if drain_releases is not None
            else ()
        )
        if not released_leases:
            return ()
        try:
            self.call_model_runner_acknowledged(
                "release_hybrid_state",
                released_leases,
                timeout_s=timeout_s,
            )
        except BaseException:
            restore_releases = getattr(
                self.scheduler,
                "restore_hybrid_state_release_events",
                None,
            )
            if restore_releases is not None:
                restore_releases(released_leases)
            raise
        return released_leases

    def clear_reusable_prefix_cache(self):
        return self.scheduler.block_manager.clear_reusable_cache()

    def _drain_exact_burst_split_phase_suffix(
        self,
        pending,
        *,
        completion_only: bool,
    ):
        if not isinstance(completion_only, bool):
            raise ValueError("completion_only must be a bool")
        if pending is not self._exact_burst_split_phase_transaction:
            raise ValueError(
                "split-phase suffix transaction is not active"
            )
        transaction = pending["transaction"]
        lease = pending["lease"]
        sequence = pending["sequence"]
        correctness_trace = pending["correctness_trace"]
        result = transaction.result
        scheduler_schedule_calls = 0
        started_ns = self._clock_ns()
        try:
            suffix_tokens = result.suffix.wait_tokens()
            transaction.mark_suffix_ready()
            ready_ns = self._clock_ns()
            record_wait = getattr(
                self.scheduler,
                "record_exact_greedy_decode_burst_split_phase_wait",
                None,
            )
            if record_wait is not None:
                record_wait("suffix")
            prepared = (
                self.scheduler
                .prepare_exact_greedy_decode_burst_phase_commit(
                    (sequence,),
                    lease,
                    result,
                    phase="suffix",
                    tokens=suffix_tokens,
                    correctness_trace=correctness_trace,
                    host_visible_gap_ns=max(
                        0,
                        ready_ns - pending["prefix_published_ns"],
                    ),
                    decision_now_ns=started_ns,
                    step_end_ns=ready_ns,
                )
            )
            self.scheduler.commit_prepared_postprocess(prepared)
            transaction.mark_suffix_committed()
            self.model_runner.call(
                "release_exact_greedy_decode_burst_split_phase",
                result.suffix.mailbox_generation,
                correctness_trace,
            )
            record_drain = getattr(
                self.scheduler,
                "record_exact_greedy_decode_burst_split_phase_drain",
                None,
            )
            if record_drain is not None:
                record_drain()
            self._exact_burst_split_phase_transaction = None
        except BaseException as error:
            if transaction.state in (
                "prefix_committed",
                "suffix_ready",
            ):
                transaction.mark_post_prefix_failed(
                    "suffix_failure:" + type(error).__name__
                )
            try:
                self.model_runner.call(
                    "abort_exact_greedy_decode_burst_split_phase",
                    result.suffix.mailbox_generation,
                    correctness_trace,
                )
            except BaseException:
                pass
            invalidator = getattr(
                self.model_runner,
                "invalidate_exact_greedy_decode_burst_continuation",
                None,
            )
            if invalidator is not None:
                invalidator(
                    "split_suffix_failure:"
                    + type(error).__name__
                )
            stats = getattr(
                self.model_runner,
                "exact_greedy_decode_burst_stats",
                None,
            )
            quarantine = getattr(stats, "quarantine", None)
            if quarantine is not None:
                quarantine(
                    "split_suffix_failure:"
                    + type(error).__name__
                )
            record_failure = getattr(
                self.scheduler,
                "record_exact_greedy_decode_burst_split_phase_failure",
                None,
            )
            if record_failure is not None:
                record_failure(
                    "suffix_failure:" + type(error).__name__
                )
            try:
                pending_leases = (
                    self.scheduler
                    .exact_greedy_decode_burst_summary()
                    .get("pending_leases", 0)
                )
                if pending_leases:
                    self.scheduler.fail_exact_greedy_decode_burst(
                        lease,
                        terminal=True,
                    )
            except BaseException:
                pass
            finally:
                self._exact_burst_split_phase_transaction = None
            raise
        outputs = (
            [(sequence.seq_id, sequence.completion_token_ids)]
            if sequence.is_finished
            else []
        )
        scheduler_summary = (
            self.scheduler.exact_greedy_decode_burst_summary()
        )
        model_runner_summary = (
            self.model_runner.exact_greedy_decode_burst_summary()
        )
        self.last_scheduled_seqs = [sequence]
        self.last_batch_kind = None
        self.last_step_observation = {
            "policy_branch": "exact_burst_split_suffix_drain",
            "batch_kind": None,
            "is_prefill": False,
            "do_sample": True,
            "scheduled": [],
            "queue_before": pending["queue_after_prefix"],
            "queue_after": self.scheduler.observation_snapshot(),
            "new_completion_tokens_by_seq": {
                sequence.seq_id: list(suffix_tokens)
            },
            "finished_seq_ids": (
                [sequence.seq_id] if sequence.is_finished else []
            ),
            "split_phase_attempted": True,
            "split_phase_accepted": True,
            "parent_lease_identity_sha256": (
                lease.identity_sha256
            ),
            "prefix_ticket_identity_sha256": (
                result.prefix.ticket.identity_sha256
            ),
            "suffix_ticket_identity_sha256": (
                result.suffix.ticket.identity_sha256
            ),
            "phase_published": "suffix",
            "phase_token_count": len(suffix_tokens),
            "replay_count": result.replay_count,
            "prefix_d2h_calls": 1,
            "suffix_d2h_calls": 1,
            "prefix_d2h_bytes": result.prefix.byte_count,
            "suffix_d2h_bytes": result.suffix.byte_count,
            "prefix_wait_ns": pending["prefix_wait_ns"],
            "suffix_wait_ns": max(0, ready_ns - started_ns),
            "host_visible_gap_ns": max(
                0,
                ready_ns - pending["prefix_published_ns"],
            ),
            "pending_suffix": False,
            "scheduler_schedule_calls": scheduler_schedule_calls,
            "fallback_reason": None,
            "quarantine_reason": model_runner_summary.get(
                "quarantine_reason"
            ),
            "exact_greedy_decode_burst_pending_lease_count": int(
                scheduler_summary.get("pending_leases", 0)
            ),
            "memory": self.model_runner.memory_snapshot(),
        }
        return outputs, -len(suffix_tokens)

    def _drain_phase_stitch_suffix(
        self,
        pending,
        *,
        completion_only: bool,
    ):
        if not isinstance(completion_only, bool):
            raise ValueError("completion_only must be a bool")
        if not completion_only:
            raise ValueError(
                "phase stitch suffix requires completion-only authority"
            )
        if pending is not self._phase_stitch_transaction:
            raise ValueError(
                "phase stitch suffix transaction is not active"
            )
        lease = pending["lease"]
        sequence = pending["sequence"]
        result = pending["result"]
        started_ns = self._clock_ns()
        try:
            suffix_tokens = result.suffix.wait_tokens()
            ready_ns = self._clock_ns()
            prepared = (
                self.scheduler.prepare_phase_stitch_suffix_commit(
                    (sequence,),
                    lease,
                    result.suffix,
                    decision_now_ns=started_ns,
                    step_end_ns=ready_ns,
                )
            )
            self.model_runner.call(
                "release_phase_stitch_mailbox",
                result.mailbox_generation,
            )
            self.scheduler.commit_prepared_postprocess(prepared)
            self._phase_stitch_transaction = None
        except BaseException as error:
            try:
                self.model_runner.call(
                    "fail_phase_stitch_execution",
                    result.mailbox_generation,
                    lease.source_identity_sha256,
                    "suffix_failure:" + type(error).__name__,
                )
            except BaseException:
                pass
            try:
                summary = self.scheduler.phase_stitch_summary()
                if summary.get(
                    "pending_parent_identity_sha256"
                ) == lease.identity_sha256:
                    self.scheduler.fail_phase_stitch(
                        lease,
                        "suffix_failure:"
                        + type(error).__name__,
                    )
            except BaseException:
                pass
            finally:
                self._phase_stitch_transaction = None
            raise
        outputs = (
            [(sequence.seq_id, sequence.completion_token_ids)]
            if sequence.is_finished
            else []
        )
        scheduler_summary = self.scheduler.phase_stitch_summary()
        model_runner_summary = self.model_runner.phase_stitch_summary()
        self.last_scheduled_seqs = [sequence]
        self.last_batch_kind = None
        self.last_step_observation = {
            "policy_branch": "phase_stitch_suffix_drain",
            "batch_kind": None,
            "is_prefill": False,
            "do_sample": True,
            "scheduled": [],
            "queue_before": pending["queue_after_prefix"],
            "queue_after": self.scheduler.observation_snapshot(),
            "new_completion_tokens_by_seq": {
                sequence.seq_id: list(suffix_tokens)
            },
            "finished_seq_ids": (
                [sequence.seq_id] if sequence.is_finished else []
            ),
            "phase_stitch_attempted": True,
            "phase_stitch_accepted": True,
            "phase_stitch_parent_identity_sha256": (
                lease.identity_sha256
            ),
            "phase_stitch_source_identity_sha256": (
                lease.source_identity_sha256
            ),
            "phase_stitch_prefill_replay_count": (
                result.prefill_forward_count
            ),
            "phase_stitch_decode_replay_count": (
                result.decode_replay_count
            ),
            "phase_stitch_target_model_forward_count": (
                result.target_model_forward_count
            ),
            "phase_stitch_scheduler_summary": scheduler_summary,
            "phase_stitch_model_runner_summary": (
                model_runner_summary
            ),
            "parent_lease_identity_sha256": (
                lease.identity_sha256
            ),
            "source_identity_sha256": (
                lease.source_identity_sha256
            ),
            "phase_published": "suffix",
            "phase_token_count": len(suffix_tokens),
            "prefill_replay_count": result.prefill_forward_count,
            "decode_replay_count": (
                result.decode_replay_count
            ),
            "target_model_forward_count": (
                result.target_model_forward_count
            ),
            "prefix_d2h_calls": 0,
            "suffix_d2h_calls": 0,
            "prefix_d2h_bytes": 0,
            "suffix_d2h_bytes": 0,
            "prefix_wait_ns": pending["prefix_wait_ns"],
            "suffix_wait_ns": max(0, ready_ns - started_ns),
            "host_visible_gap_ns": max(
                0,
                ready_ns - pending["prefix_published_ns"],
            ),
            "pending_suffix": False,
            "scheduler_schedule_calls": 0,
            "fallback_reason": None,
            "scheduler_phase_stitch": scheduler_summary,
            "model_runner_phase_stitch": model_runner_summary,
            "memory": self.model_runner.memory_snapshot(),
        }
        return outputs, -len(suffix_tokens)

    def _execute_slo_cohort_burst(
        self,
        seqs: tuple[Sequence, ...],
        *,
        decision_now_ns: int,
        completion_only: bool,
        is_prefill: bool,
        do_sample: bool,
        batch_kind: str | None,
        exact_burst_gate_width: int | None,
        exact_burst_correctness_trace: bool,
    ) -> tuple[bool, int | None, int]:
        self._last_slo_cohort_execution_telemetry = None
        self._last_slo_cohort_telemetry_error = None
        config = getattr(self.model_runner, "config", None)
        enabled = bool(
            getattr(
                config,
                "exact_greedy_cohort_burst",
                False,
            )
        )
        eligible = (
            enabled
            and completion_only
            and exact_burst_gate_width is None
            and bool(seqs)
            and not is_prefill
            and bool(do_sample)
            and batch_kind is None
        )
        if not eligible:
            return False, None, 0
        block_table_width = max(
            len(seq.block_table) for seq in seqs
        )
        capability = (
            self.model_runner
            .exact_greedy_cohort_burst_capability(
                batch_size=len(seqs),
                block_table_width=block_table_width,
                correctness_trace=(
                    exact_burst_correctness_trace
                ),
            )
        )
        mixed_mode_unsupported = (
            capability.get("fallback_reason")
            == "mixed_mode_unsupported"
        )
        decision = self.scheduler.select_slo_cohort_burst(
            tuple(seqs),
            decision_now_ns=decision_now_ns,
            graph_capability=capability,
            all_greedy=all(
                float(seq.temperature) == 0.0 for seq in seqs
            ),
            mixed_mode_unsupported=mixed_mode_unsupported,
        )
        if decision.selected_width == 1:
            return False, None, 0
        lease = self.scheduler.prepare_exact_greedy_cohort_burst(
            tuple(seqs),
            decision,
            schedule_generation=(
                self.scheduler.schedule_generation
            ),
            decision_now_ns=decision_now_ns,
            graph_capability=capability,
        )
        if lease is None:
            return False, None, 0
        result = None
        step_end_ns = None
        prepared = None
        try:
            result = self.model_runner.call(
                "run_exact_greedy_cohort_burst",
                lease,
                tuple(seqs),
                exact_burst_correctness_trace,
            )
            if isinstance(
                result,
                ExactGreedyCohortBurstFallback,
            ):
                fallback_end_ns = self._clock_ns()
                self.scheduler.cancel_exact_greedy_cohort_burst(
                    lease,
                    result.fallback_reason,
                )
                if isinstance(lease, ExactGreedyCohortBurstLease):
                    try:
                        self._last_slo_cohort_execution_telemetry = (
                            build_terminal_exact_greedy_cohort_burst_execution_telemetry(
                                lease=lease,
                                completed_replay_count=0,
                                actual_duration_ns=(
                                    fallback_end_ns
                                    - decision_now_ns
                                ),
                                host_visible_publication_gap_ns=0,
                                fallback_reason=(
                                    result.fallback_reason
                                ),
                                failure_reason=None,
                                rollback_reason=None,
                                quarantine_reason=None,
                                pending_lease_count=0,
                                pending_transaction_count=0,
                            )
                        )
                    except BaseException as telemetry_error:
                        self._last_slo_cohort_telemetry_error = (
                            f"{type(telemetry_error).__name__}: "
                            f"{telemetry_error}"
                        )
                return False, None, 0
            step_end_ns = self._clock_ns()
            prepared = (
                self.scheduler
                .prepare_exact_greedy_cohort_burst_commit(
                    tuple(seqs),
                    lease,
                    result,
                    correctness_trace=(
                        exact_burst_correctness_trace
                    ),
                    decision_now_ns=decision_now_ns,
                    step_end_ns=step_end_ns,
                )
            )
            self.scheduler.commit_prepared_postprocess(prepared)
        except BaseException as error:
            failure_reason = (
                getattr(error, "reason", None)
                or "engine_failure:" + type(error).__name__
            )
            quarantine = getattr(
                self.model_runner,
                "quarantine_exact_greedy_cohort_burst_graph",
                None,
            )
            quarantine_succeeded = False
            if callable(quarantine):
                try:
                    quarantine(
                        lease.graph_identity_sha256,
                        failure_reason,
                    )
                    quarantine_succeeded = True
                except BaseException:
                    pass
            raw_completed_replays = getattr(
                error,
                "completed_replays",
                None,
            )
            if raw_completed_replays is None:
                raw_completed_replays = getattr(
                    result,
                    "replay_count",
                    1,
                )
            try:
                completed_replays = int(raw_completed_replays)
            except (TypeError, ValueError, OverflowError):
                completed_replays = 1
            completed_replays = min(
                lease.authorized_width,
                max(1, completed_replays),
            )
            try:
                self.scheduler.fail_exact_greedy_cohort_burst(
                    lease,
                    terminal=True,
                    reason=(
                        failure_reason
                    ),
                    completed_replays=completed_replays,
                )
            except BaseException:
                pass
            try:
                failure_end_ns = self._clock_ns()
            except BaseException:
                failure_end_ns = (
                    step_end_ns
                    if step_end_ns is not None
                    else decision_now_ns
                )
            rollback_reason = None
            if getattr(prepared, "state", None) == "rolled_back":
                rollback_reason = failure_reason
            if isinstance(lease, ExactGreedyCohortBurstLease):
                try:
                    self._last_slo_cohort_execution_telemetry = (
                        build_terminal_exact_greedy_cohort_burst_execution_telemetry(
                            lease=lease,
                            completed_replay_count=completed_replays,
                            actual_duration_ns=(
                                failure_end_ns - decision_now_ns
                            ),
                            host_visible_publication_gap_ns=0,
                            fallback_reason=None,
                            failure_reason=failure_reason,
                            rollback_reason=rollback_reason,
                            quarantine_reason=(
                                failure_reason
                                if quarantine_succeeded
                                else None
                            ),
                            pending_lease_count=int(
                                getattr(
                                    self.scheduler,
                                    (
                                        "_exact_greedy_cohort_burst_"
                                        "pending_lease"
                                    ),
                                    None,
                                )
                                is not None
                            ),
                            pending_transaction_count=int(
                                getattr(
                                    self.scheduler,
                                    (
                                        "_exact_greedy_cohort_burst_"
                                        "pending_transaction"
                                    ),
                                    None,
                                )
                                is not None
                            ),
                        )
                    )
                except BaseException as telemetry_error:
                    self._last_slo_cohort_telemetry_error = (
                        f"{type(telemetry_error).__name__}: "
                        f"{telemetry_error}"
                    )
            raise
        if isinstance(result, ExactGreedyCohortBurstResult):
            pending_lease = getattr(
                self.scheduler,
                "_exact_greedy_cohort_burst_pending_lease",
                None,
            )
            pending_transaction = getattr(
                self.scheduler,
                "_exact_greedy_cohort_burst_pending_transaction",
                None,
            )
            try:
                self._last_slo_cohort_execution_telemetry = (
                    build_exact_greedy_cohort_burst_execution_telemetry(
                        lease=lease,
                        result=result,
                        publication=(
                            prepared.exact_cohort_burst_publication
                        ),
                        actual_duration_ns=(
                            step_end_ns - decision_now_ns
                        ),
                        host_visible_publication_gap_ns=(
                            step_end_ns - decision_now_ns
                        ),
                        token_d2h_bytes=(
                            len(result.rows)
                            * result.replay_count
                            * 8
                        ),
                        quarantine_reason=capability.get(
                            "quarantine_reason"
                        ),
                        fallback_reason=None,
                        failure_reason=None,
                        rollback_reason=None,
                        pending_lease_count=int(
                            pending_lease is not None
                        ),
                        pending_transaction_count=int(
                            pending_transaction is not None
                        ),
                    )
                )
            except BaseException as telemetry_error:
                self._last_slo_cohort_telemetry_error = (
                    f"{type(telemetry_error).__name__}: "
                    f"{telemetry_error}"
                )
        committed_token_count = sum(
            len(row.output_tokens) for row in prepared.rows
        )
        return True, step_end_ns, committed_token_count

    def _snapshot_slo_cohort_telemetry(self) -> dict[str, object]:
        empty = {
            "decision": None,
            "requests": [],
        }
        snapshotter = getattr(
            self.scheduler,
            "slo_cohort_telemetry_snapshot",
            None,
        )
        if not callable(snapshotter):
            return empty
        try:
            snapshot = snapshotter()
            for request_row in snapshot["requests"]:
                if (
                    request_row["terminal_reason"] is not None
                    and request_row["output_token_ids"]
                ):
                    output_text = self.tokenizer.decode(
                        request_row["output_token_ids"]
                    )
                    request_row["output_text_sha256"] = (
                        hashlib.sha256(
                            output_text.encode("utf-8")
                        ).hexdigest()
                    )
            snapshotter(drain_completed=True)
            return snapshot
        except BaseException as telemetry_error:
            self._last_slo_cohort_telemetry_error = (
                f"{type(telemetry_error).__name__}: "
                f"{telemetry_error}"
            )
            return empty

    def step(
        self,
        *,
        completion_only: bool = False,
        exact_burst_gate_width: int | None = None,
        exact_burst_correctness_trace: bool = False,
    ):     #decode阶段：每次step生成新的token加到seq后面
        if not isinstance(completion_only, bool):
            raise ValueError("completion_only must be a bool")
        if exact_burst_gate_width is not None and (
            isinstance(exact_burst_gate_width, bool)
            or not isinstance(exact_burst_gate_width, int)
            or exact_burst_gate_width != 1
        ):
            raise ValueError(
                "exact_burst_gate_width must be one or None"
            )
        if not isinstance(
            exact_burst_correctness_trace,
            bool,
        ):
            raise ValueError(
                "exact_burst_correctness_trace must be a bool"
            )
        if (
            exact_burst_gate_width is not None
            or exact_burst_correctness_trace
        ) and not completion_only:
            raise ValueError(
                "exact burst gate controls require completion-only "
                "authority"
            )
        step_timeline = getattr(
            self,
            "engine_step_timeline",
            None,
        )
        step_trace = None
        if (
            step_timeline is not None
            and step_timeline.enabled
        ):
            step_trace = step_timeline.begin_step(
                repeat_index=self._command_timeline_repeat_index,
                request_set_sha256=(
                    self._command_timeline_request_set_sha256
                ),
                batch_kind="unknown",
                speculative_selected_sequence_ids_sha256=None,
            )

        if (
            step_timeline is None
            or not step_timeline.enabled
        ):
            disabled_step_phase = (
                __import__("contextlib").nullcontext()
            )

            def step_phase(name):
                return disabled_step_phase
        else:
            step_phase = step_timeline.phase

        step_error = None
        try:
            pending_phase_stitch = getattr(
                self,
                "_phase_stitch_transaction",
                None,
            )
            if pending_phase_stitch is not None:
                with step_phase("phase_stitch_suffix_drain"):
                    return self._drain_phase_stitch_suffix(
                        pending_phase_stitch,
                        completion_only=completion_only,
                    )
            pending_split = getattr(
                self,
                "_exact_burst_split_phase_transaction",
                None,
            )
            if pending_split is not None:
                with step_phase("exact_burst_split_suffix_drain"):
                    return self._drain_exact_burst_split_phase_suffix(
                        pending_split,
                        completion_only=completion_only,
                    )
            phase_stitch_profile = getattr(
                self,
                "phase_stitch_profile",
                None,
            )
            phase_stitch_pending_sequence_id = None
            if (
                phase_stitch_profile is not None
                and phase_stitch_profile.enabled
            ):
                active_rows = (
                    phase_stitch_profile.snapshot()["active"]
                )
                awaiting_schedule = [
                    row
                    for row in active_rows
                    if row["events"]
                    == list(PHASE_STITCH_EVENTS[:3])
                ]
                if len(awaiting_schedule) == 1:
                    phase_stitch_pending_sequence_id = (
                        awaiting_schedule[0]["sequence_id"]
                    )
                    phase_stitch_profile.mark(
                        phase_stitch_pending_sequence_id,
                        "next_schedule_started",
                    )
            queue_before = self.scheduler.observation_snapshot()
            decision_now_ns = self._clock_ns()
            with step_phase("scheduler_schedule"):
                scheduled = self.scheduler.schedule(decision_now_ns)
            with step_phase("partition_and_step_setup"):
                if len(scheduled) == 4:
                    seqs, is_prefill, do_sample, batch_kind = scheduled
                else:
                    seqs, is_prefill, do_sample = scheduled
                    batch_kind = None
                if is_prefill:
                    record_prefill_start = getattr(
                        self.scheduler,
                        "record_slo_prefill_start",
                        None,
                    )
                    if callable(record_prefill_start):
                        for seq in seqs:
                            try:
                                record_prefill_start(
                                    seq.seq_id,
                                    decision_now_ns,
                                )
                            except KeyError:
                                pass
                if phase_stitch_pending_sequence_id is not None:
                    if (
                        len(seqs) == 1
                        and seqs[0].seq_id
                        == phase_stitch_pending_sequence_id
                        and not is_prefill
                    ):
                        phase_stitch_profile.mark(
                            phase_stitch_pending_sequence_id,
                            "next_schedule_finished",
                        )
                    else:
                        phase_stitch_profile.finish_ineligible(
                            phase_stitch_pending_sequence_id,
                            reason="next_schedule_identity_mismatch",
                            output_token_ids=(),
                        )
                        phase_stitch_pending_sequence_id = None
                partition = build_engine_speculative_partition(
                    self.scheduler.last_speculative_selection,
                    tuple(seqs),
                    expected_schedule_generation=(
                        self.scheduler.schedule_generation
                    ),
                )
                if step_trace is not None:
                    step_trace = (
                        step_timeline.bind_step_identity(
                            step_trace,
                            batch_kind=(
                                batch_kind
                                or (
                                    "prefill"
                                    if is_prefill
                                    else "decode"
                                )
                            ),
                            speculative_selected_sequence_ids_sha256=(
                                _sequence_ids_sha256(
                                    partition.selected_sequence_ids
                                )
                            ),
                        )
                    )
            identity_builder = getattr(
                self,
                "_kv_offload_identity_rows",
                None,
            )

            def kv_block_identity_rows_for(rows):
                if identity_builder is None:
                    return ()
                return identity_builder(tuple(rows))

            runtime = getattr(self, "speculative_runtime", None)
            if partition.selected_sequences and runtime is None:
                raise RuntimeError(
                    "speculative rows selected before engine runtime "
                    "installation"
                )
            if (
                partition.selected_sequences
                and self.speculative_runtime_poisoned
            ):
                raise RuntimeError(
                    "speculative runtime is poisoned: "
                    f"{self.speculative_runtime_poison_reason}"
                )
            self.last_batch_kind = batch_kind
            self.last_scheduled_seqs = seqs
            completion_lengths_before = {
                seq.seq_id: len(seq.completion_token_ids)
                for seq in seqs
            }
            phase_stitch_prefill_sequence_id = None
            if (
                phase_stitch_profile is not None
                and phase_stitch_profile.enabled
                and len(seqs) == 1
                and bool(is_prefill)
                and bool(do_sample)
                and batch_kind is None
                and bool(seqs[0].prefill_chunk_final)
            ):
                phase_stitch_prefill_sequence_id = seqs[0].seq_id
                phase_stitch_profile.begin_request(
                    phase_stitch_prefill_sequence_id,
                    seqs[0].num_prompt_tokens,
                )
            scheduled_rows = [{
                "seq_id": seq.seq_id,
                "is_decode": bool(
                    getattr(seq, "step_is_decode", False)
                    if batch_kind == "mixed"
                    else not is_prefill
                ),
                "do_sample": bool(
                    getattr(seq, "step_do_sample", do_sample)
                    if batch_kind == "mixed"
                    else do_sample
                ),
                "prefill_chunk_start": seq.prefill_chunk_start,
                "prefill_chunk_end": seq.prefill_chunk_end,
                "prefill_chunk_final": bool(seq.prefill_chunk_final),
            } for seq in seqs]
            if batch_kind == "mixed":
                prefill_tokens = sum(
                    row["prefill_chunk_end"]
                    - row["prefill_chunk_start"]
                    for row in scheduled_rows
                    if not row["is_decode"]
                )
                decode_tokens = sum(
                    1
                    for row in scheduled_rows
                    if row["is_decode"]
                )
                num_tokens = prefill_tokens + decode_tokens
            elif is_prefill:
                num_tokens = sum(
                    row["prefill_chunk_end"]
                    - row["prefill_chunk_start"]
                    for row in scheduled_rows
                )
            else:
                num_tokens = -len(seqs)
            speculative_output_token_counts = {}
            speculative_accepted_draft_token_counts = {}
            speculative_proposal_token_counts = {}
            speculative_proposal_token_ids_by_seq = {}
            speculative_accepted_draft_token_ids_by_seq = {}
            speculative_proposal_row_count = 0
            speculative_first_target_callback_count = 0
            speculative_fixed_q_group_count = 0
            speculative_runtime_timing_ms = {}
            exact_burst_attempted = False
            exact_burst_accepted = False
            exact_burst_width = 0
            exact_burst_lease_identity = None
            exact_burst_result_identity = None
            exact_burst_graph_identity = None
            exact_burst_replay_count = 0
            exact_burst_token_d2h_calls = 0
            exact_burst_sampled_logit_d2h_calls = 0
            exact_burst_sampled_logits = ()
            exact_burst_host_visible_gap_ns = 0
            exact_burst_fallback_reason = None
            exact_burst_committed = False
            cohort_burst_committed = False
            split_phase_attempted = False
            split_phase_accepted = False
            split_parent_lease_identity = None
            split_prefix_ticket_identity = None
            split_suffix_ticket_identity = None
            split_phase_published = None
            split_phase_token_count = 0
            split_prefix_d2h_calls = 0
            split_suffix_d2h_calls = 0
            split_prefix_d2h_bytes = 0
            split_suffix_d2h_bytes = 0
            split_prefix_wait_ns = 0
            split_suffix_wait_ns = 0
            split_pending_suffix = False
            phase_stitch_attempted = False
            phase_stitch_accepted = False
            phase_stitch_committed = False
            phase_stitch_fallback_reason = None
            phase_stitch_parent_identity = None
            phase_stitch_source_identity = None
            phase_stitch_prefill_replay_count = 0
            phase_stitch_decode_replay_count = 0
            phase_stitch_target_forward_count = 0
            phase_stitch_prefix_d2h_calls = 0
            phase_stitch_suffix_d2h_calls = 0
            phase_stitch_prefix_d2h_bytes = 0
            phase_stitch_suffix_d2h_bytes = 0
            phase_stitch_prefix_wait_ns = 0
            phase_stitch_phase_published = None
            phase_stitch_phase_token_count = 0
            phase_stitch_pending_suffix = False
            if partition.selected_sequences:
                model_runner_config = getattr(
                    self.model_runner,
                    "config",
                    None,
                )
                residency_enabled = bool(
                    getattr(
                        model_runner_config,
                        "kv_offload_mvp0",
                        False,
                    )
                )
                residency_ticket_id = None
                residency_state = None
                residency_prepare_rows = ()
                residency_precommit_rows = ()
                residency_publication_committed = False

                def rollback_residency():
                    nonlocal residency_state
                    rejected_identities = tuple(
                        identity
                        for row in residency_prepare_rows
                        for identity in (
                            row.reserved_block_identities
                        )
                    )
                    self._call_speculative_residency_phase(
                        "rollback_speculative_residency_batch",
                        residency_ticket_id,
                        expected_operation="rollback",
                        expected_status="rolled_back",
                        expected_sequence_ids=tuple(
                            row.sequence_id
                            for row in residency_prepare_rows
                        ),
                        expected_committed_block_identities=(),
                        expected_rejected_block_identities=(
                            rejected_identities
                        ),
                        timeout_s=60.0,
                    )
                    residency_state = "rolled_back"

                ordinary_token_ids = ()
                if partition.suppressed_sequences:
                    suppressed_identity_rows = (
                        kv_block_identity_rows_for(
                            partition.suppressed_sequences
                        )
                    )
                    drain_releases = getattr(
                        self.scheduler,
                        "drain_hybrid_state_release_events",
                        None,
                    )
                    released_leases = (
                        drain_releases()
                        if drain_releases is not None
                        else ()
                    )
                    try:
                        if released_leases or suppressed_identity_rows:
                            with step_phase(
                                "ordinary_or_first_target_dispatch"
                            ):
                                ordinary_token_ids = (
                                    self.model_runner.call(
                                        "run",
                                        partition.suppressed_sequences,
                                        is_prefill,
                                        do_sample,
                                        batch_kind,
                                        released_leases,
                                        suppressed_identity_rows,
                                    )
                                )
                        else:
                            with step_phase(
                                "ordinary_or_first_target_dispatch"
                            ):
                                ordinary_token_ids = (
                                    self.model_runner.call(
                                        "run",
                                        partition.suppressed_sequences,
                                        is_prefill,
                                        do_sample,
                                        batch_kind,
                                    )
                                )
                    except BaseException:
                        restore_releases = getattr(
                            self.scheduler,
                            "restore_hybrid_state_release_events",
                            None,
                        )
                        if restore_releases is not None:
                            restore_releases(released_leases)
                        raise
                else:
                    self.flush_pending_hybrid_state_releases(
                        timeout_s=60.0,
                    )
                prepared_runtime = None
                try:
                    def run_tail_batch(items):
                        nonlocal residency_ticket_id
                        nonlocal residency_state
                        nonlocal residency_prepare_rows
                        if not residency_enabled:
                            return run_model_runner_tail_batch(
                                self.model_runner,
                                items,
                            )
                        if residency_ticket_id is not None:
                            raise RuntimeError(
                                "speculative residency tail callback "
                                "must run exactly once"
                            )
                        residency_prepare_rows = (
                            build_speculative_residency_prepare_rows(
                                items
                            )
                        )
                        residency_ticket_id = next(
                            self._speculative_residency_ticket_ids
                        )
                        sequence_ids = tuple(
                            row.sequence_id
                            for row in residency_prepare_rows
                        )
                        self._call_speculative_residency_phase(
                            "prepare_speculative_residency_batch",
                            residency_ticket_id,
                            residency_prepare_rows,
                            expected_operation="prepare",
                            expected_status="prepared",
                            expected_sequence_ids=sequence_ids,
                            expected_committed_block_identities=(),
                            expected_rejected_block_identities=(),
                            timeout_s=60.0,
                        )
                        residency_state = "prepared"
                        try:
                            return run_model_runner_tail_batch(
                                self.model_runner,
                                items,
                                residency_ticket_id,
                            )
                        except BaseException as error:
                            try:
                                rollback_residency()
                            except BaseException as rollback_error:
                                residency_state = "rollback_failed"
                                self.speculative_runtime_poisoned = True
                                self.speculative_runtime_poison_reason = (
                                    "speculative residency rollback "
                                    f"failed: {rollback_error}"
                                )
                                raise rollback_error from error
                            raise

                    run_first_targets_and_proposals = (
                        build_model_runner_proposal_provider(
                            self.model_runner,
                            runtime,
                            kv_block_identity_rows_for,
                        )
                    )
                    side_state_callbacks = (
                        build_model_runner_side_state_callbacks(
                            self.model_runner,
                            dispatch=(
                                lambda method_name, *args: (
                                    self
                                    ._call_speculative_side_state_phase(
                                        method_name,
                                        *args,
                                    )
                                )
                            ),
                        )
                    )
                    with step_phase("speculative_prepare"):
                        prepared_runtime = (
                            prepare_native_speculative_batch(
                                block_manager=(
                                    self.scheduler.block_manager
                                ),
                                seqs=partition.selected_sequences,
                                eos_token=self.scheduler.eos,
                                run_first_targets_and_proposals=(
                                    run_first_targets_and_proposals
                                ),
                                run_tail_batch=run_tail_batch,
                                side_state_callbacks=(
                                    side_state_callbacks
                                ),
                            )
                        )
                    commit_rows = (
                        build_engine_prepared_speculative_commit_rows(
                            prepared_runtime,
                            partition.selected_sequences,
                            eos_token=self.scheduler.eos,
                        )
                    )
                    commit_row_by_sequence_id = {
                        row.sequence_id: row
                        for row in commit_rows
                    }
                    ordinary_token_iter = iter(
                        ordinary_token_ids or ()
                    )
                    scheduler_rows = []
                    for seq in seqs:
                        commit_row = (
                            commit_row_by_sequence_id.get(
                                seq.seq_id
                            )
                        )
                        if commit_row is not None:
                            scheduler_rows.append(
                                ScheduledOutputRow(
                                    sequence_id=seq.seq_id,
                                    output_tokens=(
                                        commit_row.output_tokens
                                    ),
                                    speculative=True,
                                    accepted_draft_tokens=(
                                        commit_row
                                        .accepted_draft_tokens
                                    ),
                                )
                            )
                            continue
                        row_is_decode = (
                            bool(
                                getattr(
                                    seq,
                                    "step_is_decode",
                                    False,
                                )
                            )
                            if batch_kind == "mixed"
                            else not is_prefill
                        )
                        row_do_sample = (
                            bool(
                                getattr(
                                    seq,
                                    "step_do_sample",
                                    do_sample,
                                )
                            )
                            if batch_kind == "mixed"
                            else do_sample
                        )
                        output_tokens = (
                            (next(ordinary_token_iter),)
                            if row_is_decode or row_do_sample
                            else ()
                        )
                        scheduler_rows.append(
                            ScheduledOutputRow(
                                sequence_id=seq.seq_id,
                                output_tokens=output_tokens,
                                speculative=False,
                            )
                        )
                    try:
                        next(ordinary_token_iter)
                    except StopIteration:
                        pass
                    else:
                        raise ValueError(
                            "ordinary speculative-suppressed execution "
                            "returned extra output tokens"
                        )
                    scheduler_rows = tuple(scheduler_rows)
                    step_end_ns = self._clock_ns()
                    with step_phase(
                        "scheduler_prepare_postprocess"
                    ):
                        prepared_scheduler = (
                            self.scheduler.prepare_postprocess(
                                tuple(seqs),
                                scheduler_rows,
                                is_prefill,
                                do_sample,
                                batch_kind,
                                decision_now_ns=decision_now_ns,
                                step_end_ns=step_end_ns,
                            )
                        )
                    kv_plans = tuple(
                        self.scheduler.block_manager
                        .prepare_speculative_kv_commit(
                            row.transaction,
                            row.sequence,
                            row.accepted_tokens,
                        )
                        for row in prepared_runtime.sequences
                        if row.transaction is not None
                    )
                    if residency_ticket_id is not None:
                        residency_precommit_rows = (
                            build_speculative_residency_precommit_rows(
                                kv_plans
                            )
                        )
                        committed_identities = tuple(
                            identity
                            for row in residency_precommit_rows
                            for identity in (
                                row.committed_block_identities
                            )
                        )
                        rejected_identities = tuple(
                            identity
                            for row in residency_precommit_rows
                            for identity in (
                                row.rejected_block_identities
                            )
                        )
                        with step_phase(
                            "residency_precommit_or_seal"
                        ):
                            self._call_speculative_residency_phase(
                                "precommit_speculative_residency_batch",
                                residency_ticket_id,
                                residency_precommit_rows,
                                expected_operation="precommit",
                                expected_status="precommitted",
                                expected_sequence_ids=tuple(
                                    row.sequence_id
                                    for row in residency_precommit_rows
                                ),
                                expected_committed_block_identities=(
                                    committed_identities
                                ),
                                expected_rejected_block_identities=(
                                    rejected_identities
                                ),
                                timeout_s=60.0,
                            )
                        residency_state = "precommitted"
                    _commit_prepared_speculative_publication(
                        self,
                        runtime,
                        prepared_runtime,
                        kv_plans,
                        prepared_scheduler,
                    )
                    residency_publication_committed = True
                    if residency_ticket_id is not None:
                        committed_identities = tuple(
                            identity
                            for row in residency_precommit_rows
                            for identity in (
                                row.committed_block_identities
                            )
                        )
                        rejected_identities = tuple(
                            identity
                            for row in residency_precommit_rows
                            for identity in (
                                row.rejected_block_identities
                            )
                        )
                        try:
                            self._call_speculative_residency_phase(
                                "seal_speculative_residency_batch",
                                residency_ticket_id,
                                expected_operation="seal",
                                expected_status="sealed",
                                expected_sequence_ids=tuple(
                                    row.sequence_id
                                    for row in residency_precommit_rows
                                ),
                                expected_committed_block_identities=(
                                    committed_identities
                                ),
                                expected_rejected_block_identities=(
                                    rejected_identities
                                ),
                                timeout_s=60.0,
                            )
                        except BaseException as error:
                            prepared_runtime.state = "committed"
                            self.speculative_runtime_poisoned = True
                            self.speculative_runtime_poison_reason = (
                                "speculative residency seal failed: "
                                f"{error}"
                            )
                            raise
                        residency_state = "sealed"
                    descriptor = getattr(
                        runtime,
                        "model_runner_executor",
                        None,
                    )
                    capabilities = getattr(
                        descriptor,
                        "capabilities",
                        None,
                    )
                    if (
                        descriptor is not None
                        and getattr(
                            capabilities,
                            "requires_proposal_lifecycle",
                            False,
                        )
                    ):
                        try:
                            for seq in seqs:
                                if not seq.is_finished:
                                    continue
                                release_model_runner_proposal_sequence(
                                    self.model_runner,
                                    descriptor,
                                    seq.seq_id,
                                    int(
                                        getattr(
                                            seq,
                                            "sequence_epoch",
                                            0,
                                        )
                                    ),
                                    dispatch=(
                                        lambda method_name, *args: (
                                            _call_speculative_proposal_lifecycle(
                                                self,
                                                method_name,
                                                *args,
                                            )
                                        )
                                    ),
                                )
                        except BaseException as error:
                            self.speculative_runtime_poisoned = True
                            self.speculative_runtime_poison_reason = (
                                "proposal executor sequence release "
                                f"failed: {error}"
                            )
                            raise
                    prepared_runtime.state = "committed"
                    speculative_output_token_counts = {
                        row.sequence_id: len(row.output_tokens)
                        for row in commit_rows
                    }
                    speculative_accepted_draft_token_counts = {
                        row.sequence_id: len(
                            row.accepted_draft_tokens
                        )
                        for row in commit_rows
                    }
                    speculative_proposal_token_counts = {
                        row.sequence_id: len(
                            row.proposal.token_ids
                        )
                        for row in prepared_runtime.sequences
                    }
                    speculative_proposal_token_ids_by_seq = {
                        row.sequence_id: list(
                            row.proposal.token_ids
                        )
                        for row in prepared_runtime.sequences
                    }
                    speculative_accepted_draft_token_ids_by_seq = {
                        row.sequence_id: list(
                            row.accepted_draft_tokens
                        )
                        for row in commit_rows
                    }
                    speculative_proposal_row_count = sum(
                        1
                        for count in (
                            speculative_proposal_token_counts
                            .values()
                        )
                        if count > 0
                    )
                    speculative_first_target_callback_count = (
                        prepared_runtime
                        .first_target_callback_count
                    )
                    speculative_fixed_q_group_count = (
                        prepared_runtime.tail_callback_count
                    )
                    speculative_runtime_timing_ms = dict(
                        prepared_runtime.timing_ms
                    )
                except BaseException as error:
                    residency_rollback_error = None
                    if (
                        residency_ticket_id is not None
                        and residency_state
                        in ("prepared", "precommitted")
                        and not residency_publication_committed
                    ):
                        try:
                            rollback_residency()
                        except BaseException as rollback_error:
                            residency_state = "rollback_failed"
                            residency_rollback_error = rollback_error
                            self.speculative_runtime_poisoned = True
                            self.speculative_runtime_poison_reason = (
                                "speculative residency rollback failed: "
                                f"{rollback_error}"
                            )
                    if (
                        prepared_runtime is not None
                        and prepared_runtime.state == "prepared"
                    ):
                        rollback_prepared_native_speculative_batch(
                            block_manager=(
                                self.scheduler.block_manager
                            ),
                            prepared=prepared_runtime,
                        )
                    if residency_rollback_error is not None:
                        raise residency_rollback_error from error
                    raise
                lifecycle = runtime.lifecycle
                if lifecycle is not None:
                    try:
                        for seq, row in zip(
                            seqs,
                            scheduler_rows,
                        ):
                            if not row.output_tokens:
                                continue
                            lifecycle.synchronize_verified_history(
                                seq.seq_id,
                                tuple(seq.token_ids),
                            )
                            if seq.is_finished:
                                lifecycle.release_sequence(
                                    seq.seq_id
                                )
                    except BaseException as error:
                        self.speculative_runtime_poisoned = True
                        self.speculative_runtime_poison_reason = (
                            "draft lifecycle synchronization failed: "
                            f"{error}"
                        )
                        raise
                token_ids = ()
            else:
                model_runner_config = getattr(
                    self.model_runner,
                    "config",
                    None,
                )
                cohort_burst_enabled = bool(
                    getattr(
                        model_runner_config,
                        "exact_greedy_cohort_burst",
                        False,
                    )
                )
                if cohort_burst_enabled:
                    (
                        cohort_burst_committed,
                        cohort_step_end_ns,
                        cohort_committed_token_count,
                    ) = self._execute_slo_cohort_burst(
                        tuple(seqs),
                        decision_now_ns=decision_now_ns,
                        completion_only=completion_only,
                        is_prefill=bool(is_prefill),
                        do_sample=bool(do_sample),
                        batch_kind=batch_kind,
                        exact_burst_gate_width=(
                            exact_burst_gate_width
                        ),
                        exact_burst_correctness_trace=(
                            exact_burst_correctness_trace
                        ),
                    )
                else:
                    cohort_burst_committed = False
                    cohort_step_end_ns = None
                    cohort_committed_token_count = 0
                if cohort_burst_committed:
                    step_end_ns = cohort_step_end_ns
                    num_tokens = -cohort_committed_token_count
                    token_ids = ()
                phase_stitch_enabled = bool(
                    getattr(
                        model_runner_config,
                        "phase_stitched_exact_graph_runtime",
                        False,
                    )
                )
                phase_stitch_candidate = (
                    phase_stitch_enabled
                    and not cohort_burst_committed
                    and completion_only
                    and exact_burst_gate_width is None
                    and not exact_burst_correctness_trace
                    and len(seqs) == 1
                    and bool(is_prefill)
                    and bool(do_sample)
                    and batch_kind is None
                    and bool(seqs[0].prefill_chunk_final)
                )
                phase_stitch_lease = None
                if phase_stitch_candidate:
                    phase_stitch_attempted = True
                    capability = (
                        self.model_runner.phase_stitch_capability(
                            int(seqs[0].num_prompt_tokens)
                        )
                    )
                    capability_available = bool(
                        capability.get("available", False)
                    )
                    prefill_identity = capability.get(
                        "prefill_graph_identity_sha256"
                    )
                    decode_identity = capability.get(
                        "decode_graph_identity_sha256"
                    )
                    prefill_generation = capability.get(
                        "prefill_graph_generation"
                    )
                    decode_generation = capability.get(
                        "decode_graph_generation"
                    )
                    identities_available = (
                        isinstance(prefill_identity, str)
                        and isinstance(decode_identity, str)
                        and isinstance(prefill_generation, int)
                        and isinstance(decode_generation, int)
                    )
                    source_identity = (
                        build_phase_stitch_source_identity(
                            prefill_graph_identity_sha256=(
                                prefill_identity
                            ),
                            prefill_graph_generation=(
                                prefill_generation
                            ),
                            decode_graph_identity_sha256=(
                                decode_identity
                            ),
                            decode_graph_generation=(
                                decode_generation
                            ),
                        )
                        if identities_available
                        else "0" * 64
                    )
                    incompatible_modes = []
                    if runtime is not None:
                        incompatible_modes.append(
                            "speculative_runtime"
                        )
                    if (
                        phase_stitch_profile is not None
                        and phase_stitch_profile.enabled
                    ):
                        incompatible_modes.append(
                            "phase_stitch_profile"
                        )
                    for mode_name, active in (
                        (
                            "cpu_offload",
                            bool(
                                getattr(
                                    model_runner_config,
                                    "cpu_offload",
                                    False,
                                )
                            ),
                        ),
                        (
                            "kv_offload",
                            bool(
                                getattr(
                                    model_runner_config,
                                    "kv_offload_mvp0",
                                    False,
                                )
                            ),
                        ),
                        (
                            "quantized_kv",
                            int(
                                getattr(
                                    model_runner_config,
                                    "kv_quant_bits",
                                    0,
                                )
                            )
                            != 0,
                        ),
                        (
                            "quest_sparse_attention",
                            int(
                                getattr(
                                    model_runner_config,
                                    "quest_top_k_blocks",
                                    -1,
                                )
                            )
                            >= 0,
                        ),
                        (
                            "compact_attention",
                            int(
                                getattr(
                                    model_runner_config,
                                    "am_compact_blocks",
                                    0,
                                )
                            )
                            > 0,
                        ),
                    ):
                        if active:
                            incompatible_modes.append(mode_name)
                    phase_stitch_lease = (
                        self.scheduler.prepare_phase_stitch(
                            tuple(seqs),
                            schedule_generation=(
                                self.scheduler.schedule_generation
                            ),
                            enabled=phase_stitch_enabled,
                            prefill_graph_available=(
                                capability_available
                                and prefill_identity is not None
                            ),
                            decode_graph_available=(
                                capability_available
                                and decode_identity is not None
                            ),
                            prefill_graph_identity_sha256=(
                                prefill_identity or "0" * 64
                            ),
                            prefill_graph_generation=int(
                                prefill_generation or 0
                            ),
                            decode_graph_identity_sha256=(
                                decode_identity or "0" * 64
                            ),
                            decode_graph_generation=int(
                                decode_generation or 0
                            ),
                            prompt_token_allowlist=tuple(
                                getattr(
                                    model_runner_config,
                                    (
                                        "prefill_cuda_graph_"
                                        "token_allowlist"
                                    ),
                                    (256, 2048),
                                )
                            ),
                            is_prefill=bool(is_prefill),
                            do_sample=bool(do_sample),
                            batch_kind=batch_kind,
                            completion_only=completion_only,
                            tensor_parallel_size=int(
                                self.model_runner.world_size
                            ),
                            rank=int(self.model_runner.rank),
                            incompatible_modes=tuple(
                                incompatible_modes
                            ),
                            source_identity_sha256=source_identity,
                            quarantined=(
                                capability.get("fallback_reason")
                                == "identity_quarantined"
                            ),
                        )
                    )
                    if phase_stitch_lease is not None:
                        phase_stitch_accepted = True
                        phase_stitch_parent_identity = (
                            phase_stitch_lease.identity_sha256
                        )
                        phase_stitch_source_identity = (
                            phase_stitch_lease
                            .source_identity_sha256
                        )
                        try:
                            current_block_table_identity = (
                                self.scheduler.block_manager
                                .block_identities(
                                    tuple(seqs[0].block_table)
                                )
                            )
                        except BaseException:
                            self.scheduler.cancel_phase_stitch(
                                phase_stitch_lease,
                                "block_identity_unavailable",
                            )
                            phase_stitch_fallback_reason = (
                                "block_identity_unavailable"
                            )
                            phase_stitch_accepted = False
                            phase_stitch_lease = None
                    if phase_stitch_lease is not None:
                        phase_result = None
                        try:
                            with step_phase(
                                "ordinary_or_first_target_dispatch"
                            ):
                                phase_result = self.model_runner.call(
                                    "run_phase_stitched_exact_graph",
                                    tuple(seqs),
                                    phase_stitch_lease,
                                    current_block_table_identity,
                                )
                            if isinstance(
                                phase_result,
                                PhaseStitchExecutionFallback,
                            ):
                                phase_stitch_fallback_reason = (
                                    phase_result.fallback_reason
                                )
                                self.scheduler.cancel_phase_stitch(
                                    phase_stitch_lease,
                                    phase_result.fallback_reason,
                                )
                                phase_stitch_accepted = False
                            else:
                                if not isinstance(
                                    phase_result,
                                    PhaseStitchExecutionResult,
                                ):
                                    raise TypeError(
                                        "phase stitch runner returned "
                                        "an invalid result"
                                    )
                                self.scheduler.mark_phase_stitch_replay_started(
                                    phase_stitch_lease
                                )
                                prefix_wait_started_ns = (
                                    self._clock_ns()
                                )
                                phase_result.prefix.wait_token()
                                prefix_ready_ns = self._clock_ns()
                                phase_stitch_prefix_wait_ns = max(
                                    0,
                                    prefix_ready_ns
                                    - prefix_wait_started_ns,
                                )
                                prepared_phase_stitch = (
                                    self.scheduler
                                    .prepare_phase_stitch_prefix_commit(
                                        tuple(seqs),
                                        phase_stitch_lease,
                                        phase_result.prefix,
                                        decision_now_ns=(
                                            decision_now_ns
                                        ),
                                        step_end_ns=prefix_ready_ns,
                                    )
                                )
                                self.scheduler.commit_prepared_postprocess(
                                    prepared_phase_stitch
                                )
                                self._phase_stitch_transaction = {
                                    "lease": phase_stitch_lease,
                                    "sequence": seqs[0],
                                    "result": phase_result,
                                    "prefix_published_ns": (
                                        prefix_ready_ns
                                    ),
                                    "prefix_wait_ns": (
                                        phase_stitch_prefix_wait_ns
                                    ),
                                    "queue_after_prefix": (
                                        self.scheduler
                                        .observation_snapshot()
                                    ),
                                }
                                phase_stitch_prefill_replay_count = (
                                    phase_result
                                    .prefill_forward_count
                                )
                                phase_stitch_decode_replay_count = (
                                    phase_result.decode_replay_count
                                )
                                phase_stitch_target_forward_count = (
                                    phase_result
                                    .target_model_forward_count
                                )
                                phase_stitch_prefix_d2h_calls = (
                                    phase_result.prefix.d2h_calls
                                )
                                phase_stitch_suffix_d2h_calls = (
                                    phase_result.suffix.d2h_calls
                                )
                                phase_stitch_prefix_d2h_bytes = (
                                    phase_result.prefix.d2h_bytes
                                )
                                phase_stitch_suffix_d2h_bytes = (
                                    phase_result.suffix.d2h_bytes
                                )
                                phase_stitch_phase_published = (
                                    "prefix"
                                )
                                phase_stitch_phase_token_count = 1
                                phase_stitch_pending_suffix = True
                                num_tokens = -1
                                phase_stitch_committed = True
                                token_ids = ()
                                if (
                                    phase_stitch_prefill_sequence_id
                                    is not None
                                ):
                                    phase_stitch_profile.mark(
                                        phase_stitch_prefill_sequence_id,
                                        "prefill_dispatch_finished",
                                    )
                                    phase_stitch_profile.mark(
                                        phase_stitch_prefill_sequence_id,
                                        "first_token_host_available",
                                    )
                                    phase_stitch_profile.mark(
                                        phase_stitch_prefill_sequence_id,
                                        (
                                            "prefill_scheduler_"
                                            "commit_finished"
                                        ),
                                    )
                        except BaseException as error:
                            if not isinstance(
                                phase_result,
                                PhaseStitchExecutionFallback,
                            ):
                                try:
                                    self.scheduler.mark_phase_stitch_replay_started(
                                        phase_stitch_lease
                                    )
                                except BaseException:
                                    pass
                                if isinstance(
                                    phase_result,
                                    PhaseStitchExecutionResult,
                                ):
                                    try:
                                        self.model_runner.call(
                                            "fail_phase_stitch_execution",
                                            (
                                                phase_result
                                                .mailbox_generation
                                            ),
                                            (
                                                phase_stitch_lease
                                                .source_identity_sha256
                                            ),
                                            "prefix_failure:"
                                            + type(error).__name__,
                                        )
                                    except BaseException:
                                        pass
                                try:
                                    summary = (
                                        self.scheduler
                                        .phase_stitch_summary()
                                    )
                                    if summary.get(
                                        (
                                            "pending_parent_"
                                            "identity_sha256"
                                        )
                                    ) == (
                                        phase_stitch_lease
                                        .identity_sha256
                                    ):
                                        self.scheduler.fail_phase_stitch(
                                            phase_stitch_lease,
                                            "prefix_failure:"
                                            + type(error).__name__,
                                        )
                                except BaseException:
                                    pass
                            self._phase_stitch_transaction = None
                            raise
                exact_burst_enabled = bool(
                    getattr(
                        model_runner_config,
                        "exact_greedy_decode_burst",
                        False,
                    )
                )
                exact_burst_split_phase_enabled = bool(
                    getattr(
                        model_runner_config,
                        "exact_greedy_decode_burst_split_phase",
                        False,
                    )
                )
                exact_burst_gate_only = (
                    exact_burst_gate_width is not None
                )
                exact_burst_elastic_k16_enabled = (
                    bool(
                        getattr(
                            model_runner_config,
                            "exact_greedy_decode_burst_elastic_k16",
                            False,
                        )
                    )
                    and not exact_burst_gate_only
                )
                exact_burst_configured_width = (
                    exact_burst_gate_width
                    if exact_burst_gate_only
                    else int(
                        getattr(
                            model_runner_config,
                            "exact_greedy_decode_burst_tokens",
                            4,
                        )
                    )
                )
                exact_burst_candidate = (
                    exact_burst_enabled
                    and not cohort_burst_enabled
                    and not cohort_burst_committed
                    and completion_only
                    and bool(seqs)
                    and not is_prefill
                    and bool(do_sample)
                    and batch_kind is None
                )
                exact_burst_lease = None
                if exact_burst_candidate:
                    scheduler_burst_summary_before = (
                        self.scheduler
                        .exact_greedy_decode_burst_summary()
                    )
                    capability = (
                        self.model_runner
                        .exact_greedy_decode_burst_capability(
                            correctness_trace=(
                                exact_burst_correctness_trace
                            )
                        )
                    )
                    elastic_capability = None
                    if exact_burst_elastic_k16_enabled:
                        elastic_capability = (
                            self.model_runner
                            .elastic_exact_greedy_decode_burst_capability(
                                correctness_trace=(
                                    exact_burst_correctness_trace
                                )
                            )
                        )
                    k16_fallback_reason = (
                        elastic_capability.get(
                            "k16_fallback_reason"
                        )
                        if elastic_capability is not None
                        else None
                    )
                    exact_burst_attempted = True
                    exact_burst_lease = (
                        self.scheduler
                        .prepare_exact_greedy_decode_burst(
                            tuple(seqs),
                            schedule_generation=(
                                self.scheduler.schedule_generation
                            ),
                            graph_generation=int(
                                capability["graph_generation"]
                            ),
                            enabled=exact_burst_enabled,
                            configured_width=(
                                exact_burst_configured_width
                            ),
                            is_prefill=bool(is_prefill),
                            do_sample=bool(do_sample),
                            batch_kind=batch_kind,
                            completion_only=completion_only,
                            tensor_parallel_size=int(
                                self.model_runner.world_size
                            ),
                            rank=int(self.model_runner.rank),
                            graph_available=bool(
                                capability["available"]
                            ),
                            incompatible_modes=(),
                            quarantined=(
                                capability.get(
                                    "fallback_reason"
                                )
                                == "quarantined"
                            ),
                            split_phase_enabled=(
                                exact_burst_split_phase_enabled
                            ),
                            ragged_coalescing_enabled=bool(
                                getattr(
                                    model_runner_config,
                                    (
                                        "exact_greedy_decode_burst_"
                                        "ragged_coalescing"
                                    ),
                                    False,
                                )
                            ),
                            allow_single_token_gate=(
                                exact_burst_gate_only
                            ),
                            elastic_k16_enabled=(
                                exact_burst_elastic_k16_enabled
                            ),
                            k16_graph_available=(
                                (
                                    bool(
                                        elastic_capability[
                                            "k16_available"
                                        ]
                                    )
                                    or (
                                        isinstance(
                                            k16_fallback_reason,
                                            str,
                                        )
                                        and k16_fallback_reason.startswith(
                                            "k16_quarantined:"
                                        )
                                    )
                                )
                                if elastic_capability is not None
                                else False
                            ),
                            k16_health_quarantined=(
                                isinstance(
                                    k16_fallback_reason,
                                    str,
                                )
                                and k16_fallback_reason.startswith(
                                    "k16_quarantined:"
                                )
                            ),
                            k16_health_generation=(
                                int(
                                    elastic_capability[
                                        "k16_health_generation"
                                    ]
                                )
                                if elastic_capability is not None
                                else None
                            ),
                        )
                    )
                    if phase_stitch_pending_sequence_id is not None:
                        if exact_burst_lease is None:
                            phase_stitch_profile.finish_ineligible(
                                phase_stitch_pending_sequence_id,
                                reason="exact_k8_lease_unavailable",
                                output_token_ids=tuple(
                                    seqs[0].completion_token_ids
                                ),
                            )
                            phase_stitch_pending_sequence_id = None
                        else:
                            phase_stitch_profile.mark(
                                phase_stitch_pending_sequence_id,
                                "k8_lease_prepare_finished",
                            )
                    if exact_burst_lease is None:
                        scheduler_burst_summary = (
                            self.scheduler
                            .exact_greedy_decode_burst_summary()
                        )
                        fallback_counts = scheduler_burst_summary.get(
                            "fallback_counts",
                            {},
                        )
                        previous_fallback_counts = (
                            scheduler_burst_summary_before.get(
                                "fallback_counts",
                                {},
                            )
                        )
                        new_fallback_reasons = tuple(
                            reason
                            for reason, count
                            in fallback_counts.items()
                            if count
                            > previous_fallback_counts.get(
                                reason,
                                0,
                            )
                        )
                        if len(new_fallback_reasons) == 1:
                            exact_burst_fallback_reason = (
                                new_fallback_reasons[0]
                            )
                    else:
                        exact_burst_accepted = True
                        exact_burst_width = int(
                            exact_burst_lease
                            .authorized_token_count
                        )
                        exact_burst_lease_identity = (
                            exact_burst_lease.identity_sha256
                        )
                        split_transaction = None
                        split_result = None
                        try:
                            if phase_stitch_pending_sequence_id is not None:
                                phase_stitch_profile.mark(
                                    phase_stitch_pending_sequence_id,
                                    "first_k8_dispatch_started",
                                )
                            with step_phase(
                                "ordinary_or_first_target_dispatch"
                            ):
                                burst_result = self.model_runner.call(
                                    "run_exact_greedy_decode_burst",
                                    tuple(seqs),
                                    exact_burst_lease,
                                    exact_burst_correctness_trace,
                                )
                            if isinstance(
                                burst_result,
                                ExactGreedyDecodeBurstFallback,
                            ):
                                exact_burst_fallback_reason = (
                                    burst_result.fallback_reason
                                )
                                self.scheduler.cancel_exact_greedy_decode_burst(
                                    exact_burst_lease,
                                    burst_result.fallback_reason,
                                )
                                if (
                                    phase_stitch_pending_sequence_id
                                    is not None
                                ):
                                    phase_stitch_profile.finish_ineligible(
                                        phase_stitch_pending_sequence_id,
                                        reason=(
                                            "exact_k8_runtime_fallback:"
                                            + burst_result.fallback_reason
                                        ),
                                        output_token_ids=tuple(
                                            seqs[0].completion_token_ids
                                        ),
                                    )
                                    phase_stitch_pending_sequence_id = None
                            elif isinstance(
                                burst_result,
                                ExactGreedyDecodeBurstSplitResult,
                            ):
                                split_phase_attempted = True
                                split_result = burst_result
                                if not exact_burst_split_phase_enabled:
                                    raise RuntimeError(
                                        "split-phase result returned "
                                        "while split phase is disabled"
                                    )
                                split_result = (
                                    validate_exact_burst_split_result(
                                        burst_result,
                                        expected_parent_lease_identity_sha256=(
                                            exact_burst_lease
                                            .identity_sha256
                                        ),
                                        expected_graph_identity_sha256=(
                                            capability[
                                                "graph_identity_sha256"
                                            ]
                                        ),
                                        correctness_trace=(
                                            exact_burst_correctness_trace
                                        ),
                                    )
                                )
                                split_transaction = (
                                    ExactBurstSplitPhaseTransaction.create(
                                        parent_lease_identity_sha256=(
                                            exact_burst_lease
                                            .identity_sha256
                                        ),
                                        result=split_result,
                                        correctness_trace=(
                                            exact_burst_correctness_trace
                                        ),
                                    )
                                )
                                expected_tickets = (
                                    build_exact_burst_publication_tickets(
                                        parent_lease_identity_sha256=(
                                            exact_burst_lease
                                            .identity_sha256
                                        ),
                                        first_write_position=(
                                            exact_burst_lease
                                            .first_write_position
                                        ),
                                        first_physical_slot=(
                                            exact_burst_lease
                                            .first_physical_slot
                                        ),
                                        parent_token_count=(
                                            exact_burst_lease
                                            .authorized_token_count
                                        ),
                                        prefix_token_count=4,
                                    )
                                )
                                if (
                                    split_result.prefix.ticket,
                                    split_result.suffix.ticket,
                                ) != expected_tickets:
                                    raise ValueError(
                                        "split-phase tickets do not "
                                        "match the parent lease"
                                    )
                                prefix_wait_started_ns = self._clock_ns()
                                prefix_tokens = (
                                    split_result.prefix.wait_tokens()
                                )
                                prefix_ready_ns = self._clock_ns()
                                split_prefix_wait_ns = max(
                                    0,
                                    prefix_ready_ns
                                    - prefix_wait_started_ns,
                                )
                                split_transaction.mark_prefix_ready()
                                record_wait = getattr(
                                    self.scheduler,
                                    (
                                        "record_exact_greedy_decode_"
                                        "burst_split_phase_wait"
                                    ),
                                    None,
                                )
                                if record_wait is not None:
                                    record_wait("prefix")
                                prepared_burst = (
                                    self.scheduler
                                    .prepare_exact_greedy_decode_burst_phase_commit(
                                        tuple(seqs),
                                        exact_burst_lease,
                                        split_result,
                                        phase="prefix",
                                        tokens=prefix_tokens,
                                        correctness_trace=(
                                            exact_burst_correctness_trace
                                        ),
                                        host_visible_gap_ns=max(
                                            0,
                                            prefix_ready_ns
                                            - decision_now_ns,
                                        ),
                                        decision_now_ns=(
                                            decision_now_ns
                                        ),
                                        step_end_ns=prefix_ready_ns,
                                    )
                                )
                                self.scheduler.commit_prepared_postprocess(
                                    prepared_burst
                                )
                                split_transaction.mark_prefix_committed()
                                self._exact_burst_split_phase_transaction = {
                                    "transaction": split_transaction,
                                    "lease": exact_burst_lease,
                                    "sequence": seqs[0],
                                    "correctness_trace": (
                                        exact_burst_correctness_trace
                                    ),
                                    "prefix_published_ns": (
                                        prefix_ready_ns
                                    ),
                                    "prefix_wait_ns": (
                                        split_prefix_wait_ns
                                    ),
                                    "queue_after_prefix": (
                                        self.scheduler
                                        .observation_snapshot()
                                    ),
                                }
                                split_phase_accepted = True
                                split_parent_lease_identity = (
                                    exact_burst_lease.identity_sha256
                                )
                                split_prefix_ticket_identity = (
                                    split_result.prefix.ticket
                                    .identity_sha256
                                )
                                split_suffix_ticket_identity = (
                                    split_result.suffix.ticket
                                    .identity_sha256
                                )
                                split_phase_published = "prefix"
                                split_phase_token_count = len(
                                    prefix_tokens
                                )
                                split_prefix_d2h_calls = 1
                                split_suffix_d2h_calls = 1
                                split_prefix_d2h_bytes = (
                                    split_result.prefix.byte_count
                                )
                                split_suffix_d2h_bytes = (
                                    split_result.suffix.byte_count
                                )
                                split_pending_suffix = True
                                exact_burst_result_identity = (
                                    split_result
                                    .parent_lease_identity_sha256
                                )
                                exact_burst_graph_identity = (
                                    split_result
                                    .graph_identity_sha256
                                )
                                exact_burst_replay_count = int(
                                    split_result.replay_count
                                )
                                exact_burst_token_d2h_calls = 2
                                exact_burst_sampled_logit_d2h_calls = (
                                    split_result
                                    .sampled_logit_d2h_calls
                                )
                                exact_burst_sampled_logits = (
                                    split_result.sampled_logits
                                )
                                exact_burst_host_visible_gap_ns = max(
                                    0,
                                    prefix_ready_ns
                                    - decision_now_ns,
                                )
                                num_tokens = -len(prefix_tokens)
                                exact_burst_committed = True
                                token_ids = ()
                            else:
                                validate_exact_greedy_decode_burst_result(
                                    exact_burst_lease,
                                    burst_result,
                                    correctness_trace=(
                                        exact_burst_correctness_trace
                                    ),
                                )
                                step_end_ns = self._clock_ns()
                                exact_burst_host_visible_gap_ns = max(
                                    0,
                                    step_end_ns - decision_now_ns,
                                )
                                prepared_burst = (
                                    self.scheduler
                                    .prepare_exact_greedy_decode_burst_commit(
                                        tuple(seqs),
                                        exact_burst_lease,
                                        burst_result,
                                        correctness_trace=(
                                            exact_burst_correctness_trace
                                        ),
                                        gate_only_single_token=(
                                            exact_burst_gate_only
                                        ),
                                        host_visible_gap_ns=(
                                            exact_burst_host_visible_gap_ns
                                        ),
                                        decision_now_ns=(
                                            decision_now_ns
                                        ),
                                        step_end_ns=step_end_ns,
                                    )
                                )
                                self.scheduler.commit_prepared_postprocess(
                                    prepared_burst
                                )
                                exact_burst_result_identity = (
                                    burst_result
                                    .lease_identity_sha256
                                )
                                exact_burst_graph_identity = (
                                    burst_result
                                    .graph_identity_sha256
                                )
                                exact_burst_replay_count = int(
                                    burst_result.replay_count
                                )
                                exact_burst_token_d2h_calls = int(
                                    burst_result.token_d2h_calls
                                )
                                exact_burst_sampled_logit_d2h_calls = int(
                                    burst_result
                                    .sampled_logit_d2h_calls
                                )
                                exact_burst_sampled_logits = (
                                    burst_result.sampled_logits
                                )
                                num_tokens = -exact_burst_replay_count
                                exact_burst_committed = True
                                token_ids = ()
                        except BaseException as error:
                            split_failure_reason = (
                                "prefix_failure:"
                                + type(error).__name__
                            )
                            if split_transaction is not None:
                                if split_transaction.state in (
                                    "enqueued",
                                    "prefix_ready",
                                ):
                                    split_transaction.mark_pre_prefix_failed(
                                        split_failure_reason
                                    )
                                elif split_transaction.state in (
                                    "prefix_committed",
                                    "suffix_ready",
                                ):
                                    split_transaction.mark_post_prefix_failed(
                                        split_failure_reason
                                    )
                                self._exact_burst_split_phase_transaction = (
                                    None
                                )
                            if split_result is not None:
                                record_failure = getattr(
                                    self.scheduler,
                                    (
                                        "record_exact_greedy_decode_"
                                        "burst_split_phase_failure"
                                    ),
                                    None,
                                )
                                if record_failure is not None:
                                    record_failure(
                                        split_failure_reason
                                    )
                                try:
                                    self.model_runner.call(
                                        (
                                            "abort_exact_greedy_decode_"
                                            "burst_split_phase"
                                        ),
                                        (
                                            split_result.prefix
                                            .mailbox_generation
                                        ),
                                        exact_burst_correctness_trace,
                                    )
                                except BaseException:
                                    pass
                            stats = getattr(
                                self.model_runner,
                                "exact_greedy_decode_burst_stats",
                                None,
                            )
                            quarantine = getattr(
                                stats,
                                "quarantine",
                                None,
                            )
                            graph_quarantine_reason = (
                                self.model_runner
                                .exact_greedy_decode_burst_summary()
                                .get("quarantine_reason")
                            )
                            width_local_failure = (
                                exact_burst_lease
                                .authorized_token_count
                                == 16
                                and graph_quarantine_reason is None
                            )
                            if width_local_failure:
                                width_reason = (
                                    "engine_failure:"
                                    + type(error).__name__
                                )
                                width_quarantine = getattr(
                                    self.model_runner,
                                    (
                                        "quarantine_elastic_exact_"
                                        "greedy_decode_burst_k16"
                                    ),
                                    None,
                                )
                                if width_quarantine is not None:
                                    width_quarantine(width_reason)
                                else:
                                    width_health = getattr(
                                        self.model_runner,
                                        (
                                            "elastic_exact_burst_"
                                            "width_health"
                                        ),
                                        None,
                                    )
                                    if width_health is not None:
                                        width_health.quarantine_k16(
                                            width_reason
                                        )
                            else:
                                invalidator = getattr(
                                    self.model_runner,
                                    (
                                        "invalidate_exact_greedy_decode_"
                                        "burst_continuation"
                                    ),
                                    None,
                                )
                                if invalidator is not None:
                                    invalidator(
                                        "engine_failure:"
                                        + type(error).__name__
                                    )
                                if quarantine is not None:
                                    quarantine(
                                        "engine_failure:"
                                        + type(error).__name__
                                    )
                            try:
                                self.scheduler.fail_exact_greedy_decode_burst(
                                    exact_burst_lease,
                                    terminal=True,
                                )
                            except BaseException:
                                pass
                            raise
                ordinary_identity_rows = (
                    kv_block_identity_rows_for(seqs)
                )
                drain_releases = getattr(
                    self.scheduler,
                    "drain_hybrid_state_release_events",
                    None,
                )
                if (
                    not exact_burst_committed
                    and not cohort_burst_committed
                    and not phase_stitch_committed
                ):
                    released_leases = (
                        drain_releases()
                        if drain_releases is not None
                        else ()
                    )
                    try:
                        if released_leases or ordinary_identity_rows:
                            with step_phase(
                                "ordinary_or_first_target_dispatch"
                            ):
                                token_ids = self.model_runner.call(
                                    "run",
                                    seqs,
                                    is_prefill,
                                    do_sample,
                                    batch_kind,
                                    released_leases,
                                    ordinary_identity_rows,
                                )
                        else:
                            with step_phase(
                                "ordinary_or_first_target_dispatch"
                            ):
                                token_ids = self.model_runner.call(
                                    "run",
                                    seqs,
                                    is_prefill,
                                    do_sample,
                                    batch_kind,
                                )
                        if phase_stitch_prefill_sequence_id is not None:
                            phase_stitch_profile.mark(
                                phase_stitch_prefill_sequence_id,
                                "prefill_dispatch_finished",
                            )
                            phase_stitch_profile.mark(
                                phase_stitch_prefill_sequence_id,
                                "first_token_host_available",
                            )
                    except BaseException:
                        restore_releases = getattr(
                            self.scheduler,
                            "restore_hybrid_state_release_events",
                            None,
                        )
                        if restore_releases is not None:
                            restore_releases(released_leases)
                        raise
                    step_end_ns = self._clock_ns()
            if not partition.selected_sequences:
                if (
                    not exact_burst_committed
                    and not cohort_burst_committed
                    and not phase_stitch_committed
                ):
                    with step_phase("ordinary_scheduler_postprocess"):
                        self.scheduler.postprocess(
                            seqs,
                            token_ids,
                            is_prefill,
                            do_sample,
                            batch_kind,
                            decision_now_ns=decision_now_ns,
                            step_end_ns=step_end_ns,
                        )
                    if phase_stitch_prefill_sequence_id is not None:
                        phase_stitch_profile.mark(
                            phase_stitch_prefill_sequence_id,
                            "prefill_scheduler_commit_finished",
                        )
                lifecycle = (
                    None
                    if runtime is None
                    else runtime.lifecycle
                )
                if lifecycle is not None:
                    try:
                        for seq in seqs:
                            if (
                                len(seq.completion_token_ids)
                                == completion_lengths_before[
                                    seq.seq_id
                                ]
                            ):
                                continue
                            lifecycle.synchronize_verified_history(
                                seq.seq_id,
                                tuple(seq.token_ids),
                            )
                            if seq.is_finished:
                                lifecycle.release_sequence(
                                    seq.seq_id
                                )
                    except BaseException as error:
                        self.speculative_runtime_poisoned = True
                        self.speculative_runtime_poison_reason = (
                            "draft lifecycle synchronization failed: "
                            f"{error}"
                        )
                        raise
                descriptor = getattr(
                    runtime,
                    "model_runner_executor",
                    None,
                )
                capabilities = getattr(
                    descriptor,
                    "capabilities",
                    None,
                )
                if (
                    descriptor is not None
                    and getattr(
                        capabilities,
                        "requires_proposal_lifecycle",
                        False,
                    )
                ):
                    try:
                        for seq in seqs:
                            if not seq.is_finished:
                                continue
                            release_model_runner_proposal_sequence(
                                self.model_runner,
                                descriptor,
                                seq.seq_id,
                                int(
                                    getattr(
                                        seq,
                                        "sequence_epoch",
                                        0,
                                    )
                                ),
                                dispatch=(
                                    lambda method_name, *args: (
                                        _call_speculative_proposal_lifecycle(
                                            self,
                                            method_name,
                                            *args,
                                        )
                                    )
                                ),
                            )
                    except BaseException as error:
                        self.speculative_runtime_poisoned = True
                        self.speculative_runtime_poison_reason = (
                            "proposal executor sequence release "
                            f"failed: {error}"
                        )
                        raise
            if (
                phase_stitch_profile is not None
                and phase_stitch_profile.enabled
            ):
                active_ids = {
                    row["sequence_id"]
                    for row in phase_stitch_profile.snapshot()["active"]
                    if row["events"]
                    == list(PHASE_STITCH_EVENTS)
                }
                for seq in seqs:
                    if seq.seq_id in active_ids and seq.is_finished:
                        phase_stitch_profile.finish_request(
                            seq.seq_id,
                            tuple(seq.completion_token_ids),
                        )
            outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]       #output包含seq_id和已经生成的token列表
            token_deltas = {
                seq.seq_id: list(
                    seq.completion_token_ids[
                        completion_lengths_before[seq.seq_id]:
                    ]
                )
                for seq in seqs
            }
            timing_observation = self.scheduler.last_slo_observation()
            cohort_telemetry_collector = getattr(
                self,
                "_snapshot_slo_cohort_telemetry",
                None,
            )
            cohort_telemetry_snapshot = (
                cohort_telemetry_collector()
                if callable(cohort_telemetry_collector)
                else {
                    "decision": None,
                    "requests": [],
                }
            )
            cohort_execution_telemetry = getattr(
                self,
                "_last_slo_cohort_execution_telemetry",
                None,
            )
            scheduler_burst_summary = getattr(
                self.scheduler,
                "exact_greedy_decode_burst_summary",
                lambda: {},
            )()
            model_runner_burst_summary = getattr(
                self.model_runner,
                "exact_greedy_decode_burst_summary",
                lambda: {},
            )()
            scheduler_phase_stitch_summary = getattr(
                self.scheduler,
                "phase_stitch_summary",
                lambda: {},
            )()
            model_runner_phase_stitch_summary = getattr(
                self.model_runner,
                "phase_stitch_summary",
                lambda: {},
            )()
            self.last_step_observation = {
                "policy_branch": self.scheduler.last_policy_branch,
                "batch_kind": batch_kind,
                "is_prefill": bool(is_prefill),
                "do_sample": bool(do_sample),
                "speculative_schedule_generation": (
                    partition.schedule_generation
                ),
                "speculative_selected_seq_ids": list(
                    partition.selected_sequence_ids
                ),
                "speculative_suppressed_seq_ids": list(
                    partition.suppressed_sequence_ids
                ),
                "scheduled": scheduled_rows,
                "queue_before": queue_before,
                "queue_after": self.scheduler.observation_snapshot(),
                "new_completion_tokens_by_seq": token_deltas,
                "finished_seq_ids": [
                    seq.seq_id for seq in seqs if seq.is_finished
                ],
                "speculative_output_token_counts": (
                    speculative_output_token_counts
                ),
                "speculative_accepted_draft_token_counts": (
                    speculative_accepted_draft_token_counts
                ),
                "speculative_proposal_token_counts": (
                    speculative_proposal_token_counts
                ),
                "speculative_proposal_token_ids_by_seq": (
                    speculative_proposal_token_ids_by_seq
                ),
                "speculative_accepted_draft_token_ids_by_seq": (
                    speculative_accepted_draft_token_ids_by_seq
                ),
                "speculative_proposal_row_count": (
                    speculative_proposal_row_count
                ),
                "speculative_first_target_callback_count": (
                    speculative_first_target_callback_count
                ),
                "speculative_fixed_q_group_count": (
                    speculative_fixed_q_group_count
                ),
                "speculative_runtime_timing_ms": (
                    speculative_runtime_timing_ms
                ),
                "exact_greedy_decode_burst_attempted": (
                    exact_burst_attempted
                ),
                "exact_greedy_decode_burst_accepted": (
                    exact_burst_accepted
                ),
                "exact_greedy_decode_burst_width": exact_burst_width,
                "exact_greedy_decode_burst_lease_identity_sha256": (
                    exact_burst_lease_identity
                ),
                "exact_greedy_decode_burst_result_identity_sha256": (
                    exact_burst_result_identity
                ),
                "exact_greedy_decode_burst_graph_identity_sha256": (
                    exact_burst_graph_identity
                ),
                "exact_greedy_decode_burst_replay_count": (
                    exact_burst_replay_count
                ),
                "exact_greedy_decode_burst_token_d2h_calls": (
                    exact_burst_token_d2h_calls
                ),
                "exact_greedy_decode_burst_sampled_logit_d2h_calls": (
                    exact_burst_sampled_logit_d2h_calls
                ),
                "exact_greedy_decode_burst_sampled_logits": (
                    exact_burst_sampled_logits
                ),
                "exact_greedy_decode_burst_correctness_trace": (
                    exact_burst_correctness_trace
                ),
                "exact_greedy_decode_burst_host_visible_gap_ns": (
                    exact_burst_host_visible_gap_ns
                ),
                "exact_greedy_decode_burst_fallback_reason": (
                    exact_burst_fallback_reason
                ),
                "exact_greedy_decode_burst_quarantine_reason": (
                    model_runner_burst_summary.get(
                        "quarantine_reason"
                    )
                ),
                "exact_greedy_decode_burst_pending_lease_count": (
                    int(
                        scheduler_burst_summary.get(
                            "pending_leases",
                            0,
                        )
                    )
                ),
                "slo_cohort_decision_telemetry": (
                    cohort_telemetry_snapshot["decision"]
                ),
                "exact_greedy_cohort_burst_execution_telemetry": (
                    cohort_execution_telemetry.to_payload()
                    if cohort_execution_telemetry is not None
                    else None
                ),
                "slo_cohort_telemetry_error": getattr(
                    self,
                    "_last_slo_cohort_telemetry_error",
                    None,
                ),
                "slo_cohort_request_telemetry": (
                    cohort_telemetry_snapshot["requests"]
                ),
                "split_phase_attempted": split_phase_attempted,
                "split_phase_accepted": split_phase_accepted,
                "phase_stitch_attempted": phase_stitch_attempted,
                "phase_stitch_accepted": phase_stitch_accepted,
                "phase_stitch_parent_identity_sha256": (
                    phase_stitch_parent_identity
                ),
                "phase_stitch_source_identity_sha256": (
                    phase_stitch_source_identity
                ),
                "phase_stitch_prefill_replay_count": (
                    phase_stitch_prefill_replay_count
                ),
                "phase_stitch_decode_replay_count": (
                    phase_stitch_decode_replay_count
                ),
                "phase_stitch_target_model_forward_count": (
                    phase_stitch_target_forward_count
                ),
                "phase_stitch_scheduler_summary": (
                    scheduler_phase_stitch_summary
                ),
                "phase_stitch_model_runner_summary": (
                    model_runner_phase_stitch_summary
                ),
                "parent_lease_identity_sha256": (
                    phase_stitch_parent_identity
                    if phase_stitch_attempted
                    else split_parent_lease_identity
                ),
                "prefix_ticket_identity_sha256": (
                    split_prefix_ticket_identity
                ),
                "suffix_ticket_identity_sha256": (
                    split_suffix_ticket_identity
                ),
                "phase_published": (
                    phase_stitch_phase_published
                    if phase_stitch_attempted
                    else split_phase_published
                ),
                "phase_token_count": (
                    phase_stitch_phase_token_count
                    if phase_stitch_attempted
                    else split_phase_token_count
                ),
                "replay_count": (
                    phase_stitch_decode_replay_count
                    if phase_stitch_attempted
                    else (
                        exact_burst_replay_count
                        if split_phase_attempted
                        else 0
                    )
                ),
                "prefill_replay_count": (
                    phase_stitch_prefill_replay_count
                ),
                "prefix_d2h_calls": (
                    phase_stitch_prefix_d2h_calls
                    if phase_stitch_attempted
                    else split_prefix_d2h_calls
                ),
                "suffix_d2h_calls": (
                    phase_stitch_suffix_d2h_calls
                    if phase_stitch_attempted
                    else split_suffix_d2h_calls
                ),
                "prefix_d2h_bytes": (
                    phase_stitch_prefix_d2h_bytes
                    if phase_stitch_attempted
                    else split_prefix_d2h_bytes
                ),
                "suffix_d2h_bytes": (
                    phase_stitch_suffix_d2h_bytes
                    if phase_stitch_attempted
                    else split_suffix_d2h_bytes
                ),
                "prefix_wait_ns": (
                    phase_stitch_prefix_wait_ns
                    if phase_stitch_attempted
                    else split_prefix_wait_ns
                ),
                "suffix_wait_ns": split_suffix_wait_ns,
                "pending_suffix": (
                    phase_stitch_pending_suffix
                    if phase_stitch_attempted
                    else split_pending_suffix
                ),
                "scheduler_schedule_calls": 1,
                "fallback_reason": (
                    phase_stitch_fallback_reason
                    if phase_stitch_attempted
                    else (
                        exact_burst_fallback_reason
                        if split_phase_attempted
                        else None
                    )
                ),
                "memory": self.model_runner.memory_snapshot(),
                **timing_observation,
            }
            return outputs, num_tokens      #计算的是每个step的单次增量
        except BaseException as error:
            step_error = error
            raise
        finally:
            if step_trace is not None:
                command_rows = None
                telemetry_error = None
                try:
                    command_snapshot = (
                        self.model_runner
                        .command_timeline.snapshot()
                    )
                    command_rows = command_snapshot.get("rows")
                except BaseException as error:
                    telemetry_error = error
                finalized_step = None
                try:
                    finalized_step = (
                        step_timeline.finish_step(
                            step_trace,
                            error=step_error,
                            command_rows=command_rows,
                        )
                    )
                except BaseException as error:
                    if telemetry_error is None:
                        telemetry_error = error
                if finalized_step is not None:
                    timeline_observation = {
                        "identity": {
                            key: finalized_step[key]
                            for key in (
                                "engine_step_id",
                                "repeat_index",
                                "request_set_sha256",
                                "batch_kind",
                                "speculative_selected_sequence_ids_sha256",
                            )
                        },
                        "phases": finalized_step["phases"],
                        "status": finalized_step["status"],
                        "detail": finalized_step["detail"],
                        "conservation_status": finalized_step[
                            "conservation_status"
                        ],
                        "conservation_detail": finalized_step[
                            "conservation_detail"
                        ],
                    }
                    if step_error is not None:
                        self.last_step_observation = {
                            "command_timeline_step": (
                                timeline_observation
                            ),
                        }
                    elif isinstance(
                        getattr(
                            self,
                            "last_step_observation",
                            None,
                        ),
                        dict,
                    ):
                        self.last_step_observation[
                            "command_timeline_step"
                        ] = timeline_observation
                if step_error is None and telemetry_error is not None:
                    raise telemetry_error

    def is_finished(self):
        return (
            self.scheduler.is_finished()
            and getattr(
                self,
                "_phase_stitch_transaction",
                None,
            )
            is None
            and getattr(
                self,
                "_exact_burst_split_phase_transaction",
                None,
            )
            is None
        )

    def hybrid_state_release_event_count(self):
        events = getattr(
            self.scheduler,
            "_hybrid_state_release_events",
            None,
        )
        if events is None:
            raise RuntimeError(
                "Scheduler hybrid state release events are unavailable"
            )
        return len(events)

    def _can_use_cpp_fast_scheduler(self) -> bool:
        cpp_eng = getattr(self, "cpp_fast_engine", None)
        if cpp_eng is None:
            return False
        cfg = self.model_runner.config
        if not bool(getattr(cfg, "cpp_fast_scheduler", False)):
            return False
        if getattr(self, "speculative_runtime", None) is not None:
            return False
        if getattr(self, "hierarchical_parametric_cache", None) is not None:
            return False
        if getattr(self, "_slot_temporal_routers", None):
            return False
        if getattr(self.engine_step_timeline, "enabled", False):
            return False
        if getattr(self.phase_stitch_profile, "enabled", False):
            return False
        if getattr(self.scheduler, "chunked_prefill_enabled", False):
            return False
        if self.scheduler.waiting or self.scheduler.running or getattr(self.scheduler, "prefilling", None):
            return False
        return True

    def generate(
        self,
        prompts: list[str] | list[list[int]],               #输入提示：可以是字符串列表（未分词）也可以是token id列表（已分词）
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[int]:
        if self._can_use_cpp_fast_scheduler():
            return self.cpp_fast_engine.generate_fast(
                prompts,
                sampling_params,
                use_tqdm=use_tqdm,
            )
        if use_tqdm:
            pbar = tqdm(total = len(prompts), desc = "Generating", dynamic_ncols = True)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)    #保证每个prompt都有一组sampling_params
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        outputs = {}
        prefill_throughput = decode_throughput = 0.0
        while not self.is_finished():           #根据waiting和running队列是否为空判断
            t = perf_counter()                  #纳秒级别的高精度时间（自计算机启动经过的时间）
            output, num_tokens = self.step(
                completion_only=True
            )
            if use_tqdm:
                # prefill
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                # decode
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)  #为了区分decode和prefill 规定decode阶段的num_tokens都是-1 （decode每个step阶段都是生成1个token）
                pbar.set_postfix({
                    "prefill": f"{int(prefill_throughput)} tok/s",     #一次step的吞吐
                    "Decode": f"{int(decode_throughput)} tok/s"
                })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                if use_tqdm:
                    pbar.update(1)
        outputs = [outputs[seq_id] for seq_id in sorted(outputs)]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        if use_tqdm:
            pbar.close()
        return outputs

