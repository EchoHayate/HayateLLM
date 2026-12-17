#!/usr/bin/env python3
"""Dependency-light tests for the TP4 decode replay controller."""

from __future__ import annotations

import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import run_tp4_decode_replay as controller
from run_tp4_decode_replay import (
    MODEL_REVISION,
    ProductionAdapter,
    REMOTE_ROOT,
    _remote_driver_source,
    build_plan,
    main,
    monitor_and_run,
    run_attempt,
)


RUN_TAG = "20260831-qwen38-tp4-decode-replay-r1"


def _source(**overrides) -> dict:
    value = {
        "schema_version": "tinyllmforge.tp4-decode-replay-source.v1",
        "run_tag": RUN_TAG,
        "source_revision": "a" * 40,
        "source_tree_sha256": "b" * 64,
        "model_repository": "Qwen/Qwen3.8-27B",
        "model_revision": MODEL_REVISION,
    }
    value.update(overrides)
    return value


def _gpu(index: int, *, uuid=None, memory=0, utilization=0, processes=()):
    return {
        "gpu_index": index,
        "gpu_uuid": uuid or f"GPU-{index:04d}",
        "memory_used_mib": memory,
        "utilization_percent": utilization,
        "compute_processes": list(processes),
    }


def _plan(**overrides):
    arguments = {
        "run_tag": RUN_TAG,
        "source_identity": _source(),
        "selected_gpus": [_gpu(index) for index in range(4)],
        "admission_mode": "strict_clean",
    }
    arguments.update(overrides)
    return build_plan(**arguments)


def _expect_error(action, message: str) -> None:
    try:
        action()
    except (RuntimeError, ValueError) as exc:
        assert message in str(exc), str(exc)
    else:
        raise AssertionError(f"expected error containing {message!r}")


def test_plan_freezes_paths_model_and_four_clean_gpus():
    plan = _plan()
    approved = PurePosixPath(REMOTE_ROOT)
    assert plan["remote_root"].startswith(
        "/path/to/workspace/models"
    )
    assert "/tmp" not in plan["remote_root"]
    assert plan["selected_gpu_indices"] == [0, 1, 2, 3]
    assert plan["world_size"] == 4
    assert plan["model_revision"] == MODEL_REVISION
    assert plan["process_environment"]["PYTHONNOUSERSITE"] == "1"
    assert plan["process_environment"]["PYTHONPATH"] == (
        f"{plan['paths']['source_root']}:"
        f"{plan['paths']['source_root']}/tools"
    )
    assert plan["paths"]["capture_receipt_root"] == (
        f"{plan['paths']['attempt_root']}/runtime/"
        "capture-receipts"
    )
    assert all(
        PurePosixPath(value).is_relative_to(approved)
        for key, value in plan["paths"].items()
        if key.endswith("_root") or key.endswith("_path")
    )
    assert all(
        PurePosixPath(value).is_relative_to(
            PurePosixPath(plan["paths"]["attempt_root"])
        )
        for value in plan["environment"].values()
    )
    assert plan["execution_scope"] == "FULL"
    assert plan["case_ids"] == [
        row["case_id"] for row in controller.contract.build_case_matrix()
    ]


def test_plan_accepts_only_complete_explicit_smoke_pairs():
    plan = _plan(case_ids=(
        "Q1__r0__graph",
        "Q1__r0__eager",
    ))
    assert plan["execution_scope"] == "SMOKE_ONLY"
    assert plan["case_ids"] == [
        "Q1__r0__eager",
        "Q1__r0__graph",
    ]

    _expect_error(
        lambda: _plan(case_ids=("Q1__r0__eager",)),
        "complete eager/graph pairs",
    )


def test_plan_rejects_unclean_or_duplicate_gpu_identity():
    _expect_error(
        lambda: _plan(
            selected_gpus=[
                _gpu(0, processes=[{"pid": 9}]),
                _gpu(1),
                _gpu(2),
                _gpu(3),
            ]
        ),
        "four strict-clean GPUs",
    )
    _expect_error(
        lambda: _plan(selected_gpus=[
            _gpu(0, uuid="GPU-duplicate"),
            _gpu(1, uuid="GPU-duplicate"),
            _gpu(2),
            _gpu(3),
        ]),
        "duplicate GPU UUID",
    )


def test_plan_accepts_bounded_shared_capacity_as_diagnostic_only():
    baseline = [
        {
            "gpu_uuid": "GPU-0001",
            "pid": 101,
            "process_name": "foreign-a",
            "start_time_ticks": 9001,
            "used_memory_mib": 14_000,
        },
        {
            "gpu_uuid": "GPU-0005",
            "pid": 202,
            "process_name": "foreign-b",
            "start_time_ticks": 9002,
            "used_memory_mib": 18_500,
        },
    ]
    plan = _plan(
        admission_mode="shared_capacity",
        baseline_compute_processes=baseline,
        selected_gpus=[
            _gpu(0),
            _gpu(
                1,
                memory=14_382,
                processes=[{
                    "pid": 101,
                    "process_name": "foreign-a",
                    "used_memory_mib": 14_000,
                }],
            ),
            _gpu(
                5,
                memory=18_854,
                processes=[{
                    "pid": 202,
                    "process_name": "foreign-b",
                    "used_memory_mib": 18_500,
                }],
            ),
            _gpu(7),
        ],
    )

    assert plan["admission_mode"] == "shared_capacity"
    assert plan["claim_boundary"] == "DIAGNOSTIC_ONLY"
    assert plan["selected_gpu_indices"] == [0, 1, 5, 7]
    assert plan["baseline_compute_processes"] == baseline


def test_plan_rejects_shared_capacity_threshold_or_unknown_mode():
    _expect_error(
        lambda: _plan(
            admission_mode="shared_capacity",
            selected_gpus=[
                _gpu(0),
                _gpu(1, memory=20_481),
                _gpu(5),
                _gpu(7),
            ],
        ),
        "four shared-capacity GPUs",
    )
    _expect_error(
        lambda: _plan(
            admission_mode="shared_capacity",
            selected_gpus=[
                _gpu(0),
                _gpu(1, utilization=6),
                _gpu(5),
                _gpu(7),
            ],
        ),
        "four shared-capacity GPUs",
    )
    _expect_error(
        lambda: _plan(admission_mode="best_effort"),
        "admission mode",
    )


def test_plan_rejects_source_drift_and_unsafe_run_tag():
    _expect_error(
        lambda: _plan(
            source_identity=_source(run_tag="different-tag")
        ),
        "source identity",
    )
    _expect_error(
        lambda: _plan(run_tag="../escape"),
        "run tag",
    )


def test_plan_rejects_capture_receipt_root_outside_attempt():
    plan = _plan()
    plan["paths"]["capture_receipt_root"] = (
        f"{REMOTE_ROOT}/other-attempt/runtime/capture-receipts"
    )

    _expect_error(
        lambda: controller._validate_plan(plan),
        "plan remote path",
    )


class _Adapter:
    def __init__(
        self,
        *,
        fail_at=None,
        cleanup_error=None,
        source=None,
    ):
        self.events = []
        self.fail_at = fail_at
        self.cleanup_error = cleanup_error
        self.source = source or _source()

    def _event(self, name, result):
        self.events.append(name)
        if self.fail_at == name:
            raise RuntimeError(f"{name} failed")
        return result

    def freeze_source(self, plan):
        return self._event("source_freeze", self.source)

    def ssh_storage_preflight(self, plan, source):
        assert source == self.source
        return self._event(
            "ssh_storage_preflight",
            {
                "classification": "PASS",
                "attempt_exists": False,
                "remote_root": plan["remote_root"],
            },
        )

    def gpu_admission(self, plan, preflight):
        assert preflight["classification"] == "PASS"
        return self._event(
            "gpu_admission",
            {
                "classification": "READY",
                "admission_mode": plan["admission_mode"],
                "claim_boundary": plan["claim_boundary"],
                "selected_gpus": plan["selected_gpus"],
                "baseline_compute_processes": plan[
                    "baseline_compute_processes"
                ],
            },
        )

    def launch(self, plan, admission):
        assert admission["classification"] == "READY"
        return self._event("launch", {"owned_pids": [101, 102, 103, 104]})

    def wait(self, plan, launch):
        assert launch["owned_pids"]
        return self._event("wait", {"exit_code": 0})

    def download(self, plan, wait):
        assert wait["exit_code"] == 0
        return self._event("download", {"downloaded": True})

    def assemble(self, plan, download):
        assert download["downloaded"] is True
        return self._event(
            "assemble",
            {"classification": "GO_STAGE1_JUSTIFIED"},
        )

    def remote_verify(self, plan, assembled):
        assert assembled["classification"] == "GO_STAGE1_JUSTIFIED"
        return self._event(
            "remote_verify",
            {
                "classification": "GO_STAGE1_JUSTIFIED",
                "failed_gates": [],
                "verified_hashes": True,
                "producer_classification_matches": True,
                "summary_matches": True,
                "metrics": {},
            },
        )

    def write_remote_post_verification_manifest(
        self,
        plan,
        remote_verification,
    ):
        assert (
            remote_verification["classification"]
            == "GO_STAGE1_JUSTIFIED"
        )
        return self._event(
            "remote_post_verification_manifest",
            {"verified": True},
        )

    def local_verify(self, plan, assembled):
        assert assembled["classification"] == "GO_STAGE1_JUSTIFIED"
        return self._event(
            "local_frozen_source_verify",
            {
                "classification": "GO_STAGE1_JUSTIFIED",
                "failed_gates": [],
                "verified_hashes": True,
                "producer_classification_matches": True,
                "summary_matches": True,
                "metrics": {},
            },
        )

    def validate_cleanup(self, plan, launch):
        self.events.append("cleanup_validation")
        if self.cleanup_error is not None:
            raise RuntimeError(self.cleanup_error)
        return {"classification": "CLEAN"}


def test_run_attempt_enforces_the_frozen_operation_order():
    adapter = _Adapter()
    result = run_attempt(plan=_plan(), adapter=adapter)
    assert result["classification"] == "GO_STAGE1_JUSTIFIED"
    assert adapter.events == [
        "source_freeze",
        "ssh_storage_preflight",
        "gpu_admission",
        "launch",
        "wait",
        "download",
        "assemble",
        "remote_verify",
        "remote_post_verification_manifest",
        "local_frozen_source_verify",
        "cleanup_validation",
    ]


def test_cleanup_always_runs_and_preserves_original_failure():
    adapter = _Adapter(
        fail_at="wait",
        cleanup_error="cleanup also failed",
    )
    try:
        run_attempt(plan=_plan(), adapter=adapter)
    except RuntimeError as exc:
        assert str(exc) == "wait failed"
        assert exc.__cause__ is not None
        assert "cleanup also failed" in str(exc.__cause__)
    else:
        raise AssertionError("operation failure was swallowed")
    assert adapter.events[-1] == "cleanup_validation"


def test_cleanup_failure_overrides_an_otherwise_successful_run():
    adapter = _Adapter(cleanup_error="cleanup failed")
    _expect_error(
        lambda: run_attempt(plan=_plan(), adapter=adapter),
        "cleanup failed",
    )


def test_preflight_rejects_existing_tag_before_launch():
    adapter = _Adapter(fail_at="ssh_storage_preflight")
    _expect_error(
        lambda: run_attempt(plan=_plan(), adapter=adapter),
        "ssh_storage_preflight failed",
    )
    assert "launch" not in adapter.events


def test_run_attempt_rejects_a_verdict_without_verifier_evidence():
    class MissingEvidenceAdapter(_Adapter):
        def remote_verify(self, plan, assembled):
            return self._event(
                "remote_verify",
                {"classification": "GO_STAGE1_JUSTIFIED"},
            )

    adapter = MissingEvidenceAdapter()
    _expect_error(
        lambda: run_attempt(plan=_plan(), adapter=adapter),
        "verification receipt",
    )
    assert adapter.events[-1] == "cleanup_validation"


def test_monitor_and_run_launches_immediately_after_local_admission():
    adapter = _Adapter()
    monitor_calls = []

    result = monitor_and_run(
        run_tag=RUN_TAG,
        admission_mode="strict_clean",
        gpu_monitor=lambda: (
            monitor_calls.append("poll")
            or {
                "classification": "READY",
                "selected_gpus": [_gpu(index) for index in range(4)],
            }
        ),
        adapter=adapter,
    )

    assert result["classification"] == "GO_STAGE1_JUSTIFIED"
    assert monitor_calls == ["poll"]
    assert adapter.events[0] == "source_freeze"
    assert "launch" in adapter.events


def test_shared_attempt_is_always_reported_as_diagnostic_only():
    adapter = _Adapter()
    result = run_attempt(
        plan=_plan(admission_mode="shared_capacity"),
        adapter=adapter,
    )

    assert result["classification"] == "DIAGNOSTIC_ONLY"
    assert (
        result["diagnostic_gate_classification"]
        == "GO_STAGE1_JUSTIFIED"
    )
    assert (
        result["claim_boundary"]
        == "shared_capacity_not_formal_performance_evidence"
    )


def test_shared_admission_receipt_must_match_frozen_baseline_identity():
    plan = _plan(admission_mode="shared_capacity")
    _expect_error(
        lambda: controller._validate_admission(
            {
                "classification": "READY",
                "admission_mode": "shared_capacity",
                "claim_boundary": "DIAGNOSTIC_ONLY",
                "selected_gpus": plan["selected_gpus"],
                "baseline_compute_processes": [{
                    "gpu_uuid": "GPU-0000",
                    "pid": 999,
                    "process_name": "late-arrival",
                    "start_time_ticks": 9999,
                    "used_memory_mib": 1,
                }],
            },
            plan,
        ),
        "baseline process identity drift",
    )


def test_shared_admission_records_baseline_process_identity():
    selected = [
        _gpu(0),
        _gpu(
            1,
            memory=14_382,
            processes=[{
                "pid": 101,
                "process_name": "foreign-a",
                "used_memory_mib": 14_000,
            }],
        ),
        _gpu(5),
        _gpu(7),
    ]
    plan = _plan(
        admission_mode="shared_capacity",
        baseline_compute_processes=[{
            "gpu_uuid": "GPU-0001",
            "pid": 101,
            "process_name": "foreign-a",
            "start_time_ticks": 9001,
            "used_memory_mib": 14_000,
        }],
        selected_gpus=selected,
    )
    original = controller.query_remote_gpu_inventory
    controller.query_remote_gpu_inventory = lambda **kwargs: selected
    try:
        with tempfile.TemporaryDirectory() as directory:
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=Path(directory) / "attempt",
                kerberos_query=lambda **kwargs: {
                    "classification": "READY",
                },
            )
            adapter._query_process_start_times = lambda pids: {
                101: 9001,
            }
            receipt = adapter.gpu_admission(
                plan,
                {"classification": "PASS"},
            )
            persisted = json.loads(
                (
                    adapter.local_controller_root
                    / "shared_capacity_admission.json"
                ).read_text(encoding="utf-8")
            )
    finally:
        controller.query_remote_gpu_inventory = original

    assert receipt["admission_mode"] == "shared_capacity"
    assert receipt["claim_boundary"] == "DIAGNOSTIC_ONLY"
    assert persisted["baseline_compute_processes"] == [{
        "gpu_uuid": "GPU-0001",
        "pid": 101,
        "process_name": "foreign-a",
        "start_time_ticks": 9001,
        "used_memory_mib": 14_000,
    }]


def test_shared_admission_rejects_baseline_pid_reuse():
    selected = [
        _gpu(0),
        _gpu(
            1,
            memory=14_382,
            processes=[{
                "pid": 101,
                "process_name": "foreign-a",
                "used_memory_mib": 14_000,
            }],
        ),
        _gpu(5),
        _gpu(7),
    ]
    plan = _plan(
        admission_mode="shared_capacity",
        selected_gpus=selected,
        baseline_compute_processes=[{
            "gpu_uuid": "GPU-0001",
            "pid": 101,
            "process_name": "foreign-a",
            "start_time_ticks": 9001,
            "used_memory_mib": 14_000,
        }],
    )
    original = controller.query_remote_gpu_inventory
    controller.query_remote_gpu_inventory = lambda **kwargs: selected
    try:
        with tempfile.TemporaryDirectory() as directory:
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=Path(directory) / "attempt",
                kerberos_query=lambda **kwargs: {
                    "classification": "READY",
                },
            )
            adapter._query_process_start_times = lambda pids: {
                101: 9999,
            }
            _expect_error(
                lambda: adapter.gpu_admission(
                    plan,
                    {"classification": "PASS"},
                ),
                "baseline process identity changed",
            )
    finally:
        controller.query_remote_gpu_inventory = original


def test_shared_admission_rejects_new_process_since_monitor_selection():
    frozen = [_gpu(index) for index in (0, 1, 5, 7)]
    observed = [
        _gpu(0),
        _gpu(
            1,
            memory=512,
            processes=[{
                "pid": 101,
                "process_name": "late-arrival",
                "used_memory_mib": 500,
            }],
        ),
        _gpu(5),
        _gpu(7),
    ]
    original = controller.query_remote_gpu_inventory
    controller.query_remote_gpu_inventory = lambda **kwargs: observed
    try:
        with tempfile.TemporaryDirectory() as directory:
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=Path(directory) / "attempt",
                kerberos_query=lambda **kwargs: {
                    "classification": "READY",
                },
            )
            _expect_error(
                lambda: adapter.gpu_admission(
                    _plan(
                        admission_mode="shared_capacity",
                        selected_gpus=frozen,
                    ),
                    {"classification": "PASS"},
                ),
                "baseline process set changed",
            )
    finally:
        controller.query_remote_gpu_inventory = original


def test_shared_monitor_requires_four_samples_of_the_same_pid_identity():
    selected = [
        _gpu(0),
        _gpu(
            1,
            memory=14_382,
            processes=[{
                "pid": 101,
                "process_name": "foreign-a",
                "used_memory_mib": 14_000,
            }],
        ),
        _gpu(5),
        _gpu(7),
    ]
    identities = iter((
        {101: 9001},
        {101: 9002},
        {101: 9002},
        {101: 9002},
        {101: 9002},
    ))
    sleeps = []

    receipt = controller.wait_for_shared_capacity_gpus(
        query_inventory=lambda: selected,
        query_process_start_times=lambda pids: next(identities),
        timeout_s=120,
        poll_interval_s=15,
        sleep=sleeps.append,
        monotonic=lambda: 0.0,
    )

    assert receipt["classification"] == "READY"
    assert receipt["stable_samples"] == 4
    assert len(sleeps) == 4
    assert receipt["baseline_compute_processes"][0][
        "start_time_ticks"
    ] == 9002


def test_production_monitor_rechecks_kerberos_before_every_gpu_poll():
    class GuardedAdapter(_Adapter):
        def __init__(self):
            super().__init__()
            self.kerberos_checks = 0

        def _require_kerberos_window(self):
            self.kerberos_checks += 1
            return {"classification": "READY"}

    adapter = GuardedAdapter()
    gpu_queries = []
    original_monitor = controller.wait_for_strict_clean_gpus
    original_query = controller.query_remote_gpu_inventory
    controller.wait_for_strict_clean_gpus = lambda **kwargs: (
        kwargs["query_inventory"]()
        and kwargs["query_inventory"]()
        and {
            "classification": "READY",
            "selected_gpus": [_gpu(index) for index in range(4)],
        }
    )
    controller.query_remote_gpu_inventory = lambda **kwargs: (
        gpu_queries.append(kwargs) or [_gpu(index) for index in range(4)]
    )
    try:
        result = main(
            [
                "monitor-and-run",
                "--run-tag",
                RUN_TAG,
                "--admission-mode",
                "strict_clean",
            ],
            adapter_factory=lambda: adapter,
        )
    finally:
        controller.wait_for_strict_clean_gpus = original_monitor
        controller.query_remote_gpu_inventory = original_query

    assert result == 0
    assert adapter.kerberos_checks == 2
    assert len(gpu_queries) == 2
    assert "launch" in adapter.events


def test_plan_only_performs_no_gpu_query_or_remote_operation():
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "plan.json"
        return_code = main(
            [
                "plan-only",
                "--run-tag",
                RUN_TAG,
                "--output",
                str(output),
            ],
            source_identity_builder=lambda run_tag: _source(
                run_tag=run_tag
            ),
            gpu_monitor=lambda: (_ for _ in ()).throw(
                AssertionError("plan-only queried GPUs")
            ),
            adapter_factory=lambda: (_ for _ in ()).throw(
                AssertionError("plan-only created remote adapter")
            ),
        )
        payload = json.loads(output.read_text(encoding="utf-8"))
    assert return_code == 0
    assert payload["mode"] == "plan-only"
    assert payload["selected_gpu_indices"] == [0, 1, 2, 3]


def test_controller_supports_direct_script_execution():
    script = Path(__file__).with_name("run_tp4_decode_replay.py")
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_remote_upload_retries_transient_ssh_disconnect():
    calls = []
    sleeps = []
    results = iter((
        SimpleNamespace(
            returncode=255,
            stdout=b"",
            stderr=b"Connection closed by UNKNOWN port 65535",
        ),
        SimpleNamespace(returncode=0, stdout=b"", stderr=b""),
    ))

    def command_runner(arguments, **kwargs):
        calls.append((list(arguments), dict(kwargs)))
        return next(results)

    original_run = controller.subprocess.run
    original_sleep = controller.time.sleep
    controller.subprocess.run = command_runner
    controller.time.sleep = sleeps.append
    try:
        with tempfile.TemporaryDirectory() as directory:
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=Path(directory) / "attempt",
                local_command_runner=command_runner,
                retry_count=3,
            )
            adapter._upload_bytes(
                f"{REMOTE_ROOT}/{RUN_TAG}/raw/source.patch",
                b"payload",
            )
    finally:
        controller.subprocess.run = original_run
        controller.time.sleep = original_sleep

    assert len(calls) == 2
    assert all(call[1]["input"] == b"payload" for call in calls)
    assert sleeps == [1.0]


def test_source_staging_retries_transient_ssh_disconnect():
    popen_calls = []
    run_calls = []
    sleeps = []
    receiver_returncodes = iter((255, 0))
    receiver_errors = iter((
        b"Connection closed by UNKNOWN port 65535",
        b"",
    ))

    class Archive:
        def __init__(self):
            self.stdout = io.BytesIO(b"archive")
            self.stderr = io.BytesIO(b"")

        def wait(self):
            return 0

    def popen(arguments, **kwargs):
        popen_calls.append((list(arguments), dict(kwargs)))
        return Archive()

    def run(arguments, **kwargs):
        run_calls.append((list(arguments), dict(kwargs)))
        return SimpleNamespace(
            returncode=next(receiver_returncodes),
            stdout=b"",
            stderr=next(receiver_errors),
        )

    original_popen = controller.subprocess.Popen
    original_run = controller.subprocess.run
    original_sleep = controller.time.sleep
    controller.subprocess.Popen = popen
    controller.subprocess.run = run
    controller.time.sleep = sleeps.append
    try:
        with tempfile.TemporaryDirectory() as directory:
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=Path(directory) / "attempt",
                retry_count=3,
            )
            adapter._stage_source(_plan())
    finally:
        controller.subprocess.Popen = original_popen
        controller.subprocess.run = original_run
        controller.time.sleep = original_sleep

    assert len(popen_calls) == 2
    assert len(run_calls) == 2
    assert sleeps == [1.0]


def test_compact_evidence_download_retries_transient_ssh_disconnect():
    popen_calls = []
    run_calls = []
    sleeps = []
    sender_returncodes = iter((255, 0))
    sender_errors = iter((
        b"Connection closed by UNKNOWN port 65535",
        b"",
    ))

    class Sender:
        def __init__(self, returncode, stderr):
            self.stdout = io.BytesIO(b"archive")
            self.stderr = io.BytesIO(stderr)
            self._returncode = returncode

        def wait(self):
            return self._returncode

    def popen(arguments, **kwargs):
        popen_calls.append((list(arguments), dict(kwargs)))
        return Sender(next(sender_returncodes), next(sender_errors))

    def run(arguments, **kwargs):
        run_calls.append((list(arguments), dict(kwargs)))
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    original_popen = controller.subprocess.Popen
    original_run = controller.subprocess.run
    original_sleep = controller.time.sleep
    controller.subprocess.Popen = popen
    controller.subprocess.run = run
    controller.time.sleep = sleeps.append
    try:
        with tempfile.TemporaryDirectory() as directory:
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=Path(directory) / "attempt",
                retry_count=3,
            )
            adapter._download_archive(
                remote_root=f"{REMOTE_ROOT}/{RUN_TAG}/raw",
                names=("environment.json",),
                local_root=Path(directory) / "raw",
            )
    finally:
        controller.subprocess.Popen = original_popen
        controller.subprocess.run = original_run
        controller.time.sleep = original_sleep

    assert len(popen_calls) == 2
    assert len(run_calls) == 2
    assert sleeps == [1.0]


def test_final_bundle_upload_retries_transient_ssh_disconnect():
    popen_calls = []
    run_calls = []
    sleeps = []
    receiver_returncodes = iter((255, 0))
    receiver_errors = iter((
        b"Connection closed by UNKNOWN port 65535",
        b"",
    ))

    class Archive:
        def __init__(self):
            self.stdout = io.BytesIO(b"archive")
            self.stderr = io.BytesIO(b"")

        def wait(self):
            return 0

    def popen(arguments, **kwargs):
        popen_calls.append((list(arguments), dict(kwargs)))
        return Archive()

    def run(arguments, **kwargs):
        run_calls.append((list(arguments), dict(kwargs)))
        return SimpleNamespace(
            returncode=next(receiver_returncodes),
            stdout=b"",
            stderr=next(receiver_errors),
        )

    original_popen = controller.subprocess.Popen
    original_run = controller.subprocess.run
    original_sleep = controller.time.sleep
    controller.subprocess.Popen = popen
    controller.subprocess.run = run
    controller.time.sleep = sleeps.append
    try:
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory) / "attempt"
            (attempt / "final_bundle").mkdir(parents=True)
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=attempt,
                retry_count=3,
            )
            adapter._upload_bundle(_plan())
    finally:
        controller.subprocess.Popen = original_popen
        controller.subprocess.run = original_run
        controller.time.sleep = original_sleep

    assert len(popen_calls) == 2
    assert len(run_calls) == 2
    assert sleeps == [1.0]


def test_local_verifier_executes_from_the_frozen_source_revision():
    calls = []

    def command_runner(arguments, **kwargs):
        calls.append((list(arguments), dict(kwargs)))
        if arguments[:3] == ["git", "-C", str(
            Path(controller.__file__).resolve().parents[1]
        )]:
            assert arguments[3:6] == [
                "archive",
                "--format=tar",
                "a" * 40,
            ]
            return SimpleNamespace(
                returncode=0,
                stdout=b"frozen-archive",
                stderr=b"",
            )
        if arguments[:3] == ["tar", "-xf", "-"]:
            assert kwargs["input"] == b"frozen-archive"
            return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")
        assert arguments[0] == sys.executable
        assert arguments[1].endswith(
            "/tools/verify_tp4_decode_replay.py"
        )
        assert arguments[2:] == [
            "--bundle-root",
            str(adapter.local_bundle_root),
        ]
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "classification": "NO_GO_PERFORMANCE",
                "failed_gates": ["aggregate_output_throughput_ratio"],
            }),
            stderr="",
        )

    with tempfile.TemporaryDirectory() as directory:
        adapter = ProductionAdapter(
            run_tag=RUN_TAG,
            local_attempt_root=Path(directory) / "attempt",
            local_command_runner=command_runner,
        )
        adapter._source = _source()
        original = controller.verify_bundle
        controller.verify_bundle = lambda root: (_ for _ in ()).throw(
            AssertionError("mutable in-process verifier was used")
        )
        try:
            result = adapter.local_verify(_plan(), {})
        finally:
            controller.verify_bundle = original

    assert result["classification"] == "NO_GO_PERFORMANCE"
    assert len(calls) == 3


def test_remote_driver_never_reuses_a_dynamic_port_across_arms():
    source = _remote_driver_source()
    assert "used_ports = set()" in source
    assert "if port not in used_ports:" in source
    assert "used_ports.add(port)" in source
    assert 'environment["TINYVLLM_DIST_PORT"] = str(port)' in source
    assert (
        'environment["TINYVLLM_EXACT_GRAPH_CAPTURE_RECEIPT_ROOT"]'
        " = str(Path(capture_receipt_root) / case_id)"
        in source
    )
    assert "case_ids_json" in source
    assert "selected_case_ids = json.loads(case_ids_json)" in source
    assert (
        'if case["case_id"] in selected_case_ids'
        in source
    )


def test_remote_driver_isolates_every_arm_in_a_fresh_python_process():
    source = _remote_driver_source()
    compile(source, "<tp4-decode-replay-remote-driver>", "exec")
    assert "worker.run_pair(" not in source
    assert "subprocess.run(" in source
    assert "tp4_decode_replay_worker.py" in source
    assert 'case_results[case["arm"]] = result' in source


def test_remote_driver_streams_isolated_arm_logs_while_it_runs():
    source = _remote_driver_source()
    compile(source, "<tp4-decode-replay-remote-driver>", "exec")
    assert "stdout=stdout_handle" in source
    assert "stderr=stderr_handle" in source
    assert "capture_output=True" not in source


def test_kerberos_guard_covers_the_full_remote_command_window():
    requested_lifetimes = []

    def kerberos_query(**kwargs):
        requested_lifetimes.append(
            kwargs["minimum_lifetime_seconds"]
        )
        return {"classification": "READY"}

    with tempfile.TemporaryDirectory() as directory:
        adapter = ProductionAdapter(
            run_tag=RUN_TAG,
            local_attempt_root=Path(directory) / "attempt",
            command_timeout_s=21_600,
            kerberos_query=kerberos_query,
        )
        adapter._remote = lambda arguments: SimpleNamespace(
            returncode=0,
            stdout=json.dumps({
                "base_ready": True,
                "remote_root_safe": True,
                "attempt_exists": False,
                "model_ready": True,
                "model_revision_matches": True,
                "text_profile": {
                    "num_hidden_layers": 64,
                    "hidden_size": 5120,
                    "vocab_size": 248320,
                    "dtype": "bfloat16",
                },
            }),
            stderr="",
        )
        receipt = adapter.ssh_storage_preflight(
            _plan(),
            _source(),
        )

    assert receipt["classification"] == "PASS"
    assert requested_lifetimes == [22_500]


def test_failed_kerberos_preflight_is_persisted_as_incomplete():
    with tempfile.TemporaryDirectory() as directory:
        adapter = ProductionAdapter(
            run_tag=RUN_TAG,
            local_attempt_root=Path(directory) / "attempt",
            kerberos_query=lambda **kwargs: {
                "classification": "BLOCKED_KERBEROS_TTL",
                "reason": "ticket expired",
            },
        )
        receipt = adapter.ssh_storage_preflight(
            _plan(),
            _source(),
        )
        persisted = json.loads(
            (
                adapter.local_controller_root
                / "ssh_storage_preflight.json"
            ).read_text(encoding="utf-8")
        )

    assert receipt["classification"] == "INCOMPLETE"
    assert receipt["reason"] == "Kerberos TTL preflight failed"
    assert persisted == receipt


def test_prelaunch_cleanup_is_clean_when_no_owned_process_exists():
    with tempfile.TemporaryDirectory() as directory:
        adapter = ProductionAdapter(
            run_tag=RUN_TAG,
            local_attempt_root=Path(directory) / "attempt",
        )
        adapter._scan_exact_tag = lambda plan: []
        receipt = adapter.validate_cleanup(_plan(), None)
        persisted = json.loads(
            (
                adapter.local_controller_root / "cleanup.json"
            ).read_text(encoding="utf-8")
        )

    assert receipt["classification"] == "CLEAN"
    assert receipt["owned_children_remaining"] == []
    assert receipt["exact_tag_scans"] == [[], [], []]
    assert persisted == receipt


def test_exact_tag_scan_uses_attempt_root_for_cmdline_ownership():
    captured = []

    with tempfile.TemporaryDirectory() as directory:
        adapter = ProductionAdapter(
            run_tag=RUN_TAG,
            local_attempt_root=Path(directory) / "attempt",
        )

        def remote(arguments):
            captured.append(arguments)
            return SimpleNamespace(returncode=0, stdout="[]", stderr="")

        adapter._remote = remote
        assert adapter._scan_exact_tag(_plan()) == []

    script = captured[0][2]
    assert "'/environ'" in script
    assert "tag.encode()" in script
    assert "attempt_root=sys.argv[2]" in script
    assert (
        "attempt_root in command or tag_bytes in environment"
        in script
    )
    assert "tag in command or tag_bytes in environment" not in script
    assert captured[0][-2:] == [
        RUN_TAG,
        _plan()["paths"]["attempt_root"],
    ]


def test_readmission_rechecks_the_frozen_gpus_not_the_first_four_clean():
    planned = [_gpu(index) for index in range(4, 8)]
    plan = _plan(selected_gpus=planned)
    observed = [_gpu(0), *planned]
    kerberos_checks = []
    original = controller.query_remote_gpu_inventory
    controller.query_remote_gpu_inventory = lambda **kwargs: observed
    try:
        with tempfile.TemporaryDirectory() as directory:
            adapter = ProductionAdapter(
                run_tag=RUN_TAG,
                local_attempt_root=Path(directory) / "attempt",
                kerberos_query=lambda **kwargs: (
                    kerberos_checks.append(
                        kwargs["minimum_lifetime_seconds"]
                    )
                    or {"classification": "READY"}
                ),
            )
            receipt = adapter.gpu_admission(
                plan,
                {"classification": "PASS"},
            )
    finally:
        controller.query_remote_gpu_inventory = original

    assert [
        row["gpu_index"] for row in receipt["selected_gpus"]
    ] == [4, 5, 6, 7]
    assert kerberos_checks == [22_500]


def main_tests() -> None:
    tests = (
        test_plan_freezes_paths_model_and_four_clean_gpus,
        test_plan_rejects_unclean_or_duplicate_gpu_identity,
        test_plan_accepts_bounded_shared_capacity_as_diagnostic_only,
        test_plan_rejects_shared_capacity_threshold_or_unknown_mode,
        test_plan_rejects_source_drift_and_unsafe_run_tag,
        test_plan_rejects_capture_receipt_root_outside_attempt,
        test_run_attempt_enforces_the_frozen_operation_order,
        test_cleanup_always_runs_and_preserves_original_failure,
        test_cleanup_failure_overrides_an_otherwise_successful_run,
        test_preflight_rejects_existing_tag_before_launch,
        test_run_attempt_rejects_a_verdict_without_verifier_evidence,
        test_monitor_and_run_launches_immediately_after_local_admission,
        test_shared_attempt_is_always_reported_as_diagnostic_only,
        test_shared_admission_receipt_must_match_frozen_baseline_identity,
        test_shared_admission_records_baseline_process_identity,
        test_shared_admission_rejects_baseline_pid_reuse,
        test_shared_admission_rejects_new_process_since_monitor_selection,
        test_shared_monitor_requires_four_samples_of_the_same_pid_identity,
        test_production_monitor_rechecks_kerberos_before_every_gpu_poll,
        test_plan_only_performs_no_gpu_query_or_remote_operation,
        test_controller_supports_direct_script_execution,
        test_remote_upload_retries_transient_ssh_disconnect,
        test_compact_evidence_download_retries_transient_ssh_disconnect,
        test_final_bundle_upload_retries_transient_ssh_disconnect,
        test_local_verifier_executes_from_the_frozen_source_revision,
        test_remote_driver_never_reuses_a_dynamic_port_across_arms,
        test_kerberos_guard_covers_the_full_remote_command_window,
        test_failed_kerberos_preflight_is_persisted_as_incomplete,
        test_prelaunch_cleanup_is_clean_when_no_owned_process_exists,
        test_exact_tag_scan_uses_attempt_root_for_cmdline_ownership,
        test_readmission_rechecks_the_frozen_gpus_not_the_first_four_clean,
    )
    for test in tests:
        test()
    print(f"{len(tests)} passed")


if __name__ == "__main__":
    main_tests()
