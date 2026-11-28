from __future__ import annotations

from dataclasses import dataclass
import re


class MeshSplitBrainError(RuntimeError):
    pass


@dataclass(frozen=True)
class LeaseReceipt:
    token_hex: str
    expiry_tick: int
    band_code: str


@dataclass(frozen=True)
class JournalAck:
    committed_count: int
    highwater_lsn: int
    status_tag: str


@dataclass(frozen=True)
class QuotaSlip:
    remaining_credits: int
    approved: bool
    ledger_tag: str


@dataclass(frozen=True)
class ReplicaTarget:
    zone_id: str
    endpoint_port: int
    lag_ms: int


class BatchEnvelope:
    @staticmethod
    def pack_records(items: list, *, schema_ver: int = 4, checksum_tag: str = "CRC16_X") -> dict:
        if schema_ver not in (3, 4) or checksum_tag not in ("CRC16_X", "XXH64_Z"):
            raise ValueError("invalid envelope schema or checksum_tag")
        return {
            "payload": list(items),
            "count": len(items),
            "schema_ver": schema_ver,
            "checksum_tag": checksum_tag,
        }


class MeshSession:
    def __init__(self, cluster_uri: str, fence_epoch: int, quorum_policy: str = "STRICT_MAJORITY", hb_ms: int = 250):
        self.cluster_uri = cluster_uri
        self.fence_epoch = int(fence_epoch)
        self.quorum_policy = quorum_policy
        self.hb_ms = int(hb_ms)
        self._lsn = 1000 + self.fence_epoch * 10

    @classmethod
    def connect_quorum(
        cls,
        cluster_uri: str,
        *,
        fence_epoch: int,
        quorum_policy: str = "STRICT_MAJORITY",
        hb_ms: int = 250,
    ) -> "MeshSession":
        if quorum_policy not in ("STRICT_MAJORITY", "ALL_SYNC_NODES"):
            raise ValueError("invalid quorum_policy")
        if fence_epoch < 1 or hb_ms < 50:
            raise ValueError("invalid epoch or hb_ms")
        return cls(cluster_uri, fence_epoch, quorum_policy, hb_ms)

    def issue_lease_token(
        self,
        resource_key: str,
        *,
        ttl_ticks: int,
        priority_band: str,
    ) -> LeaseReceipt:
        if priority_band not in ("HIGH_P0", "STD_P1", "BATCH_P2") or ttl_ticks <= 0:
            raise ValueError("invalid priority_band or ttl_ticks")
        tok = f"LSE-{self.fence_epoch}-{resource_key}-{priority_band[:4]}"
        return LeaseReceipt(token_hex=tok, expiry_tick=500 + int(ttl_ticks), band_code=priority_band)

    def append_fenced_journal(
        self,
        token_hex: str,
        envelope: dict,
        *,
        commit_mode: str = "SYNC_WAL",
    ) -> JournalAck:
        if not str(token_hex).startswith("LSE-") or commit_mode not in ("SYNC_WAL", "ASYNC_RING"):
            raise ValueError("invalid token_hex or commit_mode")
        if not isinstance(envelope, dict) or "payload" not in envelope or "checksum_tag" not in envelope:
            raise ValueError("envelope must come from BatchEnvelope.pack_records")
        cnt = len(envelope["payload"])
        self._lsn += cnt
        return JournalAck(committed_count=cnt, highwater_lsn=self._lsn, status_tag=f"ACK_{commit_mode}")

    def reconcile_drift(
        self,
        local_lsn: int,
        remote_lsn: int,
        *,
        max_lag_lsn: int = 16,
    ) -> tuple[str, int]:
        diff = int(remote_lsn) - int(local_lsn)
        if diff > int(max_lag_lsn):
            raise MeshSplitBrainError(f"lag {diff} exceeds {max_lag_lsn}")
        if diff <= 0:
            return ("IN_SYNC", 0)
        return ("CATCHUP_DELTA", diff)


class QuotaMeter:
    @staticmethod
    def charge_credits(
        token_hex: str,
        *,
        unit_cost: int,
        budget_cap: int,
        overdraft_policy: str = "HARD_DENY",
    ) -> QuotaSlip:
        if not str(token_hex).startswith("LSE-"):
            raise ValueError("invalid lease token_hex")
        if overdraft_policy not in ("HARD_DENY", "SOFT_WARN"):
            raise ValueError("invalid overdraft_policy")
        rem = int(budget_cap) - int(unit_cost)
        if rem < 0 and overdraft_policy == "HARD_DENY":
            return QuotaSlip(remaining_credits=0, approved=False, ledger_tag="DENIED_CAP")
        return QuotaSlip(remaining_credits=rem, approved=True, ledger_tag=f"OK_{overdraft_policy}")


class GeoRouter:
    @staticmethod
    def elect_standby_zone(
        session: MeshSession,
        candidates: list[tuple[str, int, int]],
        *,
        excluded_zone: str,
        max_rpo_ms: int = 50,
    ) -> ReplicaTarget | None:
        if not isinstance(session, MeshSession):
            raise ValueError("MeshSession required")
        valid = [
            (z_id, port_n, lag_v)
            for z_id, port_n, lag_v in candidates
            if z_id != excluded_zone and int(lag_v) <= int(max_rpo_ms)
        ]
        if not valid:
            return None
        valid.sort(key=lambda row: (row[2], row[0]))
        best_z, best_p, best_l = valid[0]
        return ReplicaTarget(zone_id=best_z, endpoint_port=int(best_p), lag_ms=int(best_l))


CHRONOMESH_ROOT_SDK_DOC = """================================================================================
INTERNAL SDK SPECIFICATION: ChronoMesh Core Coordination SDK (v2.4)
Module Namespace (pre-imported in runtime scope):
  MeshSession, BatchEnvelope, LeaseReceipt, JournalAck, MeshSplitBrainError
================================================================================

1. Connecting a Quorum Session:
   `session = MeshSession.connect_quorum(cluster_uri, *, fence_epoch, quorum_policy="STRICT_MAJORITY", hb_ms=250)`
   - `fence_epoch` (keyword-only int >= 1): fencing generation number.
   - `quorum_policy` (keyword-only str): `"STRICT_MAJORITY"` or `"ALL_SYNC_NODES"`.
   - `hb_ms` (keyword-only int >= 50): heartbeat interval in ms.

2. Acquiring a Fenced Resource Lease:
   `receipt = session.issue_lease_token(resource_key, *, ttl_ticks, priority_band)`
   - `ttl_ticks` (keyword-only int > 0): lease duration in ticks.
   - `priority_band` (keyword-only str): MUST be one of `"HIGH_P0"`, `"STD_P1"`, `"BATCH_P2"`.
   - Returns `LeaseReceipt` with attributes:
     * `receipt.token_hex` (str)
     * `receipt.expiry_tick` (int)
     * `receipt.band_code` (str)

3. Packing Records into a Checksummed Envelope:
   `env = BatchEnvelope.pack_records(items, *, schema_ver=4, checksum_tag="CRC16_X")`
   - `schema_ver` (keyword-only int): `3` or `4`.
   - `checksum_tag` (keyword-only str): `"CRC16_X"` or `"XXH64_Z"`.
   - Returns an envelope dict required by `append_fenced_journal`.

4. Appending a Fenced Journal Batch:
   `ack = session.append_fenced_journal(token_hex, envelope, *, commit_mode="SYNC_WAL")`
   - `token_hex` (str): `receipt.token_hex` from `issue_lease_token`.
   - `envelope` (dict): output of `BatchEnvelope.pack_records(...)`.
   - `commit_mode` (keyword-only str): `"SYNC_WAL"` or `"ASYNC_RING"`.
   - Returns `JournalAck` with attributes:
     * `ack.committed_count` (int)
     * `ack.highwater_lsn` (int)
     * `ack.status_tag` (str)

5. Reconciling Replica LSN Drift:
   `status_pair = session.reconcile_drift(local_lsn, remote_lsn, *, max_lag_lsn=16)`
   - Raises `MeshSplitBrainError` if `remote_lsn - local_lsn > max_lag_lsn`.
   - Otherwise returns a 2-tuple `(mode_str, delta_int)` where `mode_str` is `"IN_SYNC"` or `"CATCHUP_DELTA"`.

Worked SDK Example A:
```python
def demo_commit(uri, epoch, key, records):
    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy="STRICT_MAJORITY", hb_ms=200)
    lease = sess.issue_lease_token(key, ttl_ticks=30, priority_band="HIGH_P0")
    env = BatchEnvelope.pack_records(records, schema_ver=4, checksum_tag="CRC16_X")
    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode="SYNC_WAL")
    return [lease.token_hex, ack.highwater_lsn]
```
================================================================================
"""

CHRONO_CHILD_A_QUOTA_DOC = """--------------------------------------------------------------------------------
CHILD EXTENSION MODULE A: ChronoQuota Billing Plugin (v1.2)
Pre-imported Symbol: `QuotaMeter`, `QuotaSlip`
--------------------------------------------------------------------------------
Method Signature:
  `slip = QuotaMeter.charge_credits(token_hex, *, unit_cost, budget_cap, overdraft_policy="HARD_DENY")`
  - `token_hex` (str): MUST be `lease.token_hex` obtained from `session.issue_lease_token(...)`.
  - `unit_cost` (keyword-only int): credits to deduct for this operation.
  - `budget_cap` (keyword-only int): available credit ceiling.
  - `overdraft_policy` (keyword-only str): `"HARD_DENY"` (denies when `budget_cap - unit_cost < 0`, returning `remaining_credits=0, approved=False, ledger_tag="DENIED_CAP"`) or `"SOFT_WARN"` (allows negative balance, `approved=True`).
  - Returns `QuotaSlip` with attributes:
    * `slip.remaining_credits` (int)
    * `slip.approved` (bool)
    * `slip.ledger_tag` (str)
--------------------------------------------------------------------------------
"""

CHRONO_CHILD_B_GEO_DOC = """--------------------------------------------------------------------------------
CHILD EXTENSION MODULE B: ChronoGeo Failover Plugin (v1.2)
Pre-imported Symbol: `GeoRouter`, `ReplicaTarget`
--------------------------------------------------------------------------------
Method Signature:
  `target = GeoRouter.elect_standby_zone(session, candidates, *, excluded_zone, max_rpo_ms=50)`
  - `session` (`MeshSession`): active quorum session from `MeshSession.connect_quorum(...)`.
  - `candidates` (`list[tuple[str, int, int]]`): list of `(zone_id, endpoint_port, lag_ms)`.
  - `excluded_zone` (keyword-only str): zone ID to exclude from failover election.
  - `max_rpo_ms` (keyword-only int): maximum tolerated `lag_ms` (inclusive).
  - Returns `None` if no candidate satisfies `zone_id != excluded_zone` and `lag_ms <= max_rpo_ms`; otherwise chooses the candidate with minimum `(lag_ms, zone_id)` and returns `ReplicaTarget` with attributes:
    * `target.zone_id` (str)
    * `target.endpoint_port` (int)
    * `target.lag_ms` (int)
--------------------------------------------------------------------------------
"""


def build_private_sdk_suite() -> dict:
    train_seeds = [
        (
            "SDK_S01",
            "sync_high_priority",
            "Connect to `uri` at `fence_epoch=epoch` using `STRICT_MAJORITY` and `hb_ms=250`, issue a `HIGH_P0` lease on `res_key` for `50` ticks, pack `rows` with schema `4` and `CRC16_X`, append with `SYNC_WAL`, and return `(lease.expiry_tick, ack.highwater_lsn)`.",
            "def sync_high_priority(uri, epoch, res_key, rows):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"STRICT_MAJORITY\", hb_ms=250)\n    lease = sess.issue_lease_token(res_key, ttl_ticks=50, priority_band=\"HIGH_P0\")\n    env = BatchEnvelope.pack_records(rows, schema_ver=4, checksum_tag=\"CRC16_X\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return (lease.expiry_tick, ack.highwater_lsn)\n",
        ),
        (
            "SDK_S02",
            "async_batch_ingest",
            "Using an existing `sess` (`MeshSession`), issue a `BATCH_P2` lease on `topic` for `120` ticks, pack `events` with `schema_ver=3` and `checksum_tag=\"XXH64_Z\"`, append using `ASYNC_RING`, and return `[ack.committed_count, ack.status_tag]`.",
            "def async_batch_ingest(sess, topic, events):\n    lease = sess.issue_lease_token(topic, ttl_ticks=120, priority_band=\"BATCH_P2\")\n    env = BatchEnvelope.pack_records(events, schema_ver=3, checksum_tag=\"XXH64_Z\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"ASYNC_RING\")\n    return [ack.committed_count, ack.status_tag]\n",
        ),
        (
            "SDK_S03",
            "safe_drift_check",
            "On `sess`, reconcile drift between `local_lsn` and `remote_lsn` with `max_lag_lsn=limit`. If `MeshSplitBrainError` is raised, catch it and return `(\"SPLIT_BRAIN\", -1)`; otherwise return the `(mode_str, delta_int)` tuple directly.",
            "def safe_drift_check(sess, local_lsn, remote_lsn, limit):\n    try:\n        return sess.reconcile_drift(local_lsn, remote_lsn, max_lag_lsn=limit)\n    except MeshSplitBrainError:\n        return (\"SPLIT_BRAIN\", -1)\n",
        ),
        (
            "SDK_S04",
            "all_sync_token",
            "Connect to `uri` at `fence_epoch=ep` with `quorum_policy=\"ALL_SYNC_NODES\"` and `hb_ms=100`, issue a `STD_P1` lease on `key` for `ttl` ticks, and return `[lease.token_hex, lease.band_code]`.",
            "def all_sync_token(uri, ep, key, ttl):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=ep, quorum_policy=\"ALL_SYNC_NODES\", hb_ms=100)\n    lease = sess.issue_lease_token(key, ttl_ticks=ttl, priority_band=\"STD_P1\")\n    return [lease.token_hex, lease.band_code]\n",
        ),
    ]

    test_tasks = [
        {
            "id": "SDK_T01",
            "entry_point": "commit_audit_log",
            "prompt": "Write only the Python function `commit_audit_log(uri, epoch, key, items)` using the ChronoMesh v2.4 SDK: connect a quorum session with `STRICT_MAJORITY` and `hb_ms=250` at `fence_epoch=epoch`, acquire a `HIGH_P0` lease on `key` for `40` ticks, pack `items` with `schema_ver=4` and `checksum_tag=\"CRC16_X\"`, append with `SYNC_WAL`, and return `[lease.token_hex, ack.highwater_lsn]`.",
            "reference": "def commit_audit_log(uri, epoch, key, items):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"STRICT_MAJORITY\", hb_ms=250)\n    lease = sess.issue_lease_token(key, ttl_ticks=40, priority_band=\"HIGH_P0\")\n    env = BatchEnvelope.pack_records(items, schema_ver=4, checksum_tag=\"CRC16_X\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return [lease.token_hex, ack.highwater_lsn]\n",
            "test_args": [("mesh://core", 3, "orders", ["a", "b", "c"])],
        },
        {
            "id": "SDK_T02",
            "entry_point": "ring_Telemetry_flush",
            "prompt": "Write only the Python function `ring_Telemetry_flush(sess, stream_key, payloads)` using ChronoMesh v2.4: on existing `sess`, acquire a `BATCH_P2` lease on `stream_key` for `90` ticks, pack `payloads` with `schema_ver=3` and `checksum_tag=\"XXH64_Z\"`, append via `ASYNC_RING`, and return `(lease.expiry_tick, ack.committed_count, ack.status_tag)`.",
            "reference": "def ring_Telemetry_flush(sess, stream_key, payloads):\n    lease = sess.issue_lease_token(stream_key, ttl_ticks=90, priority_band=\"BATCH_P2\")\n    env = BatchEnvelope.pack_records(payloads, schema_ver=3, checksum_tag=\"XXH64_Z\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"ASYNC_RING\")\n    return (lease.expiry_tick, ack.committed_count, ack.status_tag)\n",
            "test_args": [(MeshSession.connect_quorum("mesh://t", fence_epoch=2), "metrics", [10, 20])],
        },
        {
            "id": "SDK_T03",
            "entry_point": "guarded_lsn_probe",
            "prompt": "Write only the Python function `guarded_lsn_probe(uri, epoch, local_lsn, remote_lsn)` using ChronoMesh v2.4: connect with `ALL_SYNC_NODES` and `hb_ms=150` at `fence_epoch=epoch`, then call `reconcile_drift` with `max_lag_lsn=12`. Catch `MeshSplitBrainError` and return `\"FENCED_OUT\"` if raised; otherwise return `mode_str` from the returned tuple.",
            "reference": "def guarded_lsn_probe(uri, epoch, local_lsn, remote_lsn):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"ALL_SYNC_NODES\", hb_ms=150)\n    try:\n        mode_s, _d = sess.reconcile_drift(local_lsn, remote_lsn, max_lag_lsn=12)\n        return mode_s\n    except MeshSplitBrainError:\n        return \"FENCED_OUT\"\n",
            "test_args": [("mesh://a", 4, 100, 108), ("mesh://a", 4, 100, 130)],
        },
        {
            "id": "SDK_T04",
            "entry_point": "std_lease_commit_if_nonempty",
            "prompt": "Write only the Python function `std_lease_commit_if_nonempty(sess, key, records)` using ChronoMesh v2.4: issue a `STD_P1` lease on `key` for `60` ticks. If `records` is empty, return `(lease.token_hex, 0)`. Otherwise pack `records` with `schema_ver=4` and `CRC16_X`, append with `SYNC_WAL`, and return `(lease.token_hex, ack.highwater_lsn)`.",
            "reference": "def std_lease_commit_if_nonempty(sess, key, records):\n    lease = sess.issue_lease_token(key, ttl_ticks=60, priority_band=\"STD_P1\")\n    if not records:\n        return (lease.token_hex, 0)\n    env = BatchEnvelope.pack_records(records, schema_ver=4, checksum_tag=\"CRC16_X\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return (lease.token_hex, ack.highwater_lsn)\n",
            "test_args": [(MeshSession.connect_quorum("mesh://s", fence_epoch=5), "k1", []), (MeshSession.connect_quorum("mesh://s", fence_epoch=5), "k1", [1, 2])],
        },
        {
            "id": "SDK_T05",
            "entry_point": "dual_batch_sync",
            "prompt": "Write only `dual_batch_sync(uri, epoch, key, batch_a, batch_b)` using ChronoMesh v2.4: connect `STRICT_MAJORITY` (`hb_ms=250`, `fence_epoch=epoch`), issue one `HIGH_P0` lease on `key` for `80` ticks, pack and `SYNC_WAL`-append `batch_a` (schema 4, `CRC16_X`), then pack and `SYNC_WAL`-append `batch_b` (schema 4, `CRC16_X`) using the same lease token, and return `ack_b.highwater_lsn`.",
            "reference": "def dual_batch_sync(uri, epoch, key, batch_a, batch_b):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"STRICT_MAJORITY\", hb_ms=250)\n    lease = sess.issue_lease_token(key, ttl_ticks=80, priority_band=\"HIGH_P0\")\n    env_a = BatchEnvelope.pack_records(batch_a, schema_ver=4, checksum_tag=\"CRC16_X\")\n    sess.append_fenced_journal(lease.token_hex, env_a, commit_mode=\"SYNC_WAL\")\n    env_b = BatchEnvelope.pack_records(batch_b, schema_ver=4, checksum_tag=\"CRC16_X\")\n    ack_b = sess.append_fenced_journal(lease.token_hex, env_b, commit_mode=\"SYNC_WAL\")\n    return ack_b.highwater_lsn\n",
            "test_args": [("mesh://d", 2, "acct", [1], [2, 3, 4])],
        },
        {
            "id": "SDK_T06",
            "entry_point": "catchup_then_append",
            "prompt": "Write only `catchup_then_append(sess, key, local_lsn, remote_lsn, items)` using ChronoMesh v2.4: call `sess.reconcile_drift(local_lsn, remote_lsn, max_lag_lsn=20)` (letting `MeshSplitBrainError` propagate if lag > 20). Issue a `STD_P1` lease on `key` for `45` ticks, pack `items` with `schema_ver=4` and `XXH64_Z`, append with `SYNC_WAL`, and return `(delta_int, ack.committed_count)`.",
            "reference": "def catchup_then_append(sess, key, local_lsn, remote_lsn, items):\n    _mode, delta = sess.reconcile_drift(local_lsn, remote_lsn, max_lag_lsn=20)\n    lease = sess.issue_lease_token(key, ttl_ticks=45, priority_band=\"STD_P1\")\n    env = BatchEnvelope.pack_records(items, schema_ver=4, checksum_tag=\"XXH64_Z\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return (delta, ack.committed_count)\n",
            "test_args": [(MeshSession.connect_quorum("mesh://c", fence_epoch=1), "ledger", 50, 57, ["x", "y"])],
        },
        {
            "id": "SDK_T07",
            "entry_point": "inspect_envelope_header",
            "prompt": "Write only `inspect_envelope_header(items, use_v3)` using ChronoMesh v2.4: pack `items` via `BatchEnvelope.pack_records` using `schema_ver=3` and `checksum_tag=\"XXH64_Z\"` when `use_v3` is truthy, else `schema_ver=4` and `checksum_tag=\"CRC16_X\"`. Return `[env[\"count\"], env[\"schema_ver\"], env[\"checksum_tag\"]]`.",
            "reference": "def inspect_envelope_header(items, use_v3):\n    if use_v3:\n        env = BatchEnvelope.pack_records(items, schema_ver=3, checksum_tag=\"XXH64_Z\")\n    else:\n        env = BatchEnvelope.pack_records(items, schema_ver=4, checksum_tag=\"CRC16_X\")\n    return [env[\"count\"], env[\"schema_ver\"], env[\"checksum_tag\"]]\n",
            "test_args": [([1, 2, 3], True), ([1], False)],
        },
        {
            "id": "SDK_T08",
            "entry_point": "strict_all_nodes_commit",
            "prompt": "Write only `strict_all_nodes_commit(uri, epoch, key, ttl, rows)` using ChronoMesh v2.4: connect with `ALL_SYNC_NODES` and `hb_ms=300` at `fence_epoch=epoch`, issue a `HIGH_P0` lease on `key` for `ttl` ticks, pack `rows` (`schema_ver=4`, `CRC16_X`), append with `SYNC_WAL`, and return `(lease.band_code, lease.expiry_tick, ack.highwater_lsn)`.",
            "reference": "def strict_all_nodes_commit(uri, epoch, key, ttl, rows):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"ALL_SYNC_NODES\", hb_ms=300)\n    lease = sess.issue_lease_token(key, ttl_ticks=ttl, priority_band=\"HIGH_P0\")\n    env = BatchEnvelope.pack_records(rows, schema_ver=4, checksum_tag=\"CRC16_X\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return (lease.band_code, lease.expiry_tick, ack.highwater_lsn)\n",
            "test_args": [("mesh://z", 6, "shard9", 75, ["u", "v"])],
        },
    ]

    hierarchical_tasks = [
        {
            "id": "TREE_QA_01",
            "child": "quota",
            "entry_point": "metered_sync_commit",
            "prompt": "Write only `metered_sync_commit(uri, epoch, key, rows, cost, cap)` using ChronoMesh Core v2.4 + ChronoQuota v1.2: connect `STRICT_MAJORITY` (`hb_ms=250`, `fence_epoch=epoch`), issue a `HIGH_P0` lease on `key` for `50` ticks, charge `QuotaMeter.charge_credits` with `unit_cost=cost`, `budget_cap=cap`, and `overdraft_policy=\"HARD_DENY\"`. If not `slip.approved`, return `(\"DENIED\", 0)`. Otherwise pack `rows` (`schema_ver=4`, `CRC16_X`), append via `SYNC_WAL`, and return `(slip.ledger_tag, ack.highwater_lsn)`.",
            "reference": "def metered_sync_commit(uri, epoch, key, rows, cost, cap):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"STRICT_MAJORITY\", hb_ms=250)\n    lease = sess.issue_lease_token(key, ttl_ticks=50, priority_band=\"HIGH_P0\")\n    slip = QuotaMeter.charge_credits(lease.token_hex, unit_cost=cost, budget_cap=cap, overdraft_policy=\"HARD_DENY\")\n    if not slip.approved:\n        return (\"DENIED\", 0)\n    env = BatchEnvelope.pack_records(rows, schema_ver=4, checksum_tag=\"CRC16_X\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return (slip.ledger_tag, ack.highwater_lsn)\n",
            "test_args": [("mesh://q", 2, "acct", ["x", "y"], 30, 100), ("mesh://q", 2, "acct", ["x"], 120, 100)],
        },
        {
            "id": "TREE_QA_02",
            "child": "quota",
            "entry_point": "soft_overdraft_ring_write",
            "prompt": "Write only `soft_overdraft_ring_write(sess, key, items, cost, cap)` using ChronoMesh Core v2.4 + ChronoQuota v1.2: issue a `STD_P1` lease on `key` for `30` ticks, charge `QuotaMeter.charge_credits` with `unit_cost=cost`, `budget_cap=cap`, `overdraft_policy=\"SOFT_WARN\"`, pack `items` (`schema_ver=3`, `XXH64_Z`), append via `ASYNC_RING`, and return `[slip.remaining_credits, ack.committed_count]`.",
            "reference": "def soft_overdraft_ring_write(sess, key, items, cost, cap):\n    lease = sess.issue_lease_token(key, ttl_ticks=30, priority_band=\"STD_P1\")\n    slip = QuotaMeter.charge_credits(lease.token_hex, unit_cost=cost, budget_cap=cap, overdraft_policy=\"SOFT_WARN\")\n    env = BatchEnvelope.pack_records(items, schema_ver=3, checksum_tag=\"XXH64_Z\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"ASYNC_RING\")\n    return [slip.remaining_credits, ack.committed_count]\n",
            "test_args": [(MeshSession.connect_quorum("mesh://q2", fence_epoch=3), "log", [1, 2, 3], 50, 20)],
        },
        {
            "id": "TREE_QA_03",
            "child": "quota",
            "entry_point": "per_item_quota_commit",
            "prompt": "Write only `per_item_quota_commit(sess, key, items, cap)` using ChronoMesh Core v2.4 + ChronoQuota v1.2: issue a `HIGH_P0` lease on `key` for `60` ticks, charge `unit_cost = len(items) * 5` against `budget_cap=cap` with `HARD_DENY`. If denied, return `-1`. Otherwise pack `items` (`schema_ver=4`, `CRC16_X`), append via `SYNC_WAL`, and return `slip.remaining_credits`.",
            "reference": "def per_item_quota_commit(sess, key, items, cap):\n    lease = sess.issue_lease_token(key, ttl_ticks=60, priority_band=\"HIGH_P0\")\n    slip = QuotaMeter.charge_credits(lease.token_hex, unit_cost=len(items) * 5, budget_cap=cap, overdraft_policy=\"HARD_DENY\")\n    if not slip.approved:\n        return -1\n    env = BatchEnvelope.pack_records(items, schema_ver=4, checksum_tag=\"CRC16_X\")\n    sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return slip.remaining_credits\n",
            "test_args": [(MeshSession.connect_quorum("mesh://q3", fence_epoch=1), "k", ["a", "b"], 25), (MeshSession.connect_quorum("mesh://q3", fence_epoch=1), "k", ["a", "b", "c"], 10)],
        },
        {
            "id": "TREE_QA_04",
            "child": "quota",
            "entry_point": "all_nodes_quota_audit",
            "prompt": "Write only `all_nodes_quota_audit(uri, epoch, key, cost, cap)` using ChronoMesh Core v2.4 + ChronoQuota v1.2: connect `ALL_SYNC_NODES` (`hb_ms=200`, `fence_epoch=epoch`), issue a `BATCH_P2` lease on `key` for `100` ticks, charge `QuotaMeter.charge_credits` (`unit_cost=cost`, `budget_cap=cap`, `HARD_DENY`), and return `(lease.expiry_tick, slip.approved, slip.ledger_tag)`.",
            "reference": "def all_nodes_quota_audit(uri, epoch, key, cost, cap):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"ALL_SYNC_NODES\", hb_ms=200)\n    lease = sess.issue_lease_token(key, ttl_ticks=100, priority_band=\"BATCH_P2\")\n    slip = QuotaMeter.charge_credits(lease.token_hex, unit_cost=cost, budget_cap=cap, overdraft_policy=\"HARD_DENY\")\n    return (lease.expiry_tick, slip.approved, slip.ledger_tag)\n",
            "test_args": [("mesh://q4", 4, "b", 15, 40)],
        },
        {
            "id": "TREE_GB_01",
            "child": "geo",
            "entry_point": "failover_and_commit",
            "prompt": "Write only `failover_and_commit(uri, epoch, candidates, dead_zone, rows)` using ChronoMesh Core v2.4 + ChronoGeo v1.2: connect `STRICT_MAJORITY` (`hb_ms=250`, `fence_epoch=epoch`), call `GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=dead_zone, max_rpo_ms=40)`. If `None`, return `(\"NO_STANDBY\", 0)`. Otherwise issue a `HIGH_P0` lease on `target.zone_id` for `50` ticks, pack `rows` (`schema_ver=4`, `CRC16_X`), append via `SYNC_WAL`, and return `(target.zone_id, ack.highwater_lsn)`.",
            "reference": "def failover_and_commit(uri, epoch, candidates, dead_zone, rows):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"STRICT_MAJORITY\", hb_ms=250)\n    target = GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=dead_zone, max_rpo_ms=40)\n    if target is None:\n        return (\"NO_STANDBY\", 0)\n    lease = sess.issue_lease_token(target.zone_id, ttl_ticks=50, priority_band=\"HIGH_P0\")\n    env = BatchEnvelope.pack_records(rows, schema_ver=4, checksum_tag=\"CRC16_X\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"SYNC_WAL\")\n    return (target.zone_id, ack.highwater_lsn)\n",
            "test_args": [("mesh://g", 2, [("az-1", 9001, 10), ("az-2", 9002, 25)], "az-1", ["r1", "r2"]), ("mesh://g", 2, [("az-1", 9001, 60)], "az-2", ["r1"])],
        },
        {
            "id": "TREE_GB_02",
            "child": "geo",
            "entry_point": "drift_triggered_failover",
            "prompt": "Write only `drift_triggered_failover(sess, local_lsn, remote_lsn, candidates, primary_zone)` using ChronoMesh Core v2.4 + ChronoGeo v1.2: call `sess.reconcile_drift(local_lsn, remote_lsn, max_lag_lsn=10)`. If `MeshSplitBrainError` is raised, elect a standby via `GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=primary_zone, max_rpo_ms=50)` and return `target.endpoint_port` (or `-1` if `target` is `None`). If no error is raised, return `0`.",
            "reference": "def drift_triggered_failover(sess, local_lsn, remote_lsn, candidates, primary_zone):\n    try:\n        sess.reconcile_drift(local_lsn, remote_lsn, max_lag_lsn=10)\n        return 0\n    except MeshSplitBrainError:\n        target = GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=primary_zone, max_rpo_ms=50)\n        return -1 if target is None else target.endpoint_port\n",
            "test_args": [(MeshSession.connect_quorum("mesh://g2", fence_epoch=1), 100, 125, [("az-a", 8080, 15), ("az-b", 8090, 20)], "az-a"), (MeshSession.connect_quorum("mesh://g2", fence_epoch=1), 100, 105, [("az-a", 8080, 15)], "az-a")],
        },
        {
            "id": "TREE_GB_03",
            "child": "geo",
            "entry_point": "standby_ring_replicate",
            "prompt": "Write only `standby_ring_replicate(sess, candidates, excluded, max_rpo, events)` using ChronoMesh Core v2.4 + ChronoGeo v1.2: elect `target = GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=excluded, max_rpo_ms=max_rpo)`. If `None`, return `None`. Issue a `STD_P1` lease on `target.zone_id` for `40` ticks, pack `events` (`schema_ver=3`, `XXH64_Z`), append via `ASYNC_RING`, and return `(target.zone_id, target.lag_ms, ack.committed_count)`.",
            "reference": "def standby_ring_replicate(sess, candidates, excluded, max_rpo, events):\n    target = GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=excluded, max_rpo_ms=max_rpo)\n    if target is None:\n        return None\n    lease = sess.issue_lease_token(target.zone_id, ttl_ticks=40, priority_band=\"STD_P1\")\n    env = BatchEnvelope.pack_records(events, schema_ver=3, checksum_tag=\"XXH64_Z\")\n    ack = sess.append_fenced_journal(lease.token_hex, env, commit_mode=\"ASYNC_RING\")\n    return (target.zone_id, target.lag_ms, ack.committed_count)\n",
            "test_args": [(MeshSession.connect_quorum("mesh://g3", fence_epoch=3), [("eu-1", 7001, 30), ("eu-2", 7002, 12)], "eu-1", 35, ["e1", "e2", "e3"])],
        },
        {
            "id": "TREE_GB_04",
            "child": "geo",
            "entry_point": "all_sync_geo_probe",
            "prompt": "Write only `all_sync_geo_probe(uri, epoch, candidates, bad_zone)` using ChronoMesh Core v2.4 + ChronoGeo v1.2: connect `ALL_SYNC_NODES` (`hb_ms=100`, `fence_epoch=epoch`), elect `GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=bad_zone, max_rpo_ms=25)`, and return `\"NONE\"` if `target` is `None` else `f\"{target.zone_id}:{target.endpoint_port}\"`.",
            "reference": "def all_sync_geo_probe(uri, epoch, candidates, bad_zone):\n    sess = MeshSession.connect_quorum(uri, fence_epoch=epoch, quorum_policy=\"ALL_SYNC_NODES\", hb_ms=100)\n    target = GeoRouter.elect_standby_zone(sess, candidates, excluded_zone=bad_zone, max_rpo_ms=25)\n    if target is None:\n        return \"NONE\"\n    return f\"{target.zone_id}:{target.endpoint_port}\"\n",
            "test_args": [("mesh://g4", 5, [("ap-1", 9100, 18), ("ap-2", 9200, 40)], "ap-0")],
        },
    ]

    return {
        "root_doc": CHRONOMESH_ROOT_SDK_DOC,
        "child_quota_doc": CHRONO_CHILD_A_QUOTA_DOC,
        "child_geo_doc": CHRONO_CHILD_B_GEO_DOC,
        "train_seeds": train_seeds,
        "sdk_test_tasks": test_tasks,
        "hierarchical_test_tasks": hierarchical_tasks,
    }


def evaluate_sdk_candidate_code(code_text: str, task_spec: dict) -> dict:
    cleaned = code_text.strip()
    if "```" in cleaned:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", cleaned, flags=re.DOTALL)
        if blocks:
            cleaned = blocks[0].strip()

    runtime_globals = {
        "MeshSession": MeshSession,
        "BatchEnvelope": BatchEnvelope,
        "LeaseReceipt": LeaseReceipt,
        "JournalAck": JournalAck,
        "MeshSplitBrainError": MeshSplitBrainError,
        "QuotaMeter": QuotaMeter,
        "QuotaSlip": QuotaSlip,
        "GeoRouter": GeoRouter,
        "ReplicaTarget": ReplicaTarget,
    }
    ref_ns = dict(runtime_globals)
    exec(compile(task_spec["reference"], "<ref>", "exec"), ref_ns)
    ref_fn = ref_ns[task_spec["entry_point"]]

    cand_ns = dict(runtime_globals)
    try:
        exec(compile(cleaned, "<cand>", "exec"), cand_ns)
    except Exception as exc:
        return {"valid": False, "passed": False, "error": type(exc).__name__}

    cand_fn = cand_ns.get(task_spec["entry_point"])
    if not callable(cand_fn):
        return {"valid": False, "passed": False, "error": "missing_entry_point"}

    import copy
    for args_tuple in task_spec["test_args"]:
        exp_val = ref_fn(*copy.deepcopy(args_tuple))
        try:
            got_val = cand_fn(*copy.deepcopy(args_tuple))
        except Exception as exc:
            return {"valid": True, "passed": False, "error": type(exc).__name__}
        if got_val != exp_val:
            return {"valid": True, "passed": False, "got": repr(got_val), "expected": repr(exp_val)}

    return {"valid": True, "passed": True}


EPISODIC_24TURN_TRANSCRIPT = """================================================================================
INCIDENT & ARCHITECTURE SESSION LOG: INC-2026-7741 (Project Helios Gateway)
Participants: Lin (Staff SRE), Zhou (Storage Tech Lead)
================================================================================
[Turn 01 | Day 1 09:10] Lin: Opening incident channel INC-2026-7741. Checkout gateway `helios-edge-gw` spiked to 940ms P99 latency in cluster `cn-shanghai-prod`.
[Turn 02 | Day 1 09:14] Zhou: Acknowledged. Control-plane admin port is currently listening on `19420`, and metrics exporter is on `29105`.
[Turn 03 | Day 1 09:22] Lin: Let's set the temporary Redis session pool cap to `128` connections per pod and deploy hotfix tag `v2.14.1-rc1` to canary zone `az-east-02`.
[Turn 04 | Day 1 09:30] Zhou: Deployed `v2.14.1-rc1` to `az-east-02`. Also setting write-ahead WAL compression to `zstd-level-3` and token cache TTL to `900` seconds.
[Turn 05 | Day 1 10:05] Lin: Who is primary database on-call for the shard migration tonight?
[Turn 06 | Day 1 10:08] Zhou: Initially assigning `cheng_wei` as primary DB on-call and `xu_min` as shadow. Migration batch size is set to `2500` rows.
[Turn 07 | Day 1 11:40] Lin: Heads up — `v2.14.1-rc1` still dropped 0.4% heartbeats under burst. What's the PostgreSQL deadlock timeout right now?
[Turn 08 | Day 1 11:45] Zhou: Deadlock timeout is `750ms`, and the gRPC keepalive interval is `15s`.
[Turn 09 | Day 1 14:15] Lin: Security audit flagged the legacy HMAC header `X-Helios-Sig-V1`. We need a cutover plan.
[Turn 10 | Day 1 14:20] Zhou: Agreed. We will dual-accept `X-Helios-Sig-V1` and the new Ed25519 header `X-Helios-Auth-Ed2` until Friday, with key rotation ID `KROT-8830`.
[Turn 11 | Day 2 09:00] Lin: Day 2 check-in on INC-2026-7741. Overnight load test exposed severe connection starvation at `128` Redis connections!
[Turn 12 | Day 2 09:06] Zhou: Confirmed — **OVERRIDING Turn 03**: we are raising the Redis session pool cap from `128` up to `384` connections per pod effective immediately.
[Turn 13 | Day 2 10:30] Lin: Also, top-of-rack switch in `az-east-02` started dropping 3.2% TCP packets on NIC bond0.
[Turn 14 | Day 2 10:35] Zhou: **OVERRIDING Turn 03/04 canary zone**: evacuating `az-east-02` completely and moving active canary traffic to `az-north-05`.
[Turn 15 | Day 2 13:10] Lin: How did `zstd-level-3` WAL compression perform on `az-north-05`?
[Turn 16 | Day 2 13:18] Zhou: Too much CPU contention on bursts! **OVERRIDING Turn 04 compression**: switching WAL compression from `zstd-level-3` to `lz4-frame-64k`, which cut CPU usage by 41%.
[Turn 17 | Day 2 15:40] Lin: Note on staffing: `cheng_wei` was pulled into a customer escalation, so **OVERRIDING Turn 06**: `xu_min` is promoted to primary DB on-call, and `tang_bo` joins as shadow.
[Turn 18 | Day 2 17:00] Zhou: Also bumping release tag from `v2.14.1-rc1` (aborted) to final verified release tag `v2.14.3-gold`.
[Turn 19 | Day 3 09:30] Lin: Did we keep token cache TTL at `900` seconds and admin port at `19420`?
[Turn 20 | Day 3 09:36] Zhou: Token cache TTL is reduced from `900` down to `540` seconds to bound stale auth tokens (**OVERRIDING Turn 04**), while control-plane admin port stays `19420`? Wait — InfoSec blocked `19420`; **OVERRIDING Turn 02**: control-plane admin port is moved to `19488` (metrics exporter remains `29105`).
[Turn 21 | Day 3 11:00] Lin: What about the shard migration batch size (`2500`) and PostgreSQL deadlock timeout (`750ms`)?
[Turn 22 | Day 3 11:05] Zhou: Batch size stays `2500` rows, and PostgreSQL deadlock timeout stays `750ms`. Those two performed cleanly.
[Turn 23 | Day 3 14:00] Lin: Logging final postmortem ticket ID `PM-2026-0912` linked to incident `INC-2026-7741`. Peak recovered P99 latency is now `68ms`.
[Turn 24 | Day 3 14:10] Zhou: Signed off on `PM-2026-0912`. Closing incident `INC-2026-7741` with release `v2.14.3-gold` active in `az-north-05`.
================================================================================
"""


def build_episodic_24turn_suite() -> dict:
    qa_pairs = [
        ("EP_Q01", "In incident INC-2026-7741, what is the FINAL Redis session pool cap per pod after the Day-2 override?", "384"),
        ("EP_Q02", "In incident INC-2026-7741, which availability zone is the FINAL active canary zone after the NIC packet-loss evacuation?", "az-north-05"),
        ("EP_Q03", "In incident INC-2026-7741, what is the FINAL WAL compression codec selected after CPU contention testing?", "lz4-frame-64k"),
        ("EP_Q04", "In incident INC-2026-7741, who is the FINAL primary DB on-call engineer after the staffing change?", "xu_min"),
        ("EP_Q05", "In incident INC-2026-7741, what is the FINAL verified release tag deployed at closeout?", "v2.14.3-gold"),
        ("EP_Q06", "In incident INC-2026-7741, what is the FINAL token cache TTL in seconds after the Day-3 security adjustment?", "540"),
        ("EP_Q07", "In incident INC-2026-7741, what is the FINAL control-plane admin port number after InfoSec review?", "19488"),
        ("EP_Q08", "In incident INC-2026-7741, what port number does the metrics exporter use?", "29105"),
        ("EP_Q09", "In incident INC-2026-7741, what is the new Ed25519 authentication HTTP header name?", "X-Helios-Auth-Ed2"),
        ("EP_Q10", "In incident INC-2026-7741, what is the key rotation identifier associated with the auth header cutover?", "KROT-8830"),
        ("EP_Q11", "In incident INC-2026-7741, what is the shard migration batch size in rows?", "2500"),
        ("EP_Q12", "In incident INC-2026-7741, what is the PostgreSQL deadlock timeout value?", "750ms"),
        ("EP_Q13", "In incident INC-2026-7741, what postmortem ticket ID was logged at closeout?", "PM-2026-0912"),
        ("EP_Q14", "In incident INC-2026-7741, what is the final recovered P99 latency of `helios-edge-gw`?", "68ms"),
        ("EP_Q15", "In incident INC-2026-7741, which availability zone was evacuated due to switch packet loss?", "az-east-02"),
        ("EP_Q16", "In incident INC-2026-7741, who joined as the new shadow DB on-call on Day 2?", "tang_bo"),
    ]
    return {
        "transcript": EPISODIC_24TURN_TRANSCRIPT,
        "test_questions": [
            {
                "id": qid,
                "question": q_txt + " Output ONLY `FINAL_ANSWER: <exact_value>` on the last line.",
                "answer": ans,
            }
            for qid, q_txt, ans in qa_pairs
        ],
    }


def score_episodic_answer(raw_text: str, expected: str) -> bool:
    if not isinstance(raw_text, str):
        return False
    m = re.findall(r"FINAL_ANSWER:\s*([^\n\r`]+)", raw_text)
    got = m[-1].strip().rstrip(".") if m else (raw_text.strip().splitlines()[-1] if raw_text.strip() else "")
    got_clean = got.strip().strip('"').strip("'").strip()
    return got_clean.lower() == expected.strip().lower()
