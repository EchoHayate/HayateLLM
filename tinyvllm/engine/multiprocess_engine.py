from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import multiprocessing as mp
import queue
import threading
import time
import traceback
import uuid

from tinyvllm.engine.async_llm_engine import StreamTokenChunk
from tinyvllm.sampling_params import SamplingParams


def _engine_core_worker_main(
    req_q: mp.Queue,
    resp_q: mp.Queue,
    engine_kwargs: dict | None,
    archiver_kwargs: dict | None,
    custom_factory: Callable | None,
) -> None:
    eng = None
    try:
        if custom_factory is not None:
            eng = custom_factory()
        else:
            from tinyvllm.engine.llm_engine import LLMEngine

            kw = dict(engine_kwargs or {})
            model_path = kw.pop("model_path")
            use_win_exp = bool(kw.get("windowed_exp_field_mode", False))
            use_hyb = bool(kw.get("auto_tiered_hybrid_mode", False))
            eng = LLMEngine(model_path, **kw)
            if archiver_kwargs:
                if use_hyb:
                    eng.enable_auto_tiered_hybrid_archiver(**archiver_kwargs)
                elif use_win_exp:
                    eng.enable_l1_eviction_windowed_exp_field_archiver(**archiver_kwargs)
                else:
                    eng.enable_l1_eviction_latent_archiver(**archiver_kwargs)
        resp_q.put(("READY", None))
    except Exception:
        resp_q.put(("INIT_ERR", traceback.format_exc()))
        return

    uid_to_sid: dict[int, int] = {}
    sid_to_uid: dict[int, int] = {}

    def _has_active() -> bool:
        cpp_eng = getattr(eng, "cpp_fast_engine", None)
        if cpp_eng is not None:
            return not bool(cpp_eng.core.is_finished())
        return not bool(eng.is_finished())

    def _enqueue(toks: list[int], sp: SamplingParams) -> int:
        cpp_eng = getattr(eng, "cpp_fast_engine", None)
        if cpp_eng is not None:
            return int(cpp_eng.enqueue_online_request(toks, sp))
        return int(eng.add_request(toks, sp))

    def _abort_sid(sid: int) -> None:
        cpp_eng = getattr(eng, "cpp_fast_engine", None)
        if cpp_eng is not None:
            cpp_eng.core.abort_request(int(sid))
            getattr(cpp_eng, "_active_fsm_map", {}).pop(int(sid), None)
            getattr(cpp_eng, "_stage1_chunk_acc", {}).pop(int(sid), None)

    def _step_once() -> list[tuple[int, int, bool]]:
        cpp_eng = getattr(eng, "cpp_fast_engine", None)
        if cpp_eng is not None:
            return cpp_eng.step_online_once()
        if eng.is_finished():
            return []
        finished_outputs, _ = eng.step(completion_only=True)
        fin_map = {int(s): t for s, t in finished_outputs}
        evs: list[tuple[int, int, bool]] = []
        for seq in getattr(eng, "last_scheduled_seqs", ()):
            s = int(seq.seq_id)
            if s in fin_map and fin_map[s]:
                evs.append((s, int(fin_map[s][-1]), True))
            elif seq.num_completion_tokens > 0:
                evs.append((s, int(seq.last_token), False))
        return evs

    def _handle_cmd(msg: tuple) -> bool:
        op = msg[0]
        if op == "SHUTDOWN":
            return False
        if op == "ADD":
            _, req_uid, tok_ids, sp = msg
            sid = _enqueue(tok_ids, sp)
            uid_to_sid[int(req_uid)] = sid
            sid_to_uid[sid] = int(req_uid)
        elif op == "ABORT":
            _, req_uid = msg
            sid = uid_to_sid.pop(int(req_uid), None)
            if sid is not None:
                sid_to_uid.pop(sid, None)
                _abort_sid(sid)
        elif op == "REGISTER_LATENT_FILE":
            import os
            import torch

            _, slot_id, pt_path, long_ids, short_ids = msg
            try:
                rec = torch.load(pt_path, map_location="cpu", weights_only=False)
                eng.register_promoted_latent_index_weights(
                    int(slot_id),
                    rec,
                    long_prefix_ids=long_ids,
                    short_prefix_ids=short_ids,
                )
                resp_q.put(("RPC_ACK", int(slot_id)))
            finally:
                try:
                    os.unlink(pt_path)
                except OSError:
                    pass
        return True

    running = True
    try:
        while running:
            if not _has_active():
                msg = req_q.get()
                if not _handle_cmd(msg):
                    break
            while True:
                try:
                    msg = req_q.get_nowait()
                except queue.Empty:
                    break
                if not _handle_cmd(msg):
                    running = False
                    break
            if not running:
                break

            raw_events = _step_once()
            if raw_events:
                out_batch: list[tuple[int, int, bool]] = []
                for sid, tok_id, is_fin in raw_events:
                    uid = sid_to_uid.get(int(sid))
                    if uid is None:
                        continue
                    out_batch.append((uid, int(tok_id), bool(is_fin)))
                    if is_fin:
                        sid_to_uid.pop(int(sid), None)
                        uid_to_sid.pop(uid, None)
                if out_batch:
                    resp_q.put(("STEP", out_batch))
    finally:
        if eng is not None and hasattr(eng, "exit"):
            try:
                eng.exit()
            except Exception:
                pass
        resp_q.put(("STOPPED", None))


class MultiprocessAsyncLLMEngine:
    """Detached Multi-Process Frontend <-> GPU EngineCore (zero GIL contention under 100+ concurrent SSE streams)."""

    def __init__(
        self,
        model_path: str | None = None,
        *,
        tokenizer=None,
        engine_kwargs: dict | None = None,
        archiver_kwargs: dict | None = None,
        custom_factory: Callable | None = None,
        startup_timeout_s: float = 300.0,
    ):
        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif model_path is not None:
            from transformers import AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
        else:
            raise ValueError("Either model_path or tokenizer must be provided")

        ctx = mp.get_context("spawn")
        self._req_q: mp.Queue = ctx.Queue()
        self._resp_q: mp.Queue = ctx.Queue()
        full_kw = dict(engine_kwargs or {})
        if model_path is not None:
            full_kw["model_path"] = str(model_path)

        self._proc = ctx.Process(
            target=_engine_core_worker_main,
            args=(self._req_q, self._resp_q, full_kw if custom_factory is None else None, archiver_kwargs, custom_factory),
            daemon=True,
        )
        self._proc.start()

        tag, payload = self._resp_q.get(timeout=startup_timeout_s)
        if tag != "READY":
            raise RuntimeError(f"EngineCore subprocess failed to initialize:\n{payload}")

        self._next_uid = 1
        self._queues: dict[int, asyncio.Queue] = {}
        self._req_to_uid: dict[str, int] = {}
        self._uid_meta: dict[int, dict] = {}
        self._rpc_acks: queue.Queue = queue.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._reader_thread: threading.Thread | None = None
        self._closed = False

    def _ensure_reader_started(self) -> None:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        if self._reader_thread is None or not self._reader_thread.is_alive():
            self._reader_thread = threading.Thread(
                target=self._ipc_reader_loop,
                name="hayate-mp-ipc-reader",
                daemon=True,
            )
            self._reader_thread.start()

    def _ipc_reader_loop(self) -> None:
        while not self._closed:
            try:
                tag, payload = self._resp_q.get(timeout=0.1)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                break
            if tag == "STOPPED":
                break
            if tag == "RPC_ACK":
                self._rpc_acks.put(payload)
                continue
            if tag == "STEP" and self._loop is not None and not self._loop.is_closed():
                now_s = time.perf_counter()
                self._loop.call_soon_threadsafe(self._deliver_step_batch_on_loop, payload, now_s)

    def _deliver_step_batch_on_loop(self, batch: list[tuple[int, int, bool]], now_s: float) -> None:
        for uid, tok_id, is_fin in batch:
            q = self._queues.get(uid)
            meta = self._uid_meta.get(uid)
            if q is None or meta is None:
                continue
            idx = int(meta["count"])
            meta["count"] = idx + 1
            if idx == 0:
                meta["first_token_s"] = now_s
            ttft_ms = (meta["first_token_s"] - meta["arrival_s"]) * 1000.0
            elapsed_ms = (now_s - meta["arrival_s"]) * 1000.0

            prev_ids = meta["token_ids"]
            prev_text = meta["decoded_so_far"]
            prev_ids.append(int(tok_id))
            full_text = self.tokenizer.decode(prev_ids)
            delta = full_text[len(prev_text) :]
            meta["decoded_so_far"] = full_text

            q.put_nowait(
                StreamTokenChunk(
                    request_id=str(meta["request_id"]),
                    seq_id=uid,
                    token_id=int(tok_id),
                    delta_text=delta,
                    finished=bool(is_fin),
                    token_index=idx,
                    ttft_ms=round(ttft_ms, 3),
                    elapsed_ms=round(elapsed_ms, 3),
                )
            )
            if is_fin:
                self._queues.pop(uid, None)
                self._uid_meta.pop(uid, None)
                self._req_to_uid.pop(str(meta["request_id"]), None)

    def register_promoted_latent_index_weights(
        self,
        slot_id: int,
        receipt,
        *,
        long_prefix_ids: list[int],
        short_prefix_ids: list[int] = (),
        timeout_s: float = 60.0,
    ) -> None:
        import os
        import tempfile
        import torch

        self._ensure_reader_started() if self._loop is not None else None
        shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
        fd, tmp_pt = tempfile.mkstemp(prefix="hayate_mp_lat_", suffix=".pt", dir=shm_dir)
        os.close(fd)
        torch.save(receipt, tmp_pt)
        self._req_q.put(("REGISTER_LATENT_FILE", int(slot_id), tmp_pt, list(long_prefix_ids), list(short_prefix_ids)))
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._rpc_acks.get(timeout=timeout_s)
        else:
            while True:
                tag, _ = self._resp_q.get(timeout=timeout_s)
                if tag == "RPC_ACK":
                    break

    async def abort(self, request_id: str) -> bool:
        uid = self._req_to_uid.pop(str(request_id), None)
        if uid is None:
            return False
        q = self._queues.pop(uid, None)
        self._uid_meta.pop(uid, None)
        self._req_q.put(("ABORT", int(uid)))
        if q is not None:
            q.put_nowait(None)
        return True

    async def stream_generate(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
    ) -> AsyncIterator[StreamTokenChunk]:
        self._ensure_reader_started()
        sp = sampling_params or SamplingParams()
        req_id = str(request_id or f"cmpl-{uuid.uuid4().hex[:12]}")
        if isinstance(prompt, dict) or hasattr(prompt, "keys"):
            prompt = prompt["input_ids"]
        tok_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]

        uid = self._next_uid
        self._next_uid += 1
        arrival_s = time.perf_counter()
        q: asyncio.Queue = asyncio.Queue()
        self._queues[uid] = q
        self._req_to_uid[req_id] = uid
        self._uid_meta[uid] = {
            "request_id": req_id,
            "arrival_s": arrival_s,
            "first_token_s": arrival_s,
            "count": 0,
            "token_ids": [],
            "decoded_so_far": "",
        }
        self._req_q.put(("ADD", uid, tok_ids, sp))

        try:
            while True:
                chunk = await q.get()
                if chunk is None:
                    break
                yield chunk
                if chunk.finished:
                    break
        except asyncio.CancelledError:
            await self.abort(req_id)
            raise

    async def generate_one(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
    ) -> dict:
        token_ids: list[int] = []
        pieces: list[str] = []
        ttft_ms = 0.0
        elapsed_ms = 0.0
        req_id = str(request_id or f"cmpl-{uuid.uuid4().hex[:12]}")
        async for ch in self.stream_generate(prompt, sampling_params, request_id=req_id):
            token_ids.append(ch.token_id)
            pieces.append(ch.delta_text)
            ttft_ms = ch.ttft_ms
            elapsed_ms = ch.elapsed_ms
        n_tok = len(token_ids)
        tpot_ms = (elapsed_ms - ttft_ms) / max(n_tok - 1, 1) if n_tok > 1 else 0.0
        return {
            "request_id": req_id,
            "text": "".join(pieces),
            "token_ids": token_ids,
            "ttft_ms": round(ttft_ms, 3),
            "tpot_ms": round(tpot_ms, 3),
            "total_latency_ms": round(elapsed_ms, 3),
        }

    async def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._req_q.put(("SHUTDOWN",))
        except Exception:
            pass
        if self._proc.is_alive():
            self._proc.join(timeout=15.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=3.0)
