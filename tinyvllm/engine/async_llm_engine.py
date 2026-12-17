from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
import time
import uuid

from tinyvllm.sampling_params import SamplingParams


@dataclass(frozen=True)
class StreamTokenChunk:
    request_id: str
    seq_id: int
    token_id: int
    delta_text: str
    finished: bool
    token_index: int
    ttft_ms: float
    elapsed_ms: float


class AsyncLLMEngine:
    """Online Continuous-Batching Streaming Engine (dynamic mid-flight request admission, SSE token streaming, & abort)."""

    def __init__(self, llm_engine):
        self.engine = llm_engine
        self.tokenizer = llm_engine.tokenizer
        self._queues: dict[int, asyncio.Queue] = {}
        self._req_to_seq: dict[str, int] = {}
        self._seq_meta: dict[int, dict] = {}
        self._wakeup: asyncio.Event | None = None
        self._loop_task: asyncio.Task | None = None
        self._closed = False

    def _ensure_loop_started(self) -> None:
        if self._wakeup is None:
            self._wakeup = asyncio.Event()
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._background_step_loop())

    def _enqueue_backend(self, prompt: str | list[int], sp: SamplingParams) -> int:
        cpp_eng = getattr(self.engine, "cpp_fast_engine", None)
        if cpp_eng is not None:
            return int(cpp_eng.enqueue_online_request(prompt, sp))
        return int(self.engine.add_request(prompt, sp))

    def _step_backend_once(self) -> list[tuple[int, int, bool]]:
        cpp_eng = getattr(self.engine, "cpp_fast_engine", None)
        if cpp_eng is not None:
            return cpp_eng.step_online_once()
        # Fallback for non-C++ modes
        if self.engine.is_finished():
            return []
        finished_outputs, _ = self.engine.step(completion_only=True)
        events: list[tuple[int, int, bool]] = []
        fin_map = {int(sid): toks for sid, toks in finished_outputs}
        for seq in getattr(self.engine, "last_scheduled_seqs", ()):
            sid = int(seq.seq_id)
            if sid in fin_map:
                comp = fin_map[sid]
                if comp:
                    events.append((sid, int(comp[-1]), True))
            elif seq.num_completion_tokens > 0:
                events.append((sid, int(seq.last_token), False))
        return events

    def _has_active_work(self) -> bool:
        cpp_eng = getattr(self.engine, "cpp_fast_engine", None)
        if cpp_eng is not None:
            return not bool(cpp_eng.core.is_finished())
        return not bool(self.engine.is_finished())

    async def _background_step_loop(self) -> None:
        while not self._closed:
            if not self._has_active_work():
                self._wakeup.clear()
                if not self._has_active_work():
                    await self._wakeup.wait()
                    if self._closed:
                        break
            events = self._step_backend_once()
            now_s = time.perf_counter()
            for sid, tok_id, is_fin in events:
                q = self._queues.get(sid)
                meta = self._seq_meta.get(sid)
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

                chunk = StreamTokenChunk(
                    request_id=str(meta["request_id"]),
                    seq_id=sid,
                    token_id=int(tok_id),
                    delta_text=delta,
                    finished=bool(is_fin),
                    token_index=idx,
                    ttft_ms=round(ttft_ms, 3),
                    elapsed_ms=round(elapsed_ms, 3),
                )
                q.put_nowait(chunk)
                if is_fin:
                    self._queues.pop(sid, None)
                    self._seq_meta.pop(sid, None)
                    self._req_to_seq.pop(str(meta["request_id"]), None)

            # Yield to asyncio event loop so newly arriving HTTP/client requests join `waiting_` immediately!
            await asyncio.sleep(0)

    async def abort(self, request_id: str) -> bool:
        sid = self._req_to_seq.pop(str(request_id), None)
        if sid is None:
            return False
        q = self._queues.pop(sid, None)
        self._seq_meta.pop(sid, None)
        cpp_eng = getattr(self.engine, "cpp_fast_engine", None)
        ok = False
        if cpp_eng is not None:
            ok = bool(cpp_eng.core.abort_request(int(sid)))
            getattr(cpp_eng, "_active_fsm_map", {}).pop(int(sid), None)
        if q is not None:
            q.put_nowait(None)
        return ok

    async def stream_generate(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
        *,
        request_id: str | None = None,
    ) -> AsyncIterator[StreamTokenChunk]:
        self._ensure_loop_started()
        sp = sampling_params or SamplingParams()
        req_id = str(request_id or f"cmpl-{uuid.uuid4().hex[:12]}")
        arrival_s = time.perf_counter()

        sid = self._enqueue_backend(prompt, sp)
        q: asyncio.Queue = asyncio.Queue()
        self._queues[sid] = q
        self._req_to_seq[req_id] = sid
        self._seq_meta[sid] = {
            "request_id": req_id,
            "arrival_s": arrival_s,
            "first_token_s": arrival_s,
            "count": 0,
            "token_ids": [],
            "decoded_so_far": "",
        }
        self._wakeup.set()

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
        self._closed = True
        if self._wakeup is not None:
            self._wakeup.set()
        if self._loop_task is not None:
            try:
                await self._loop_task
            except Exception:
                pass
