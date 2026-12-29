from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid

from tinyvllm.engine.async_llm_engine import AsyncLLMEngine
from tinyvllm.sampling_params import SamplingParams


def _build_sampling_params_from_body(body: dict) -> SamplingParams:
    return SamplingParams(
        temperature=float(body.get("temperature", 0.0)),
        max_tokens=int(body.get("max_tokens", body.get("max_completion_tokens", 128))),
        ignore_eos=bool(body.get("ignore_eos", False)),
        top_p=float(body.get("top_p", 1.0)),
        top_k=int(body.get("top_k", -1)),
        min_p=float(body.get("min_p", 0.0)),
        repetition_penalty=float(body.get("repetition_penalty", 1.0)),
        stop_token_ids=list(body.get("stop_token_ids", ())),
        seed=body.get("seed", None),
        response_format=body.get("response_format", None),
        speculative_lookahead=int(body.get("speculative_lookahead", 0)),
        latent_dir_slot_id=int(body.get("latent_dir_slot_id", 0)),
        lora_slot_id=int(body.get("lora_slot_id", 0)),
    )


class OpenAIServingServer:
    """Zero-extra-dependency Asyncio HTTP/1.1 + SSE OpenAI-Compatible Server (/v1/chat/completions & /v1/completions)."""

    def __init__(self, async_engine: AsyncLLMEngine, *, model_name: str = "hayate-llm"):
        self.async_engine = async_engine
        self.model_name = str(model_name)
        self._server: asyncio.AbstractServer | None = None
        self.active_requests: int = 0
        self.completed_requests: int = 0
        self.aborted_requests: int = 0

    async def start(self, host: str = "127.0.0.1", port: int = 8000) -> tuple[str, int]:
        self._server = await asyncio.start_server(self._handle_client, host=host, port=port)
        sock = self._server.sockets[0].getsockname()
        return str(sock[0]), int(sock[1])

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, status_text: str, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdr = (
            f"HTTP/1.1 {status} {status_text}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr + raw)
        await writer.drain()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        try:
            req_line = await reader.readline()
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split(" ")
            if len(parts) < 2:
                return
            method, path = parts[0].upper(), parts[1].split("?", 1)[0]

            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if not line or line in (b"\r\n", b"\n"):
                    break
                if b":" in line:
                    k, v = line.decode("latin-1").split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body_bytes = await reader.readexactly(content_len) if content_len > 0 else b"{}"

            if method == "GET" and path == "/health":
                await self._send_json(writer, 200, "OK", {"status": "ok", "model": self.model_name})
                return
            if method == "GET" and path == "/metrics":
                await self._send_json(
                    writer,
                    200,
                    "OK",
                    {
                        "model": self.model_name,
                        "active_requests": self.active_requests,
                        "completed_requests": self.completed_requests,
                        "aborted_requests": self.aborted_requests,
                    },
                )
                return
            if method == "GET" and path == "/v1/models":
                await self._send_json(
                    writer,
                    200,
                    "OK",
                    {
                        "object": "list",
                        "data": [{"id": self.model_name, "object": "model", "owned_by": "hayatellm"}],
                    },
                )
                return

            if method != "POST" or path not in ("/v1/chat/completions", "/v1/completions"):
                await self._send_json(writer, 404, "Not Found", {"error": f"Unsupported route {method} {path}"})
                return

            body = json.loads(body_bytes.decode("utf-8") or "{}")
            is_chat = path == "/v1/chat/completions"
            is_stream = bool(body.get("stream", False))
            sp = _build_sampling_params_from_body(body)
            created_ts = int(time.time())

            if "prompt_token_ids" in body:
                prompt_in = [int(x) for x in body["prompt_token_ids"]]
            elif is_chat:
                msgs = body.get("messages", [])
                tok = self.async_engine.tokenizer
                if hasattr(tok, "apply_chat_template"):
                    prompt_in = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
                else:
                    prompt_in = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in msgs)
            else:
                prompt_in = body.get("prompt", "")

            self.active_requests += 1
            cur_task = asyncio.current_task()
            client_eof = False

            async def _watch_client_eof() -> None:
                nonlocal client_eof
                try:
                    data = await reader.read(1)
                    if data == b"":
                        client_eof = True
                        if cur_task is not None and not cur_task.done():
                            cur_task.cancel()
                except Exception:
                    client_eof = True
                    if cur_task is not None and not cur_task.done():
                        cur_task.cancel()

            eof_watcher = asyncio.create_task(_watch_client_eof())
            try:
                if not is_stream:
                    res = await self.async_engine.generate_one(prompt_in, sp, request_id=req_id)
                    if is_chat:
                        choice = {
                            "index": 0,
                            "message": {"role": "assistant", "content": res["text"]},
                            "finish_reason": "stop",
                        }
                    else:
                        choice = {"index": 0, "text": res["text"], "finish_reason": "stop"}
                    await self._send_json(
                        writer,
                        200,
                        "OK",
                        {
                            "id": req_id,
                            "object": "chat.completion" if is_chat else "text_completion",
                            "created": created_ts,
                            "model": self.model_name,
                            "choices": [choice],
                            "usage": {"completion_tokens": len(res["token_ids"])},
                            "hayate_metrics": {
                                "ttft_ms": res["ttft_ms"],
                                "tpot_ms": res["tpot_ms"],
                                "total_latency_ms": res["total_latency_ms"],
                            },
                        },
                    )
                    self.completed_requests += 1
                    return

                # SSE Streaming Response (`text/event-stream`)
                sse_hdr = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(sse_hdr)
                await writer.drain()

                async for ch in self.async_engine.stream_generate(prompt_in, sp, request_id=req_id):
                    if is_chat:
                        choice_delta = {
                            "index": 0,
                            "delta": {"content": ch.delta_text},
                            "finish_reason": "stop" if ch.finished else None,
                        }
                        obj_kind = "chat.completion.chunk"
                    else:
                        choice_delta = {
                            "index": 0,
                            "text": ch.delta_text,
                            "finish_reason": "stop" if ch.finished else None,
                        }
                        obj_kind = "text_completion"
                    event_obj = {
                        "id": req_id,
                        "object": obj_kind,
                        "created": created_ts,
                        "model": self.model_name,
                        "choices": [choice_delta],
                    }
                    writer.write(f"data: {json.dumps(event_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                    await writer.drain()

                writer.write(b"data: [DONE]\n\n")
                await writer.drain()
                self.completed_requests += 1
            except asyncio.CancelledError:
                aborted = await self.async_engine.abort(req_id)
                if aborted or client_eof:
                    self.aborted_requests += 1
                if not client_eof:
                    raise
            finally:
                eof_watcher.cancel()
                try:
                    await eof_watcher
                except (asyncio.CancelledError, Exception):
                    pass
                self.active_requests = max(0, self.active_requests - 1)
        except (ConnectionError, BrokenPipeError):
            if await self.async_engine.abort(req_id):
                self.aborted_requests += 1
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="HayateLLM OpenAI-Compatible Async Streaming Server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--latent-slots", type=int, default=8)
    parser.add_argument("--chunked-prefill-size", type=int, default=2048)
    parser.add_argument("--enable-auto-l1-archiver", action="store_true")
    parser.add_argument(
        "--windowed-pure-weight",
        action="store_true",
        help="Use v0.4 Windowed Exponential Pure-Weight pool & online Turbo Echo True-Q L1 archiver (zero SVD, zero token directory)",
    )
    parser.add_argument(
        "--auto-tiered-hybrid",
        action="store_true",
        help="Enable unified 2-Hit Thin-Dir SVD -> Hot O(W) Pure-Weight automatic promotion in a single engine instance",
    )
    parser.add_argument("--promote-pure-weight-hits", type=int, default=8)
    parser.add_argument("--l3-cache-dir", default=None, help="Optional NVMe directory for SHA256-verified L3 persistence")
    parser.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "bf16", "fp16", "fp8"])
    parser.add_argument("--max-l2-gb", type=float, default=0.0, help="Optional byte cap (GiB) on pinned DRAM L2 before spilling to L3 NVMe")
    parser.add_argument("--windowed-max-windows", type=int, default=12)
    parser.add_argument("--windowed-neurons-per-slot-head", type=int, default=4608)
    parser.add_argument("--multiprocess-engine", action="store_true")
    args = parser.parse_args()

    n_pages = (args.max_model_len + 255) // 256 + 1
    eng_kw = dict(
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=max(16384, args.max_model_len),
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        cpp_fast_scheduler=True,
        kv_cache_dtype=str(args.kv_cache_dtype),
        chunked_prefill_size=max(0, int(args.chunked_prefill_size)),
        latent_dir_max_slots=args.latent_slots,
        latent_dir_layer_group_size=4,
        latent_dir_num_blocks_per_group=n_pages * max(args.latent_slots, 1) + 16,
        latent_dir_max_blocks_per_slot=n_pages,
        latent_dir_max_rank=384,
        windowed_exp_field_mode=bool(args.windowed_pure_weight) and not bool(args.auto_tiered_hybrid),
        auto_tiered_hybrid_mode=bool(args.auto_tiered_hybrid),
        windowed_exp_field_max_windows=int(args.windowed_max_windows),
        windowed_exp_field_neurons_per_slot_head=int(args.windowed_neurons_per_slot_head),
    )
    if args.enable_auto_l1_archiver and args.latent_slots > 0:
        if args.auto_tiered_hybrid:
            arch_kw = dict(
                async_background=True,
                high_watermark_ratio=0.70,
                promote_pure_weight_hits=int(args.promote_pure_weight_hits),
                l3_cache_dir=args.l3_cache_dir,
                min_reuse_hits=2,
            )
        elif args.windowed_pure_weight:
            arch_kw = dict(
                async_background=True,
                high_watermark_ratio=0.70,
                use_omp=True,
                adaptive_head_ratios=True,
                use_true_q_echo=True,
                enable_kl_circuit_breaker=True,
                l3_cache_dir=args.l3_cache_dir,
                min_reuse_hits=2,
            )
        else:
            arch_kw = dict(
                async_background=True,
                high_watermark_ratio=0.70,
                adaptive_svd_gate=True,
                enable_kl_circuit_breaker=True,
                max_l2_bytes=int(args.max_l2_gb * (1024 ** 3)) if args.max_l2_gb > 0 else 0,
                l3_cache_dir=args.l3_cache_dir,
            )
    else:
        arch_kw = None

    if args.multiprocess_engine:
        from tinyvllm.engine.multiprocess_engine import MultiprocessAsyncLLMEngine

        async def _serve_mp_forever():
            mp_eng = MultiprocessAsyncLLMEngine(
                args.model,
                engine_kwargs=eng_kw,
                archiver_kwargs=arch_kw,
            )
            srv = OpenAIServingServer(mp_eng, model_name=args.model.rstrip("/").split("/")[-1])
            h, p = await srv.start(args.host, args.port)
            print(f"HayateLLM Detached Multi-Process OpenAI Server listening on http://{h}:{p}", flush=True)
            await asyncio.Event().wait()

        asyncio.run(_serve_mp_forever())
        return

    from tinyvllm.engine.llm_engine import LLMEngine

    eng = LLMEngine(args.model, **eng_kw)
    if arch_kw is not None:
        if args.auto_tiered_hybrid:
            eng.enable_auto_tiered_hybrid_archiver(**arch_kw)
        elif args.windowed_pure_weight:
            eng.enable_l1_eviction_windowed_exp_field_archiver(**arch_kw)
        else:
            eng.enable_l1_eviction_latent_archiver(**arch_kw)

    async def _serve_forever():
        async_eng = AsyncLLMEngine(eng)
        srv = OpenAIServingServer(async_eng, model_name=args.model.rstrip("/").split("/")[-1])
        h, p = await srv.start(args.host, args.port)
        print(f"HayateLLM OpenAI Server listening on http://{h}:{p}", flush=True)
        await asyncio.Event().wait()

    asyncio.run(_serve_forever())


if __name__ == "__main__":
    main()
