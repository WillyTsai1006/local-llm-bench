from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import h11
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from llm_bench.backends.transformers import TransformersBackend
from llm_bench.config import BenchmarkConfig


class LocalOpenAIServer:
    """Lightweight asyncio + h11 OpenAI-compatible HTTP/1.1 server for local testing & GPU serving bench.

    Supports two modes:
      - 'mock': Deterministic fast SSE/JSON responses with configurable delay/fault injection for tests.
      - 'transformers': Wraps a loaded TransformersBackend with serialized GPU execution queue.
    """

    def __init__(
        self,
        mode: str = "mock",
        model_name: str = "Qwen/Qwen2.5-0.5B",
        model_revision: str = "main",
        precision: str = "float16",
        host: str = "127.0.0.1",
        port: int = 0,
        mock_chunk_delay_s: float = 0.005,
        mock_tokens: int = 6,
        force_status: int | None = None,
    ) -> None:
        self.mode = mode
        self.model_name = model_name
        self.model_revision = model_revision
        self.precision = precision
        self.host = host
        self.port = port
        self.mock_chunk_delay_s = mock_chunk_delay_s
        self.mock_tokens = mock_tokens
        self.force_status = force_status
        self._server: asyncio.AbstractServer | None = None
        self._backend: TransformersBackend | None = None
        self._gpu_lock = asyncio.Lock()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> None:
        if self.mode == "transformers":
            self._backend = TransformersBackend()
            cfg = BenchmarkConfig(
                model=self.model_name,
                model_revision=self.model_revision,
                tokenizer_revision=self.model_revision,
                precision=self.precision,  # type: ignore
                device="cuda" if (TORCH_AVAILABLE and torch is not None and torch.cuda.is_available()) else "cpu",
                local_files_only=True,
                enable_telemetry=False,
            )
            self._backend.load_model(cfg)

        self._server = await asyncio.start_server(self._handle_client, self.host, self.port)
        sockets = self._server.sockets
        if sockets:
            self.port = sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._backend is not None:
            self._backend.shutdown()
            self._backend = None

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        conn = h11.Connection(h11.SERVER)
        try:
            while True:
                event = conn.next_event()
                if event is h11.NEED_DATA:
                    data = await reader.read(65536)
                    if not data:
                        break
                    conn.receive_data(data)
                    continue

                if isinstance(event, h11.Request):
                    target = event.target.decode("utf-8", errors="replace")
                    body_chunks: list[bytes] = []
                    while True:
                        ev2 = conn.next_event()
                        if ev2 is h11.NEED_DATA:
                            more = await reader.read(65536)
                            if not more:
                                break
                            conn.receive_data(more)
                        elif isinstance(ev2, h11.Data):
                            body_chunks.append(ev2.data)
                        elif isinstance(ev2, h11.EndOfMessage):
                            break

                    raw_body = b"".join(body_chunks)
                    await self._dispatch(conn, writer, event.method.decode(), target, raw_body)
                    if conn.our_state is h11.MUST_CLOSE:
                        break
                    conn.start_next_cycle()
                elif isinstance(event, h11.ConnectionClosed):
                    break
        except Exception:
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_json(self, conn: h11.Connection, writer: asyncio.StreamWriter, status: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        headers = [
            ("content-type", "application/json"),
            ("content-length", str(len(body))),
        ]
        writer.write(conn.send(h11.Response(status_code=status, headers=headers)))
        writer.write(conn.send(h11.Data(data=body)))
        writer.write(conn.send(h11.EndOfMessage()))
        await writer.drain()

    async def _dispatch(self, conn: h11.Connection, writer: asyncio.StreamWriter, method: str, target: str, raw_body: bytes) -> None:
        if target == "/health":
            await self._send_json(conn, writer, 200, {"status": "ok", "mode": self.mode})
            return

        if self.force_status is not None:
            await self._send_json(conn, writer, self.force_status, {"error": f"Forced HTTP {self.force_status}"})
            return

        if target not in {"/v1/completions", "/v1/chat/completions"}:
            await self._send_json(conn, writer, 404, {"error": f"Unknown path {target}"})
            return

        req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        prompt = req.get("prompt", "")
        if not prompt and "messages" in req:
            prompt = " ".join(m.get("content", "") for m in req["messages"])
        max_tokens = int(req.get("max_tokens", 16))
        stream = bool(req.get("stream", False))
        ignore_eos = bool(req.get("ignore_eos", True))
        temperature = float(req.get("temperature", 0.0))

        if not stream:
            if self.mode == "mock":
                prompt_toks = max(1, len(prompt.split()))
                n_out = min(max_tokens, self.mock_tokens) if max_tokens > 0 else 0
                tokens_text = [f"tok{i} " for i in range(n_out)]
            else:
                assert self._backend is not None
                async with self._gpu_lock:
                    out = await asyncio.to_thread(
                        self._backend.generate,
                        prompt=prompt,
                        max_new_tokens=max_tokens,
                        ignore_eos=ignore_eos,
                        temperature=temperature,
                        enable_telemetry=False,
                    )
                prompt_toks = out.prompt_tokens
                n_out = out.generated_tokens
                tokens_text = [
                    self._backend.tokenizer.decode([tid], skip_special_tokens=False)
                    for tid in out.generated_token_ids
                ]
            await self._send_json(
                conn,
                writer,
                200,
                {
                    "id": "cmpl-local",
                    "object": "text_completion",
                    "model": self.model_name,
                    "choices": [{"index": 0, "text": "".join(tokens_text), "finish_reason": "length" if n_out >= max_tokens else "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_toks,
                        "completion_tokens": n_out,
                        "total_tokens": prompt_toks + n_out,
                    },
                },
            )
            return

        headers = [
            ("content-type", "text/event-stream"),
            ("cache-control", "no-cache"),
            ("connection", "close"),
        ]
        writer.write(conn.send(h11.Response(status_code=200, headers=headers)))
        await writer.drain()

        if self.mode == "mock":
            prompt_toks = max(1, len(prompt.split()))
            n_out = min(max_tokens, self.mock_tokens) if max_tokens > 0 else 0
            for i in range(n_out):
                if self.mock_chunk_delay_s > 0:
                    await asyncio.sleep(self.mock_chunk_delay_s)
                chunk = {
                    "id": "cmpl-local",
                    "object": "text_completion",
                    "model": self.model_name,
                    "choices": [{"index": 0, "text": f"tok{i} ", "finish_reason": None}],
                }
                writer.write(conn.send(h11.Data(data=f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))))
                await writer.drain()
        else:
            assert self._backend is not None
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
            prompt_toks = max(1, len(prompt.split()))
            n_out = 0

            def _produce() -> None:
                try:
                    for _tid, piece, p_len in self._backend.stream_generate(  # type: ignore[union-attr]
                        prompt=prompt,
                        max_new_tokens=max_tokens,
                        ignore_eos=ignore_eos,
                        temperature=temperature,
                    ):
                        loop.call_soon_threadsafe(queue.put_nowait, ("token", (piece, p_len)))
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))
                except Exception as exc:
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))

            async with self._gpu_lock:
                prod_task = asyncio.create_task(asyncio.to_thread(_produce))
                while True:
                    kind, val = await queue.get()
                    if kind == "done":
                        break
                    if kind == "error":
                        break
                    piece, p_len = val
                    prompt_toks = p_len
                    n_out += 1
                    chunk = {
                        "id": "cmpl-local",
                        "object": "text_completion",
                        "model": self.model_name,
                        "choices": [{"index": 0, "text": piece, "finish_reason": None}],
                    }
                    writer.write(conn.send(h11.Data(data=f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))))
                    await writer.drain()
                await prod_task

        final_usage = {
            "id": "cmpl-local",
            "object": "text_completion",
            "model": self.model_name,
            "choices": [{"index": 0, "text": "", "finish_reason": "length" if n_out >= max_tokens else "stop"}],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": n_out,
                "total_tokens": prompt_toks + n_out,
            },
        }
        writer.write(conn.send(h11.Data(data=f"data: {json.dumps(final_usage)}\n\n".encode("utf-8"))))
        writer.write(conn.send(h11.Data(data=b"data: [DONE]\n\n")))
        writer.write(conn.send(h11.EndOfMessage()))
        await writer.drain()
