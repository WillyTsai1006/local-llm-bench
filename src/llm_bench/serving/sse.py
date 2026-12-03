from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class ParsedSSEChunk:
    done: bool = False
    text: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw: dict[str, Any] | None = None
    parse_error: str | None = None


class SSEParser:
    """Incremental parser for OpenAI-compatible Server-Sent Events (SSE) streams."""

    def __init__(self) -> None:
        self._buffer = ""

    def feed(self, chunk_bytes: bytes) -> list[ParsedSSEChunk]:
        self._buffer += chunk_bytes.decode("utf-8", errors="replace")
        events: list[ParsedSSEChunk] = []

        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.rstrip("\r")
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    events.append(ParsedSSEChunk(done=True))
                    continue
                try:
                    data = json.loads(payload_str)
                except json.JSONDecodeError as exc:
                    events.append(ParsedSSEChunk(parse_error=f"Invalid JSON in SSE chunk: {exc}"))
                    continue

                text = self._extract_text(data)
                finish_reason = self._extract_finish_reason(data)
                usage = data.get("usage") or {}
                prompt_toks = usage.get("prompt_tokens")
                comp_toks = usage.get("completion_tokens")
                events.append(
                    ParsedSSEChunk(
                        done=False,
                        text=text,
                        finish_reason=finish_reason,
                        prompt_tokens=int(prompt_toks) if prompt_toks is not None else None,
                        completion_tokens=int(comp_toks) if comp_toks is not None else None,
                        raw=data,
                    )
                )
        return events

    @staticmethod
    def _extract_finish_reason(data: dict[str, Any]) -> str | None:
        choices = data.get("choices") or []
        if not choices:
            return None
        fr = choices[0].get("finish_reason")
        return str(fr) if fr is not None else None

    @staticmethod
    def _extract_text(data: dict[str, Any]) -> str:
        choices = data.get("choices") or []
        if not choices:
            return ""
        c0 = choices[0]
        if "text" in c0 and c0["text"] is not None:
            return str(c0["text"])
        delta = c0.get("delta") or {}
        if "content" in delta and delta["content"] is not None:
            return str(delta["content"])
        msg = c0.get("message") or {}
        if "content" in msg and msg["content"] is not None:
            return str(msg["content"])
        return ""
