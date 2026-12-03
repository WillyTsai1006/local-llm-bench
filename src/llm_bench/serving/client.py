from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Literal

import httpx2
from pydantic import BaseModel, Field

from llm_bench.backends.base import BaseServingAdapter
from llm_bench.backends.transformers import OpenAIServingAdapter
from llm_bench.metrics import calculate_tpot
from llm_bench.schemas import ErrorType, RequestMetric
from llm_bench.serving.sse import SSEParser


def _classify_http_status(code: int) -> ErrorType:
    if code == 429:
        return "http_429"
    if 400 <= code < 500:
        return "http_4xx"
    return "http_5xx"


def _evaluate_workload_compliance(
    out_toks: int,
    max_tokens: int,
    ignore_eos: bool,
    finish_reason: str | None,
) -> tuple[bool, str | None]:
    if ignore_eos:
        if out_toks != max_tokens:
            return (
                False,
                f"fixed_length_violation: expected {max_tokens} output tokens, got {out_toks} (finish_reason={finish_reason})",
            )
    elif out_toks > max_tokens:
        return (
            False,
            f"max_tokens_exceeded: expected <= {max_tokens} output tokens, got {out_toks} (finish_reason={finish_reason})",
        )
    return True, None


def _failed_request_metric(
    request_id: int,
    scheduled_submit_s: float,
    actual_submit_s: float,
    queue_delay_s: float,
    e2e_latency_s: float,
    prompt_tokens: int,
    expected_output_tokens: int,
    error_type: ErrorType,
    error_message: str,
    status_code: int | None = None,
) -> RequestMetric:
    return RequestMetric(
        request_id=request_id,
        scheduled_submit_s=scheduled_submit_s,
        actual_submit_s=actual_submit_s,
        queue_delay_s=queue_delay_s,
        e2e_latency_s=e2e_latency_s,
        prompt_tokens=prompt_tokens,
        expected_output_tokens=expected_output_tokens,
        workload_compliant=False,
        compliance_violation=f"request_failed:{error_type}",
        status_code=status_code,
        success=False,
        error_type=error_type,
        error_message=error_message,
    )


async def send_serving_request(
    client: httpx2.AsyncClient,
    endpoint_url: str,
    model: str,
    prompt: str,
    prompt_tokens_est: int,
    max_tokens: int,
    request_id: int,
    scheduled_submit_s: float,
    bench_t0: float,
    adapter: BaseServingAdapter | None = None,
    stream: bool = True,
    temperature: float = 0.0,
    ignore_eos: bool = True,
    timeout_s: float = 60.0,
    headers: dict[str, str] | None = None,
) -> RequestMetric:
    """Execute one HTTP completion request (streaming SSE or non-streaming) and record timing boundaries."""
    active_adapter = adapter or OpenAIServingAdapter()
    url = endpoint_url.rstrip("/") + active_adapter.endpoint_path()
    payload = active_adapter.build_completion_payload(
        model=model,
        prompt=prompt,
        max_tokens=max_tokens,
        stream=stream,
        temperature=temperature,
        ignore_eos=ignore_eos,
    )

    actual_submit_s = time.perf_counter() - bench_t0
    queue_delay_s = max(0.0, actual_submit_s - scheduled_submit_s)
    req_start = time.perf_counter()

    first_chunk_time: float | None = None
    first_text_time: float | None = None
    chunk_times: list[float] = []
    text_chunks: list[str] = []
    usage_prompt: int | None = None
    usage_comp: int | None = None
    finish_reason: str | None = None
    status_code: int | None = None

    try:
        if stream:
            parser = SSEParser()
            async with client.stream(
                "POST",
                url,
                json=payload,
                headers=headers,
                timeout=timeout_s,
            ) as resp:
                status_code = resp.status_code
                if status_code >= 400:
                    body = await resp.aread()
                    e2e = time.perf_counter() - req_start
                    return _failed_request_metric(
                        request_id=request_id,
                        scheduled_submit_s=scheduled_submit_s,
                        actual_submit_s=actual_submit_s,
                        queue_delay_s=queue_delay_s,
                        e2e_latency_s=e2e,
                        prompt_tokens=prompt_tokens_est,
                        expected_output_tokens=max_tokens,
                        error_type=_classify_http_status(status_code),
                        error_message=body.decode("utf-8", errors="replace")[:300],
                        status_code=status_code,
                    )

                async for raw_bytes in resp.aiter_bytes():
                    now = time.perf_counter()
                    events = parser.feed(raw_bytes)
                    for ev in events:
                        if ev.parse_error:
                            e2e = time.perf_counter() - req_start
                            return _failed_request_metric(
                                request_id=request_id,
                                scheduled_submit_s=scheduled_submit_s,
                                actual_submit_s=actual_submit_s,
                                queue_delay_s=queue_delay_s,
                                e2e_latency_s=e2e,
                                prompt_tokens=prompt_tokens_est,
                                expected_output_tokens=max_tokens,
                                error_type="parse_error",
                                error_message=ev.parse_error,
                                status_code=status_code,
                            )
                        if ev.prompt_tokens is not None:
                            usage_prompt = ev.prompt_tokens
                        if ev.completion_tokens is not None:
                            usage_comp = ev.completion_tokens
                        if ev.finish_reason is not None:
                            finish_reason = ev.finish_reason
                        if ev.done:
                            continue
                        if first_chunk_time is None:
                            first_chunk_time = now
                        if ev.text:
                            if first_text_time is None:
                                first_text_time = now
                            chunk_times.append(now)
                            text_chunks.append(ev.text)

            req_end = time.perf_counter()
            e2e = req_end - req_start
            icl_ms = [(chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))]
            out_toks = usage_comp if usage_comp is not None else len(text_chunks)
            tok_src = "usage" if usage_comp is not None else ("estimated_chunks" if text_chunks else "none")
            p_toks = usage_prompt if usage_prompt is not None else prompt_tokens_est
            first_chunk_lat = (first_chunk_time - req_start) if first_chunk_time is not None else None
            client_ttft = (first_text_time - req_start) if first_text_time is not None else first_chunk_lat
            compliant, violation = _evaluate_workload_compliance(out_toks, max_tokens, ignore_eos, finish_reason)

            tpot = None
            if client_ttft is not None and out_toks >= 2:
                decode_span = max(0.0, e2e - client_ttft)
                tpot = calculate_tpot(decode_span, out_toks - 1)

            return RequestMetric(
                request_id=request_id,
                scheduled_submit_s=scheduled_submit_s,
                actual_submit_s=actual_submit_s,
                queue_delay_s=queue_delay_s,
                first_chunk_latency_s=first_chunk_lat,
                client_ttft_s=client_ttft,
                e2e_latency_s=e2e,
                prompt_tokens=p_toks,
                output_tokens=out_toks,
                expected_output_tokens=max_tokens,
                finish_reason=finish_reason,
                workload_compliant=compliant,
                compliance_violation=violation,
                token_count_source=tok_src,
                chunk_count=len(chunk_times),
                inter_chunk_latency_ms=icl_ms,
                tpot_ms=tpot,
                status_code=status_code,
                success=True,
            )
        else:
            resp = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
            req_end = time.perf_counter()
            e2e = req_end - req_start
            status_code = resp.status_code
            if status_code >= 400:
                return _failed_request_metric(
                    request_id=request_id,
                    scheduled_submit_s=scheduled_submit_s,
                    actual_submit_s=actual_submit_s,
                    queue_delay_s=queue_delay_s,
                    e2e_latency_s=e2e,
                    prompt_tokens=prompt_tokens_est,
                    expected_output_tokens=max_tokens,
                    error_type=_classify_http_status(status_code),
                    error_message=resp.text[:300],
                    status_code=status_code,
                )
            try:
                data = resp.json()
            except json.JSONDecodeError as exc:
                return _failed_request_metric(
                    request_id=request_id,
                    scheduled_submit_s=scheduled_submit_s,
                    actual_submit_s=actual_submit_s,
                    queue_delay_s=queue_delay_s,
                    e2e_latency_s=e2e,
                    prompt_tokens=prompt_tokens_est,
                    expected_output_tokens=max_tokens,
                    error_type="parse_error",
                    error_message=str(exc),
                    status_code=status_code,
                )
            usage = data.get("usage") or {}
            p_toks = int(usage.get("prompt_tokens", prompt_tokens_est))
            c_toks = usage.get("completion_tokens")
            choices = data.get("choices") or []
            if choices and choices[0].get("finish_reason") is not None:
                finish_reason = str(choices[0]["finish_reason"])
            if c_toks is not None:
                out_toks = int(c_toks)
                tok_src = "usage"
            else:
                txt = choices[0].get("text", "") if choices else ""
                out_toks = max(len(txt.split()), 1) if txt else 0
                tok_src = "estimated_chunks" if out_toks > 0 else "none"
            compliant, violation = _evaluate_workload_compliance(out_toks, max_tokens, ignore_eos, finish_reason)

            return RequestMetric(
                request_id=request_id,
                scheduled_submit_s=scheduled_submit_s,
                actual_submit_s=actual_submit_s,
                queue_delay_s=queue_delay_s,
                first_chunk_latency_s=None,
                client_ttft_s=None,
                e2e_latency_s=e2e,
                prompt_tokens=p_toks,
                output_tokens=out_toks,
                expected_output_tokens=max_tokens,
                finish_reason=finish_reason,
                workload_compliant=compliant,
                compliance_violation=violation,
                token_count_source=tok_src,
                chunk_count=1 if out_toks > 0 else 0,
                status_code=status_code,
                success=True,
            )

    except asyncio.CancelledError:
        e2e = time.perf_counter() - req_start
        return _failed_request_metric(
            request_id=request_id,
            scheduled_submit_s=scheduled_submit_s,
            actual_submit_s=actual_submit_s,
            queue_delay_s=queue_delay_s,
            e2e_latency_s=e2e,
            prompt_tokens=prompt_tokens_est,
            expected_output_tokens=max_tokens,
            error_type="cancelled",
            error_message="Request cancelled",
        )
    except httpx2.TimeoutException as exc:
        e2e = time.perf_counter() - req_start
        return _failed_request_metric(
            request_id=request_id,
            scheduled_submit_s=scheduled_submit_s,
            actual_submit_s=actual_submit_s,
            queue_delay_s=queue_delay_s,
            e2e_latency_s=e2e,
            prompt_tokens=prompt_tokens_est,
            expected_output_tokens=max_tokens,
            error_type="timeout",
            error_message=str(exc) or "Request timed out",
        )
    except httpx2.HTTPError as exc:
        e2e = time.perf_counter() - req_start
        return _failed_request_metric(
            request_id=request_id,
            scheduled_submit_s=scheduled_submit_s,
            actual_submit_s=actual_submit_s,
            queue_delay_s=queue_delay_s,
            e2e_latency_s=e2e,
            prompt_tokens=prompt_tokens_est,
            expected_output_tokens=max_tokens,
            error_type="connection_error",
            error_message=str(exc),
        )
