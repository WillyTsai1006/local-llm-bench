import asyncio
import json
from pathlib import Path
import pytest

from llm_bench.serving.local_server import LocalOpenAIServer
from llm_bench.serving.metrics import compute_serving_summary
from llm_bench.serving.runner import run_serving_benchmark_async
from llm_bench.serving.sse import SSEParser
from llm_bench.serving.workload import (
    ServingWorkloadConfig,
    generate_workload_items,
    run_closed_loop,
    run_open_loop,
)


def test_sse_parser_handles_partial_lines_usage_and_errors():
    parser = SSEParser()
    # Split JSON across two byte feeds
    c1 = b'data: {"choices":[{"text":"hel'
    c2 = b'lo"}]}\n\n: keepalive\n\ndata: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2}}\n\ndata: {bad_json}\n\ndata: [DONE]\n\n'
    assert parser.feed(c1) == []
    events = parser.feed(c2)
    assert len(events) == 4
    assert events[0].text == "hello"
    assert events[1].completion_tokens == 2
    assert events[2].parse_error is not None
    assert events[3].done is True


def test_workload_generation_from_dataset(tmp_path: Path):
    ds = tmp_path / "prompts.jsonl"
    ds.write_text('{"prompt": "First prompt"}\n{"prompt": "Second prompt here"}\n', encoding="utf-8")
    cfg = ServingWorkloadConfig(
        endpoint="http://127.0.0.1:9999",
        model="m",
        dataset_path=str(ds),
        num_requests=4,
        max_new_tokens=16,
    )
    items = generate_workload_items(cfg)
    assert len(items) == 4
    assert items[0].prompt == "First prompt"
    assert items[1].prompt == "Second prompt here"
    assert items[2].prompt == "First prompt"


@pytest.mark.anyio
async def test_serving_streaming_and_non_streaming_closed_loop():
    srv = LocalOpenAIServer(mode="mock", mock_chunk_delay_s=0.002, mock_tokens=5)
    await srv.start()
    try:
        # Streaming
        cfg_stream = ServingWorkloadConfig(
            endpoint=srv.url,
            model="mock-model",
            mode="closed-loop",
            concurrency=2,
            num_requests=6,
            prompt_tokens=8,
            max_new_tokens=5,
            stream=True,
            enable_telemetry=False,
        )
        res_stream = await run_serving_benchmark_async(cfg_stream)
        s = res_stream.serving_summary
        assert s is not None
        assert s.total_requests == 6
        assert s.successful_requests == 6
        assert s.success_rate == 1.0
        assert s.client_ttft_s is not None
        assert s.first_chunk_latency_s is not None
        assert s.inter_chunk_latency_ms is not None
        assert all(r.token_count_source == "usage" for r in res_stream.requests)
        assert any("P95 and P99" in w for w in res_stream.warnings)

        # Non-streaming
        cfg_nostream = cfg_stream.model_copy(update={"stream": False})
        res_ns = await run_serving_benchmark_async(cfg_nostream)
        assert res_ns.serving_summary is not None
        assert res_ns.serving_summary.successful_requests == 6
        assert res_ns.serving_summary.client_ttft_s is None
    finally:
        await srv.stop()


@pytest.mark.anyio
async def test_open_loop_overload_drops_and_seeded_poisson():
    # Slow server (25ms x 4 chunks = ~100ms) with tiny max_pending=2 and high arrival rate
    srv = LocalOpenAIServer(mode="mock", mock_chunk_delay_s=0.025, mock_tokens=4)
    await srv.start()
    try:
        cfg = ServingWorkloadConfig(
            endpoint=srv.url,
            model="mock-model",
            mode="open-loop",
            arrival_rate=200.0,
            arrival_pattern="poisson",
            max_pending=2,
            num_requests=10,
            max_new_tokens=4,
            seed=123,
            enable_telemetry=False,
        )
        items = generate_workload_items(cfg)
        reqs, dropped, wall = await run_open_loop(cfg, items)
        assert len(reqs) == 10
        assert dropped > 0
        assert any(r.error_type == "dropped_overload" for r in reqs)
        summary, errors, _ = compute_serving_summary(reqs, dropped, wall)
        assert summary.dropped_requests == dropped
        assert summary.failure_rate > 0
        assert any(e.error_type == "dropped_overload" for e in errors)
    finally:
        await srv.stop()


@pytest.mark.anyio
async def test_serving_error_classification_429_500_and_timeout():
    # 1. HTTP 429
    srv429 = LocalOpenAIServer(mode="mock", force_status=429)
    await srv429.start()
    try:
        cfg = ServingWorkloadConfig(
            endpoint=srv429.url, model="m", num_requests=2, concurrency=1, enable_telemetry=False
        )
        res = await run_serving_benchmark_async(cfg)
        assert res.serving_summary.failed_requests == 2
        assert res.requests[0].error_type == "http_429"
    finally:
        await srv429.stop()

    # 2. HTTP 500
    srv500 = LocalOpenAIServer(mode="mock", force_status=500)
    await srv500.start()
    try:
        cfg = ServingWorkloadConfig(
            endpoint=srv500.url, model="m", num_requests=2, concurrency=1, enable_telemetry=False
        )
        res = await run_serving_benchmark_async(cfg)
        assert res.requests[0].error_type == "http_5xx"
    finally:
        await srv500.stop()

    # 3. Timeout
    srv_slow = LocalOpenAIServer(mode="mock", mock_chunk_delay_s=0.1, mock_tokens=5)
    await srv_slow.start()
    try:
        cfg = ServingWorkloadConfig(
            endpoint=srv_slow.url, model="m", num_requests=2, concurrency=1, timeout_s=0.05, enable_telemetry=False
        )
        res = await run_serving_benchmark_async(cfg)
        assert res.serving_summary.timeout_requests == 2
        assert res.serving_summary.timeout_rate == 1.0
    finally:
        await srv_slow.stop()


@pytest.mark.anyio
async def test_serving_cancellation_leaves_no_dangling_tasks():
    srv = LocalOpenAIServer(mode="mock", mock_chunk_delay_s=0.05, mock_tokens=10)
    await srv.start()
    try:
        cfg = ServingWorkloadConfig(
            endpoint=srv.url, model="m", mode="closed-loop", concurrency=3, num_requests=30, enable_telemetry=False
        )
        items = generate_workload_items(cfg)
        task = asyncio.create_task(run_closed_loop(cfg, items))
        await asyncio.sleep(0.06)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Give event loop one tick to finalize cancellations
        await asyncio.sleep(0.02)
        pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]
        # Only server accept loop remains until srv.stop()
        assert len(pending) <= 2
    finally:
        await srv.stop()


@pytest.mark.gpu
@pytest.mark.anyio
async def test_gpu_end_to_end_serving_server_and_telemetry():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    srv = LocalOpenAIServer(mode="transformers", model_name="Qwen/Qwen2.5-0.5B", precision="float16")
    await srv.start()
    try:
        cfg = ServingWorkloadConfig(
            endpoint=srv.url,
            model="Qwen/Qwen2.5-0.5B",
            backend="transformers",
            mode="closed-loop",
            concurrency=2,
            num_requests=4,
            prompt_tokens=16,
            max_new_tokens=8,
            stream=True,
            telemetry_interval_s=0.05,
            enable_telemetry=True,
        )
        res = await run_serving_benchmark_async(cfg)
        assert res.schema_version == "2.0.0"
        assert res.serving_summary is not None
        assert res.serving_summary.successful_requests == 4
        assert res.serving_summary.client_ttft_s is not None
        assert res.telemetry is not None
        assert res.telemetry.telemetry_scope == "local_device"
        assert res.telemetry.sample_count >= 1
    finally:
        await srv.stop()


@pytest.mark.anyio
async def test_single_token_streaming_and_open_loop_constant_determinism():
    srv = LocalOpenAIServer(mode="mock", mock_chunk_delay_s=0.002, mock_tokens=1)
    await srv.start()
    try:
        # 1-token streaming response: client_ttft_s present, tpot_ms must be None
        cfg_one = ServingWorkloadConfig(
            endpoint=srv.url,
            model="mock",
            mode="closed-loop",
            concurrency=1,
            num_requests=3,
            max_new_tokens=1,
            stream=True,
            enable_telemetry=False,
        )
        res_one = await run_serving_benchmark_async(cfg_one)
        assert res_one.serving_summary is not None
        assert res_one.serving_summary.successful_requests == 3
        assert res_one.serving_summary.client_ttft_s is not None
        assert res_one.serving_summary.tpot_ms is None
        assert all(r.tpot_ms is None for r in res_one.requests)

        # Open-loop constant arrival rate spacing check
        cfg_const = ServingWorkloadConfig(
            endpoint=srv.url,
            model="mock",
            mode="open-loop",
            arrival_rate=25.0,
            arrival_pattern="constant",
            max_pending=16,
            num_requests=4,
            max_new_tokens=1,
            enable_telemetry=False,
        )
        items = generate_workload_items(cfg_const)
        reqs, dropped, _ = await run_open_loop(cfg_const, items)
        assert dropped == 0
        assert len(reqs) == 4
        # Scheduled times must be 0.0, 0.04, 0.08, 0.12
        for idx, r in enumerate(reqs):
            assert r.scheduled_submit_s == pytest.approx(idx * 0.04, abs=1e-6)
            assert r.actual_submit_s >= r.scheduled_submit_s
    finally:
        await srv.stop()


def test_sse_parser_extracts_finish_reason():
    parser = SSEParser()
    payload = (
        b'data: {"choices":[{"text":"a","finish_reason":null}]}\n\n'
        b'data: {"choices":[{"text":"","finish_reason":"length"}]}\n\n'
        b'data: {"choices":[{"text":"b","finish_reason":"stop"}]}\n\n'
        b'data: [DONE]\n\n'
    )
    events = parser.feed(payload)
    assert [e.finish_reason for e in events] == [None, "length", "stop", None]


@pytest.mark.anyio
async def test_fixed_length_violation_detected_on_premature_done():
    # Simulates llama_cpp.server interrupt_requests=True: HTTP 200 with 1 chunk + [DONE] (finish_reason=None)
    srv = LocalOpenAIServer(mode="mock", mock_chunk_delay_s=0.001, mock_tokens=1)
    await srv.start()
    try:
        cfg_violation = ServingWorkloadConfig(
            endpoint=srv.url,
            model="mock",
            mode="closed-loop",
            concurrency=2,
            num_requests=4,
            max_new_tokens=32,
            ignore_eos=True,
            stream=True,
            enable_telemetry=False,
        )
        res = await run_serving_benchmark_async(cfg_violation)
        s = res.serving_summary
        assert s is not None
        assert s.successful_requests == 4
        assert s.success_rate == 1.0
        assert s.compliant_requests == 0
        assert s.non_compliant_requests == 4
        assert s.workload_compliance_rate == 0.0
        assert s.is_workload_compliant is False
        assert all(r.workload_compliant is False for r in res.requests)
        assert all(r.compliance_violation and "expected 32 output tokens, got 1" in r.compliance_violation for r in res.requests)
        assert any("WORKLOAD COMPLIANCE VIOLATION" in w for w in res.warnings)

        # Natural-EOS policy allows early stopping without fixed-length violation
        cfg_natural = cfg_violation.model_copy(update={"ignore_eos": False})
        res_nat = await run_serving_benchmark_async(cfg_natural)
        assert res_nat.serving_summary is not None
        assert res_nat.serving_summary.is_workload_compliant is True
        assert res_nat.serving_summary.workload_compliance_rate == 1.0
    finally:
        await srv.stop()


@pytest.mark.anyio
async def test_fixed_length_compliant_run_marks_is_workload_compliant():
    srv = LocalOpenAIServer(mode="mock", mock_chunk_delay_s=0.001, mock_tokens=8)
    await srv.start()
    try:
        cfg = ServingWorkloadConfig(
            endpoint=srv.url,
            model="mock",
            mode="closed-loop",
            concurrency=2,
            num_requests=4,
            max_new_tokens=8,
            ignore_eos=True,
            stream=True,
            enable_telemetry=False,
        )
        res = await run_serving_benchmark_async(cfg)
        s = res.serving_summary
        assert s is not None
        assert s.successful_requests == 4
        assert s.compliant_requests == 4
        assert s.non_compliant_requests == 0
        assert s.workload_compliance_rate == 1.0
        assert s.is_workload_compliant is True
        assert all(r.finish_reason == "length" for r in res.requests)
    finally:
        await srv.stop()
