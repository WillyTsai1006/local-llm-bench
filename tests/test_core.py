import pytest
from pydantic import ValidationError

from llm_bench.config import BenchmarkConfig, SweepConfig
from llm_bench.metrics import calculate_percentile, calculate_throughput, calculate_tpot, summarize
from llm_bench.schemas import (
    BenchmarkResultV1,
    BenchmarkSummary,
    ExperimentMetadata,
    SingleRunMetric,
    SummaryStats,
    SystemInfo,
)


def test_calculate_throughput_normal():
    assert calculate_throughput(tokens=100, seconds=2.0) == 50.0


def test_calculate_throughput_edge_cases():
    assert calculate_throughput(tokens=0, seconds=2.0) == 0.0
    assert calculate_throughput(tokens=10, seconds=0.0) is None
    assert calculate_throughput(tokens=10, seconds=-1.0) is None


def test_calculate_tpot_normal():
    # 500 ms for 50 decode tokens -> 10 ms/token
    assert calculate_tpot(decode_latency_s=0.5, decode_tokens=50) == 10.0


def test_calculate_tpot_edge_cases():
    assert calculate_tpot(decode_latency_s=0.5, decode_tokens=0) is None
    assert calculate_tpot(decode_latency_s=-0.1, decode_tokens=10) is None


def test_summarize_metrics():
    values = [10.0, 20.0, 30.0]
    stats = summarize(values)
    assert stats["mean"] == 20.0
    assert stats["median"] == 20.0
    assert stats["min"] == 10.0
    assert stats["max"] == 30.0
    assert stats["std"] > 0


def test_summarize_empty():
    stats = summarize([])
    assert stats["mean"] == 0.0
    assert stats["median"] == 0.0


def test_percentiles():
    data = list(range(1, 101))
    p50 = calculate_percentile(data, 50.0)
    p90 = calculate_percentile(data, 90.0)
    assert p50 == pytest.approx(50.5, rel=1e-2)
    assert p90 == pytest.approx(90.1, rel=1e-2)


def test_benchmark_config_validation():
    cfg = BenchmarkConfig(model="test-model", max_new_tokens=10, runs=3)
    assert cfg.model == "test-model"
    assert cfg.runs == 3

    with pytest.raises(ValidationError):
        BenchmarkConfig(model="test-model", runs=0)

    with pytest.raises(ValidationError):
        BenchmarkConfig(model="test-model", precision="invalid_precision")  # type: ignore


def test_result_schema_serialization():
    run = SingleRunMetric(
        run_index=0,
        is_warmup=False,
        is_cold=False,
        prompt_tokens=10,
        generated_tokens=20,
        e2e_latency_s=1.0,
        ttft_s=0.2,
        decode_latency_s=0.8,
        decode_throughput_tok_s=23.75,
        e2e_throughput_tok_s=20.0,
        tpot_ms=42.1,
    )
    summary = BenchmarkSummary(
        e2e_latency_s=SummaryStats(mean=1.0, median=1.0, min=1.0, max=1.0, std=0.0)
    )
    result = BenchmarkResultV1(
        metadata=ExperimentMetadata(
            benchmark_id="b_1",
            timestamp_utc="2026-11-25T00:00:00Z",
        ),
        system=SystemInfo(python_version="3.15.0"),
        config={"model": "dummy"},
        summary=summary,
        runs=[run],
    )
    json_dict = result.model_dump()
    assert json_dict["schema_version"] == "1.0.0"
    assert len(json_dict["runs"]) == 1
    # Round-trip validation
    loaded = BenchmarkResultV1.model_validate(json_dict)
    assert loaded.metadata.benchmark_id == "b_1"
