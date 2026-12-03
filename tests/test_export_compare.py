import csv
import json
import pytest
from pathlib import Path

from llm_bench.comparator import compare_results, render_comparison_table
from llm_bench.result import export_runs_csv, export_summary_csv, load_json, save_json
from llm_bench.schemas import (
    BenchmarkResultV1,
    BenchmarkSummary,
    ExperimentMetadata,
    SingleRunMetric,
    SummaryStats,
    SystemInfo,
)


@pytest.fixture
def sample_result():
    run = SingleRunMetric(
        run_index=0,
        is_warmup=False,
        is_cold=False,
        prompt_tokens=16,
        generated_tokens=32,
        e2e_latency_s=0.8,
        ttft_s=0.15,
        decode_latency_s=0.65,
        decode_throughput_tok_s=47.69,
        e2e_throughput_tok_s=40.0,
        tpot_ms=20.96,
        pytorch_peak_allocated_gib=1.2,
        nvml_peak_used_gib=1.8,
    )
    summary = BenchmarkSummary(
        first_inference_latency_s=2.5,
        model_load_latency_s=1.1,
        e2e_latency_s=SummaryStats(mean=0.8, median=0.8, min=0.8, max=0.8, std=0.0),
        ttft_s=SummaryStats(mean=0.15, median=0.15, min=0.15, max=0.15, std=0.0),
        decode_latency_s=SummaryStats(mean=0.65, median=0.65, min=0.65, max=0.65, std=0.0),
        decode_throughput_tok_s=SummaryStats(mean=47.69, median=47.69, min=47.69, max=47.69, std=0.0),
        e2e_throughput_tok_s=SummaryStats(mean=40.0, median=40.0, min=40.0, max=40.0, std=0.0),
        tpot_ms=SummaryStats(mean=20.96, median=20.96, min=20.96, max=20.96, std=0.0),
        pytorch_peak_allocated_gib=1.2,
        nvml_peak_used_gib=1.8,
    )
    return BenchmarkResultV1(
        metadata=ExperimentMetadata(
            benchmark_id="test_exp_01",
            timestamp_utc="2026-11-25T00:00:00Z",
        ),
        system=SystemInfo(python_version="3.15.0"),
        config={"model": "test-model-0.5b", "precision": "float16"},
        summary=summary,
        runs=[run],
    )


def test_json_roundtrip(tmp_path: Path, sample_result: BenchmarkResultV1):
    json_path = tmp_path / "result.json"
    save_json(sample_result, str(json_path))
    assert json_path.exists()

    loaded = load_json(str(json_path))
    assert loaded.schema_version == "1.0.0"
    assert loaded.metadata.benchmark_id == sample_result.metadata.benchmark_id
    assert loaded.runs[0].prompt_tokens == 16


def test_csv_export(tmp_path: Path, sample_result: BenchmarkResultV1):
    runs_csv = tmp_path / "runs.csv"
    summary_csv = tmp_path / "summary.csv"

    export_runs_csv(sample_result, str(runs_csv))
    assert runs_csv.exists()
    with runs_csv.open() as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 1
        assert float(reader[0]["decode_throughput_tok_s"]) == pytest.approx(47.69)

    export_summary_csv([sample_result], str(summary_csv))
    assert summary_csv.exists()
    with summary_csv.open() as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 1
        assert reader[0]["model"] == "test-model-0.5b"


def test_comparison_loading_and_render(tmp_path: Path, sample_result: BenchmarkResultV1):
    file1 = tmp_path / "m1.json"
    file2 = tmp_path / "m2.json"
    save_json(sample_result, str(file1))
    
    # second variant
    res2 = sample_result.model_copy(deep=True)
    res2.metadata.benchmark_id = "test_exp_02"
    res2.config["model"] = "test-model-1.5b"
    save_json(res2, str(file2))

    results = compare_results([str(file1), str(file2)])
    assert len(results) == 2
    table = render_comparison_table(results)
    assert table is not None


def test_comparability_distinguishes_gguf_weight_precision_and_gpu(sample_result: BenchmarkResultV1):
    from llm_bench.comparator import _resolve_weight_precision, check_comparability
    from llm_bench.schemas import migrate_v1_to_v2

    r_tf = migrate_v1_to_v2(sample_result.model_copy(deep=True))
    r_tf.system.gpu_name = "NVIDIA GeForce RTX 5060 Laptop GPU"
    r_tf.metadata.weight_precision = "float16"
    r_tf.metadata.compute_precision = "float16"

    r_gguf = migrate_v1_to_v2(sample_result.model_copy(deep=True))
    r_gguf.backend.name = "llamacpp"
    r_gguf.workload["model"] = "qwen2.5-0.5b-instruct-q4_k_m.gguf"
    r_gguf.workload["precision"] = "float16"  # legacy default should not hide Q4_K_M weights
    r_gguf.system.gpu_name = "NVIDIA GeForce GTX 1650 with Max-Q Design"

    assert _resolve_weight_precision(r_tf) == "float16"
    assert _resolve_weight_precision(r_gguf) == "Q4_K_M"

    warnings = check_comparability([r_tf, r_gguf])
    assert any("Mixed weight precisions" in w for w in warnings)
    assert any("Multiple GPUs compared" in w for w in warnings)
