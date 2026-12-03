from pathlib import Path
from typer.testing import CliRunner

from llm_bench.charts import save_bar_chart_svg, save_line_chart_svg, save_telemetry_timeline_svg
from llm_bench.cli import app
from llm_bench.comparator import check_comparability, compare_results, render_comparison_table
from llm_bench.result import (
    export_serving_requests_csv,
    export_telemetry_csv,
    export_v2_comparison_csv,
    load_result_any,
    save_json,
)
from llm_bench.schemas import (
    BackendInfo,
    BenchmarkResultV1,
    BenchmarkResultV2,
    BenchmarkSummary,
    ExperimentMetadata,
    SingleRunMetric,
    SummaryStats,
    SystemInfo,
    migrate_v1_to_v2,
)
from llm_bench.serving.client import RequestMetric
from llm_bench.serving.metrics import ServingSummary
from llm_bench.telemetry.monitor import TelemetrySample, TelemetrySummary


def _make_v1() -> BenchmarkResultV1:
    return BenchmarkResultV1(
        metadata=ExperimentMetadata(benchmark_id="v1_id", timestamp_utc="2026-12-03T00:00:00Z"),
        system=SystemInfo(python_version="3.15.2"),
        config={"model": "Qwen/Qwen2.5-0.5B", "precision": "float16", "ignore_eos": True, "batch_size": 1},
        summary=BenchmarkSummary(
            e2e_latency_s=SummaryStats(mean=1.0, median=1.0, min=1.0, max=1.0, std=0.0),
            decode_throughput_tok_s=SummaryStats(mean=50.0, median=50.0, min=50.0, max=50.0, std=0.0),
        ),
        runs=[
            SingleRunMetric(run_index=0, is_cold=False, is_warmup=False, prompt_tokens=32, generated_tokens=32, e2e_latency_s=1.0)
        ],
    )


def _make_v2_serving() -> BenchmarkResultV2:
    return BenchmarkResultV2(
        mode="serving",
        metadata=ExperimentMetadata(benchmark_id="v2_id", timestamp_utc="2026-12-03T00:00:00Z"),
        backend=BackendInfo(name="vllm"),
        system=SystemInfo(python_version="3.15.2"),
        workload={"model": "Qwen/Qwen2.5-0.5B", "mode": "closed-loop", "concurrency": 4, "prompt_tokens": 32, "max_new_tokens": 32},
        serving_summary=ServingSummary(
            total_requests=10,
            successful_requests=10,
            failed_requests=0,
            timeout_requests=0,
            dropped_requests=0,
            success_rate=1.0,
            failure_rate=0.0,
            timeout_rate=0.0,
            total_wall_time_s=2.0,
            request_throughput_req_s=5.0,
            aggregate_output_token_throughput_tok_s=160.0,
            aggregate_input_token_throughput_tok_s=160.0,
            total_prompt_tokens=320,
            total_output_tokens=320,
            e2e_latency_s=SummaryStats(mean=0.8, median=0.8, min=0.7, max=0.9, std=0.05, p95=0.89, p99=0.9),
        ),
        requests=[
            RequestMetric(
                request_id=0,
                scheduled_submit_s=0.0,
                actual_submit_s=0.001,
                queue_delay_s=0.001,
                client_ttft_s=0.1,
                e2e_latency_s=0.8,
                prompt_tokens=32,
                output_tokens=32,
                token_count_source="usage",
                chunk_count=32,
                status_code=200,
                success=True,
            )
        ],
        telemetry=TelemetrySummary(
            telemetry_scope="local_device",
            sampling_interval_s=0.1,
            sample_count=2,
            samples=[
                TelemetrySample(timestamp_utc="t0", elapsed_s=0.0, gpu_memory_used_mib=1024.0, gpu_util_percent=80.0, gpu_power_watts=30.0, gpu_temp_c=60.0),
                TelemetrySample(timestamp_utc="t1", elapsed_s=0.1, gpu_memory_used_mib=1100.0, gpu_util_percent=90.0, gpu_power_watts=32.0, gpu_temp_c=61.0),
            ],
        ),
    )


def test_v1_to_v2_migration_and_comparability_warnings(tmp_path: Path):
    v1 = _make_v1()
    v2_from_v1 = migrate_v1_to_v2(v1)
    assert v2_from_v1.schema_version == "2.0.0"
    assert v2_from_v1.mode == "offline"

    p1 = tmp_path / "v1.json"
    p2 = tmp_path / "v2.json"
    save_json(v1, str(p1))
    v2_srv = _make_v2_serving()
    save_json(v2_srv, str(p2))

    loaded_v1_migrated = load_result_any(str(p1))
    assert loaded_v1_migrated.schema_version == "2.0.0"

    results = compare_results([str(p1), str(p2)])
    warnings = check_comparability(results)
    assert any("Incompatible execution modes" in w for w in warnings)
    table = render_comparison_table(results)
    assert table is not None

    # CSV exports
    comp_csv = tmp_path / "comp.csv"
    req_csv = tmp_path / "reqs.csv"
    tel_csv = tmp_path / "tel.csv"
    export_v2_comparison_csv(results, str(comp_csv))
    export_serving_requests_csv(v2_srv, str(req_csv))
    export_telemetry_csv(v2_srv, str(tel_csv))
    assert comp_csv.exists() and req_csv.exists() and tel_csv.exists()


def test_svg_charts_and_cli_plot(tmp_path: Path):
    line_svg = tmp_path / "line.svg"
    bar_svg = tmp_path / "bar.svg"
    tel_svg = tmp_path / "tel.svg"
    v2_json = tmp_path / "v2_srv.json"

    save_line_chart_svg(str(line_svg), "Throughput vs Concurrency", "Concurrency", "tok/s", [{"name": "Run", "x": [1, 2, 4], "y": [40, 70, 90]}])
    save_bar_chart_svg(str(bar_svg), "Backends", "Backend", "tok/s", ["transformers", "llamacpp"], [50.0, 80.0])
    assert "<svg" in line_svg.read_text()
    assert "<svg" in bar_svg.read_text()

    save_json(_make_v2_serving(), str(v2_json))
    runner = CliRunner()
    res = runner.invoke(app, ["plot", str(v2_json), "--output", str(tel_svg)])
    assert res.exit_code == 0
    assert tel_svg.exists() and "<svg" in tel_svg.read_text()
