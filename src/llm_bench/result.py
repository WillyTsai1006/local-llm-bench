import csv
import json
from pathlib import Path
from typing import Any

from llm_bench.schemas import BenchmarkResultV1, BenchmarkResultV2, migrate_v1_to_v2


def save_json(result: BenchmarkResultV1 | BenchmarkResultV2 | dict[str, Any], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = result.model_dump() if hasattr(result, "model_dump") else result

    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(input_path: str) -> BenchmarkResultV1:
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return BenchmarkResultV1.model_validate(data)


def load_result_any(input_path: str) -> BenchmarkResultV2:
    """Load either a v1.0.0 or v2.0.0 JSON result file, migrating v1.0.0 to v2.0.0 cleanly."""
    path = Path(input_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    ver = str(data.get("schema_version", "1.0.0"))
    if ver.startswith("2."):
        return BenchmarkResultV2.model_validate(data)
    v1 = BenchmarkResultV1.model_validate(data)
    return migrate_v1_to_v2(v1)


def _measured_runs(res: BenchmarkResultV1):
    measured = [r for r in res.runs if not r.is_warmup and not r.is_cold]
    return measured if measured else res.runs


def export_runs_csv(result: BenchmarkResultV1, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "run_index",
        "is_warmup",
        "is_cold",
        "batch_size",
        "prompt_tokens",
        "generated_tokens",
        "e2e_latency_s",
        "ttft_s",
        "decode_latency_s",
        "decode_throughput_tok_s",
        "e2e_throughput_tok_s",
        "tpot_ms",
        "pytorch_peak_allocated_gib",
        "pytorch_peak_reserved_gib",
        "nvml_peak_used_gib",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for run in result.runs:
            row = run.model_dump()
            row.pop("generated_token_ids", None)
            writer.writerow(row)


def export_serving_requests_csv(result: BenchmarkResultV2, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "request_id",
        "scheduled_submit_s",
        "actual_submit_s",
        "queue_delay_s",
        "first_chunk_latency_s",
        "client_ttft_s",
        "e2e_latency_s",
        "prompt_tokens",
        "output_tokens",
        "expected_output_tokens",
        "finish_reason",
        "workload_compliant",
        "compliance_violation",
        "token_count_source",
        "chunk_count",
        "tpot_ms",
        "status_code",
        "success",
        "error_type",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for req in result.requests:
            row = req.model_dump()
            row.pop("inter_chunk_latency_ms", None)
            row.pop("error_message", None)
            writer.writerow(row)


def export_telemetry_csv(result: BenchmarkResultV2, output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if result.telemetry is None or not result.telemetry.samples:
        return

    fieldnames = list(result.telemetry.samples[0].model_dump().keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sample in result.telemetry.samples:
            writer.writerow(sample.model_dump())


def export_summary_csv(results: list[BenchmarkResultV1], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "benchmark_id",
        "model",
        "precision",
        "batch_size",
        "runs",
        "prompt_tokens",
        "generated_tokens",
        "model_load_latency_s",
        "first_inference_latency_s",
        "e2e_latency_mean_s",
        "e2e_latency_std_s",
        "ttft_mean_s",
        "ttft_std_s",
        "decode_latency_mean_s",
        "decode_throughput_mean_tok_s",
        "decode_throughput_std_tok_s",
        "e2e_throughput_mean_tok_s",
        "tpot_mean_ms",
        "pytorch_peak_allocated_gib",
        "nvml_peak_used_gib",
    ]

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            mruns = _measured_runs(res)
            writer.writerow({
                "benchmark_id": res.metadata.benchmark_id,
                "model": res.config.get("model", ""),
                "precision": res.config.get("precision", ""),
                "batch_size": res.config.get("batch_size", 1),
                "runs": len([r for r in res.runs if not r.is_warmup and not r.is_cold]),
                "prompt_tokens": mruns[0].prompt_tokens if mruns else 0,
                "generated_tokens": mruns[0].generated_tokens if mruns else 0,
                "model_load_latency_s": res.summary.model_load_latency_s,
                "first_inference_latency_s": res.summary.first_inference_latency_s,
                "e2e_latency_mean_s": res.summary.e2e_latency_s.mean,
                "e2e_latency_std_s": res.summary.e2e_latency_s.std,
                "ttft_mean_s": res.summary.ttft_s.mean if res.summary.ttft_s else None,
                "ttft_std_s": res.summary.ttft_s.std if res.summary.ttft_s else None,
                "decode_latency_mean_s": res.summary.decode_latency_s.mean if res.summary.decode_latency_s else None,
                "decode_throughput_mean_tok_s": res.summary.decode_throughput_tok_s.mean if res.summary.decode_throughput_tok_s else None,
                "decode_throughput_std_tok_s": res.summary.decode_throughput_tok_s.std if res.summary.decode_throughput_tok_s else None,
                "e2e_throughput_mean_tok_s": res.summary.e2e_throughput_tok_s.mean if res.summary.e2e_throughput_tok_s else None,
                "tpot_mean_ms": res.summary.tpot_ms.mean if res.summary.tpot_ms else None,
                "pytorch_peak_allocated_gib": res.summary.pytorch_peak_allocated_gib,
                "nvml_peak_used_gib": res.summary.nvml_peak_used_gib,
            })


def export_v2_comparison_csv(results: list[BenchmarkResultV2], output_path: str) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "benchmark_id",
        "mode",
        "backend",
        "model",
        "concurrency_or_batch",
        "requests_or_runs",
        "success_rate",
        "workload_compliance_rate",
        "is_workload_compliant",
        "req_per_s",
        "output_tok_per_s",
        "ttft_mean_ms",
        "e2e_p50_s",
        "e2e_p95_s",
        "e2e_p99_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for res in results:
            if res.mode == "serving" and res.serving_summary is not None:
                s = res.serving_summary
                writer.writerow({
                    "benchmark_id": res.metadata.benchmark_id,
                    "mode": res.mode,
                    "backend": res.backend.name,
                    "model": res.workload.get("model", ""),
                    "concurrency_or_batch": res.workload.get("concurrency") or res.workload.get("arrival_rate"),
                    "requests_or_runs": s.total_requests,
                    "success_rate": s.success_rate,
                    "workload_compliance_rate": s.workload_compliance_rate,
                    "is_workload_compliant": s.is_workload_compliant,
                    "req_per_s": s.request_throughput_req_s,
                    "output_tok_per_s": s.aggregate_output_token_throughput_tok_s,
                    "ttft_mean_ms": (s.client_ttft_s.mean * 1000.0) if s.client_ttft_s else None,
                    "e2e_p50_s": s.e2e_latency_s.median if s.e2e_latency_s else None,
                    "e2e_p95_s": s.e2e_latency_s.p95 if s.e2e_latency_s else None,
                    "e2e_p99_s": s.e2e_latency_s.p99 if s.e2e_latency_s else None,
                })
            elif res.offline_summary is not None:
                s = res.offline_summary
                writer.writerow({
                    "benchmark_id": res.metadata.benchmark_id,
                    "mode": res.mode,
                    "backend": res.backend.name,
                    "model": res.workload.get("model", ""),
                    "concurrency_or_batch": res.workload.get("batch_size", 1),
                    "requests_or_runs": len([r for r in res.runs if not r.is_warmup and not r.is_cold]),
                    "success_rate": 1.0,
                    "workload_compliance_rate": 1.0,
                    "is_workload_compliant": True,
                    "req_per_s": None,
                    "output_tok_per_s": (
                        s.decode_throughput_tok_s.mean
                        if s.decode_throughput_tok_s
                        else (s.e2e_throughput_tok_s.mean if s.e2e_throughput_tok_s else None)
                    ),
                    "ttft_mean_ms": (s.ttft_s.mean * 1000.0) if s.ttft_s else None,
                    "e2e_p50_s": s.e2e_latency_s.median,
                    "e2e_p95_s": s.e2e_latency_s.p95,
                    "e2e_p99_s": s.e2e_latency_s.p99,
                })
