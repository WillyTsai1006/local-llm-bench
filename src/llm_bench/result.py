import csv
import json
from pathlib import Path
from typing import Any

from llm_bench.schemas import BenchmarkResultV1


def save_json(result: BenchmarkResultV1 | dict[str, Any], output_path: str) -> None:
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
