import datetime
import subprocess
import time
import uuid

import torch

from llm_bench.backends.transformers import TransformersBackend
from llm_bench.config import BenchmarkConfig
from llm_bench.gpu import get_system_info
from llm_bench.metrics import summarize
from llm_bench.schemas import (
    BenchmarkResultV1,
    BenchmarkSummary,
    ExperimentMetadata,
    SingleRunMetric,
    SummaryStats,
    SystemInfo,
)


def get_git_commit() -> str | None:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def run_benchmark_experiment(config: BenchmarkConfig) -> BenchmarkResultV1:
    backend = TransformersBackend()
    
    # 1. Model Loading
    model_load_latency = backend.load_model(config)

    # 2. Cold Run (First inference)
    cold_output = backend.generate(
        prompt=config.prompt,
        max_new_tokens=config.max_new_tokens,
        ignore_eos=config.ignore_eos,
        temperature=config.temperature,
        top_p=config.top_p,
        fixed_prompt_tokens=config.prompt_tokens,
        enable_telemetry=config.enable_telemetry,
        telemetry_interval=config.telemetry_interval,
    )

    cold_run_metric = SingleRunMetric(
        run_index=0,
        is_warmup=False,
        is_cold=True,
        prompt_tokens=cold_output.prompt_tokens,
        generated_tokens=cold_output.generated_tokens,
        e2e_latency_s=cold_output.e2e_latency_s,
        ttft_s=cold_output.ttft_s,
        decode_latency_s=cold_output.decode_latency_s,
        decode_throughput_tok_s=cold_output.decode_throughput_tok_s,
        e2e_throughput_tok_s=cold_output.e2e_throughput_tok_s,
        tpot_ms=cold_output.tpot_ms,
        pytorch_peak_allocated_gib=cold_output.pytorch_peak_allocated_gib,
        pytorch_peak_reserved_gib=cold_output.pytorch_peak_reserved_gib,
        nvml_peak_used_gib=cold_output.nvml_peak_used_gib,
        generated_token_ids=cold_output.generated_token_ids,
    )

    all_runs: list[SingleRunMetric] = [cold_run_metric]

    # 3. Warm-up Runs (Excluded from summary statistics)
    for i in range(config.warmup_runs):
        warmup_out = backend.generate(
            prompt=config.prompt,
            max_new_tokens=config.max_new_tokens,
            ignore_eos=config.ignore_eos,
            temperature=config.temperature,
            top_p=config.top_p,
            fixed_prompt_tokens=config.prompt_tokens,
            enable_telemetry=config.enable_telemetry,
            telemetry_interval=config.telemetry_interval,
        )
        all_runs.append(
            SingleRunMetric(
                run_index=len(all_runs),
                is_warmup=True,
                is_cold=False,
                prompt_tokens=warmup_out.prompt_tokens,
                generated_tokens=warmup_out.generated_tokens,
                e2e_latency_s=warmup_out.e2e_latency_s,
                ttft_s=warmup_out.ttft_s,
                decode_latency_s=warmup_out.decode_latency_s,
                decode_throughput_tok_s=warmup_out.decode_throughput_tok_s,
                e2e_throughput_tok_s=warmup_out.e2e_throughput_tok_s,
                tpot_ms=warmup_out.tpot_ms,
                pytorch_peak_allocated_gib=warmup_out.pytorch_peak_allocated_gib,
                pytorch_peak_reserved_gib=warmup_out.pytorch_peak_reserved_gib,
                nvml_peak_used_gib=warmup_out.nvml_peak_used_gib,
                generated_token_ids=warmup_out.generated_token_ids,
            )
        )

    # 4. Measured Warm Runs
    measured_runs: list[SingleRunMetric] = []
    last_text = cold_output.text

    for i in range(config.runs):
        measured_out = backend.generate(
            prompt=config.prompt,
            max_new_tokens=config.max_new_tokens,
            ignore_eos=config.ignore_eos,
            temperature=config.temperature,
            top_p=config.top_p,
            fixed_prompt_tokens=config.prompt_tokens,
            enable_telemetry=config.enable_telemetry,
            telemetry_interval=config.telemetry_interval,
        )
        last_text = measured_out.text
        metric = SingleRunMetric(
            run_index=len(all_runs),
            is_warmup=False,
            is_cold=False,
            prompt_tokens=measured_out.prompt_tokens,
            generated_tokens=measured_out.generated_tokens,
            e2e_latency_s=measured_out.e2e_latency_s,
            ttft_s=measured_out.ttft_s,
            decode_latency_s=measured_out.decode_latency_s,
            decode_throughput_tok_s=measured_out.decode_throughput_tok_s,
            e2e_throughput_tok_s=measured_out.e2e_throughput_tok_s,
            tpot_ms=measured_out.tpot_ms,
            pytorch_peak_allocated_gib=measured_out.pytorch_peak_allocated_gib,
            pytorch_peak_reserved_gib=measured_out.pytorch_peak_reserved_gib,
            nvml_peak_used_gib=measured_out.nvml_peak_used_gib,
            generated_token_ids=measured_out.generated_token_ids,
        )
        all_runs.append(metric)
        measured_runs.append(metric)

    # Statistical Aggregation over measured runs
    e2e_stats = summarize([r.e2e_latency_s for r in measured_runs])
    ttft_stats = summarize([r.ttft_s for r in measured_runs]) if measured_runs[0].ttft_s is not None else None
    decode_stats = summarize([r.decode_latency_s for r in measured_runs]) if measured_runs[0].decode_latency_s is not None else None
    decode_thr_stats = summarize([r.decode_throughput_tok_s for r in measured_runs]) if measured_runs[0].decode_throughput_tok_s is not None else None
    e2e_thr_stats = summarize([r.e2e_throughput_tok_s for r in measured_runs]) if measured_runs[0].e2e_throughput_tok_s is not None else None
    tpot_stats = summarize([r.tpot_ms for r in measured_runs]) if measured_runs[0].tpot_ms is not None else None

    alloc_vals = [r.pytorch_peak_allocated_gib for r in measured_runs if r.pytorch_peak_allocated_gib is not None]
    peak_alloc = max(alloc_vals) if alloc_vals else None

    res_vals = [r.pytorch_peak_reserved_gib for r in measured_runs if r.pytorch_peak_reserved_gib is not None]
    peak_res = max(res_vals) if res_vals else None

    nvml_vals = [r.nvml_peak_used_gib for r in measured_runs if r.nvml_peak_used_gib is not None]
    peak_nvml = max(nvml_vals) if nvml_vals else None

    summary = BenchmarkSummary(
        first_inference_latency_s=cold_run_metric.e2e_latency_s,
        model_load_latency_s=model_load_latency,
        e2e_latency_s=SummaryStats(**e2e_stats),
        ttft_s=SummaryStats(**ttft_stats) if ttft_stats else None,
        decode_latency_s=SummaryStats(**decode_stats) if decode_stats else None,
        decode_throughput_tok_s=SummaryStats(**decode_thr_stats) if decode_thr_stats else None,
        e2e_throughput_tok_s=SummaryStats(**e2e_thr_stats) if e2e_thr_stats else None,
        tpot_ms=SummaryStats(**tpot_stats) if tpot_stats else None,
        pytorch_peak_allocated_gib=peak_alloc,
        pytorch_peak_reserved_gib=peak_res,
        nvml_peak_used_gib=peak_nvml,
    )

    system_dict = get_system_info()
    system_info = SystemInfo(**system_dict)

    benchmark_id = f"bench_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

    metadata = ExperimentMetadata(
        benchmark_id=benchmark_id,
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        git_commit=get_git_commit(),
        command="llm-bench",
        tool_version="1.0.0",
    )

    backend.shutdown()

    return BenchmarkResultV1(
        schema_version="1.0.0",
        metadata=metadata,
        system=system_info,
        config=config.model_dump(),
        summary=summary,
        runs=all_runs,
        output={
            "sample_generated_text": last_text,
        },
    )


# Backward-compatible bridge for existing benchmark module
def run_repeated_benchmark(
    model,
    tokenizer,
    prompt: str,
    model_name: str,
    runs: int = 5,
    warmup_runs: int = 1,
    max_new_tokens: int = 64,
):
    """Legacy bridge for prior code paths while migrating to run_benchmark_experiment."""
    cfg = BenchmarkConfig(
        model=model_name,
        prompt=prompt,
        runs=runs,
        warmup_runs=warmup_runs,
        max_new_tokens=max_new_tokens,
    )
    result_v1 = run_benchmark_experiment(cfg)
    return result_v1.model_dump()
