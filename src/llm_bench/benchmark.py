import datetime
import subprocess
import uuid
from typing import Any

from llm_bench.backends.base import BaseInferenceBackend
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


def _to_run_metric(idx: int, out: Any, *, is_warmup: bool = False, is_cold: bool = False) -> SingleRunMetric:
    return SingleRunMetric(
        run_index=idx,
        is_warmup=is_warmup,
        is_cold=is_cold,
        batch_size=getattr(out, "batch_size", 1),
        prompt_tokens=out.prompt_tokens,
        generated_tokens=out.generated_tokens,
        e2e_latency_s=out.e2e_latency_s,
        ttft_s=out.ttft_s,
        decode_latency_s=out.decode_latency_s,
        decode_throughput_tok_s=out.decode_throughput_tok_s,
        e2e_throughput_tok_s=out.e2e_throughput_tok_s,
        tpot_ms=out.tpot_ms,
        pytorch_peak_allocated_gib=out.pytorch_peak_allocated_gib,
        pytorch_peak_reserved_gib=out.pytorch_peak_reserved_gib,
        nvml_peak_used_gib=out.nvml_peak_used_gib,
        generated_token_ids=out.generated_token_ids,
    )


def run_benchmark_experiment(
    config: BenchmarkConfig,
    backend_instance: BaseInferenceBackend | None = None,
) -> BenchmarkResultV1:
    if backend_instance is not None:
        backend = backend_instance
    else:
        from llm_bench.backends.registry import get_registry
        backend = get_registry().create_offline_backend(config.backend)

    model_load_latency = backend.load_model(config)

    try:
        # 2. Cold Run (First inference)
        cold_output = backend.generate(
            prompt=config.prompt,
            max_new_tokens=config.max_new_tokens,
            ignore_eos=config.ignore_eos,
            temperature=config.temperature,
            top_p=config.top_p,
            fixed_prompt_tokens=config.prompt_tokens,
            batch_size=config.batch_size,
            seed=config.seed,
            enable_telemetry=config.enable_telemetry,
            telemetry_interval=config.telemetry_interval,
        )

        cold_run_metric = _to_run_metric(0, cold_output, is_warmup=False, is_cold=True)
        all_runs: list[SingleRunMetric] = [cold_run_metric]

        # 3. Warm-up Runs (Excluded from summary statistics)
        for _ in range(config.warmup_runs):
            warmup_out = backend.generate(
                prompt=config.prompt,
                max_new_tokens=config.max_new_tokens,
                ignore_eos=config.ignore_eos,
                temperature=config.temperature,
                top_p=config.top_p,
                fixed_prompt_tokens=config.prompt_tokens,
                batch_size=config.batch_size,
                seed=config.seed,
                enable_telemetry=config.enable_telemetry,
                telemetry_interval=config.telemetry_interval,
            )
            all_runs.append(_to_run_metric(len(all_runs), warmup_out, is_warmup=True, is_cold=False))

        # 4. Measured Warm Runs
        measured_runs: list[SingleRunMetric] = []
        last_text = cold_output.text

        for _ in range(config.runs):
            measured_out = backend.generate(
                prompt=config.prompt,
                max_new_tokens=config.max_new_tokens,
                ignore_eos=config.ignore_eos,
                temperature=config.temperature,
                top_p=config.top_p,
                fixed_prompt_tokens=config.prompt_tokens,
                batch_size=config.batch_size,
                seed=config.seed,
                enable_telemetry=config.enable_telemetry,
                telemetry_interval=config.telemetry_interval,
            )
            last_text = measured_out.text
            metric = _to_run_metric(len(all_runs), measured_out, is_warmup=False, is_cold=False)
            all_runs.append(metric)
            measured_runs.append(metric)

        # Statistical Aggregation strictly over measured warm runs
        e2e_stats = summarize([r.e2e_latency_s for r in measured_runs])

        ttft_vals = [r.ttft_s for r in measured_runs if r.ttft_s is not None]
        ttft_stats = summarize(ttft_vals) if ttft_vals else None

        decode_vals = [r.decode_latency_s for r in measured_runs if r.decode_latency_s is not None]
        decode_stats = summarize(decode_vals) if decode_vals else None

        decode_thr_vals = [r.decode_throughput_tok_s for r in measured_runs if r.decode_throughput_tok_s is not None]
        decode_thr_stats = summarize(decode_thr_vals) if decode_thr_vals else None

        e2e_thr_vals = [r.e2e_throughput_tok_s for r in measured_runs if r.e2e_throughput_tok_s is not None]
        e2e_thr_stats = summarize(e2e_thr_vals) if e2e_thr_vals else None

        tpot_vals = [r.tpot_ms for r in measured_runs if r.tpot_ms is not None]
        tpot_stats = summarize(tpot_vals) if tpot_vals else None

        alloc_vals = [r.pytorch_peak_allocated_gib for r in measured_runs if r.pytorch_peak_allocated_gib is not None]
        peak_alloc = max(alloc_vals) if alloc_vals else None

        res_vals = [r.pytorch_peak_reserved_gib for r in measured_runs if r.pytorch_peak_reserved_gib is not None]
        peak_res = max(res_vals) if res_vals else None

        nvml_vals = [r.nvml_peak_used_gib for r in measured_runs if r.nvml_peak_used_gib is not None]
        peak_nvml = max(nvml_vals) if nvml_vals else None

        baseline_nvml = getattr(cold_output, "nvml_baseline_used_gib", None)
        delta_nvml = (peak_nvml - baseline_nvml) if (peak_nvml is not None and baseline_nvml is not None) else None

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
            nvml_baseline_used_gib=baseline_nvml,
            nvml_delta_used_gib=delta_nvml,
        )

        system_dict = get_system_info()
        system_info = SystemInfo(**system_dict)

        benchmark_id = f"bench_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"

        if config.backend == "llamacpp":
            weight_precision = getattr(backend, "quantization", None) or "gguf-unknown"
            compute_precision = "gguf-runtime"
        else:
            weight_precision = config.precision
            compute_precision = config.precision

        metadata = ExperimentMetadata(
            benchmark_id=benchmark_id,
            timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            git_commit=get_git_commit(),
            command="llm-bench",
            tool_version="2.0.0",
            resolved_model_revision=getattr(backend, "resolved_model_revision", None),
            resolved_tokenizer_revision=getattr(backend, "resolved_tokenizer_revision", None),
            max_position_embeddings=getattr(backend, "max_position_embeddings", None),
            weight_precision=weight_precision,
            compute_precision=compute_precision,
        )
    finally:
        backend.shutdown()

    config_dump = config.model_dump()
    config_dump["weight_precision"] = weight_precision
    config_dump["compute_precision"] = compute_precision

    return BenchmarkResultV1(
        schema_version="1.0.0",
        metadata=metadata,
        system=system_info,
        config=config_dump,
        summary=summary,
        runs=all_runs,
        output={
            "sample_generated_text": last_text,
        },
    )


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
