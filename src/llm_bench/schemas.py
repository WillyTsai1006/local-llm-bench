from typing import Any, Literal
from pydantic import BaseModel, Field

from llm_bench.backends.base import BackendCapabilities


ErrorType = Literal[
    "timeout",
    "connection_error",
    "http_429",
    "http_4xx",
    "http_5xx",
    "parse_error",
    "cancelled",
    "dropped_overload",
]


class SummaryStats(BaseModel):
    mean: float
    median: float
    min: float
    max: float
    std: float
    p90: float | None = None
    p95: float | None = None
    p99: float | None = None


class SystemInfo(BaseModel):
    python_version: str
    torch_version: str | None = None
    cuda_available: bool = False
    cuda_runtime: str | None = None
    driver_version: str | None = None
    gpu_name: str | None = None
    gpu_compute_capability: str | None = None
    vram_total_gib: float | None = None
    cpu_model: str | None = None
    host_ram_gib: float | None = None
    dependency_versions: dict[str, str] = Field(default_factory=dict)


class SingleRunMetric(BaseModel):
    run_index: int
    is_warmup: bool = False
    is_cold: bool = False
    batch_size: int = 1
    prompt_tokens: int
    generated_tokens: int
    e2e_latency_s: float
    ttft_s: float | None = None
    decode_latency_s: float | None = None
    decode_throughput_tok_s: float | None = None
    e2e_throughput_tok_s: float | None = None
    tpot_ms: float | None = None
    pytorch_peak_allocated_gib: float | None = None
    pytorch_peak_reserved_gib: float | None = None
    nvml_peak_used_gib: float | None = None
    generated_token_ids: list[int] | None = None


class BenchmarkSummary(BaseModel):
    first_inference_latency_s: float | None = None
    model_load_latency_s: float | None = None
    e2e_latency_s: SummaryStats
    ttft_s: SummaryStats | None = None
    decode_latency_s: SummaryStats | None = None
    decode_throughput_tok_s: SummaryStats | None = None
    e2e_throughput_tok_s: SummaryStats | None = None
    tpot_ms: SummaryStats | None = None
    pytorch_peak_allocated_gib: float | None = None
    pytorch_peak_reserved_gib: float | None = None
    nvml_peak_used_gib: float | None = None
    nvml_baseline_used_gib: float | None = None
    nvml_delta_used_gib: float | None = None


class ExperimentMetadata(BaseModel):
    benchmark_id: str
    timestamp_utc: str
    git_commit: str | None = None
    command: str | None = None
    tool_version: str = "2.0.0"
    resolved_model_revision: str | None = None
    resolved_tokenizer_revision: str | None = None
    max_position_embeddings: int | None = None
    weight_precision: str | None = None
    compute_precision: str | None = None


class BenchmarkResultV1(BaseModel):
    schema_version: str = Field("1.0.0", description="Result schema specification version")
    metadata: ExperimentMetadata
    system: SystemInfo
    config: dict[str, Any]
    summary: BenchmarkSummary
    runs: list[SingleRunMetric]
    output: dict[str, Any] = Field(default_factory=dict)


class RequestMetric(BaseModel):
    request_id: int
    scheduled_submit_s: float
    actual_submit_s: float
    queue_delay_s: float
    first_chunk_latency_s: float | None = None
    client_ttft_s: float | None = None
    e2e_latency_s: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    expected_output_tokens: int | None = None
    finish_reason: str | None = None
    workload_compliant: bool = True
    compliance_violation: str | None = None
    token_count_source: Literal["usage", "estimated_chunks", "none"] = "none"
    chunk_count: int = 0
    inter_chunk_latency_ms: list[float] = Field(default_factory=list)
    tpot_ms: float | None = None
    status_code: int | None = None
    success: bool = False
    error_type: ErrorType | None = None
    error_message: str | None = None


class ErrorRecord(BaseModel):
    error_type: str
    count: int
    sample_message: str | None = None


class ServingSummary(BaseModel):
    total_requests: int
    successful_requests: int
    failed_requests: int
    timeout_requests: int
    dropped_requests: int
    compliant_requests: int = 0
    non_compliant_requests: int = 0
    workload_compliance_rate: float = 1.0
    is_workload_compliant: bool = True
    success_rate: float
    failure_rate: float
    timeout_rate: float
    total_wall_time_s: float
    request_throughput_req_s: float
    aggregate_output_token_throughput_tok_s: float
    aggregate_input_token_throughput_tok_s: float
    total_prompt_tokens: int
    total_output_tokens: int
    e2e_latency_s: SummaryStats | None = None
    client_ttft_s: SummaryStats | None = None
    first_chunk_latency_s: SummaryStats | None = None
    tpot_ms: SummaryStats | None = None
    inter_chunk_latency_ms: SummaryStats | None = None
    queue_delay_s: SummaryStats | None = None
    percentile_method: str = "linear_interpolation_r7"


class TelemetrySample(BaseModel):
    timestamp_utc: str
    elapsed_s: float
    gpu_memory_used_mib: float | None = None
    gpu_memory_total_mib: float | None = None
    gpu_util_percent: float | None = None
    gpu_mem_util_percent: float | None = None
    gpu_power_watts: float | None = None
    gpu_temp_c: float | None = None
    gpu_sm_clock_mhz: float | None = None
    gpu_mem_clock_mhz: float | None = None
    host_cpu_util_percent: float | None = None
    host_ram_used_gib: float | None = None
    host_ram_total_gib: float | None = None
    process_rss_mib: float | None = None


class TelemetrySummary(BaseModel):
    telemetry_scope: Literal["local_device", "disabled_remote_server", "disabled"] = "local_device"
    sampling_interval_s: float
    sample_count: int = 0
    supported_sensors: list[str] = Field(default_factory=list)
    unsupported_sensors: dict[str, str] = Field(default_factory=dict)
    gpu_memory_used_mib_stats: dict[str, float] | None = None
    gpu_util_percent_stats: dict[str, float] | None = None
    gpu_power_watts_stats: dict[str, float] | None = None
    gpu_temp_c_stats: dict[str, float] | None = None
    host_cpu_util_percent_stats: dict[str, float] | None = None
    host_ram_used_gib_stats: dict[str, float] | None = None
    process_rss_mib_stats: dict[str, float] | None = None
    samples: list[TelemetrySample] = Field(default_factory=list)


class BackendInfo(BaseModel):
    name: str
    version: str | None = None
    capabilities: BackendCapabilities | None = None


class BenchmarkResultV2(BaseModel):
    schema_version: str = Field("2.0.0", description="Result schema specification version")
    mode: Literal["offline", "serving"]
    metadata: ExperimentMetadata
    backend: BackendInfo
    system: SystemInfo
    workload: dict[str, Any]
    offline_summary: BenchmarkSummary | None = None
    serving_summary: ServingSummary | None = None
    runs: list[SingleRunMetric] = Field(default_factory=list)
    requests: list[RequestMetric] = Field(default_factory=list)
    errors: list[ErrorRecord] = Field(default_factory=list)
    telemetry: TelemetrySummary | None = None
    warnings: list[str] = Field(default_factory=list)
    output: dict[str, Any] = Field(default_factory=dict)


def migrate_v1_to_v2(v1: BenchmarkResultV1) -> BenchmarkResultV2:
    """Explicitly migrate a v1.0.0 offline benchmark result into the v2.0.0 contract."""
    backend_name = str(v1.config.get("backend", "transformers"))
    return BenchmarkResultV2(
        schema_version="2.0.0",
        mode="offline",
        metadata=v1.metadata,
        backend=BackendInfo(name=backend_name),
        system=v1.system,
        workload=dict(v1.config),
        offline_summary=v1.summary,
        runs=v1.runs,
        warnings=["Migrated from schema_version 1.0.0"],
        output=v1.output,
    )
