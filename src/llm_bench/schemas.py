from typing import Any
from pydantic import BaseModel, Field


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
    tool_version: str = "1.0.0"
    resolved_model_revision: str | None = None
    resolved_tokenizer_revision: str | None = None
    max_position_embeddings: int | None = None


class BenchmarkResultV1(BaseModel):
    schema_version: str = Field("1.0.0", description="Result schema specification version")
    metadata: ExperimentMetadata
    system: SystemInfo
    config: dict[str, Any]
    summary: BenchmarkSummary
    runs: list[SingleRunMetric]
    output: dict[str, Any] = Field(default_factory=dict)
