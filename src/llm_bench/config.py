from typing import Any, Literal
from pydantic import BaseModel, Field, model_validator


class BenchmarkConfig(BaseModel):
    model: str = Field(..., description="Model identifier on Hugging Face or local path")
    model_revision: str = Field("main", description="Git revision/branch/tag of the model")
    tokenizer: str | None = Field(None, description="Tokenizer identifier or path if different")
    tokenizer_revision: str = Field("main", description="Git revision of tokenizer")
    device: str = Field("cuda", description="Device target (cuda, cpu)")
    precision: Literal["float16", "bfloat16", "float32"] = Field("float16", description="Model compute dtype")
    prompt: str = Field("Explain Linux virtual memory in simple terms.", description="Benchmark prompt")
    prompt_tokens: int | None = Field(None, description="Fixed prompt token length if synthetic/truncated")
    max_new_tokens: int = Field(64, ge=0, description="Max generated tokens")
    ignore_eos: bool = Field(True, description="If True, ignore EOS to ensure fixed-length generation")
    temperature: float = Field(0.0, ge=0.0, description="Sampling temperature (0.0 for greedy)")
    top_p: float = Field(1.0, ge=0.0, le=1.0, description="Top-p nucleus sampling")
    seed: int = Field(42, description="Random seed for reproducibility")
    runs: int = Field(5, ge=1, description="Number of measured benchmark runs")
    warmup_runs: int = Field(1, ge=0, description="Number of warm-up runs (discarded from statistics)")
    local_files_only: bool = Field(False, description="Prioritize or force offline local cache loading")
    backend: str = Field("transformers", description="Inference backend name")
    telemetry_interval: float = Field(0.01, gt=0.0, description="Sampling interval for telemetry monitor (seconds)")
    enable_telemetry: bool = Field(True, description="Enable background hardware telemetry")


class SweepConfig(BaseModel):
    model: str
    prompt_lengths: list[int] = Field(default_factory=lambda: [32, 128, 512])
    output_lengths: list[int] = Field(default_factory=lambda: [32, 64, 128])
    precision: Literal["float16", "bfloat16", "float32"] = "float16"
    runs: int = 3
    warmup_runs: int = 1
    ignore_eos: bool = True
    device: str = "cuda"
    output_dir: str = "results/sweep"
