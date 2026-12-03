import json
from pathlib import Path
from typing import Any, Literal
import yaml
from pydantic import BaseModel, Field, field_validator


class BenchmarkConfig(BaseModel):
    model: str = Field(..., description="Model identifier on Hugging Face or local path")
    model_revision: str = Field("main", description="Git revision/branch/tag of the model")
    tokenizer: str | None = Field(None, description="Tokenizer identifier or path if different")
    tokenizer_revision: str = Field("main", description="Git revision of tokenizer")
    device: str = Field("cuda", description="Device target (cuda, cpu)")
    precision: Literal["float16", "bfloat16", "float32"] = Field("float16", description="Model compute dtype")
    prompt: str = Field("Explain Linux virtual memory in simple terms.", description="Benchmark prompt")
    prompt_tokens: int | None = Field(None, ge=1, description="Fixed prompt token length if synthetic")
    max_new_tokens: int = Field(64, ge=0, description="Max generated tokens")
    batch_size: int = Field(1, ge=1, description="Static batch size for offline batched inference")
    ignore_eos: bool = Field(True, description="If True, ignore EOS to ensure fixed-length generation")
    temperature: float = Field(0.0, ge=0.0, description="Sampling temperature (0.0 for greedy)")
    top_p: float = Field(1.0, gt=0.0, le=1.0, description="Top-p nucleus sampling")
    seed: int = Field(42, description="Random seed for reproducibility")
    runs: int = Field(5, ge=1, description="Number of measured benchmark runs")
    warmup_runs: int = Field(1, ge=0, description="Number of warm-up runs (discarded from statistics)")
    local_files_only: bool = Field(False, description="Prioritize or force offline local cache loading")
    backend: str = Field("transformers", description="Inference backend name")
    telemetry_interval: float = Field(0.01, gt=0.0, description="Sampling interval for telemetry monitor (seconds)")
    enable_telemetry: bool = Field(True, description="Enable background hardware telemetry")
    n_ctx: int = Field(2048, ge=128, description="Context window size (used by llama.cpp / vLLM)")
    n_gpu_layers: int = Field(-1, description="GPU layers to offload (-1 = all, used by llama.cpp)")
    gpu_memory_utilization: float = Field(0.75, gt=0.05, le=0.98, description="Target VRAM fraction (vLLM)")
    enforce_eager: bool = Field(True, description="Disable CUDA graph capture to conserve VRAM (vLLM)")

    @field_validator("device")
    @classmethod
    def validate_device(cls, v: str) -> str:
        allowed = {"cuda", "cpu"}
        if v not in allowed and not v.startswith("cuda:"):
            raise ValueError(f"Unsupported device '{v}'. Expected 'cuda', 'cuda:<idx>', or 'cpu'.")
        return v


class SweepConfig(BaseModel):
    model: str
    model_revision: str = "main"
    prompt_lengths: list[int] = Field(default_factory=lambda: [32, 128, 512])
    output_lengths: list[int] = Field(default_factory=lambda: [32, 64, 128])
    precision: Literal["float16", "bfloat16", "float32"] = "float16"
    runs: int = Field(5, ge=1)
    warmup_runs: int = Field(1, ge=0)
    batch_size: int = Field(1, ge=1)
    ignore_eos: bool = True
    local_files_only: bool = True
    device: str = "cuda"
    backend: str = "transformers"
    output_dir: str = "results/sweep"


def load_config_file(path: str, model_cls: type[BaseModel]) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in {".yaml", ".yml"}:
        raw = yaml.safe_load(text) or {}
    elif p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raise ValueError(f"Unsupported config file extension '{p.suffix}'. Use .yaml, .yml, or .json.")
    return model_cls.model_validate(raw)
