from abc import ABC, abstractmethod
from typing import Any
from pydantic import BaseModel, Field


class BackendCapabilities(BaseModel):
    name: str
    version: str | None = None
    installed: bool = True
    hardware_compatible: bool = True
    execution_modes: list[str] = Field(default_factory=lambda: ["offline"])
    supported_precisions: list[str] = Field(default_factory=list)
    supports_quantization: list[str] = Field(default_factory=list)
    supports_cuda: bool = False
    supports_cpu: bool = True
    supports_static_batching: bool = False
    supports_dynamic_batching: bool = False
    supports_continuous_batching: bool = False
    supports_prefix_caching: bool = False
    unavailable_features: dict[str, str] = Field(default_factory=dict)


class GenerationOutput(BaseModel):
    text: str
    prompt_tokens: int
    generated_tokens: int
    generated_token_ids: list[int]
    batch_size: int = 1
    ttft_s: float | None = None
    decode_latency_s: float | None = None
    e2e_latency_s: float
    decode_throughput_tok_s: float | None = None
    e2e_throughput_tok_s: float | None = None
    tpot_ms: float | None = None
    pytorch_peak_allocated_gib: float | None = None
    pytorch_peak_reserved_gib: float | None = None
    nvml_peak_used_gib: float | None = None
    nvml_baseline_used_gib: float | None = None


class BaseInferenceBackend(ABC):
    @abstractmethod
    def load_model(self, config: Any) -> float:
        """Load model weights onto device and return load latency in seconds."""
        pass

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        fixed_prompt_tokens: int | None = None,
        batch_size: int = 1,
        seed: int | None = 42,
        enable_telemetry: bool = True,
        telemetry_interval: float = 0.01,
    ) -> GenerationOutput:
        """Execute single inference pass and return measured tokens and timings."""
        pass

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Return backend capability metadata."""
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Clean up GPU resources and caches."""
        pass


class BaseServingAdapter(ABC):
    """Distinct interface for HTTP serving inference endpoints (v2.0)."""

    @abstractmethod
    def backend_name(self) -> str:
        pass

    @abstractmethod
    def build_completion_payload(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        stream: bool = True,
        temperature: float = 0.0,
        ignore_eos: bool = True,
    ) -> dict[str, Any]:
        pass

    @abstractmethod
    def endpoint_path(self) -> str:
        pass
