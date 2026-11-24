from abc import ABC, abstractmethod
from typing import Any
from pydantic import BaseModel


class BackendCapabilities(BaseModel):
    name: str
    supported_precisions: list[str]
    supports_quantization: list[str]
    supports_cuda: bool
    supports_cpu: bool
    supports_continuous_batching: bool = False
    supports_prefix_caching: bool = False


class GenerationOutput(BaseModel):
    text: str
    prompt_tokens: int
    generated_tokens: int
    generated_token_ids: list[int]
    ttft_s: float | None = None
    decode_latency_s: float | None = None
    e2e_latency_s: float
    decode_throughput_tok_s: float | None = None
    e2e_throughput_tok_s: float | None = None
    tpot_ms: float | None = None
    pytorch_peak_allocated_gib: float | None = None
    pytorch_peak_reserved_gib: float | None = None
    nvml_peak_used_gib: float | None = None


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
