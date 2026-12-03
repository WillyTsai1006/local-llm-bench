from typing import Callable

from llm_bench.backends.base import (
    BackendCapabilities,
    BaseInferenceBackend,
    BaseServingAdapter,
)
from llm_bench.backends.llamacpp import LlamaCppBackend, LlamaCppServingAdapter
from llm_bench.backends.transformers import OpenAIServingAdapter, TransformersBackend
from llm_bench.backends.vllm import VLLMBackend, VLLMServingAdapter


class BackendRegistry:
    def __init__(self) -> None:
        self._offline_factories: dict[str, Callable[[], BaseInferenceBackend]] = {}
        self._serving_adapters: dict[str, Callable[[], BaseServingAdapter]] = {}

    def register_offline(self, name: str, factory: Callable[[], BaseInferenceBackend]) -> None:
        self._offline_factories[name] = factory

    def register_serving_adapter(self, name: str, factory: Callable[[], BaseServingAdapter]) -> None:
        self._serving_adapters[name] = factory

    def list_names(self) -> list[str]:
        return list(dict.fromkeys(list(self._offline_factories.keys()) + list(self._serving_adapters.keys())))

    def create_offline_backend(self, name: str) -> BaseInferenceBackend:
        if name not in self._offline_factories:
            available = ", ".join(self._offline_factories.keys())
            raise ValueError(f"Unknown offline backend '{name}'. Available: {available}")
        return self._offline_factories[name]()

    def create_serving_adapter(self, name: str) -> BaseServingAdapter:
        if name not in self._serving_adapters:
            available = ", ".join(self._serving_adapters.keys())
            raise ValueError(f"Unknown serving adapter '{name}'. Available: {available}")
        return self._serving_adapters[name]()

    def detect_all(self) -> list[BackendCapabilities]:
        caps: list[BackendCapabilities] = []
        for factory in self._offline_factories.values():
            backend = factory()
            caps.append(backend.capabilities())
        return caps


_DEFAULT_REGISTRY: BackendRegistry | None = None


def get_registry() -> BackendRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        reg = BackendRegistry()
        reg.register_offline("transformers", TransformersBackend)
        reg.register_offline("llamacpp", LlamaCppBackend)
        reg.register_offline("vllm", VLLMBackend)
        reg.register_serving_adapter("openai", lambda: OpenAIServingAdapter("openai"))
        reg.register_serving_adapter("transformers", lambda: OpenAIServingAdapter("transformers"))
        reg.register_serving_adapter("llamacpp", LlamaCppServingAdapter)
        reg.register_serving_adapter("vllm", VLLMServingAdapter)
        _DEFAULT_REGISTRY = reg
    return _DEFAULT_REGISTRY
