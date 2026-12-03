from typing import Any, Callable

from llm_bench.backends.base import BackendCapabilities, BaseInferenceBackend
from llm_bench.backends.transformers import TransformersBackend


class BackendRegistry:
    def __init__(self) -> None:
        self._offline_factories: dict[str, Callable[[], BaseInferenceBackend]] = {}

    def register_offline(self, name: str, factory: Callable[[], BaseInferenceBackend]) -> None:
        self._offline_factories[name] = factory

    def list_names(self) -> list[str]:
        return list(self._offline_factories.keys())

    def create_offline_backend(self, name: str) -> BaseInferenceBackend:
        if name not in self._offline_factories:
            available = ", ".join(self._offline_factories.keys())
            raise ValueError(f"Unknown inference backend '{name}'. Available: {available}")
        return self._offline_factories[name]()

    def detect_all(self) -> list[BackendCapabilities]:
        caps: list[BackendCapabilities] = []
        for name, factory in self._offline_factories.items():
            backend = factory()
            caps.append(backend.capabilities())
        return caps


_DEFAULT_REGISTRY: BackendRegistry | None = None


def get_registry() -> BackendRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        reg = BackendRegistry()
        reg.register_offline("transformers", TransformersBackend)
        _DEFAULT_REGISTRY = reg
    return _DEFAULT_REGISTRY
