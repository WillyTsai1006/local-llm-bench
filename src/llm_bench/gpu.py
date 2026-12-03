from __future__ import annotations

import importlib.metadata
import platform
import threading
import time
from typing import Any

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

try:
    from pynvml import (
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetName,
        nvmlInit,
        nvmlShutdown,
        nvmlSystemGetDriverVersion,
    )
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


def get_dependency_versions() -> dict[str, str]:
    pkgs = [
        "torch",
        "transformers",
        "tokenizers",
        "pydantic",
        "numpy",
        "typer",
        "rich",
        "nvidia-ml-py",
        "httpx2",
        "h11",
        "PyYAML",
    ]
    versions: dict[str, str] = {}
    for pkg in pkgs:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def get_system_info() -> dict[str, Any]:
    gpu_name = None
    vram_gib = None
    driver_version = None
    cuda_compute_capability = None

    if NVML_AVAILABLE:
        try:
            nvmlInit()
            handle = nvmlDeviceGetHandleByIndex(0)
            memory = nvmlDeviceGetMemoryInfo(handle)
            gpu_name = nvmlDeviceGetName(handle)
            if isinstance(gpu_name, bytes):
                gpu_name = gpu_name.decode("utf-8")
            vram_gib = memory.total / (1024**3)
            driver_version = nvmlSystemGetDriverVersion()
            if isinstance(driver_version, bytes):
                driver_version = driver_version.decode("utf-8")
        except Exception:
            pass
        finally:
            try:
                nvmlShutdown()
            except Exception:
                pass

    if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
        try:
            cap = torch.cuda.get_device_capability(0)
            cuda_compute_capability = f"{cap[0]}.{cap[1]}"
            if not gpu_name:
                gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            pass

    cpu_model = platform.processor() or "Unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    host_ram_gib = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if "MemTotal" in line:
                    total_kb = int(line.split()[1])
                    host_ram_gib = total_kb / (1024 * 1024)
                    break
    except Exception:
        pass

    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__ if (TORCH_AVAILABLE and torch is not None) else None,
        "cuda_available": bool(torch.cuda.is_available()) if (TORCH_AVAILABLE and torch is not None) else bool(gpu_name),
        "cuda_runtime": torch.version.cuda if (TORCH_AVAILABLE and torch is not None and hasattr(torch.version, "cuda")) else None,
        "driver_version": driver_version,
        "gpu_name": gpu_name,
        "gpu_compute_capability": cuda_compute_capability,
        "vram_total_gib": vram_gib,
        "cpu_model": cpu_model,
        "host_ram_gib": host_ram_gib,
        "dependency_versions": get_dependency_versions(),
    }


class NvmlMemoryMonitor:
    def __init__(self, interval: float = 0.01, device_index: int = 0):
        self.interval = interval
        self.device_index = device_index
        self.peak_used_bytes = 0
        self.baseline_used_bytes = 0
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._initialized = False
        self._handle = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def start(self) -> None:
        if not NVML_AVAILABLE:
            return

        try:
            nvmlInit()
            self._handle = nvmlDeviceGetHandleByIndex(self.device_index)
            self._initialized = True
            mem = nvmlDeviceGetMemoryInfo(self._handle)
            self.baseline_used_bytes = mem.used
            self.peak_used_bytes = mem.used
        except Exception:
            self._initialized = False
            return

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._sample,
            daemon=True,
        )
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop_event.is_set():
            try:
                mem = nvmlDeviceGetMemoryInfo(self._handle)
                if mem.used > self.peak_used_bytes:
                    self.peak_used_bytes = mem.used
            except Exception:
                break
            time.sleep(self.interval)

    def stop(self) -> float | None:
        if not self._initialized:
            return None

        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

        try:
            mem = nvmlDeviceGetMemoryInfo(self._handle)
            if mem.used > self.peak_used_bytes:
                self.peak_used_bytes = mem.used
        except Exception:
            pass
        finally:
            try:
                nvmlShutdown()
            except Exception:
                pass
            self._initialized = False

        return self.peak_used_bytes / (1024**3)

    def get_baseline_gib(self) -> float | None:
        if not self.baseline_used_bytes:
            return None
        return self.baseline_used_bytes / (1024**3)
