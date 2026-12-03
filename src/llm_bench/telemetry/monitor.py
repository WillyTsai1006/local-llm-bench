from __future__ import annotations

import datetime
import os
import threading
import time
from typing import Any, Literal

from llm_bench.metrics import summarize
from llm_bench.schemas import TelemetrySample, TelemetrySummary

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


def _read_proc_cpu_times() -> tuple[int, int] | None:
    try:
        with open("/proc/stat", "r", encoding="utf-8") as f:
            line = f.readline()
        parts = line.split()
        if parts[0] != "cpu":
            return None
        nums = [int(x) for x in parts[1:]]
        idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
        total = sum(nums)
        return idle, total
    except Exception:
        return None


def _read_proc_meminfo() -> tuple[float | None, float | None]:
    try:
        mem_total_kb = None
        mem_avail_kb = None
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                if mem_total_kb is not None and mem_avail_kb is not None:
                    break
        if mem_total_kb is None:
            return None, None
        total_gib = mem_total_kb / (1024 * 1024)
        used_gib = ((mem_total_kb - mem_avail_kb) / (1024 * 1024)) if mem_avail_kb is not None else None
        return used_gib, total_gib
    except Exception:
        return None, None


def _read_process_rss_mib() -> float | None:
    try:
        with open(f"/proc/{os.getpid()}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return None


class SystemTelemetryMonitor:
    """Timestamped GPU (NVML) and host/process (/proc) telemetry sampler."""

    def __init__(
        self,
        interval_s: float = 0.1,
        device_index: int = 0,
        is_remote_server: bool = False,
        enabled: bool = True,
    ) -> None:
        self.interval_s = interval_s
        self.device_index = device_index
        self.is_remote_server = is_remote_server
        self.enabled = enabled
        self.samples: list[TelemetrySample] = []
        self.supported_sensors: set[str] = set()
        self.unsupported_sensors: dict[str, str] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml_initialized = False
        self._handle = None
        self._t0 = 0.0
        self._prev_cpu: tuple[int, int] | None = None

    def __enter__(self) -> "SystemTelemetryMonitor":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def start(self) -> None:
        self.samples = []
        self.supported_sensors = set()
        self.unsupported_sensors = {}

        if not self.enabled or self.is_remote_server:
            return

        if NVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                self._nvml_initialized = True
            except Exception as exc:
                self._nvml_initialized = False
                self.unsupported_sensors["nvml"] = str(exc)
        else:
            self.unsupported_sensors["nvml"] = "pynvml not installed"

        self._t0 = time.perf_counter()
        self._prev_cpu = _read_proc_cpu_times()
        self._stop_event.clear()
        self._sample_once()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        while not self._stop_event.wait(self.interval_s):
            self._sample_once()

    def _query_nvml(self, name: str, fn) -> float | None:
        if not self._nvml_initialized or self._handle is None:
            return None
        try:
            val = float(fn())
            self.supported_sensors.add(name)
            return val
        except Exception as exc:
            self.unsupported_sensors.setdefault(name, str(exc))
            return None

    def _sample_once(self) -> None:
        now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
        elapsed = time.perf_counter() - self._t0

        mem_used = None
        mem_total = None
        if self._nvml_initialized and self._handle is not None:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                mem_used = mem.used / (1024**2)
                mem_total = mem.total / (1024**2)
                self.supported_sensors.add("gpu_memory")
            except Exception as exc:
                self.unsupported_sensors.setdefault("gpu_memory", str(exc))

        gpu_util = None
        gpu_mem_util = None
        if self._nvml_initialized and self._handle is not None:
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(self._handle)
                gpu_util = float(util.gpu)
                gpu_mem_util = float(util.memory)
                self.supported_sensors.add("gpu_utilization")
            except Exception as exc:
                self.unsupported_sensors.setdefault("gpu_utilization", str(exc))

        power_w = self._query_nvml(
            "gpu_power_watts",
            lambda: pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0,
        )
        temp_c = self._query_nvml(
            "gpu_temp_c",
            lambda: pynvml.nvmlDeviceGetTemperature(self._handle, pynvml.NVML_TEMPERATURE_GPU),
        )
        sm_clk = self._query_nvml(
            "gpu_sm_clock_mhz",
            lambda: pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_SM),
        )
        mem_clk = self._query_nvml(
            "gpu_mem_clock_mhz",
            lambda: pynvml.nvmlDeviceGetClockInfo(self._handle, pynvml.NVML_CLOCK_MEM),
        )

        cpu_pct = None
        cur_cpu = _read_proc_cpu_times()
        if cur_cpu is not None and self._prev_cpu is not None:
            d_idle = cur_cpu[0] - self._prev_cpu[0]
            d_total = cur_cpu[1] - self._prev_cpu[1]
            if d_total > 0:
                cpu_pct = 100.0 * (1.0 - (d_idle / d_total))
                self.supported_sensors.add("host_cpu")
        self._prev_cpu = cur_cpu

        ram_used, ram_total = _read_proc_meminfo()
        if ram_used is not None:
            self.supported_sensors.add("host_ram")
        rss_mib = _read_process_rss_mib()
        if rss_mib is not None:
            self.supported_sensors.add("process_rss")

        self.samples.append(
            TelemetrySample(
                timestamp_utc=now_utc,
                elapsed_s=elapsed,
                gpu_memory_used_mib=mem_used,
                gpu_memory_total_mib=mem_total,
                gpu_util_percent=gpu_util,
                gpu_mem_util_percent=gpu_mem_util,
                gpu_power_watts=power_w,
                gpu_temp_c=temp_c,
                gpu_sm_clock_mhz=sm_clk,
                gpu_mem_clock_mhz=mem_clk,
                host_cpu_util_percent=cpu_pct,
                host_ram_used_gib=ram_used,
                host_ram_total_gib=ram_total,
                process_rss_mib=rss_mib,
            )
        )

    def stop(self) -> TelemetrySummary:
        if self.is_remote_server:
            return TelemetrySummary(
                telemetry_scope="disabled_remote_server",
                sampling_interval_s=self.interval_s,
                sample_count=0,
                unsupported_sensors={
                    "remote_server": "Local GPU/CPU telemetry disabled for remote endpoint to avoid conflating client host metrics with server GPU metrics."
                },
            )
        if not self.enabled:
            return TelemetrySummary(
                telemetry_scope="disabled",
                sampling_interval_s=self.interval_s,
                sample_count=0,
            )

        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

        try:
            self._sample_once()
        except Exception:
            pass
        finally:
            if self._nvml_initialized:
                try:
                    pynvml.nvmlShutdown()
                except Exception:
                    pass
                self._nvml_initialized = False

        def _stats_for(attr: str) -> dict[str, float] | None:
            vals = [getattr(s, attr) for s in self.samples if getattr(s, attr) is not None]
            return summarize(vals) if vals else None

        return TelemetrySummary(
            telemetry_scope="local_device",
            sampling_interval_s=self.interval_s,
            sample_count=len(self.samples),
            supported_sensors=sorted(self.supported_sensors),
            unsupported_sensors=dict(self.unsupported_sensors),
            gpu_memory_used_mib_stats=_stats_for("gpu_memory_used_mib"),
            gpu_util_percent_stats=_stats_for("gpu_util_percent"),
            gpu_power_watts_stats=_stats_for("gpu_power_watts"),
            gpu_temp_c_stats=_stats_for("gpu_temp_c"),
            host_cpu_util_percent_stats=_stats_for("host_cpu_util_percent"),
            host_ram_used_gib_stats=_stats_for("host_ram_used_gib"),
            process_rss_mib_stats=_stats_for("process_rss_mib"),
            samples=list(self.samples),
        )
