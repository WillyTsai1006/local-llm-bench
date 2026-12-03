import time
from unittest.mock import MagicMock, patch
import pytest

from llm_bench.telemetry.monitor import SystemTelemetryMonitor


def test_telemetry_remote_server_guard():
    mon = SystemTelemetryMonitor(interval_s=0.01, is_remote_server=True, enabled=True)
    with mon:
        time.sleep(0.02)
    summary = mon.stop()
    assert summary.telemetry_scope == "disabled_remote_server"
    assert summary.sample_count == 0
    assert "remote_server" in summary.unsupported_sensors


def test_telemetry_unsupported_sensor_fallback_and_exception_cleanup():
    mon = SystemTelemetryMonitor(interval_s=0.01, is_remote_server=False, enabled=True)
    with patch("llm_bench.telemetry.monitor.NVML_AVAILABLE", True), \
         patch("llm_bench.telemetry.monitor.pynvml") as mock_nvml:
        mock_nvml.nvmlDeviceGetHandleByIndex.return_value = "h0"
        mock_nvml.nvmlDeviceGetMemoryInfo.return_value = MagicMock(used=1024**3, total=4 * 1024**3)
        mock_nvml.nvmlDeviceGetUtilizationRates.return_value = MagicMock(gpu=25, memory=10)
        # Simulate unsupported power sensor
        mock_nvml.nvmlDeviceGetPowerUsage.side_effect = RuntimeError("Not Supported")
        mock_nvml.nvmlDeviceGetTemperature.return_value = 55
        mock_nvml.nvmlDeviceGetClockInfo.return_value = 900

        with pytest.raises(ValueError, match="boom"):
            with mon:
                time.sleep(0.03)
                raise ValueError("boom")

        assert mon._thread is not None and not mon._thread.is_alive()
        summary = mon.stop()
        assert summary.telemetry_scope == "local_device"
        assert summary.sample_count >= 1
        assert "gpu_power_watts" in summary.unsupported_sensors
        assert "gpu_memory" in summary.supported_sensors
        assert summary.gpu_temp_c_stats is not None
        assert summary.process_rss_mib_stats is not None
