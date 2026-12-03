from __future__ import annotations

import asyncio
import datetime
import uuid

from llm_bench.backends.registry import get_registry
from llm_bench.benchmark import get_git_commit
from llm_bench.gpu import get_system_info
from llm_bench.schemas import BackendInfo, BenchmarkResultV2, ExperimentMetadata, SystemInfo
from llm_bench.serving.metrics import compute_serving_summary
from llm_bench.serving.workload import (
    ServingWorkloadConfig,
    generate_workload_items,
    run_closed_loop,
    run_open_loop,
)
from llm_bench.telemetry.monitor import SystemTelemetryMonitor


async def run_serving_benchmark_async(cfg: ServingWorkloadConfig) -> BenchmarkResultV2:
    reg = get_registry()
    adapter = reg.create_serving_adapter(cfg.backend) if cfg.backend in reg.list_names() else reg.create_serving_adapter("openai")
    items = generate_workload_items(cfg)

    monitor = SystemTelemetryMonitor(
        interval_s=cfg.telemetry_interval_s,
        is_remote_server=cfg.is_remote,
        enabled=cfg.enable_telemetry,
    )

    monitor.start()
    try:
        if cfg.mode == "closed-loop":
            requests, dropped, wall_s = await run_closed_loop(cfg, items, adapter=adapter)
        else:
            requests, dropped, wall_s = await run_open_loop(cfg, items, adapter=adapter)
    finally:
        telemetry_summary = monitor.stop()

    summary, errors, warnings = compute_serving_summary(requests, dropped, wall_s)
    if cfg.is_remote:
        warnings.append("Remote server mode: local GPU telemetry disabled; telemetry reflects client-only observation.")

    sys_info = SystemInfo(**get_system_info())
    bench_id = f"serve_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    metadata = ExperimentMetadata(
        benchmark_id=bench_id,
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        git_commit=get_git_commit(),
        command="llm-bench serve-bench",
        tool_version="2.0.0",
    )

    return BenchmarkResultV2(
        schema_version="2.0.0",
        mode="serving",
        metadata=metadata,
        backend=BackendInfo(name=cfg.backend),
        system=sys_info,
        workload=cfg.model_dump(),
        serving_summary=summary,
        requests=requests,
        errors=errors,
        telemetry=telemetry_summary,
        warnings=warnings,
    )


def run_serving_benchmark(cfg: ServingWorkloadConfig) -> BenchmarkResultV2:
    return asyncio.run(run_serving_benchmark_async(cfg))
