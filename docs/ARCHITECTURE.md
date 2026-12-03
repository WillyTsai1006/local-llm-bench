# Architecture & Design: Local LLM Bench (v2.0.0)

## 1. Module Structure (Implemented)

```text
src/llm_bench/
├── cli.py                     # Typer CLI: system, backends, run, sweep, compare, serve-bench, plot
├── config.py                  # Pydantic BenchmarkConfig, SweepConfig, load_config_file (YAML/JSON)
├── schemas.py                 # Versioned BenchmarkResultV1 (1.0.0) & BenchmarkResultV2 (2.0.0) + migrate_v1_to_v2
├── benchmark.py               # Offline experiment orchestrator (cold run, warm-ups, measured runs)
├── sweep.py                   # Prompt-length x output-length matrix runner
├── comparator.py              # Cross-run/cross-backend loader, comparability checker, Rich tables
├── result.py                  # JSON & CSV serializers (runs, summaries, serving requests, telemetry)
├── charts.py                  # Pure-Python deterministic SVG line, bar, and telemetry timeline charts
├── metrics.py                 # Throughput, TPOT, R-7 linear interpolation percentiles, summarize()
├── gpu.py                     # SystemInfo discovery + NvmlMemoryMonitor (offline peak VRAM)
│
├── backends/
│   ├── base.py                # BaseInferenceBackend (offline) & BaseServingAdapter (HTTP) + BackendCapabilities
│   ├── registry.py            # BackendRegistry & detect_all()
│   ├── transformers.py        # TransformersBackend (generate + stream_generate) & OpenAIServingAdapter
│   ├── llamacpp.py            # LlamaCppBackend (GGUF) & LlamaCppServingAdapter
│   └── vllm.py                # VLLMBackend (hardware/VRAM gated) & VLLMServingAdapter
│
├── serving/
│   ├── sse.py                 # Incremental SSEParser (partial lines, usage extraction, parse errors)
│   ├── client.py              # Async httpx2 streaming/non-streaming client + error classification
│   ├── workload.py            # Synthetic/dataset workload generator, run_closed_loop, run_open_loop
│   ├── metrics.py             # compute_serving_summary, ErrorRecord, sample-size warnings
│   ├── runner.py              # run_serving_benchmark_async combining workload + SystemTelemetryMonitor
│   └── local_server.py        # Built-in h11 + asyncio OpenAI-compatible server (mock & live GPU modes)
│
└── telemetry/
    └── monitor.py             # SystemTelemetryMonitor (NVML GPU sensors + Linux /proc CPU/RAM/RSS)
```

## 2. Key Architectural Boundaries
1. **Offline vs. Serving Separation:** `BaseInferenceBackend` governs in-process model loading and CUDA-synchronized generation; `BaseServingAdapter` + `serving/` govern HTTP/SSE request dispatch, queuing, and client-side timing.
2. **Remote Telemetry Safety:** `SystemTelemetryMonitor(..., is_remote_server=True)` disables local GPU/CPU polling and records `telemetry_scope="disabled_remote_server"`, preventing client host hardware metrics from masquerading as server GPU metrics.
3. **Zero-Dependency SVG Rendering:** `charts.py` produces self-contained SVG artifacts directly from Python without requiring `matplotlib` at runtime.
