# Local LLM Bench v2.0.0 — Final Engineering Report

## 1. Executive Summary
`local-llm-bench` has been evolved from the v0.1.0 prototype through a verified v1.0.0 single-GPU correctness gate (`v1-dev`, commit `fa04f41`) to a modular v2.0.0 offline and HTTP serving benchmarking framework (`v2-dev`).

## 2. Delivered Architecture
- **Core CLI (`src/llm_bench/cli.py`):** `system`, `backends`, `run`, `sweep`, `compare`, `serve-bench`, `plot`.
- **Backend Abstraction & Registry (`src/llm_bench/backends/`):** `BaseInferenceBackend` (offline) separated from `BaseServingAdapter` (HTTP serving), supporting `transformers`, `llamacpp`, and `vllm` with explicit capability descriptors and hardware/dependency detection.
- **Serving & Concurrent Load Engine (`src/llm_bench/serving/`):** Async `httpx2` client, incremental `SSEParser`, closed-loop virtual users, open-loop constant/Poisson load generator with bounded pending queues, statistical percentile metrics (`P50/P90/P95/P99`), and `LocalOpenAIServer` (`mock` + live GPU `transformers` streaming).
- **Telemetry (`src/llm_bench/telemetry/monitor.py`):** Timestamped NVML + Linux `/proc` sampling with per-sensor unsupported fallbacks and strict remote-server guard (`disabled_remote_server`).
- **Contracts, Migration & Visualization (`schemas.py`, `result.py`, `comparator.py`, `charts.py`):** Versioned `BenchmarkResultV1` and `BenchmarkResultV2` schemas, `v1 -> v2` migration, comparability mismatch warnings, CSV exporters, and pure-Python SVG charts.

## 3. Empirical Validation Summary
- **Automated Tests:** `45 passed, 2 skipped, 0 failed` (`pytest -v tests/`). The 2 skipped tests are `test_llamacpp_real_execution` and `test_vllm_real_execution`.
- **Real GPU Parity & Profiler Diagnostics:** Verified token-ID parity with `model.generate()` (`batch=1` and `batch=2`), KV-cache growth (`get_seq_length()`), `torch.profiler` root-cause explanation of TTFT tiling / `batch>=2` / BF16 prefill kernels (see `docs/FINAL_AUDIT.md`), 5-run input/output sweeps, interleaved telemetry trials, precision/batching studies, and 100-request closed-loop & open-loop live GPU HTTP serving sweeps on GTX 1650 Max-Q (`Qwen/Qwen2.5-0.5B`).
- **Package Hygiene:** `local_llm_bench-2.0.0-py3-none-any.whl` built and verified in an isolated environment without optional backend dependencies.
- **Blockers:** Real hardware execution of `llamacpp` and `vllm` backends remains blocked locally because `llama-cpp-python`/GGUF weights and `vllm` (Python 3.15.2 + 4 GiB GTX 1650 Max-Q without Tensor Cores) are absent in the host environment.
