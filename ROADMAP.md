# Local LLM Bench Roadmap (v0.1.0 → v2.0.0)

## v1.0.0 — Single-GPU Offline Benchmarking (Completed on `v1-dev`)
- [x] CLI (`system`, `run`, `sweep`, `compare`) with YAML/JSON `--config` support
- [x] `TransformersBackend` with CUDA sync boundaries, pre-allocated attention mask, `dtype` selection, and context validation
- [x] Fixed-length (`--ignore-eos`) and natural (`--natural-eos`) generation policies
- [x] Token-ID parity validation against Hugging Face `model.generate()`
- [x] TTFT, Decode Latency, E2E Latency, TPOT, Decode & E2E throughput, zero/single-token `None` semantics
- [x] PyTorch allocated/reserved GiB + exception-safe NVML device peak memory monitor
- [x] Versioned `BenchmarkResultV1` schema (`1.0.0`), JSON & CSV export, SVG charts, and `docs/V1_VALIDATION.md`

## v2.0.0 — Multi-Backend, HTTP Serving & Telemetry (Implemented on `v2-dev`)
- [x] Backend registry, capability descriptors, and `llm-bench backends` command
- [x] `LlamaCppBackend` + `LlamaCppServingAdapter` (mocked unit tests pass; local hardware run blocked by missing `llama-cpp-python`/GGUF)
- [x] `VLLMBackend` + `VLLMServingAdapter` (compatibility gating & adapter tests pass; local hardware run blocked by Python 3.15 / 4 GiB / no Tensor Cores / missing `vllm`)
- [x] `llm-bench serve-bench` async HTTP client, incremental `SSEParser`, streaming/non-streaming modes, error/timeout classification
- [x] Closed-loop (virtual users) & open-loop (constant / seeded Poisson with bounded pending queue & drop tracking) workload generators
- [x] Serving summary stats with P50, P90, P95, P99 and sample-size warnings
- [x] Timestamped NVML + `/proc` `SystemTelemetryMonitor` with `--remote` safety guard
- [x] `BenchmarkResultV2` (`2.0.0`), explicit `v1 -> v2` migration, mismatch detection in `compare`, and `llm-bench plot` SVG charts
- [x] 41 passing automated tests + 2 explicitly skipped blocked hardware tests, real GPU serving experiments (`100` req/level), and complete documentation
