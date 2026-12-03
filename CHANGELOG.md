# Changelog

All notable changes to `local-llm-bench` are documented in this file.

## [2.0.0] - 2026-12-03

### Added
- **Release Hardening & Audits:**
  - Added regression coverage in `tests/test_result.py` (missing file, corrupt JSON, invalid schema), `batch_size=2` token-ID parity and `cache.get_seq_length()` checks in `tests/test_v1_correctness.py`, and single-token streaming / deterministic constant open-loop checks in `tests/test_serving.py`.
  - Documented `torch.profiler` CUDA kernel traces for FP16/BF16 prefill and batched decode on TU117 in `docs/FINAL_AUDIT.md`, and external validation plans for `llama.cpp` and `vLLM` (including RTX 5060 `8 GiB` Blackwell `sm_120`) in `docs/HARDWARE_COMPATIBILITY.md`.
- **Backend Registry & Multi-Backend Integrations:**
  - `BackendRegistry` with capability discovery and `llm-bench backends` CLI command.
  - Distinct `BaseInferenceBackend` (offline) and `BaseServingAdapter` (HTTP serving) interfaces.
  - `LlamaCppBackend` + `LlamaCppServingAdapter` for GGUF loading, `n_ctx`, `n_gpu_layers`, and runtime CUDA offload verification.
  - `VLLMBackend` + `VLLMServingAdapter` with Python/CUDA/GPU compute capability/Tensor Core/VRAM compatibility gating.
- **HTTP Serving Benchmark Engine (`llm-bench serve-bench`):**
  - Asynchronous `httpx2` streaming (`SSEParser`) and non-streaming OpenAI-compatible client.
  - Strict distinction of `first_chunk_latency_s`, `client_ttft_s`, `inter_chunk_latency_ms`, `tpot_ms`, and `usage`-based vs estimated token counts.
  - Closed-loop virtual user runner and open-loop (`constant` / seeded `poisson`) arrival-rate runner with bounded pending queue (`--max-pending`) and explicit `dropped_overload` / error classification (`timeout`, `http_429`, `http_4xx`, `http_5xx`, `connection_error`, `parse_error`, `cancelled`).
  - Built-in `LocalOpenAIServer` (`mock` and live GPU streaming `transformers` modes).
- **Advanced System Telemetry (`SystemTelemetryMonitor`):**
  - Timestamped NVML sensors (VRAM, GPU util, power W, temperature °C, SM/memory clocks) and Linux `/proc` sensors (host CPU %, RAM GiB, process RSS MiB).
  - Strict `--remote` telemetry guard preventing local GPU metrics from being reported as remote server metrics.
- **v2.0 Schema, Migration & SVG Charts:**
  - `BenchmarkResultV2` (`schema_version: "2.0.0"`), explicit `migrate_v1_to_v2`, and `llm-bench plot` SVG chart generation.
  - Static batching (`--batch-size`) and YAML/JSON `--config` loading in `llm-bench run` and `sweep`.

### Fixed (v1.0 Correctness Gate)
- Replaced deprecated `torch_dtype` with `dtype` in `TransformersBackend`.
- Pre-allocated attention mask buffer and deferred GPU-to-CPU token extraction outside the timed decode loop when `ignore_eos=True`.
- Added `max_position_embeddings` context length validation and zero/single-token metric semantics (`None` when `< 2` tokens).
- Wrapped inference telemetry in `try...finally` to ensure monitor threads and NVML shutdown cleanly on exceptions.
- Fixed `comparator.py` and `result.py` to inspect measured warm runs instead of the cold run for workload metadata.

## [1.0.0] - 2026-11-25
- Initial v1.0 single-GPU offline benchmarking release (`system`, `run`, `sweep`, `compare`).
