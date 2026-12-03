# Changelog

All notable changes to `local-llm-bench` are documented in this file.

## [2.0.0] - 2026-12-03

### Added
- **Final RTX 5060 Blackwell (`sm_120`) vLLM Validation & Release Candidate Hardening:**
  - Validated `vllm==0.34.0` + `torch==2.14.0+cu130` end-to-end on RTX 5060 Laptop GPU (WSL2 Ubuntu 24.04): offline fixed-length & natural-EOS inference, `vllm serve` SSE streaming + cancellation, closed-loop concurrency sweep (`c=1,2,4,8`, 100 reqs/level, up to `1,654.72 tok/s`), open-loop Poisson experiments (`15, 40, 60, 150 req/s`, peak `2,281.11 tok/s` with bounded backpressure drops), and matched same-GPU `Transformers` vs. `vLLM` comparison (`experiments/v2/vllm_rtx5060/`).
  - Fixed `VLLMBackend.generate()` to honor `fixed_prompt_tokens` via `TokensPrompt`, record `resolved_model_revision`, safely clamp `gpu_memory_utilization` against free VRAM, and cleanly terminate `EngineCore` on `shutdown()`.
  - Exposed `--model-revision` and `--gpu-memory-utilization` on `llm-bench run`, aligned `tokenizer_revision` with `model_revision`, and added `model_revision` support to `LocalOpenAIServer`.
  - Distinguished `weight_precision` vs. `compute_precision` in `ExperimentMetadata` / `benchmark.py`, added `FP16`/`FP32` recognition to `infer_gguf_quantization`, and updated `comparator.py` to warn on mixed weight quantizations (`Q4_K_M` vs. `float16`) and mixed GPUs (`GTX 1650` vs. `RTX 5060`).
  - Implemented real GPU execution in `test_vllm_real_execution` (`51 passed, 1 skipped, 0 failed` on RTX 5060) and verified clean wheel build (`local_llm_bench-2.0.0-py3-none-any.whl`) + base-dependency install.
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
