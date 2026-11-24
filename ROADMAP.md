# Local LLM Bench Roadmap (v1.0 to v2.0)

## Project Vision

Deliver a production-grade, scientifically defensible, and reproducible LLM inference benchmarking suite for local NVIDIA GPUs, scaling from single-GPU offline model profiling to high-concurrency multi-backend HTTP serving benchmarks.

---

## Current Status: v0.1.0 (Audit & Baseline Established)

- [x] Initial repository structure
- [x] NVIDIA GPU inspection CLI (`llm-bench system`)
- [x] Hugging Face causal model loading and CUDA inference
- [x] Manual autoregressive decoding loop with modern `cache` API
- [x] Time To First Token (TTFT) and decode latency measurement
- [x] Decode throughput calculation
- [x] Cold vs. warm inference measurement
- [x] Warm-up runs and repeated statistical aggregation
- [x] PyTorch memory profiling (max allocated & max reserved)
- [x] NVML device-level peak memory sampling thread
- [x] Baseline GPU verification on NVIDIA GTX 1650 Max-Q (4 GiB)
- [x] Comprehensive Architecture Audit & Specifications completed

---

## Phase 1: Towards v1.0.0 — Production Single-GPU Offline Benchmark

- [ ] **Working Tree Hygiene:** Clean up and commit existing working tree modifications.
- [ ] **Schema Versioning:** Implement formal Pydantic schema `BenchmarkResultV1` (`schema_version: "1.0.0"`).
- [ ] **Methodology Fixes:**
  - [ ] Add explicit generation stopping & EOS policy (`ignore_eos=True|False`).
  - [ ] Add Time Per Output Token (TPOT) and End-to-End throughput calculations.
  - [ ] Add model load time tracking ($T_{load}$).
  - [ ] Support offline-only model loading (`local_files_only`) to eliminate Hub lookup stalls.
  - [ ] Eliminate inner-loop GPU tensor concatenation for attention masks.
- [ ] **Export & Analysis:**
  - [ ] Add CSV export for single runs and sweeps.
  - [ ] Implement parameter sweep CLI (`llm-bench sweep`).
  - [ ] Implement multi-model comparison CLI (`llm-bench compare`).
- [ ] **Test Coverage:** Unit test suite for schema, metrics, and error boundaries.

---

## Phase 2: Towards v2.0.0 — Multi-Backend Serving & Concurrency Suite

- [ ] **Inference Backend Abstraction:**
  - [ ] Define `BaseInferenceBackend` interface.
  - [ ] Refactor Transformers backend.
  - [ ] Implement llama.cpp / GGUF backend with CUDA offloading.
  - [ ] Implement vLLM backend with capability detection and low-VRAM safeguards.
- [ ] **HTTP Serving Benchmarking:**
  - [ ] OpenAI-compatible `/v1/chat/completions` asynchronous streaming client.
  - [ ] Inter-Token Latency (ITL) and chunk arrival tracking.
  - [ ] Closed-loop load generation (Virtual Users).
  - [ ] Open-loop load generation (Poisson arrival rates).
  - [ ] P50, P90, P95, P99 percentile latency reporting.
- [ ] **Advanced Telemetry:**
  - [ ] Background telemetry thread capturing GPU power (Watts), temperature (°C), and SM utilization (%).
  - [ ] Host CPU and RAM profiling (`psutil`).
- [ ] **Cross-Backend Comparison:**
  - [ ] Controlled evaluation matching tokenizer, precision, quantization, and generation flags.
  - [ ] Comparative summary tables and reporting charts.
- [ ] **Documentation & Release:**
  - [ ] Complete user guides, installation recipes, and hardware qualification matrices.
  - [ ] v2.0.0 production release tag.
