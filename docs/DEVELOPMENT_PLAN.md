# Development & Implementation Plan: v1.0 through v2.0

## 1. Roadmap & Milestone Overview

```
[Milestone 1: Clean Baseline & Working Tree Stabilization]
                       |
                       v
[Milestone 2: v1.0 Foundation — Robust Single-GPU Benchmark Engine]
                       |
                       v
[Milestone 3: v1.0 Reporting, Sweeps, Model Comparison & CLI Polish]  ===> RELEASE v1.0.0
                       |
                       v
[Milestone 4: v2.0 Architecture — Backend Abstraction & Isolation]
                       |
                       v
[Milestone 5: v2.0 Serving Benchmark Engine (HTTP / SSE / Load Gen)]
                       |
                       v
[Milestone 6: v2.0 Full Integration, Telemetry, Tests & Release]     ===> RELEASE v2.0.0
```

---

## 2. Milestone Breakdown & Detailed Tasks

### Milestone 1: Working Tree Stabilization & Baseline Hygiene
- **Goal:** Commit existing working tree improvements, clean up test duplication, and formalize Git hygiene.
- **Tasks:**
  - Audit and stage uncommitted changes in `benchmark.py`, `cli.py`, `gpu.py`, `result.py`.
  - Fix duplicated test in `tests/test_metrics.py`.
  - Implement basic schema validation in `result.py`.
  - Verify baseline runs cleanly on local GPU.
- **Deliverables:** Clean git status on `main`, passing tests.
- **Quality Gate:** `git status` clean, `pytest` passes with 100%.

### Milestone 2: v1.0 Foundation — Robust Single-GPU Benchmark Engine
- **Goal:** Upgrade offline benchmarking to production quality.
- **Tasks:**
  - Implement Pydantic schema contract for v1.0 (`BenchmarkResultV1`).
  - Implement explicit EOS handling (`ignore_eos` flag) and token counting verification.
  - Implement TPOT (Time Per Output Token) and End-to-End Throughput metrics.
  - Add model loading timer ($T_{load}$) and warm-up isolation.
  - Optimize attention mask memory allocations in autoregressive decode loop.
  - Ensure offline model loading (`local_files_only`) to prevent network timeout delays.
- **Deliverables:** `src/llm_bench/core/offline.py`, updated `benchmark.py` and `metrics.py`.
- **Quality Gate:** Automated tests for all metric calculations and schema serialization.

### Milestone 3: v1.0 Sweeps, Comparison & Formal Release
- **Goal:** Deliver complete v1.0.0 toolset.
- **Tasks:**
  - Implement CSV export alongside JSON (`llm-bench run --output-csv ...`).
  - Implement prompt-length and output-length sweeps:
    `llm-bench sweep --model <name> --prompt-lengths 32,128,512 --output-lengths 32,128`.
  - Implement multi-model result comparison:
    `llm-bench compare results/*.json`.
  - Update `README.md` with complete v1.0 usage examples and documentation.
- **Deliverables:** Working `sweep` and `compare` CLI commands, v1.0.0 release tag.
- **Definition of Done for v1.0:**
  1. All v1.0 CLI commands (`system`, `run`, `sweep`, `compare`) fully operational.
  2. Scientifically defensible metrics (TTFT, TPOT, Decode Throughput, VRAM).
  3. 100% reproducible benchmark output with versioned schema.
  4. Unit and integration tests passing.

### Milestone 4: v2.0 Backend Abstraction & Isolation
- **Goal:** Decouple inference engine from benchmark harness.
- **Tasks:**
  - Define `BaseInferenceBackend` abstract class and capability reporting.
  - Refactor Transformers implementation into `TransformersBackend`.
  - Implement `LlamaCppBackend` supporting GGUF quantized models with CUDA offloading.
  - Implement `VLLMBackend` wrapper with compatibility detection and fallback validation plan.
  - Isolate backend dependencies to protect primary `.venv`.
- **Deliverables:** `src/llm_bench/backends/` module with Transformers and llama.cpp backends.
- **Quality Gate:** Both backends produce valid identical schema outputs on reference model.

### Milestone 5: v2.0 HTTP Serving Benchmark Engine
- **Goal:** Benchmark OpenAI-compatible inference servers under concurrent load.
- **Tasks:**
  - Implement asynchronous SSE streaming client (`aiohttp` / `httpx`).
  - Track per-chunk arrival timestamps for TTFT, ITL, and completion latency.
  - Implement Closed-Loop workload generator (Virtual Users).
  - Implement Open-Loop workload generator (Poisson arrival rate).
  - Collect P50, P90, P95, P99 percentile distributions.
- **Deliverables:** `llm-bench serve-bench` CLI command.
- **Quality Gate:** Simulated server test in CI passes and records valid stream statistics.

### Milestone 6: v2.0 Telemetry, Full Matrix Comparison & Final Release
- **Goal:** Complete v2.0.0 final release.
- **Tasks:**
  - Unified telemetry daemon logging GPU power (W), temperature (°C), utilization (%), host CPU and RAM.
  - Comprehensive cross-backend comparison command:
    `llm-bench compare-backends --backends transformers,llamacpp --model Qwen2.5-0.5B`.
  - Comprehensive user and developer documentation.
  - Final test suite execution and package validation.
- **Definition of Done for v2.0:**
  1. Multi-backend support (Transformers, llama.cpp, and vLLM capability plan).
  2. Serving benchmark engine with concurrent open/closed loop load generation.
  3. Full telemetry metrics (GPU power, temp, util, host CPU/RAM).
  4. Cross-backend comparison with controlled model/tokenizer settings.
  5. Complete documentation and test coverage.

---

## 3. Recommended First Implementation Milestone

The recommended next step is **Milestone 1: Working Tree Stabilization & Baseline Hygiene**, followed by the initial tasks of **Milestone 2**:
1. Commit the existing uncommitted edits (`benchmark.py`, `cli.py`, `gpu.py`, `result.py`) with a clean descriptive Git commit.
2. Clean up duplicate test functions in `tests/test_metrics.py`.
3. Introduce Pydantic-based `BenchmarkResultV1` data schema.
