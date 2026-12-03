# Local LLM Bench (v2.0.0)

A reproducible benchmarking suite for evaluating local LLM offline inference and HTTP serving performance on NVIDIA GPUs.

## Overview

`local-llm-bench` separates offline engine micro-benchmarking from concurrent HTTP serving benchmarks, enforcing CUDA synchronization boundaries, versioned result contracts (`1.0.0` & `2.0.0`), background GPU/host telemetry, and reproducible experiment configs.

### Verification Status Matrix

| Capability / Component | Implemented | Unit / Protocol Tested | Hardware-Validated (GTX 1650 Max-Q) | Notes / Blockers |
| :--- | :---: | :---: | :---: | :--- |
| **CLI (`system`, `backends`, `run`, `sweep`, `compare`, `serve-bench`, `plot`)** | Yes | Yes | Yes | Base wheel installs & runs cleanly without optional backends |
| **`TransformersBackend` (Offline, Greedy Parity, Static Batching)** | Yes | Yes | Yes | Exact token-ID parity verified (`batch=1, 2`) on `Qwen/Qwen2.5-0.5B` |
| **HTTP Serving (`serve-bench`, SSE, Closed/Open-Loop, Error/Drop Tracking)** | Yes | Yes (`mock` SSE) | Yes (`LocalOpenAIServer`) | `100` req/level closed-loop & open-loop Poisson verified |
| **Telemetry (`SystemTelemetryMonitor`, NVML + `/proc`)** | Yes | Yes | Yes | VRAM, GPU util, power (W), temp (°C), clocks, CPU/RAM/RSS; `--remote` guard tested |
| **`LlamaCppBackend` + `LlamaCppServingAdapter`** | Yes | Yes (mocked) | **Blocked locally** | Requires isolated `llama-cpp-python` build & local `.gguf` weights |
| **`VLLMBackend` + `VLLMServingAdapter`** | Yes | Yes (compat) | **Blocked locally** | Blocked by Python `3.15.2`, `4 GiB` VRAM, no Tensor Cores, `vllm` absent |

---

## Installation

```bash
git clone https://github.com/WillyTsai1006/local-llm-bench.git
cd local-llm-bench

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ml,dev]"
```

Optional backends (`llamacpp`, `vllm`) should be installed in isolated environments matching their Python/CUDA requirements. See [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md) and [docs/V2_VALIDATION.md](docs/V2_VALIDATION.md).

---

## CLI Usage Examples

```bash
# Inspect hardware & registered backends
llm-bench system
llm-bench backends

# Run an offline single-GPU benchmark from YAML config
llm-bench run --config experiments/v2/configs/precision_fp16.yaml --output results/fp16.json --output-csv results/fp16_runs.csv

# Run an input/output length sweep
llm-bench sweep --config experiments/v1/sweep_config.yaml

# Run a concurrent HTTP serving benchmark (closed-loop or open-loop)
llm-bench serve-bench \
  --endpoint http://127.0.0.1:8000 \
  --model Qwen/Qwen2.5-0.5B \
  --mode closed-loop \
  --concurrency 4 \
  --num-requests 100 \
  --output results/serve_c4.json \
  --output-csv results/serve_c4_requests.csv \
  --telemetry-csv results/serve_c4_telemetry.csv

# Compare results (v1 & v2 compatible) and plot telemetry SVG
llm-bench compare "experiments/v2/serving/closed_c*.json" --output-csv results/compare.csv
llm-bench plot experiments/v2/serving/closed_c4.json --output results/telemetry.svg
```

---

## Empirical Highlights (GTX 1650 Max-Q, `Qwen/Qwen2.5-0.5B`)

- **Offline Sweep (`n=5`):** Engine TTFT `~201 ms` (32 & 64 tokens) $\to$ `401.7 ms` (128) $\to$ `806.9 ms` (256) $\to$ `1621.7 ms` (512); decode throughput `50.74 tok/s` (`32/64`) $\to$ `43.98 tok/s` (`512/64`). Profiler traces confirm `M >= 2` FP16 prefill/batched decode dispatches `volta_*_s884gemm_fp16_64x64` (`64`-row tiled kernels without hardware Tensor Cores on TU117), explaining both the `64`-token TTFT step cadence and the `batch=2` (`9.90 tok/s`) vs `batch=1` (`43.40 tok/s`) step-latency shift.
- **Telemetry Overhead (5 interleaved pairs):** `1.4955 ± 0.0212 s` (ON) vs `1.4686 ± 0.0284 s` (OFF).
- **Live GPU Serving (`100` req/level, `prompt=16, out=8`):** Serial `LocalOpenAIServer` saturates at `~2.8 req/s` (`~22.4 tok/s`), with P95 latency scaling from `0.374 s` (`c=1`) to `1.489 s` (`c=4`); open-loop Poisson at `6.0 req/s` drops `53.3%` (`16/30`) under `max_pending=4`.

---

## Documentation Index

- [docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md): Independent correctness audit, CUDA profiler investigation, and wheel checks.
- [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md): Complete v2.0.0 engineering summary.
- [docs/V1_VALIDATION.md](docs/V1_VALIDATION.md) & [docs/V2_VALIDATION.md](docs/V2_VALIDATION.md): Verification evidence and blockers.
- [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md): Full offline, batching, serving, and telemetry data.
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): Exact reproduction commands and pinned versions.
- [docs/SPEC.md](docs/SPEC.md) & [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Schemas and module architecture.
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md): Metric definitions and percentile methodology.
- [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md): Hardware constraints and external validation procedures.
- [CHANGELOG.md](CHANGELOG.md): Release changelog.
