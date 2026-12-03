# Local LLM Bench (v2.0.0)

A reproducible, scientifically defensible benchmarking suite for evaluating local LLM offline inference and HTTP serving performance on NVIDIA GPUs.

## Overview

`local-llm-bench` separates offline engine micro-benchmarking from concurrent HTTP serving benchmarks, enforcing strict CUDA synchronization boundaries, versioned result contracts (`1.0.0` & `2.0.0`), background GPU/host telemetry, and reproducible experiment configs.

### Implemented Capabilities (v2.0.0)
- **System & Backend Discovery:** `llm-bench system` and `llm-bench backends` report Python, PyTorch, CUDA, driver, GPU compute capability, VRAM (GiB), installed backends, and exact hardware/dependency blockers.
- **Offline Single-GPU Benchmarking (`llm-bench run`, `llm-bench sweep`):**
  - Hugging Face Transformers backend (`TransformersBackend`) with exact greedy token-ID parity against `model.generate()`, static batching (`--batch-size`), fixed-length (`--ignore-eos`) vs. natural EOS (`--natural-eos`) policies, and context-length validation.
  - `LlamaCppBackend` (GGUF + `n_ctx` + `n_gpu_layers` + CUDA offload verification) and `VLLMBackend` (capability & VRAM gated) integrations.
- **HTTP Serving & Concurrent Workloads (`llm-bench serve-bench`):**
  - Asynchronous `httpx2` client with incremental `SSEParser` (`--stream` and `--no-stream`).
  - Closed-loop virtual users and open-loop (`constant` / seeded `poisson`) arrival-rate control with bounded pending queue (`--max-pending`) and explicit error/drop classification (`dropped_overload`, `timeout`, `http_429`, `http_4xx`, `http_5xx`, `parse_error`, `cancelled`).
  - Built-in `LocalOpenAIServer` (`mock` and live GPU streaming `transformers` modes).
- **Metrics & Percentiles:** Engine TTFT, client-observed streaming TTFT, first-chunk latency, inter-chunk latency (ICL), TPOT, request throughput (`req/s`), aggregate output/input token throughput (`tok/s`), and P50/P90/P95/P99 latency distributions.
- **Timestamped Telemetry (`SystemTelemetryMonitor`):** NVML GPU VRAM, utilization, power (W), temperature (°C), SM/mem clocks, plus Linux `/proc` host CPU %, RAM (GiB), and process RSS (MiB) — automatically disabled for `--remote` endpoints.
- **Comparison & SVG Charts (`llm-bench compare`, `llm-bench plot`):** Automatic `v1 -> v2` schema migration, incompatibility warnings, CSV exports, and pure-Python SVG charts.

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

## Supported Backend Matrix (Validated on Local Host)

| Backend | Offline | Serving Adapter | Local GTX 1650 Max-Q Status |
| :--- | :--- | :--- | :--- |
| **`transformers`** | Yes | Yes (`OpenAIServingAdapter`) | **Verified on GPU** (parity, sweeps, batching, live SSE serving) |
| **`llamacpp`** | Yes | Yes (`LlamaCppServingAdapter`) | **Blocked locally** (`llama-cpp-python` & GGUF absent; mocked tests pass) |
| **`vllm`** | Yes | Yes (`VLLMServingAdapter`) | **Blocked locally** (Python 3.15.2, 4 GiB VRAM, no Tensor Cores, `vllm` absent) |

---

## Empirical Highlights (GTX 1650 Max-Q, `Qwen/Qwen2.5-0.5B`)

- **Offline Sweep (`n=5`):** Engine TTFT `~201 ms` (32/64 tok) $\to$ `1621.5 ms` (512 tok); decode throughput `50.74 tok/s` (`32/64`) $\to$ `43.98 tok/s` (`512/64`).
- **Telemetry Overhead (5 interleaved pairs):** `1.4955 ± 0.0212 s` (ON) vs `1.4686 ± 0.0284 s` (OFF).
- **Live GPU Serving (`100` req/level, `prompt=16, out=8`):** Serial GPU server saturates at `~2.8 req/s` (`~22.4 tok/s`), with P95 latency scaling from `0.374 s` (`c=1`) to `1.489 s` (`c=4`); open-loop Poisson at `6.0 req/s` drops `53.3%` (`16/30`) under `max_pending=4`.

---

## Documentation Index

- [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md): Complete v2.0.0 engineering summary.
- [docs/V1_VALIDATION.md](docs/V1_VALIDATION.md) & [docs/V2_VALIDATION.md](docs/V2_VALIDATION.md): Verification evidence and blockers.
- [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md): Full offline, batching, serving, and telemetry data.
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md): Exact reproduction commands and pinned versions.
- [docs/SPEC.md](docs/SPEC.md) & [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Schemas and module architecture.
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md): Metric definitions and percentile methodology.
- [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md): Hardware constraints and external validation recipes.
- [CHANGELOG.md](CHANGELOG.md): Release changelog.
