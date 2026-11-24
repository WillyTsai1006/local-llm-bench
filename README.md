# Local LLM Bench

A reproducible, scientifically defensible benchmarking tool for measuring local large language model inference performance on NVIDIA GPUs.

## Overview

Local LLM Bench provides precise, production-grade inference performance profiling for local models on NVIDIA GPUs. It addresses the common pitfalls of casual benchmarking (unaccounted CUDA asynchronous dispatch, cold-start kernel compilation, missing EOS handling, untyped outputs) by establishing explicit measurement boundaries, versioned result contracts, and comprehensive hardware telemetry.

### Key Capabilities in v1.0.0
- **Hardware & Environment Inspection:** Complete audit of CPU, RAM, CUDA runtime, NVIDIA driver, GPU architecture, compute capability, and VRAM.
- **Scientific Measurement Boundaries:** Explicit CUDA synchronization separating prefill ($TTFT$) from decode generation.
- **Comprehensive Metrics:** TTFT ($ms$), Decode Latency ($s$), End-to-End Latency ($s$), Decode Throughput ($tokens/s$), E2E Throughput ($tokens/s$), Time Per Output Token ($TPOT$, $ms/token$), and distribution percentiles (Mean, Median, Min, Max, Std Dev, P90).
- **Generation Policies:** Explicit support for fixed-length generation (`--ignore-eos`) and natural generation (`--natural-eos`).
- **Telemetry & VRAM Profiling:** Dual-layer memory profiling tracking PyTorch caching allocator peak allocated/reserved memory alongside continuous background NVML device memory sampling.
- **Workload Sweeps:** Parameter matrix testing across variable prompt and output sequence lengths (`llm-bench sweep`).
- **Cross-Model Comparison:** Multi-run comparative analysis across exported JSON results (`llm-bench compare`).
- **Data Contracts & Export:** Versioned JSON schema (`1.0.0`) and CSV export for downstream analysis and visualization.
- **v2.0 Extension Foundation:** Pluggable backend abstraction layer (`BaseInferenceBackend`) ready for vLLM and llama.cpp integration.

---

## Installation

### Prerequisites
- Linux (Fedora, Ubuntu, Debian, or RHEL)
- NVIDIA GPU with compatible driver and CUDA toolkit
- Python >= 3.11

### Setup
Clone the repository and install in editable mode:

```bash
git clone https://github.com/WillyTsai1006/local-llm-bench.git
cd local-llm-bench

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install project and dependencies
pip install -e ".[ml,dev]"
```

---

## CLI Usage Guide

### 1. Inspect System and Hardware
```bash
llm-bench system
```
Example output:
```text
                      System & Hardware Information                      
┏━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Property           ┃ Value                                            ┃
┡━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Python             │ 3.15.0                                           │
│ PyTorch            │ 2.15.0+cu132                                     │
│ CUDA Available     │ True                                             │
│ CUDA Runtime       │ 13.2                                             │
│ NVIDIA Driver      │ 615.78.08                                        │
│ GPU Name           │ NVIDIA GeForce GTX 1650 with Max-Q Design        │
│ Compute Capability │ 7.5                                              │
│ Total VRAM         │ 4.00 GiB                                         │
│ CPU Model          │ 12th Gen Intel(R) Core(TM) i7-12700H             │
│ Host RAM           │ 15.34 GiB                                        │
└────────────────────┴──────────────────────────────────────────────────┘
```

### 2. Run Single-GPU Inference Benchmark
Run repeated benchmark runs with cold/warm-up exclusion and result export:
```bash
llm-bench run \
  --model Qwen/Qwen2.5-0.5B \
  --prompt "Explain Linux virtual memory in simple terms." \
  --runs 5 \
  --warmup-runs 1 \
  --max-new-tokens 64 \
  --precision float16 \
  --output results/qwen_0.5b.json \
  --output-csv results/qwen_0.5b_runs.csv
```

### 3. Workload Sweeps (Input vs. Output Lengths)
Sweep across multiple prompt lengths and generation targets to generate a throughput/TTFT scaling matrix:
```bash
llm-bench sweep \
  --model Qwen/Qwen2.5-0.5B \
  --prompt-lengths 32,128,256 \
  --output-lengths 32,64 \
  --runs 3 \
  --warmup-runs 1 \
  --output-dir results/sweep
```

### 4. Compare Benchmark Results
Compare exported JSON benchmark files:
```bash
llm-bench compare "results/experiments/*.json" --output-csv results/comparison.csv
```

---

## Benchmark Methodology & Metric Units

- **Binary Units (GiB / MiB):** Memory metrics calculated by dividing by $1024^3$ or $1024^2$ are explicitly reported in binary units ($GiB$ / $MiB$).
- **TTFT (Time to First Token):** Measured from start of prefill pass to first token generation after GPU synchronization.
- **Decode Throughput:** Calculated strictly over tokens $2 \dots N$ as $\frac{N_{output} - 1}{T_{decode}}$. When $N_{output} < 2$, recorded as `None`.
- **TPOT (Time Per Output Token):** Mean duration per decoded token in milliseconds ($\frac{T_{decode}}{N_{output} - 1} \times 1000$).
- **Cold vs. Warm Latency:** Initial model execution includes kernel JIT and memory allocation overhead. Warm-up iterations are strictly excluded from statistical summaries.

See [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md) for full formal derivations.

---

## Empirical Hardware Baseline (GTX 1650 Max-Q, 4 GiB VRAM)

Real-world benchmark validation conducted on NVIDIA GeForce GTX 1650 Max-Q (Turing TU117, SM 7.5):
- **Model:** `Qwen/Qwen2.5-0.5B` (FP16)
- **Decode Throughput:** ~56-57 tokens/sec
- **Engine TTFT:** ~201 ms (32 prompt tokens) $\to$ ~803 ms (256 prompt tokens)
- **Telemetry Overhead:** Background NVML memory sampling overhead is **< 1.0%** ($1.330\text{ s}$ vs. $1.317\text{ s}$).
- **Precision Validation:** FP16 achieved 55.78 tok/s vs. 45.19 tok/s for BF16, empirically confirming that FP16 is optimal on Turing silicon without native hardware BF16 support.

Full experimental data and analysis: [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md).

---

## Project Documentation

- [docs/SPEC.md](docs/SPEC.md): Engineering specifications and JSON schema contracts.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): Component diagrams, backend abstractions, and telemetry lifecycles.
- [docs/BENCHMARK_METHODOLOGY.md](docs/BENCHMARK_METHODOLOGY.md): Measurement boundaries and metric definitions.
- [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md): GPU compatibility, VRAM constraints, and backend feasibility.
- [docs/TEST_PLAN.md](docs/TEST_PLAN.md): Test matrix, quality gates, and automated test coverage.
- [docs/DEVELOPMENT_PLAN.md](docs/DEVELOPMENT_PLAN.md): Milestone dependencies through v2.0.0.
- [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md): Real GPU benchmark data, sweeps, and telemetry overhead analysis.

---

## License

MIT License. See [LICENSE](LICENSE) for details.
