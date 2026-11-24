# Empirical Benchmark Experiments & Analysis Report (v1.0.0)

**Date:** 2026-11-25
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM, SM 7.5 Turing, No Tensor Cores)
**Host OS:** Fedora Linux (Kernel 6.x), Python 3.15.0, PyTorch 2.15.0+cu132

---

## 1. Sequence Length Sweeps (Input Tokens vs. TTFT & Decode Throughput)

A 6-cell parameter sweep was executed over `Qwen/Qwen2.5-0.5B` examining input prompt length ($32, 128, 256$) versus output token generation length ($32, 64$).

| Input Tokens | Output Tokens | Engine TTFT (ms) | Decode Latency (s) | Decode Throughput (tok/s) | TPOT (ms/tok) | Peak Alloc (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32 | 201.20 | 0.538 | 57.59 | 17.37 | 0.95 |
| 32 | 64 | 200.70 | 1.107 | 56.92 | 17.57 | 0.95 |
| 128 | 32 | 400.42 | 0.547 | 56.66 | 17.65 | 0.97 |
| 128 | 64 | 400.30 | 1.101 | 57.21 | 17.48 | 0.97 |
| 256 | 32 | 803.95 | 0.548 | 56.56 | 17.68 | 1.01 |
| 256 | 64 | 803.70 | 1.122 | 56.16 | 17.82 | 1.01 |

### Key Findings:
1. **Prefill Scaling:** Time To First Token scales linearly with prompt length ($200.7\text{ ms}$ at 32 tokens $\to 400.3\text{ ms}$ at 128 tokens $\to 803.7\text{ ms}$ at 256 tokens) under single-batch prefill.
2. **Decode Throughput Invariance:** Autoregressive decode throughput remains remarkably stable between $56.16\text{ and }57.59\text{ tokens/s}$ across short context lengths, governed predominantly by the GPU memory bandwidth limit for a 0.5B model on a 128-bit bus (~112 GB/s).
3. **Memory Scaling:** Peak allocated VRAM rose gently from $0.95\text{ GiB}$ to $1.01\text{ GiB}$ as context grew to 256 tokens.

---

## 2. Telemetry Overhead Evaluation

Benchmarked with background NVML 10ms sampling active versus disabled (`--telemetry` vs `--no-telemetry`):

| Telemetry Setting | Warm Mean E2E Latency (s) | Mean TTFT (ms) | Mean Decode Throughput (tok/s) | Measured Overhead |
|:---|---:|---:|---:|---:|
| **Telemetry Active (10ms NVML)** | 1.330 s | 200.15 ms | 55.78 tok/s | +0.98% Latency |
| **Telemetry Disabled** | 1.317 s | 199.73 ms | 56.41 tok/s | Baseline (0.0%) |

**Conclusion:** The lightweight daemon thread with monotonic interval sampling adds less than **1%** measurement perturbation, confirming that host-device asynchronous synchronization and isolated stop timers successfully protect metric integrity.

---

## 3. Precision & Policy Comparisons (FP16 vs. BF16 vs. Natural EOS)

| Experiment | Precision | Policy | First Inf (s) | Warm E2E (s) | Decode (tok/s) | TPOT (ms) | Peak Alloc (GiB) | NVML Peak (GiB) |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| **exp_telemetry_on** | float16 | Fixed (64 tok) | 6.969 | 1.330 | 55.78 | 17.93 | 0.94 | 1.42 |
| **exp_telemetry_off** | float16 | Fixed (64 tok) | 3.813 | 1.317 | 56.41 | 17.73 | 0.94 | N/A |
| **exp_natural_eos** | float16 | Natural EOS | 6.504 | 1.347 | 54.95 | 18.20 | 0.94 | 1.42 |
| **exp_bfloat16** | bfloat16 | Fixed (64 tok) | 3.194 | 1.446 | 45.19 | 22.13 | 0.94 | 1.42 |

### Key Findings:
1. **FP16 vs. BF16 Throughput:** On the Turing TU117 architecture (which lacks native hardware BF16 execution), **FP16 achieved 55.78 tok/s vs. 45.19 tok/s for BF16** (a **19% throughput reduction** for BF16 due to software emulation/conversion). This empirically validates the architectural audit warning against BF16 on Turing.
2. **Cold vs. Warm Latency:** Cold inference latency is $3.8\text{ to }6.9\text{ s}$, while warm inference latency stabilizes to $1.31\text{ to }1.33\text{ s}$, demonstrating the necessity of discarding cold-start passes during benchmarking.