# Empirical Benchmark Experiments & Analysis Report

**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM, SM 7.5 Turing, no Tensor Cores)  
**Host OS:** Fedora Linux, Python 3.15.2 (`.venv`), PyTorch 2.15.0+cu132, Transformers 5.24.0

---

## 1. v1.0 Sequence Length Sweep (5 Measured Runs per Cell)

Executed using `experiments/v1/sweep_config.yaml` on `Qwen/Qwen2.5-0.5B` (`float16`, `ignore_eos=True`, 1 warm-up + 5 measured runs per configuration):

| Input Tokens | Output Tokens | Engine TTFT Mean ± Std (ms) | Decode Latency Mean (s) | Decode Throughput Mean ± Std (tok/s) | TPOT Mean (ms/tok) | Peak Alloc (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32 | 201.27 ± 0.11 | 0.611 | 50.73 ± 0.62 | 19.71 | 0.95 |
| 32 | 64 | 200.60 ± 0.32 | 1.242 | 50.74 ± 0.20 | 19.71 | 0.95 |
| 64 | 32 | 201.43 ± 0.13 | 0.635 | 48.85 ± 0.58 | 20.48 | 0.95 |
| 64 | 64 | 202.14 ± 0.38 | 1.319 | 47.84 ± 1.67 | 20.93 | 0.95 |
| 128 | 32 | 401.73 ± 0.82 | 0.623 | 49.73 ± 0.60 | 20.11 | 0.97 |
| 128 | 64 | 401.67 ± 0.63 | 1.334 | 47.26 ± 1.03 | 21.17 | 0.97 |
| 256 | 32 | 806.89 ± 0.11 | 0.656 | 47.43 ± 2.88 | 21.17 | 1.01 |
| 256 | 64 | 806.72 ± 0.23 | 1.318 | 47.81 ± 0.69 | 20.92 | 1.01 |
| 512 | 32 | 1621.67 ± 0.43 | 0.690 | 45.21 ± 3.49 | 22.27 | 1.09 |
| 512 | 64 | 1621.48 ± 0.49 | 1.441 | 43.98 ± 3.14 | 22.87 | 1.09 |

### Observed Findings (Strictly Grounded in Measurements)
1. **TTFT Behavior Across Context Lengths:** Engine TTFT was ~`201 ms` for both `32` and `64` input tokens, and increased to `401.7 ms` (128), `806.8 ms` (256), and `1621.6 ms` (512).
2. **Decode Throughput & Uncertainty:** Mean decode throughput ranged from `50.74 tok/s` (`32/64`, std `0.20`) down to `43.98 tok/s` (`512/64`, std `3.14`). No hardware kernel-level profiling (e.g., Nsight Compute) was executed, so no hardware bottleneck attribution is claimed.
3. **VRAM Scaling:** PyTorch peak allocated memory grew from `0.95 GiB` (`32` input tokens) to `1.09 GiB` (`512` input tokens), while NVML device peak rose from `1.42 GiB` to `1.58 GiB`.

---

## 2. Interleaved Telemetry Overhead (5 Paired Trials)

Alternating ON/OFF runs (`Qwen/Qwen2.5-0.5B`, `float16`, `max_new_tokens=64`, `experiments/v1/telemetry_interleaved.json`):
- **Telemetry ON (10 ms NVML):** Mean E2E latency `1.4955 ± 0.0212 s` (`48.67 ± 0.79 tok/s`).
- **Telemetry OFF:** Mean E2E latency `1.4686 ± 0.0284 s` (`49.72 ± 1.13 tok/s`).
- **Interpretation:** The observed mean difference (`+1.83%`) is comparable in magnitude to the run-to-run standard deviation (~`1.4–1.9%`).

---

## 3. Workload-Specific FP16 vs. BF16 Observation (v1.0 Baseline)

In the earlier single-prompt comparison (`Qwen/Qwen2.5-0.5B`, `9` input tokens, `64` output tokens, `results/experiments/`):
- **float16:** Mean decode throughput `55.78 tok/s`, TTFT `200.15 ms`, PyTorch peak allocated `0.94 GiB`.
- **bfloat16:** Mean decode throughput `45.19 tok/s`, TTFT `51.42 ms`, PyTorch peak allocated `0.94 GiB`.
- *Note:* These values reflect workload-specific observed performance on this environment (`PyTorch 2.15.0+cu132`, `GTX 1650 Max-Q`). Root-cause attribution of kernel dispatch differences (including the lower bfloat16 TTFT vs. lower decode throughput) requires GPU kernel profiling and is not assumed here.

*(Additional v2.0 offline batching, concurrency, open-loop serving, and telemetry timeline results will be appended in Section 4 after Phase 10 execution.)*
