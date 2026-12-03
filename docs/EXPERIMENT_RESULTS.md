# Empirical Benchmark Experiments & Analysis Report (v1.0 & v2.0)

**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM, SM 7.5 Turing, no Tensor Cores)  
**Host OS:** Fedora Linux, Python 3.15.2 (`.venv`), PyTorch 2.15.0+cu132, Transformers 5.24.0

---

## 1. v1.0 Input Sequence Length Sweep (5 Measured Runs per Cell)

Executed via `experiments/v1/sweep_config.yaml` on `Qwen/Qwen2.5-0.5B` (`float16`, `ignore_eos=True`, 1 warm-up + 5 measured runs):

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

---

## 2. Interleaved Telemetry Overhead (5 Paired Trials)

Alternating ON/OFF runs (`Qwen/Qwen2.5-0.5B`, `float16`, `max_new_tokens=64`, `experiments/v1/telemetry_interleaved.json`):
- **Telemetry ON (10 ms NVML):** Mean E2E latency `1.4955 ± 0.0212 s` (`48.67 ± 0.79 tok/s`).
- **Telemetry OFF:** Mean E2E latency `1.4686 ± 0.0284 s` (`49.72 ± 1.13 tok/s`).
- **Observed Difference:** `+1.83%` mean latency, comparable to run-to-run variation (~`1.4–1.9%`).

---

## 3. v2.0 Offline Output Sweep, Precision & Static Batching

### 3.1. Output Length vs. Decode Latency (`prompt_tokens=64`, `float16`, `n=5`)
Saved in `experiments/v2/offline/output_sweep/sweep_summary.csv`:

| Output Tokens | TTFT Mean (ms) | Decode Latency Mean (s) | Decode Throughput Mean (tok/s) | TPOT Mean (ms/tok) | Peak Alloc (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16 | 202.11 | 0.297 | 50.55 | 19.79 | 0.95 |
| 32 | 201.83 | 0.608 | 50.96 | 19.63 | 0.95 |
| 64 | 202.08 | 1.279 | 49.28 | 20.30 | 0.95 |
| 128 | 202.31 | 2.658 | 47.88 | 20.93 | 0.95 |

### 3.2. Precision Comparison (`prompt_tokens=64`, `max_new_tokens=64`, `n=5`)
- **float16 (`experiments/v2/offline/precision_fp16.json`):** Mean E2E `1.519 ± 0.004 s`, TTFT `201.31 ± 0.06 ms`, Decode Throughput `47.80 ± 0.13 tok/s`, TPOT `20.92 ms`, Peak Alloc `0.95 GiB`, NVML Peak `1.44 GiB`.
- **bfloat16 (`experiments/v2/offline/precision_bf16.json`):** Mean E2E `1.810 ± 0.012 s`, TTFT `58.59 ± 0.72 ms`, Decode Throughput `35.98 ± 0.25 tok/s`, TPOT `27.79 ms`, Peak Alloc `0.96 GiB`, NVML Peak `1.44 GiB`.
- *Note:* These are workload-specific observations on this PyTorch 2.15 + GTX 1650 Max-Q environment without kernel-level profiler attribution.

### 3.3. Static Batching Scaling (`prompt_tokens=64`, `max_new_tokens=32`, `float16`, `n=5`)
Saved in `experiments/v2/offline/batch_{1,2,4}.json`:

| Batch Size | TTFT (ms) | Decode Latency (s) | Aggregate Decode Throughput (tok/s) | Step TPOT (ms) | Peak Alloc (GiB) | NVML Peak (GiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 202.33 | 0.721 | 43.40 | 23.26 | 0.95 | 1.44 |
| 2 | 400.62 | 6.261 | 9.90 | 201.96 | 0.98 | 1.46 |
| 4 | 799.43 | 6.332 | 19.58 | 204.27 | 1.01 | 1.50 |

**Observed Result:** Increasing `batch_size` from `1` to `2` caused per-step decode latency to jump ~8.7× (from `23.26 ms` to `201.96 ms`), reducing aggregate throughput to `9.90 tok/s`. Moving from `batch_size=2` to `batch_size=4` kept per-step latency nearly flat (`201.96 ms` vs `204.27 ms`), doubling aggregate throughput from `9.90` to `19.58 tok/s` while still trailing `batch_size=1`.

---

## 4. v2.0 Live GPU HTTP Serving Experiments

Executed via `experiments/v2/run_serving_experiments.py` against `LocalOpenAIServer(mode="transformers", model_name="Qwen/Qwen2.5-0.5B", precision="float16")` (`prompt_tokens=16`, `max_new_tokens=8`, SSE streaming, `0.1 s` telemetry interval):

### 4.1. Closed-Loop Concurrency Sweep (`n = 100` requests per level)

| Concurrency | Success | Req/s | Output Tok/s | E2E P50 (s) | E2E P95 (s) | E2E P99 (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 100 / 100 | 2.81 | 22.49 | 0.353 | 0.374 | 0.423 |
| 2 | 100 / 100 | 2.80 | 22.41 | 0.709 | 0.736 | 0.784 |
| 4 | 100 / 100 | 2.77 | 22.17 | 1.432 | 1.489 | 1.588 |

Because `LocalOpenAIServer` serializes GPU generation with an async lock (no continuous batching), throughput saturates near `~2.8 req/s` (`~22.5 tok/s`) while tail latency scales proportionally with concurrency.

### 4.2. Open-Loop Poisson Arrival Sweep (`max_pending=4`, `n = 30` scheduled, `seed=42`)

| Target Arrival Rate | Success / Total | Dropped (Overload) | Achieved Req/s | Output Tok/s | E2E P95 (s) |
|---:|---:|---:|---:|---:|---:|
| 1.0 req/s | 30 / 30 | 0 (0.0%) | 1.35 | 10.79 | 0.953 |
| 3.0 req/s | 23 / 30 | 7 (23.3%) | 2.79 | 22.36 | 1.337 |
| 6.0 req/s | 14 / 30 | 16 (53.3%) | 2.78 | 22.28 | 1.445 |

### 4.3. Telemetry Timeline (`closed_c4.json`, 337 samples at 0.1 s)
- **GPU Memory Used:** steady `1457.44 MiB` (`1.42 GiB`)
- **GPU Compute Utilization:** mean `74.7%`, max `78.0%`
- **GPU Power Draw:** mean `32.21 W`, max `34.93 W` (against 35 W Max-Q TDP)
- **GPU Temperature:** mean `83.3 °C`, max `84.0 °C`
- **Host CPU Utilization:** mean `15.4%`, max `50.9%`; **Process RSS:** `1921.1 MiB`

### 4.4. Preserved SVG Charts (`experiments/v2/charts/`)
- `ttft_vs_input_length.svg`
- `decode_latency_vs_output_length.svg`
- `memory_vs_workload.svg`
- `batching_throughput.svg`
- `throughput_vs_concurrency.svg`
- `tail_latency_vs_concurrency.svg`
- `throughput_latency_tradeoff.svg`
- `gpu_telemetry_timeline.svg`
