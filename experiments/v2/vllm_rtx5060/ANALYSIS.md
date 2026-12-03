# RTX 5060 Laptop GPU (Blackwell `sm_120`) — vLLM 0.34.0 & Cross-Backend Validation Analysis

**Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU (`8151 MiB` GDDR7 VRAM, Blackwell `sm_120`, compute capability `12.0`, `79 W` TGP)  
**Environment:** Windows 11 host (NVIDIA Driver `591.91`, CUDA `13.1` compat) + WSL2 Ubuntu `24.04.5 LTS` (`Linux 6.18.58.1-microsoft-standard-WSL2`, `23.28 GiB` WSL RAM, `13th Gen Intel Core i5-13450HX`)  
**Software Stack (`.validation_envs/vllm`):** Python `3.12.16` (user-space `uv` managed CPython with `Python.h`), `vllm==0.34.0`, `torch==2.14.0+cu130`, `torchaudio==2.11.0+cu130`, `torchvision==0.29.0+cu130`, `flashinfer-python==0.7.3`, `nvidia-cutlass-dsl==4.8.0`, `transformers==5.22.2`, `tokenizers==0.23.3`, `triton==3.8.0`. Attention backend selected at runtime: **`FLASH_ATTN` (FlashAttention v2)**.  
**Reference Checkpoint:** `Qwen/Qwen2.5-0.5B-Instruct`, pinned to exact commit `7ae557604adf67be50417f59c2c2f167def9a775` (matching Fedora cross-backend experiments), `float16`.

---

## 1. Same-GPU Offline Inference (`64 in / 64 out`, FP16, `ignore_eos=True`, `batch=1`, `n=5`)

| Backend | Mode / Config | Model Load (s) | First Inf (s) | Mean E2E (s) | Mean TTFT (ms) | Decode Thr (tok/s) | E2E Thr (tok/s) | TPOT (ms) | Peak Mem (GiB) |
| :--- | :--- |---:|---:|---:|---:|---:|---:|---:|---:|
| **`transformers`** (`5.22.2`) | Eager PyTorch (`sdpa`) | `1.872` | `1.581` | `1.140 ± 0.030` | `19.61` | `56.26` | `56.17` | `17.79` | `0.98` alloc / `4.26` NVML |
| **`vllm`** (`0.34.0`) | `enforce_eager=True`, `gpu_mem=0.60`, FA2 | `24.397` | `0.921` | **`0.893 ± 0.034`** | N/A* | N/A* | **`71.78`** | N/A* | `6.49` NVML (incl. 3.19 GiB KV pool) |

\* Offline `vLLM.LLM.generate()` batches prefill and decode inside a single synchronous call without exposing per-token timestamps; `local-llm-bench` leaves `ttft_s`, `decode_throughput_tok_s`, and `tpot_ms` as `None` rather than fabricating them.

**Key observation:** Even in single-request eager offline mode (`enforce_eager=True`), vLLM measured **1.28×** higher E2E throughput (`71.78` vs. `56.17 tok/s`, consistent with its `FLASH_ATTN` FlashAttention v2 backend and custom fusion passes, though kernel-level attribution was not separately profiled on RTX 5060), at the cost of higher cold startup latency (`24.4 s` for `EngineCore` spawn + PagedAttention KV pool allocation) and pre-allocated VRAM (`3.19 GiB` KV cache pool for `278,528` tokens).

---

## 2. Closed-Loop HTTP Serving Sweep (`32 in / 32 out`, FP16, `ignore_eos=True`, `n=100` reqs/level)

### 2.1. `vllm serve` (`0.34.0`, CUDA Graphs + Continuous Batching + Prefix Caching, `--gpu-memory-utilization 0.60`)

| Concurrency | Success / Compliant | Output Tokens | Req Thr (req/s) | Output Thr (tok/s) | Client TTFT Mean (ms) | TPOT Mean (ms) | E2E P50 (s) | E2E P90 (s) | E2E P95 (s) | E2E P99 (s) | GPU Util Mean/Max (%) | Power Mean (W) | Temp Max (°C) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | `100/100` (`100%`) | `3200` | `5.37` | `171.86` | `14.06` | `5.55` | `0.131` | `0.137` | `0.144` | `2.091`* | `75.2 / 100` | `59.2` | `66` |
| `c=2` | `100/100` (`100%`) | `3200` | `10.31` | `329.93` | `23.29` | `5.50` | `0.138` | `0.537` | `0.591` | `0.676` | `91.5 / 100` | `73.4` | `70` |
| `c=4` | `100/100` (`100%`) | `3200` | `28.19` | `901.94` | `21.94` | `3.85` | `0.137` | `0.142` | `0.143` | `0.224` | `83.8 / 95` | `69.1` | `69` |
| `c=8` | `100/100` (`100%`) | `3200` | **`51.71`** | **`1654.72`** | `25.20` | `3.95` | `0.146` | `0.157` | `0.166` | `0.166` | `79.7 / 97` | `70.4` | `69` |

\* `c=1` P99 (`2.091 s`) reflects a single high-latency outlier request observed on the shared Windows/WSL2 host while steady-state P50/P95 remained `0.131 s / 0.144 s`.

### 2.2. Matched `Transformers` (`LocalOpenAIServer`, Serialized GPU Lock, Eager PyTorch)

| Concurrency | Success / Compliant | Output Tokens | Req Thr (req/s) | Output Thr (tok/s) | Client TTFT Mean (ms) | TPOT Mean (ms) | E2E P50 (s) | E2E P90 (s) | E2E P95 (s) | E2E P99 (s) | GPU Util Mean/Max (%) | Power Mean (W) | Temp Max (°C) |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | `100/100` (`100%`) | `3200` | `1.50` | `47.95` | `26.36` | `20.67` | `0.661` | `0.732` | `0.740` | `0.788` | `26.8 / 32` | `39.2` | `65` |
| `c=2` | `100/100` (`100%`) | `3200` | `1.34` | `43.03` | `763.06` | `23.12` | `1.487` | `1.737` | `1.761` | `1.827` | `25.8 / 37` | `39.6` | `70` |
| `c=4` | `100/100` (`100%`) | `3200` | `0.86` | `27.49` | `3483.31` | `36.20` | `4.402` | `6.429` | `7.094` | `9.173` | `17.3 / 35` | `35.2` | `71` |
| `c=8` | `100/100` (`100%`) | `3200` | `1.18` | `37.72` | `5679.41` | `26.37` | `6.609` | `8.211` | `8.451` | `9.518` | `23.7 / 38` | `38.7` | `69` |

### 2.3. Same-GPU Speedup Analysis
- At `c=1`, CUDA-graphed `vllm serve` is **3.58×** faster in throughput (`171.86` vs. `47.95 tok/s`) and **5.05×** lower in P50 latency (`0.131 s` vs. `0.661 s`).
- As concurrency grows from `c=1` to `c=8`, serialized `LocalOpenAIServer` queues requests behind `asyncio.Lock`: throughput stays flat/degrades (`47.95` → `37.72 tok/s`), GPU utilization stays under `27%`, and Client TTFT explodes **215×** (`26.36 ms` → `5,679.41 ms`).
- Under the exact same workload on the exact same RTX 5060, `vllm serve` scales continuous batching **9.63×** from `c=1` to `c=8` (`171.86` → `1,654.72 tok/s`), keeping P50 latency nearly flat (`0.131 s` → `0.146 s`) and Client TTFT at `25.20 ms` — a **43.87× aggregate output throughput advantage** and **225× lower mean Client TTFT** relative to the serialized `LocalOpenAIServer` (`Transformers`) baseline at `c=8`.

---

## 3. Open-Loop Poisson Serving & Overload Protection (`vllm serve`, `32/32`, `n=100`, `seed=42`)

| Arrival Rate (req/s) | Regime | `max_pending` | Completed / Dropped | Compliance | Achieved Req Thr (req/s) | Output Thr (tok/s) | Client TTFT Mean (ms) | E2E P50 / P95 / P99 (s) | Queue Delay Mean / Max (ms) |
|---:|:---|---:|:---:|:---:|---:|---:|---:|---:|---:|
| `15.0` | Below saturation | `64` | `100 / 0` | `100/100` | `15.11` | `483.64` | `804.07`* | `0.360 / 2.887 / 3.012` | `1.81 / 39.25` |
| `40.0` | Below/approaching saturation | `64` | `100 / 0` | `100/100` | `38.98` | `1247.38` | `32.10` | `0.166 / 0.331 / 0.377` | `0.76 / 4.79` |
| `60.0` | Near saturation | `16` | `94 / 6` | `94/94` | `53.55` | `1713.58` | `21.17` | `0.166 / 0.187 / 0.193` | `0.66 / 4.71` |
| `150.0` | Above saturation (overload) | `16` | `56 / 44` | `56/56` | **`71.28`** | **`2281.11`** | `24.39` | `0.171 / 0.188 / 0.191` | `0.89 / 8.93` |

\* At `r=15.0`, an observed mid-run latency burst on the shared Windows/WSL2 host elevated tail TTFT/E2E while still completing `100/100` compliant requests with `0` drops (root cause was not separately traced at the OS/WDDM scheduler level).  
Note on `max_pending` settings: `r=15.0` and `r=40.0` used `--max-pending 64` to measure unsaturated steady-state throughput without artificial client-side shedding, whereas `r=60.0` and `r=150.0` used `--max-pending 16` to exercise bounded-queue overload protection (`6%` and `44%` `dropped_overload`, preserved in `requests` and `errors`), allowing vLLM to peak at **`71.28 req/s` (`2,281.11 tok/s`)** while keeping completed-request E2E P99 tightly bounded at `0.191–0.193 s`.

---

## 4. Charts Generated
- [vllm_throughput_vs_concurrency.svg](charts/vllm_throughput_vs_concurrency.svg)
- [vllm_tail_latency_vs_concurrency.svg](charts/vllm_tail_latency_vs_concurrency.svg)
- [rtx5060_ttft_comparison.svg](charts/rtx5060_ttft_comparison.svg)
- [rtx5060_transformers_vs_vllm_throughput.svg](charts/rtx5060_transformers_vs_vllm_throughput.svg)
- [vllm_open_loop_throughput.svg](charts/vllm_open_loop_throughput.svg)
- [vllm_open_loop_overload_queue.svg](charts/vllm_open_loop_overload_queue.svg)
- [vllm_c8_telemetry.svg](charts/vllm_c8_telemetry.svg)
- [transformers_c8_telemetry.svg](charts/transformers_c8_telemetry.svg)
