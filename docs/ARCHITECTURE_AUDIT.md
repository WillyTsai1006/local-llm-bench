# Architecture & Repository Audit: Local LLM Bench (v0.1.0 Baseline)

## Executive Summary

An architectural and empirical engineering audit was conducted on the `local-llm-bench` codebase. The repository aims to deliver a reproducible, production-grade local LLM inference benchmarking suite, scaling from basic offline single-GPU evaluation (v1.0) to multi-backend concurrent serving benchmarks (v2.0).

This document details the repository status, code audit findings, methodology correctness issues, CUDA synchronization and timing hygiene, memory monitoring lifecycles, and technical debt across the codebase as of Git commit `2859465` plus uncommitted working directory changes.

---

## 1. Environment & Dependency Baseline

- **Operating System:** Fedora Linux (x86_64)
- **Host GPU:** NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM total, SM 7.5 Turing architecture)
- **NVIDIA Driver:** 615.78.08 (Kernel Module / UMD CUDA 13.4 compatible)
- **Python Runtime:** Python 3.15.0
- **PyTorch:** `2.15.0+cu132` (Compiled with CUDA 13.2 support, compute capability target `sm_75` included)
- **Key Installed Libraries:**
  - `transformers==5.24.0`
  - `tokenizers==0.23.3`
  - `nvidia-ml-py==13.615.71`
  - `pydantic==2.14.4`
  - `typer==0.29.2`, `rich==15.0.0`
  - `pytest==9.2.0`

### Empirical Verification
- Baseline unit tests (`pytest tests/`) executed: **2 passed in 0.10s**.
- Baseline CLI execution (`llm-bench system`): **Passed**, correctly querying NVML and PyTorch.
- Baseline GPU benchmark execution (`llm-bench run --model Qwen/Qwen2.5-0.5B --runs 2 --warmup-runs 1 --max-new-tokens 32`): **Passed**.
  - Cold inference latency: **5.194 s**
  - Warm mean latency: **0.739 s** (Std Dev: 0.002 s)
  - Mean TTFT: **200.15 ms**
  - Mean decode throughput: **57.56 tokens/s**
  - Peak PyTorch allocated: **0.94 GB**, peak reserved: **0.99 GB**, NVML peak used: **1.42 GB**

---

## 2. Inventory of Completed vs. Missing Functionality

| Capability / Feature | Status | Evaluation & Observations |
| :--- | :--- | :--- |
| **System Info CLI (`llm-bench system`)** | Completed | Correctly reports Python, PyTorch, CUDA runtime, Driver, GPU name, and VRAM via NVML. |
| **Hugging Face Model Loading** | Partial | Hardcoded to `to("cuda")` and `torch.float16`. No dtype parameterization, no device mapping, no offline mode safeguard. |
| **Manual KV Cache Autoregressive Loop** | Partial | Migrated to `cache = outputs.cache`. However, lacks EOS stopping logic, lacks prompt length / KV budget bounds, and manually concatenates attention masks on GPU. |
| **CUDA Synchronization & Timing** | Partial | Synchronizes before prefill and after first token, and after decode loop. However, lacks explicit measurement of model load time, and lacks per-token inter-token latency (ITL). |
| **Warm-up & Repeated Runs** | Completed | Runs 1 cold run, $N_{warmup}$ warm-up runs, and $N$ measured runs with statistical summary (`mean`, `median`, `min`, `max`, `std`). |
| **VRAM Profiling (PyTorch + NVML)** | Completed | Tracks PyTorch max allocated/reserved bytes and runs a background sampling thread with NVML (`pynvml`). |
| **Result Export (JSON)** | Completed (Uncommitted) | Added `save_json` in `src/llm_bench/result.py`, CLI `--output` option. |
| **Result Schema Validation** | Missing | Results are raw untyped Python dictionaries. No Pydantic schema validation or versioning tag (`schema_version`). |
| **CSV Export** | Missing | Defined in README/ROADMAP but not implemented. |
| **Model Comparison CLI (`llm-bench compare`)** | Missing | Outlined in README/ROADMAP; CLI command does not exist. |
| **Workload Sweeps (Prompt/Output length matrix)** | Missing | Planned for v0.2; CLI cannot sweep input/output lengths. |
| **Multi-Backend Abstraction** | Missing | Hugging Face Transformers logic is directly coupled to `llm_bench.benchmark`. No backend interface exists. |
| **Serving Benchmarks (HTTP / Concurrent)** | Missing | No HTTP client, streaming token parser, or closed/open loop load generator. |

---

## 3. In-Depth Code & Architecture Audit

### 3.1. Benchmarking Methodology & Metric Correctness

1. **Generation Stopping & EOS Policy:**
   - In `src/llm_bench/benchmark.py:59`, the decode loop was strictly a `for _ in range(max_new_tokens - 1):`.
   - **Correction & Engineering Context:** Fixed-length generation that ignores EOS is a recognized, intentional methodology for controlled micro-benchmarking (stressing KV cache and memory bandwidth across exact token counts). When `ignore_eos=True`, the model generates subsequent tokens autoregressively (not padding tokens). However, natural task generation terminates at EOS.
   - *Requirement for v1.0:* Support both policies explicitly (`ignore_eos=True|False`), record actual generated token count, and validate generated token IDs.

2. **Decode Throughput Calculation:**
   - In `src/llm_bench/benchmark.py:99-105`:
     ```python
     decode_tokens = max(generated_tokens - 1, 0)
     decode_throughput = calculate_throughput(tokens=decode_tokens, seconds=decode_latency)
     ```
   - *Correctness:* This correctly attributes the 1st token to TTFT (prefill + first token generation) and tokens $2 \dots N$ to decode throughput over decode latency ($T_{end} - T_{first\_token}$).
   - *Deficiency:* Missing end-to-end token throughput ($\frac{T_{prompt} + T_{gen}}{T_{total}}$ or $\frac{T_{gen}}{T_{total}}$) and Time Per Output Token (TPOT = $\frac{T_{decode}}{N_{decode}}$).

3. **Inter-Token Latency (ITL):**
   - The current loop does not record individual token generation timestamps. While per-token `cudaSynchronize()` would add driver overhead if misused, streaming Serving Benchmarks (v2.0) or precise offline variance profiling require inter-token arrival histograms and P90/P99 latency.

### 3.2. CUDA Synchronization and Timing Hygiene

1. **Host-Device Synchronization:**
   - In `run_benchmark`:
     - Line 35: `torch.cuda.synchronize()` before `start = time.perf_counter()` (Good).
     - Line 49: `torch.cuda.synchronize()` before `first_token_time = time.perf_counter()` (Good).
     - Line 90: `torch.cuda.synchronize()` before `end = time.perf_counter()` (Good).
   - *Vulnerability:* Model weights loading and warm-up run transitions do not explicitly clear the CUDA cache (`torch.cuda.empty_cache()`), allowing memory fragmentation across repeated runs.

2. **Timer Precision:**
   - Uses `time.perf_counter()`, which is standard and monotonic on Linux.
   - For sub-millisecond kernel execution, `torch.cuda.Event(enable_timing=True)` is the standard PyTorch mechanism for asynchronous device-side elapsed time without host OS jitter. In v1.0, both host-level wall-clock timers and CUDA Event timers should be formalized.

### 3.3. KV Cache & Manual Decoding Correctness

1. **Cache Object Migration:**
   - Modern Transformers (v5.x / 4.4x+) introduced `DynamicCache` and deprecated returning tuples for `past_key_values`. The working tree update to `cache = outputs.cache` works for recent Transformers releases.
   - However, for cross-model compatibility, older models or custom architectures might return `outputs.past_key_values` or require `past_key_values=cache`.
2. **Attention Mask Tensor Concatenation on GPU:**
   - In `src/llm_bench/benchmark.py:60-70`:
     ```python
     attention_mask = torch.cat([
         attention_mask,
         torch.ones((attention_mask.shape[0], 1), device=attention_mask.device, dtype=attention_mask.dtype)
     ], dim=1)
     ```
   - Doing a `torch.cat` on GPU inside the inner decoding loop for every single generated token allocates a new tensor on CUDA and causes small kernel launches and memory churn.
   - *Fix:* Pre-allocate attention mask buffer or rely on causal masking without continuous GPU tensor concatenation when full context is present.

### 3.4. Memory Monitoring Lifecycle & Overhead

1. **NVML Monitor Thread Lifecycle:**
   - In `src/llm_bench/gpu.py`, `NvmlMemoryMonitor` spawns a daemon thread with `time.sleep(0.01)` (10 ms polling rate).
   - In `benchmark.py:92-93`, `nvml_peak_used_gb = memory_monitor.stop()` is called *after* `torch.cuda.synchronize()` and `end = time.perf_counter()`.
   - *Positive:* Timer `end` is captured *before* calling `memory_monitor.stop()`, avoiding sampling thread join overhead in the latency calculation.
   - *Negative:* In `run_repeated_benchmark`, the cold run is recorded, but between runs `nvmlInit()` is invoked repeatedly without `nvmlShutdown()`. While driver handles are resilient, proper context management (`__enter__` / `__exit__`) is required.
   - *Granularity:* Peak device memory from NVML represents the entire system GPU state (including display server / desktop compositor if any). This must always be clearly distinguished from PyTorch allocated tensor memory (`torch.cuda.max_memory_allocated()`).

### 3.5. Error Handling, Model Loading & Reproducibility

1. **Offline & Network Resilience:**
   - As observed in our live baseline test, Hugging Face `AutoModelForCausalLM.from_pretrained` attempted 5 retries to contact `huggingface.co` before falling back to local cache, adding over 20 seconds of unnecessary timeout latency.
   - *Fix:* Add an explicit `local_files_only=True` flag or detection mechanism when local model weights exist, avoiding network stalls during benchmarking.
2. **Precision Hardcoding:**
   - `model.py` hardcodes `dtype=torch.float16`. On architectures where `bfloat16` or `float32` or quantized models (`bitsandbytes`, `AWQ`, `GPTQ`) are tested, this crashes or silently produces incorrect precision.
3. **Seed & Determinism:**
   - Greedy decoding (`argmax`) is currently deterministic, but no explicit `torch.manual_seed(seed)` or `transformers.set_seed(seed)` is called. For sampling experiments (temperature > 0), reproducibility metadata is incomplete without seed tracking.

### 3.6. Test Coverage Gaps

- Current tests in `tests/`:
  - `test_metrics.py`: Only 2 trivial unit tests for `calculate_throughput` (duplicated in the file) and `summarize`.
  - `test_result.py`: Completely empty (0 bytes).
- Gaps:
  - No tests for CLI argument parsing.
  - No tests for JSON saving / loading.
  - No mock tests for GPU info extraction when CUDA or NVML is unavailable.
  - No integration tests verifying end-to-end benchmark execution with dummy inputs or small CPU-based models.

---

## 4. Current Technical Debt Summary

1. **Uncommitted Changes:** Working tree contains uncommitted edits in `benchmark.py`, `cli.py`, `gpu.py`, and `result.py`. These must be stabilized, verified, and committed before new work begins.
2. **Missing Result Data Contracts:** Benchmark output dictionaries have arbitrary keys that vary across commits. A formal versioned Pydantic schema is required.
3. **No Backend Separation:** Model loading and inference are intertwined with timing loops, preventing straightforward addition of vLLM or llama.cpp.
4. **Duplicate Functions in Test Suite:** `tests/test_metrics.py` defines `def test_calculate_throughput()` twice.
