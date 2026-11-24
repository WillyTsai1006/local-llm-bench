# Engineering Specifications: Local LLM Bench v1.0 and v2.0

## 1. Local LLM Bench v1.0 Specification

### 1.1. Purpose & Scope
Version 1.0 delivers a scientifically defensible, reproducible, single-GPU local LLM inference benchmarking framework for offline evaluation. It replaces ad-hoc scripts with a structured, verified measurement pipeline.

### 1.2. Architecture Components (v1.0)
- **CLI Interface:** Commands for `system`, `run`, `sweep`, `compare`, and `export`.
- **System Profiler:** Hardware, CUDA, driver, OS, and Python/PyTorch environment discovery.
- **Model Engine (Transformers):** Configurable model loader supporting FP16, BF16, FP32, device selection, and local cache prioritization.
- **Inference Pipeline:**
  - Tokenizer encoder with controlled prompt padding/truncation.
  - Model loading timer ($T_{load}$).
  - Cold run execution (first inference latency $T_{cold}$).
  - Parameterized warm-up runs ($N_{warmup}$).
  - Formal repeated benchmark runs ($N_{runs}$).
  - Autoregressive generation loop with explicit EOS policies (`ignore_eos=True|False`).
- **Timing & Synchronization:**
  - Double synchronization around prefill phase ($T_{prefill} \to TTFT$).
  - Per-token or batch synchronization for decode phase ($T_{decode}$).
  - Total end-to-end inference latency ($T_{e2e} = TTFT + T_{decode}$).
- **Memory Profiler:**
  - PyTorch CUDA allocator stats: Peak Allocated, Peak Reserved.
  - NVML device-level sampler: Peak Total Used, Baseline Idle Memory, Delta Memory.
- **Metrics Calculator:**
  - TTFT (Time to First Token) [seconds / milliseconds]
  - Decode Latency [seconds]
  - End-to-End Latency [seconds]
  - Decode Token Throughput: $\frac{N_{output} - 1}{T_{decode}}$ [tokens/sec]
  - Total Token Throughput: $\frac{N_{output}}{T_{e2e}}$ or $\frac{N_{input} + N_{output}}{T_{e2e}}$ [tokens/sec]
  - Time Per Output Token (TPOT): $\frac{T_{decode}}{N_{output} - 1} \times 1000$ [ms/token]
  - Distribution Summary: Mean, Median, Min, Max, P90, Standard Deviation.
- **Serialization & Data Contracts:**
  - Versioned JSON result schema (`schema_version: "1.0.0"`).
  - CSV export for matrix and comparison analyses.

### 1.3. Result Schema Contract (v1.0)
The benchmark result must strictly adhere to the following schema structure:

```json
{
  "$schema": "https://local-llm-bench.dev/schemas/v1.0.0/result.json",
  "schema_version": "1.0.0",
  "metadata": {
    "benchmark_id": "bench_20261124_153800_qwen",
    "timestamp_utc": "2026-11-24T07:38:00Z",
    "git_commit": "2859465",
    "command": "llm-bench run --model Qwen/Qwen2.5-0.5B --runs 5"
  },
  "system": {
    "os": "Linux 6.x (Fedora)",
    "python_version": "3.15.0",
    "torch_version": "2.15.0+cu132",
    "cuda_available": true,
    "cuda_runtime_version": "13.2",
    "nvidia_driver_version": "615.78.08",
    "gpu_name": "NVIDIA GeForce GTX 1650 with Max-Q Design",
    "gpu_compute_capability": "7.5",
    "vram_total_gb": 4.0,
    "cpu_model": "Intel Core i7-...",
    "ram_total_gb": 16.0
  },
  "config": {
    "backend": "transformers",
    "model_name_or_path": "Qwen/Qwen2.5-0.5B",
    "model_revision": "main",
    "dtype": "float16",
    "quantization": null,
    "prompt": "Explain Linux virtual memory in simple terms.",
    "prompt_tokens": 10,
    "max_new_tokens": 64,
    "ignore_eos": true,
    "temperature": 0.0,
    "top_p": 1.0,
    "seed": 42,
    "runs": 5,
    "warmup_runs": 1
  },
  "summary": {
    "first_inference_latency_s": 5.194,
    "model_load_latency_s": 1.42,
    "ttft_ms": {
      "mean": 200.15,
      "median": 200.01,
      "min": 199.82,
      "max": 201.75,
      "p90": 201.50,
      "std": 0.82
    },
    "decode_latency_s": {
      "mean": 1.060,
      "median": 1.059,
      "min": 1.051,
      "max": 1.068,
      "p90": 1.066,
      "std": 0.006
    },
    "e2e_latency_s": {
      "mean": 1.261,
      "median": 1.261,
      "min": 1.251,
      "max": 1.268,
      "p90": 1.267,
      "std": 0.006
    },
    "tpot_ms": {
      "mean": 16.83,
      "median": 16.81,
      "min": 16.68,
      "max": 16.96,
      "p90": 16.92,
      "std": 0.10
    },
    "decode_throughput_tok_per_s": {
      "mean": 59.42,
      "median": 59.45,
      "min": 58.95,
      "max": 59.92,
      "p90": 59.10,
      "std": 0.33
    },
    "e2e_throughput_tok_per_s": {
      "mean": 50.75,
      "median": 50.75,
      "min": 50.45,
      "max": 51.14,
      "p90": 50.55,
      "std": 0.25
    },
    "pytorch_peak_allocated_gb": 0.94,
    "pytorch_peak_reserved_gb": 0.99,
    "nvml_peak_used_gb": 1.42,
    "nvml_delta_used_gb": 0.98
  },
  "runs": [
    {
      "run_index": 0,
      "ttft_s": 0.19998,
      "decode_latency_s": 1.05137,
      "e2e_latency_s": 1.25135,
      "prompt_tokens": 10,
      "generated_tokens": 64,
      "tpot_ms": 16.68,
      "decode_throughput_tok_per_s": 59.92,
      "pytorch_peak_allocated_gb": 0.94,
      "pytorch_peak_reserved_gb": 0.99,
      "nvml_peak_used_gb": 1.42
    }
  ],
  "output": {
    "sample_generated_text": "Explain Linux virtual memory in simple terms. Linux virtual memory..."
  }
}
```

---

## 2. Local LLM Bench v2.0 Specification

### 2.1. Purpose & Scope
Version 2.0 is the complete production release of `local-llm-bench`. It expands from single-threaded offline benchmarking into multi-backend comparison and high-performance HTTP serving benchmarking under synthetic concurrent traffic.

### 2.2. Architectural Pillars (v2.0)

```
+-----------------------------------------------------------------------------------+
|                            CLI & Benchmark Orchestrator                           |
|  - Offline Benchmarks (v1.0 engine)       - Serving Benchmarks (HTTP Client Load)  |
|  - Matrix Sweeps (Concurrency x Length)  - Comparison & Reporting Engine          |
+-----------------------------------------------------------------------------------+
             |                                                  |
             v                                                  v
+-----------------------------+                    +-----------------------------+
|    Backend Abstraction      |                    |    Load Generator & Client  |
|  - BaseBackend (ABC)        |                    |  - Closed-loop (Poisson)    |
|  - TransformersBackend      |                    |  - Open-loop (Arrival Rate) |
|  - VLLMBackend              |                    |  - HTTP Streaming Client    |
|  - LlamaCppBackend          |                    |  - SSE / Chunk Parser       |
+-----------------------------+                    +-----------------------------+
             |                                                  |
             v                                                  v
+-----------------------------------------------------------------------------------+
|                        Unified Hardware & Telemetry Engine                        |
|  - GPU: NVML (VRAM, Util %, Temp, Power Watts, Clock)                             |
|  - Host: psutil (CPU %, Host RAM RSS/VMS)                                         |
+-----------------------------------------------------------------------------------+
             |
             v
+-----------------------------------------------------------------------------------+
|                      Structured Telemetry & Statistical Core                      |
|  - Percentiles: P50, P90, P95, P99, Max                                           |
|  - TTFT, TPOT, Request Latency, Queue Wait Time, Inter-Token Latency (ITL)         |
|  - Request Throughput (req/s), Token Throughput (tok/s), Error Rates (4xx, 5xx)   |
|  - Result Serialization: Versioned JSON (v2.0.0), CSV, Interactive HTML / Rich    |
+-----------------------------------------------------------------------------------+
```

### 2.3. Key Functional Capabilities

1. **Pluggable Backend Interface:**
   - Unified lifecycle: `initialize()`, `load_model()`, `generate()`, `health_check()`, `shutdown()`.
   - Feature flags per backend:
     - `supports_continuous_batching`: `bool`
     - `supports_prefix_caching`: `bool`
     - `supports_quantization`: `list[str]`
     - `supported_devices`: `list[str]`

2. **Backend Implementations & Dependency Isolation:**
   - **Transformers Backend:** Standard reference implementation (PyTorch native).
   - **vLLM Backend:** High-throughput PagedAttention & continuous batching engine. (Subject to compute capability SM >= 7.0/7.5; isolated environment required).
   - **llama.cpp Backend:** High-efficiency C/C++ engine via `llama-cpp-python` or standalone server, supporting GGUF 2-bit to 8-bit quantization and CUDA offload.

3. **HTTP Serving Benchmark Engine:**
   - Benchmarks any OpenAI-compatible `/v1/completions` or `/v1/chat/completions` HTTP server (e.g., `vllm serve`, `llama-server`, `ollama`, `TGI`).
   - Server-Sent Events (SSE) streaming consumer:
     - Exact timestamp recording for HTTP request dispatch ($T_0$).
     - First chunk arrival timestamp ($T_1 \to TTFT$).
     - Inter-chunk arrival timestamps ($T_i - T_{i-1} \to ITL$).
     - Response completion timestamp ($T_{end} \to Latency$).
   - Concurrency modes:
     - **Closed-Loop (Virtual Users):** $N$ concurrent clients send requests immediately upon receiving prior response.
     - **Open-Loop (Poisson / Constant Rate):** Requests dispatched according to target requests/second ($\lambda$) regardless of current server queue depth.
   - Failure and error handling: Timeouts, HTTP 429 (rate limited), HTTP 500 (OOM or engine failure) tracked in error rate metrics.

4. **Telemetry & System Monitoring:**
   - Background daemon logging at 100ms intervals:
     - GPU compute utilization (%)
     - GPU memory used (MiB)
     - GPU power consumption (Watts)
     - GPU core temperature (°C)
     - Host CPU utilization (%)
     - Host resident set size (RAM MiB)

5. **Cross-Backend Comparison Framework:**
   - Enforces identical experimental controls:
     - Equivalent model weights (e.g. HuggingFace repo vs. equivalent GGUF quantization).
     - Controlled tokenizer alignment and special tokens.
     - Identical temperature (0.0 for greedy validation), top-p, and max tokens.
     - Automated generation of comparative tables and radar/bar charts.
