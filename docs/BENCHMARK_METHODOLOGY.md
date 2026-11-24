# Benchmark Methodology & Metric Definitions

### 1.1. Generation and EOS Policies
In benchmarking inference engines, generation length policies must be explicitly configured:
1. **Fixed-Length Policy (`ignore_eos=True`):** The model continues generating autoregressively for exactly $N_{\text{max\_new\_tokens}}$ regardless of whether an End-Of-Sequence (`eos_token_id`) token is produced. This policy is essential for controlled throughput and memory stress tests, ensuring identical computational work across runs. *Note: Ignoring EOS continues autoregressive generation of subsequent tokens; it does not simply emit padding tokens.*
2. **Natural Generation Policy (`ignore_eos=False`):** Generation terminates immediately when the model emits an `eos_token_id` or reaches `max_new_tokens`. This policy measures real-world user completion latency and natural generation lengths.
Both policies are first-class options in Local LLM Bench.

---

## 2. Measurement Boundaries & Latency Decomposition

```
[Host Prompt Tokenization] (Not counted in GPU inference latency)
        |
        v
[Host-to-Device Memory Transfer] (Inputs to CUDA)
        |
========================= INFERENCE BOUNDARY START =========================
        |  torch.cuda.synchronize() -> Record T_start
        v
[Prefill Phase] (Forward pass over N_prompt tokens in parallel)
        |
[First Token Generation] (Argmax or sampling of first output token)
        |  torch.cuda.synchronize() -> Record T_first_token
        +--------------------------------------------------------------------> TTFT = T_first_token - T_start
        v
[Decode Phase] (Autoregressive loop generating tokens 2 ... N_gen)
        |  Iterative forward passes with KV cache
        |  Per-token generation
        v
========================== INFERENCE BOUNDARY END ==========================
        |  torch.cuda.synchronize() -> Record T_end
        +--------------------------------------------------------------------> Total Latency = T_end - T_start
                                                                              Decode Latency = T_end - T_first_token
```

---

## 3. Formal Metric Definitions & Units

### 3.1. Time to First Token (TTFT)
- **Definition:** The elapsed time from the start of the prefill forward pass until the first generated token is fully computed and available on the device.
- **Distinction:**
  - **Engine-side TTFT (Offline):** $T_{\text{first\_token}} - T_{\text{start}}$, measuring local prefill compute latency and first token generation on GPU.
  - **Client-observed Streaming TTFT (Serving):** $T_{\text{first\_chunk\_received}} - T_{\text{request\_sent}}$, which includes network transport, server queue wait time, prefill execution, token detokenization, and HTTP chunk transmission.
- **Unit:** Milliseconds ($ms$) or Seconds ($s$).
- **Formula:**
  $$\text{TTFT}_{\text{engine}} = T_{\text{first\_token}} - T_{\text{start}}$$
- **Significance:** Measures prompt processing latency and initial model responsiveness. Governed by GPU compute throughput and prompt sequence length.

### 3.2. Decode Latency
- **Definition:** The elapsed time spent generating tokens 2 through $N_{\text{generated}}$.
- **Unit:** Milliseconds ($ms$) or Seconds ($s$).
- **Formula:**
  $$T_{\text{decode}} = T_{\text{end}} - T_{\text{first\_token}}$$

### 3.3. Decode Throughput
- **Definition:** The rate at which new completion tokens are generated during the decode phase.
- **Unit:** Tokens per second ($\text{tokens/s}$).
- **Formula:**
  $$\text{Decode Throughput} = \frac{N_{\text{generated}} - 1}{T_{\text{decode}}}$$
- **Edge Case Handling:** When $N_{\text{generated}} < 2$ (e.g., only 1 token generated during prefill, or 0 tokens generated), decode throughput and TPOT are undefined. In such cases, the system records `None` / `null` rather than fabricating zero or infinite throughput.
- **Significance:** Measures autoregressive efficiency. Governed by GPU memory bandwidth (memory-bound regime) when batch size is small.

### 3.4. Time Per Output Token (TPOT)
- **Definition:** The average time required to generate each individual output token during the decode phase.
- **Unit:** Milliseconds per token ($\text{ms/token}$).
- **Formula:**
  $$\text{TPOT} = \frac{T_{\text{decode}}}{N_{\text{generated}} - 1} \times 1000 = \frac{1000}{\text{Decode Throughput}}$$

### 3.5. End-to-End Latency & Throughput
- **Total Latency ($T_{e2e}$):** $T_{\text{end}} - T_{\text{start}}$
- **Total Generation Throughput:**
  $$\text{Gen Throughput} = \frac{N_{\text{generated}}}{T_{e2e}}$$
- **Total System Throughput (Prefill + Decode):**
  $$\text{Total Throughput} = \frac{N_{\text{prompt}} + N_{\text{generated}}}{T_{e2e}}$$

### 3.6. Inter-Token Latency (ITL) (v2.0)
- **Definition:** The time interval between the emission of token $k$ and token $k-1$ in a streaming response.
- **Unit:** Milliseconds ($ms$).
- **Metrics:** P50, P90, P99, Max ITL (measures jitter and stutter during user-facing streaming).

---

### 3.7. Cold-Start, Model Loading, and First Inference Decomposition
It is critical to distinguish three distinct cold-start latency layers:
1. **Full Process Cold-Start Latency:** Total process invocation time from shell launch (`python -m ...`) through module imports, PyTorch initialization, CUDA runtime discovery, and exit.
2. **Model Loading Latency ($T_{\text{load}}$):** Time required to read model weights from disk/cache, instantiate PyTorch/backend data structures, and transfer parameters to GPU VRAM (`to('cuda')`).
3. **First Inference Latency ($T_{\text{first\_inference}}$):** Execution time of the very first inference forward pass with a loaded model on GPU. This includes initial CUDA kernel compilation/caching (JIT), PyTorch memory allocator pool expansion, and memory page commitment. Subsequent runs are **warm inference runs**.

---

## 4. Memory Profiling Semantics

All memory units calculated via power-of-two divisions ($1024^2, 1024^3$) are labeled using standard binary prefixes (**MiB** and **GiB**). Decimal prefixes (MB/GB) are reserved strictly for $10^6$ and $10^9$ bytes.

| Metric | Source | Scope | What it Represents |
| :--- | :--- | :--- | :--- |
| **PyTorch Peak Allocated (GiB)** | `torch.cuda.max_memory_allocated() / (1024**3)` | Process / PyTorch Caching Allocator | Exact memory occupied by active tensor storage (model weights, KV cache, activations). |
| **PyTorch Peak Reserved (GiB)** | `torch.cuda.max_memory_reserved() / (1024**3)` | Process / PyTorch Caching Allocator | Total memory requested from NVIDIA driver by PyTorch allocator (including unused cached blocks). |
| **NVML Sampled Peak Device Memory (GiB)** | `nvmlDeviceGetMemoryInfo() / (1024**3)` | Physical Device (Global) | Observed physical device-wide peak memory across all processes (including OS desktop, compositor, CUDA driver context). *Note: This is an observed system-wide peak, not an exact process-specific allocation.* |
| **NVML Baseline / Delta (GiB)** | Calculated | Physical Device (Global) | Observed difference between peak device memory and baseline idle memory before model load. |

---

## 5. Statistical Aggregations & Outlier Handling

Across $N$ measured runs:
- **Mean:** $\mu = \frac{1}{N}\sum_{i=1}^N x_i$
- **Median:** 50th percentile of sorted observations.
- **Standard Deviation:** Sample or population standard deviation measuring run-to-run jitter:
  $$\sigma = \sqrt{\frac{1}{N}\sum_{i=1}^N (x_i - \mu)^2}$$
- **Percentiles (P90, P95, P99):** Crucial for SLA evaluation in serving benchmarks (v2.0).
- **Warm-Up Policy:** At least 1-3 warm-up runs are strictly executed and discarded from statistical calculations to eliminate JIT compilation, kernel launch caches, and PyTorch allocator initialization.
