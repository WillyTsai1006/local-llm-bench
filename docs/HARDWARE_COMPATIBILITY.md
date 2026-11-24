# Hardware Feasibility & Compatibility Analysis: GTX 1650 Max-Q (4 GiB)

## 1. Physical Hardware & Driver Constraints

### 1.1. GPU Specifications (NVIDIA GeForce GTX 1650 with Max-Q Design)
- **Architecture:** Turing (TU117 core)
- **Compute Capability (SM):** **7.5** (`sm_75`)
- **Total Physical VRAM:** **4096 MiB (4.0 GiB)**
- **Memory Bus Width:** 128-bit GDDR6 / GDDR5 (~112 - 144 GB/s theoretical memory bandwidth)
- **Half-Precision (FP16):** Supported via standard CUDA cores (FP16x2 vector math).
- **Tensor Cores:** **Not present on TU117.** (Note: Desktop/Mobile TU117 silicon omits Tensor Cores; SM 7.5 compute capability indicates the Turing ISA instruction set, not the presence of hardware Tensor Cores. Do not confuse compute capability with Tensor Core availability).
- **Bfloat16 (BF16):**
  - PyTorch reports `torch.cuda.is_bf16_supported() == True` on SM 7.5 via software simulation/conversion.
  - *Engineering Note:* SM 7.5 does **not** have native hardware BF16 execution (introduced in Ampere SM 8.0). Running BF16 on Turing incurs conversion overhead or software emulation; **FP16 is the optimal native half precision** for SM 7.5.
- **System Memory:** 16 GiB Host RAM.
- **NVIDIA Driver:** `615.78.08` with CUDA 13.2 runtime compatibility.

---

## 2. Backend Feasibility & Compatibility Matrix

| Backend | Local Hardware Support | Status & Constraints | Feasibility on 4 GiB GTX 1650 Max-Q |
| :--- | :--- | :--- | :--- |
| **Hugging Face Transformers** | Fully Supported | Working on PyTorch 2.15+cu132. Native FP16 execution verified empirically. | **High Feasibility:** Models $\le 1.5\text{B}$ parameters fit comfortably in FP16 or INT8/INT4. |
| **llama.cpp / llama-cpp-python** | **Unverified until execution** | Build with CUDA (`GGML_CUDA=1`) for `sm_75` expected to work, but pending actual local execution validation. Highly optimized for low-VRAM architectures. | **Expected High Feasibility (Pending verification):** GGUF quantized models (Q4_K_M, Q5_K_M, Q8_0) up to 3B parameters can fit in 4 GiB VRAM with offloading. |
| **vLLM** | **Unverified / Blocked on Local VRAM & Python 3.15** | Official wheels require Python $\le 3.12$ (host has 3.15.0). Requires minimum ~4-8 GiB VRAM for PagedAttention buffers unless heavily tuned (`--gpu-memory-utilization 0.65 --enforce-eager`). | **Low Feasibility on Local Device:** VRAM headroom is exceptionally tight for default vLLM PagedAttention buffers. Requires isolated venv and tuning, or remote server validation. |

---

## 3. Deep-Dive on Backend Constraints

### 3.1. vLLM Constraints on 4 GiB VRAM
1. **PagedAttention & KV Cache Allocation:**
   - By default, vLLM attempts to allocate 90% of total VRAM for model weights + KV cache blocks.
   - On a 4096 MiB card with desktop OS taking ~200-400 MiB, only ~3600 MiB is free.
   - A 0.5B model in FP16 consumes ~1.0 GiB weights.
   - CUDA context and PyTorch runtime consume ~400-500 MiB.
   - Leftover KV cache buffer: ~1.5 - 2.0 GiB.
   - *Feasibility:* vLLM can only run with explicit flags:
     `gpu_memory_utilization=0.65`, `enforce_eager=True` (disabling CUDA graph capture to save VRAM), and small `max_model_len` (e.g. 512).
2. **Python 3.15 Wheel Compatibility:**
   - Current local Python is `3.15.0`. Official pre-built wheels for `vllm` are typically distributed for Python 3.10, 3.11, and 3.12. Installing vLLM in the primary `.venv` would require building from source (which requires extensive build dependencies) or using an isolated Python 3.11/3.12 container/virtualenv.

### 3.2. llama.cpp Compatibility
- `llama.cpp` (and `llama-cpp-python`) supports CUDA offload for SM 7.5.
- Because GGML executes GGUF quantized weights (e.g. Q4_K_M for 0.5B is ~350 MB, 1.5B is ~1.1 GB, 3B is ~2.0 GB), it easily fits inside 4 GiB VRAM with 100% of layers offloaded to CUDA.
- Extremely low runtime memory overhead compared to full PyTorch.

---

## 4. Workload Sizing & Model Selection for 4 GiB VRAM

*(Note: Values for unmeasured models are analytical estimates based on weight footprint $2 \text{ bytes/param}$ for FP16 and KV cache formulas. Actual runtime VRAM must be empirically measured).*

| Model | Parameters | Precision / Quant | Weights Size (Est.) | Runtime VRAM (Est. / Measured) | Suitability |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen2.5-0.5B** | 0.49B | FP16 | ~0.98 GiB | **1.42 GiB (Empirically Measured)** | **Primary Reference Model** |
| **Qwen2.5-1.5B** | 1.54B | FP16 | ~3.08 GiB | ~3.70 GiB (Est.) | Near memory ceiling; short context only |
| **Qwen2.5-1.5B** | 1.54B | Q4_K_M (GGUF) | ~1.10 GiB | ~1.60 GiB (Est., unverified) | **Recommended for comparison** |
| **Llama-3.2-1B** | 1.23B | FP16 | ~2.46 GiB | ~3.10 GiB (Est.) | Supported with context $\le 1024$ |
| **SmolLM2-360M** | 0.36B | FP16 | ~0.72 GiB | ~1.10 GiB (Est.) | Excellent lightweight baseline |
| **7B Models** | 7.0B | Any | $\ge 4.5$ GiB | > 4.0 GiB | **Infeasible on 4 GiB GPU** (Exceeds VRAM) |

---

## 5. Environment Isolation Strategy

To preserve the working `.venv` (Python 3.15 with PyTorch 2.15+cu132):
- **Never install incompatible wheels into `.venv`:** Keep `.venv` clean and functioning for the primary Transformers and core framework.
- **Backend Isolation via Subprocesses / Separate Venvs:**
  - For vLLM: Deploy via Docker container or dedicated Python 3.11 venv running an OpenAI-compatible server.
  - For llama.cpp: Use either `llama-server` binary or `llama-cpp-python` compiled with CUDA support.
  - Test serving benchmarks over standard HTTP/REST, completely decoupling dependency versions.
