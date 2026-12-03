# Hardware Feasibility & Backend Compatibility Matrix

## 1. Local Host Hardware Profile (Verified)
- **GPU:** NVIDIA GeForce GTX 1650 with Max-Q Design (Turing TU117)
- **Compute Capability:** `7.5` (`sm_75`) — **No Tensor Cores on TU117**; FP16 `M=1` uses native CUDA-core `gemv2T`, whereas cuBLAS `M >= 2` FP16 dispatches slow `volta_*_s884gemm_fp16_64x64` kernels (see [docs/FINAL_AUDIT.md](FINAL_AUDIT.md)).
- **Total VRAM:** `4096 MiB` (`4.00 GiB`), `35 W` Max-Q TDP.
- **CPU / Host RAM:** Intel Core i7-10750H @ 2.60GHz, `7.56 GiB` Host RAM (detected via `/proc/meminfo`).
- **Driver / Toolchains:** NVIDIA Driver `620.73.04` (updated from `615.78.08` during session), Fedora GCC `16.2.1`, CMake `4.3.0`, Python `3.15.2` (`.venv`) and Python `3.12.15` (`~/.local/bin/python3.12`).

---

## 2. Backend Validation Matrix

| Backend | Implemented | Unit / Protocol Tested | Hardware-Validated | Notes & Exact Status |
| :--- | :---: | :---: | :---: | :--- |
| **`transformers`** (`5.22.2` / `5.24.0`) | Yes | Yes | **Yes** (GTX 1650 Max-Q & RTX 5060) | Parity (`batch=1,2`), 3-architecture cross-model comparison, and live SSE serving verified on both GPUs. |
| **`llamacpp`** (`0.4.9+cu132`) | Yes | Yes | **Yes** (GTX 1650 Max-Q: CPU + CUDA + `llama_cpp.server`) | Validated in isolated Python 3.12 venv `.validation_envs/llamacpp` with CUDA 13.2 user-space runtime (`libggml-cuda.so`), `Q4_K_M` CPU/CUDA, `FP16` CUDA, and compliant `llama_cpp.server` SSE serving. |
| **`vllm`** (`0.34.0`) | Yes | Yes | **Yes** (RTX 5060 Blackwell `sm_120`, WSL2 Ubuntu 24.04) | Validated in `.validation_envs/vllm` (`Python 3.12.16`, `torch==2.14.0+cu130`, `FLASH_ATTN` FlashAttention v2): offline, `vllm serve` SSE + cancellation, closed-loop `c=1,2,4,8` (`1,654.72 tok/s`), open-loop Poisson (`2,281.11 tok/s` peak), and `test_vllm_real_execution PASSED`. Blocked on GTX 1650 Max-Q (`4 GiB` VRAM, no Tensor Cores). |

---

## 3. Validated `llama.cpp` Isolated Setup (Fedora + GTX 1650 Max-Q)

Source compilation on Fedora with `g++ 16.2.1` + `nvcc 13.2.86` fails inside `cudafe++` parsing `/usr/include/c++/16/type_traits` (`__type_identity` error). The verified working user-space setup uses Python `3.12.15`, user-space CUDA `13.2` runtime libraries, and the prebuilt **`llama_cpp_python-0.4.9+cu132-cp312-cp312-linux_x86_64.whl`** (`230.9 MiB` from `JamePeng/llama-cpp-python` tag `v0.4.9-cu132-linux-20261130`):

```bash
~/.local/bin/python3.12 -m venv .validation_envs/llamacpp
.validation_envs/llamacpp/bin/pip install "nvidia-cuda-runtime==13.2.86" "nvidia-cublas==13.4.1.3"
.validation_envs/llamacpp/bin/pip install \
  "https://github.com/JamePeng/llama-cpp-python/releases/download/v0.4.9-cu132-linux-20261130/llama_cpp_python-0.4.9%2Bcu132-cp312-cp312-linux_x86_64.whl" \
  uvicorn fastapi pydantic-settings sse-starlette "starlette-context<0.4" diskcache jinja2 pytest
.validation_envs/llamacpp/bin/pip install -e .

CUDA_LIB="$PWD/.validation_envs/llamacpp/lib/python3.12/site-packages/nvidia/cu13/lib"
LLAMA_LIB="$PWD/.validation_envs/llamacpp/lib/python3.12/site-packages/llama_cpp/lib"
export LD_LIBRARY_PATH="$CUDA_LIB:$LLAMA_LIB:${LD_LIBRARY_PATH:-}"
```

---

## 4. Validated `vLLM` Setup (RTX 5060 Laptop GPU, Blackwell `sm_120`, WSL2 Ubuntu 24.04)

Validated end-to-end on **NVIDIA GeForce RTX 5060 Laptop GPU** (`8151 MiB` VRAM, Blackwell `sm_120`, Windows Driver `591.91`, CUDA `13.1` compat, WSL2 Ubuntu `24.04.5 LTS`):
- **Python Header Requirement for Triton JIT:** Ubuntu 24.04 system `/usr/bin/python3` lacks `Python.h`, which causes Triton's `CudaUtils` JIT compilation to fail unless `uv python install 3.12` (user-space CPython `3.12.16` bundling `include/python3.12/Python.h`) is used.
- **Exact Verified Stack (`.validation_envs/vllm`):** `vllm==0.34.0`, `torch==2.14.0+cu130`, `torchaudio==2.11.0+cu130`, `torchvision==0.29.0+cu130`, `flashinfer-python==0.7.3`, `nvidia-cutlass-dsl[cu13]==4.8.0`, `transformers==5.22.2`, `triton==3.8.0`. Attention backend: **`FLASH_ATTN` (FlashAttention v2)**.
- **Safe Laptop VRAM Setting:** Use `--gpu-memory-utilization 0.60` (`4.78 GiB` target, leaving >2 GiB headroom for Windows DWM / WSL2).
- See full procedure, commands, and results in **[docs/VLLM_RTX5060_VALIDATION.md](VLLM_RTX5060_VALIDATION.md)** and **[experiments/v2/vllm_rtx5060/ANALYSIS.md](../experiments/v2/vllm_rtx5060/ANALYSIS.md)**.
