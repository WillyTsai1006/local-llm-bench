# Hardware Feasibility & Backend Compatibility Matrix

## 1. Local Host Hardware Profile (Verified)
- **GPU:** NVIDIA GeForce GTX 1650 with Max-Q Design (Turing TU117)
- **Compute Capability:** `7.5` (`sm_75`) — **No Tensor Cores on TU117**; FP16 `M=1` uses native CUDA-core `gemv2T`, whereas cuBLAS `M >= 2` FP16 dispatches slow `volta_*_s884gemm_fp16_64x64` kernels (see [docs/FINAL_AUDIT.md](FINAL_AUDIT.md)).
- **Total VRAM:** `4096 MiB` (`4.00 GiB`), `35 W` Max-Q TDP.
- **CPU / Host RAM:** Intel Core i7-10750H @ 2.60GHz, `7.56 GiB` Host RAM (detected via `/proc/meminfo`).
- **Driver / Toolchains:** NVIDIA Driver `620.73.04` (updated from `615.78.08` during session), Fedora GCC `16.2.1`, CMake `4.3.0`, Python `3.15.2` (`.venv`) and Python `3.12.15` (`~/.local/bin/python3.12`).

---

## 2. Backend Validation Matrix

| Backend | Implemented | Unit / Protocol Tested | Hardware-Validated (GTX 1650 Max-Q) | Notes & Exact Status |
| :--- | :---: | :---: | :---: | :--- |
| **`transformers`** (`5.24.0`) | Yes | Yes | **Yes** (Offline + Serving) | Parity (`batch=1,2`), 3-architecture cross-model comparison, and live SSE serving verified. |
| **`llamacpp`** (`0.4.9+cu132`) | Yes | Yes | **Yes** (CPU + CUDA + `llama_cpp.server`) | Validated in isolated Python 3.12 venv `.validation_envs/llamacpp` with CUDA 13.2 user-space runtime (`libggml-cuda.so`), `Q4_K_M` CPU/CUDA, `FP16` CUDA, and `llama_cpp.server` SSE serving. |
| **`vllm`** | Yes | Yes (compat + adapter) | **Blocked locally** | Blocked by 4.00 GiB VRAM, TU117 lacking Tensor Cores, and `.venv` Python `3.15.2`; external RTX 5060 procedure below. |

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

## 4. Version-Pinned vLLM External Validation Procedure (RTX 5060 Laptop GPU)

See the complete standalone procedure, exact published package pins vs. upstream minimum/range bounds, closed-loop `1, 2, 4, 8` and open-loop sweeps, and artifact import workflow in **[docs/VLLM_RTX5060_VALIDATION.md](VLLM_RTX5060_VALIDATION.md)**.

Summary of verified upstream targets (`vllm==0.34.0`, published `2026-11-16`):
- **Target Hardware:** NVIDIA RTX 5060 Laptop GPU (`8 GiB` VRAM, Blackwell `sm_120`), WSL2 Ubuntu 24.04 or Linux.
- **Minimum Host Constraints (not exact pins):** Windows/Linux NVIDIA Driver `>= 580.65.06` (for CUDA `13.0`), Python `>= 3.11, < 3.15` (use `3.12`), disk `>= 20 GiB` free.
- **Exact Package Pins (`cu130` stack):** `vllm==0.34.0`, `torch==2.14.0` (`+cu130`), `torchaudio==2.11.0`, `torchvision==0.29.0`, `flashinfer-python==0.7.3`, `nvidia-cutlass-dsl[cu13]==4.8.0`.
