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

### 4.1. Candidate Environment Comparison
- **Local Fedora GTX 1650 Max-Q (`4 GiB`, TU117 `sm_75`):** Unsuitable for real `vLLM` validation due to `4.00 GiB` VRAM ceiling, lack of Tensor Cores (no FlashAttention-2), and Python `3.15.2` in `.venv`.
- **Target External Environment — NVIDIA RTX 5060 Laptop GPU (`8 GiB` VRAM, Blackwell `sm_120`) under WSL2 (Ubuntu 24.04) or Linux:**
  - **NVIDIA Driver:** Minimum `>= 570.x` (`575+` recommended for Blackwell `sm_120`).
  - **CUDA & PyTorch:** **CUDA `12.8`** (`cu128` wheels) + **PyTorch `>= 2.7.0`** (`cu128` index) — earlier CUDA 12.1/12.4 wheels lack `sm_120` SASS kernels and fail with `no kernel image is available for execution on the device`.
  - **Python:** **`3.12`** (e.g., `3.12.x`).
  - **vLLM Version:** **`vllm>=0.8.5`** (with `TORCH_CUDA_ARCH_LIST="12.0"` set if building FlashInfer/JIT kernels).
  - **Attention Backend:** FlashInfer / FlashAttention-2 / SDPA on `sm_120` Tensor Cores.
  - **Required Disk Space:** **`~15–20 GiB`** free (`~6–8 GiB` for CUDA 12.8 PyTorch + vLLM + FlashInfer wheels/cache, `~2–5 GiB` for small test models and KV/JIT caches).

### 4.2. Step-by-Step External Validation Commands (RTX 5060 WSL2 / Linux)

```bash
# 1. Hardware & disk check (verify >= 20 GiB free, Driver >= 570, RTX 5060 8 GiB)
nvidia-smi
df -h .

# 2. Create isolated Python 3.12 environment
uv venv ~/venvs/llm-bench-vllm --python 3.12
source ~/venvs/llm-bench-vllm/bin/activate

# 3. Install pinned PyTorch cu128 + vLLM + local-llm-bench (with base deps)
uv pip install "torch>=2.7.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install "vllm>=0.8.5" --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"

# 4. Pre-download reference model (~1.0 GiB) & verify backend discovery
export TORCH_CUDA_ARCH_LIST="12.0"
hf download Qwen/Qwen2.5-0.5B-Instruct
llm-bench system
llm-bench backends

# 5. Offline vLLM validation (5 measured runs)
llm-bench run \
  --backend vllm \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --precision float16 \
  --prompt-tokens 64 \
  --max-new-tokens 64 \
  --runs 5 \
  --warmup-runs 1 \
  --output results/vllm_rtx5060_offline.json

# 6. Launch vLLM OpenAI-compatible HTTP server (8 GiB VRAM safe budget)
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --dtype float16 \
  --gpu-memory-utilization 0.80 \
  --max-model-len 2048 \
  --host 127.0.0.1 \
  --port 8000 &
VLLM_PID=$!
# Wait for /health, then run closed-loop & open-loop serving benchmarks
llm-bench serve-bench \
  --endpoint http://127.0.0.1:8000 \
  --backend vllm \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --mode closed-loop \
  --concurrency 8 \
  --num-requests 100 \
  --prompt-tokens 32 \
  --max-new-tokens 32 \
  --output results/vllm_rtx5060_c8.json

llm-bench serve-bench \
  --endpoint http://127.0.0.1:8000 \
  --backend vllm \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --mode open-loop \
  --arrival-rate 15.0 \
  --arrival-pattern poisson \
  --max-pending 64 \
  --num-requests 100 \
  --prompt-tokens 32 \
  --max-new-tokens 32 \
  --output results/vllm_rtx5060_open_r15.json

kill $VLLM_PID

# 7. Run vLLM integration tests
pytest -v -m vllm tests/test_backends.py
```

### 4.3. Acceptance Criteria for RTX 5060 Validation
1. `llm-bench backends` reports `vllm`: `installed=Yes`, `hardware_compatible=Yes`, `execution_modes=offline, serving`.
2. `llm-bench run --backend vllm` completes 5 measured runs with `generated_tokens == 64` and zero CUDA kernel errors.
3. `llm-bench serve-bench` at `concurrency=8`, `num_requests=100` achieves `success_rate == 1.0`, `token_count_source == "usage"`, and aggregate output throughput higher than `concurrency=1` (confirming continuous batching).
4. `pytest -v -m vllm tests/test_backends.py` passes without skipping.
