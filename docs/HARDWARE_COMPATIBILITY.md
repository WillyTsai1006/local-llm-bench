# Hardware Feasibility & Backend Compatibility Matrix

## 1. Local Host Hardware Profile (Verified)
- **GPU:** NVIDIA GeForce GTX 1650 with Max-Q Design (Turing TU117)
- **Compute Capability:** `7.5` (`sm_75`) — **No Tensor Cores on TU117**; FP16 supported on standard CUDA cores (`gemv2T` for `M=1`, whereas cuBLAS 13.4 `M >= 2` dispatches slow `volta_*_s884gemm_fp16_64x64` kernels — see [docs/FINAL_AUDIT.md](FINAL_AUDIT.md)).
- **Total VRAM:** `4096 MiB` (`4.00 GiB`), `35 W` Max-Q TDP.
- **Driver / CUDA / Python:** Driver `615.78.08`, PyTorch `2.15.0+cu132`, Python `3.15.2` (`.venv`).

---

## 2. Backend Validation & Compatibility Matrix

| Backend | Implementation Status | Test Status | Local Hardware Status | Exact Blockers |
| :--- | :--- | :--- | :--- | :--- |
| **`transformers`** (`5.24.0`) | Implemented (`TransformersBackend`, `OpenAIServingAdapter`) | Unit-tested + Hardware-validated | **Hardware-validated** on GTX 1650 Max-Q | None for models `<= 1.5B` FP16; `M >= 2` FP16 hits slow cuBLAS `s884` path on TU117. |
| **`llamacpp`** | Implemented (`LlamaCppBackend`, `LlamaCppServingAdapter`) | Unit-tested (mocked) + Protocol-tested | **Blocked locally** | `llama-cpp-python`, `llama-server`, and `.gguf` weights absent locally; `.venv` preserved without unapproved builds/downloads. |
| **`vllm`** | Implemented (`VLLMBackend`, `VLLMServingAdapter`) | Unit-tested (compatibility checks) + Protocol-tested | **Blocked locally** | Python `3.15.2` (upstream wheels target `3.9–3.12`), `4.00 GiB` VRAM headroom, TU117 lacking Tensor Cores, `vllm` not installed. |

---

## 3. llama.cpp Installation & Validation Procedure (Task 3)

No unapproved builds or GGUF downloads were executed. To validate `LlamaCppBackend` in an isolated environment without touching `.venv`:

- **Estimated Downloads & Build Prerequisites:**
  - `llama-cpp-python` source/wheel build (`>= 0.2.90`, ~50–100 MiB wheel/source + CUDA toolkit `nvcc` if compiling CUDA).
  - Small compatible GGUF model: e.g., `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`qwen2.5-0.5b-instruct-q4_k_m.gguf`, **~400–490 MiB** download; fits comfortably within `4.00 GiB` VRAM).
- **Exact Isolated Validation Commands (Run outside `.venv` after approval):**
```bash
# 1. Create isolated Python 3.12 environment (available at ~/.local/bin/python3.12)
~/.local/bin/python3.12 -m venv /tmp/venv-llamacpp
/tmp/venv-llamacpp/bin/pip install --upgrade pip

# 2. Install llama-cpp-python (CPU-only or CUDA if nvcc/cuda-devel is installed)
# CPU build:
/tmp/venv-llamacpp/bin/pip install llama-cpp-python
# OR CUDA build (requires nvcc):
# CMAKE_ARGS="-DGGML_CUDA=on" /tmp/venv-llamacpp/bin/pip install --no-cache-dir llama-cpp-python

# 3. Install local-llm-bench into isolated env
/tmp/venv-llamacpp/bin/pip install --no-deps -e .

# 4. Verify runtime capability (checks llama_supports_gpu_offload())
/tmp/venv-llamacpp/bin/llm-bench backends

# 5. Run real CPU and CUDA-offloaded offline benchmarks
/tmp/venv-llamacpp/bin/llm-bench run --backend llamacpp --device cpu --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --runs 5
/tmp/venv-llamacpp/bin/llm-bench run --backend llamacpp --device cuda --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf --runs 5
```

---

## 4. vLLM Candidate Environment Evaluation & Validation Plan (Task 4)

### Environment A: Fedora + NVIDIA GTX 1650 Max-Q (`4 GiB` VRAM, TU117 SM 7.5)
- **Python Compatibility:** Host `.venv` is Python `3.15.2` (upstream vLLM `0.6.x–0.8.x` prebuilt wheels support Python `3.9–3.12`, though Python `3.12` exists at `~/.local/bin/python3.12`).
- **CUDA & Architecture:** CUDA `13.2` runtime (`Driver 615.78.08`); TU117 `sm_75` has **no Tensor Cores**, meaning FlashAttention-2 (`sm_80+`) is unsupported and XFormers/FlashInfer fallbacks are required.
- **VRAM Headroom:** Total physical VRAM is `4.00 GiB` (~`3.64 GiB` free with desktop session). Even with `--enforce-eager --gpu-memory-utilization 0.65 --max-model-len 512`, PagedAttention KV-cache blocks + runtime buffers leave minimal concurrency capacity.
- **Conclusion:** **Blocked locally** for practical multi-request vLLM validation without unapproved downloads and isolated source/wheel installs.

### Environment B: Alternative NVIDIA RTX 5060 Laptop GPU (`8 GiB` VRAM, Blackwell `sm_120`, WSL2 / Linux)
- **Python Compatibility:** Python `3.11` or `3.12` (recommended `uv venv --python 3.12`).
- **CUDA & PyTorch Compatibility:** Blackwell `sm_120` requires **CUDA 12.8+** and **PyTorch >= 2.7 (cu128)** with **vLLM >= 0.8.x** (earlier CUDA 12.1/12.4 vLLM wheels lack `sm_120` SASS kernels).
- **Attention Backend:** FlashAttention-2 / FlashInfer / SDPA supported on `sm_120` Tensor Cores.
- **VRAM Headroom (`8 GiB`):** Comfortably runs `0.5B`–`3B` FP16/BF16 or `7B` AWQ/GPTQ (`~4.5–5.5 GiB`) with continuous batching enabled (`--gpu-memory-utilization 0.85`).
- **Exact External Validation Procedure:**
```bash
# 1. Create isolated Python 3.12 environment on Linux or WSL2 (Ubuntu 22.04/24.04)
uv venv /tmp/venv-vllm --python 3.12
source /tmp/venv-vllm/bin/activate

# 2. Install vLLM (CUDA 12.8+ Blackwell-compatible release) and local-llm-bench
uv pip install "vllm>=0.8.0"
pip install --no-deps -e .

# 3. Verify backend discovery
llm-bench backends

# 4. Offline validation
llm-bench run --backend vllm --model Qwen/Qwen2.5-0.5B --precision float16 --runs 5 --output results/vllm_offline.json

# 5. Launch vLLM OpenAI-compatible serving endpoint
vllm serve Qwen/Qwen2.5-0.5B --dtype float16 --gpu-memory-utilization 0.85 --max-model-len 2048 --port 8000

# 6. Run closed-loop and open-loop serving validation against vLLM
llm-bench serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model Qwen/Qwen2.5-0.5B --mode closed-loop --concurrency 8 --num-requests 100 --output results/vllm_c8.json
llm-bench serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model Qwen/Qwen2.5-0.5B --mode open-loop --arrival-rate 10.0 --arrival-pattern poisson --num-requests 100 --output results/vllm_open_r10.json
```
- **Expected Validation Criteria:** `backends` reports `vllm` `installed=Yes`, `hardware_compatible=Yes`; `serve-bench` achieves `100/100` `success_rate == 1.0`, `token_count_source == "usage"`, and aggregate `tok/s` scaling above `concurrency=1` due to continuous batching.
