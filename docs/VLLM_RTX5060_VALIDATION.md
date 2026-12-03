# vLLM Validation Procedure & Verified Results — NVIDIA RTX 5060 Laptop GPU (Blackwell `sm_120`)

**Validation Status:** **COMPLETED & PASSED (`2026-12-03`)**  
**Verified Stack:** `vllm==0.34.0`, `torch==2.14.0+cu130`, `torchaudio==2.11.0+cu130`, `torchvision==0.29.0+cu130`, `flashinfer-python==0.7.3`, `nvidia-cutlass-dsl[cu13]==4.8.0`, `transformers==5.22.2`, `triton==3.8.0` in `.validation_envs/vllm` (user-space `uv` Python `3.12.16` with `Python.h`).  
**Validated Hardware:** NVIDIA GeForce RTX 5060 Laptop GPU (`8151 MiB` GDDR7 VRAM, Blackwell `sm_120`, compute capability `12.0`, Windows Driver `591.91`, CUDA `13.1` compat, WSL2 Ubuntu `24.04.5 LTS`).  
**Artifacts & Analysis:** [experiments/v2/vllm_rtx5060/ANALYSIS.md](../experiments/v2/vllm_rtx5060/ANALYSIS.md) | [experiments/v2/vllm_rtx5060/reproduce_rtx5060.sh](../experiments/v2/vllm_rtx5060/reproduce_rtx5060.sh) | [experiments/v2/vllm_rtx5060/requirements_freeze.txt](../experiments/v2/vllm_rtx5060/requirements_freeze.txt)

> [!IMPORTANT]
> **Constraints vs. Exact Pins:** NVIDIA host driver versions, Python compatibility ranges, and upstream `requires_dist` bounds marked with `>=` or `<` are **minimum/range constraints**, **not** exact dependency pins. Exact package pins (`==`) below reflect the published `vllm==0.34.0` wheel dependency graph and `cu130` index verified upstream.

---

## 1. Hardware & WSL2 Prerequisites

- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (`8 GiB` VRAM, compute capability `12.0` / `sm_120`).
- **Windows Host NVIDIA Driver (Minimum Constraint):** **`>= 580.65.06`** (NVIDIA Release 580+ branch required for CUDA `13.0` / `cu130` minor-version compatibility under WSL2; WSL2 shares the Windows host driver via `/usr/lib/wsl/lib/libcuda.so`).
- **WSL2 Kernel & Memory (`.wslconfig` on Windows `%UserProfile%\.wslconfig`):**
  ```ini
  [wsl2]
  memory=12GB
  swap=4GB
  ```
- **Free Disk Space (Minimum Constraint):** **`>= 20 GiB`** free inside the WSL2 filesystem (`~6–8 GiB` for CUDA 13.0 PyTorch + vLLM + FlashInfer + kernel cache, `~2–4 GiB` for cached Hugging Face checkpoints and experiment results).
- **OS & Build Tools:** Ubuntu 24.04 LTS (`x86_64`), `git`, `curl`, `uv` (`>= 0.5`), and **exact Python minor line `3.12`** (e.g., `3.12.15`; `vllm==0.34.0` `requires_python` constraint is `>=3.11,<3.15`, so `.venv`'s local Python `3.15.2` is incompatible).

---

## 2. Exact Version-Pinned Dependencies & Upstream Bounds

### 2.1. Exact Published Package Pins (`vllm==0.34.0`, `cu130` Stack)

| Package | Exact Version Pin | Wheel / Source Index | Verification Source |
| :--- | :--- | :--- | :--- |
| **`vllm`** | `==0.34.0` | `https://wheels.vllm.ai/0.34.0/cu130/` (`vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl`) | PyPI JSON + GitHub Release `v0.34.0` |
| **`torch`** | `==2.14.0` | `https://download.pytorch.org/whl/cu130` (`torch-2.14.0+cu130-cp312-cp312-manylinux_2_28_x86_64.whl`) | PyPI `vllm==0.34.0` `requires_dist` |
| **`torchaudio`** | `==2.11.0` | `https://download.pytorch.org/whl/cu130` | PyPI `vllm==0.34.0` `requires_dist` |
| **`torchvision`** | `==0.29.0` | `https://download.pytorch.org/whl/cu130` | PyPI `vllm==0.34.0` `requires_dist` |
| **`flashinfer-python`** | `==0.7.3` | PyPI | PyPI `vllm==0.34.0` `requires_dist` |
| **`nvidia-cutlass-dsl[cu13]`** | `==4.8.0` | PyPI | PyPI `vllm==0.34.0` `requires_dist` |

### 2.2. Upstream Range Constraints (Explicitly Not Exact Pins)

From `vllm==0.34.0` metadata and `v0.34.0` release notes:
- `python`: `>=3.11,<3.15` (target Python `3.12`)
- `transformers`: `<5.23.0,>=5.16.1`
- `tokenizers`: `>=0.23.3`
- `huggingface_hub`: `>=2.0.0`
- `pydantic`: `>=2.12.0`
- `nvidia-cudnn-frontend`: `>=1.31.0`
- `torchcodec`: `>=0.14`

---

## 3. Installation Procedure (WSL2 Ubuntu 24.04)

```bash
# 1. Verify WSL2 GPU visibility, host driver (>= 580.65.06 for CUDA 13.0), and disk (>= 20 GiB)
nvidia-smi
df -h .

# 2. Clone repository on branch v2-dev
git clone -b v2-dev https://github.com/WillyTsai1006/local-llm-bench.git
cd local-llm-bench

# 3. Create isolated Python 3.12 virtual environment
uv venv .validation_envs/vllm_rtx5060 --python 3.12 --seed
source .validation_envs/vllm_rtx5060/bin/activate

# 4. Install exact pinned PyTorch cu130 stack + vLLM 0.34.0 cu130
uv pip install \
  "torch==2.14.0" \
  "torchaudio==2.11.0" \
  "torchvision==0.29.0" \
  --index-url https://download.pytorch.org/whl/cu130

uv pip install \
  "vllm==0.34.0" \
  "flashinfer-python==0.7.3" \
  "nvidia-cutlass-dsl[cu13]==4.8.0" \
  --extra-index-url https://wheels.vllm.ai/0.34.0/cu130 \
  --extra-index-url https://download.pytorch.org/whl/cu130

# Download precompiled FlashInfer / Blackwell kernels to avoid first-run JIT stalls
vllm download-kernels

# 5. Install local-llm-bench editable + dev tools and verify dependency integrity
pip install -e ".[dev]"
pip check

# 6. Verify Blackwell sm_120 detection and backend capability registration
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'cap:', torch.cuda.get_device_capability(0))"
llm-bench system
llm-bench backends
```

> [!NOTE]
> **Verified RTX 5060 WSL2 Findings:**
> 1. Ubuntu 24.04 system `/usr/bin/python3` lacks `Python.h`, which breaks Triton's `CudaUtils` JIT compilation. Use `uv python install 3.12` + `uv venv .validation_envs/vllm --python 3.12 --python-preference only-managed --seed` so user-space CPython `3.12.16` provides `Python.h` without installing system packages.
> 2. Windows DWM consumes `~1.1–1.5 GiB` of the `8151 MiB` VRAM on laptop GPUs. Use **`--gpu-memory-utilization 0.60`** (`4.78 GiB` budget → `3.19 GiB` KV cache / `278,528` tokens) instead of `0.80` for safe headroom.
> 3. Runtime attention backend selected on Blackwell `sm_120`: **`FLASH_ATTN` (FlashAttention v2)**.
> 4. `llm-bench compare` exports CSV via `--output-csv` (not `--csv`).

---

## 4. Offline Benchmark Commands

Pre-download the reference checkpoint cleanly so download latency is excluded from `model_load_latency_s`, then run 5 measured runs matching the Fedora `Transformers` / `llama.cpp` cross-backend matrix (`Qwen/Qwen2.5-0.5B-Instruct`, `float16`, `64` in / `64` out, `ignore_eos=True`):

```bash
mkdir -p experiments/v2/vllm_rtx5060

hf download Qwen/Qwen2.5-0.5B-Instruct

llm-bench run \
  --backend vllm \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --precision float16 \
  --prompt-tokens 64 \
  --max-new-tokens 64 \
  --runs 5 \
  --warmup-runs 1 \
  --seed 42 \
  --ignore-eos \
  --output experiments/v2/vllm_rtx5060/vllm_offline_fp16.json
```

---

## 5. Serving Benchmark Commands

### 5.1. Launch `vllm serve`

Start the OpenAI-compatible HTTP engine on loopback port `8000` and wait for `/health`:

```bash
vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.80 \
  --host 127.0.0.1 \
  --port 8000 > /tmp/vllm_rtx5060_server.log 2>&1 &
VLLM_PID=$!

until curl -sf http://127.0.0.1:8000/health; do sleep 2; done
```

### 5.2. Closed-Loop Concurrency Sweep (`c = 1, 2, 4, 8`)

Run all four concurrency levels sequentially with `100` requests per level (`32` input tokens / `32` output tokens, `ignore_eos=True`) for statistically sound P95/P99 latency distributions:

```bash
for C in 1 2 4 8; do
  llm-bench serve-bench \
    --endpoint http://127.0.0.1:8000 \
    --backend vllm \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --mode closed-loop \
    --concurrency "${C}" \
    --num-requests 100 \
    --prompt-tokens 32 \
    --max-new-tokens 32 \
    --ignore-eos \
    --output "experiments/v2/vllm_rtx5060/serve_vllm_c${C}.json" \
    --output-csv "experiments/v2/vllm_rtx5060/serve_vllm_c${C}_requests.csv" \
    --telemetry-csv "experiments/v2/vllm_rtx5060/serve_vllm_c${C}_telemetry.csv"
done
```

### 5.3. Open-Loop Benchmark Configuration (Poisson Arrivals)

Run an unsaturated steady-state Poisson arrival test (`15.0 req/s`, `--max-pending 64`, `100` requests) and an optional high-arrival overload/backpressure test (`60.0 req/s`, `--max-pending 16`):

```bash
# Steady-state open-loop Poisson sweep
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
  --ignore-eos \
  --seed 42 \
  --output experiments/v2/vllm_rtx5060/serve_vllm_open_poisson_r15.json \
  --output-csv experiments/v2/vllm_rtx5060/serve_vllm_open_poisson_r15_requests.csv \
  --telemetry-csv experiments/v2/vllm_rtx5060/serve_vllm_open_poisson_r15_telemetry.csv

# Overload protection probe (verifies bounded pending queue accounting)
llm-bench serve-bench \
  --endpoint http://127.0.0.1:8000 \
  --backend vllm \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --mode open-loop \
  --arrival-rate 60.0 \
  --arrival-pattern poisson \
  --max-pending 16 \
  --num-requests 100 \
  --prompt-tokens 32 \
  --max-new-tokens 32 \
  --ignore-eos \
  --seed 42 \
  --output experiments/v2/vllm_rtx5060/serve_vllm_open_poisson_r60_overload.json \
  --output-csv experiments/v2/vllm_rtx5060/serve_vllm_open_poisson_r60_overload_requests.csv
```

Stop `vllm serve` after serving benchmarks finish so GPU memory is free for offline integration tests:

```bash
kill "${VLLM_PID}"
wait "${VLLM_PID}" 2>/dev/null || true
```

---

## 6. GPU Integration Test Commands

```bash
# 1. Execute the marked vLLM real-hardware backend test without skipping
pytest -v -m vllm tests/test_backends.py

# 2. Execute backend compatibility + full test suite
pytest -v tests/test_backends.py
pytest -v tests/
```

---

## 7. Acceptance Criteria

Validation on RTX 5060 passes **only** when every criterion below is met:

1. **Dependency & Hardware Detection:**
   - `pip check` exits `0` (`No broken requirements found.`).
   - `torch.cuda.get_device_capability(0) == (12, 0)`.
   - `llm-bench backends` reports `vllm`: `installed=Yes`, `hardware_compatible=Yes`, `execution_modes=offline, serving`.
2. **Offline Correctness (`vllm_offline_fp16.json`):**
   - `5` measured runs complete with `0` CUDA kernel or NCCL/FlashInfer errors.
   - `prompt_tokens == 64` and `generated_tokens == 64` across all measured runs.
3. **Serving Workload Compliance (`c = 1, 2, 4, 8` and steady open-loop `r=15.0`):**
   - `success_rate == 1.0` (`100 / 100` HTTP `200 OK`).
   - `is_workload_compliant == True` and `workload_compliance_rate == 1.0` (`total_output_tokens == 3200`).
   - `token_count_source == "usage"` across all requests (or verified exact chunk match).
   - `aggregate_output_token_throughput_tok_s` scales strictly upward from `concurrency=1` to `concurrency=8` (confirming active PagedAttention continuous batching).
4. **Integration Tests:**
   - `pytest -v -m vllm tests/test_backends.py` reports **`1 passed, 0 failed, 0 skipped`** (`test_vllm_real_execution PASSED`).

---

## 8. Importing Artifacts Back Into the Repository

Once execution finishes on the RTX 5060 host, consolidate comparison CSVs and preserve only lightweight structured artifacts (`experiments/v2/vllm_rtx5060/` — never commit `.validation_envs/` or model checkpoints):

```bash
# 1. Generate cross-concurrency comparison CSV and verify comparability flags
llm-bench compare \
  experiments/v2/vllm_rtx5060/serve_vllm_c1.json \
  experiments/v2/vllm_rtx5060/serve_vllm_c2.json \
  experiments/v2/vllm_rtx5060/serve_vllm_c4.json \
  experiments/v2/vllm_rtx5060/serve_vllm_c8.json \
  --output-csv experiments/v2/vllm_rtx5060/vllm_serving_sweep.csv

# 2. Plot telemetry timeline chart for concurrency=8
llm-bench plot experiments/v2/vllm_rtx5060/serve_vllm_c8.json \
  --output experiments/v2/vllm_rtx5060/vllm_c8_telemetry.svg

# 3. Record exact pip freeze snapshot from the validated environment
pip freeze > experiments/v2/vllm_rtx5060/requirements_freeze.txt

# 4. Update docs/V2_VALIDATION.md, docs/HARDWARE_COMPATIBILITY.md, and docs/FINAL_REPORT.md
# with measured numbers and commit cleanly on v2-dev:
git status
git add experiments/v2/vllm_rtx5060/ docs/
git commit -m "chore(validation): add RTX 5060 vLLM 0.34.0 hardware validation results"
```
