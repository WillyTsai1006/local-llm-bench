# Local LLM Bench v2.0.0 — Verification & Backend Validation Report

**Validation Date:** 2026-12-03  
**Branch:** `v2-dev`  
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM, SM 7.5 Turing, no Tensor Cores)  
**Environment:** Fedora Linux, Python 3.15.2 (`.venv`), PyTorch 2.15.0+cu132, Transformers 5.24.0, NVIDIA Driver 615.78.08

---

## 1. Automated Test Suite Summary

Executed command:
```bash
.venv/bin/pytest -v tests/
```
Observed summary:
- **Total Collected:** 43
- **Passed:** 41 (includes live GPU tests `@pytest.mark.gpu`: Transformers HF `model.generate()` token-ID parity + end-to-end GPU `LocalOpenAIServer` SSE serving + telemetry)
- **Failed:** 0
- **Skipped:** 2 (explicitly guarded hardware tests for missing backends)
  - `tests/test_backends.py::test_llamacpp_real_execution`: `SKIPPED (BLOCKED: llama-cpp-python is not installed in .venv and no local GGUF model is present.)`
  - `tests/test_backends.py::test_vllm_real_execution`: `SKIPPED (BLOCKED: vllm is not installed (Python 3.15 + 4 GiB GTX 1650 Max-Q without Tensor Cores).)`

---

## 2. Backend Validation Matrix

| Backend | Implementation Status | Local Real-Hardware Validation | Exact Blocker / Notes |
| :--- | :--- | :--- | :--- |
| **`transformers`** | Complete (`TransformersBackend`, `OpenAIServingAdapter`) | **Verified on GTX 1650 Max-Q** | Offline parity with `model.generate()` verified; live GPU streaming HTTP serving verified (`100/100` requests at `c=1,2,4`). |
| **`llamacpp`** | Complete (`LlamaCppBackend`, `LlamaCppServingAdapter`) | **Blocked locally (mocked unit tests pass)** | `llama-cpp-python`, `llama-server`, and local `.gguf` model weights are not installed in `.venv` or on host; preserved `.venv` without unapproved downloads/builds. |
| **`vllm`** | Complete (`VLLMBackend`, `VLLMServingAdapter`) | **Blocked locally (compatibility checks & adapter tests pass)** | Host runs Python `3.15.2` (upstream vLLM wheels target Python 3.9–3.12), GTX 1650 Max-Q has only `4.00 GiB` VRAM and TU117 lacks Tensor Cores, and `vllm` is not installed. |

---

## 3. External / Compatible Hardware Validation Commands

### Validating `llamacpp` in an isolated environment (with a local `.gguf` file)
```bash
python3.12 -m venv /tmp/venv-llamacpp
CMAKE_ARGS="-DGGML_CUDA=on" /tmp/venv-llamacpp/bin/pip install llama-cpp-python
/tmp/venv-llamacpp/bin/pip install --no-deps -e .
/tmp/venv-llamacpp/bin/llm-bench backends
/tmp/venv-llamacpp/bin/llm-bench run --backend llamacpp --model /path/to/qwen2.5-0.5b-q4_k_m.gguf --runs 5
```

### Validating `vllm` on a compatible GPU host (Python 3.11/3.12, SM >= 8.0 or >= 8 GiB VRAM)
```bash
python3.12 -m venv /tmp/venv-vllm
/tmp/venv-vllm/bin/pip install vllm
/tmp/venv-vllm/bin/pip install --no-deps -e .
# Offline:
/tmp/venv-vllm/bin/llm-bench run --backend vllm --model Qwen/Qwen2.5-0.5B --runs 5
# Serving (remote or local vllm serve):
vllm serve Qwen/Qwen2.5-0.5B --port 8000
llm-bench serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model Qwen/Qwen2.5-0.5B --mode closed-loop --concurrency 8 --num-requests 100 --remote --output results/vllm_c8.json
```

---

## 4. Serving, Workload, Telemetry & Schema Verification

- **HTTP Streaming & Non-Streaming:** Verified against `LocalOpenAIServer(mode="mock")` and `LocalOpenAIServer(mode="transformers")` over `httpx2.AsyncClient` + `SSEParser`.
- **Error & Overload Handling:** Verified HTTP 429 (`http_429`), HTTP 500 (`http_5xx`), timeouts (`timeout`), bounded-queue overload (`dropped_overload`), and `asyncio.CancelledError` teardown without leaked tasks.
- **Telemetry Safety:** Verified `SystemTelemetryMonitor` captures NVML VRAM, GPU util %, power (W), temp (°C), SM/mem clocks, `/proc` CPU %, host RAM, and process RSS; cleanly falls back per sensor if unsupported; disables local GPU telemetry when `--remote` is set (`telemetry_scope="disabled_remote_server"`).
- **Schema Migration:** Verified `load_result_any` and `migrate_v1_to_v2` upgrade v1.0.0 JSON artifacts to v2.0.0 and `check_comparability` emits warnings when comparing incompatible modes, precisions, or token lengths.
