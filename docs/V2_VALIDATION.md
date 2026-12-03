# Local LLM Bench v2.0.0 — Verification & Backend Validation Report

**Validation Date:** 2026-12-03  
**Branch:** `v2-dev`  
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (`4096 MiB` VRAM, SM 7.5 Turing, no Tensor Cores)  
**Environment:** Fedora Linux, Python `3.15.2` (`.venv`), PyTorch `2.15.0+cu132`, Transformers `5.24.0`, NVIDIA Driver `615.78.08`

---

## 1. Automated Test Suite Summary

Executed command:
```bash
.venv/bin/pytest -v tests/
```
Observed summary:
- **Total Collected:** `47`
- **Passed:** `45` (includes live GPU tests `@pytest.mark.gpu`: HF `model.generate()` token-ID parity for `batch=1` & `batch=2`, KV-cache `get_seq_length()` verification, and end-to-end GPU `LocalOpenAIServer` SSE serving + telemetry)
- **Failed:** `0`
- **Skipped:** `2` (explicitly guarded hardware tests for missing backends)
  - `tests/test_backends.py::test_llamacpp_real_execution`: `SKIPPED (BLOCKED: llama-cpp-python is not installed in .venv and no local GGUF model is present.)`
  - `tests/test_backends.py::test_vllm_real_execution`: `SKIPPED (BLOCKED: vllm is not installed (Python 3.15 + 4 GiB GTX 1650 Max-Q without Tensor Cores).)`

---

## 2. Capability & Validation Classification

| Capability / Backend | Implemented | Unit-Tested | Protocol-Tested | Hardware-Validated | Status / Blocker |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`transformers` Offline (`run`, `sweep`)** | Yes | Yes | N/A | **Yes** | Validated on GTX 1650 Max-Q (`Qwen/Qwen2.5-0.5B`) |
| **`LocalOpenAIServer` + `serve-bench`** | Yes | Yes | **Yes** (`mock`) | **Yes** (`transformers`) | Validated at `100` req/level (`c=1,2,4`) & open-loop Poisson |
| **`SystemTelemetryMonitor`** | Yes | Yes | N/A | **Yes** | 337 live GPU/CPU/RAM/power/temp samples verified; `--remote` guard tested |
| **Schema v1/v2, Migration, SVG Charts** | Yes | Yes | N/A | **Yes** | `v1 -> v2` migration, mismatch checks, and 11 SVG artifacts verified |
| **`llamacpp` Backend & Adapter** | Yes | Yes (mocked) | Yes (payload) | **No** | Blocked locally: `llama-cpp-python` & `.gguf` weights absent |
| **`vllm` Backend & Adapter** | Yes | Yes (compat) | Yes (payload) | **No** | Blocked locally: Python 3.15.2, 4 GiB VRAM, no Tensor Cores, `vllm` absent |

See [docs/HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md) for exact isolated installation and external validation procedures for `llama.cpp` and `vLLM` (including RTX 5060 Laptop GPU `8 GiB` Blackwell `sm_120`).
