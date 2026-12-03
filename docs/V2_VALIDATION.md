# Local LLM Bench v2.0.0 — Verification & Backend Validation Report

**Validation Date:** 2026-12-03  
**Branch:** `v2-dev`  
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (`4096 MiB` VRAM, SM 7.5 Turing, no Tensor Cores)

---

## 1. Automated Test Suite Results

### 1.1. Primary Environment (`.venv`, Python `3.15.2`, PyTorch `2.15.0+cu132`, Transformers `5.24.0`)
- `pytest -v tests/`: **45 passed, 2 skipped, 0 failed** (in `46.24s`).
  - Live GPU tests executed and passing: `test_gpu_manual_decode_matches_hf_generate_token_ids` (`batch=1` & `batch=2` HF parity + `cache.get_seq_length()`), `test_gpu_end_to_end_serving_server_and_telemetry`.
  - Skipped in `.venv`: `test_llamacpp_real_execution` and `test_vllm_real_execution`.

### 1.2. Isolated `llama.cpp` Environment (`.validation_envs/llamacpp`, Python `3.12.15`, `llama-cpp-python==0.4.9+cu132`)
- `pytest -v tests/test_backends.py`: **8 passed, 1 skipped, 0 failed** (in `2.47s`).
  - `test_llamacpp_real_execution` **PASSED** on real CPU (`n_gpu_layers=0`) and real CUDA offload (`n_gpu_layers=-1`, `llama_supports_gpu_offload() == True`, NVML peak VRAM verified).
  - Skipped in `.validation_envs/llamacpp`: `test_vllm_real_execution` (blocked locally).

### 1.3. Clean Base-Dependency Wheel Environment (`.validation_envs/clean_pkg`, Python `3.12.15`)
- Built `local_llm_bench-2.0.0-py3-none-any.whl` (`53,722` bytes) and installed with PyPI base dependencies (`typer`, `rich`, `nvidia-ml-py`, `pydantic`, `PyYAML`, `httpx2`, `h11`, `numpy`) without `[ml]`, `llamacpp`, or `vllm`.
- `pip check` exited `0` (`No broken requirements found.`), and `llm-bench --help`, `system`, and `backends` all ran cleanly.

---

## 2. Empirical `llama.cpp` Execution Results (`Qwen2.5-0.5B-Instruct` GGUF, `64 in / 64 out`)

| Configuration | Device | Model Load (s) | TTFT (ms) | Decode Thr (tok/s) | TPOT (ms) | E2E Latency (s) | NVML Peak (GiB) |
| :--- | :--- |---:|---:|---:|---:|---:|---:|
| `q4_k_m.gguf` (`n=3`, `32 out`) | CPU | 0.504 | 30.89 | 34.48 | 29.01 | 0.930 ± 0.020 | N/A |
| `q4_k_m.gguf` (`n=5`, `64 out`) | CUDA (`n_gpu_layers=-1`) | 0.557 | 6.16 | **171.91** | 5.82 | 0.373 ± 0.002 | 1.11 |
| `fp16.gguf` (`n=5`, `64 out`) | CUDA (`n_gpu_layers=-1`) | 10.398 | 13.90 | **69.91** | 14.31 | 0.915 ± 0.002 | 1.68 |

- **HTTP Server Validation (`llama_cpp.server` on `127.0.0.1:8089`, `q4_k_m.gguf`, `32 in / 32 out`, `n=20`):**
  - `c=1`: `20/20` ok (`640` output tokens), `3.61 req/s`, `115.62 tok/s`, Client TTFT `38.44 ms`, ICL `7.62 ms`, E2E P50 `0.241 s` / P95 `0.306 s`.
  - `c=2`: `20/20` ok (`51` total output tokens — `llama_cpp.server` did not honor `ignore_eos=True` under concurrent requests and hit early 1–2 token stops / prefix-cache resets in `llama_server.log`).

---

## 3. Cross-Model Comparison (Transformers FP16, `64 in / 64 out`, `n=5`, GTX 1650 Max-Q)

| Model (Architecture) | Resolved HF Revision (`refs/main`) | TTFT (ms) | Decode Thr (tok/s) | TPOT (ms) | E2E Latency (s) | Peak Alloc / NVML (GiB) |
| :--- | :--- |---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-360M` (Llama) | `f8027fd0eaee` | 163.59 | 37.15 ± 1.16 | 26.94 | 1.861 ± 0.053 | 0.70 / 1.17 |
| `EleutherAI/pythia-410m` (GPT-NeoX) | `9879c9b5f8be` | 157.75 | **73.81 ± 2.28** | 13.56 | 1.012 ± 0.028 | 0.77 / 1.27 |
| `Qwen/Qwen2.5-0.5B` (Qwen2) | `060db6499f32` | 202.23 | 47.40 ± 0.74 | 21.10 | 1.532 ± 0.020 | 0.95 / 1.44 |

---

## 4. Transformers vs. `llama.cpp` Comparison (`Qwen2.5-0.5B-Instruct`, `rev 7ae557604adf`)

- **Matched-Precision Engine Comparison (`FP16`, `64 in / 64 out`, `n=5`):**
  - `TransformersBackend` (`FP16`): Decode `47.07 tok/s`, TTFT `202.09 ms`, E2E `1.541 ± 0.010 s`, NVML Peak `1.44 GiB`.
  - `LlamaCppBackend` (`fp16.gguf` CUDA): Decode **`69.91 tok/s`**, TTFT `13.90 ms`, E2E `0.915 ± 0.002 s`, NVML Peak `1.68 GiB`.
- **Configuration Comparison (`FP16` vs `Q4_K_M` 4-bit quantized):**
  - `LlamaCppBackend` (`q4_k_m.gguf` CUDA): Decode **`171.91 tok/s`**, TTFT `6.16 ms`, E2E `0.373 ± 0.002 s`, NVML Peak `1.11 GiB`.
- **Serving Comparison (`32 in / 32 out`, `n=20`, `FP16` `LocalOpenAIServer` vs `Q4_K_M` `llama_cpp.server`):**
  - `Transformers` `c=1`: `20/20` (`640` tok), `1.16 req/s`, `37.11 tok/s`, TTFT `203.47 ms`, P50 `0.857 s`.
  - `Transformers` `c=2`: `20/20` (`640` tok), `1.12 req/s`, `36.00 tok/s`, TTFT `1043.02 ms`, P50 `1.754 s`.
  - `llama_cpp.server` `Q4_K_M` `c=1`: `20/20` (`640` tok), `3.61 req/s`, `115.62 tok/s`, TTFT `38.44 ms`, P50 `0.241 s`.
  - `llama_cpp.server` `Q4_K_M` `c=2`: `20/20` (`51` tok only; early stops under `llama_cpp.server` concurrency).
