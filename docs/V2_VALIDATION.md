# Local LLM Bench v2.0.0 — Verification & Backend Validation Report

**Validation Date:** 2026-12-03  
**Branch:** `v2-dev`  
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (`4096 MiB` VRAM, SM 7.5 Turing, no Tensor Cores)

---

## 1. Automated Test Suite Results

### 1.1. Primary Environment (`.venv`, Python `3.15.2`, PyTorch `2.15.0+cu132`, Transformers `5.24.0`)
- `pytest -v tests/`: **48 passed, 2 skipped, 0 failed** (including SSE `finish_reason` and serving workload-compliance regression tests).
  - Live GPU tests executed and passing: `test_gpu_manual_decode_matches_hf_generate_token_ids` (`batch=1` & `batch=2` HF parity + `cache.get_seq_length()`), `test_gpu_end_to_end_serving_server_and_telemetry`.
  - Skipped in `.venv`: `test_llamacpp_real_execution` (`llama_cpp` not installed in `.venv`) and `test_vllm_real_execution` (`vllm` blocked locally).

### 1.2. Isolated `llama.cpp` Environment (`.validation_envs/llamacpp`, Python `3.12.15`, `llama-cpp-python==0.4.9+cu132`)
- `pytest -v tests/test_backends.py`: **8 passed, 1 skipped, 0 failed**.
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

### 2.1. `llama_cpp.server` Concurrency Root Cause & Compliance Resolution
- **Root Cause of Earlier Truncation (`51 / 640` tokens):** `llama_cpp/server/settings.py:253` sets `interrupt_requests: bool = True` by default, and `llama_cpp/server/app.py:212-214` cancels active SSE streams upon `llama_outer_lock.locked()` with `data: [DONE]`, `finish_reason=None`, and HTTP `200 OK` after emitting only `1` chunk (`eval time = 8.80 ms / 1 runs` in server logs). Furthermore, `CreateCompletionRequest` in `llama_cpp/server/types.py` omits `ignore_eos`, and `llama_inner_lock` serializes execution across requests rather than continuous batching.
- **Compliance Enforcement:** Added `workload_compliant` / `compliance_violation` / `finish_reason` tracking to `local-llm-bench` so HTTP `200 OK` runs that violate fixed-length output targets are flagged `[NON-COMPLIANT]` and excluded from controlled comparisons. The earlier interrupted `c=2` artifact (`44.38 req/s`) was invalid and replaced.
- **Repeated Compliant HTTP Serving (`llama_cpp.server --interrupt_requests false` on `127.0.0.1:8089`, `q4_k_m.gguf`, `32 in / 32 out`, `n=20`):**
  - `c=1`: `20/20` HTTP ok, **`20/20` workload-compliant (`640` output tokens, all `finish_reason="length"`)**, `3.44 req/s`, `110.04 tok/s`, Client TTFT `46.71 ms`, ICL `7.74 ms`, E2E P50 `0.237 s` / P95 `0.303 s` / P99 `1.055 s`.
  - `c=2`: `20/20` HTTP ok, **`20/20` workload-compliant (`640` output tokens, all `finish_reason="length"`)**, `4.15 req/s`, `132.79 tok/s`, Client TTFT `236.56 ms`, ICL `7.36 ms`, E2E P50 `0.475 s` / P95 `0.488 s` / P99 `0.489 s` (serialized execution under `llama_inner_lock` doubles P50 latency and raises TTFT from `46.71 ms` to `236.56 ms`; native `llama-server` or `vLLM` is still required for true continuous batching).

---

## 3. Cross-Model Comparison (Transformers FP16, `64 in / 64 out`, `n=5`, GTX 1650 Max-Q)

| Model (Architecture) | Resolved HF Revision (`refs/main`) | TTFT (ms) | Decode Thr (tok/s) | TPOT (ms) | E2E Latency (s) | Peak Alloc / NVML (GiB) |
| :--- | :--- |---:|---:|---:|---:|---:|
| `HuggingFaceTB/SmolLM2-360M` (Llama) | `f8027fd0eaee` | 163.59 | 37.15 ± 1.16 | 26.94 | 1.861 ± 0.053 | 0.70 / 1.17 |
| `EleutherAI/pythia-410m` (GPT-NeoX) | `9879c9b5f8be` | 157.75 | **73.81 ± 2.28** | 13.56 | 1.012 ± 0.028 | 0.77 / 1.27 |
| `Qwen/Qwen2.5-0.5B` (Qwen2) | `060db6499f32` | 202.23 | 47.40 ± 0.74 | 21.10 | 1.532 ± 0.020 | 0.95 / 1.44 |

---

## 4. Transformers vs. `llama.cpp` Methodology Verification & Comparison

- **Model Provenance & Exact Configurations:**
  - `TransformersBackend`: `Qwen/Qwen2.5-0.5B-Instruct` (`refs/main` `7ae557604adf67be50417f59c2c2f167def9a775`, `float16`).
  - `LlamaCppBackend`: local GGUFs `qwen2.5-0.5b-instruct-fp16.gguf` (`1,266,425,696` B, SHA256 `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`) and `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`491,400,032` B, SHA256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`).
  - Note: for GGUF checkpoints, `llm-bench run` records CLI default `workload.precision="float16"` alongside the weight filename quantization (`Q4_K_M` vs `FP16`); comparisons involving `Q4_K_M` remain labeled as **configuration comparisons**, not engine-only comparisons.
- **Token Accounting & Synthetic Prompt Verification:**
  - Offline runs verified `prompt_tokens == 64` and `generated_tokens == 64` across every run (`cold`, `warmup`, and `5` measured runs).
  - **Token-0 divergence:** Hugging Face `Qwen2.5-0.5B-Instruct` sets `bos_token_id=None`, so `TransformersBackend._prepare_inputs` creates `[100]*64`. GGUF `llm.token_bos()` returns `151643` (`<|endoftext|>`), so `LlamaCppBackend` constructs `[151643] + [100]*63`.
  - **Serving prompts:** `" ".join(["bench"] * 32)` tokenizes identically to **32 tokens** in both tokenizers (`AutoTokenizer` and `llama_cpp.Llama.tokenize(..., add_bos=False)`).
- **Offline Timing Boundary Asymmetry:**
  - `TransformersBackend` prepares input IDs before `start`, calls `torch.cuda.synchronize()` around prefill and decode, and performs GPU-to-CPU `.tolist()` transfer and `tokenizer.decode()` outside the timed window.
  - `LlamaCppBackend` passes pre-tokenized `list[int]` for fixed-length prompts and relies on synchronous `llama_decode()`, **but** iterates `create_completion(..., stream=True)`, so its measured `[start, first_token_time]` (TTFT) and `[first_token_time, end]` windows include C-to-Python per-token detokenization, UTF-8 decoding, and Python dict wrapper overhead.

| Workload | Backend / Config | Mode | Compliance | Decode / Output Thr (tok/s) | TTFT (ms) | E2E / P50 (s) | NVML Peak (GiB) |
| :--- | :--- | :---: | :---: |---:|---:|---:|---:|
| Offline `64/64`, `n=5` | `Transformers` (`FP16`) | offline | 5/5 (64 tok) | `47.07` | `202.09` | `1.541` mean | `1.44` |
| Offline `64/64`, `n=5` | `llama.cpp` (`fp16.gguf`) | offline | 5/5 (64 tok) | `69.91` | `13.90` | `0.915` mean | `1.68` |
| Offline `64/64`, `n=5` (config cmp) | `llama.cpp` (`q4_k_m.gguf`) | offline | 5/5 (64 tok) | `171.91` | `6.16` | `0.373` mean | `1.11` |
| Serving `32/32`, `n=20`, `c=1` | `Transformers` (`FP16` `LocalOpenAIServer`) | serving | `20/20` | `37.11` (`1.16 req/s`) | `203.47` | `0.857` P50 | — |
| Serving `32/32`, `n=20`, `c=2` | `Transformers` (`FP16` `LocalOpenAIServer`) | serving | `20/20` | `36.00` (`1.12 req/s`) | `1043.02` | `1.754` P50 | — |
| Serving `32/32`, `n=20`, `c=1` | `llama_cpp.server` (`q4_k_m.gguf`) | serving | `20/20` | `110.04` (`3.44 req/s`) | `46.71` | `0.237` P50 | — |
| Serving `32/32`, `n=20`, `c=2` | `llama_cpp.server` (`q4_k_m.gguf`) | serving | `20/20` | `132.79` (`4.15 req/s`) | `236.56` | `0.475` P50 | — |

---

## 5. RTX 5060 Blackwell (`sm_120`) `vLLM` & Same-GPU Cross-Backend Validation (Completed)

Executed in WSL2 Ubuntu `24.04.5 LTS` on **NVIDIA GeForce RTX 5060 Laptop GPU** (`8151 MiB` VRAM, Blackwell `sm_120`, Driver `591.91`, CUDA `13.1` compat) in `.validation_envs/vllm` (`Python 3.12.16`, `vllm==0.34.0`, `torch==2.14.0+cu130`, `flashinfer-python==0.7.3`, `nvidia-cutlass-dsl==4.8.0`, `transformers==5.22.2`, `FLASH_ATTN` FlashAttention v2 backend):

- **Full Test Suite (`pytest -v tests/`):** **`51 passed, 1 skipped, 0 failed`** (`test_vllm_real_execution PASSED`, `test_gpu_manual_decode_matches_hf_generate_token_ids PASSED`, `test_gpu_end_to_end_serving_server_and_telemetry PASSED`; only `test_llamacpp_real_execution` skipped because `llama_cpp` is not installed in `.validation_envs/vllm`).
- **Clean Wheel Check (`.validation_envs/clean_pkg`, Python `3.12.16`):** `local_llm_bench-2.0.0-py3-none-any.whl` (`55,746` bytes) + 22 base packages passed `pip check` and CLI smoke tests (`--help`, `system`, `backends`, `compare`).
- **Matched Same-GPU Comparison (`Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf67be50417f59c2c2f167def9a775`, FP16, `ignore_eos=True`):**

| Workload | Backend / Config | Mode | Compliance | Output / E2E Thr (tok/s) | TTFT Mean (ms) | E2E P50 / P95 / P99 (s) | GPU Util Mean (%) |
| :--- | :--- | :---: | :---: |---:|---:|---:|---:|
| Offline `64/64`, `n=5` | `Transformers` (`FP16`) | offline | `5/5` (`64` tok) | `56.26` dec / `56.17` e2e | `19.61` | `1.140` mean | — |
| Offline `64/64`, `n=5` | `vLLM 0.34.0` (`FP16`, eager) | offline | `5/5` (`64` tok) | `71.78` e2e | N/A | `0.893` mean | — |
| Serving `32/32`, `n=100`, `c=1` | `Transformers` (`LocalOpenAIServer`) | serving | `100/100` | `47.95` (`1.50 req/s`) | `26.36` | `0.661 / 0.740 / 0.788` | `26.8%` |
| Serving `32/32`, `n=100`, `c=8` | `Transformers` (`LocalOpenAIServer`) | serving | `100/100` | `37.72` (`1.18 req/s`) | `5679.41` | `6.609 / 8.451 / 9.518` | `23.7%` |
| Serving `32/32`, `n=100`, `c=1` | `vLLM 0.34.0` (`vllm serve`) | serving | `100/100` | `171.86` (`5.37 req/s`) | `14.06` | `0.131 / 0.144 / 2.091` | `75.2%` |
| Serving `32/32`, `n=100`, `c=2` | `vLLM 0.34.0` (`vllm serve`) | serving | `100/100` | `329.93` (`10.31 req/s`) | `23.29` | `0.138 / 0.591 / 0.676` | `91.5%` |
| Serving `32/32`, `n=100`, `c=4` | `vLLM 0.34.0` (`vllm serve`) | serving | `100/100` | `901.94` (`28.19 req/s`) | `21.94` | `0.137 / 0.143 / 0.224` | `83.8%` |
| Serving `32/32`, `n=100`, `c=8` | `vLLM 0.34.0` (`vllm serve`) | serving | `100/100` | **`1654.72`** (`51.71 req/s`) | `25.20` | `0.146 / 0.166 / 0.166` | `79.7%` |
| Open-Loop `r=15`, `max_p=64` | `vLLM 0.34.0` (`poisson`) | serving | `100/100` (`0` drop) | `483.64` (`15.11 req/s`) | `804.07` | `0.360 / 2.887 / 3.012` | `48.8%` |
| Open-Loop `r=40`, `max_p=64` | `vLLM 0.34.0` (`poisson`) | serving | `100/100` (`0` drop) | `1247.38` (`38.98 req/s`) | `32.10` | `0.166 / 0.331 / 0.377` | `83.1%` |
| Open-Loop `r=60`, `max_p=16` | `vLLM 0.34.0` (`poisson`) | serving | `94/94` (`6` drop) | `1713.58` (`53.55 req/s`) | `21.17` | `0.166 / 0.187 / 0.193` | `73.9%` |
| Open-Loop `r=150`, `max_p=16` | `vLLM 0.34.0` (`poisson`) | serving | `56/56` (`44` drop) | **`2281.11`** (`71.28 req/s`) | `24.39` | `0.171 / 0.188 / 0.191` | `65.1%` |

Complete artifacts, telemetry CSVs, SVG charts, and analysis live under [experiments/v2/vllm_rtx5060/ANALYSIS.md](../experiments/v2/vllm_rtx5060/ANALYSIS.md) and [docs/VLLM_RTX5060_VALIDATION.md](VLLM_RTX5060_VALIDATION.md).
