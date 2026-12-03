# Local LLM Bench v2.0.0 — Final Engineering Report

## 1. Executive Summary
`local-llm-bench` v2.0.0 is a reproducible, versioned offline and HTTP serving LLM benchmarking framework **hardware-validated across all three backends**:
- **`TransformersBackend`** (offline + `LocalOpenAIServer` SSE serving) on both Fedora (`GTX 1650 Max-Q`, `4 GiB` Turing `sm_75`) and WSL2 Ubuntu 24.04 (`RTX 5060 Laptop GPU`, `8 GiB` Blackwell `sm_120`).
- **`LlamaCppBackend`** (`llama-cpp-python==0.4.9+cu132`, CPU + CUDA offload + compliant `llama_cpp.server` SSE serving) on Fedora (`GTX 1650 Max-Q`).
- **`VLLMBackend` & `VLLMServingAdapter`** (`vllm==0.34.0`, `torch==2.14.0+cu130`, FlashAttention-2, CUDA graphs + continuous batching) on WSL2 Ubuntu 24.04 (`RTX 5060 Laptop GPU`, Blackwell `sm_120`).

## 2. Verification Summary
- **RTX 5060 `.validation_envs/vllm` (`Python 3.12.16`, `vllm==0.34.0`, `torch==2.14.0+cu130`, `transformers==5.22.2`):** **`51 passed, 1 skipped, 0 failed`** (`pytest -v tests/`). All live GPU tests executed and passed (`test_vllm_real_execution`, `test_gpu_manual_decode_matches_hf_generate_token_ids`, `test_gpu_end_to_end_serving_server_and_telemetry`). The single skip (`test_llamacpp_real_execution`) is environment-specific (`llama_cpp` not installed in the vLLM venv).
- **Fedora Primary `.venv` (`Python 3.15.2`, `torch==2.15.0+cu132`, `transformers==5.24.0`):** `48 passed, 2 skipped, 0 failed`.
- **Fedora Isolated `llama.cpp` env (`.validation_envs/llamacpp`, `Python 3.12.15`, `llama-cpp-python==0.4.9+cu132`):** `8 passed, 1 skipped, 0 failed` (`test_llamacpp_real_execution PASSED` on real CPU & CUDA).
- **Same-GPU RTX 5060 Matched FP16 Comparison (`Qwen/Qwen2.5-0.5B-Instruct`, rev `7ae557604adf`, FP16):**
  - Offline (`64/64`, `n=5`): `vLLM` `71.78 tok/s` E2E (`0.893 s`; offline TTFT/decode split unavailable and left `None`) vs. `Transformers` `56.17 tok/s` E2E / `56.26 tok/s` decode (`1.140 s`, `19.61 ms` TTFT).
  - Closed-loop serving (`32/32`, `n=100`, `100%` compliant): `vLLM` (`vllm serve`) scales from `171.86 tok/s` (`c=1`) to **`1,654.72 tok/s`** (`c=8`, P50 `0.146 s`, TTFT `25.20 ms`), delivering **43.87×** higher aggregate output throughput relative to the serialized `LocalOpenAIServer` (`Transformers`) baseline (`37.72 tok/s` at `c=8`, P50 `6.609 s`, TTFT `5,679.41 ms`).
  - Open-loop Poisson (`vLLM`, `32/32`, `n=100`, `seed=42`): `0` drops with `--max-pending 64` at `15 req/s` (`483.64 tok/s`) and `40 req/s` (`1,247.38 tok/s`); with `--max-pending 16`, `60 req/s` completed `94/100` (`6` drops, `1,713.58 tok/s`) and `150 req/s` peaked at **`71.28 req/s` (`2,281.11 tok/s`)** (`56` completed, `44` `dropped_overload`, P99 `0.191 s`).
- **Compliant `llama_cpp.server` Serving (Fedora GTX 1650, `--interrupt_requests false`, `q4_k_m.gguf`, `32/32`, `n=20`):** `c=1` `20/20` compliant (`3.44 req/s`, `110.04 tok/s`, P50 `0.237 s`) and `c=2` `20/20` compliant (`4.15 req/s`, `132.79 tok/s`, P50 `0.475 s`).
- **Clean Wheel Base Install (`.validation_envs/clean_pkg`, `Python 3.12.16`):** Built `local_llm_bench-2.0.0-py3-none-any.whl` (`55,746` bytes), installed base dependencies only, passed `pip check`, and passed CLI smoke tests (`--help`, `system`, `backends`, `compare`).
- **Preserved Experiments:** `experiments/v1/` (10-cell sweep, 3 SVGs), `experiments/v2/` (Fedora GTX 1650 offline/serving/cross-model/llama.cpp suites, 10 SVGs), and `experiments/v2/vllm_rtx5060/` (RTX 5060 vLLM + Transformers matched comparison, 8 SVGs, CSVs, manifest, freeze, reproduction script).

## 3. Release Status
All v2.0.0 validation criteria are satisfied with **0 unresolved critical correctness defects** — **V2.0 RELEASE READY**.
