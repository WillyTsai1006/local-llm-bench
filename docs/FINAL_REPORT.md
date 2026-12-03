# Local LLM Bench v2.0.0 — Final Engineering Report

## 1. Executive Summary
`local-llm-bench` delivers a reproducible, versioned offline and HTTP serving LLM benchmarking framework verified on Fedora Linux (`GTX 1650 Max-Q`, `4 GiB` VRAM). Both `TransformersBackend` and `LlamaCppBackend` (CPU + CUDA offload + `llama_cpp.server` HTTP SSE serving) have been validated on real hardware; `VLLMBackend` is implemented, compatibility-gated, and adapter-tested, with a complete version-pinned external validation procedure for RTX 5060 (`8 GiB` Blackwell `sm_120`).

## 2. Verification Summary
- **Primary `.venv` (`3.15.2`):** `48 passed, 2 skipped, 0 failed` (`pytest -v tests/`).
- **Isolated `llama.cpp` env (`.validation_envs/llamacpp`, `3.12.15`, `llama-cpp-python==0.4.9+cu132`):** `8 passed, 1 skipped, 0 failed` (`pytest -v tests/test_backends.py`, with `test_llamacpp_real_execution PASSED` on real CPU & CUDA).
- **Compliant `llama_cpp.server` Serving (`--interrupt_requests false`, `q4_k_m.gguf`, `32 in / 32 out`, `n=20`):** `c=1` `20/20` compliant (`3.44 req/s`, `110.04 tok/s`, P50 `0.237 s`) and `c=2` `20/20` compliant (`4.15 req/s`, `132.79 tok/s`, P50 `0.475 s`, serialized via `llama_inner_lock`).
- **Clean Wheel Base Install (`.validation_envs/clean_pkg`, `3.12.15`):** `local_llm_bench-2.0.0-py3-none-any.whl` installed with PyPI base dependencies (without `[ml]`), passed `pip check`, and executed CLI smoke tests.
- **Preserved Experiments:** `experiments/v1/` (10-cell 5-run sweep, interleaved telemetry, 3 SVGs) and `experiments/v2/` (output sweep, FP16/BF16, static batching `1,2,4`, 100-req serving sweep, open-loop Poisson drops, 3-model cross-architecture comparison, `Transformers` vs `llama.cpp` offline + serving comparison, 10 SVGs).

## 3. Remaining Blocker
- **`vLLM` real-hardware execution:** Blocked locally by `4.00 GiB` VRAM, TU117 lacking Tensor Cores, and `.venv` Python `3.15.2`. See [docs/VLLM_RTX5060_VALIDATION.md](VLLM_RTX5060_VALIDATION.md) for the exact version-pinned (`vllm==0.34.0`, `torch==2.14.0+cu130`) RTX 5060 WSL2/Linux validation procedure.
