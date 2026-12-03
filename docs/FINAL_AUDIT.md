# Final Correctness Audit & Empirical Kernel Investigation (`v2-dev`)

**Audit Date:** 2026-12-03  
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (`4096 MiB` VRAM, TU117 `sm_75`, no physical Tensor Cores, `35 W` Max-Q TDP)  
**Software:** Fedora Linux, Python `3.15.2` (`.venv`) / `3.12.15` (isolated validation envs), PyTorch `2.15.0+cu132`, Transformers `5.24.0`, Driver `615.78.08`–`620.73.04`

---

## 1. Independent Correctness Audit & Bug Fixes

| Component / Invariant | Verification Method & Findings | Status |
| :--- | :--- | :--- |
| **Manual Greedy Decoding Parity** | Live GPU parity test (`Qwen/Qwen2.5-0.5B`, `float16`) comparing generated token-ID lists against Hugging Face `model.generate(do_sample=False, use_cache=True)` for `ignore_eos=True`, `ignore_eos=False`, and `batch_size=2`. | **Verified (Exact token-ID equality)** |
| **KV-Cache Correctness** | Verified `outputs.cache.get_seq_length()` advances from `prompt_len` to `prompt_len + 1`. | **Verified** |
| **Base-Package Optional Import Isolation** | Clean wheel installation without `[ml]` initially crashed on top-level `import torch` / `torch.Tensor` annotations across `gpu.py`, `transformers.py`, `llamacpp.py`, `vllm.py`, and `local_server.py`. Guarded with `from __future__ import annotations` and `try...except ImportError` fallbacks. | **Fixed & Verified** |
| **`llama.cpp` 0.4.x Plugin & Token Count Fixes** | Real execution against `llama-cpp-python==0.4.9+cu132` uncovered two defects in `src/llm_bench/backends/llamacpp.py`: (1) plugin-based GGML loads `libggml-cuda.so` lazily on `Llama()` init so pre-load `llama_supports_gpu_offload()` returned `False`; (2) `create_completion(stream=True)` emits a trailing empty-text `finish_reason="length"` chunk that caused `+1` generated token overcount (`9` instead of `8`). Fixed `capabilities()`, `load_model()`, direct `List[int]` `fixed_prompt_tokens`, and chunk filtering. | **Fixed & Verified on Hardware** |
| **Serving Fixed-Length Compliance & `llama_cpp.server` Interruption** | Earlier `c=2` `llama_cpp.server` experiment returned `51/640` tokens at `44.38 req/s` (`HTTP 200 OK`) because upstream `interrupt_requests=True` (default in `llama_cpp/server/settings.py:253`, checked in `app.py:212-214`) cancels active SSE streams after 1 chunk (`finish_reason=None`, `usage=None`), and `CreateCompletionRequest` omits `ignore_eos`. Added `finish_reason` SSE parsing, `workload_compliant` / `compliance_violation` tracking across client/metrics/CSV/CLI/comparator, regression tests, and repeated compliant `c=1,2` experiments with `--interrupt_requests false`. | **Fixed & Verified on Hardware** |
| **Cross-Backend Offline Timing & Token-0 Check** | Verified `TransformersBackend` vs `LlamaCppBackend` provenance and boundaries: `Qwen2.5-0.5B-Instruct` HF sets `bos_token_id=None` (`[100]*64`) while GGUF `llm.token_bos()` is `151643` (`[151643]+[100]*63`), serving `"bench "*32` is `32` tokens in both, and `LlamaCppBackend.generate()` timed windows include C-to-Python streaming detokenization wrapper overhead unlike `TransformersBackend`. | **Verified & Documented** |
| **vLLM 0.34.0 Blackwell (`sm_120`) Integration Fixes** | Real execution on RTX 5060 (WSL2 Ubuntu 24.04) uncovered 4 defects: (1) `VLLMBackend.generate()` ignored `fixed_prompt_tokens` — fixed via `TokensPrompt(prompt_token_ids=...)` matching `TransformersBackend`; (2) `VLLMBackend.load_model()` left `resolved_model_revision=None` and didn't clamp `gpu_memory_utilization` against Windows DWM free VRAM — fixed; (3) `VLLMBackend.shutdown()` didn't call `engine_core.shutdown()` — fixed so EngineCore exits cleanly and releases 100% VRAM; (4) `test_vllm_real_execution` was a stub — implemented real fixed-length + natural-EOS GPU test (`PASSED`). Also fixed `cli.py` `tokenizer_revision=model_revision` and `test_v1_correctness.py` `past_key_values` compatibility on `transformers==5.22.2`. | **Fixed & Verified on Hardware** |
| **GGUF Weight vs. Compute Precision & Comparator Guards** | Added `weight_precision` and `compute_precision` to `ExperimentMetadata`/`benchmark.py` so GGUF `Q4_K_M` is never mislabeled as `float16`, extended `infer_gguf_quantization` to match `FP16`/`FP32`, and added mixed-weight-precision and mixed-GPU comparability warnings in `comparator.py` with regression tests. | **Fixed & Verified** |
| **Serving, SSE, Telemetry & Schemas** | Populated `tests/test_result.py`; added `batch_size=2` HF parity, KV-cache length, single-token SSE `tpot_ms is None`, constant open-loop determinism, and SSE/compliance regression tests. | **Verified** |

---

## 2. Abnormal Experimental Observation Investigation (`torch.profiler` + `pynvml`)

Profiled directly on `Qwen/Qwen2.5-0.5B` (`attn_implementation="sdpa"`, GTX 1650 Max-Q TU117 `sm_75`):

| Dtype | Batch (`bs`) | Seq Len | Prefill (ms) | 1-Step Decode (ms) | Top Dispatched CUDA GEMM/GEMV Kernel(s) | Total CUDA Time (Profiled Step) | GPU Clock / Power / Temp |
| :--- |---:|---:|---:|---:|:---|---:|:---|
| `float16` | 1 | 32 | 204.42 | 19.71 (warmed) | — | — | `1740 MHz` / `22.5 W` / `68 °C` |
| `float16` | 1 | 64 | 202.15 | 19.71 | `gemv2T_kernel_val<..., __half>` (`6.78 ms`, 97 calls) + `fmha_cutlassF_f16_aligned_64x64_rf_sm75` (`1.31 ms`, 24 calls) | `10.13 ms` (decode) | `1740 MHz` / `27.8 W` / `68 °C` |
| `float16` | 1 | 128 | 401.98 | 19.54 | — | — | `1740 MHz` / `27.2 W` / `69 °C` |
| `float16` | 2 | 64 | 400.67 | 202.96 | `volta_fp16_s884gemm_fp16_64x64_ldg8_f2f_tn` (`139.89 ms`, 49 calls) + `volta_s884gemm_fp16_64x64_ldg8_tn` (`56.93 ms`, 120 calls) | `200.87 ms` (decode) | `1740 MHz` / `26.6 W` / `69 °C` |
| `float16` | 4 | 64 | 799.48 | 204.36 | Same `64x64` `s884gemm` kernels (`ceil(4/64) == 1` tile) | ~`204 ms` | `1740 MHz` / `26.8 W` / `70 °C` |
| `bfloat16` | 1 | 64 | 61.70 | 30.94 | `magma_sgemmEx_kernel<float, __nv_bfloat16, ...>` (`51.85 ms`, 169 calls) | `55.91 ms` (prefill) | `1590 MHz` / `34.6 W` / `70 °C` |

### Classifications
1. **TTFT step-scaling (`~201 ms` at 32/64, `~402 ms` at 128, `~807 ms` at 256, `~1622 ms` at 512):** **Confirmed runtime behavior** — cuBLAS dispatches `64×64`-tiled `volta_*_s884gemm_fp16_64x64` kernels for FP16 `M >= 2` on `sm_75` (no Tensor Cores), taking `~200 ms` per `64`-row tile (`ceil(M/64) = 1, 1, 2, 4, 8`).
2. **`batch_size=2` drops to `9.90 tok/s` vs `43.40 tok/s` at `batch_size=1`:** **Confirmed runtime behavior** — `M=1` uses native CUDA-core `gemv2T_kernel_val` (`10.13 ms` CUDA total), whereas `M=2` switches to `aten::mm` (`volta_*_s884gemm_fp16_64x64`, `200.87 ms` CUDA total) at full `1740 MHz` clock.
3. **`batch_size=2` (`201.96 ms/step`) and `batch_size=4` (`204.27 ms/step`) share nearly identical decode step latency:** **Confirmed runtime behavior** — both `M=2` and `M=4` fit inside the same single `64`-row tile (`ceil(2/64) = ceil(4/64) = 1`).
4. **BF16 TTFT (`58.6–61.7 ms`) faster than FP16 TTFT (`201.3–202.2 ms`), despite slower BF16 decode (`36.0` vs `47.8 tok/s`):** **Confirmed runtime behavior** — BF16 `M=64` prefill uses `magma_sgemmEx_kernel<float, __nv_bfloat16, ...>` (`51.85 ms`), avoiding emulated `s884`, whereas `M=1` BF16 decode (`30.94 ms/step`) is slower than native FP16x2 `gemv2T_kernel_val` (`19.71 ms/step`).

---

## 3. Clean Wheel & Base-Dependency Verification (Task 4)

- Built `local_llm_bench-2.0.0-py3-none-any.whl` (`53,722` bytes) via `.venv/bin/python -m pip wheel --no-build-isolation --no-deps -w .validation_envs/dist .`.
- Installed wheel with all declared base dependencies from PyPI into isolated Python `3.12.15` venv `.validation_envs/clean_pkg` (no `--system-site-packages`, no `PYTHONPATH`, no `[ml]`/`llamacpp`/`vllm`).
- Verified `.validation_envs/clean_pkg/bin/pip check` (`No broken requirements found.`), `llm-bench --help`, `llm-bench system`, and `llm-bench backends` all exited `0`.
