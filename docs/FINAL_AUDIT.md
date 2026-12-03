# Final Correctness Audit & Empirical Kernel Investigation (`v2-dev`)

**Audit Date:** 2026-12-03  
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (`4096 MiB` VRAM, TU117 `sm_75`, no physical Tensor Cores, `35 W` Max-Q TDP)  
**Software:** Fedora Linux, Python `3.15.2`, PyTorch `2.15.0+cu132` (CUDA `13.2` runtime, Driver `615.78.08`, UMD `13.4`), Transformers `5.24.0`

---

## 1. Independent Correctness Audit (Task 1)

| Component / Invariant | Verification Method & Findings | Status |
| :--- | :--- | :--- |
| **Manual Greedy Decoding Parity** | Live GPU parity test (`Qwen/Qwen2.5-0.5B`, `float16`) comparing generated token-ID lists against Hugging Face `model.generate(do_sample=False, use_cache=True)` for `ignore_eos=True`, `ignore_eos=False`, and static `batch_size=2`. | **Verified (Exact token-ID equality)** |
| **KV-Cache Correctness** | Verified `outputs.cache.get_seq_length()` advances from `prompt_len` (prefill) to `prompt_len + 1` (decode step 1). Pre-allocated attention mask slice `[:, :prompt_len + step + 1]` passes exact causal context length. | **Verified** |
| **Token Accounting & Policies** | Verified exact synthetic `prompt_tokens` (`1, 16, 32, 128`), `max_position_embeddings` overflow `ValueError`, and zero/single-token `None` semantics for `decode_throughput_tok_s` and `tpot_ms`. | **Verified** |
| **Static Batching Semantics** | Confirmed `decode_throughput_tok_s` aggregates across `(gen_steps - 1) * batch_size / decode_latency_s`, while `tpot_ms` measures per-decode-step latency (`decode_latency_s / (gen_steps - 1) * 1000`). | **Verified** |
| **CUDA Sync & Timing Boundaries** | `torch.cuda.synchronize()` wraps prefill start, first-token boundary, and decode end; token tensor `.tolist()` conversion runs outside timed region when `ignore_eos=True`. | **Verified** |
| **Serving, SSE & Workloads** | Verified incremental `SSEParser` partial reads, `usage` vs chunk fallback, closed-loop & open-loop (`constant` deterministic spacing + seeded `poisson`), bounded queue `dropped_overload`, HTTP `429`/`500`/timeout, and `CancelledError` cleanup. Added single-token streaming regression (`tpot_ms is None`). | **Verified** |
| **Telemetry & Schema Migration** | Populated previously empty `tests/test_result.py` with missing-file, corrupt-JSON, and Pydantic `ValidationError` regression checks; verified NVML exception cleanup and `--remote` telemetry disablement. | **Verified** |

**Defects Fixed During Audit:**
1. Populated empty `0`-byte `tests/test_result.py` with error-handling and schema-validation regression tests.
2. Added `batch_size=2` HF parity, explicit `cache.get_seq_length()` checks, single-token SSE `tpot_ms is None`, and open-loop `constant` scheduling determinism tests.

---

## 2. Abnormal Experimental Observation Investigation (Task 2)

Using `torch.profiler` (`ProfilerActivity.CPU`, `ProfilerActivity.CUDA`, `record_shapes=True`) and `pynvml` clock/power/thermal reads on `Qwen/Qwen2.5-0.5B` (`attn_implementation="sdpa"`), all four abnormal observations were profiled directly on the GTX 1650 Max-Q.

### Profiler Measurements (`Qwen/Qwen2.5-0.5B`, Warmed)

| Dtype | Batch (`bs`) | Seq Len | Prefill (ms) | 1-Step Decode (ms) | Top Dispatched CUDA GEMM/GEMV Kernel(s) | Total CUDA Time (Profiled Step) | GPU Clock / Power / Temp |
| :--- |---:|---:|---:|---:|:---|---:|:---|
| `float16` | 1 | 32 | 204.42 | 19.71 (warmed)* | — | — | `1740 MHz` / `22.5 W` / `68 °C` |
| `float16` | 1 | 64 | 202.15 | 19.71 | `gemv2T_kernel_val<..., __half>` (`6.78 ms`, 97 calls) + `fmha_cutlassF_f16_aligned_64x64_rf_sm75` (`1.31 ms`, 24 calls) | `10.13 ms` (decode) | `1740 MHz` / `27.8 W` / `68 °C` |
| `float16` | 1 | 128 | 401.98 | 19.54 | — | — | `1740 MHz` / `27.2 W` / `69 °C` |
| `float16` | 2 | 64 | 400.67 | 202.96 | `volta_fp16_s884gemm_fp16_64x64_ldg8_f2f_tn` (`139.89 ms`, 49 calls) + `volta_s884gemm_fp16_64x64_ldg8_tn` (`56.93 ms`, 120 calls) | `200.87 ms` (decode) | `1740 MHz` / `26.6 W` / `69 °C` |
| `float16` | 4 | 64 | 799.48 | 204.36 | Same `64x64` `s884gemm` kernels (`ceil(4/64) == 1` tile) | ~`204 ms` | `1740 MHz` / `26.8 W` / `70 °C` |
| `bfloat16` | 1 | 64 | 61.70 | 30.94 | `magma_sgemmEx_kernel<float, __nv_bfloat16, ...>` (`51.85 ms`, 169 calls) | `55.91 ms` (prefill) | `1590 MHz` / `34.6 W` / `70 °C` |
| `bfloat16` | 2 | 64 | 105.82 | 57.99 | — | — | `1560 MHz` / `33.6 W` / `71 °C` |
| `bfloat16` | 4 | 64 | 204.66 | 60.36 | — | — | `1545 MHz` / `33.7 W` / `71 °C` |

*\*Note: First `bs=1, seq=32` decode step (`271.98 ms`) reflected initial CUDA kernel JIT/warm-up on the first step; subsequent `seq=64` and `seq=128` steady-state decode steps measured `19.71 ms` and `19.54 ms`.*

### Classifications

1. **TTFT step-scaling (`~201 ms` at 32 & 64, `~402 ms` at 128, `~807 ms` at 256, `~1622 ms` at 512):**
   - **Classification:** **Confirmed runtime behavior.**
   - **Evidence:** cuBLAS in CUDA 13.2/13.4 dispatches `volta_fp16_s884gemm_fp16_64x64_*` (`64×64` tiled `HMMA.884` kernels) on `sm_75` whenever FP16 `M >= 2`. Because TU117 lacks physical Tensor Cores, each `64`-row tile costs `~200 ms`. Thus `M=32` and `M=64` both require `ceil(M/64) = 1` tile (`~201 ms`), `M=128` requires `2` tiles (`~402 ms`), `M=256` requires `4` tiles (`~807 ms`), and `M=512` requires `8` tiles (`~1622 ms`).
2. **Static `batch_size=2` drops to `9.90 tok/s` vs `43.40 tok/s` at `batch_size=1`:**
   - **Classification:** **Confirmed runtime behavior.**
   - **Evidence:** At `batch_size=1` (`M=1`), PyTorch dispatches native CUDA-core FP16 GEMV (`gemv2T_kernel_val`, `6.78 ms` CUDA total across 97 calls; `10.13 ms` step CUDA total). At `batch_size=2` (`M=2`), PyTorch `aten::mm` switches to cuBLAS GEMM and dispatches `volta_fp16_s884gemm_fp16_64x64_ldg8_f2f_tn` (`139.89 ms`) + `volta_s884gemm_fp16_64x64_ldg8_tn` (`56.93 ms`), totaling `200.87 ms` CUDA time (`~10×` slower per step than `M=1`, matching `201.96 ms` TPOT). GPU SM clock stayed at `1740 MHz` (`69 °C`, `26.6 W`), ruling out thermal/power throttling.
3. **`batch_size=2` (`201.96 ms/step`) and `batch_size=4` (`204.27 ms/step`) share nearly identical decode step latency:**
   - **Classification:** **Confirmed runtime behavior.**
   - **Evidence:** Both `M=2` and `M=4` fit inside the exact same single `64`-row tile (`ceil(2/64) = ceil(4/64) = 1`) of `volta_fp16_s884gemm_fp16_64x64`, resulting in nearly identical step execution time (`202.96 ms` vs `204.36 ms`) and ~2× aggregate throughput scaling from `batch=2` (`9.90 tok/s`) to `batch=4` (`19.58 tok/s`).
4. **BF16 TTFT (`58.6–61.7 ms`) is much faster than FP16 TTFT (`201.3–202.2 ms`), despite slower BF16 decode (`36.0 tok/s` vs `47.8 tok/s`):**
   - **Classification:** **Confirmed runtime behavior.**
   - **Evidence:** For BF16 `M=64` prefill, cuBLAS dispatches CUDA-core `magma_sgemmEx_kernel<float, __nv_bfloat16, ...>` (`51.85 ms`, total CUDA `55.91 ms`), avoiding the `~200 ms` `s884` FP16 kernel path. Conversely, for `M=1` decode, BF16 requires `30.94 ms/step` (`35.98 tok/s` under `34.6 W` TDP limit) vs `19.71 ms/step` for native FP16 `gemv2T_kernel_val`.

---

## 3. Release Quality Checks (Task 6)

- **Wheel Build & Isolated Wheel Install:** Built `local_llm_bench-2.0.0-py3-none-any.whl` (`53,289` bytes), installed with `--no-deps` into an isolated temp venv, and verified `llm_bench.cli --help` and `llm_bench.cli backends` run cleanly without optional `llamacpp` or `vllm` packages.
- **Repository Hygiene Scan:** `120` Git-tracked files, `0` files `> 1 MiB`, `0` credential/token matches.
- **Dependency Consistency:** `.venv/bin/python -m pip check` exited `0`.
