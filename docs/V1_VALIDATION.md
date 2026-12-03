# Local LLM Bench v1.0.0 — Correctness & Reproducibility Validation

**Validation Date:** 2026-12-03  
**Hardware:** NVIDIA GeForce GTX 1650 with Max-Q Design (4096 MiB VRAM, SM 7.5 Turing, no Tensor Cores)  
**Environment:** Fedora Linux, Python 3.15.2 (`.venv`), PyTorch 2.15.0+cu132, Transformers 5.24.0, NVIDIA Driver 615.78.08

---

## 1. Automated Correctness Verification

Executed full pytest suite:
```bash
.venv/bin/pytest -v tests/
```
Result: **23 passed, 0 failed, 0 skipped** in `39.88s`.

### Key Verified Invariants
1. **Manual Greedy Decoding Parity (`test_gpu_manual_decode_matches_hf_generate_token_ids`):**
   - Executed on live CUDA GPU with `Qwen/Qwen2.5-0.5B` (`float16`, `temperature=0.0`).
   - Verified **exact token-ID list equality** against Hugging Face `model.generate(do_sample=False, use_cache=True)` under both:
     - Fixed-length generation (`ignore_eos=True`, `max_new_tokens=16`).
     - Natural stopping generation (`ignore_eos=False`, `max_new_tokens=24`).
2. **Synthetic Prompt Token Lengths:** Verified exact token tensor length (`1, 16, 32, 128`) on GPU without tokenizer merge drift.
3. **Context Length Boundary Validation:** Verified `ValueError` raised when `prompt_tokens + max_new_tokens > max_position_embeddings`.
4. **Zero-Token & Single-Token Semantics:** Verified both in unit tests and on live GPU (`max_new_tokens=0` and `1`) that `decode_throughput_tok_s` and `tpot_ms` return `None` rather than fabricated zero/infinite values.
5. **Warm-up & Cold-Start Exclusion:** Verified using deterministic fake backend (`[10.0, 5.0, 1.0, 2.0, 3.0]`) that cold (`10.0`) and warm-up (`5.0`) runs are excluded from `summary.e2e_latency_s` (`mean=2.0`).
6. **Exception-Safe Telemetry Cleanup:** Verified `NvmlMemoryMonitor` stops its background sampling thread and calls `nvmlShutdown()` cleanly when an exception is raised mid-inference.
7. **Clean Isolated Package Install Check:** Verified `pip install --no-build-isolation --no-deps` in a clean virtual environment with `.venv` site-packages and verified `llm-bench --help`.

---

## 2. Empirical v1.0 GPU Experiments (5 Measured Runs per Configuration)

### 2.1. Sequence Length Sweep (`experiments/v1/sweep_config.yaml`)
Command:
```bash
.venv/bin/python src/llm_bench/cli.py sweep --config experiments/v1/sweep_config.yaml
```

| Input Tokens | Output Tokens | TTFT Mean ± Std (ms) | Decode Latency Mean (s) | Decode Throughput Mean ± Std (tok/s) | TPOT Mean (ms) | Peak Alloc (GiB) | NVML Peak (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 32 | 201.27 ± 0.11 | 0.611 | 50.73 ± 0.62 | 19.71 | 0.95 | 1.42 |
| 32 | 64 | 200.60 ± 0.32 | 1.242 | 50.74 ± 0.20 | 19.71 | 0.95 | 1.42 |
| 64 | 32 | 201.43 ± 0.13 | 0.635 | 48.85 ± 0.58 | 20.48 | 0.95 | 1.44 |
| 64 | 64 | 202.14 ± 0.38 | 1.319 | 47.84 ± 1.67 | 20.93 | 0.95 | 1.44 |
| 128 | 32 | 401.73 ± 0.82 | 0.623 | 49.73 ± 0.60 | 20.11 | 0.97 | 1.46 |
| 128 | 64 | 401.67 ± 0.63 | 1.334 | 47.26 ± 1.03 | 21.17 | 0.97 | 1.46 |
| 256 | 32 | 806.89 ± 0.11 | 0.656 | 47.43 ± 2.88 | 21.17 | 1.01 | 1.50 |
| 256 | 64 | 806.72 ± 0.23 | 1.318 | 47.81 ± 0.69 | 20.92 | 1.01 | 1.50 |
| 512 | 32 | 1621.67 ± 0.43 | 0.690 | 45.21 ± 3.49 | 22.27 | 1.09 | 1.58 |
| 512 | 64 | 1621.48 ± 0.49 | 1.441 | 43.98 ± 3.14 | 22.87 | 1.09 | 1.58 |

**Observed Behavior (without unprofiled mechanism speculation):**
- Engine TTFT remained near `~201 ms` for both `32` and `64` input tokens, then increased to `~401.7 ms` (128), `~806.8 ms` (256), and `~1621.6 ms` (512).
- Decode throughput showed a gradual downward trend with sequence length, from `50.74 tok/s` (`32/64`) to `43.98 tok/s` (`512/64`), alongside increasing run-to-run variance at `512` input tokens (`std = 3.14–3.49 tok/s`).
- Peak PyTorch allocated memory rose monotonically from `0.95 GiB` (`32` input tokens) to `1.09 GiB` (`512` input tokens).

### 2.2. Interleaved Telemetry Overhead (5 Paired Trials)
Saved in `experiments/v1/telemetry_interleaved.json` (alternating ON/OFF order across 5 pairs after warm-up):
- **Telemetry ON (10 ms NVML polling):** E2E Latency = `1.4955 ± 0.0212 s`, Decode Throughput = `48.67 ± 0.79 tok/s`.
- **Telemetry OFF:** E2E Latency = `1.4686 ± 0.0284 s`, Decode Throughput = `49.72 ± 1.13 tok/s`.
- **Observed Difference:** `+0.0269 s` (`+1.83%` mean latency), which falls within the observed run-to-run standard deviation (`0.021–0.028 s`).

### 2.3. Generated Chart Artifacts
- `experiments/v1/charts/ttft_vs_input_length.svg`
- `experiments/v1/charts/decode_latency_vs_output_length.svg`
- `experiments/v1/charts/memory_vs_input_length.svg`
