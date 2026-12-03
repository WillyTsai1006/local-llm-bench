# Local LLM Bench (v2.0.0)

A reproducible benchmarking suite for measuring local LLM offline inference and HTTP serving performance on NVIDIA GPUs.

## Verification Status Matrix

| Capability / Component | Implemented | Unit / Protocol Tested | Hardware-Validated | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **CLI & Base Wheel (`system`, `backends`, `run`, `sweep`, `compare`, `serve-bench`, `plot`)** | Yes | Yes | **Yes** | Verified clean PyPI base wheel install without `[ml]` on both Fedora & WSL2 Ubuntu 24.04 |
| **`TransformersBackend` (Offline, Parity, Batching, Cross-Model)** | Yes | Yes | **Yes** (GTX 1650 Max-Q & RTX 5060) | Verified on `Qwen2.5-0.5B`, `SmolLM2-360M`, `pythia-410m`, `Qwen2.5-0.5B-Instruct` |
| **`LlamaCppBackend` + `LlamaCppServingAdapter`** | Yes | Yes | **Yes** (GTX 1650 Max-Q) | Validated in isolated Python 3.12 env (`llama-cpp-python==0.4.9+cu132`, CPU + CUDA + `llama_cpp.server`) |
| **`VLLMBackend` + `VLLMServingAdapter`** | Yes | Yes | **Yes** (RTX 5060 Blackwell `sm_120`) | Validated on `vllm==0.34.0` + `torch==2.14.0+cu130` (offline, `vllm serve` SSE, closed/open-loop, `test_vllm_real_execution PASSED`) |
| **HTTP Serving (`serve-bench`, SSE, Closed/Open-Loop)** | Yes | Yes (`mock`) | **Yes** (`Transformers`, `llama_cpp.server`, `vLLM`) | `100` req/level closed-loop (`c=1,2,4,8`) & open-loop Poisson (`15,40,60,150 req/s`) with 100% fixed-length compliance |
| **Telemetry (`SystemTelemetryMonitor`, NVML + `/proc`)** | Yes | Yes | **Yes** | VRAM, GPU util, power (W), temp (°C), clocks, CPU/RAM/RSS; `--remote` guard tested |

---

## Installation

```bash
git clone https://github.com/WillyTsai1006/local-llm-bench.git
cd local-llm-bench

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ml,dev]"
```

For isolated `llama.cpp` CUDA setup see [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md), and for the exact version-pinned `vLLM` RTX 5060 external validation procedure see [docs/VLLM_RTX5060_VALIDATION.md](docs/VLLM_RTX5060_VALIDATION.md).

---

## Key Empirical Findings

### Same-GPU Matched FP16 Comparison on RTX 5060 Laptop GPU (`8 GiB` Blackwell `sm_120`, WSL2 Ubuntu 24.04)
- **Offline FP16 (`Qwen2.5-0.5B-Instruct`, rev `7ae557604adf`, `64 in / 64 out`, `n=5`):** `vLLM 0.34.0` (`enforce_eager=True`, FlashAttention-2) `71.78 tok/s` E2E (`0.893 s`; offline TTFT/decode split unavailable and reported as `None`) vs. `Transformers 5.22.2` `56.17 tok/s` E2E / `56.26 tok/s` decode (`1.140 s`, `19.61 ms` TTFT).
- **Closed-Loop HTTP Serving (`32 in / 32 out`, FP16, `100` reqs/level, `100%` workload compliant):**
  - `vLLM 0.34.0` (`vllm serve`, CUDA graphs + continuous batching): scales **9.63×** from `c=1` (`171.86 tok/s`, P50 `0.131 s`, TTFT `14.06 ms`) to `c=8` (**`1,654.72 tok/s`**, `51.71 req/s`, P50 `0.146 s`, TTFT `25.20 ms`).
  - `Transformers` (`LocalOpenAIServer`, serialized GPU lock): `47.95 tok/s` at `c=1` → `37.72 tok/s` at `c=8` (P50 `6.609 s`, TTFT `5,679.41 ms`). At `c=8`, `vllm serve` delivers **43.87× higher aggregate output throughput** and **225× lower mean Client TTFT** relative to the serialized `LocalOpenAIServer` (`Transformers`) baseline on the same GPU.
- **Open-Loop Poisson Serving (`vLLM 0.34.0`, `32/32`, `n=100`, `seed=42`):** With `--max-pending 64`, `15 req/s` (`483.64 tok/s`) and `40 req/s` (`1,247.38 tok/s`) completed `100/100` compliant requests with `0` drops. With tighter bounded backpressure (`--max-pending 16`), `60 req/s` completed `94/100` (`6` `dropped_overload`, `1,713.58 tok/s`) and `150 req/s` peaked at **`71.28 req/s` (`2,281.11 tok/s`)** (`56` completed, `44` `dropped_overload`, P99 `0.191 s`).

*(Note: GTX 1650 Max-Q and RTX 5060 results below are measured on different GPUs and are not cross-GPU engine-only comparisons; `Q4_K_M` GGUF results are quantized configuration comparisons rather than matched FP16 engine comparisons.)*

### GTX 1650 Max-Q (`4 GiB` Turing `sm_75`, Fedora Linux)
- **Cross-Model FP16 (`64 in / 64 out`, `n=5`):** `EleutherAI/pythia-410m` (`73.81 tok/s`, `1.27 GiB` NVML) > `Qwen/Qwen2.5-0.5B` (`47.40 tok/s`, `1.44 GiB`) > `HuggingFaceTB/SmolLM2-360M` (`37.15 tok/s`, `1.17 GiB`).
- **Transformers vs. `llama.cpp` (`Qwen2.5-0.5B-Instruct`, `64 in / 64 out`, `n=5`):**
  - Matched `FP16` (CUDA): `Transformers` `47.07 tok/s` (`202.09 ms` TTFT) vs `llama.cpp` `69.91 tok/s` (`13.90 ms` TTFT).
  - Quantized `Q4_K_M` (`llama.cpp`, configuration comparison): `171.91 tok/s` on CUDA vs `34.48 tok/s` on CPU.
- **Profiler Investigation:** Confirmed cuBLAS `volta_*_s884gemm_fp16_64x64` tiling explains `64`-token TTFT steps, `batch>=2` FP16 decode latency jumps, and faster `BF16` prefill (`magma_sgemmEx_kernel`) on TU117 ([docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md)).

---

## Documentation

- [docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md) | [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md)
- [docs/V1_VALIDATION.md](docs/V1_VALIDATION.md) | [docs/V2_VALIDATION.md](docs/V2_VALIDATION.md)
- [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md) | [docs/VLLM_RTX5060_VALIDATION.md](docs/VLLM_RTX5060_VALIDATION.md) | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md) | [CHANGELOG.md](CHANGELOG.md)
