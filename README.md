# Local LLM Bench (v2.0.0)

A reproducible benchmarking suite for measuring local LLM offline inference and HTTP serving performance on NVIDIA GPUs.

## Verification Status Matrix

| Capability / Component | Implemented | Unit / Protocol Tested | Hardware-Validated (GTX 1650 Max-Q) | Notes / Blockers |
| :--- | :---: | :---: | :---: | :--- |
| **CLI & Base Wheel (`system`, `backends`, `run`, `sweep`, `compare`, `serve-bench`, `plot`)** | Yes | Yes | Yes | Verified clean PyPI base wheel install without `[ml]` |
| **`TransformersBackend` (Offline, Parity, Batching, Cross-Model)** | Yes | Yes | **Yes** | Verified on `Qwen2.5-0.5B`, `SmolLM2-360M`, `pythia-410m`, `Qwen2.5-0.5B-Instruct` |
| **`LlamaCppBackend` + `LlamaCppServingAdapter`** | Yes | Yes | **Yes** | Validated in isolated Python 3.12 env (`llama-cpp-python==0.4.9+cu132`, CPU + CUDA + `llama_cpp.server`) |
| **HTTP Serving (`serve-bench`, SSE, Closed/Open-Loop)** | Yes | Yes (`mock`) | **Yes** (`Transformers` + `llama_cpp.server`) | `100` req/level closed-loop & open-loop Poisson verified |
| **Telemetry (`SystemTelemetryMonitor`, NVML + `/proc`)** | Yes | Yes | **Yes** | VRAM, GPU util, power (W), temp (°C), clocks, CPU/RAM/RSS; `--remote` guard tested |
| **`VLLMBackend` + `VLLMServingAdapter`** | Yes | Yes (compat) | **Blocked locally** | Blocked by 4 GiB VRAM, TU117 lacking Tensor Cores, Python `3.15.2`; RTX 5060 plan in docs |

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

## Key Empirical Findings (GTX 1650 Max-Q, 4 GiB VRAM)

- **Cross-Model FP16 (`64 in / 64 out`, `n=5`):** `EleutherAI/pythia-410m` (`73.81 tok/s`, `1.27 GiB` NVML) > `Qwen/Qwen2.5-0.5B` (`47.40 tok/s`, `1.44 GiB`) > `HuggingFaceTB/SmolLM2-360M` (`37.15 tok/s`, `1.17 GiB`).
- **Transformers vs. `llama.cpp` (`Qwen2.5-0.5B-Instruct`, `64 in / 64 out`, `n=5`):**
  - Matched `FP16` (CUDA): `Transformers` `47.07 tok/s` (`202.09 ms` TTFT) vs `llama.cpp` `69.91 tok/s` (`13.90 ms` TTFT).
  - Quantized `Q4_K_M` (`llama.cpp`): `171.91 tok/s` on CUDA vs `34.48 tok/s` on CPU.
- **Profiler Investigation:** Confirmed cuBLAS `volta_*_s884gemm_fp16_64x64` tiling explains `64`-token TTFT steps, `batch>=2` FP16 decode latency jumps, and faster `BF16` prefill (`magma_sgemmEx_kernel`) on TU117 ([docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md)).

---

## Documentation

- [docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md) | [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md)
- [docs/V1_VALIDATION.md](docs/V1_VALIDATION.md) | [docs/V2_VALIDATION.md](docs/V2_VALIDATION.md)
- [docs/HARDWARE_COMPATIBILITY.md](docs/HARDWARE_COMPATIBILITY.md) | [docs/VLLM_RTX5060_VALIDATION.md](docs/VLLM_RTX5060_VALIDATION.md) | [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)
- [docs/EXPERIMENT_RESULTS.md](docs/EXPERIMENT_RESULTS.md) | [CHANGELOG.md](CHANGELOG.md)
