# Hardware Feasibility & Compatibility Analysis: GTX 1650 Max-Q (4 GiB)

## 1. Verified Local Hardware Profile
- **GPU:** NVIDIA GeForce GTX 1650 with Max-Q Design (Turing TU117)
- **Compute Capability:** `7.5` (`sm_75`) — **No Tensor Cores on TU117**; FP16 supported via standard CUDA cores, BF16 is software-emulated/converted.
- **Total VRAM:** `4096 MiB` (`4.00 GiB`), `35 W` Max-Q TDP.
- **Driver / CUDA:** Driver `615.78.08`, PyTorch `2.15.0+cu132` (`sm_75` compiled).
- **Python:** `3.15.2` (`.venv`).

## 2. Verified Backend Compatibility Status

| Backend | Verification Status | Findings & Exact Blockers |
| :--- | :--- | :--- |
| **`transformers`** | **Verified on Hardware** | Full offline parity, sweeps, static batching (`1,2,4`), and live GPU HTTP serving (`100` req/level) verified with `Qwen/Qwen2.5-0.5B` (`~1.42–1.50 GiB` NVML peak). |
| **`llamacpp`** | **Blocked Locally (Unverified on Hardware)** | `LlamaCppBackend` + adapter implemented and unit-tested with mocks; `llama-cpp-python`, `llama-server`, and `.gguf` weights are absent locally. Preserved `.venv` without unapproved downloads/builds. |
| **`vllm`** | **Blocked Locally (Unverified on Hardware)** | `VLLMBackend` + adapter implemented and compatibility-tested. Locally blocked by: (1) Python `3.15.2` vs upstream Python `3.9–3.12` wheels, (2) `4.00 GiB` VRAM headroom, (3) TU117 lacking Tensor Cores, and (4) `vllm` not installed. |

## 3. Observed Low-VRAM & Max-Q Characteristics
- Under sustained `c=4` GPU serving (`Qwen/Qwen2.5-0.5B`), NVML telemetry measured power hovering at `32.2 W` average / `34.93 W` peak (against `35 W` TDP) and `83–84 °C`.
- Static batching on `Qwen/Qwen2.5-0.5B` (`64` in / `32` out) fit easily in VRAM (`1.50 GiB` NVML peak at `batch=4`), though per-step decode latency jumped ~8.7× at `batch >= 2` (`23.26 ms` -> `201.96 ms`).
- See [docs/V2_VALIDATION.md](V2_VALIDATION.md) for exact isolated environment commands to validate `llamacpp` and `vllm` on external/compatible hardware.
