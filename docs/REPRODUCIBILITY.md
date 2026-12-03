# Reproducibility Guide

## 1. Verified Environments
- **RTX 5060 `vLLM` + `Transformers` Environment (`.validation_envs/vllm`):** WSL2 Ubuntu `24.04.5 LTS` (`Linux 6.18.58.1-microsoft-standard-WSL2`), NVIDIA GeForce RTX 5060 Laptop GPU (`8151 MiB` VRAM, Blackwell `sm_120`), Windows Driver `591.91` (`CUDA 13.1` compat), user-space `uv` Python `3.12.16` (with `Python.h`), `vllm==0.34.0`, `torch==2.14.0+cu130`, `torchaudio==2.11.0+cu130`, `torchvision==0.29.0+cu130`, `flashinfer-python==0.7.3`, `nvidia-cutlass-dsl==4.8.0`, `transformers==5.22.2`. Exact freeze: `experiments/v2/vllm_rtx5060/requirements_freeze.txt`.
- **Fedora Primary Environment (`.venv`):** Fedora Linux, Python `3.15.2`, PyTorch `2.15.0+cu132`, Transformers `5.24.0`, Driver `620.73.04`, GTX 1650 Max-Q (`4096 MiB` VRAM, `sm_75`).
- **Fedora Isolated `llama.cpp` Environment (`.validation_envs/llamacpp`):** Python `3.12.15`, `llama-cpp-python==0.4.9+cu132`, `nvidia-cuda-runtime==13.2.86`, `nvidia-cublas==13.4.1.3`.
- **Clean Base Package Check (`.validation_envs/clean_pkg`):** Python `3.12.16` (WSL2) & `3.12.15` (Fedora), `local_llm_bench-2.0.0-py3-none-any.whl` + PyPI base dependencies only.

## 2. Cached Models & Revisions
- `Qwen/Qwen2.5-0.5B`: `060db6499f32faf8b98477b0a26969ef7d8b9987`
- `Qwen/Qwen2.5-0.5B-Instruct`: `7ae557604adf67be50417f59c2c2f167def9a775`
- `HuggingFaceTB/SmolLM2-360M`: `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`
- `EleutherAI/pythia-410m`: `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f`
- `Qwen/Qwen2.5-0.5B-Instruct-GGUF`:
  - `qwen2.5-0.5b-instruct-fp16.gguf` (`1,266,425,696` bytes, SHA256 `8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc`)
  - `qwen2.5-0.5b-instruct-q4_k_m.gguf` (`491,400,032` bytes, SHA256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`)

## 3. Exact Reproduction Commands

### Test Suites & Package Checks
```bash
.venv/bin/pytest -v tests/
.venv/bin/python -m pip check
CUDA_LIB="$PWD/.validation_envs/llamacpp/lib/python3.12/site-packages/nvidia/cu13/lib"
LLAMA_LIB="$PWD/.validation_envs/llamacpp/lib/python3.12/site-packages/llama_cpp/lib"
LD_LIBRARY_PATH="$CUDA_LIB:$LLAMA_LIB" .validation_envs/llamacpp/bin/pytest -v tests/test_backends.py
```

### Cross-Model & Cross-Backend Benchmarks
```bash
.venv/bin/python src/llm_bench/cli.py run --model Qwen/Qwen2.5-0.5B --prompt-tokens 64 --max-new-tokens 64 --precision float16 --runs 5 --warmup-runs 1 --seed 42 --output results/qwen.json
.venv/bin/python src/llm_bench/cli.py run --model HuggingFaceTB/SmolLM2-360M --prompt-tokens 64 --max-new-tokens 64 --precision float16 --runs 5 --warmup-runs 1 --seed 42 --output results/smollm2.json
.venv/bin/python src/llm_bench/cli.py run --model EleutherAI/pythia-410m --prompt-tokens 64 --max-new-tokens 64 --precision float16 --runs 5 --warmup-runs 1 --seed 42 --output results/pythia.json
LD_LIBRARY_PATH="$CUDA_LIB:$LLAMA_LIB" .validation_envs/llamacpp/bin/llm-bench run --backend llamacpp --device cuda --model .validation_envs/models/qwen2.5-0.5b-instruct-fp16.gguf --prompt-tokens 64 --max-new-tokens 64 --runs 5 --warmup-runs 1 --output results/llamacpp_fp16.json
LD_LIBRARY_PATH="$CUDA_LIB:$LLAMA_LIB" .validation_envs/llamacpp/bin/llm-bench run --backend llamacpp --device cuda --model .validation_envs/models/qwen2.5-0.5b-instruct-q4_k_m.gguf --prompt-tokens 64 --max-new-tokens 64 --runs 5 --warmup-runs 1 --output results/llamacpp_q4km.json
```

### RTX 5060 vLLM + Transformers Validation Reproduction
```bash
bash experiments/v2/vllm_rtx5060/reproduce_rtx5060.sh
```

### v1 & v2 Sweeps & Live Serving (Fedora GTX 1650)
```bash
.venv/bin/python src/llm_bench/cli.py sweep --config experiments/v1/sweep_config.yaml
.venv/bin/python src/llm_bench/cli.py sweep --config experiments/v2/configs/offline_output_sweep.yaml
.venv/bin/python experiments/v2/run_serving_experiments.py
```
