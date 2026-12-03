# Reproducibility Guide

This guide documents how to reproduce every v1.0 and v2.0 verification check and benchmark experiment in `local-llm-bench`.

---

## 1. Reference Software & Hardware Environment

- **OS:** Fedora Linux (x86_64)
- **GPU:** NVIDIA GeForce GTX 1650 with Max-Q Design (`4096 MiB` VRAM, compute capability `7.5`, no Tensor Cores)
- **NVIDIA Driver:** `615.78.08`
- **Python:** `3.15.2` (`.venv`)
- **Pinned Key Packages (verified via `pip list`):**
  - `torch==2.15.0` (with CUDA 13.2 runtime)
  - `transformers==5.24.0`
  - `tokenizers==0.23.3`
  - `pydantic==2.14.4`
  - `nvidia-ml-py==13.615.71`
  - `typer==0.29.2`, `rich==15.0.0`, `PyYAML==6.0.4`
  - `httpx2==2.16.2`, `h11==0.16.0`, `numpy==2.5.5`, `pytest==9.2.0`

---

## 2. Offline Cache & Installation

To run offline without Hugging Face Hub network calls, ensure `Qwen/Qwen2.5-0.5B` is cached in `~/.cache/huggingface/hub/` and pass `--local-files-only` (default `True` on `llm-bench run` and `sweep`):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ml,dev]"
```

---

## 3. Exact Experiment Reproduction Commands

### System & Backend Inspection
```bash
.venv/bin/python src/llm_bench/cli.py system
.venv/bin/python src/llm_bench/cli.py backends
```

### Automated Test Suite
```bash
.venv/bin/pytest -v tests/
.venv/bin/python -m pip check
```

### Clean Wheel Build & Install Verification
```bash
.venv/bin/python -m pip wheel --no-build-isolation --no-deps -w /tmp/wheel_dist .
```

### v1.0 Sequence Length Sweep (5 Measured Runs per Cell)
```bash
.venv/bin/python src/llm_bench/cli.py sweep --config experiments/v1/sweep_config.yaml
```

### v2.0 Offline Output Sweep, Precision, and Static Batching
```bash
.venv/bin/python src/llm_bench/cli.py sweep --config experiments/v2/configs/offline_output_sweep.yaml
.venv/bin/python src/llm_bench/cli.py run --config experiments/v2/configs/precision_fp16.yaml --output experiments/v2/offline/precision_fp16.json
.venv/bin/python src/llm_bench/cli.py run --config experiments/v2/configs/precision_bf16.yaml --output experiments/v2/offline/precision_bf16.json
.venv/bin/python src/llm_bench/cli.py run --model Qwen/Qwen2.5-0.5B --prompt-tokens 64 --max-new-tokens 32 --batch-size 1 --runs 5 --warmup-runs 1 --output experiments/v2/offline/batch_1.json
.venv/bin/python src/llm_bench/cli.py run --model Qwen/Qwen2.5-0.5B --prompt-tokens 64 --max-new-tokens 32 --batch-size 2 --runs 5 --warmup-runs 1 --output experiments/v2/offline/batch_2.json
.venv/bin/python src/llm_bench/cli.py run --config experiments/v2/configs/batch_4.yaml --output experiments/v2/offline/batch_4.json
```

### v2.0 Live GPU HTTP Serving Experiments (Closed-Loop 100-Req & Open-Loop Poisson)
```bash
.venv/bin/python experiments/v2/run_serving_experiments.py
```

### Cross-Run Comparison & Telemetry SVG Plotting
```bash
.venv/bin/python src/llm_bench/cli.py compare "experiments/v2/serving/closed_c*.json" --output-csv experiments/v2/serving/closed_comparison.csv
.venv/bin/python src/llm_bench/cli.py plot experiments/v2/serving/closed_c4.json --output experiments/v2/charts/gpu_telemetry_timeline.svg
```
