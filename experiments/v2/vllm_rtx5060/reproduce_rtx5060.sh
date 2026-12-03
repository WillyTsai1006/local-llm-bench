#!/usr/bin/env bash
# Reproduction script for Local LLM Bench v2.0.0 — RTX 5060 (Blackwell sm_120) WSL2 Validation
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${REPO_ROOT}"

export UV_PYTHON_INSTALL_DIR="${REPO_ROOT}/.validation_envs/python"
export UV_CACHE_DIR="${REPO_ROOT}/.validation_envs/cache/uv"
export HF_HOME="${REPO_ROOT}/.validation_envs/cache/hf"
export TMPDIR="${REPO_ROOT}/.validation_envs/cache/tmp"
mkdir -p "${UV_PYTHON_INSTALL_DIR}" "${UV_CACHE_DIR}" "${HF_HOME}" "${TMPDIR}"

MODEL="Qwen/Qwen2.5-0.5B-Instruct"
REVISION="7ae557604adf67be50417f59c2c2f167def9a775"
OUT_DIR="experiments/v2/vllm_rtx5060"
PY=".validation_envs/vllm/bin/python"
BENCH=".validation_envs/vllm/bin/llm-bench"
VLLM=".validation_envs/vllm/bin/vllm"

echo "1. Verify environment & dependencies"
.validation_envs/vllm/bin/pip check
"${BENCH}" system
"${BENCH}" backends

echo "2. Offline vLLM FP16 (64/64 fixed-length + natural EOS)"
"${BENCH}" run --backend vllm --model "${MODEL}" --model-revision "${REVISION}" \
  --precision float16 --prompt-tokens 64 --max-new-tokens 64 \
  --runs 5 --warmup-runs 1 --seed 42 --ignore-eos --gpu-memory-utilization 0.60 \
  --output "${OUT_DIR}/vllm_offline_fp16.json" \
  --output-csv "${OUT_DIR}/vllm_offline_fp16_runs.csv"

"${BENCH}" run --backend vllm --model "${MODEL}" --model-revision "${REVISION}" \
  --precision float16 --prompt "Say hello in one short sentence." --max-new-tokens 64 \
  --runs 3 --warmup-runs 1 --seed 42 --natural-eos --gpu-memory-utilization 0.60 \
  --output "${OUT_DIR}/vllm_offline_fp16_natural_eos.json"

echo "3. Start vllm serve on 127.0.0.1:8000"
"${VLLM}" serve "${MODEL}" --revision "${REVISION}" --dtype float16 \
  --max-model-len 2048 --gpu-memory-utilization 0.60 --host 127.0.0.1 --port 8000 \
  > "${TMPDIR}/vllm_serve.log" 2>&1 &
VLLM_PID=$!
trap 'kill "${VLLM_PID}" 2>/dev/null || true; wait "${VLLM_PID}" 2>/dev/null || true' EXIT

until curl -sf http://127.0.0.1:8000/health >/dev/null; do sleep 2; done

echo "4. Closed-loop vLLM concurrency sweep (c=1, 2, 4, 8; 100 reqs each)"
for C in 1 2 4 8; do
  "${BENCH}" serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model "${MODEL}" \
    --mode closed-loop --concurrency "${C}" --num-requests 100 \
    --prompt-tokens 32 --max-new-tokens 32 --ignore-eos --seed 42 \
    --output "${OUT_DIR}/serve_vllm_c${C}.json" \
    --output-csv "${OUT_DIR}/serve_vllm_c${C}_requests.csv" \
    --telemetry-csv "${OUT_DIR}/serve_vllm_c${C}_telemetry.csv"
done

echo "5. Open-loop vLLM Poisson experiments (15, 40, 60, 150 req/s)"
"${BENCH}" serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model "${MODEL}" \
  --mode open-loop --arrival-rate 15.0 --arrival-pattern poisson --max-pending 64 \
  --num-requests 100 --prompt-tokens 32 --max-new-tokens 32 --ignore-eos --seed 42 \
  --output "${OUT_DIR}/serve_vllm_open_poisson_r15.json" \
  --output-csv "${OUT_DIR}/serve_vllm_open_poisson_r15_requests.csv" \
  --telemetry-csv "${OUT_DIR}/serve_vllm_open_poisson_r15_telemetry.csv"

"${BENCH}" serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model "${MODEL}" \
  --mode open-loop --arrival-rate 40.0 --arrival-pattern poisson --max-pending 64 \
  --num-requests 100 --prompt-tokens 32 --max-new-tokens 32 --ignore-eos --seed 42 \
  --output "${OUT_DIR}/serve_vllm_open_poisson_r40.json" \
  --output-csv "${OUT_DIR}/serve_vllm_open_poisson_r40_requests.csv" \
  --telemetry-csv "${OUT_DIR}/serve_vllm_open_poisson_r40_telemetry.csv"

"${BENCH}" serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model "${MODEL}" \
  --mode open-loop --arrival-rate 60.0 --arrival-pattern poisson --max-pending 16 \
  --num-requests 100 --prompt-tokens 32 --max-new-tokens 32 --ignore-eos --seed 42 \
  --output "${OUT_DIR}/serve_vllm_open_poisson_r60.json" \
  --output-csv "${OUT_DIR}/serve_vllm_open_poisson_r60_requests.csv" \
  --telemetry-csv "${OUT_DIR}/serve_vllm_open_poisson_r60_telemetry.csv"

"${BENCH}" serve-bench --endpoint http://127.0.0.1:8000 --backend vllm --model "${MODEL}" \
  --mode open-loop --arrival-rate 150.0 --arrival-pattern poisson --max-pending 16 \
  --num-requests 100 --prompt-tokens 32 --max-new-tokens 32 --ignore-eos --seed 42 \
  --output "${OUT_DIR}/serve_vllm_open_poisson_r150_overload.json" \
  --output-csv "${OUT_DIR}/serve_vllm_open_poisson_r150_overload_requests.csv" \
  --telemetry-csv "${OUT_DIR}/serve_vllm_open_poisson_r150_overload_telemetry.csv"

kill "${VLLM_PID}" && wait "${VLLM_PID}" 2>/dev/null || true
trap - EXIT

echo "6. Matched Transformers baseline (offline + c=1,2,4,8 serving)"
"${BENCH}" run --backend transformers --model "${MODEL}" --model-revision "${REVISION}" \
  --precision float16 --prompt-tokens 64 --max-new-tokens 64 \
  --runs 5 --warmup-runs 1 --seed 42 --ignore-eos \
  --output "${OUT_DIR}/transformers_offline_fp16.json" \
  --output-csv "${OUT_DIR}/transformers_offline_fp16_runs.csv"

"${PY}" "${OUT_DIR}/run_transformers_serving.py"

echo "7. Generate CSV summaries, SVG charts, and run full test suite"
"${PY}" "${OUT_DIR}/generate_artifacts.py"
.validation_envs/vllm/bin/pytest -v tests/
