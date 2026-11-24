# Quality Assurance & Test Plan: Local LLM Bench

## 1. Test Strategy Overview

The testing strategy ensures metric precision, architectural decoupling, and cross-platform reliability without demanding excessive GPU compute during CI/CD.

```
                     +---------------------------------------+
                     |          End-to-End Tests             |
                     |  - Full CLI runs with real/tiny model |
                     |  - Export validation (JSON & CSV)     |
                     +---------------------------------------+
                                        ^
                                        |
                     +---------------------------------------+
                     |         Integration Tests             |
                     |  - Mock GPU & NVML metrics pipeline   |
                     |  - Subprocess HTTP serving client     |
                     +---------------------------------------+
                                        ^
                                        |
                     +---------------------------------------+
                     |            Unit Tests                 |
                     |  - Mathematical & statistical logic   |
                     |  - Pydantic schema validation         |
                     |  - Workload generators                |
                     +---------------------------------------+
```

---

## 2. Test Suites & Coverage Targets

### 2.1. Unit Tests (`tests/unit/`)
- `test_metrics.py`:
  - `calculate_throughput(tokens, seconds)`: Exact values, division by zero handling.
  - `summarize(values)`: Mean, median, min, max, standard deviation with $N \ge 1$.
  - `calculate_tpot(decode_latency, tokens)`: Exact ms/token calculation.
  - `calculate_percentiles(values, [50, 90, 95, 99])`: Correct interpolation.
- `test_schemas.py`:
  - Validates `BenchmarkResultV1` and `BenchmarkResultV2` serialization and deserialization.
  - Enforces schema version tags (`schema_version: "1.0.0"`).
  - Rejects malformed JSON results.
- `test_workload.py`:
  - Validates synthetic prompt generators for exact token counts.
  - Validates arrival schedule distributions (Poisson, constant rate).

### 2.2. Integration & Mock Tests (`tests/integration/`)
- `test_nvml_monitor.py`:
  - Tests `NvmlMemoryMonitor` start, sample, and stop lifecycle.
  - Fallback testing when NVML is simulated or GPU is absent.
- `test_result_export.py`:
  - Tests `save_json` and `save_csv` with temporary directories.
  - Verifies directory auto-creation (`parents=True, exist_ok=True`).
- `test_serving_client.py`:
  - Uses `pytest-mock` or `respx` / `aioresponses` to simulate an OpenAI `/v1/chat/completions` SSE stream.
  - Validates TTFT, ITL, and total latency calculation from chunk arrivals.

### 2.3. End-to-End Smoke Tests (`tests/e2e/`)
- `test_cli_smoke.py`:
  - Runs `llm-bench system` via Typer `CliRunner` and asserts exit code 0.
  - Runs `llm-bench run --model Qwen/Qwen2.5-0.5B --runs 1 --warmup-runs 0 --max-new-tokens 8` (guarded by `@pytest.mark.gpu`).
  - Asserts output JSON structure matches schema.

---

## 3. Test Automation & Quality Gates

### 3.1. Quality Gate Matrix
Before any version tag or release is cut:

| Quality Gate | Tool / Command | Success Criteria |
| :--- | :--- | :--- |
| **Linting & Formatting** | `ruff check .` / `black --check .` | 0 errors, 0 warnings |
| **Type Checking** | `mypy src/` | Clean typing across all public APIs |
| **Unit Test Suite** | `pytest tests/unit/` | 100% pass rate in < 5 seconds |
| **Integration Suite** | `pytest tests/integration/` | 100% pass rate |
| **Hardware Smoke** | `pytest tests/e2e/ -m gpu` | Passes on local GTX 1650 Max-Q |
| **Schema Validation** | Automated schema validator | Sample JSON passes Pydantic model check |

### 3.2. Verification Commands
```bash
# Run all unit tests
.venv/bin/pytest tests/

# Run type check (when mypy configured)
.venv/bin/mypy src/llm_bench

# Run complete verification
.venv/bin/pytest -v
```
