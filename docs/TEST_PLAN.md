# Quality Assurance & Test Plan (v2.0.0)

## 1. Implemented Test Modules
- `tests/test_metrics.py`: Core throughput & summary stats.
- `tests/test_core.py`: Throughput/TPOT edge cases (`0` and negative inputs), R-7 percentiles, `BenchmarkConfig` validation, `BenchmarkResultV1` serialization round-trips.
- `tests/test_export_compare.py`: JSON round-trip, runs & summary CSV exports, comparison rendering.
- `tests/test_result.py`: Missing file, corrupt JSON, and Pydantic schema validation error handling.
- `tests/test_cli.py`: Typer CLI `system`, `--help` (all v1/v2 subcommands), and invalid argument rejection.
- `tests/test_v1_correctness.py`: Warm-up/cold exclusion, 0/1-token `None` semantics, exception-safe backend shutdown & NVML cleanup, YAML/JSON config loading, and `@pytest.mark.gpu` live CUDA token-ID parity (`batch=1` & `batch=2`) vs HF `model.generate()` plus KV-cache `get_seq_length()` verification.
- `tests/test_backends.py`: Registry discovery, `llm-bench backends` CLI, GGUF quantization inference, mocked `LlamaCppBackend` lifecycle, `VLLMBackend` compatibility checks, serving adapter payloads, and guarded `@pytest.mark.llamacpp` / `@pytest.mark.vllm` skips.
- `tests/test_serving.py`: `SSEParser` partial feeds/usage/malformed JSON, dataset workload generation, streaming vs non-streaming closed-loop, single-token streaming (`tpot_ms is None`), open-loop `constant` determinism & seeded `poisson` overload drops, HTTP 429/500/timeout error classification, cancellation cleanup without leaked tasks, and `@pytest.mark.gpu` end-to-end live GPU streaming server + telemetry.
- `tests/test_telemetry.py`: `--remote` telemetry guard (`disabled_remote_server`), per-sensor unsupported fallbacks, and exception-safe thread shutdown.
- `tests/test_migration_charts.py`: `v1 -> v2` migration, cross-mode incompatibility warnings, v2 CSV exports, SVG line/bar/telemetry charts, and `llm-bench plot` CLI.

## 2. Verification Results
Executed `.venv/bin/pytest -v tests/`:
- **45 passed, 2 skipped, 0 failed** (`test_llamacpp_real_execution` and `test_vllm_real_execution` skipped with explicit blocker messages).
