# Engineering Specifications: Local LLM Bench v1.0.0 and v2.0.0

## 1. Result Contracts

### 1.1. `BenchmarkResultV1` (`schema_version: "1.0.0"`)
Top-level fields:
- `schema_version`: `"1.0.0"`
- `metadata`: `benchmark_id`, `timestamp_utc`, `git_commit`, `command`, `tool_version`, `resolved_model_revision`, `resolved_tokenizer_revision`, `max_position_embeddings`
- `system`: `python_version`, `torch_version`, `cuda_available`, `cuda_runtime`, `driver_version`, `gpu_name`, `gpu_compute_capability`, `vram_total_gib`, `cpu_model`, `host_ram_gib`, `dependency_versions`
- `config`: serialized `BenchmarkConfig` (`model`, `precision`, `batch_size`, `prompt_tokens`, `max_new_tokens`, `ignore_eos`, `seed`, `runs`, `warmup_runs`, `local_files_only`, `telemetry_interval`, `enable_telemetry`)
- `summary`: `first_inference_latency_s`, `model_load_latency_s`, `e2e_latency_s`, `ttft_s`, `decode_latency_s`, `decode_throughput_tok_s`, `e2e_throughput_tok_s`, `tpot_ms`, `pytorch_peak_allocated_gib`, `pytorch_peak_reserved_gib`, `nvml_peak_used_gib`, `nvml_baseline_used_gib`, `nvml_delta_used_gib`
- `runs`: raw `SingleRunMetric` list (explicitly flagging `is_cold` and `is_warmup`)
- `output`: `sample_generated_text`

### 1.2. `BenchmarkResultV2` (`schema_version: "2.0.0"`)
Supports both `mode: "offline"` (including migrated v1 results via `migrate_v1_to_v2`) and `mode: "serving"`:
- `schema_version`: `"2.0.0"`
- `mode`: `"offline"` | `"serving"`
- `metadata`: `ExperimentMetadata`
- `backend`: `BackendInfo` (`name`, `version`, `capabilities`)
- `system`: `SystemInfo`
- `workload`: serialized `BenchmarkConfig` or `ServingWorkloadConfig`
- `offline_summary`: `BenchmarkSummary | None`
- `serving_summary`: `ServingSummary | None` (`total_requests`, `successful_requests`, `failed_requests`, `timeout_requests`, `dropped_requests`, `success_rate`, `failure_rate`, `timeout_rate`, `total_wall_time_s`, `request_throughput_req_s`, `aggregate_output_token_throughput_tok_s`, `aggregate_input_token_throughput_tok_s`, `e2e_latency_s`, `client_ttft_s`, `first_chunk_latency_s`, `tpot_ms`, `inter_chunk_latency_ms`, `queue_delay_s`, `percentile_method: "linear_interpolation_r7"`)
- `runs`: `list[SingleRunMetric]` (offline)
- `requests`: `list[RequestMetric]` (serving)
- `errors`: `list[ErrorRecord]`
- `telemetry`: `TelemetrySummary | None` (`telemetry_scope`, `sampling_interval_s`, `sample_count`, `supported_sensors`, `unsupported_sensors`, per-sensor stats, `samples`)
- `warnings`: `list[str]` (comparability & tail-latency sample-size warnings)

## 2. CLI Commands (`llm-bench`)
- `system`: Hardware, driver, CUDA, CPU, and RAM inspection.
- `backends`: Registered backend installation status, supported modes/features, and hardware blockers.
- `run`: Single-GPU offline benchmark with `--config`, `--batch-size`, `--ignore-eos/--natural-eos`, `--output`, `--output-csv`.
- `sweep`: Input/output sequence-length sweep with summary CSV export.
- `compare`: Multi-file v1/v2 comparison with mismatch detection and CSV export.
- `serve-bench`: Async HTTP closed-loop/open-loop benchmark with SSE streaming, telemetry, request CSV, and telemetry CSV.
- `plot`: Render SVG GPU telemetry timeline from any v2 JSON result.
