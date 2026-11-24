# Changelog

All notable changes to `local-llm-bench` will be documented in this file.

## [1.0.0] - 2026-11-25

### Added
- **Core Architecture & Engine:**
  - Pluggable backend interface (`BaseInferenceBackend`) with capability reporting, cleanly separating harness logic from inference engines.
  - Full Hugging Face Transformers backend (`TransformersBackend`) with offline mode enforcement (`--local-files-only`), custom precision (`float16`, `bfloat16`, `float32`), and device targeting.
  - Formal Pydantic versioned result schema contract `BenchmarkResultV1` (`schema_version: "1.0.0"`) with full experiment provenance (git commit, system hardware, software versions, run metadata).
  - Explicit EOS policies: fixed-length generation (`--ignore-eos`) and natural completion (`--natural-eos`).
  - Synthetic controlled prompt token length generation via `--prompt-tokens`.
  - Comprehensive metrics: Time to First Token (TTFT), Decode Latency, End-to-End Latency, Decode Throughput, End-to-End Token Throughput, and Time Per Output Token (TPOT).
  - Graceful edge-case handling for 0 and 1 output tokens (reporting `None` rather than fabricated values).
  - Dual memory tracking: PyTorch Peak Allocated/Reserved GiB and NVML sampled peak device memory GiB with baseline tracking.
- **CLI Commands:**
  - `llm-bench system`: Environment inspection (OS, CPU, Host RAM, Python, PyTorch, CUDA, Driver, GPU name, compute capability, VRAM in GiB).
  - `llm-bench run`: Single-GPU inference benchmark supporting warm-up runs, JSON export (`--output`), and CSV run logging (`--output-csv`).
  - `llm-bench sweep`: Grid sweep over prompt sequence lengths and output sequence lengths with summary table and CSV export.
  - `llm-bench compare`: Multi-model and multi-run comparison across JSON result files with tabular reporting and CSV export.
- **Testing & Quality Assurance:**
  - Comprehensive pytest suite covering config validation, metric formulas, statistical aggregations, schema serialization round-trips, CLI commands, and GPU integration checks.
- **Empirical Validation & Documentation:**
  - Real-world GPU benchmarks on NVIDIA GeForce GTX 1650 Max-Q (4 GiB VRAM) validating sequence length sweeps, telemetry overhead (< 1%), and FP16 vs. BF16 performance differences.
  - Complete architecture, specification, methodology, and hardware feasibility documentation in `docs/`.
