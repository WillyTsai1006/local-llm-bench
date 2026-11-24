# Architecture & Design: Local LLM Bench (v1.0 & v2.0)

## 1. Architectural Philosophy

The architecture of `local-llm-bench` adheres to five core engineering principles:

1. **Separation of Concerns:** Benchmark harness logic must remain completely decoupled from inference backend runtimes, telemetry sampling, workload generation, and result serialization.
2. **Defensible Measurement Science:** Timers must measure strictly what they claim. CUDA asynchronous queues, host-to-device transfers, and telemetry polling overhead must never contaminate latency or throughput calculations.
3. **Graceful Degradation & Capability Detection:** If a backend or hardware feature (e.g., PagedAttention, FP8, NVML power readings) is unavailable, the system detects capability gracefully rather than failing catastrophically.
4. **Data Contract Immutability:** Benchmark results are saved according to strictly versioned schemas with full environment provenance, ensuring that benchmarks run months apart remain comparable.
5. **No Overhead Timing Loops:** Instrumentation inside the inner token decoding loop must not introduce host overhead that artificially suppresses measured tokens/second.

---

## 2. System Architecture & Module Boundaries

```
src/llm_bench/
├── cli.py                     # CLI entry points (typer commands)
├── config.py                  # Pydantic benchmark, workload, and backend configs
├── schemas.py                 # Pydantic Result schemas (v1.0 and v2.0 contracts)
│
├── backends/                  # Pluggable inference backends
│   ├── base.py                # BaseInferenceBackend (ABC)
│   ├── transformers.py        # Hugging Face Transformers runtime
│   ├── vllm.py                # vLLM runtime wrapper
│   └── llamacpp.py            # llama.cpp (llama-cpp-python / HTTP) wrapper
│
├── core/                      # Benchmarking orchestration
│   ├── offline.py             # Single-process offline loop (warmup, repeated, sync)
│   ├── serving.py             # HTTP streaming client load generator
│   └── workload.py            # Dataset & synthetic prompt/length generators
│
├── telemetry/                 # System and GPU instrumentation
│   ├── monitor.py             # TelemetryCoordinator & Background Sampler
│   ├── nvml.py                # Pure NVML GPU metrics (VRAM, Power, Temp, Util)
│   └── host.py                # psutil CPU and RAM metrics
│
├── analysis/                  # Statistical calculations and comparisons
│   ├── metrics.py             # Throughput, TTFT, TPOT, ITL, Percentiles
│   └── comparator.py          # Cross-model & cross-backend comparison engine
│
└── export/                    # Results storage and reporting
    ├── serializer.py          # JSON / CSV file writer
    └── reporter.py            # Rich terminal tables & visual summaries
```

---

## 3. Detailed Component Designs

### 3.1. Backend Abstraction Layer (`backends/`)
Every backend implements the `BaseInferenceBackend` abstract class:

```python
class BaseInferenceBackend(ABC):
    @abstractmethod
    def initialize(self, config: BackendConfig) -> None:
        """Initialize engine, allocate static buffers or start subprocesses."""
        pass

    @abstractmethod
    def load_model(self, model_name_or_path: str, **kwargs) -> ModelMetadata:
        """Load model weights and report metadata (parameter count, architecture)."""
        pass

    @abstractmethod
    def generate(self, request: GenerateRequest) -> GenerateResponse:
        """Execute synchronous or token-yielded inference."""
        pass

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        """Report supported precisions, batching mechanisms, and features."""
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Release GPU memory and terminate server processes."""
        pass
```

### 3.2. Telemetry Subsystem (`telemetry/`)
To eliminate timing interference:
- Telemetry sampling runs in a dedicated thread or process.
- The sampling loop operates at 100ms or 10ms intervals, storing samples in a lock-free queue or ring buffer.
- When an inference run starts, the harness records start/end timestamps ($t_{start}, t_{end}$).
- Telemetry metrics are sliced post-hoc using the precise interval $[t_{start}, t_{end}]$, completely isolating measurement timing from NVML IPC calls.

### 3.3. Workload Generation Subsystem (`core/workload.py`)
Provides deterministic workload inputs:
- **Fixed Synthetic:** Exact prompt length synthesized via tokenizer token repeats (e.g., precisely 128 prompt tokens followed by request for 64 tokens).
- **ShareGPT / Real-world Trace:** Replays realistic chat interactions with distributed input and output token lengths.
- **Controlled Arrival Schedules:**
  - *Constant:* Uniform arrival rate.
  - *Poisson:* Exponential inter-arrival times modeling independent web clients.
  - *Bursty / Spike:* Simulates sudden step load.

### 3.4. Serving Benchmark Engine (`core/serving.py`)
Uses `httpx` or `aiohttp` for asynchronous HTTP/1.1 or HTTP/2 client connections:
- Connects to an OpenAI-compatible `/v1/chat/completions` endpoint with `stream=True`.
- Parses SSE lines (`data: {...}`).
- Tracks:
  - $T_{req\_sent}$: Time byte written to socket.
  - $T_{first\_chunk}$: Time first token chunk parsed.
  - $T_{chunk\_i}$: Time intermediate token chunks received.
  - $T_{response\_complete}$: Time `[DONE]` received.
- Computes per-request metrics:
  - TTFT = $T_{first\_chunk} - T_{req\_sent}$
  - TPOT = $(T_{response\_complete} - T_{first\_chunk}) / (Tokens - 1)$
  - ITL = list of $(T_k - T_{k-1})$
  - Total Request Latency = $T_{response\_complete} - T_{req\_sent}$
