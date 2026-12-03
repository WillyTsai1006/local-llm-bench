# Benchmark Methodology & Metric Definitions

## 1. Offline vs. Serving Measurement Boundaries

### 1.1. Offline Engine Boundaries (`TransformersBackend`)
- Prompt tokenization and host-to-device transfer occur before `T_start`.
- `torch.cuda.synchronize()` before `T_start`, after first-token argmax/sampling (`T_first_token`), and after the decode loop (`T_end`).
- **Engine TTFT:** $T_{\text{first\_token}} - T_{\text{start}}$.
- **Decode Latency:** $T_{\text{end}} - T_{\text{first\_token}}$ (undefined / `None` if `generated_tokens < 2`).
- **Decode Throughput (tok/s):** $\frac{\text{batch\_size} \times (N_{\text{generated}} - 1)}{T_{\text{decode}}}$ when $N_{\text{generated}} \ge 2$, else `None`.
- **E2E Throughput (tok/s):** $\frac{\text{batch\_size} \times N_{\text{generated}}}{T_{\text{e2e}}}$ when $N_{\text{generated}} \ge 1$, else `None`.
- **TPOT (ms/token):** $\frac{T_{\text{decode}}}{N_{\text{generated}} - 1} \times 1000$ when $N_{\text{generated}} \ge 2$, else `None`.
- **Cold & Warm-up Isolation:** Run 0 (`is_cold=True`) measures `first_inference_latency_s`; warm-up runs (`is_warmup=True`) are excluded from summary statistics; only measured runs contribute to `SummaryStats`.

### 1.2. HTTP Serving Boundaries (`serve-bench`)
- **Queue Delay (`queue_delay_s`):** `actual_submit_s - scheduled_submit_s` in open-loop arrival schedules.
- **First Chunk Latency (`first_chunk_latency_s`):** Elapsed time from HTTP POST dispatch until the first non-comment SSE chunk arrives.
- **Client-Observed TTFT (`client_ttft_s`):** Elapsed time from HTTP POST dispatch until the first non-empty text delta chunk arrives (distinct from offline engine TTFT because it includes HTTP transport, server queuing, and serialization).
- **Inter-Chunk Latency (`inter_chunk_latency_ms`):** Delta between consecutive non-empty SSE data chunks ($t_i - t_{i-1}$). Explicitly labeled as inter-chunk latency rather than inter-token latency unless 1:1 token-per-chunk delivery is known.
- **Token Accounting:** Uses server-reported `usage.completion_tokens` (`token_count_source="usage"`) when provided, falling back to chunk count (`estimated_chunks`) with an explicit warning if absent.
- **Overload & Error Tracking:** Failed, timed-out, and queue-dropped (`dropped_overload`) requests are preserved in `requests` and `errors` and reflected in `success_rate`, `failure_rate`, and `timeout_rate`.

---

## 2. Statistical & Percentile Definitions

Percentiles (`P50/median`, `P90`, `P95`, `P99`) are computed in `llm_bench.metrics.calculate_percentile` using linear interpolation across sorted valid values (`k = (n - 1) * p / 100`, matching NumPy / Hyndman-Fan R-7):
- When `successful_requests < 20`, a warning is emitted that both P95 and P99 are statistically weak.
- When `successful_requests < 100`, a warning is emitted that P99 has high sampling variance.

---

## 3. Binary Memory Units & Telemetry Scope

- Memory values computed by dividing bytes by $1024^2$ or $1024^3$ are labeled strictly as **MiB** and **GiB**.
- **PyTorch Peak Allocated / Reserved (GiB):** Process-level CUDA caching allocator high-water marks.
- **NVML Sampled Peak Device Memory (GiB):** Device-wide physical VRAM used across all processes on GPU 0 (including display/compositor overhead).
- **Remote Server Guard:** When benchmarking a remote HTTP server (`--remote`), local GPU/host telemetry is disabled (`telemetry_scope="disabled_remote_server"`).
