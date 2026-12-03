#!/usr/bin/env python3
"""Generate CSV summaries, SVG charts, and experiment manifest from RTX 5060 raw JSON artifacts."""
from __future__ import annotations

import json
from pathlib import Path

from llm_bench.charts import save_line_chart_svg, save_telemetry_timeline_svg
from llm_bench.result import export_v2_comparison_csv, load_result_any

OUT = Path("experiments/v2/vllm_rtx5060")
CHARTS = OUT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

vllm_c = [load_result_any(str(OUT / f"serve_vllm_c{c}.json")) for c in (1, 2, 4, 8)]
tf_c = [load_result_any(str(OUT / f"serve_transformers_c{c}.json")) for c in (1, 2, 4, 8)]
vllm_open = [
    load_result_any(str(OUT / f))
    for f in (
        "serve_vllm_open_poisson_r15.json",
        "serve_vllm_open_poisson_r40.json",
        "serve_vllm_open_poisson_r60.json",
        "serve_vllm_open_poisson_r150_overload.json",
    )
]
offline_pair = [
    load_result_any(str(OUT / "vllm_offline_fp16.json")),
    load_result_any(str(OUT / "transformers_offline_fp16.json")),
]

# 1. Consolidated CSVs
export_v2_comparison_csv(vllm_c, str(OUT / "vllm_serving_sweep.csv"))
export_v2_comparison_csv(vllm_open, str(OUT / "vllm_open_loop_summary.csv"))
export_v2_comparison_csv(vllm_c + tf_c, str(OUT / "rtx5060_cross_backend_serving.csv"))
export_v2_comparison_csv(offline_pair, str(OUT / "rtx5060_cross_backend_offline.csv"))

concs = [1.0, 2.0, 4.0, 8.0]

# 2. Chart 1: vLLM Throughput vs Concurrency
save_line_chart_svg(
    output_path=str(CHARTS / "vllm_throughput_vs_concurrency.svg"),
    title="vLLM 0.34.0 Closed-Loop Throughput vs. Concurrency (RTX 5060, 32/32 FP16)",
    x_label="Concurrency (Virtual Users)",
    y_label="Aggregate Output Throughput (tok/s)",
    series=[
        {"label": "vLLM Aggregate tok/s", "x": concs, "y": [r.serving_summary.aggregate_output_token_throughput_tok_s for r in vllm_c]},
    ],
)

# 3. Chart 2: vLLM Tail Latency vs Concurrency
save_line_chart_svg(
    output_path=str(CHARTS / "vllm_tail_latency_vs_concurrency.svg"),
    title="vLLM 0.34.0 Closed-Loop E2E Latency vs. Concurrency (RTX 5060)",
    x_label="Concurrency (Virtual Users)",
    y_label="E2E Latency (s)",
    series=[
        {"label": "P50 Latency (s)", "x": concs, "y": [r.serving_summary.e2e_latency_s.median for r in vllm_c]},
        {"label": "P95 Latency (s)", "x": concs, "y": [r.serving_summary.e2e_latency_s.p95 or 0.0 for r in vllm_c]},
        {"label": "P99 Latency (s)", "x": concs, "y": [r.serving_summary.e2e_latency_s.p99 or 0.0 for r in vllm_c]},
    ],
)

# 4. Chart 3: TTFT Comparison (Transformers vs vLLM)
save_line_chart_svg(
    output_path=str(CHARTS / "rtx5060_ttft_comparison.svg"),
    title="Same-GPU Client TTFT: Transformers vs. vLLM (RTX 5060, 32/32 FP16)",
    x_label="Concurrency (Virtual Users)",
    y_label="Mean Client TTFT (ms)",
    series=[
        {"label": "Transformers (LocalOpenAIServer)", "x": concs, "y": [r.serving_summary.client_ttft_s.mean * 1000.0 for r in tf_c]},
        {"label": "vLLM 0.34.0 (vllm serve)", "x": concs, "y": [r.serving_summary.client_ttft_s.mean * 1000.0 for r in vllm_c]},
    ],
)

# 5. Chart 4: Transformers vs vLLM Throughput
save_line_chart_svg(
    output_path=str(CHARTS / "rtx5060_transformers_vs_vllm_throughput.svg"),
    title="Same-GPU Output Throughput: Transformers vs. vLLM (RTX 5060, 32/32 FP16)",
    x_label="Concurrency (Virtual Users)",
    y_label="Aggregate Output Throughput (tok/s)",
    series=[
        {"label": "vLLM 0.34.0 (Continuous Batching)", "x": concs, "y": [r.serving_summary.aggregate_output_token_throughput_tok_s for r in vllm_c]},
        {"label": "Transformers (Serialized GPU Lock)", "x": concs, "y": [r.serving_summary.aggregate_output_token_throughput_tok_s for r in tf_c]},
    ],
)

# 6. Chart 5: Open-Loop Arrival Rate vs Achieved Throughput
rates = [15.0, 40.0, 60.0, 150.0]
save_line_chart_svg(
    output_path=str(CHARTS / "vllm_open_loop_throughput.svg"),
    title="vLLM Open-Loop Poisson Arrival Rate vs. Achieved Throughput (RTX 5060)",
    x_label="Target Poisson Arrival Rate (req/s)",
    y_label="Achieved Throughput (req/s)",
    series=[
        {"label": "Achieved Request Throughput (req/s)", "x": rates, "y": [r.serving_summary.request_throughput_req_s for r in vllm_open]},
    ],
)

# 7. Chart 6: Open-Loop Overload Drop Rate & Queue Delay
save_line_chart_svg(
    output_path=str(CHARTS / "vllm_open_loop_overload_queue.svg"),
    title="vLLM Open-Loop Overload Drops & Queue Delay vs. Arrival Rate (RTX 5060)",
    x_label="Target Poisson Arrival Rate (req/s)",
    y_label="Dropped Requests (%) / Max Queue Delay (ms)",
    series=[
        {"label": "Dropped Requests (%)", "x": rates, "y": [100.0 * r.serving_summary.dropped_requests / r.serving_summary.total_requests for r in vllm_open]},
        {"label": "Max Queue Delay (ms)", "x": rates, "y": [(r.serving_summary.queue_delay_s.max * 1000.0) if r.serving_summary.queue_delay_s else 0.0 for r in vllm_open]},
    ],
)

# 8. Telemetry Timelines (vLLM c=8 & Transformers c=8)
for label, res, fname in [
    ("vLLM c=8 (RTX 5060)", vllm_c[-1], "vllm_c8_telemetry.svg"),
    ("Transformers c=8 (RTX 5060)", tf_c[-1], "transformers_c8_telemetry.svg"),
]:
    if res.telemetry and res.telemetry.samples:
        s = res.telemetry.samples
        save_telemetry_timeline_svg(
            output_path=str(CHARTS / fname),
            title=f"GPU Telemetry Timeline — {label}",
            elapsed_s=[x.elapsed_s for x in s],
            gpu_mem_mib=[x.gpu_memory_used_mib for x in s],
            gpu_util_pct=[x.gpu_util_percent for x in s],
            gpu_power_w=[x.gpu_power_watts for x in s],
            gpu_temp_c=[x.gpu_temp_c for x in s],
        )

# 9. Print exact numeric summary table + write experiment_manifest.json
def tel_summary(r):
    t = r.telemetry
    if not t:
        return {}
    return {
        "samples": t.sample_count,
        "gpu_util_mean_pct": round(t.gpu_util_percent_stats["mean"], 1) if t.gpu_util_percent_stats else None,
        "gpu_util_max_pct": round(t.gpu_util_percent_stats["max"], 1) if t.gpu_util_percent_stats else None,
        "vram_max_mib": round(t.gpu_memory_used_mib_stats["max"], 1) if t.gpu_memory_used_mib_stats else None,
        "power_mean_w": round(t.gpu_power_watts_stats["mean"], 1) if t.gpu_power_watts_stats else None,
        "power_max_w": round(t.gpu_power_watts_stats["max"], 1) if t.gpu_power_watts_stats else None,
        "temp_max_c": round(t.gpu_temp_c_stats["max"], 1) if t.gpu_temp_c_stats else None,
    }

manifest = {
    "hardware": {
        "gpu": "NVIDIA GeForce RTX 5060 Laptop GPU",
        "architecture": "Blackwell (sm_120, compute capability 12.0)",
        "vram_total_mib": 8151,
        "windows_driver": "591.91",
        "driver_cuda_compat": "13.1",
        "os": "Ubuntu 24.04.5 LTS (WSL2, Linux 6.18.58.1-microsoft-standard-WSL2)",
        "cpu": "13th Gen Intel(R) Core(TM) i5-13450HX",
        "wsl_ram_gib": 23.28,
    },
    "software": {
        "python": "3.12.16",
        "vllm": "0.34.0",
        "torch": "2.14.0+cu130",
        "torchaudio": "2.11.0+cu130",
        "torchvision": "0.29.0+cu130",
        "flashinfer_python": "0.7.3",
        "nvidia_cutlass_dsl": "4.8.0",
        "transformers": "5.22.2",
        "tokenizers": "0.23.3",
        "triton": "3.8.0",
        "attention_backend": "FLASH_ATTN (FlashAttention v2)",
    },
    "model": {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "resolved_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "precision": "float16",
        "max_model_len": 2048,
        "vllm_gpu_memory_utilization": 0.60,
    },
    "telemetry_summary": {
        "vllm_closed_loop": {f"c={c}": tel_summary(r) for c, r in zip((1, 2, 4, 8), vllm_c)},
        "transformers_closed_loop": {f"c={c}": tel_summary(r) for c, r in zip((1, 2, 4, 8), tf_c)},
        "vllm_open_loop": {f"r={rate}": tel_summary(r) for rate, r in zip((15, 40, 60, 150), vllm_open)},
    },
}
(OUT / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

print("Generated CSVs, 8 SVG charts, and experiment_manifest.json.")
print(json.dumps(manifest["telemetry_summary"], indent=2))
for name, group in [("vLLM closed-loop", vllm_c), ("Transformers closed-loop", tf_c), ("vLLM open-loop", vllm_open)]:
    print(f"\n=== {name} ===")
    for r in group:
        s = r.serving_summary
        c_or_r = r.workload.get("concurrency") if r.workload.get("mode") == "closed-loop" else f"r={r.workload.get('arrival_rate')}"
        print(
            f"  {c_or_r}: ok={s.successful_requests}/{s.total_requests} drop={s.dropped_requests} "
            f"comp={s.compliant_requests}/{s.successful_requests} tok={s.total_output_tokens} "
            f"req/s={s.request_throughput_req_s:.2f} tok/s={s.aggregate_output_token_throughput_tok_s:.2f} "
            f"TTFT={s.client_ttft_s.mean*1000:.2f}ms TPOT={(s.tpot_ms.mean if s.tpot_ms else 0):.2f}ms "
            f"P50={s.e2e_latency_s.median:.3f}s P90={(s.e2e_latency_s.p90 or 0):.3f}s "
            f"P95={(s.e2e_latency_s.p95 or 0):.3f}s P99={(s.e2e_latency_s.p99 or 0):.3f}s"
        )
