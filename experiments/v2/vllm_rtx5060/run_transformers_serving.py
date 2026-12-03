#!/usr/bin/env python3
"""Run matched Transformers closed-loop serving sweep (c=1,2,4,8; 100 reqs each) on RTX 5060."""
from __future__ import annotations

import asyncio
from pathlib import Path

from llm_bench.result import (
    export_serving_requests_csv,
    export_telemetry_csv,
    save_json,
)
from llm_bench.serving.local_server import LocalOpenAIServer
from llm_bench.serving.runner import run_serving_benchmark_async
from llm_bench.serving.workload import ServingWorkloadConfig

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
OUT_DIR = Path("experiments/v2/vllm_rtx5060")


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    server = LocalOpenAIServer(
        mode="transformers",
        model_name=MODEL,
        model_revision=REVISION,
        precision="float16",
        host="127.0.0.1",
        port=0,
    )
    await server.start()
    print(f"Started LocalOpenAIServer (Transformers FP16) at {server.url}", flush=True)
    try:
        for conc in [1, 2, 4, 8]:
            print(f"=== Running Transformers serving closed-loop c={conc} (n=100) ===", flush=True)
            cfg = ServingWorkloadConfig(
                endpoint=server.url,
                model=MODEL,
                backend="transformers",
                mode="closed-loop",
                concurrency=conc,
                num_requests=100,
                prompt_tokens=32,
                max_new_tokens=32,
                ignore_eos=True,
                stream=True,
                timeout_s=120.0,
                seed=42,
                enable_telemetry=True,
                telemetry_interval_s=0.1,
            )
            res = await run_serving_benchmark_async(cfg)
            s = res.serving_summary
            assert s is not None
            base = OUT_DIR / f"serve_transformers_c{conc}"
            save_json(res, f"{base}.json")
            export_serving_requests_csv(res, f"{base}_requests.csv")
            export_telemetry_csv(res, f"{base}_telemetry.csv")
            p50 = s.e2e_latency_s.median if s.e2e_latency_s else 0.0
            p95 = (s.e2e_latency_s.p95 or 0.0) if s.e2e_latency_s else 0.0
            p99 = (s.e2e_latency_s.p99 or 0.0) if s.e2e_latency_s else 0.0
            ttft = (s.client_ttft_s.mean * 1000.0) if s.client_ttft_s else 0.0
            print(
                f"  c={conc}: ok={s.successful_requests}/{s.total_requests} "
                f"compliant={s.compliant_requests}/{s.successful_requests} "
                f"req/s={s.request_throughput_req_s:.2f} "
                f"tok/s={s.aggregate_output_token_throughput_tok_s:.2f} "
                f"TTFT={ttft:.2f}ms P50={p50:.3f}s P95={p95:.3f}s P99={p99:.3f}s",
                flush=True,
            )
    finally:
        await server.stop()
        print("Stopped LocalOpenAIServer.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
