import asyncio
import csv
import json
from pathlib import Path

from llm_bench.result import export_serving_requests_csv, export_telemetry_csv, export_v2_comparison_csv, save_json
from llm_bench.serving.local_server import LocalOpenAIServer
from llm_bench.serving.runner import run_serving_benchmark_async
from llm_bench.serving.workload import ServingWorkloadConfig


async def main() -> None:
    out_dir = Path("experiments/v2/serving")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = Path("experiments/v2/configs")
    cfg_dir.mkdir(parents=True, exist_ok=True)

    srv = LocalOpenAIServer(
        mode="transformers",
        model_name="Qwen/Qwen2.5-0.5B",
        precision="float16",
    )
    await srv.start()
    print(f"Started local GPU OpenAI server at {srv.url}")

    all_results = []
    try:
        # Warm up GPU server once before timed serving experiments
        warmup_cfg = ServingWorkloadConfig(
            endpoint=srv.url,
            model="Qwen/Qwen2.5-0.5B",
            backend="transformers",
            mode="closed-loop",
            concurrency=1,
            num_requests=2,
            prompt_tokens=16,
            max_new_tokens=8,
            stream=True,
            enable_telemetry=False,
        )
        await run_serving_benchmark_async(warmup_cfg)

        # 1. Closed-loop concurrency sweep (100 requests per concurrency level for P99 rigor)
        for conc in [1, 2, 4]:
            cfg = ServingWorkloadConfig(
                endpoint=srv.url,
                model="Qwen/Qwen2.5-0.5B",
                backend="transformers",
                mode="closed-loop",
                concurrency=conc,
                num_requests=100,
                prompt_tokens=16,
                max_new_tokens=8,
                stream=True,
                timeout_s=60.0,
                seed=42,
                ignore_eos=True,
                is_remote=False,
                telemetry_interval_s=0.1,
                enable_telemetry=True,
            )
            (cfg_dir / f"serving_closed_c{conc}.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
            res = await run_serving_benchmark_async(cfg)
            all_results.append(res)
            save_json(res, str(out_dir / f"closed_c{conc}.json"))
            export_serving_requests_csv(res, str(out_dir / f"closed_c{conc}_requests.csv"))
            export_telemetry_csv(res, str(out_dir / f"closed_c{conc}_telemetry.csv"))
            s = res.serving_summary
            print(
                f"[closed c={conc}] ok={s.successful_requests}/{s.total_requests} "
                f"req/s={s.request_throughput_req_s:.2f} tok/s={s.aggregate_output_token_throughput_tok_s:.2f} "
                f"p50={s.e2e_latency_s.median:.3f}s p95={s.e2e_latency_s.p95:.3f}s p99={s.e2e_latency_s.p99:.3f}s"
            )

        # 2. Open-loop arrival rate sweep (Poisson arrivals, bounded max_pending=4)
        for rate in [1.0, 3.0, 6.0]:
            cfg = ServingWorkloadConfig(
                endpoint=srv.url,
                model="Qwen/Qwen2.5-0.5B",
                backend="transformers",
                mode="open-loop",
                arrival_rate=rate,
                arrival_pattern="poisson",
                max_pending=4,
                num_requests=30,
                prompt_tokens=16,
                max_new_tokens=8,
                stream=True,
                timeout_s=60.0,
                seed=42,
                ignore_eos=True,
                is_remote=False,
                telemetry_interval_s=0.1,
                enable_telemetry=True,
            )
            (cfg_dir / f"serving_open_r{rate}.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
            res = await run_serving_benchmark_async(cfg)
            all_results.append(res)
            save_json(res, str(out_dir / f"open_r{rate}.json"))
            export_serving_requests_csv(res, str(out_dir / f"open_r{rate}_requests.csv"))
            export_telemetry_csv(res, str(out_dir / f"open_r{rate}_telemetry.csv"))
            s = res.serving_summary
            q_mean_ms = (s.queue_delay_s.mean * 1000.0) if s.queue_delay_s else 0.0
            print(
                f"[open r={rate}] ok={s.successful_requests}/{s.total_requests} dropped={s.dropped_requests} "
                f"req/s={s.request_throughput_req_s:.2f} q_delay_mean={q_mean_ms:.2f}ms "
                f"p95={(s.e2e_latency_s.p95 if s.e2e_latency_s else 0):.3f}s"
            )

        export_v2_comparison_csv(all_results, str(out_dir / "serving_summary.csv"))
    finally:
        await srv.stop()


if __name__ == "__main__":
    asyncio.run(main())
