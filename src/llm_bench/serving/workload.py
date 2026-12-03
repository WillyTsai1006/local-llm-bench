from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx2
from pydantic import BaseModel, Field

from llm_bench.backends.base import BaseServingAdapter
from llm_bench.serving.client import RequestMetric, send_serving_request


@dataclass
class WorkloadItem:
    prompt: str
    prompt_tokens_est: int
    max_tokens: int


class ServingWorkloadConfig(BaseModel):
    endpoint: str = Field(..., description="Base HTTP URL of OpenAI-compatible inference server")
    model: str = Field(..., description="Model name passed to serving endpoint")
    backend: str = Field("openai", description="Serving adapter name (openai, vllm, llamacpp, transformers)")
    mode: Literal["closed-loop", "open-loop"] = Field("closed-loop")
    concurrency: int = Field(1, ge=1, description="Number of virtual users for closed-loop")
    arrival_rate: float = Field(1.0, gt=0.0, description="Requests/sec target for open-loop")
    arrival_pattern: Literal["constant", "poisson"] = Field("poisson")
    max_pending: int = Field(32, ge=1, description="Bounded pending requests for open-loop overload protection")
    num_requests: int = Field(20, ge=1, description="Total number of requests to issue")
    duration_s: float | None = Field(None, gt=0.0, description="Optional max duration cap in seconds")
    prompt_tokens: int = Field(32, ge=1, description="Target synthetic prompt token length")
    max_new_tokens: int = Field(32, ge=1, description="Target output token count")
    prompt_tokens_jitter: int = Field(0, ge=0, description="Optional +/- uniform jitter around prompt_tokens")
    output_tokens_jitter: int = Field(0, ge=0, description="Optional +/- uniform jitter around max_new_tokens")
    dataset_path: str | None = Field(None, description="Optional JSONL or TXT prompt dataset file")
    seed: int = Field(42, description="Deterministic RNG seed")
    stream: bool = Field(True, description="Use SSE streaming responses")
    timeout_s: float = Field(60.0, gt=0.0, description="Per-request HTTP timeout")
    ignore_eos: bool = Field(True, description="Send ignore_eos=True in payload where supported")
    is_remote: bool = Field(False, description="Mark true for remote endpoints (disables local GPU telemetry)")
    telemetry_interval_s: float = Field(0.1, gt=0.0)
    enable_telemetry: bool = Field(True)


def generate_workload_items(cfg: ServingWorkloadConfig) -> list[WorkloadItem]:
    rng = random.Random(cfg.seed)
    items: list[WorkloadItem] = []

    dataset_prompts: list[str] = []
    if cfg.dataset_path:
        p = Path(cfg.dataset_path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset file not found: {cfg.dataset_path}")
        if p.suffix.lower() == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if "prompt" in obj:
                        dataset_prompts.append(str(obj["prompt"]))
        else:
            dataset_prompts = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not dataset_prompts:
            raise ValueError(f"No prompts loaded from dataset: {cfg.dataset_path}")

    for i in range(cfg.num_requests):
        out_len = cfg.max_new_tokens
        if cfg.output_tokens_jitter > 0:
            out_len = max(1, out_len + rng.randint(-cfg.output_tokens_jitter, cfg.output_tokens_jitter))

        if dataset_prompts:
            prompt = dataset_prompts[i % len(dataset_prompts)]
            p_est = max(1, len(prompt.split()))
        else:
            p_len = cfg.prompt_tokens
            if cfg.prompt_tokens_jitter > 0:
                p_len = max(1, p_len + rng.randint(-cfg.prompt_tokens_jitter, cfg.prompt_tokens_jitter))
            # Construct predictable word sequence (~1 word per token approximation when server tokenizes)
            prompt = " ".join(["bench"] * p_len)
            p_est = p_len

        items.append(WorkloadItem(prompt=prompt, prompt_tokens_est=p_est, max_tokens=out_len))
    return items


async def run_closed_loop(
    cfg: ServingWorkloadConfig,
    items: list[WorkloadItem],
    adapter: BaseServingAdapter | None = None,
) -> tuple[list[RequestMetric], int, float]:
    """Closed-loop load generator: N virtual users issuing sequential requests."""
    results: list[RequestMetric] = []
    idx_lock = asyncio.Lock()
    next_idx = 0
    bench_t0 = time.perf_counter()

    limits = httpx2.Limits(max_connections=cfg.concurrency + 16, max_keepalive_connections=cfg.concurrency + 8)
    async with httpx2.AsyncClient(limits=limits) as client:
        async def _worker() -> None:
            nonlocal next_idx
            while True:
                if cfg.duration_s is not None and (time.perf_counter() - bench_t0) >= cfg.duration_s:
                    return
                async with idx_lock:
                    if next_idx >= len(items):
                        return
                    my_id = next_idx
                    next_idx += 1
                item = items[my_id]
                sched_s = time.perf_counter() - bench_t0
                metric = await send_serving_request(
                    client=client,
                    endpoint_url=cfg.endpoint,
                    model=cfg.model,
                    prompt=item.prompt,
                    prompt_tokens_est=item.prompt_tokens_est,
                    max_tokens=item.max_tokens,
                    request_id=my_id,
                    scheduled_submit_s=sched_s,
                    bench_t0=bench_t0,
                    adapter=adapter,
                    stream=cfg.stream,
                    ignore_eos=cfg.ignore_eos,
                    timeout_s=cfg.timeout_s,
                )
                results.append(metric)

        workers = [asyncio.create_task(_worker()) for _ in range(cfg.concurrency)]
        try:
            await asyncio.gather(*workers)
        except asyncio.CancelledError:
            for w in workers:
                w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise

    wall_s = time.perf_counter() - bench_t0
    results.sort(key=lambda r: r.request_id)
    return results, 0, wall_s


async def run_open_loop(
    cfg: ServingWorkloadConfig,
    items: list[WorkloadItem],
    adapter: BaseServingAdapter | None = None,
) -> tuple[list[RequestMetric], int, float]:
    """Open-loop load generator with constant or Poisson arrivals and bounded pending queue."""
    rng = random.Random(cfg.seed)
    results: list[RequestMetric] = []
    dropped_count = 0
    active_tasks: set[asyncio.Task[RequestMetric]] = set()

    # Precompute scheduled offsets relative to t0
    offsets: list[float] = []
    cur_t = 0.0
    for i in range(len(items)):
        offsets.append(cur_t)
        if cfg.arrival_pattern == "constant":
            cur_t += 1.0 / cfg.arrival_rate
        else:
            cur_t += rng.expovariate(cfg.arrival_rate)

    bench_t0 = time.perf_counter()
    limits = httpx2.Limits(max_connections=cfg.max_pending + 16, max_keepalive_connections=cfg.max_pending + 8)

    async with httpx2.AsyncClient(limits=limits) as client:
        try:
            for req_id, (item, sched_offset) in enumerate(zip(items, offsets)):
                if cfg.duration_s is not None and sched_offset > cfg.duration_s:
                    break
                now_rel = time.perf_counter() - bench_t0
                wait_s = sched_offset - now_rel
                if wait_s > 0:
                    await asyncio.sleep(wait_s)

                # Reap completed tasks before checking bounded pending queue
                done_now = [t for t in active_tasks if t.done()]
                for t in done_now:
                    active_tasks.remove(t)
                    results.append(t.result())

                if len(active_tasks) >= cfg.max_pending:
                    dropped_count += 1
                    actual_s = time.perf_counter() - bench_t0
                    results.append(
                        RequestMetric(
                            request_id=req_id,
                            scheduled_submit_s=sched_offset,
                            actual_submit_s=actual_s,
                            queue_delay_s=max(0.0, actual_s - sched_offset),
                            e2e_latency_s=0.0,
                            prompt_tokens=item.prompt_tokens_est,
                            expected_output_tokens=item.max_tokens,
                            workload_compliant=False,
                            compliance_violation="request_failed:dropped_overload",
                            success=False,
                            error_type="dropped_overload",
                            error_message=f"Dropped: pending requests reached max_pending={cfg.max_pending}",
                        )
                    )
                    continue

                task = asyncio.create_task(
                    send_serving_request(
                        client=client,
                        endpoint_url=cfg.endpoint,
                        model=cfg.model,
                        prompt=item.prompt,
                        prompt_tokens_est=item.prompt_tokens_est,
                        max_tokens=item.max_tokens,
                        request_id=req_id,
                        scheduled_submit_s=sched_offset,
                        bench_t0=bench_t0,
                        adapter=adapter,
                        stream=cfg.stream,
                        ignore_eos=cfg.ignore_eos,
                        timeout_s=cfg.timeout_s,
                    )
                )
                active_tasks.add(task)

            if active_tasks:
                finished = await asyncio.gather(*active_tasks)
                results.extend(finished)
                active_tasks.clear()
        except asyncio.CancelledError:
            for t in active_tasks:
                t.cancel()
            await asyncio.gather(*active_tasks, return_exceptions=True)
            raise

    wall_s = time.perf_counter() - bench_t0
    results.sort(key=lambda r: r.request_id)
    return results, dropped_count, wall_s
