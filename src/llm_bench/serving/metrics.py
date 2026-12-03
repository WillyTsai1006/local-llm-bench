from __future__ import annotations

from collections import Counter

from llm_bench.metrics import summarize
from llm_bench.schemas import ErrorRecord, RequestMetric, ServingSummary, SummaryStats


def compute_serving_summary(
    requests: list[RequestMetric],
    dropped_requests: int,
    total_wall_time_s: float,
) -> tuple[ServingSummary, list[ErrorRecord], list[str]]:
    total = len(requests)
    succ = [r for r in requests if r.success]
    failed = [r for r in requests if not r.success]
    timeouts = [r for r in failed if r.error_type == "timeout"]

    n_succ = len(succ)
    n_fail = len(failed)
    n_time = len(timeouts)

    success_rate = (n_succ / total) if total > 0 else 0.0
    failure_rate = (n_fail / total) if total > 0 else 0.0
    timeout_rate = (n_time / total) if total > 0 else 0.0

    wall = max(total_wall_time_s, 1e-9)
    total_out_toks = sum(r.output_tokens for r in succ)
    total_in_toks = sum(r.prompt_tokens for r in succ)

    req_thr = n_succ / wall
    out_thr = total_out_toks / wall
    in_thr = total_in_toks / wall

    e2e_stats = SummaryStats(**summarize([r.e2e_latency_s for r in succ])) if succ else None
    ttft_vals = [r.client_ttft_s for r in succ if r.client_ttft_s is not None]
    ttft_stats = SummaryStats(**summarize(ttft_vals)) if ttft_vals else None

    fc_vals = [r.first_chunk_latency_s for r in succ if r.first_chunk_latency_s is not None]
    fc_stats = SummaryStats(**summarize(fc_vals)) if fc_vals else None

    tpot_vals = [r.tpot_ms for r in succ if r.tpot_ms is not None]
    tpot_stats = SummaryStats(**summarize(tpot_vals)) if tpot_vals else None

    icl_vals = [v for r in succ for v in r.inter_chunk_latency_ms]
    icl_stats = SummaryStats(**summarize(icl_vals)) if icl_vals else None

    q_vals = [r.queue_delay_s for r in requests]
    q_stats = SummaryStats(**summarize(q_vals)) if q_vals else None

    err_counts: Counter[str] = Counter()
    err_samples: dict[str, str] = {}
    for r in failed:
        etype = r.error_type or "unknown"
        err_counts[etype] += 1
        if etype not in err_samples and r.error_message:
            err_samples[etype] = r.error_message
    errors = [
        ErrorRecord(error_type=k, count=v, sample_message=err_samples.get(k))
        for k, v in err_counts.items()
    ]

    warnings: list[str] = []
    if n_succ == 0:
        warnings.append("Zero successful requests; latency distributions unavailable.")
    elif n_succ < 20:
        warnings.append(
            f"Sample count n={n_succ} < 20: P95 and P99 tail-latency estimates are statistically weak."
        )
    elif n_succ < 100:
        warnings.append(
            f"Sample count n={n_succ} < 100: P99 tail-latency estimate has high sampling variance."
        )
    if any(r.token_count_source == "estimated_chunks" for r in succ):
        warnings.append("Some responses lacked server usage.completion_tokens; output tokens estimated from SSE text chunks.")

    summary = ServingSummary(
        total_requests=total,
        successful_requests=n_succ,
        failed_requests=n_fail,
        timeout_requests=n_time,
        dropped_requests=dropped_requests,
        success_rate=success_rate,
        failure_rate=failure_rate,
        timeout_rate=timeout_rate,
        total_wall_time_s=total_wall_time_s,
        request_throughput_req_s=req_thr,
        aggregate_output_token_throughput_tok_s=out_thr,
        aggregate_input_token_throughput_tok_s=in_thr,
        total_prompt_tokens=total_in_toks,
        total_output_tokens=total_out_toks,
        e2e_latency_s=e2e_stats,
        client_ttft_s=ttft_stats,
        first_chunk_latency_s=fc_stats,
        tpot_ms=tpot_stats,
        inter_chunk_latency_ms=icl_stats,
        queue_delay_s=q_stats,
    )
    return summary, errors, warnings
