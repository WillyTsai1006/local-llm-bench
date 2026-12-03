import math
import statistics
from typing import Sequence


def calculate_throughput(tokens: int, seconds: float) -> float | None:
    if seconds <= 0 or tokens <= 0:
        return 0.0 if seconds > 0 and tokens == 0 else None
    return tokens / seconds


def calculate_tpot(decode_latency_s: float, decode_tokens: int) -> float | None:
    """Calculate Time Per Output Token in milliseconds.
    
    Requires at least 1 decode token (i.e. generated_tokens >= 2 when 1st is in prefill).
    """
    if decode_tokens <= 0 or decode_latency_s < 0:
        return None
    return (decode_latency_s / decode_tokens) * 1000.0


def calculate_percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (percentile / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    d0 = sorted_vals[int(f)] * (c - k)
    d1 = sorted_vals[int(c)] * (k - f)
    return d0 + d1


def summarize(values: Sequence[float | None]) -> dict[str, float]:
    valid = [v for v in values if v is not None]
    if not valid:
        return {
            "mean": 0.0,
            "median": 0.0,
            "min": 0.0,
            "max": 0.0,
            "std": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
        }
    return {
        "mean": float(statistics.mean(valid)),
        "median": float(statistics.median(valid)),
        "min": float(min(valid)),
        "max": float(max(valid)),
        "std": float(statistics.pstdev(valid)) if len(valid) > 1 else 0.0,
        "p90": float(calculate_percentile(valid, 90.0) or 0.0),
        "p95": float(calculate_percentile(valid, 95.0) or 0.0),
        "p99": float(calculate_percentile(valid, 99.0) or 0.0),
    }
