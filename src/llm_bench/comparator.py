import glob
from pathlib import Path
from rich.console import Console
from rich.table import Table

from llm_bench.backends.llamacpp import infer_gguf_quantization
from llm_bench.result import load_result_any
from llm_bench.schemas import BenchmarkResultV2

console = Console()


def _measured_runs(res: BenchmarkResultV2):
    measured = [r for r in res.runs if not r.is_warmup and not r.is_cold]
    return measured if measured else res.runs


def _resolve_weight_precision(res: BenchmarkResultV2) -> str | None:
    if res.metadata.weight_precision:
        return res.metadata.weight_precision
    wp = res.workload.get("weight_precision")
    if wp:
        return str(wp)
    model_str = str(res.workload.get("model", ""))
    if res.backend.name == "llamacpp" or model_str.lower().endswith(".gguf"):
        inferred = infer_gguf_quantization(model_str)
        if inferred:
            return inferred
    prec = res.workload.get("precision")
    return str(prec) if prec is not None else None


def check_comparability(results: list[BenchmarkResultV2]) -> list[str]:
    warnings: list[str] = []
    if len(results) < 2:
        return warnings

    modes = {r.mode for r in results}
    if len(modes) > 1:
        warnings.append(
            f"Incompatible execution modes compared ({sorted(modes)}): offline engine latency and HTTP serving metrics are distinct."
        )

    models = {r.workload.get("model") for r in results}
    if len(models) > 1:
        warnings.append(f"Multiple models compared: {sorted(str(m) for m in models)}.")

    precisions = {r.workload.get("precision") for r in results if r.workload.get("precision") is not None}
    if len(precisions) > 1:
        warnings.append(f"Mixed compute precisions detected: {sorted(str(p) for p in precisions)}.")

    weight_precisions = {_resolve_weight_precision(r) for r in results if _resolve_weight_precision(r) is not None}
    if len(weight_precisions) > 1:
        warnings.append(
            f"Mixed weight precisions / quantizations detected: {sorted(str(w) for w in weight_precisions)} "
            "(configuration comparison, not engine-only)."
        )

    gpus = {r.system.gpu_name for r in results if r.system.gpu_name}
    if len(gpus) > 1:
        warnings.append(
            f"Multiple GPUs compared: {sorted(str(g) for g in gpus)} "
            "(hardware differs; not an engine-only comparison)."
        )

    ignore_eos_set = {r.workload.get("ignore_eos") for r in results if r.workload.get("ignore_eos") is not None}
    if len(ignore_eos_set) > 1:
        warnings.append("Mixed generation stopping policies (ignore_eos vs natural_eos) detected.")

    prompt_lens = set()
    gen_lens = set()
    for res in results:
        if res.mode == "offline":
            mruns = _measured_runs(res)
            if mruns:
                prompt_lens.add(mruns[0].prompt_tokens)
                gen_lens.add(mruns[0].generated_tokens)
        else:
            prompt_lens.add(res.workload.get("prompt_tokens"))
            gen_lens.add(res.workload.get("max_new_tokens"))

    if len(prompt_lens) > 1 or len(gen_lens) > 1:
        warnings.append(
            f"Workload token lengths differ (prompt_tokens={sorted(str(x) for x in prompt_lens)}, "
            f"output_tokens={sorted(str(x) for x in gen_lens)})."
        )

    for res in results:
        if res.mode == "serving" and res.serving_summary is not None and not res.serving_summary.is_workload_compliant:
            warnings.append(
                f"Non-compliant serving run excluded from controlled comparisons: {res.metadata.benchmark_id} "
                f"({res.serving_summary.compliant_requests}/{res.serving_summary.successful_requests} compliant)."
            )

    return warnings


def compare_results(paths: list[str], sort_by: str = "decode_throughput") -> list[BenchmarkResultV2]:
    resolved_paths: list[Path] = []
    for p in paths:
        if any(char in p for char in ["*", "?", "["]):
            for matched in sorted(glob.glob(p)):
                resolved_paths.append(Path(matched))
        else:
            path_obj = Path(p)
            if path_obj.is_dir():
                resolved_paths.extend(sorted(path_obj.glob("*.json")))
            elif path_obj.exists():
                resolved_paths.append(path_obj)

    if not resolved_paths:
        raise ValueError(f"No valid JSON benchmark files found for paths: {paths}")

    loaded_results: list[BenchmarkResultV2] = []
    for p in resolved_paths:
        try:
            res = load_result_any(str(p))
            loaded_results.append(res)
        except Exception as e:
            console.print(f"[yellow]Warning: Could not load {p}: {e}[/yellow]")

    if not loaded_results:
        raise ValueError("Could not parse any valid BenchmarkResultV1/V2 results.")

    for w in check_comparability(loaded_results):
        console.print(f"[bold yellow]Comparability Warning: {w}[/bold yellow]")

    return loaded_results


def render_comparison_table(results: list[BenchmarkResultV2]) -> Table:
    table = Table(title="Benchmark Comparison (v1 & v2 Compatible)")
    table.add_column("Model", style="cyan")
    table.add_column("Mode", no_wrap=True)
    table.add_column("Backend", no_wrap=True)
    table.add_column("Prec/Batch")
    table.add_column("Tokens (In/Out)")
    table.add_column("TTFT (ms)")
    table.add_column("Thr (tok/s)", style="green")
    table.add_column("E2E Mean / P95 (s)")
    table.add_column("Mem Peak (GiB)")

    for res in results:
        model_name = str(res.workload.get("model", "unknown")).split("/")[-1]
        if res.mode == "offline" and res.offline_summary is not None:
            s = res.offline_summary
            prec = _resolve_weight_precision(res) or "fp16"
            batch = res.workload.get("batch_size", 1)
            mruns = _measured_runs(res)
            p_tok = mruns[0].prompt_tokens if mruns else 0
            g_tok = mruns[0].generated_tokens if mruns else 0
            ttft_str = f"{s.ttft_s.mean * 1000.0:.2f}" if s.ttft_s else "N/A"
            if s.decode_throughput_tok_s:
                thr_str = f"{s.decode_throughput_tok_s.mean:.2f}"
            elif s.e2e_throughput_tok_s:
                thr_str = f"{s.e2e_throughput_tok_s.mean:.2f} (e2e)"
            else:
                thr_str = "N/A"
            e2e_str = f"{s.e2e_latency_s.mean:.3f} / {(s.e2e_latency_s.p95 or s.e2e_latency_s.max):.3f}"
            mem_val = s.pytorch_peak_allocated_gib if s.pytorch_peak_allocated_gib is not None else s.nvml_peak_used_gib
            mem_str = f"{mem_val:.2f}" if mem_val is not None else "N/A"
            table.add_row(model_name, "offline", res.backend.name, f"{prec}/b{batch}", f"{p_tok}/{g_tok}", ttft_str, thr_str, e2e_str, mem_str)
        elif res.mode == "serving" and res.serving_summary is not None:
            s = res.serving_summary
            conc = res.workload.get("concurrency") if res.workload.get("mode") == "closed-loop" else f"r={res.workload.get('arrival_rate')}"
            p_tok = res.workload.get("prompt_tokens", 0)
            g_tok = res.workload.get("max_new_tokens", 0)
            ttft_str = f"{s.client_ttft_s.mean * 1000.0:.2f}" if s.client_ttft_s else "N/A"
            thr_str = f"{s.aggregate_output_token_throughput_tok_s:.2f}"
            mode_str = "serving" if s.is_workload_compliant else "serving [NON-COMPLIANT]"
            e2e_str = f"{s.e2e_latency_s.mean:.3f} / {(s.e2e_latency_s.p95 or 0.0):.3f}" if s.e2e_latency_s else "N/A"
            mem_str = (
                f"{res.telemetry.gpu_memory_used_mib_stats['max'] / 1024.0:.2f}"
                if (res.telemetry and res.telemetry.gpu_memory_used_mib_stats)
                else "N/A"
            )
            table.add_row(model_name, mode_str, res.backend.name, str(conc), f"{p_tok}/{g_tok}", ttft_str, thr_str, e2e_str, mem_str)

    return table
