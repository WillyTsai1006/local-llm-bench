import glob
from pathlib import Path
from rich.console import Console
from rich.table import Table

from llm_bench.result import load_json
from llm_bench.schemas import BenchmarkResultV1

console = Console()


def _measured_runs(res: BenchmarkResultV1):
    measured = [r for r in res.runs if not r.is_warmup and not r.is_cold]
    return measured if measured else res.runs


def check_comparability(results: list[BenchmarkResultV1]) -> list[str]:
    warnings: list[str] = []
    if len(results) < 2:
        return warnings

    prompt_tokens_set = set()
    gen_tokens_set = set()
    precisions_set = set()
    ignore_eos_set = set()
    batch_sizes_set = set()

    for res in results:
        mruns = _measured_runs(res)
        if mruns:
            prompt_tokens_set.add(mruns[0].prompt_tokens)
            gen_tokens_set.add(mruns[0].generated_tokens)
            batch_sizes_set.add(mruns[0].batch_size)
        precisions_set.add(res.config.get("precision"))
        ignore_eos_set.add(res.config.get("ignore_eos"))

    if len(prompt_tokens_set) > 1 or len(gen_tokens_set) > 1:
        warnings.append(
            f"Workload token lengths differ across results (prompt_tokens={sorted(prompt_tokens_set)}, "
            f"generated_tokens={sorted(gen_tokens_set)}). Latency and throughput are not directly equivalent."
        )
    if len(precisions_set) > 1:
        warnings.append(f"Mixed precisions detected: {sorted(str(p) for p in precisions_set)}.")
    if len(ignore_eos_set) > 1:
        warnings.append("Mixed generation stopping policies (ignore_eos vs natural_eos) detected.")
    if len(batch_sizes_set) > 1:
        warnings.append(f"Mixed static batch sizes detected: {sorted(batch_sizes_set)}.")

    return warnings


def compare_results(paths: list[str], sort_by: str = "decode_throughput") -> list[BenchmarkResultV1]:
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

    loaded_results: list[BenchmarkResultV1] = []
    for p in resolved_paths:
        try:
            res = load_json(str(p))
            loaded_results.append(res)
        except Exception as e:
            console.print(f"[yellow]Warning: Could not load {p}: {e}[/yellow]")

    if not loaded_results:
        raise ValueError("Could not parse any valid BenchmarkResultV1 results.")

    for w in check_comparability(loaded_results):
        console.print(f"[bold yellow]Comparability Warning: {w}[/bold yellow]")

    return loaded_results


def render_comparison_table(results: list[BenchmarkResultV1]) -> Table:
    table = Table(title="Model Benchmark Comparison")
    table.add_column("Benchmark ID / Model", style="cyan")
    table.add_column("Precision", style="magenta")
    table.add_column("Batch")
    table.add_column("Tokens (In/Out)")
    table.add_column("TTFT (ms)")
    table.add_column("Decode (tok/s)", style="green")
    table.add_column("E2E (tok/s)")
    table.add_column("TPOT (ms)")
    table.add_column("Peak Alloc (GiB)")
    table.add_column("NVML Peak (GiB)")

    for res in results:
        model_name = res.config.get("model", "unknown").split("/")[-1]
        precision = res.config.get("precision", "fp16")
        batch_size = res.config.get("batch_size", 1)
        mruns = _measured_runs(res)
        prompt_tok = mruns[0].prompt_tokens if mruns else 0
        gen_tok = mruns[0].generated_tokens if mruns else 0

        ttft_str = f"{res.summary.ttft_s.mean * 1000.0:.2f}" if res.summary.ttft_s else "N/A"
        dec_thr_str = f"{res.summary.decode_throughput_tok_s.mean:.2f}" if res.summary.decode_throughput_tok_s else "N/A"
        e2e_thr_str = f"{res.summary.e2e_throughput_tok_s.mean:.2f}" if res.summary.e2e_throughput_tok_s else "N/A"
        tpot_str = f"{res.summary.tpot_ms.mean:.2f}" if res.summary.tpot_ms else "N/A"
        alloc_str = f"{res.summary.pytorch_peak_allocated_gib:.2f}" if res.summary.pytorch_peak_allocated_gib is not None else "N/A"
        nvml_str = f"{res.summary.nvml_peak_used_gib:.2f}" if res.summary.nvml_peak_used_gib is not None else "N/A"

        table.add_row(
            model_name,
            precision,
            str(batch_size),
            f"{prompt_tok} / {gen_tok}",
            ttft_str,
            dec_thr_str,
            e2e_thr_str,
            tpot_str,
            alloc_str,
            nvml_str,
        )

    return table
