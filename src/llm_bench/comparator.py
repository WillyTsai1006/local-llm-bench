import glob
from pathlib import Path
from typing import Any
from rich.console import Console
from rich.table import Table

from llm_bench.result import load_json
from llm_bench.schemas import BenchmarkResultV1

console = Console()


def compare_results(paths: list[str], sort_by: str = "decode_throughput") -> list[BenchmarkResultV1]:
    resolved_paths: list[Path] = []
    for p in paths:
        if any(char in p for char in ["*", "?", "["]):
            for matched in glob.glob(p):
                resolved_paths.append(Path(matched))
        else:
            path_obj = Path(p)
            if path_obj.is_dir():
                resolved_paths.extend(path_obj.glob("*.json"))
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

    # Validate comparability and report differences
    prompt_tokens_set = set()
    gen_tokens_set = set()
    for res in loaded_results:
        if res.runs:
            prompt_tokens_set.add(res.runs[0].prompt_tokens)
            gen_tokens_set.add(res.runs[0].generated_tokens)

    if len(prompt_tokens_set) > 1 or len(gen_tokens_set) > 1:
        console.print("[bold yellow]Notice: Comparing benchmarks with varying sequence lengths. Throughput is relative to workload size.[/bold yellow]")

    return loaded_results


def render_comparison_table(results: list[BenchmarkResultV1]) -> Table:
    table = Table(title="Model Benchmark Comparison")
    table.add_column("Benchmark ID / Model", style="cyan")
    table.add_column("Precision", style="magenta")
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
        prompt_tok = res.runs[0].prompt_tokens if res.runs else 0
        gen_tok = res.runs[0].generated_tokens if res.runs else 0

        ttft_str = f"{res.summary.ttft_s.mean * 1000.0:.2f}" if res.summary.ttft_s else "N/A"
        dec_thr_str = f"{res.summary.decode_throughput_tok_s.mean:.2f}" if res.summary.decode_throughput_tok_s else "N/A"
        e2e_thr_str = f"{res.summary.e2e_throughput_tok_s.mean:.2f}" if res.summary.e2e_throughput_tok_s else "N/A"
        tpot_str = f"{res.summary.tpot_ms.mean:.2f}" if res.summary.tpot_ms else "N/A"
        alloc_str = f"{res.summary.pytorch_peak_allocated_gib:.2f}" if res.summary.pytorch_peak_allocated_gib is not None else "N/A"
        nvml_str = f"{res.summary.nvml_peak_used_gib:.2f}" if res.summary.nvml_peak_used_gib is not None else "N/A"

        table.add_row(
            model_name,
            precision,
            f"{prompt_tok} / {gen_tok}",
            ttft_str,
            dec_thr_str,
            e2e_thr_str,
            tpot_str,
            alloc_str,
            nvml_str,
        )

    return table
