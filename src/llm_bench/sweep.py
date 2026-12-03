from pathlib import Path
from rich.console import Console
from rich.table import Table

from llm_bench.benchmark import run_benchmark_experiment
from llm_bench.config import BenchmarkConfig, SweepConfig
from llm_bench.result import export_summary_csv, save_json
from llm_bench.schemas import BenchmarkResultV1

console = Console()


def run_sweep(sweep_cfg: SweepConfig) -> list[BenchmarkResultV1]:
    out_dir = Path(sweep_cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[BenchmarkResultV1] = []
    total_combinations = len(sweep_cfg.prompt_lengths) * len(sweep_cfg.output_lengths)
    current = 0

    console.print(f"[bold green]Starting sweep over {total_combinations} configurations for model {sweep_cfg.model}...[/bold green]")

    for p_len in sweep_cfg.prompt_lengths:
        for out_len in sweep_cfg.output_lengths:
            current += 1
            console.print(f"[cyan][{current}/{total_combinations}] Prompt Tokens: {p_len}, Max Output Tokens: {out_len}[/cyan]")

            bench_cfg = BenchmarkConfig(
                model=sweep_cfg.model,
                model_revision=sweep_cfg.model_revision,
                device=sweep_cfg.device,
                precision=sweep_cfg.precision,
                prompt_tokens=p_len,
                max_new_tokens=out_len,
                batch_size=sweep_cfg.batch_size,
                runs=sweep_cfg.runs,
                warmup_runs=sweep_cfg.warmup_runs,
                ignore_eos=sweep_cfg.ignore_eos,
                local_files_only=sweep_cfg.local_files_only,
                backend=sweep_cfg.backend,
            )

            res = run_benchmark_experiment(bench_cfg)
            results.append(res)

            file_name = f"sweep_{sweep_cfg.model.replace('/', '_')}_in{p_len}_out{out_len}.json"
            save_json(res, str(out_dir / file_name))

    csv_file = out_dir / "sweep_summary.csv"
    export_summary_csv(results, str(csv_file))
    console.print(f"[bold green]Sweep completed! Results saved to {out_dir}[/bold green]")

    return results


def render_sweep_table(results: list[BenchmarkResultV1]) -> Table:
    table = Table(title="Sweep Matrix Results")
    table.add_column("Input Tokens", justify="right")
    table.add_column("Output Tokens", justify="right")
    table.add_column("TTFT (ms)", justify="right")
    table.add_column("Decode Latency (s)", justify="right")
    table.add_column("Decode Throughput (tok/s)", justify="right", style="green")
    table.add_column("TPOT (ms/tok)", justify="right")
    table.add_column("Peak Alloc (GiB)", justify="right")

    for res in results:
        measured = [r for r in res.runs if not r.is_warmup and not r.is_cold] or res.runs
        p_len = measured[0].prompt_tokens if measured else 0
        gen_len = measured[0].generated_tokens if measured else 0
        ttft_str = f"{res.summary.ttft_s.mean * 1000.0:.2f}" if res.summary.ttft_s else "N/A"
        dec_lat_str = f"{res.summary.decode_latency_s.mean:.3f}" if res.summary.decode_latency_s else "N/A"
        dec_thr_str = f"{res.summary.decode_throughput_tok_s.mean:.2f}" if res.summary.decode_throughput_tok_s else "N/A"
        tpot_str = f"{res.summary.tpot_ms.mean:.2f}" if res.summary.tpot_ms else "N/A"
        alloc_str = f"{res.summary.pytorch_peak_allocated_gib:.2f}" if res.summary.pytorch_peak_allocated_gib is not None else "N/A"

        table.add_row(
            str(p_len),
            str(gen_len),
            ttft_str,
            dec_lat_str,
            dec_thr_str,
            tpot_str,
            alloc_str,
        )

    return table
