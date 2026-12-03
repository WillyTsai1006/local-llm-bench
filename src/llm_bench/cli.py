from typing import Optional
import typer
from rich.console import Console
from rich.table import Table

from llm_bench.backends.registry import get_registry
from llm_bench.benchmark import run_benchmark_experiment
from llm_bench.comparator import compare_results, render_comparison_table
from llm_bench.config import BenchmarkConfig, SweepConfig, load_config_file
from llm_bench.gpu import get_system_info
from llm_bench.result import export_runs_csv, export_summary_csv, save_json
from llm_bench.sweep import render_sweep_table, run_sweep

app = typer.Typer(help="Local LLM Bench — Local LLM inference benchmarking suite")
console = Console()


@app.command()
def system() -> None:
    """Inspect local hardware, Python, PyTorch, and NVIDIA GPU environment."""
    info = get_system_info()

    table = Table(title="System & Hardware Information")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Python", info["python_version"])
    table.add_row("PyTorch", str(info["torch_version"]))
    table.add_row("CUDA Available", str(info["cuda_available"]))
    table.add_row("CUDA Runtime", str(info["cuda_runtime"]))
    table.add_row("NVIDIA Driver", str(info["driver_version"]))
    table.add_row("GPU Name", str(info["gpu_name"]))
    table.add_row("Compute Capability", str(info["gpu_compute_capability"]))
    vram_str = f"{info['vram_total_gib']:.2f} GiB" if info["vram_total_gib"] is not None else "N/A"
    table.add_row("Total VRAM", vram_str)
    table.add_row("CPU Model", str(info["cpu_model"]))
    ram_str = f"{info['host_ram_gib']:.2f} GiB" if info["host_ram_gib"] is not None else "N/A"
    table.add_row("Host RAM", ram_str)

    console.print(table)


@app.command()
def backends() -> None:
    """Inspect registered inference backends, installation status, and hardware compatibility."""
    caps_list = get_registry().detect_all()

    table = Table(title="Registered Inference Backends")
    table.add_column("Backend", style="cyan", no_wrap=True)
    table.add_column("Installed", no_wrap=True)
    table.add_column("Version", no_wrap=True)
    table.add_column("HW Compatible", no_wrap=True)
    table.add_column("Modes")
    table.add_column("Features")
    table.add_column("Unavailable / Blockers")

    for c in caps_list:
        feats = []
        if c.supports_cuda:
            feats.append("CUDA")
        if c.supports_cpu:
            feats.append("CPU")
        if c.supports_static_batching:
            feats.append("static-batch")
        if c.supports_continuous_batching:
            feats.append("continuous-batch")
        if c.supports_prefix_caching:
            feats.append("prefix-cache")

        unavail = "; ".join(f"{k}: {v}" for k, v in c.unavailable_features.items()) or "None"
        table.add_row(
            c.name,
            "[green]Yes[/green]" if c.installed else "[yellow]No[/yellow]",
            c.version or "N/A",
            "[green]Yes[/green]" if c.hardware_compatible else "[red]No[/red]",
            ", ".join(c.execution_modes),
            ", ".join(feats) or "None",
            unavail,
        )

    console.print(table)


@app.command()
def run(
    model: str = typer.Option("Qwen/Qwen2.5-0.5B", "--model", "-m", help="Hugging Face model ID or local directory"),
    prompt: str = typer.Option("Explain Linux virtual memory in simple terms.", "--prompt", "-p", help="Benchmark input prompt"),
    runs: int = typer.Option(5, "--runs", "-r", min=1, help="Number of measured runs"),
    warmup_runs: int = typer.Option(1, "--warmup-runs", "-w", min=0, help="Number of warm-up runs (discarded from stats)"),
    max_new_tokens: int = typer.Option(64, "--max-new-tokens", "-n", min=0, help="Maximum generated tokens"),
    prompt_tokens: Optional[int] = typer.Option(None, "--prompt-tokens", min=1, help="Synthesize exact prompt token length"),
    batch_size: int = typer.Option(1, "--batch-size", "-b", min=1, help="Static batch size"),
    precision: str = typer.Option("float16", "--precision", help="Model precision: float16, bfloat16, float32"),
    device: str = typer.Option("cuda", "--device", help="Target execution device (cuda or cpu)"),
    backend: str = typer.Option("transformers", "--backend", help="Inference backend"),
    seed: int = typer.Option(42, "--seed", help="Random seed for reproducibility"),
    ignore_eos: bool = typer.Option(True, "--ignore-eos/--natural-eos", help="Ignore EOS for fixed token generation"),
    local_files_only: bool = typer.Option(True, "--local-files-only/--allow-hub", help="Force offline loading from cache"),
    config_file: Optional[str] = typer.Option(None, "--config", "-c", help="Path to YAML/JSON BenchmarkConfig file"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Path to save result as JSON"),
    output_csv: Optional[str] = typer.Option(None, "--output-csv", help="Path to export individual runs as CSV"),
    telemetry: bool = typer.Option(True, "--telemetry/--no-telemetry", help="Enable NVML background telemetry"),
) -> None:
    """Run single-GPU inference benchmark."""
    if config_file:
        config = load_config_file(config_file, BenchmarkConfig)
    else:
        config = BenchmarkConfig(
            model=model,
            prompt=prompt,
            runs=runs,
            warmup_runs=warmup_runs,
            max_new_tokens=max_new_tokens,
            prompt_tokens=prompt_tokens,
            batch_size=batch_size,
            precision=precision,  # type: ignore
            device=device,
            backend=backend,
            seed=seed,
            ignore_eos=ignore_eos,
            local_files_only=local_files_only,
            enable_telemetry=telemetry,
        )

    console.print(f"[bold cyan]Benchmarking {config.model} on {config.device} ({config.precision}, batch={config.batch_size})...[/bold cyan]")
    result = run_benchmark_experiment(config)

    measured = [r for r in result.runs if not r.is_warmup and not r.is_cold] or result.runs

    table = Table(title="Benchmark Results (v1.0.0)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="magenta")

    table.add_row("Model", str(result.config["model"]))
    table.add_row("Precision", str(result.config["precision"]))
    table.add_row("Batch Size", str(result.config.get("batch_size", 1)))
    table.add_row("Prompt Tokens", str(measured[0].prompt_tokens if measured else 0))
    table.add_row("Generated Tokens", str(measured[0].generated_tokens if measured else 0))
    table.add_row("Model Load Latency", f"{result.summary.model_load_latency_s:.3f} s" if result.summary.model_load_latency_s else "N/A")
    table.add_row("First Inference Latency", f"{result.summary.first_inference_latency_s:.3f} s" if result.summary.first_inference_latency_s else "N/A")
    table.add_row("Warm Runs Measured", str(len([r for r in result.runs if not r.is_warmup and not r.is_cold])))
    table.add_row("Mean E2E Latency", f"{result.summary.e2e_latency_s.mean:.3f} s (std: {result.summary.e2e_latency_s.std:.4f})")

    if result.summary.ttft_s:
        table.add_row("Mean TTFT", f"{result.summary.ttft_s.mean * 1000.0:.2f} ms")
    if result.summary.decode_latency_s:
        table.add_row("Mean Decode Latency", f"{result.summary.decode_latency_s.mean:.3f} s")
    if result.summary.decode_throughput_tok_s:
        table.add_row("Mean Decode Throughput", f"{result.summary.decode_throughput_tok_s.mean:.2f} tokens/s")
    if result.summary.e2e_throughput_tok_s:
        table.add_row("Mean E2E Gen Throughput", f"{result.summary.e2e_throughput_tok_s.mean:.2f} tokens/s")
    if result.summary.tpot_ms:
        table.add_row("Mean TPOT", f"{result.summary.tpot_ms.mean:.2f} ms/token")

    if result.summary.pytorch_peak_allocated_gib is not None:
        table.add_row("PyTorch Peak Allocated", f"{result.summary.pytorch_peak_allocated_gib:.2f} GiB")
    if result.summary.pytorch_peak_reserved_gib is not None:
        table.add_row("PyTorch Peak Reserved", f"{result.summary.pytorch_peak_reserved_gib:.2f} GiB")
    if result.summary.nvml_peak_used_gib is not None:
        table.add_row("NVML Sampled Peak Device Memory", f"{result.summary.nvml_peak_used_gib:.2f} GiB")

    console.print(table)

    if output:
        save_json(result, output)
        console.print(f"[green]Saved JSON benchmark result to {output}[/green]")

    if output_csv:
        export_runs_csv(result, output_csv)
        console.print(f"[green]Saved CSV run log to {output_csv}[/green]")


@app.command()
def sweep(
    model: str = typer.Option("Qwen/Qwen2.5-0.5B", "--model", "-m"),
    prompt_lengths: str = typer.Option("32,128,512", "--prompt-lengths", help="Comma-separated input token lengths"),
    output_lengths: str = typer.Option("32,64,128", "--output-lengths", help="Comma-separated output token lengths"),
    precision: str = typer.Option("float16", "--precision"),
    runs: int = typer.Option(5, "--runs", "-r", min=1),
    warmup_runs: int = typer.Option(1, "--warmup-runs", "-w", min=0),
    batch_size: int = typer.Option(1, "--batch-size", "-b", min=1),
    config_file: Optional[str] = typer.Option(None, "--config", "-c", help="Path to YAML/JSON SweepConfig file"),
    output_dir: str = typer.Option("results/sweep", "--output-dir"),
) -> None:
    """Run a prompt-length and output-length workload sweep."""
    if config_file:
        sweep_cfg = load_config_file(config_file, SweepConfig)
    else:
        p_lens = [int(x.strip()) for x in prompt_lengths.split(",") if x.strip()]
        out_lens = [int(x.strip()) for x in output_lengths.split(",") if x.strip()]

        sweep_cfg = SweepConfig(
            model=model,
            prompt_lengths=p_lens,
            output_lengths=out_lens,
            precision=precision,  # type: ignore
            runs=runs,
            warmup_runs=warmup_runs,
            batch_size=batch_size,
            output_dir=output_dir,
        )

    results = run_sweep(sweep_cfg)
    summary_table = render_sweep_table(results)
    console.print(summary_table)


@app.command()
def compare(
    files: list[str] = typer.Argument(..., help="JSON result file paths or glob patterns (e.g. results/*.json)"),
    output_csv: Optional[str] = typer.Option(None, "--output-csv", help="Optional CSV file path to export comparison"),
) -> None:
    """Compare benchmark results across models or configurations."""
    results = compare_results(files)
    table = render_comparison_table(results)
    console.print(table)

    if output_csv:
        export_summary_csv(results, output_csv)
        console.print(f"[green]Saved comparison table to {output_csv}[/green]")


if __name__ == "__main__":
    app()
