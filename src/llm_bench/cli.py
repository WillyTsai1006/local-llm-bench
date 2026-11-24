import typer

from rich.console import Console
from rich.table import Table

from llm_bench.gpu import get_system_info

from llm_bench.model import load_model

from llm_bench.benchmark import run_repeated_benchmark

from llm_bench.result import save_json

app = typer.Typer()
console = Console()

@app.callback()
def main() -> None:
    """Local LLM inference benchmarking tool."""
    pass

@app.command()
def system() -> None:
    """Display local Python, CUDA, and GPU information."""
    info = get_system_info()

    table = Table(title="System Information")

    table.add_column("Property")
    table.add_column("Value")

    table.add_row("Python", info["python_version"])
    table.add_row("PyTorch", info["torch_version"])
    table.add_row("CUDA Available", str(info["cuda_available"]))
    table.add_row("CUDA Runtime", str(info["cuda_runtime"]))
    table.add_row("NVIDIA Driver", info["driver_version"])
    table.add_row("GPU", info["gpu_name"])
    table.add_row("VRAM", f"{info['vram_gb']:.2f} GB")

    console.print(table)

@app.command()
@app.command()
def run(
    model: str = typer.Option(..., help="Hugging Face model name"),
    prompt: str = typer.Option(..., help="Prompt text"),
    runs: int = typer.Option(5, help="Number of measured runs"),
    warmup_runs: int = typer.Option(1, help="Number of warm-up runs"),
    max_new_tokens: int = typer.Option(64, help="Maximum generated tokens"),
    output: str | None = typer.Option(
        None,
        help="Path to save benchmark result as JSON",
    ),
) -> None:
    """Run a local LLM inference."""

    tokenizer, llm = load_model(model)

    result = run_repeated_benchmark(
        llm,
        tokenizer,
        prompt,
        model_name=model,
        runs=runs,
        warmup_runs=warmup_runs,
        max_new_tokens=max_new_tokens,
    )

    console.print(result["text"])

    table = Table(title="Benchmark Results")

    table.add_column("Metric")
    table.add_column("Value")

    latency = result["latency_stats"]
    throughput = result["decode_throughput_stats"]
    ttft = result["ttft_stats"]
    decode_latency = result["decode_latency_stats"]

    table.add_row("Runs", str(runs))
    table.add_row("First Inference Latency",f"{result['first_inference_latency']:.3f} s",)
    table.add_row("Warm-up Runs", str(warmup_runs))
    table.add_row("Generated Tokens", str(result["generated_tokens"]))

    table.add_row("Mean Latency", f"{latency['mean']:.3f} s")
    table.add_row("Median Latency", f"{latency['median']:.3f} s")
    table.add_row("Min Latency", f"{latency['min']:.3f} s")
    table.add_row("Max Latency", f"{latency['max']:.3f} s")
    table.add_row("Latency Std Dev", f"{latency['std']:.3f} s")

    table.add_row(
        "Peak Allocated",
        f"{result['peak_allocated_gb']:.2f} GB",
    )

    table.add_row(
        "Peak Reserved",
        f"{result['peak_reserved_gb']:.2f} GB",
    )

    table.add_row(
        "NVML Peak Used",
        f"{result['nvml_peak_used_gb']:.2f} GB",
    )

    table.add_row(
        "Mean TTFT",
        f"{ttft['mean'] * 1000:.2f} ms",
    )

    table.add_row(
        "Mean Decode Latency",
        f"{decode_latency['mean']:.3f} s",
    )

    table.add_row(
        "Mean Decode Throughput",
        f"{throughput['mean']:.2f} tokens/s",
    )

    console.print(table)

    if output is not None:
        save_json(
            result,
            output,
        )

        console.print(
            f"Result saved to {output}"
        )


if __name__ == "__main__":
    app()