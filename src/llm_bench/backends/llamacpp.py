from __future__ import annotations

import importlib
import importlib.util
import re
import shutil
import time
from pathlib import Path
from typing import Any

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

from llm_bench.backends.base import (
    BackendCapabilities,
    BaseInferenceBackend,
    BaseServingAdapter,
    GenerationOutput,
)
from llm_bench.gpu import NVML_AVAILABLE, NvmlMemoryMonitor
from llm_bench.metrics import calculate_throughput, calculate_tpot


def _detect_llamacpp_package():
    spec = importlib.util.find_spec("llama_cpp")
    if spec is None:
        return None
    try:
        return importlib.import_module("llama_cpp")
    except Exception:
        return None


def infer_gguf_quantization(model_path: str) -> str | None:
    name = Path(model_path).name.upper()
    m = re.search(r"(Q\d+_[A-Z0-9_]+|FP16|F16|BF16|FP32|F32|IQ\d+_[A-Z0-9]+)", name)
    return m.group(1) if m else None


class LlamaCppBackend(BaseInferenceBackend):
    """Offline and local-process llama.cpp backend via llama-cpp-python (GGUF)."""

    def __init__(self) -> None:
        self.llm = None
        self.model_path = ""
        self.n_ctx = 2048
        self.n_gpu_layers = -1
        self.quantization: str | None = None
        self.resolved_model_revision: str | None = None
        self.max_position_embeddings: int | None = None

    def capabilities(self) -> BackendCapabilities:
        pkg = _detect_llamacpp_package()
        server_bin = shutil.which("llama-server")
        cli_bin = shutil.which("llama-cli")
        installed = pkg is not None
        version = getattr(pkg, "__version__", None) if pkg else None

        gpu_offload = False
        cuda_plugin_present = False
        if pkg is not None:
            pkg_file = getattr(pkg, "__file__", None)
            if pkg_file:
                lib_dir = Path(pkg_file).parent / "lib"
                cuda_plugin_present = any(lib_dir.glob("libggml-cuda*.so"))
            fn = getattr(pkg, "llama_supports_gpu_offload", None)
            if callable(fn):
                try:
                    gpu_offload = bool(fn())
                except Exception:
                    gpu_offload = False
            if not gpu_offload and cuda_plugin_present:
                # Plugin-based GGML (0.4.x) loads libggml-cuda.so lazily on Llama() init
                gpu_offload = True

        modes: list[str] = []
        if installed:
            modes.append("offline")
        if server_bin is not None:
            modes.append("serving")
        if not modes:
            modes = ["offline", "serving"]

        unavailable: dict[str, str] = {}
        if not installed:
            unavailable["offline"] = "Python package 'llama-cpp-python' is not installed in this environment."
        if server_bin is None:
            unavailable["local_server_binary"] = "'llama-server' binary not found on PATH."
        if installed and not gpu_offload:
            unavailable["cuda"] = "Installed llama-cpp-python reports llama_supports_gpu_offload() == False (CPU-only build)."
        elif not installed:
            unavailable["cuda"] = "Cannot verify CUDA offload until llama-cpp-python is installed and executed."
        unavailable["pytorch_allocator_memory"] = "llama.cpp uses GGML/CUDA buffers outside PyTorch caching allocator; only NVML device memory is observable."
        unavailable["prefill_ttft_split"] = "llama-cpp-python high-level create_completion() does not expose exact engine prefill-end timestamp without streaming."
        unavailable["python_server_concurrent_serving"] = (
            "llama_cpp.server serializes requests under llama_inner_lock, interrupts active streams on new arrivals unless "
            "--interrupt_requests False is set, and ignores ignore_eos in CreateCompletionRequest; use native llama-server for continuous batching."
        )

        return BackendCapabilities(
            name="llamacpp",
            version=version,
            installed=installed,
            hardware_compatible=True,
            execution_modes=modes,
            supported_precisions=["gguf-quantized", "float16", "float32"],
            supports_quantization=["Q4_K_M", "Q4_K_S", "Q5_K_M", "Q8_0", "IQ4_XS", "F16"],
            supports_cuda=gpu_offload,
            supports_cpu=installed,
            supports_static_batching=False,
            supports_dynamic_batching=False,
            supports_continuous_batching=(server_bin is not None),
            supports_prefix_caching=False,
            unavailable_features=unavailable,
        )

    def load_model(self, config: Any) -> float:
        pkg = _detect_llamacpp_package()
        if pkg is None:
            raise RuntimeError(
                "LlamaCppBackend requires 'llama-cpp-python'. Install in an isolated environment "
                "with CUDA enabled (e.g. CMAKE_ARGS='-DGGML_CUDA=on' pip install llama-cpp-python)."
            )

        model_path = config.model
        if not Path(model_path).exists():
            raise FileNotFoundError(f"GGUF model file not found at '{model_path}'.")

        self.model_path = model_path
        self.n_ctx = getattr(config, "n_ctx", 2048)
        self.n_gpu_layers = getattr(config, "n_gpu_layers", -1)
        if getattr(config, "device", "cuda") == "cpu":
            self.n_gpu_layers = 0

        self.quantization = infer_gguf_quantization(model_path)
        self.max_position_embeddings = self.n_ctx

        start = time.perf_counter()
        self.llm = pkg.Llama(
            model_path=model_path,
            n_ctx=self.n_ctx,
            n_gpu_layers=self.n_gpu_layers,
            seed=getattr(config, "seed", 42),
            verbose=False,
        )
        end = time.perf_counter()

        if self.n_gpu_layers != 0:
            fn = getattr(pkg, "llama_supports_gpu_offload", None)
            if callable(fn) and not fn():
                self.llm = None
                raise RuntimeError("CUDA requested for llama.cpp, but llama_supports_gpu_offload() is False after model load.")
        return end - start

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        fixed_prompt_tokens: int | None = None,
        batch_size: int = 1,
        seed: int | None = 42,
        enable_telemetry: bool = True,
        telemetry_interval: float = 0.01,
    ) -> GenerationOutput:
        if self.llm is None:
            raise RuntimeError("Model must be loaded before calling generate().")
        if batch_size != 1:
            raise ValueError("LlamaCppBackend offline generate() currently supports batch_size=1 only.")

        if fixed_prompt_tokens is not None and fixed_prompt_tokens > 0:
            bos = self.llm.token_bos()
            fill = 100 if 100 != self.llm.token_eos() else 101
            prompt_tokens_ids = [bos] + [fill] * max(fixed_prompt_tokens - 1, 0)
            prompt_tokens_ids = prompt_tokens_ids[:fixed_prompt_tokens]
            prompt_len = len(prompt_tokens_ids)
            prompt_input: Any = prompt_tokens_ids
        else:
            prompt_tokens_ids = self.llm.tokenize(prompt.encode("utf-8"))
            prompt_len = len(prompt_tokens_ids)
            prompt_input = prompt

        if prompt_len + max_new_tokens > self.n_ctx:
            raise ValueError(
                f"Requested total length ({prompt_len} + {max_new_tokens}) exceeds llama.cpp n_ctx ({self.n_ctx})."
            )

        if max_new_tokens == 0:
            return GenerationOutput(
                text="",
                prompt_tokens=prompt_len,
                generated_tokens=0,
                generated_token_ids=[],
                batch_size=1,
                ttft_s=None,
                decode_latency_s=None,
                e2e_latency_s=0.0,
                decode_throughput_tok_s=None,
                e2e_throughput_tok_s=None,
                tpot_ms=None,
            )

        is_cuda = self.n_gpu_layers != 0 and (
            (TORCH_AVAILABLE and torch is not None and torch.cuda.is_available()) or NVML_AVAILABLE
        )
        monitor = NvmlMemoryMonitor(interval=telemetry_interval) if (enable_telemetry and is_cuda) else None
        if monitor:
            monitor.start()

        nvml_peak_gib: float | None = None
        nvml_baseline_gib: float | None = None
        gen_chunks: list[str] = []
        first_token_time: float | None = None

        try:
            start = time.perf_counter()
            stream = self.llm.create_completion(
                prompt_input,
                max_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                ignore_eos=ignore_eos,
                stream=True,
            )
            for chunk in stream:
                now = time.perf_counter()
                choices = chunk.get("choices", [])
                if choices:
                    c0 = choices[0]
                    txt = c0.get("text", "")
                    if c0.get("finish_reason") is None or txt:
                        if first_token_time is None:
                            first_token_time = now
                        gen_chunks.append(txt)
            end = time.perf_counter()
        finally:
            if monitor:
                nvml_baseline_gib = monitor.get_baseline_gib()
                nvml_peak_gib = monitor.stop()

        full_text = "".join(gen_chunks)
        out_ids = list(self.llm.tokenize(full_text.encode("utf-8"), add_bos=False))
        # create_completion(stream=True) yields 1 chunk per generated token; avoid re-tokenization merge undercounts
        n_gen = len(gen_chunks) if gen_chunks else len(out_ids)

        e2e_latency_s = end - start
        ttft_s = (first_token_time - start) if first_token_time is not None else None
        decode_latency_s = (end - first_token_time) if (first_token_time is not None and n_gen > 1) else None
        decode_thr = calculate_throughput(n_gen - 1, decode_latency_s) if (decode_latency_s and n_gen > 1) else None
        e2e_thr = calculate_throughput(n_gen, e2e_latency_s) if n_gen > 0 else None
        tpot_ms = calculate_tpot(decode_latency_s, n_gen - 1) if (decode_latency_s and n_gen > 1) else None

        return GenerationOutput(
            text=full_text,
            prompt_tokens=prompt_len,
            generated_tokens=n_gen,
            generated_token_ids=out_ids,
            batch_size=1,
            ttft_s=ttft_s,
            decode_latency_s=decode_latency_s,
            e2e_latency_s=e2e_latency_s,
            decode_throughput_tok_s=decode_thr,
            e2e_throughput_tok_s=e2e_thr,
            tpot_ms=tpot_ms,
            pytorch_peak_allocated_gib=None,
            pytorch_peak_reserved_gib=None,
            nvml_peak_used_gib=nvml_peak_gib,
            nvml_baseline_used_gib=nvml_baseline_gib,
        )

    def shutdown(self) -> None:
        self.llm = None


class LlamaCppServingAdapter(BaseServingAdapter):
    """Adapter for llama-server OpenAI-compatible HTTP endpoints."""

    def backend_name(self) -> str:
        return "llamacpp"

    def endpoint_path(self) -> str:
        return "/v1/completions"

    def build_completion_payload(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        stream: bool = True,
        temperature: float = 0.0,
        ignore_eos: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if ignore_eos:
            payload["ignore_eos"] = True
        return payload
