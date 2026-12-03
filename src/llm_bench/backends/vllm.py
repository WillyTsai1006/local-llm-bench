from __future__ import annotations

import gc
import importlib
import importlib.util
import sys
import time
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
from llm_bench.gpu import NvmlMemoryMonitor, get_system_info
from llm_bench.metrics import calculate_throughput


def _detect_vllm_package():
    spec = importlib.util.find_spec("vllm")
    if spec is None:
        return None
    try:
        return importlib.import_module("vllm")
    except Exception:
        return None


def check_vllm_hardware_compatibility() -> tuple[bool, list[str]]:
    """Inspect local Python, CUDA, GPU compute capability, Tensor Cores, and VRAM constraints."""
    reasons: list[str] = []
    if sys.version_info >= (3, 13):
        reasons.append(
            f"Local Python is {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}; "
            "upstream prebuilt vLLM wheels typically target Python 3.9-3.12."
        )
    if not TORCH_AVAILABLE or torch is None or not torch.cuda.is_available():
        reasons.append("CUDA PyTorch runtime is not available; vLLM requires PyTorch with CUDA on an NVIDIA GPU.")
    else:
        cap = torch.cuda.get_device_capability(0)
        vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        name = torch.cuda.get_device_name(0)
        if cap < (7, 0):
            reasons.append(f"GPU '{name}' compute capability {cap[0]}.{cap[1]} < 7.0 minimum.")
        if "1650" in name:
            reasons.append(
                f"GPU '{name}' (Turing TU117, SM {cap[0]}.{cap[1]}) has no Tensor Cores; "
                "FlashAttention-2 requires SM >= 8.0 and vLLM kernels assume Tensor Core hardware."
            )
        if vram_gib < 4.5:
            reasons.append(
                f"Total VRAM is {vram_gib:.2f} GiB; default vLLM PagedAttention + runtime buffers "
                "require tight memory tuning (--gpu-memory-utilization <= 0.65 --enforce-eager) or >= 6-8 GiB VRAM."
            )
    return (len(reasons) == 0), reasons


class VLLMBackend(BaseInferenceBackend):
    """Offline vLLM backend with explicit hardware/VRAM/Python compatibility gating."""

    def __init__(self) -> None:
        self.llm = None
        self.model_name = ""
        self.max_model_len = 2048
        self.resolved_model_revision: str | None = None
        self.max_position_embeddings: int | None = None

    def capabilities(self) -> BackendCapabilities:
        pkg = _detect_vllm_package()
        installed = pkg is not None
        version = getattr(pkg, "__version__", None) if pkg else None
        hw_ok, reasons = check_vllm_hardware_compatibility()

        unavailable: dict[str, str] = {}
        if not installed:
            unavailable["offline"] = "Package 'vllm' is not installed in this Python environment."
        if not hw_ok:
            unavailable["local_gpu"] = " | ".join(reasons)
        unavailable["remote_serving_note"] = "Use VLLMServingAdapter with `llm-bench serve-bench --remote` to benchmark an external vLLM server."

        return BackendCapabilities(
            name="vllm",
            version=version,
            installed=installed,
            hardware_compatible=hw_ok,
            execution_modes=["serving"] if not installed else ["offline", "serving"],
            supported_precisions=["float16", "bfloat16", "float32"],
            supports_quantization=["awq", "gptq", "fp8", "bitsandbytes"],
            supports_cuda=(TORCH_AVAILABLE and torch is not None and torch.cuda.is_available() and hw_ok),
            supports_cpu=False,
            supports_static_batching=True,
            supports_dynamic_batching=True,
            supports_continuous_batching=True,
            supports_prefix_caching=True,
            unavailable_features=unavailable,
        )

    def load_model(self, config: Any) -> float:
        pkg = _detect_vllm_package()
        if pkg is None:
            hw_ok, reasons = check_vllm_hardware_compatibility()
            detail = " ".join(reasons) if reasons else "Package not installed."
            raise RuntimeError(
                f"VLLMBackend cannot run locally: 'vllm' is not installed. {detail} "
                "For remote validation, start vLLM on a compatible GPU host and run `llm-bench serve-bench --remote`."
            )

        hw_ok, reasons = check_vllm_hardware_compatibility()
        if not hw_ok:
            raise RuntimeError("Local hardware incompatible with vLLM: " + " | ".join(reasons))

        self.model_name = config.model
        self.max_model_len = getattr(config, "n_ctx", 2048)
        self.max_position_embeddings = self.max_model_len

        requested_util = float(getattr(config, "gpu_memory_utilization", 0.75))
        if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                if total_b > 0:
                    free_frac = free_b / total_b
                    safe_max = max(0.15, round(free_frac - 0.08, 2))
                    if requested_util > safe_max:
                        requested_util = safe_max
            except Exception:
                pass

        revision = getattr(config, "model_revision", "main")
        start = time.perf_counter()
        self.llm = pkg.LLM(
            model=config.model,
            revision=revision,
            dtype=getattr(config, "precision", "float16"),
            max_model_len=self.max_model_len,
            gpu_memory_utilization=requested_util,
            enforce_eager=getattr(config, "enforce_eager", True),
            seed=getattr(config, "seed", 42),
        )
        end = time.perf_counter()

        resolved_rev: str | None = None
        try:
            mc = getattr(getattr(self.llm, "llm_engine", None), "model_config", None)
            hf_cfg = getattr(mc, "hf_config", None)
            resolved_rev = getattr(hf_cfg, "_commit_hash", None) or getattr(mc, "revision", None)
        except Exception:
            resolved_rev = None
        self.resolved_model_revision = resolved_rev or revision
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
            raise RuntimeError("VLLMBackend model must be loaded before calling generate().")

        pkg = _detect_vllm_package()
        if pkg is None:
            raise RuntimeError("vllm package unavailable.")

        if fixed_prompt_tokens is not None and fixed_prompt_tokens > 0:
            tok = self.llm.get_tokenizer()
            eos_id = getattr(tok, "eos_token_id", None)
            base_token = getattr(tok, "bos_token_id", None)
            fill_token = 100 if 100 != eos_id else 101
            if base_token is None:
                base_token = fill_token
            token_ids = [base_token] + [fill_token] * max(fixed_prompt_tokens - 1, 0)
            token_ids = token_ids[:fixed_prompt_tokens]
            try:
                from vllm.inputs import TokensPrompt
                prompt_item: Any = TokensPrompt(prompt_token_ids=token_ids)
            except Exception:
                prompt_item = {"prompt_token_ids": token_ids}
            prompts: list[Any] = [prompt_item] * batch_size
        else:
            prompts = [prompt] * batch_size

        if max_new_tokens == 0:
            prompt_len = fixed_prompt_tokens if (fixed_prompt_tokens is not None and fixed_prompt_tokens > 0) else len(self.llm.get_tokenizer().encode(prompt))
            return GenerationOutput(
                text="",
                prompt_tokens=prompt_len,
                generated_tokens=0,
                generated_token_ids=[],
                batch_size=batch_size,
                ttft_s=None,
                decode_latency_s=None,
                e2e_latency_s=0.0,
                decode_throughput_tok_s=None,
                e2e_throughput_tok_s=None,
                tpot_ms=None,
            )

        sampling_params = pkg.SamplingParams(
            max_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            ignore_eos=ignore_eos,
            seed=seed,
        )

        monitor = NvmlMemoryMonitor(interval=telemetry_interval) if (enable_telemetry and TORCH_AVAILABLE and torch is not None and torch.cuda.is_available()) else None
        if monitor:
            monitor.start()

        nvml_peak_gib: float | None = None
        nvml_baseline_gib: float | None = None
        try:
            start = time.perf_counter()
            outputs = self.llm.generate(prompts, sampling_params, use_tqdm=False)
            end = time.perf_counter()
        finally:
            if monitor:
                nvml_baseline_gib = monitor.get_baseline_gib()
                nvml_peak_gib = monitor.stop()

        first = outputs[0]
        prompt_len = len(first.prompt_token_ids)
        gen_ids = list(first.outputs[0].token_ids)
        text = first.outputs[0].text
        total_gen = sum(len(o.outputs[0].token_ids) for o in outputs)
        e2e_latency_s = end - start

        # Offline vLLM.generate() batches prefill+decode in a single call without per-token timestamps
        return GenerationOutput(
            text=text,
            prompt_tokens=prompt_len,
            generated_tokens=len(gen_ids),
            generated_token_ids=gen_ids,
            batch_size=batch_size,
            ttft_s=None,
            decode_latency_s=None,
            e2e_latency_s=e2e_latency_s,
            decode_throughput_tok_s=None,
            e2e_throughput_tok_s=calculate_throughput(total_gen, e2e_latency_s) if total_gen > 0 else None,
            tpot_ms=None,
            nvml_peak_used_gib=nvml_peak_gib,
            nvml_baseline_used_gib=nvml_baseline_gib,
        )

    def shutdown(self) -> None:
        if self.llm is not None:
            engine = getattr(self.llm, "llm_engine", None)
            engine_core = getattr(engine, "engine_core", None)
            if engine_core is not None and hasattr(engine_core, "shutdown"):
                try:
                    engine_core.shutdown()
                except Exception:
                    pass
        self.llm = None
        gc.collect()
        if TORCH_AVAILABLE and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


class VLLMServingAdapter(BaseServingAdapter):
    """Adapter for OpenAI-compatible vLLM HTTP endpoints (`/v1/completions`)."""

    def backend_name(self) -> str:
        return "vllm"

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
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if ignore_eos:
            payload["ignore_eos"] = True
        return payload
