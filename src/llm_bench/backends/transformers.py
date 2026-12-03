from __future__ import annotations

import time
from typing import Any

try:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ML_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    transformers = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    ML_AVAILABLE = False

from llm_bench.backends.base import (
    BackendCapabilities,
    BaseInferenceBackend,
    BaseServingAdapter,
    GenerationOutput,
)
from llm_bench.config import BenchmarkConfig
from llm_bench.gpu import NvmlMemoryMonitor
from llm_bench.metrics import calculate_throughput, calculate_tpot


class TransformersBackend(BaseInferenceBackend):
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if (ML_AVAILABLE and torch is not None and torch.cuda.is_available()) else "cpu"
        self.model_name = ""
        self.precision_dtype = torch.float16 if (ML_AVAILABLE and torch is not None) else None
        self.resolved_model_revision: str | None = None
        self.resolved_tokenizer_revision: str | None = None
        self.max_position_embeddings: int | None = None

    def capabilities(self) -> BackendCapabilities:
        if not ML_AVAILABLE or torch is None or transformers is None:
            return BackendCapabilities(
                name="transformers",
                version=None,
                installed=False,
                hardware_compatible=True,
                execution_modes=["offline"],
                supported_precisions=["float16", "bfloat16", "float32"],
                supports_quantization=[],
                supports_cuda=False,
                supports_cpu=False,
                unavailable_features={"offline": "Optional extra '[ml]' (torch, transformers) is not installed."},
            )
        cuda_ok = torch.cuda.is_available()
        unavailable: dict[str, str] = {
            "continuous_batching": "Native Hugging Face Transformers loop uses static batching only.",
            "prefix_caching": "Automatic paged prefix caching is not supported in this backend.",
        }
        if not cuda_ok:
            unavailable["cuda"] = "PyTorch CUDA runtime is not available on this host."
        return BackendCapabilities(
            name="transformers",
            version=transformers.__version__,
            installed=True,
            hardware_compatible=True,
            execution_modes=["offline"],
            supported_precisions=["float16", "bfloat16", "float32"],
            supports_quantization=[],
            supports_cuda=cuda_ok,
            supports_cpu=True,
            supports_static_batching=True,
            supports_dynamic_batching=False,
            supports_continuous_batching=False,
            supports_prefix_caching=False,
            unavailable_features=unavailable,
        )

    def load_model(self, config: BenchmarkConfig) -> float:
        if not ML_AVAILABLE or torch is None or AutoModelForCausalLM is None or AutoTokenizer is None:
            raise RuntimeError("TransformersBackend requires optional '[ml]' dependencies (torch, transformers).")
        self.model_name = config.model
        self.device = config.device

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{self.device}' but CUDA is not available.")

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.precision_dtype = dtype_map.get(config.precision, torch.float16)

        tokenizer_id = config.tokenizer or config.model

        load_kwargs: dict[str, Any] = {
            "revision": config.model_revision,
        }
        if config.local_files_only:
            load_kwargs["local_files_only"] = True

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_id,
            revision=config.tokenizer_revision,
            **({"local_files_only": True} if config.local_files_only else {}),
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            config.model,
            dtype=self.precision_dtype,
            **load_kwargs,
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # Record resolved metadata
        cfg_obj = getattr(self.model, "config", None)
        self.resolved_model_revision = getattr(cfg_obj, "_commit_hash", None) or config.model_revision
        self.resolved_tokenizer_revision = getattr(self.tokenizer, "init_kwargs", {}).get("_commit_hash") or config.tokenizer_revision
        self.max_position_embeddings = getattr(cfg_obj, "max_position_embeddings", None)

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()

        return end - start

    def _prepare_inputs(self, prompt: str, fixed_prompt_tokens: int | None, batch_size: int) -> dict[str, torch.Tensor]:
        if fixed_prompt_tokens is not None and fixed_prompt_tokens > 0:
            # Construct exact token length deterministically without tokenizer merge drift
            base_token = self.tokenizer.bos_token_id
            if base_token is None:
                # Fallback to a valid non-EOS token id
                base_token = 100 if 100 != self.tokenizer.eos_token_id else 101
            fill_token = 100 if 100 != self.tokenizer.eos_token_id else 101
            if fixed_prompt_tokens == 1:
                tokens = [base_token]
            else:
                tokens = [base_token] + [fill_token] * (fixed_prompt_tokens - 1)
            input_ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

        if batch_size > 1:
            input_ids = input_ids.expand(batch_size, -1).contiguous()
            attention_mask = attention_mask.expand(batch_size, -1).contiguous()

        return {"input_ids": input_ids, "attention_mask": attention_mask}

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
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded before calling generate().")

        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        if seed is not None:
            torch.manual_seed(seed)
            if self.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        inputs = self._prepare_inputs(prompt, fixed_prompt_tokens, batch_size)
        prompt_len = int(inputs["input_ids"].shape[1])

        if self.max_position_embeddings is not None:
            total_seq = prompt_len + max_new_tokens
            if total_seq > self.max_position_embeddings:
                raise ValueError(
                    f"Requested total sequence length ({prompt_len} + {max_new_tokens} = {total_seq}) "
                    f"exceeds model max_position_embeddings ({self.max_position_embeddings})."
                )

        is_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()

        memory_monitor = NvmlMemoryMonitor(interval=telemetry_interval) if (enable_telemetry and is_cuda) else None
        if memory_monitor:
            memory_monitor.start()

        nvml_peak_gib: float | None = None
        nvml_baseline_gib: float | None = None

        try:
            if max_new_tokens == 0:
                if is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                if is_cuda:
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                nvml_baseline_gib = memory_monitor.get_baseline_gib() if memory_monitor else None
                nvml_peak_gib = memory_monitor.stop() if memory_monitor else None
                return GenerationOutput(
                    text="",
                    prompt_tokens=prompt_len,
                    generated_tokens=0,
                    generated_token_ids=[],
                    batch_size=batch_size,
                    ttft_s=None,
                    decode_latency_s=None,
                    e2e_latency_s=t1 - t0,
                    decode_throughput_tok_s=None,
                    e2e_throughput_tok_s=None,
                    tpot_ms=None,
                    pytorch_peak_allocated_gib=torch.cuda.max_memory_allocated() / (1024**3) if is_cuda else None,
                    pytorch_peak_reserved_gib=torch.cuda.max_memory_reserved() / (1024**3) if is_cuda else None,
                    nvml_peak_used_gib=nvml_peak_gib,
                    nvml_baseline_used_gib=nvml_baseline_gib,
                )

            eos_id = self.tokenizer.eos_token_id
            # Pre-allocate full attention mask buffer once to avoid per-step torch.cat churn
            total_capacity = prompt_len + max_new_tokens
            full_attention_mask = torch.ones(
                (batch_size, total_capacity),
                device=self.device,
                dtype=inputs["attention_mask"].dtype,
            )
            full_attention_mask[:, :prompt_len] = inputs["attention_mask"]

            token_tensors: list[torch.Tensor] = []

            with torch.inference_mode():
                if is_cuda:
                    torch.cuda.synchronize()
                start = time.perf_counter()

                # Prefill Phase
                outputs = self.model(
                    input_ids=inputs["input_ids"],
                    attention_mask=full_attention_mask[:, :prompt_len],
                    use_cache=True,
                )
                logits = outputs.logits[:, -1, :]
                next_token = self._select_next_token(logits, temperature, top_p)

                if is_cuda:
                    torch.cuda.synchronize()
                first_token_time = time.perf_counter()

                token_tensors.append(next_token)

                use_cache_attr = hasattr(outputs, "cache") and outputs.cache is not None
                cache = outputs.cache if use_cache_attr else outputs.past_key_values
                current_token = next_token

                # Check if first token was EOS under natural-EOS policy (only batch=1 early stop)
                stopped_early = False
                if not ignore_eos and eos_id is not None and batch_size == 1:
                    if int(next_token[0, 0].item()) == eos_id:
                        stopped_early = True

                # Decode Phase
                if not stopped_early:
                    for step in range(max_new_tokens - 1):
                        cur_mask = full_attention_mask[:, : prompt_len + step + 1]
                        step_kwargs: dict[str, Any] = {
                            "input_ids": current_token,
                            "attention_mask": cur_mask,
                            "use_cache": True,
                        }
                        if use_cache_attr:
                            step_kwargs["cache"] = cache
                        else:
                            step_kwargs["past_key_values"] = cache

                        outputs = self.model(**step_kwargs)
                        logits = outputs.logits[:, -1, :]
                        next_token = self._select_next_token(logits, temperature, top_p)
                        token_tensors.append(next_token)

                        cache = outputs.cache if use_cache_attr else outputs.past_key_values
                        current_token = next_token

                        if not ignore_eos and eos_id is not None and batch_size == 1:
                            if int(next_token[0, 0].item()) == eos_id:
                                break

                if is_cuda:
                    torch.cuda.synchronize()
                end = time.perf_counter()

            # Convert collected GPU token tensors once outside timed region
            stacked = torch.cat(token_tensors, dim=1)  # (batch_size, gen_steps)
            first_seq_ids = [int(t) for t in stacked[0].tolist()]
            gen_steps = len(first_seq_ids)
            total_gen_tokens = gen_steps * batch_size

            ttft_s = first_token_time - start
            e2e_latency_s = end - start
            decode_latency_s = (end - first_token_time) if gen_steps > 1 else None

            decode_tokens_total = max(gen_steps - 1, 0) * batch_size
            decode_throughput = (
                calculate_throughput(tokens=decode_tokens_total, seconds=decode_latency_s)
                if (decode_tokens_total > 0 and decode_latency_s is not None)
                else None
            )
            e2e_throughput = (
                calculate_throughput(tokens=total_gen_tokens, seconds=e2e_latency_s)
                if total_gen_tokens > 0
                else None
            )
            tpot_ms = (
                calculate_tpot(decode_latency_s=decode_latency_s, decode_tokens=max(gen_steps - 1, 0))
                if (decode_latency_s is not None and gen_steps > 1)
                else None
            )

            text = self.tokenizer.decode(first_seq_ids, skip_special_tokens=True)

            pytorch_allocated_gib = torch.cuda.max_memory_allocated() / (1024**3) if is_cuda else None
            pytorch_reserved_gib = torch.cuda.max_memory_reserved() / (1024**3) if is_cuda else None
        finally:
            if memory_monitor is not None:
                nvml_baseline_gib = memory_monitor.get_baseline_gib()
                nvml_peak_gib = memory_monitor.stop()

        return GenerationOutput(
            text=text,
            prompt_tokens=prompt_len,
            generated_tokens=gen_steps,
            generated_token_ids=first_seq_ids,
            batch_size=batch_size,
            ttft_s=ttft_s,
            decode_latency_s=decode_latency_s,
            e2e_latency_s=e2e_latency_s,
            decode_throughput_tok_s=decode_throughput,
            e2e_throughput_tok_s=e2e_throughput,
            tpot_ms=tpot_ms,
            pytorch_peak_allocated_gib=pytorch_allocated_gib,
            pytorch_peak_reserved_gib=pytorch_reserved_gib,
            nvml_peak_used_gib=nvml_peak_gib,
            nvml_baseline_used_gib=nvml_baseline_gib,
        )

    @staticmethod
    def _select_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
        if temperature == 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        scaled = logits / max(temperature, 1e-5)
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            scaled = scaled.masked_fill(indices_to_remove, float("-inf"))
        probs = torch.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def shutdown(self) -> None:
        self.model = None
        self.tokenizer = None
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def stream_generate(
        self,
        prompt: str,
        max_new_tokens: int,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        """Yield (token_id, decoded_piece, prompt_len) token-by-token for live SSE serving."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded before calling stream_generate().")
        inputs = self._prepare_inputs(prompt, fixed_prompt_tokens=None, batch_size=1)
        prompt_len = int(inputs["input_ids"].shape[1])
        if max_new_tokens <= 0:
            return

        eos_id = self.tokenizer.eos_token_id
        full_attention_mask = torch.ones(
            (1, prompt_len + max_new_tokens),
            device=self.device,
            dtype=inputs["attention_mask"].dtype,
        )
        full_attention_mask[:, :prompt_len] = inputs["attention_mask"]

        with torch.inference_mode():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=full_attention_mask[:, :prompt_len],
                use_cache=True,
            )
            next_token = self._select_next_token(outputs.logits[:, -1, :], temperature, top_p)
            tid = int(next_token[0, 0].item())
            yield tid, self.tokenizer.decode([tid], skip_special_tokens=False), prompt_len

            if not ignore_eos and eos_id is not None and tid == eos_id:
                return

            use_cache_attr = hasattr(outputs, "cache") and outputs.cache is not None
            cache = outputs.cache if use_cache_attr else outputs.past_key_values
            current_token = next_token

            for step in range(max_new_tokens - 1):
                cur_mask = full_attention_mask[:, : prompt_len + step + 1]
                step_kwargs: dict[str, Any] = {
                    "input_ids": current_token,
                    "attention_mask": cur_mask,
                    "use_cache": True,
                }
                if use_cache_attr:
                    step_kwargs["cache"] = cache
                else:
                    step_kwargs["past_key_values"] = cache

                outputs = self.model(**step_kwargs)
                next_token = self._select_next_token(outputs.logits[:, -1, :], temperature, top_p)
                tid = int(next_token[0, 0].item())
                yield tid, self.tokenizer.decode([tid], skip_special_tokens=False), prompt_len

                cache = outputs.cache if use_cache_attr else outputs.past_key_values
                current_token = next_token
                if not ignore_eos and eos_id is not None and tid == eos_id:
                    return


class OpenAIServingAdapter(BaseServingAdapter):
    """Default OpenAI-compatible HTTP serving payload builder."""

    def __init__(self, name: str = "openai"):
        self._name = name

    def backend_name(self) -> str:
        return self._name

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
