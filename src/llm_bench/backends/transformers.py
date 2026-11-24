import time
from typing import Any
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from llm_bench.backends.base import BackendCapabilities, BaseInferenceBackend, GenerationOutput
from llm_bench.config import BenchmarkConfig
from llm_bench.gpu import NvmlMemoryMonitor
from llm_bench.metrics import calculate_throughput, calculate_tpot


class TransformersBackend(BaseInferenceBackend):
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = ""
        self.precision_dtype = torch.float16

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="transformers",
            supported_precisions=["float16", "bfloat16", "float32"],
            supports_quantization=["bitsandbytes", "awq", "gptq"],
            supports_cuda=torch.cuda.is_available(),
            supports_cpu=True,
            supports_continuous_batching=False,
            supports_prefix_caching=False,
        )

    def load_model(self, config: BenchmarkConfig) -> float:
        self.model_name = config.model
        self.device = config.device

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

        if self.device == "cuda" and torch.cuda.is_available():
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
            torch_dtype=self.precision_dtype,
            **load_kwargs,
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.perf_counter()

        return end - start

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        ignore_eos: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        fixed_prompt_tokens: int | None = None,
        enable_telemetry: bool = True,
        telemetry_interval: float = 0.01,
    ) -> GenerationOutput:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded before calling generate().")

        if fixed_prompt_tokens is not None and fixed_prompt_tokens > 0:
            # Generate synthetic prompt of exact token length using repeated tokens
            tokens = [self.tokenizer.bos_token_id or 1] + [100] * (fixed_prompt_tokens - 1)
            input_ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        else:
            inputs = self.tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

        prompt_len = inputs["input_ids"].shape[1]

        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        memory_monitor = NvmlMemoryMonitor(interval=telemetry_interval) if enable_telemetry else None
        if memory_monitor:
            memory_monitor.start()

        generated_token_ids: list[int] = []
        eos_id = self.tokenizer.eos_token_id

        with torch.inference_mode():
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()

            # Prefill Phase
            outputs = self.model(**inputs, use_cache=True)
            logits = outputs.logits[:, -1, :]

            if temperature == 0.0 or top_p == 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            first_token_time = time.perf_counter()

            token_val = int(next_token.item())
            generated_token_ids.append(token_val)

            cache = outputs.cache if hasattr(outputs, "cache") and outputs.cache is not None else outputs.past_key_values
            current_token = next_token

            # Decode Phase
            # Pre-allocate attention mask tensor growth to avoid reallocations
            seq_len = inputs["attention_mask"].shape[1]
            attention_mask = inputs["attention_mask"]

            for step in range(max_new_tokens - 1):
                if not ignore_eos and token_val == eos_id:
                    break

                # Append 1 column to attention_mask
                new_mask_col = torch.ones((attention_mask.shape[0], 1), device=self.device, dtype=attention_mask.dtype)
                attention_mask = torch.cat([attention_mask, new_mask_col], dim=1)

                step_kwargs: dict[str, Any] = {
                    "input_ids": current_token,
                    "attention_mask": attention_mask,
                    "use_cache": True,
                }
                if hasattr(outputs, "cache") and outputs.cache is not None:
                    step_kwargs["cache"] = cache
                else:
                    step_kwargs["past_key_values"] = cache

                outputs = self.model(**step_kwargs)
                logits = outputs.logits[:, -1, :]

                if temperature == 0.0 or top_p == 0.0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    probs = torch.softmax(logits / max(temperature, 1e-5), dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                token_val = int(next_token.item())
                generated_token_ids.append(token_val)

                cache = outputs.cache if hasattr(outputs, "cache") and outputs.cache is not None else outputs.past_key_values
                current_token = next_token

            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.perf_counter()

            nvml_peak_gib = memory_monitor.stop() if memory_monitor else None

        ttft_s = first_token_time - start
        e2e_latency_s = end - start
        decode_latency_s = end - first_token_time

        gen_tokens_count = len(generated_token_ids)
        decode_tokens_count = max(gen_tokens_count - 1, 0)

        decode_throughput = calculate_throughput(tokens=decode_tokens_count, seconds=decode_latency_s) if decode_tokens_count > 0 else None
        e2e_throughput = calculate_throughput(tokens=gen_tokens_count, seconds=e2e_latency_s) if gen_tokens_count > 0 else None
        tpot_ms = calculate_tpot(decode_latency_s=decode_latency_s, decode_tokens=decode_tokens_count)

        text = self.tokenizer.decode(generated_token_ids, skip_special_tokens=True)

        pytorch_allocated_gib = None
        pytorch_reserved_gib = None
        if self.device == "cuda" and torch.cuda.is_available():
            pytorch_allocated_gib = torch.cuda.max_memory_allocated() / (1024**3)
            pytorch_reserved_gib = torch.cuda.max_memory_reserved() / (1024**3)

        return GenerationOutput(
            text=text,
            prompt_tokens=prompt_len,
            generated_tokens=gen_tokens_count,
            generated_token_ids=generated_token_ids,
            ttft_s=ttft_s,
            decode_latency_s=decode_latency_s,
            e2e_latency_s=e2e_latency_s,
            decode_throughput_tok_s=decode_throughput,
            e2e_throughput_tok_s=e2e_throughput,
            tpot_ms=tpot_ms,
            pytorch_peak_allocated_gib=pytorch_allocated_gib,
            pytorch_peak_reserved_gib=pytorch_reserved_gib,
            nvml_peak_used_gib=nvml_peak_gib,
        )

    def shutdown(self) -> None:
        self.model = None
        self.tokenizer = None
        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
