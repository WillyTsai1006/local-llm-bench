import time
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest
import torch

from llm_bench.backends.base import BackendCapabilities, BaseInferenceBackend, GenerationOutput
from llm_bench.backends.transformers import TransformersBackend
from llm_bench.benchmark import run_benchmark_experiment
from llm_bench.config import BenchmarkConfig, load_config_file
from llm_bench.gpu import NvmlMemoryMonitor


class _FakeDeterministicBackend(BaseInferenceBackend):
    """Deterministic fake backend for testing warm-up exclusion, cold separation, and edge cases."""

    def __init__(self, latencies: list[float], gen_tokens: int = 16, raise_on_call: int | None = None):
        self._latencies = list(latencies)
        self._gen_tokens = gen_tokens
        self._raise_on_call = raise_on_call
        self._calls = 0
        self.shutdown_called = False

    def load_model(self, config) -> float:
        return 0.25

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(name="fake", supported_precisions=["float32"])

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
        self._calls += 1
        if self._raise_on_call is not None and self._calls == self._raise_on_call:
            raise RuntimeError("Injected inference failure")
        lat = self._latencies[min(self._calls - 1, len(self._latencies) - 1)]
        n_gen = min(max_new_tokens, self._gen_tokens)
        ttft = lat * 0.2 if n_gen >= 1 else None
        dec_lat = lat * 0.8 if n_gen >= 2 else None
        dec_thr = ((n_gen - 1) * batch_size / dec_lat) if (dec_lat and n_gen >= 2) else None
        e2e_thr = (n_gen * batch_size / lat) if n_gen >= 1 else None
        tpot = ((dec_lat / (n_gen - 1)) * 1000.0) if (dec_lat and n_gen >= 2) else None
        return GenerationOutput(
            text="fake output",
            prompt_tokens=fixed_prompt_tokens or 8,
            generated_tokens=n_gen,
            generated_token_ids=list(range(10, 10 + n_gen)),
            batch_size=batch_size,
            ttft_s=ttft,
            decode_latency_s=dec_lat,
            e2e_latency_s=lat,
            decode_throughput_tok_s=dec_thr,
            e2e_throughput_tok_s=e2e_thr,
            tpot_ms=tpot,
        )

    def shutdown(self) -> None:
        self.shutdown_called = True


def test_warmup_and_cold_exclusion_in_aggregation():
    # call 1: cold=10.0, call 2: warmup=5.0, calls 3..5: measured=[1.0, 2.0, 3.0]
    fake = _FakeDeterministicBackend([10.0, 5.0, 1.0, 2.0, 3.0], gen_tokens=16)
    cfg = BenchmarkConfig(model="fake-model", runs=3, warmup_runs=1, max_new_tokens=16, enable_telemetry=False)
    res = run_benchmark_experiment(cfg, backend_instance=fake)

    assert fake.shutdown_called is True
    assert res.summary.first_inference_latency_s == pytest.approx(10.0)
    assert res.summary.model_load_latency_s == pytest.approx(0.25)
    assert res.summary.e2e_latency_s.mean == pytest.approx(2.0)
    assert res.summary.e2e_latency_s.median == pytest.approx(2.0)
    assert res.summary.e2e_latency_s.min == pytest.approx(1.0)
    assert res.summary.e2e_latency_s.max == pytest.approx(3.0)
    assert len(res.runs) == 5
    assert res.runs[0].is_cold is True
    assert res.runs[1].is_warmup is True
    assert all(not r.is_cold and not r.is_warmup for r in res.runs[2:])


def test_single_token_and_zero_token_semantics():
    fake_one = _FakeDeterministicBackend([0.5, 0.5], gen_tokens=1)
    cfg_one = BenchmarkConfig(model="fake", runs=1, warmup_runs=0, max_new_tokens=1, enable_telemetry=False)
    res_one = run_benchmark_experiment(cfg_one, backend_instance=fake_one)
    assert res_one.runs[1].generated_tokens == 1
    assert res_one.summary.ttft_s is not None
    assert res_one.summary.decode_latency_s is None
    assert res_one.summary.decode_throughput_tok_s is None
    assert res_one.summary.tpot_ms is None
    assert res_one.summary.e2e_throughput_tok_s is not None

    fake_zero = _FakeDeterministicBackend([0.1, 0.1], gen_tokens=0)
    cfg_zero = BenchmarkConfig(model="fake", runs=1, warmup_runs=0, max_new_tokens=0, enable_telemetry=False)
    res_zero = run_benchmark_experiment(cfg_zero, backend_instance=fake_zero)
    assert res_zero.runs[1].generated_tokens == 0
    assert res_zero.summary.ttft_s is None
    assert res_zero.summary.decode_throughput_tok_s is None
    assert res_zero.summary.e2e_throughput_tok_s is None
    assert res_zero.summary.tpot_ms is None


def test_backend_shutdown_on_exception():
    fake = _FakeDeterministicBackend([1.0, 1.0], raise_on_call=2)
    cfg = BenchmarkConfig(model="fake", runs=2, warmup_runs=0, max_new_tokens=8, enable_telemetry=False)
    with pytest.raises(RuntimeError, match="Injected inference failure"):
        run_benchmark_experiment(cfg, backend_instance=fake)
    assert fake.shutdown_called is True


def test_nvml_monitor_exception_cleanup():
    monitor = NvmlMemoryMonitor(interval=0.005)
    with patch("llm_bench.gpu.NVML_AVAILABLE", True), \
         patch("llm_bench.gpu.nvmlInit") as mock_init, \
         patch("llm_bench.gpu.nvmlDeviceGetHandleByIndex", return_value="h"), \
         patch("llm_bench.gpu.nvmlDeviceGetMemoryInfo", return_value=MagicMock(used=1024**3)), \
         patch("llm_bench.gpu.nvmlShutdown") as mock_shutdown:
        with pytest.raises(ValueError, match="boom"):
            with monitor:
                time.sleep(0.02)
                assert monitor._initialized is True
                assert monitor._thread is not None and monitor._thread.is_alive()
                raise ValueError("boom")
        assert monitor._initialized is False
        assert not monitor._thread.is_alive()
        mock_init.assert_called_once()
        mock_shutdown.assert_called_once()


def test_config_yaml_and_json_loading(tmp_path: Path):
    yaml_path = tmp_path / "bench.yaml"
    yaml_path.write_text("model: Qwen/Qwen2.5-0.5B\nruns: 3\nprecision: float16\n", encoding="utf-8")
    cfg = load_config_file(str(yaml_path), BenchmarkConfig)
    assert cfg.model == "Qwen/Qwen2.5-0.5B"
    assert cfg.runs == 3

    json_path = tmp_path / "bench.json"
    json_path.write_text('{"model": "Qwen/Qwen2.5-0.5B", "max_new_tokens": 16}', encoding="utf-8")
    cfg2 = load_config_file(str(json_path), BenchmarkConfig)
    assert cfg2.max_new_tokens == 16


@pytest.mark.gpu
def test_gpu_manual_decode_matches_hf_generate_token_ids():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    backend = TransformersBackend()
    cfg = BenchmarkConfig(
        model="Qwen/Qwen2.5-0.5B",
        precision="float16",
        device="cuda",
        local_files_only=True,
        max_new_tokens=16,
    )
    backend.load_model(cfg)
    try:
        prompt = "Explain Linux virtual memory in simple terms."
        # 1. Fixed-length (ignore_eos=True) parity check
        manual_fixed = backend.generate(
            prompt=prompt,
            max_new_tokens=16,
            ignore_eos=True,
            temperature=0.0,
            enable_telemetry=False,
        )
        inputs = backend.tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            hf_fixed = backend.model.generate(
                **inputs,
                max_new_tokens=16,
                min_new_tokens=16,
                do_sample=False,
                use_cache=True,
                pad_token_id=backend.tokenizer.pad_token_id,
            )
        hf_fixed_ids = hf_fixed[0, inputs["input_ids"].shape[1]:].tolist()
        assert manual_fixed.generated_token_ids == hf_fixed_ids
        assert manual_fixed.generated_tokens == 16

        # 2. Natural EOS policy (ignore_eos=False) parity check
        eos_prompt = "Say just the word hello and stop."
        manual_nat = backend.generate(
            prompt=eos_prompt,
            max_new_tokens=24,
            ignore_eos=False,
            temperature=0.0,
            enable_telemetry=False,
        )
        inputs_nat = backend.tokenizer(eos_prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            hf_nat = backend.model.generate(
                **inputs_nat,
                max_new_tokens=24,
                do_sample=False,
                use_cache=True,
                pad_token_id=backend.tokenizer.pad_token_id,
            )
        hf_nat_ids = hf_nat[0, inputs_nat["input_ids"].shape[1]:].tolist()
        assert manual_nat.generated_token_ids == hf_nat_ids

        # 3. Synthetic exact token lengths check
        for target_len in [1, 16, 32, 128]:
            out = backend.generate(
                prompt=prompt,
                max_new_tokens=2,
                fixed_prompt_tokens=target_len,
                ignore_eos=True,
                enable_telemetry=False,
            )
            assert out.prompt_tokens == target_len
            assert out.generated_tokens == 2

        # 4. Zero-token and single-token on GPU
        out_zero = backend.generate(prompt=prompt, max_new_tokens=0, enable_telemetry=False)
        assert out_zero.generated_tokens == 0
        assert out_zero.ttft_s is None
        assert out_zero.decode_throughput_tok_s is None

        out_one = backend.generate(prompt=prompt, max_new_tokens=1, enable_telemetry=False)
        assert out_one.generated_tokens == 1
        assert out_one.ttft_s is not None
        assert out_one.decode_throughput_tok_s is None
        assert out_one.tpot_ms is None

        # 5. Context length boundary validation
        if backend.max_position_embeddings is not None:
            with pytest.raises(ValueError, match="max_position_embeddings"):
                backend.generate(
                    prompt=prompt,
                    max_new_tokens=backend.max_position_embeddings + 10,
                    enable_telemetry=False,
                )

        # 6. Static batching (batch_size=2) parity check vs HF model.generate()
        batched_manual = backend.generate(
            prompt=prompt,
            max_new_tokens=8,
            ignore_eos=True,
            batch_size=2,
            temperature=0.0,
            enable_telemetry=False,
        )
        batched_ids = inputs["input_ids"].expand(2, -1).contiguous()
        batched_mask = inputs["attention_mask"].expand(2, -1).contiguous()
        with torch.inference_mode():
            hf_batched = backend.model.generate(
                input_ids=batched_ids,
                attention_mask=batched_mask,
                max_new_tokens=8,
                min_new_tokens=8,
                do_sample=False,
                use_cache=True,
                pad_token_id=backend.tokenizer.pad_token_id,
            )
        hf_batched_row0 = hf_batched[0, batched_ids.shape[1]:].tolist()
        assert batched_manual.batch_size == 2
        assert batched_manual.generated_token_ids == hf_batched_row0

        # 7. Explicit KV-cache sequence length verification
        with torch.inference_mode():
            prefill_out = backend.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=True)
            use_cache_attr = hasattr(prefill_out, "cache") and prefill_out.cache is not None
            cache = prefill_out.cache if use_cache_attr else prefill_out.past_key_values
            assert cache.get_seq_length() == inputs["input_ids"].shape[1]
            nxt = torch.argmax(prefill_out.logits[:, -1, :], dim=-1, keepdim=True)
            mask2 = torch.ones((1, inputs["input_ids"].shape[1] + 1), device="cuda", dtype=inputs["attention_mask"].dtype)
            step_kwargs = {"input_ids": nxt, "attention_mask": mask2, "use_cache": True}
            if use_cache_attr:
                step_kwargs["cache"] = cache
            else:
                step_kwargs["past_key_values"] = cache
            step_out = backend.model(**step_kwargs)
            cache2 = step_out.cache if use_cache_attr else step_out.past_key_values
            assert cache2.get_seq_length() == inputs["input_ids"].shape[1] + 1
    finally:
        backend.shutdown()
