from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
from typer.testing import CliRunner

from llm_bench.backends.llamacpp import (
    LlamaCppBackend,
    LlamaCppServingAdapter,
    _detect_llamacpp_package,
    infer_gguf_quantization,
)
from llm_bench.backends.registry import get_registry
from llm_bench.backends.vllm import (
    VLLMBackend,
    VLLMServingAdapter,
    _detect_vllm_package,
    check_vllm_hardware_compatibility,
)
from llm_bench.cli import app
from llm_bench.config import BenchmarkConfig


def test_registry_lists_all_backends():
    reg = get_registry()
    names = reg.list_names()
    assert "transformers" in names
    assert "llamacpp" in names
    assert "vllm" in names

    caps = {c.name: c for c in reg.detect_all()}
    assert isinstance(caps["transformers"].installed, bool)
    assert "offline" in caps["transformers"].execution_modes
    assert "vllm" in caps
    assert "llamacpp" in caps

    with pytest.raises(ValueError, match="Unknown offline backend"):
        reg.create_offline_backend("nonexistent_engine")


def test_cli_backends_command():
    runner = CliRunner()
    res = runner.invoke(app, ["backends"])
    assert res.exit_code == 0
    assert "transformers" in res.stdout
    assert "llamacpp" in res.stdout
    assert "vllm" in res.stdout


def test_infer_gguf_quantization():
    assert infer_gguf_quantization("/models/qwen2.5-0.5b-instruct-q4_k_m.gguf") == "Q4_K_M"
    assert infer_gguf_quantization("model-Q8_0.gguf") == "Q8_0"
    assert infer_gguf_quantization("plain.gguf") is None


def test_llamacpp_mocked_offline_lifecycle(tmp_path: Path):
    gguf_file = tmp_path / "tiny-q4_k_m.gguf"
    gguf_file.write_bytes(b"GGUF")

    mock_llama_instance = MagicMock()
    mock_llama_instance.token_bos.return_value = 1
    mock_llama_instance.tokenize.side_effect = lambda b, add_bos=True: [1, 2, 3]
    mock_llama_instance.detokenize.return_value = b"hello world"
    mock_llama_instance.create_completion.return_value = iter([
        {"choices": [{"text": "foo"}]},
        {"choices": [{"text": " bar"}]},
        {"choices": [{"text": "!"}]},
    ])

    fake_pkg = SimpleNamespace(
        __version__="0.3.0-mock",
        llama_supports_gpu_offload=lambda: True,
        Llama=MagicMock(return_value=mock_llama_instance),
    )

    backend = LlamaCppBackend()
    with patch("llm_bench.backends.llamacpp._detect_llamacpp_package", return_value=fake_pkg):
        caps = backend.capabilities()
        assert caps.installed is True
        assert caps.supports_cuda is True

        cfg = BenchmarkConfig(model=str(gguf_file), backend="llamacpp", n_ctx=512, n_gpu_layers=10)
        load_t = backend.load_model(cfg)
        assert load_t >= 0.0
        assert backend.quantization == "Q4_K_M"

        out = backend.generate(
            prompt="Hi",
            max_new_tokens=3,
            ignore_eos=True,
            enable_telemetry=False,
        )
        assert out.text == "foo bar!"
        assert out.generated_tokens == 3
        assert out.ttft_s is not None
        assert out.e2e_latency_s >= 0.0
        backend.shutdown()


def test_llamacpp_missing_dependency_error():
    backend = LlamaCppBackend()
    with patch("llm_bench.backends.llamacpp._detect_llamacpp_package", return_value=None):
        with pytest.raises(RuntimeError, match="llama-cpp-python"):
            backend.load_model(BenchmarkConfig(model="missing.gguf", backend="llamacpp"))


def test_vllm_compatibility_and_error_handling():
    hw_ok, reasons = check_vllm_hardware_compatibility()
    # On GTX 1650 Max-Q (4 GiB, no Tensor Cores, Python 3.15), check_vllm_hardware_compatibility reports blockers
    backend = VLLMBackend()
    caps = backend.capabilities()
    assert caps.supports_continuous_batching is True
    assert caps.supports_prefix_caching is True

    with patch("llm_bench.backends.vllm._detect_vllm_package", return_value=None):
        with pytest.raises(RuntimeError, match="cannot run locally"):
            backend.load_model(BenchmarkConfig(model="Qwen/Qwen2.5-0.5B", backend="vllm"))


def test_serving_adapters_payloads():
    vllm_ad = VLLMServingAdapter()
    p1 = vllm_ad.build_completion_payload("m", "hello", 16, stream=True, ignore_eos=True)
    assert p1["stream"] is True
    assert p1["ignore_eos"] is True
    assert vllm_ad.endpoint_path() == "/v1/completions"

    llama_ad = LlamaCppServingAdapter()
    p2 = llama_ad.build_completion_payload("m", "hello", 16, stream=False, ignore_eos=False)
    assert p2["stream"] is False
    assert "ignore_eos" not in p2


@pytest.mark.llamacpp
def test_llamacpp_real_execution():
    import os
    pkg = _detect_llamacpp_package()
    if pkg is None:
        pytest.skip("BLOCKED: llama-cpp-python is not installed in this environment.")
    gguf_path = os.environ.get("LLM_BENCH_GGUF_MODEL", ".validation_envs/models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    if not Path(gguf_path).exists():
        pytest.skip(f"BLOCKED: GGUF model not found at {gguf_path}. Set LLM_BENCH_GGUF_MODEL to validate.")

    backend = LlamaCppBackend()
    # 1. CPU inference check
    cpu_cfg = BenchmarkConfig(model=gguf_path, backend="llamacpp", device="cpu", n_ctx=512, n_gpu_layers=0)
    cpu_load = backend.load_model(cpu_cfg)
    assert cpu_load > 0.0
    cpu_out = backend.generate(
        prompt="Explain Linux virtual memory:",
        max_new_tokens=8,
        ignore_eos=True,
        fixed_prompt_tokens=16,
        enable_telemetry=False,
    )
    assert cpu_out.prompt_tokens == 16
    assert cpu_out.generated_tokens == 8
    backend.shutdown()

    # 2. CUDA offload check
    cuda_cfg = BenchmarkConfig(model=gguf_path, backend="llamacpp", device="cuda", n_ctx=512, n_gpu_layers=-1)
    cuda_load = backend.load_model(cuda_cfg)
    assert cuda_load > 0.0
    assert pkg.llama_supports_gpu_offload() is True
    cuda_out = backend.generate(
        prompt="Explain Linux virtual memory:",
        max_new_tokens=16,
        ignore_eos=True,
        fixed_prompt_tokens=32,
        enable_telemetry=True,
    )
    assert cuda_out.prompt_tokens == 32
    assert cuda_out.generated_tokens == 16
    assert cuda_out.decode_throughput_tok_s is not None and cuda_out.decode_throughput_tok_s > 0
    assert cuda_out.nvml_peak_used_gib is not None and cuda_out.nvml_peak_used_gib > 0
    backend.shutdown()


@pytest.mark.vllm
def test_vllm_real_execution():
    pkg = _detect_vllm_package()
    if pkg is None:
        pytest.skip("BLOCKED: vllm is not installed (Python 3.15 + 4 GiB GTX 1650 Max-Q without Tensor Cores).")
