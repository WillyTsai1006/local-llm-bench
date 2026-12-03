from typer.testing import CliRunner
from llm_bench.cli import app

runner = CliRunner()


def test_cli_system():
    result = runner.invoke(app, ["system"])
    assert result.exit_code == 0
    assert "System & Hardware Information" in result.stdout
    assert "Python" in result.stdout


def test_cli_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "system" in result.stdout
    assert "backends" in result.stdout
    assert "run" in result.stdout
    assert "sweep" in result.stdout
    assert "compare" in result.stdout
    assert "serve-bench" in result.stdout
    assert "plot" in result.stdout


def test_cli_invalid_params():
    res_runs = runner.invoke(app, ["run", "--runs", "0"])
    assert res_runs.exit_code != 0

    res_prec = runner.invoke(app, ["run", "--precision", "fp8_invalid"])
    assert res_prec.exit_code != 0
