import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from llm_bench.result import load_json, load_result_any, save_json


def test_load_missing_file_raises(tmp_path: Path):
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_json(str(missing))
    with pytest.raises(FileNotFoundError):
        load_result_any(str(missing))


def test_load_invalid_json_raises(tmp_path: Path):
    bad = tmp_path / "corrupt.json"
    bad.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_json(str(bad))
    with pytest.raises(json.JSONDecodeError):
        load_result_any(str(bad))


def test_load_invalid_schema_raises(tmp_path: Path):
    bad_schema = tmp_path / "bad_schema.json"
    save_json({"schema_version": "1.0.0", "unexpected": True}, str(bad_schema))
    with pytest.raises(ValidationError):
        load_json(str(bad_schema))

    bad_v2 = tmp_path / "bad_v2.json"
    save_json({"schema_version": "2.0.0", "mode": "invalid_mode"}, str(bad_v2))
    with pytest.raises(ValidationError):
        load_result_any(str(bad_v2))
