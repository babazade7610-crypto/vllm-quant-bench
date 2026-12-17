"""Unit tests for deterministic quality checks and YAML profile loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from vllm_quant_bench.evals import (
    check_json_valid,
    check_long_context_recall,
    check_python_syntax,
    evaluate_response,
)
from vllm_quant_bench.prompts import load_profile


def test_check_json_valid_variants() -> None:
    ok_raw, err_raw = check_json_valid('{"engine": "vllm", "vram_gb": 3.6}')
    assert ok_raw is True and err_raw is None

    ok_fence, err_fence = check_json_valid('```json\n[{"step": 1, "check": "gpu"}]\n```')
    assert ok_fence is True and err_fence is None

    ok_wrapped, _ = check_json_valid('Here is the JSON:\n{"a": 1}')
    assert ok_wrapped is True

    ok_bad, err_bad = check_json_valid('{"broken": [1, 2')
    assert ok_bad is False and err_bad is not None


def test_check_python_syntax_variants() -> None:
    ok_raw, _ = check_python_syntax("def add(a: int, b: int) -> int:\n    return a + b\n")
    assert ok_raw is True

    ok_fence, _ = check_python_syntax("```python\nx = [i * 2 for i in range(5)]\n```")
    assert ok_fence is True

    ok_bad, err_bad = check_python_syntax("def broken(:\n    pass")
    assert ok_bad is False and err_bad is not None and "SyntaxError" in err_bad


def test_check_long_context_recall_and_dispatch() -> None:
    ok, _ = check_long_context_recall(
        "The GPU has 6141 MiB VRAM and uses MarlinLinearKernel.",
        ["6141", "marlinlinearkernel"],
    )
    assert ok is True

    ok_miss, err = check_long_context_recall("Only 6141 MiB", ["6141", "0.85"])
    assert ok_miss is False and err is not None and "0.85" in err

    open_res, open_note = evaluate_response("short_qa", "Anything goes")
    assert open_res is None and open_note is None


def test_load_profile_success_and_missing(tmp_path: Path) -> None:
    profiles_file = tmp_path / "profiles.yaml"
    profiles_file.write_text(
        "profiles:\n  demo:\n    engine: vllm\n    model: Qwen/Demo\n",
        encoding="utf-8",
    )

    prof = load_profile(profiles_file, "demo")
    assert prof["engine"] == "vllm"
    assert prof["model"] == "Qwen/Demo"

    with pytest.raises(KeyError, match="demo"):
        load_profile(profiles_file, "unknown")
