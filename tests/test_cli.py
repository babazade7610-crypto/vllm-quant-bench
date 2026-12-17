"""Unit tests for CLI input sanitization and machine-readable JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

import vllm_quant_bench.cli as cli_mod
from vllm_quant_bench import __version__
from vllm_quant_bench.cli import _sanitize_utf8, app


def test_sanitize_utf8_preserves_azerbaijani_and_drops_surrogates() -> None:
    valid = "Əla, şəkil, öyrən, ğüçşı"
    assert _sanitize_utf8(valid) == valid

    corrupted = "salam\udcc9 dünya"
    cleaned = _sanitize_utf8(corrupted)
    assert cleaned == "salam dünya"

    encoded = json.dumps({"text": cleaned}, ensure_ascii=False).encode("utf-8")
    assert b"salam" in encoded


def test_cli_doctor_json_output(monkeypatch) -> None:
    monkeypatch.setattr(cli_mod, "_probe_endpoint", lambda _url: ("offline", "mocked"))
    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert {"hardware", "recommendation", "endpoints"} <= set(payload.keys())
    assert len(payload["endpoints"]) == 3
    assert all(ep["status"] == "offline" for ep in payload["endpoints"])


def test_cli_profiles_json_output() -> None:
    profiles_path = Path(__file__).resolve().parents[1] / "configs" / "profiles.yaml"
    runner = CliRunner()
    result = runner.invoke(app, ["profiles", "--profiles-file", str(profiles_path), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "detected_tier" in payload
    assert isinstance(payload["profiles"], list)
    assert len(payload["profiles"]) >= 10
    assert all("matches_host" in item and "name" in item for item in payload["profiles"])


def test_cli_version_flag() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"vllm-quant-bench {__version__}" in result.stdout
