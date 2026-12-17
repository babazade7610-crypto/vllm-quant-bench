"""Unit tests for CLI input sanitization."""

from __future__ import annotations

import json

from vllm_quant_bench.cli import _sanitize_utf8


def test_sanitize_utf8_preserves_azerbaijani_and_drops_surrogates() -> None:
    valid = "Əla, şəkil, öyrən, ğüçşı"
    assert _sanitize_utf8(valid) == valid

    corrupted = "salam\udcc9 dünya"
    cleaned = _sanitize_utf8(corrupted)
    assert cleaned == "salam dünya"

    encoded = json.dumps({"text": cleaned}, ensure_ascii=False).encode("utf-8")
    assert b"salam" in encoded
