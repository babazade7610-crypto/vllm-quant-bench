"""Deterministic output quality checks for structured JSON, Python syntax, and recall."""

from __future__ import annotations

import ast
import json
import re

_FENCE_RE = re.compile(r"```(?:json|python|py)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE)


def strip_code_fence(text: str) -> str:
    """Extract code block contents if wrapped in markdown fences, else return trimmed text."""
    stripped = text.strip()
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def check_json_valid(text: str) -> tuple[bool, str | None]:
    """Validate that text parses as JSON (stripping optional markdown fences)."""
    candidate = strip_code_fence(text)
    if not candidate:
        return False, "empty output"
    try:
        json.loads(candidate)
        return True, None
    except json.JSONDecodeError as exc:
        # Fallback: extract outermost object or array if the model added brief wrapper text
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start = candidate.find(open_ch)
            end = candidate.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    json.loads(candidate[start : end + 1])
                    return True, None
                except json.JSONDecodeError:
                    pass
        return False, f"invalid JSON: {exc.msg}"


def check_python_syntax(text: str) -> tuple[bool, str | None]:
    """Validate Python syntax using ast.parse on fenced code or raw output."""
    candidate = strip_code_fence(text)
    if not candidate:
        return False, "empty output"
    try:
        ast.parse(candidate)
        return True, None
    except SyntaxError as exc:
        return False, f"SyntaxError line {exc.lineno}: {exc.msg}"


def check_long_context_recall(
    text: str,
    expected_keywords: list[str],
) -> tuple[bool, str | None]:
    """Check case-insensitively that all expected factual keywords appear in the reply."""
    if not expected_keywords:
        return True, None
    lowered = text.lower()
    missing = [kw for kw in expected_keywords if kw.lower() not in lowered]
    if missing:
        return False, f"missing keywords: {', '.join(missing)}"
    return True, None


def evaluate_response(
    category: str,
    text: str,
    expected_keywords: list[str] | None = None,
) -> tuple[bool | None, str | None]:
    """Run deterministic quality checks for verifiable prompt categories."""
    if category == "structured_json":
        return check_json_valid(text)
    if category == "coding":
        return check_python_syntax(text)
    if category == "long_context":
        return check_long_context_recall(text, expected_keywords or [])
    return None, None
