"""Prompt loading, deterministic round-robin selection, and YAML profile lookup."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from vllm_quant_bench.config import PromptItem


def load_prompts(path: Path) -> list[PromptItem]:
    """Load prompt items from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    items: list[PromptItem] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path} at line {line_num}: {exc}") from exc
            items.append(PromptItem.model_validate(data))

    if not items:
        raise ValueError(f"No prompts found in {path}")
    return items


def select_prompts(prompts: list[PromptItem], count: int) -> list[PromptItem]:
    """Select `count` prompts deterministically via round-robin cycling."""
    if not prompts:
        raise ValueError("Cannot select from an empty prompt list")
    if count <= 0:
        return []
    return [prompts[i % len(prompts)] for i in range(count)]


def list_profiles(profiles_path: Path) -> dict[str, dict[str, Any]]:
    """Return all named profiles from a YAML file."""
    if not profiles_path.exists():
        raise FileNotFoundError(f"Profiles file not found: {profiles_path}")

    raw = yaml.safe_load(profiles_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("profiles"), dict):
        raise ValueError(f"Invalid profiles YAML structure in {profiles_path}")

    return {
        str(name): dict(cfg)
        for name, cfg in raw["profiles"].items()
        if isinstance(cfg, dict)
    }


def load_profile(profiles_path: Path, profile_name: str) -> dict[str, Any]:
    """Load a named benchmark profile from a YAML file."""
    profiles = list_profiles(profiles_path)
    if profile_name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise KeyError(
            f"Profile '{profile_name}' not found in {profiles_path}. "
            f"Available: {available}"
        )

    return dict(profiles[profile_name])
