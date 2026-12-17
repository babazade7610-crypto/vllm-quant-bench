"""Unit tests for universal hardware tiers, profiles, CPU plotting, and bench targets."""

from __future__ import annotations

from pathlib import Path

import pytest
import typer

from vllm_quant_bench.cli import _fallback_model_for_engine, _resolve_bench_targets
from vllm_quant_bench.config import (
    BenchmarkConfig,
    BenchmarkReport,
    ConcurrencyLevelResult,
    HardwareInfo,
)
from vllm_quant_bench.plotting import plot_comparison
from vllm_quant_bench.prompts import list_profiles
from vllm_quant_bench.vram import _classify_nvidia_tier, recommend_hardware_tier


def test_classify_and_recommend_all_hardware_tiers() -> None:
    assert _classify_nvidia_tier(6141.0) == "gpu_6gb"
    assert _classify_nvidia_tier(12288.0) == "gpu_8_12gb"
    assert _classify_nvidia_tier(24576.0) == "gpu_16_24gb"
    assert _classify_nvidia_tier(81920.0) == "gpu_40gb_plus"

    cpu_rec = recommend_hardware_tier(
        HardwareInfo(
            accelerator="cpu",
            hardware_tier="cpu_only",
            python_version="3.12.16",
            platform="Linux-x86_64",
        )
    )
    assert "ollama" in cpu_rec.recommended_engines
    assert "vllm" not in cpu_rec.recommended_engines
    assert cpu_rec.recommended_concurrency == [1, 2]

    mac_16_rec = recommend_hardware_tier(
        HardwareInfo(
            accelerator="mps",
            hardware_tier="apple_silicon",
            host_ram_gib=16.0,
            python_version="3.12.16",
            platform="macOS-arm64",
        )
    )
    assert mac_16_rec.recommended_models == ["qwen2.5:1.5b", "qwen2.5:3b"]

    mac_32_rec = recommend_hardware_tier(
        HardwareInfo(
            accelerator="mps",
            hardware_tier="apple_silicon",
            host_ram_gib=32.0,
            python_version="3.12.16",
            platform="macOS-arm64",
        )
    )
    assert mac_32_rec.recommended_models == ["qwen2.5:3b", "qwen2.5:7b"]

    for tier, expected_ctx in (
        ("gpu_6gb", 2048),
        ("gpu_8_12gb", 4096),
        ("gpu_16_24gb", 4096),
        ("gpu_40gb_plus", 8192),
    ):
        rec = recommend_hardware_tier(
            HardwareInfo(
                accelerator="cuda",
                hardware_tier=tier,
                python_version="3.12.16",
                platform="Linux",
            )
        )
        assert rec.recommended_engines == ["vllm", "ollama"]
        assert rec.recommended_context_len == expected_ctx


def test_list_profiles_includes_all_tiers() -> None:
    profiles_path = Path(__file__).resolve().parents[1] / "configs" / "profiles.yaml"
    profs = list_profiles(profiles_path)
    tiers = {str(cfg.get("tier")) for cfg in profs.values()}
    assert {"cpu_only", "apple_silicon", "gpu_6gb", "gpu_8_12gb", "gpu_16_24gb", "any"}.issubset(
        tiers
    )


def test_plot_comparison_single_cpu_report(tmp_path: Path) -> None:
    cpu_report = BenchmarkReport(
        hardware=HardwareInfo(
            accelerator="cpu",
            cpu_model="Generic x86_64",
            host_ram_gib=16.0,
            hardware_tier="cpu_only",
            python_version="3.12.16",
            platform="Linux",
        ),
        config=BenchmarkConfig(
            engine="ollama",
            base_url="http://127.0.0.1:11434/v1",
            model="qwen2.5:0.5b",
            quantization="GGUF-Q4_K_M",
        ),
        levels=[
            ConcurrencyLevelResult(
                concurrency=c,
                total_requests=8,
                success_count=8,
                error_count=0,
                wall_time_s=4.0,
                total_output_tokens=80,
                throughput_tps=20.0,
                ttft_p50_ms=120.0,
                ttft_p95_ms=210.0,
                tpot_p50_ms=45.0,
                tpot_p95_ms=60.0,
                quality_checked=4,
                quality_passed=4,
                quality_pass_rate_pct=100.0,
                vram=None,
            )
            for c in (1, 2)
        ],
    )
    out = tmp_path / "cpu_only.png"
    plot_comparison([cpu_report], out)
    data = out.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"


def test_resolve_bench_targets_modes() -> None:
    assert _resolve_bench_targets("vllm", vllm_status="offline", ollama_status="offline") == [
        "vllm"
    ]
    assert _resolve_bench_targets("ollama", vllm_status="offline", ollama_status="offline") == [
        "ollama"
    ]
    assert _resolve_bench_targets("both", vllm_status="offline", ollama_status="offline") == [
        "vllm",
        "ollama",
    ]
    assert _resolve_bench_targets("auto", vllm_status="online", ollama_status="offline") == [
        "vllm"
    ]
    assert _resolve_bench_targets("auto", vllm_status="offline", ollama_status="online") == [
        "ollama"
    ]
    assert _resolve_bench_targets("auto", vllm_status="online", ollama_status="online") == [
        "vllm",
        "ollama",
    ]

    with pytest.raises(typer.BadParameter):
        _resolve_bench_targets("auto", vllm_status="offline", ollama_status="offline")


def test_fallback_model_for_engine_matches_format() -> None:
    tiers = (
        "cpu_only",
        "apple_silicon",
        "gpu_6gb",
        "gpu_8_12gb",
        "gpu_16_24gb",
        "gpu_40gb_plus",
    )
    for tier in tiers:
        rec = recommend_hardware_tier(
            HardwareInfo(
                accelerator="cuda" if tier.startswith("gpu_") else "cpu",
                hardware_tier=tier,
                python_version="3.12.16",
                platform="Linux",
            )
        )
        vllm_fb = _fallback_model_for_engine("vllm", rec.recommended_models)
        ollama_fb = _fallback_model_for_engine("ollama", rec.recommended_models)
        assert "/" in vllm_fb
        assert ":" in ollama_fb
