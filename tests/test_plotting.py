"""Unit tests for 2x2 PNG benchmark chart generation."""

from __future__ import annotations

from pathlib import Path

from vllm_quant_bench.config import (
    BenchmarkConfig,
    BenchmarkReport,
    ConcurrencyLevelResult,
    HardwareInfo,
    VramSampleSummary,
)
from vllm_quant_bench.plotting import plot_comparison


def _make_report(engine: str, quant: str, base_tps: float) -> BenchmarkReport:
    return BenchmarkReport(
        hardware=HardwareInfo(
            gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
            vram_used_mib=100.0,
            vram_total_mib=6141.0,
            driver_version="621.14",
            python_version="3.12.16",
            platform="Linux-WSL2",
        ),
        config=BenchmarkConfig(
            engine=engine,
            base_url="http://127.0.0.1:8000/v1",
            model=f"{engine}-model",
            quantization=quant,
        ),
        levels=[
            ConcurrencyLevelResult(
                concurrency=c,
                total_requests=16,
                success_count=16,
                error_count=0,
                wall_time_s=2.0,
                total_output_tokens=int(base_tps * c * 2.0),
                throughput_tps=base_tps * c,
                ttft_p50_ms=20.0 * c,
                ttft_p95_ms=35.0 * c,
                tpot_p50_ms=7.0 + c * 0.2,
                tpot_p95_ms=8.0 + c * 0.3,
                quality_checked=10,
                quality_passed=9,
                quality_pass_rate_pct=90.0,
                vram=VramSampleSummary(
                    baseline_mib=1500.0,
                    peak_mib=3200.0 if engine == "vllm" else 1600.0,
                    total_mib=6141.0,
                    peak_gpu_util_pct=95.0,
                    sample_count=10,
                ),
            )
            for c in (1, 4, 8)
        ],
    )


def test_plot_comparison_creates_valid_png(tmp_path: Path) -> None:
    r1 = _make_report("vllm", "AWQ-4bit", 110.0)
    r2 = _make_report("ollama", "GGUF-Q4_K_M", 50.0)
    out = tmp_path / "charts" / "bench.png"

    result = plot_comparison([r1, r2], out)

    assert result == out
    assert out.exists()
    data = out.read_bytes()
    assert len(data) > 10_000
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
