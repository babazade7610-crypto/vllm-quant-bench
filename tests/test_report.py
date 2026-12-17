"""Unit tests for JSON round-trip and Markdown comparison rendering."""

from __future__ import annotations

from pathlib import Path

from vllm_quant_bench.config import (
    BenchmarkConfig,
    BenchmarkReport,
    ConcurrencyLevelResult,
    HardwareInfo,
    VramSampleSummary,
)
from vllm_quant_bench.report import (
    load_report_json,
    render_comparison_markdown,
    save_report_json,
)


def _sample_report(engine: str, model: str, quant: str, tps: float) -> BenchmarkReport:
    return BenchmarkReport(
        hardware=HardwareInfo(
            gpu_name="NVIDIA GeForce RTX 4050 Laptop GPU",
            vram_used_mib=120.0,
            vram_total_mib=6141.0,
            driver_version="621.14",
            python_version="3.12.0",
            platform="Linux-WSL2",
        ),
        config=BenchmarkConfig(
            engine=engine,
            base_url="http://127.0.0.1:8000/v1",
            model=model,
            quantization=quant,
        ),
        levels=[
            ConcurrencyLevelResult(
                concurrency=4,
                total_requests=16,
                success_count=16,
                error_count=0,
                wall_time_s=4.0,
                total_output_tokens=int(tps * 4.0),
                throughput_tps=tps,
                ttft_p50_ms=85.5,
                ttft_p95_ms=130.2,
                tpot_p50_ms=14.1,
                tpot_p95_ms=19.8,
                vram=VramSampleSummary(
                    baseline_mib=2100.0,
                    peak_mib=4850.0,
                    total_mib=6141.0,
                    peak_gpu_util_pct=96.0,
                    sample_count=20,
                ),
            )
        ],
    )


def test_json_round_trip(tmp_path: Path) -> None:
    report = _sample_report("vllm", "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "AWQ-4bit", 142.5)
    out_path = tmp_path / "report.json"

    save_report_json(report, out_path)
    loaded = load_report_json(out_path)

    assert loaded.config.engine == "vllm"
    assert loaded.config.model == "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    assert loaded.levels[0].throughput_tps == 142.5


def test_render_comparison_markdown_two_engines() -> None:
    r1 = _sample_report("vllm", "Qwen/Qwen2.5-1.5B-Instruct-AWQ", "AWQ-4bit", 142.5)
    r2 = _sample_report("ollama", "qwen2.5:1.5b", "GGUF-Q4_K_M", 78.0)

    md = render_comparison_markdown([r1, r2])

    assert "| Engine | Model | Quant | Concurrency |" in md
    assert "| vllm | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | AWQ-4bit | 4 |" in md
    assert "| ollama | `qwen2.5:1.5b` | GGUF-Q4_K_M | 4 |" in md
    assert "4850" in md
