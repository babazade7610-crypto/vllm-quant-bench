"""JSON serialization and Markdown report rendering for benchmark results."""

from __future__ import annotations

from pathlib import Path

from vllm_quant_bench.config import BenchmarkReport, ConcurrencyLevelResult


def save_report_json(report: BenchmarkReport, path: Path) -> None:
    """Save a BenchmarkReport as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_report_json(path: Path) -> BenchmarkReport:
    """Load a BenchmarkReport from a JSON file."""
    return BenchmarkReport.model_validate_json(path.read_text(encoding="utf-8"))


def _fmt(value: float | None, decimals: int = 1) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{decimals}f}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1f}%"


def _format_level_row(
    *,
    engine: str,
    model: str,
    quant: str,
    level: ConcurrencyLevelResult,
    include_engine: bool,
) -> str:
    peak_vram = _fmt(level.vram.peak_mib, 0) if level.vram else "N/A"
    ok_ratio = f"{level.success_count}/{level.total_requests}"
    cols: list[str] = []
    if include_engine:
        cols.extend([engine, f"`{model}`", quant])
    cols.extend(
        [
            str(level.concurrency),
            ok_ratio,
            _fmt(level.ttft_p50_ms),
            _fmt(level.ttft_p95_ms),
            _fmt(level.tpot_p50_ms),
            _fmt(level.tpot_p95_ms),
            _fmt(level.throughput_tps),
            _fmt_pct(level.quality_pass_rate_pct),
            peak_vram,
        ]
    )
    return "| " + " | ".join(cols) + " |"


def _category_rate(report: BenchmarkReport, category: str) -> str:
    items = [
        r
        for level in report.levels
        for r in level.requests
        if r.ok and r.category == category and r.quality_passed is not None
    ]
    if not items:
        return "N/A"
    passed = sum(1 for r in items if r.quality_passed)
    return f"{100.0 * passed / len(items):.1f}% ({passed}/{len(items)})"


def render_single_markdown(report: BenchmarkReport) -> str:
    """Render a single BenchmarkReport as GitHub-flavored Markdown."""
    hw = report.hardware
    gpu_line = (
        f"{hw.gpu_name} ({hw.vram_total_mib:.0f} MiB VRAM, driver {hw.driver_version})"
        if hw.gpu_name and hw.vram_total_mib is not None
        else "CPU / No NVIDIA GPU detected"
    )
    lines = [
        f"# Benchmark Report: {report.config.engine} (`{report.config.model}`)",
        "",
        f"- **Hardware:** {gpu_line}",
        f"- **Quantization:** {report.config.quantization}",
        f"- **Max tokens:** {report.config.max_tokens} | "
        f"**Temperature:** {report.config.temperature}",
        f"- **Timestamp (UTC):** {report.created_at.isoformat()}",
        "",
        "| Concurrency | OK | TTFT p50 (ms) | TTFT p95 (ms) | "
        "TPOT p50 (ms) | TPOT p95 (ms) | Throughput (tok/s) | Quality (%) | Peak VRAM (MiB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for level in report.levels:
        lines.append(
            _format_level_row(
                engine=report.config.engine,
                model=report.config.model,
                quant=report.config.quantization,
                level=level,
                include_engine=False,
            )
        )
    return "\n".join(lines) + "\n"


def render_comparison_markdown(reports: list[BenchmarkReport]) -> str:
    """Render a unified Markdown comparison table across one or more BenchmarkReports."""
    if not reports:
        raise ValueError("At least one report is required for comparison")

    hw = reports[0].hardware
    gpu_line = (
        f"{hw.gpu_name} ({hw.vram_total_mib:.0f} MiB VRAM, driver {hw.driver_version})"
        if hw.gpu_name and hw.vram_total_mib is not None
        else "CPU / No NVIDIA GPU detected"
    )
    lines = [
        "# LLM Serving Benchmark Comparison",
        "",
        f"- **Reference Hardware:** {gpu_line}",
        "",
        "| Engine | Model | Quant | Concurrency | OK | TTFT p50 (ms) | TTFT p95 (ms) | "
        "TPOT p50 (ms) | TPOT p95 (ms) | Throughput (tok/s) | Quality (%) | Peak VRAM (MiB) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: |",
    ]
    for report in reports:
        for level in report.levels:
            lines.append(
                _format_level_row(
                    engine=report.config.engine,
                    model=report.config.model,
                    quant=report.config.quantization,
                    level=level,
                    include_engine=True,
                )
            )

    has_quality = any(
        r.quality_passed is not None
        for rep in reports
        for lvl in rep.levels
        for r in lvl.requests
    )
    if has_quality:
        lines.extend(
            [
                "",
                "## Quality Breakdown (All Waves Combined)",
                "",
                "| Engine | Model | Quant | JSON Valid | Code Syntax | Long-Ctx Recall |",
                "| :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for report in reports:
            lines.append(
                "| "
                + " | ".join(
                    [
                        report.config.engine,
                        f"`{report.config.model}`",
                        report.config.quantization,
                        _category_rate(report, "structured_json"),
                        _category_rate(report, "coding"),
                        _category_rate(report, "long_context"),
                    ]
                )
                + " |"
            )

    return "\n".join(lines) + "\n"
