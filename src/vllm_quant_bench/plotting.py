"""Publication-grade 2x2 PNG benchmark chart generation."""

from __future__ import annotations

import os
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ and not os.access(Path.home() / ".config", os.W_OK):
    os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from vllm_quant_bench.config import BenchmarkReport  # noqa: E402

_PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2"]


def _series_label(report: BenchmarkReport) -> str:
    return f"{report.config.engine} ({report.config.quantization})"


def _overall_quality_pct(report: BenchmarkReport) -> float:
    checked = sum(lvl.quality_checked for lvl in report.levels)
    passed = sum(lvl.quality_passed for lvl in report.levels)
    return (100.0 * passed / checked) if checked > 0 else 0.0


def _peak_vram_mib(report: BenchmarkReport) -> float:
    peaks = [lvl.vram.peak_mib for lvl in report.levels if lvl.vram is not None]
    return max(peaks) if peaks else 0.0


def plot_comparison(reports: list[BenchmarkReport], out_path: Path) -> Path:
    """Render a 2x2 PNG chart comparing throughput, TPOT, TTFT, and VRAM/quality."""
    if not reports:
        raise ValueError("At least one report is required to plot")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    fig.patch.set_facecolor("white")

    hw = reports[0].hardware
    subtitle = (
        f"{hw.gpu_name} ({hw.vram_total_mib:.0f} MiB VRAM)"
        if hw.gpu_name and hw.vram_total_mib is not None
        else "Benchmark Comparison"
    )
    fig.suptitle(
        f"vllm-quant-bench: Serving Throughput, Latency & Quality\n{subtitle}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax_tps, ax_tpot = axes[0]
    ax_ttft, ax_vram = axes[1]

    all_concurrencies = sorted({lvl.concurrency for r in reports for lvl in r.levels})
    x_positions = list(range(len(all_concurrencies)))
    x_labels = [f"C={c}" for c in all_concurrencies]

    for idx, report in enumerate(reports):
        color = _PALETTE[idx % len(_PALETTE)]
        label = _series_label(report)
        by_c = {lvl.concurrency: lvl for lvl in report.levels}

        tps_vals = [by_c[c].throughput_tps if c in by_c else 0.0 for c in all_concurrencies]
        tpot_vals = [
            by_c[c].tpot_p50_ms if (c in by_c and by_c[c].tpot_p50_ms is not None) else 0.0
            for c in all_concurrencies
        ]
        ttft_p50 = [
            by_c[c].ttft_p50_ms if (c in by_c and by_c[c].ttft_p50_ms is not None) else 0.0
            for c in all_concurrencies
        ]
        ttft_p95 = [
            by_c[c].ttft_p95_ms if (c in by_c and by_c[c].ttft_p95_ms is not None) else 0.0
            for c in all_concurrencies
        ]

        y_offset = 7 if idx % 2 == 0 else -13
        ax_tps.plot(x_positions, tps_vals, marker="o", linewidth=2.2, color=color, label=label)
        for x, y in zip(x_positions, tps_vals, strict=True):
            ax_tps.annotate(
                f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, y_offset),
                ha="center",
                fontsize=8,
                color=color,
            )

        ax_tpot.plot(x_positions, tpot_vals, marker="s", linewidth=2.2, color=color, label=label)
        for x, y in zip(x_positions, tpot_vals, strict=True):
            ax_tpot.annotate(
                f"{y:.1f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, y_offset),
                ha="center",
                fontsize=8,
                color=color,
            )

        ax_ttft.plot(
            x_positions,
            ttft_p50,
            marker="o",
            linewidth=2.0,
            color=color,
            label=f"{label} p50",
        )
        ax_ttft.plot(
            x_positions,
            ttft_p95,
            marker="^",
            linestyle="--",
            linewidth=1.8,
            color=color,
            alpha=0.8,
            label=f"{label} p95",
        )

    ax_tps.set_title("Total Throughput (higher is better)", fontsize=11, fontweight="bold")
    ax_tps.set_ylabel("Tokens / sec")
    ax_tps.set_xticks(x_positions, x_labels)
    ax_tps.margins(y=0.18)
    ax_tps.grid(True, linestyle=":", alpha=0.5)
    ax_tps.legend(fontsize=8)

    ax_tpot.set_title("Decode Latency: TPOT p50 (lower is better)", fontsize=11, fontweight="bold")
    ax_tpot.set_ylabel("ms / token")
    ax_tpot.set_xticks(x_positions, x_labels)
    ax_tpot.margins(y=0.18)
    ax_tpot.grid(True, linestyle=":", alpha=0.5)
    ax_tpot.legend(fontsize=8)

    ax_ttft.set_title("Prefill Tail Latency: TTFT p50 vs p95", fontsize=11, fontweight="bold")
    ax_ttft.set_ylabel("ms")
    ax_ttft.set_xticks(x_positions, x_labels)
    ax_ttft.grid(True, linestyle=":", alpha=0.5)
    ax_ttft.legend(fontsize=7.5, ncol=2)

    # Bottom-right: Peak VRAM (MiB) vs Quality Pass Rate (%) dual-axis summary
    engine_idx = list(range(len(reports)))
    engine_names = [_series_label(r) for r in reports]
    vram_peaks = [_peak_vram_mib(r) for r in reports]
    has_vram_flags = [
        any(lvl.vram is not None for lvl in r.levels) for r in reports
    ]
    quality_rates = [_overall_quality_pct(r) for r in reports]

    width = 0.35
    bars_vram = ax_vram.bar(
        [x - width / 2 for x in engine_idx],
        vram_peaks,
        width=width,
        color="#3b82f6",
        label="Peak VRAM (MiB)",
    )
    ax_vram.set_ylabel("Peak VRAM (MiB)", color="#1d4ed8")
    max_vram = max(vram_peaks) if vram_peaks else 0.0
    ax_vram.set_ylim(0, max_vram * 1.18 if max_vram > 0 else 100.0)
    ax_vram.set_xticks(engine_idx, engine_names)
    ax_vram.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax_qual = ax_vram.twinx()
    bars_qual = ax_qual.bar(
        [x + width / 2 for x in engine_idx],
        quality_rates,
        width=width,
        color="#16a34a",
        label="Quality Pass (%)",
    )
    ax_qual.set_ylabel("Quality Pass Rate (%)", color="#15803d")
    ax_qual.set_ylim(0, 115)

    for bar, has_vram in zip(bars_vram, has_vram_flags, strict=True):
        h = bar.get_height()
        label_text = f"{h:.0f}" if has_vram else "N/A\n(CPU/MPS)"
        ax_vram.annotate(
            label_text,
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )
    for bar in bars_qual:
        h = bar.get_height()
        ax_qual.annotate(
            f"{h:.1f}%",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=8,
        )

    ax_vram.set_title("Peak VRAM & Deterministic Quality Gate", fontsize=11, fontweight="bold")
    handles1, labels1 = ax_vram.get_legend_handles_labels()
    handles2, labels2 = ax_qual.get_legend_handles_labels()
    ax_vram.legend(handles1 + handles2, labels1 + labels2, fontsize=8, loc="upper right")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path
