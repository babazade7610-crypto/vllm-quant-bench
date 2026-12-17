"""Unit tests for percentile and concurrency-level metric aggregation."""

from __future__ import annotations

import pytest

from vllm_quant_bench.config import RequestMetric, VramSampleSummary
from vllm_quant_bench.metrics import aggregate_level, percentile


def test_percentile_edge_cases_and_interpolation() -> None:
    assert percentile([], 50.0) is None
    assert percentile([42.0], 95.0) == 42.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.0) == 10.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 100.0) == 40.0


def test_percentile_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        percentile([1.0], -1.0)
    with pytest.raises(ValueError):
        percentile([1.0], 101.0)


def test_aggregate_level_counts_and_single_token_tpot() -> None:
    results = [
        RequestMetric(
            prompt_id="p1",
            ok=True,
            status_code=200,
            ttft_ms=100.0,
            tpot_ms=20.0,
            e2e_ms=500.0,
            output_tokens=21,
            token_count_source="usage",
        ),
        RequestMetric(
            prompt_id="p2",
            ok=True,
            status_code=200,
            ttft_ms=200.0,
            tpot_ms=None,  # e.g. single output token
            e2e_ms=200.0,
            output_tokens=1,
            token_count_source="usage",
        ),
        RequestMetric(
            prompt_id="p3",
            ok=False,
            status_code=500,
            e2e_ms=50.0,
            error="HTTP 500",
        ),
    ]
    vram = VramSampleSummary(
        baseline_mib=2000.0,
        peak_mib=3200.0,
        total_mib=6141.0,
        peak_gpu_util_pct=88.0,
        sample_count=5,
    )

    agg = aggregate_level(concurrency=4, results=results, wall_time_s=2.0, vram=vram)

    assert agg.concurrency == 4
    assert agg.total_requests == 3
    assert agg.success_count == 2
    assert agg.error_count == 1
    assert agg.total_output_tokens == 22
    assert agg.throughput_tps == pytest.approx(11.0)
    assert agg.ttft_p50_ms == pytest.approx(150.0)
    assert agg.tpot_p50_ms == pytest.approx(20.0)
    assert agg.vram is not None
    assert agg.vram.peak_mib == 3200.0
