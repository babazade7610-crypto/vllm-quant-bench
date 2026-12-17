"""Percentile and concurrency-level metric aggregation."""

from __future__ import annotations

import math

from vllm_quant_bench.config import (
    ConcurrencyLevelResult,
    RequestMetric,
    VramSampleSummary,
)


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile p in [0, 100], or None if empty."""
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    if not values:
        return None

    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]

    rank = (p / 100.0) * (len(ordered) - 1)
    lower_idx = math.floor(rank)
    upper_idx = math.ceil(rank)
    if lower_idx == upper_idx:
        return ordered[lower_idx]

    weight = rank - lower_idx
    return ordered[lower_idx] + weight * (ordered[upper_idx] - ordered[lower_idx])


def aggregate_level(
    concurrency: int,
    results: list[RequestMetric],
    wall_time_s: float,
    vram: VramSampleSummary | None,
) -> ConcurrencyLevelResult:
    """Aggregate individual RequestMetrics for one concurrency wave."""
    successes = [r for r in results if r.ok]
    errors = len(results) - len(successes)

    ttft_values = [r.ttft_ms for r in successes if r.ttft_ms is not None]
    tpot_values = [r.tpot_ms for r in successes if r.tpot_ms is not None]
    e2e_values = [r.e2e_ms for r in successes]

    total_output_tokens = sum(r.output_tokens for r in successes)
    throughput_tps = (total_output_tokens / wall_time_s) if wall_time_s > 0 else 0.0

    per_req_tps = [
        r.output_tokens / (r.e2e_ms / 1000.0)
        for r in successes
        if r.output_tokens > 0 and r.e2e_ms > 0
    ]
    mean_per_req_tps = (sum(per_req_tps) / len(per_req_tps)) if per_req_tps else None

    checked = [r for r in successes if r.quality_passed is not None]
    passed = [r for r in checked if r.quality_passed]
    quality_pass_rate = (100.0 * len(passed) / len(checked)) if checked else None

    def _cat_rate(category: str) -> float | None:
        cat_items = [r for r in checked if r.category == category]
        if not cat_items:
            return None
        return 100.0 * sum(1 for r in cat_items if r.quality_passed) / len(cat_items)

    return ConcurrencyLevelResult(
        concurrency=concurrency,
        total_requests=len(results),
        success_count=len(successes),
        error_count=errors,
        wall_time_s=wall_time_s,
        total_output_tokens=total_output_tokens,
        throughput_tps=throughput_tps,
        mean_per_request_tps=mean_per_req_tps,
        ttft_p50_ms=percentile(ttft_values, 50.0),
        ttft_p95_ms=percentile(ttft_values, 95.0),
        ttft_p99_ms=percentile(ttft_values, 99.0),
        tpot_p50_ms=percentile(tpot_values, 50.0),
        tpot_p95_ms=percentile(tpot_values, 95.0),
        e2e_p50_ms=percentile(e2e_values, 50.0),
        e2e_p95_ms=percentile(e2e_values, 95.0),
        quality_checked=len(checked),
        quality_passed=len(passed),
        quality_pass_rate_pct=quality_pass_rate,
        json_valid_pct=_cat_rate("structured_json"),
        code_syntax_pct=_cat_rate("coding"),
        long_ctx_recall_pct=_cat_rate("long_context"),
        vram=vram,
        requests=results,
    )
