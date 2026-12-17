"""Integration tests for the benchmark runner warmup and concurrency wave orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import vllm_quant_bench.runner as runner_mod
from vllm_quant_bench.config import BenchmarkConfig, HardwareInfo, RequestMetric, VramSampleSummary


class _DummyVramMonitor:
    def __init__(self, interval_s: float = 0.1) -> None:
        self.interval_s = interval_s

    async def __aenter__(self) -> _DummyVramMonitor:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def summary(self) -> VramSampleSummary:
        return VramSampleSummary(
            baseline_mib=1500.0,
            peak_mib=2400.0,
            total_mib=6141.0,
            peak_gpu_util_pct=85.0,
            sample_count=4,
        )


@pytest.mark.asyncio
async def test_run_benchmark_warmup_excluded_and_waves_aggregated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(
        "\n".join(
            [
                json.dumps({"id": "j1", "category": "structured_json", "prompt": "Return JSON"}),
                json.dumps({"id": "c1", "category": "coding", "prompt": "Write Python"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    calls: list[str] = []

    async def fake_send(client, *, prompt, **kwargs) -> RequestMetric:
        calls.append(prompt.id)
        return RequestMetric(
            prompt_id=prompt.id,
            category=prompt.category,
            ok=True,
            status_code=200,
            ttft_ms=25.0,
            tpot_ms=8.0,
            e2e_ms=105.0,
            output_tokens=11,
            token_count_source="usage",
            quality_passed=True,
        )

    monkeypatch.setattr(runner_mod, "send_streaming_request", fake_send)
    monkeypatch.setattr(runner_mod, "VramMonitor", _DummyVramMonitor)
    monkeypatch.setattr(
        runner_mod,
        "query_hardware_info",
        lambda: HardwareInfo(
            accelerator="cuda",
            gpu_name="Mock GPU",
            vram_total_mib=6141.0,
            hardware_tier="gpu_6gb",
            python_version="3.12.16",
            platform="Linux",
        ),
    )

    cfg = BenchmarkConfig(
        engine="vllm",
        base_url="http://127.0.0.1:8000/v1",
        model="mock-model",
        prompts_path=prompts_file,
        concurrency_levels=[1, 4],
        requests_per_level=4,
        warmup_requests=2,
    )
    report = await runner_mod.run_benchmark(cfg)

    # 2 warmup calls + 4 requests for C=1 + 4 requests for C=4 = 10 total calls
    assert len(calls) == 10
    assert len(report.levels) == 2

    lvl1, lvl4 = report.levels
    assert lvl1.concurrency == 1
    assert lvl1.total_requests == 4
    assert lvl1.success_count == 4
    assert lvl1.total_output_tokens == 44
    assert lvl1.quality_pass_rate_pct == pytest.approx(100.0)
    assert lvl1.vram is not None and lvl1.vram.peak_mib == 2400.0

    assert lvl4.concurrency == 4
    assert lvl4.total_requests == 4
    assert lvl4.throughput_tps > 0.0
