"""Benchmark execution orchestrator across warmup and concurrency waves."""

from __future__ import annotations

import asyncio
import time

import httpx

from vllm_quant_bench.client import send_streaming_request
from vllm_quant_bench.config import (
    BenchmarkConfig,
    BenchmarkReport,
    ConcurrencyLevelResult,
    PromptItem,
    RequestMetric,
)
from vllm_quant_bench.metrics import aggregate_level
from vllm_quant_bench.prompts import load_prompts, select_prompts
from vllm_quant_bench.vram import VramMonitor, query_hardware_info


async def _run_wave(
    client: httpx.AsyncClient,
    config: BenchmarkConfig,
    prompts: list[PromptItem],
    concurrency: int,
) -> ConcurrencyLevelResult:
    """Execute one concurrency wave bounded by an asyncio.Semaphore."""
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded_request(prompt: PromptItem) -> RequestMetric:
        async with semaphore:
            return await send_streaming_request(
                client,
                base_url=config.base_url,
                api_key=config.api_key,
                model=config.model,
                prompt=prompt,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
            )

    async with VramMonitor(interval_s=config.vram_poll_interval_s) as monitor:
        t_wave_start = time.perf_counter()
        results = await asyncio.gather(*(_bounded_request(p) for p in prompts))
        wall_time_s = time.perf_counter() - t_wave_start

    return aggregate_level(
        concurrency=concurrency,
        results=list(results),
        wall_time_s=wall_time_s,
        vram=monitor.summary(),
    )


async def run_benchmark(config: BenchmarkConfig) -> BenchmarkReport:
    """Run warmup followed by each configured concurrency level and return a report."""
    hardware = query_hardware_info()
    all_prompts = load_prompts(config.prompts_path)

    limits = httpx.Limits(
        max_connections=max(config.concurrency_levels, default=1) + 4,
        max_keepalive_connections=max(config.concurrency_levels, default=1) + 4,
    )
    timeout = httpx.Timeout(config.timeout_s)

    levels: list[ConcurrencyLevelResult] = []
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        if config.warmup_requests > 0:
            warmup_prompts = select_prompts(all_prompts, config.warmup_requests)
            for prompt in warmup_prompts:
                await send_streaming_request(
                    client,
                    base_url=config.base_url,
                    api_key=config.api_key,
                    model=config.model,
                    prompt=prompt,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                )

        for concurrency in config.concurrency_levels:
            wave_count = max(config.requests_per_level, concurrency)
            wave_prompts = select_prompts(all_prompts, wave_count)
            level_result = await _run_wave(client, config, wave_prompts, concurrency)
            levels.append(level_result)

    return BenchmarkReport(
        hardware=hardware,
        config=config,
        levels=levels,
    )
