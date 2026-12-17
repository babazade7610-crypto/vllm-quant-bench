"""Pydantic models for benchmark configuration, raw metrics, and reports."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class PromptItem(BaseModel):
    """Single prompt entry loaded from prompts.jsonl."""

    id: str
    category: str
    prompt: str
    expected_keywords: list[str] = Field(default_factory=list)


class BenchmarkConfig(BaseModel):
    """Configuration for a benchmark run against an OpenAI-compatible server."""

    engine: str = "openai-compatible"
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str
    quantization: str = "unknown"
    api_key: str = "EMPTY"
    prompts_path: Path = Path("configs/prompts.jsonl")
    concurrency_levels: list[int] = Field(default_factory=lambda: [1, 4, 8])
    requests_per_level: int = Field(default=16, ge=1)
    warmup_requests: int = Field(default=2, ge=0)
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    timeout_s: float = Field(default=120.0, gt=0.0)
    vram_poll_interval_s: float = Field(default=0.1, gt=0.0)


class RequestMetric(BaseModel):
    """Timing and token usage measurements for a single streaming request."""

    prompt_id: str
    category: str = ""
    ok: bool
    status_code: int | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float
    output_tokens: int = 0
    prompt_tokens: int | None = None
    token_count_source: Literal["usage", "chunk_estimate", "none"] = "none"
    quality_passed: bool | None = None
    quality_note: str | None = None
    output_preview: str | None = None
    error: str | None = None


class VramSampleSummary(BaseModel):
    """Summary of nvidia-smi VRAM and GPU utilization samples during a wave."""

    baseline_mib: float
    peak_mib: float
    total_mib: float
    peak_gpu_util_pct: float | None = None
    sample_count: int


class ConcurrencyLevelResult(BaseModel):
    """Aggregated benchmark statistics for one concurrency level."""

    concurrency: int
    total_requests: int
    success_count: int
    error_count: int
    wall_time_s: float
    total_output_tokens: int
    throughput_tps: float
    mean_per_request_tps: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    ttft_p99_ms: float | None = None
    tpot_p50_ms: float | None = None
    tpot_p95_ms: float | None = None
    e2e_p50_ms: float | None = None
    e2e_p95_ms: float | None = None
    quality_checked: int = 0
    quality_passed: int = 0
    quality_pass_rate_pct: float | None = None
    json_valid_pct: float | None = None
    code_syntax_pct: float | None = None
    long_ctx_recall_pct: float | None = None
    vram: VramSampleSummary | None = None
    requests: list[RequestMetric] = Field(default_factory=list)


class HardwareInfo(BaseModel):
    """Host and GPU environment metadata captured at benchmark start."""

    accelerator: Literal["cuda", "mps", "cpu"] = "cpu"
    gpu_name: str | None = None
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    driver_version: str | None = None
    cpu_model: str | None = None
    host_ram_gib: float | None = None
    hardware_tier: str = "cpu_only"
    python_version: str
    platform: str


class HardwareRecommendation(BaseModel):
    """Suggested benchmark defaults tailored to the detected hardware tier."""

    tier: str
    recommended_engines: list[str]
    recommended_models: list[str]
    recommended_concurrency: list[int]
    recommended_context_len: int
    recommended_gpu_mem_util: float | None = None
    notes: str


class BenchmarkReport(BaseModel):
    """Top-level serializable benchmark report."""

    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    hardware: HardwareInfo
    config: BenchmarkConfig
    levels: list[ConcurrencyLevelResult]
