"""Typer CLI entrypoint (`vqb`) for environment checks, benchmarking, and comparison."""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Annotated

import httpx
import typer
from rich.console import Console
from rich.table import Table

from vllm_quant_bench import __version__
from vllm_quant_bench.client import parse_sse_data_line
from vllm_quant_bench.config import BenchmarkConfig, BenchmarkReport
from vllm_quant_bench.plotting import plot_comparison
from vllm_quant_bench.prompts import list_profiles, load_profile
from vllm_quant_bench.report import (
    load_report_json,
    render_comparison_markdown,
    render_single_markdown,
    save_report_json,
)
from vllm_quant_bench.runner import run_benchmark
from vllm_quant_bench.vram import query_hardware_info, recommend_hardware_tier

app = typer.Typer(
    name="vqb",
    help="Cross-platform LLM serving benchmark suite for vLLM vs Ollama / llama.cpp.",
    no_args_is_help=True,
)
console = Console()


def _version_callback(show: bool) -> None:
    if show:
        print(f"vllm-quant-bench {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            callback=_version_callback,
            is_eager=True,
            help="Show package version and exit",
        ),
    ] = False,
) -> None:
    """Cross-platform CLI for benchmarking local and OpenAI-compatible LLM servers."""


def _default_api_key(explicit: str | None) -> str:
    """Resolve API key from CLI option, VQB_API_KEY, OPENAI_API_KEY, or 'EMPTY'."""
    return (
        explicit
        or os.environ.get("VQB_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "EMPTY"
    )


def _parse_concurrency_csv(raw: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        stripped = part.strip()
        if not stripped:
            continue
        val = int(stripped)
        if val < 1:
            raise typer.BadParameter("Concurrency levels must be >= 1")
        values.append(val)
    if not values:
        raise typer.BadParameter("Provide at least one concurrency level")
    return values


def _probe_endpoint(url: str) -> tuple[str, str]:
    """Check if an OpenAI-compatible /v1/models endpoint is reachable."""
    try:
        resp = httpx.get(url, timeout=1.5)
        if resp.status_code < 400:
            data = resp.json()
            models = [m.get("id", "?") for m in data.get("data", [])]
            detail = ", ".join(models[:3]) if models else f"HTTP {resp.status_code}"
            return "online", detail
        return "error", f"HTTP {resp.status_code}"
    except httpx.HTTPError:
        return "offline", "connection refused / timeout"


def _print_report_table(report: BenchmarkReport) -> None:
    table = Table(title=f"{report.config.engine} — {report.config.model}")
    table.add_column("Concurrency", justify="right")
    table.add_column("OK", justify="right")
    table.add_column("TTFT p50 (ms)", justify="right")
    table.add_column("TTFT p95 (ms)", justify="right")
    table.add_column("TPOT p50 (ms)", justify="right")
    table.add_column("Throughput (tok/s)", justify="right")
    table.add_column("Quality (%)", justify="right")
    table.add_column("Peak VRAM (MiB)", justify="right")

    def fmt(v: float | None, decimals: int = 1) -> str:
        return "N/A" if v is None else f"{v:.{decimals}f}"

    for level in report.levels:
        vram_str = fmt(level.vram.peak_mib, 0) if level.vram else "N/A"
        qual_str = (
            f"{level.quality_pass_rate_pct:.1f}%"
            if level.quality_pass_rate_pct is not None
            else "N/A"
        )
        table.add_row(
            str(level.concurrency),
            f"{level.success_count}/{level.total_requests}",
            fmt(level.ttft_p50_ms),
            fmt(level.ttft_p95_ms),
            fmt(level.tpot_p50_ms),
            fmt(level.throughput_tps),
            qual_str,
            vram_str,
        )
    console.print(table)


@app.command()
def doctor(
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON for scripts and AI agents"),
    ] = False,
) -> None:
    """Inspect Python, GPU/VRAM via nvidia-smi, and local inference endpoints."""
    hw = query_hardware_info()
    rec = recommend_hardware_tier(hw)

    endpoints = [
        ("vLLM (:8000)", "http://127.0.0.1:8000/v1/models"),
        ("Ollama (:11434)", "http://127.0.0.1:11434/v1/models"),
        ("llama.cpp (:8080)", "http://127.0.0.1:8080/v1/models"),
    ]
    endpoint_rows = []
    for name, url in endpoints:
        status, detail = _probe_endpoint(url)
        endpoint_rows.append(
            {
                "engine": name.split(" ", 1)[0].lower(),
                "label": name,
                "url": url,
                "status": status,
                "details": detail,
            }
        )

    if as_json:
        payload = {
            "hardware": hw.model_dump(),
            "recommendation": rec.model_dump(),
            "endpoints": endpoint_rows,
        }
        print(json.dumps(payload, indent=2))
        return

    env_table = Table(title="Environment & Hardware")
    env_table.add_column("Check", style="bold")
    env_table.add_column("Value")
    env_table.add_row("Python", hw.python_version)
    env_table.add_row("Platform", hw.platform)
    env_table.add_row("Accelerator", hw.accelerator.upper())
    env_table.add_row("CPU", hw.cpu_model or "Unknown")
    env_table.add_row(
        "Host RAM",
        f"{hw.host_ram_gib:.1f} GiB" if hw.host_ram_gib is not None else "N/A",
    )
    env_table.add_row("GPU", hw.gpu_name or "Not detected")
    if hw.vram_total_mib is not None:
        used = f"{hw.vram_used_mib:.0f}" if hw.vram_used_mib is not None else "?"
        env_table.add_row("VRAM", f"{used} / {hw.vram_total_mib:.0f} MiB")
    else:
        env_table.add_row("VRAM", "N/A (CPU / Unified Memory)")
    env_table.add_row("NVIDIA Driver", hw.driver_version or "N/A")
    env_table.add_row("Hardware Tier", f"[cyan]{hw.hardware_tier}[/cyan]")
    console.print(env_table)

    rec_table = Table(title=f"Recommended Settings ({rec.tier})")
    rec_table.add_column("Setting", style="bold")
    rec_table.add_column("Recommendation")
    rec_table.add_row("Engines", ", ".join(rec.recommended_engines))
    rec_table.add_row("Models", ", ".join(rec.recommended_models))
    rec_table.add_row("Concurrency", ", ".join(str(c) for c in rec.recommended_concurrency))
    rec_table.add_row("Max Context", str(rec.recommended_context_len))
    if rec.recommended_gpu_mem_util is not None:
        rec_table.add_row("vLLM GPU Util", str(rec.recommended_gpu_mem_util))
    rec_table.add_row("Notes", rec.notes)
    console.print(rec_table)

    ep_table = Table(title="Local OpenAI-Compatible Endpoints")
    ep_table.add_column("Engine", style="bold")
    ep_table.add_column("URL")
    ep_table.add_column("Status")
    ep_table.add_column("Details")

    for row in endpoint_rows:
        status = row["status"]
        styled_status = (
            f"[green]{status}[/green]"
            if status == "online"
            else f"[yellow]{status}[/yellow]"
        )
        ep_table.add_row(row["label"], row["url"], styled_status, row["details"])
    console.print(ep_table)


@app.command()
def run(
    profile: Annotated[
        str | None,
        typer.Option(help="Named profile from profiles YAML (e.g. vllm_qwen25_1_5b_awq)"),
    ] = None,
    profiles_file: Annotated[
        Path,
        typer.Option(help="Path to YAML profiles configuration"),
    ] = Path("configs/profiles.yaml"),
    base_url: Annotated[
        str | None,
        typer.Option(help="OpenAI-compatible base URL (default: http://127.0.0.1:8000/v1)"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option(help="Served model identifier (required unless --profile is given)"),
    ] = None,
    engine: Annotated[
        str | None,
        typer.Option(help="Engine label for reports (e.g. vllm, ollama, llamacpp)"),
    ] = None,
    quantization: Annotated[
        str | None,
        typer.Option(help="Quantization label for reports (e.g. AWQ-4bit, GGUF-Q4_K_M)"),
    ] = None,
    prompts_path: Annotated[
        Path | None,
        typer.Option(help="Path to prompts JSONL file (default: configs/prompts.jsonl)"),
    ] = None,
    concurrency: Annotated[
        str | None,
        typer.Option(help="Comma-separated concurrency levels (default: 1,4,8)"),
    ] = None,
    requests_per_level: Annotated[
        int | None,
        typer.Option(min=1, help="Requests per concurrency wave (default: 16)"),
    ] = None,
    warmup: Annotated[
        int | None,
        typer.Option(min=0, help="Warmup requests before measurement (default: 2)"),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option(min=1, help="Max completion tokens per request (default: 192)"),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option(min=0.0, help="Sampling temperature (default: 0.0)"),
    ] = None,
    api_key: Annotated[
        str | None,
        typer.Option(help="Bearer token (defaults to VQB_API_KEY / OPENAI_API_KEY / EMPTY)"),
    ] = None,
    out: Annotated[
        Path,
        typer.Option(help="Output JSON report path"),
    ] = Path("results/latest.json"),
    md_out: Annotated[Path | None, typer.Option(help="Optional Markdown report path")] = None,
) -> None:
    """Run concurrency benchmark waves against a running OpenAI-compatible server."""
    prof: dict[str, object] = {}
    if profile is not None:
        try:
            prof = load_profile(profiles_file, profile)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise typer.BadParameter(str(exc)) from exc

    resolved_model = model or (str(prof["model"]) if "model" in prof else None)
    if not resolved_model:
        raise typer.BadParameter("--model is required when --profile is not provided")

    resolved_engine = engine or str(prof.get("engine", "vllm"))
    resolved_base_url = base_url or str(prof.get("base_url", "http://127.0.0.1:8000/v1"))
    resolved_quant = quantization or str(prof.get("quantization", "unknown"))
    resolved_prompts = prompts_path or Path(str(prof.get("prompts_path", "configs/prompts.jsonl")))

    if concurrency is not None:
        levels = _parse_concurrency_csv(concurrency)
    elif "concurrency_levels" in prof:
        levels = [int(x) for x in prof["concurrency_levels"]]  # type: ignore[attr-defined]
    else:
        levels = [1, 4, 8]

    resolved_reqs = (
        requests_per_level
        if requests_per_level is not None
        else int(prof.get("requests_per_level", 16))  # type: ignore[arg-type]
    )
    resolved_warmup = (
        warmup
        if warmup is not None
        else int(prof.get("warmup_requests", 2))  # type: ignore[arg-type]
    )
    resolved_max_tokens = (
        max_tokens
        if max_tokens is not None
        else int(prof.get("max_tokens", 192))  # type: ignore[arg-type]
    )
    resolved_temp = (
        temperature
        if temperature is not None
        else float(prof.get("temperature", 0.0))  # type: ignore[arg-type]
    )

    config = BenchmarkConfig(
        engine=resolved_engine,
        base_url=resolved_base_url,
        model=resolved_model,
        quantization=resolved_quant,
        api_key=_default_api_key(api_key),
        prompts_path=resolved_prompts,
        concurrency_levels=levels,
        requests_per_level=resolved_reqs,
        warmup_requests=resolved_warmup,
        max_tokens=resolved_max_tokens,
        temperature=resolved_temp,
    )
    console.print(
        f"Running benchmark: [bold]{resolved_engine}[/bold] | "
        f"model=[cyan]{resolved_model}[/cyan] | concurrency={levels}"
    )
    report = asyncio.run(run_benchmark(config))
    _print_report_table(report)
    save_report_json(report, out)
    console.print(f"Saved JSON report to [bold]{out}[/bold]")

    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(render_single_markdown(report), encoding="utf-8")
        console.print(f"Saved Markdown report to [bold]{md_out}[/bold]")


@app.command()
def compare(
    report_paths: Annotated[list[Path], typer.Argument(help="One or more JSON report files")],
    out: Annotated[
        Path | None,
        typer.Option(help="Optional path to save Markdown comparison"),
    ] = None,
) -> None:
    """Compare one or more saved JSON benchmark reports in a Markdown table."""
    reports = [load_report_json(path) for path in report_paths]
    markdown = render_comparison_markdown(reports)
    console.print(markdown)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown, encoding="utf-8")
        console.print(f"Saved comparison Markdown to [bold]{out}[/bold]")


@app.command()
def plot(
    report_paths: Annotated[list[Path], typer.Argument(help="One or more JSON report files")],
    out: Annotated[
        Path,
        typer.Option(help="Output PNG chart path"),
    ] = Path("docs/benchmark_charts.png"),
) -> None:
    """Generate a 2x2 PNG comparison chart from saved JSON benchmark reports."""
    reports = [load_report_json(path) for path in report_paths]
    saved_path = plot_comparison(reports, out)
    console.print(f"Saved benchmark chart to [bold]{saved_path}[/bold]")


@app.command()
def profiles(
    profiles_file: Annotated[
        Path,
        typer.Option(help="Path to YAML profiles configuration"),
    ] = Path("configs/profiles.yaml"),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON for scripts and AI agents"),
    ] = False,
) -> None:
    """List benchmark profiles and highlight those matching this host's hardware."""
    hw = query_hardware_info()
    all_profiles = list_profiles(profiles_file)

    if as_json:
        profile_items = []
        for name, cfg in all_profiles.items():
            tier = str(cfg.get("tier", "any"))
            entry = dict(cfg)
            entry["name"] = name
            entry["matches_host"] = tier in (hw.hardware_tier, "any")
            profile_items.append(entry)
        print(
            json.dumps(
                {"detected_tier": hw.hardware_tier, "profiles": profile_items},
                indent=2,
            )
        )
        return

    table = Table(title=f"Benchmark Profiles (Detected Tier: {hw.hardware_tier})")
    table.add_column("Profile", style="bold")
    table.add_column("Tier")
    table.add_column("Engine")
    table.add_column("Model")
    table.add_column("Concurrency")
    table.add_column("Match", justify="center")

    for name, cfg in all_profiles.items():
        tier = str(cfg.get("tier", "any"))
        matches = tier in (hw.hardware_tier, "any")
        match_str = "[green]yes[/green]" if matches else "[dim]-[/dim]"
        conc = cfg.get("concurrency_levels", [])
        conc_str = ",".join(str(c) for c in conc) if isinstance(conc, list) else str(conc)
        table.add_row(
            name,
            tier,
            str(cfg.get("engine", "?")),
            str(cfg.get("model", "?")),
            conc_str,
            match_str,
        )
    console.print(table)


def _resolve_bench_targets(
    engine: str,
    *,
    vllm_status: str,
    ollama_status: str,
) -> list[str]:
    """Resolve which engines ('vllm', 'ollama') should run for a given --engine mode."""
    normalized = engine.strip().lower()
    if normalized in {"vllm", "ollama"}:
        return [normalized]
    if normalized == "both":
        return ["vllm", "ollama"]
    if normalized == "auto":
        targets: list[str] = []
        if vllm_status == "online":
            targets.append("vllm")
        if ollama_status == "online":
            targets.append("ollama")
        if not targets:
            raise typer.BadParameter(
                "No running vLLM (:8000) or Ollama (:11434) endpoint detected. "
                "Start one via ./scripts/serve_vllm.sh or ./scripts/serve_ollama.sh."
            )
        return targets
    raise typer.BadParameter(
        f"Invalid --engine '{engine}'. Choose from: auto, vllm, ollama, both."
    )


def _fallback_model_for_engine(engine: str, recommended_models: list[str]) -> str:
    """Select an engine-appropriate fallback model ID from tier recommendations."""
    if engine == "vllm":
        for candidate in recommended_models:
            if "/" in candidate:
                return candidate
        return "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    for candidate in recommended_models:
        if ":" in candidate:
            return candidate
    return "qwen2.5:1.5b"


def _detect_first_model(base_url: str) -> str | None:
    """Return the first served model ID from /v1/models, or None if unavailable."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/models", timeout=2.0)
        if resp.status_code < 400:
            items = resp.json().get("data", [])
            if items and isinstance(items[0], dict) and items[0].get("id"):
                return str(items[0]["id"])
    except httpx.HTTPError:
        pass
    return None


@app.command()
def bench(
    engine: Annotated[
        str,
        typer.Option(help="Engine target: auto (running), vllm, ollama, or both"),
    ] = "auto",
    vllm_url: Annotated[str, typer.Option(help="vLLM OpenAI base URL")] = "http://127.0.0.1:8000/v1",
    ollama_url: Annotated[
        str,
        typer.Option(help="Ollama OpenAI base URL"),
    ] = "http://127.0.0.1:11434/v1",
    vllm_model: Annotated[
        str | None,
        typer.Option(help="vLLM model ID (auto-detected from /v1/models if omitted)"),
    ] = None,
    ollama_model: Annotated[
        str | None,
        typer.Option(help="Ollama model ID (auto-detected from /v1/models if omitted)"),
    ] = None,
    vllm_quant: Annotated[str, typer.Option(help="vLLM quantization label")] = "AWQ-4bit",
    ollama_quant: Annotated[str, typer.Option(help="Ollama quantization label")] = "GGUF-Q4_K_M",
    prompts_path: Annotated[
        Path,
        typer.Option(help="Path to prompts JSONL file"),
    ] = Path("configs/prompts.jsonl"),
    concurrency: Annotated[
        str | None,
        typer.Option(
            help="Comma-separated concurrency levels (auto-selected per GPU/CPU if unset)"
        ),
    ] = None,
    requests_per_level: Annotated[int, typer.Option(min=1, help="Requests per wave")] = 16,
    warmup: Annotated[int, typer.Option(min=0, help="Warmup requests before measurement")] = 2,
    max_tokens: Annotated[int, typer.Option(min=1, help="Max completion tokens")] = 192,
    temperature: Annotated[float, typer.Option(min=0.0, help="Sampling temperature")] = 0.0,
    api_key: Annotated[
        str | None,
        typer.Option(help="Bearer token (defaults to VQB_API_KEY / OPENAI_API_KEY / EMPTY)"),
    ] = None,
    out_dir: Annotated[
        Path,
        typer.Option(help="Directory for reports and charts"),
    ] = Path("results"),
    plot_charts: Annotated[
        bool,
        typer.Option("--plot/--no-plot", help="Generate PNG benchmark charts"),
    ] = True,
) -> None:
    """Benchmark vLLM alone, Ollama alone, both, or auto-detect running engines."""
    hw = query_hardware_info()
    rec = recommend_hardware_tier(hw)
    levels = _parse_concurrency_csv(concurrency) if concurrency else rec.recommended_concurrency

    vllm_status, _ = _probe_endpoint(f"{vllm_url.rstrip('/')}/models")
    ollama_status, _ = _probe_endpoint(f"{ollama_url.rstrip('/')}/models")
    targets = _resolve_bench_targets(
        engine,
        vllm_status=vllm_status,
        ollama_status=ollama_status,
    )

    # Validate all requested endpoints before executing any benchmark waves.
    for target in targets:
        if target == "vllm" and vllm_status != "online":
            raise typer.BadParameter(f"vLLM endpoint offline at {vllm_url}")
        if target == "ollama" and ollama_status != "online":
            raise typer.BadParameter(f"Ollama endpoint offline at {ollama_url}")

    reports: list[BenchmarkReport] = []
    for target in targets:
        if target == "vllm":
            target_url = vllm_url
            target_model = (
                vllm_model
                or _detect_first_model(vllm_url)
                or _fallback_model_for_engine("vllm", rec.recommended_models)
            )
            target_quant = vllm_quant
        else:
            target_url = ollama_url
            target_model = (
                ollama_model
                or _detect_first_model(ollama_url)
                or _fallback_model_for_engine("ollama", rec.recommended_models)
            )
            target_quant = ollama_quant

        cfg = BenchmarkConfig(
            engine=target,
            base_url=target_url,
            model=target_model,
            quantization=target_quant,
            api_key=_default_api_key(api_key),
            prompts_path=prompts_path,
            concurrency_levels=levels,
            requests_per_level=requests_per_level,
            warmup_requests=warmup,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        console.print(
            f"Benchmarking [bold]{target}[/bold] | model=[cyan]{target_model}[/cyan] | "
            f"tier=[green]{hw.hardware_tier}[/green] | concurrency={levels}"
        )
        rep = asyncio.run(run_benchmark(cfg))
        _print_report_table(rep)

        json_path = out_dir / f"{target}.json"
        md_path = out_dir / f"{target}.md"
        save_report_json(rep, json_path)
        md_path.write_text(render_single_markdown(rep), encoding="utf-8")
        console.print(f"Saved [bold]{json_path}[/bold] and [bold]{md_path}[/bold]")
        reports.append(rep)

    if len(reports) > 1:
        comp_path = out_dir / "comparison.md"
        comp_md = render_comparison_markdown(reports)
        comp_path.write_text(comp_md, encoding="utf-8")
        console.print(f"Saved comparison report to [bold]{comp_path}[/bold]")

    if plot_charts and reports:
        chart_name = "benchmark_charts.png" if len(reports) > 1 else f"{targets[0]}_charts.png"
        chart_path = plot_comparison(reports, out_dir / chart_name)
        console.print(f"Saved chart to [bold]{chart_path}[/bold]")


def _resolve_chat_model(client: httpx.Client, base_url: str, model: str | None) -> str:
    """Resolve explicit model or auto-detect the first model served by /v1/models."""
    if model is not None:
        return model
    fallback = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    try:
        resp = client.get(f"{base_url.rstrip('/')}/models", timeout=3.0)
        if resp.status_code < 400:
            items = resp.json().get("data", [])
            if items and isinstance(items[0], dict) and items[0].get("id"):
                return str(items[0]["id"])
    except httpx.HTTPError:
        pass
    return fallback


def _sanitize_utf8(text: str) -> str:
    """Drop lone surrogate codepoints (e.g. from WSL2 backspace on multi-byte UTF-8)."""
    return text.encode("utf-8", errors="ignore").decode("utf-8")


@app.command()
def chat(
    base_url: Annotated[
        str,
        typer.Option(help="OpenAI-compatible base URL"),
    ] = "http://127.0.0.1:8000/v1",
    model: Annotated[
        str | None,
        typer.Option(help="Served model ID (auto-detected from /v1/models if omitted)"),
    ] = None,
    system: Annotated[
        str,
        typer.Option(help="System prompt for the chat session"),
    ] = "You are a helpful, concise assistant.",
    max_tokens: Annotated[int, typer.Option(min=1, help="Max completion tokens")] = 512,
    temperature: Annotated[float, typer.Option(min=0.0, help="Sampling temperature")] = 0.7,
    api_key: Annotated[
        str | None,
        typer.Option(help="Bearer token (defaults to VQB_API_KEY / OPENAI_API_KEY / EMPTY)"),
    ] = None,
) -> None:
    """Interactive streaming chat against a local OpenAI-compatible server."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    token = _default_api_key(api_key)
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    with httpx.Client(timeout=120.0) as client:
        resolved_model = _resolve_chat_model(client, base_url, model)
        console.print(
            f"[bold green]Connected target:[/bold green] [cyan]{resolved_model}[/cyan] "
            f"at {base_url}"
        )
        console.print("[dim]Commands: /clear (reset history), /exit or /quit[/dim]\n")

        safe_system = _sanitize_utf8(system) if system else ""
        messages: list[dict[str, str]] = (
            [{"role": "system", "content": safe_system}] if safe_system else []
        )

        while True:
            try:
                raw_input = console.input("[bold cyan]You>[/bold cyan] ")
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Bye![/dim]")
                break

            user_text = _sanitize_utf8(raw_input).strip()
            if not user_text:
                continue
            if user_text in {"/exit", "/quit"}:
                console.print("[dim]Bye![/dim]")
                break
            if user_text == "/clear":
                messages = [{"role": "system", "content": safe_system}] if safe_system else []
                console.print("[dim]Conversation history cleared.[/dim]\n")
                continue

            messages.append({"role": "user", "content": user_text})
            payload: dict[str, object] = {
                "model": resolved_model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True,
                "stream_options": {"include_usage": True},
            }

            console.print("[bold magenta]Assistant>[/bold magenta] ", end="")
            t_start = time.perf_counter()
            t_first: float | None = None
            chunk_tokens = 0
            usage_tokens: int | None = None
            reply_parts: list[str] = []

            try:
                for attempt in range(2):
                    with client.stream("POST", url, json=payload, headers=headers) as resp:
                        if (
                            resp.status_code in (400, 422)
                            and attempt == 0
                            and "stream_options" in payload
                        ):
                            body = resp.read().decode("utf-8", errors="replace")
                            if "stream_options" in body:
                                payload.pop("stream_options", None)
                                continue
                        if resp.status_code >= 400:
                            body = resp.read().decode("utf-8", errors="replace")
                            console.print(f"[red]HTTP {resp.status_code}: {body[:200]}[/red]")
                            messages.pop()
                            reply_parts = []
                            break

                        for line in resp.iter_lines():
                            parsed = parse_sse_data_line(line)
                            if parsed is None:
                                continue
                            if parsed == "DONE":
                                break
                            choices = parsed.get("choices")
                            if isinstance(choices, list) and choices:
                                delta = choices[0].get("delta") or {}
                                token_text = delta.get("content") or delta.get(
                                    "reasoning_content"
                                )
                                if isinstance(token_text, str) and token_text:
                                    if t_first is None:
                                        t_first = time.perf_counter()
                                    chunk_tokens += 1
                                    reply_parts.append(token_text)
                                    print(token_text, end="", flush=True)
                            usage = parsed.get("usage")
                            if isinstance(usage, dict) and isinstance(
                                usage.get("completion_tokens"), int
                            ):
                                usage_tokens = usage["completion_tokens"]
                        break
            except (httpx.HTTPError, UnicodeEncodeError) as exc:
                console.print(f"\n[red]Request error: {exc}[/red]")
                messages.pop()
                continue

            print()
            t_end = time.perf_counter()
            if reply_parts:
                messages.append({"role": "assistant", "content": "".join(reply_parts)})
                out_tokens = usage_tokens if usage_tokens is not None else chunk_tokens
                ttft_ms = ((t_first - t_start) * 1000.0) if t_first is not None else 0.0
                gen_s = (t_end - t_first) if t_first is not None else 0.0
                if out_tokens > 1 and gen_s > 0:
                    tps = (out_tokens - 1) / gen_s
                elif out_tokens == 1 and (t_end - t_start) > 0:
                    tps = 1.0 / (t_end - t_start)
                else:
                    tps = 0.0
                console.print(
                    f"[dim]TTFT: {ttft_ms:.1f} ms | ~{tps:.1f} tok/s | "
                    f"{out_tokens} tokens[/dim]\n"
                )
