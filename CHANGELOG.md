# Changelog

All notable changes to `vllm-quant-bench` are documented in this file.

## [0.1.0] - 2026-12-17

### Added
- **Engine-agnostic OpenAI SSE benchmark harness** (`vqb run`, `vqb bench`): measures exact `TTFT` (ignoring empty `delta.role` chunks), `TPOT`, `p50`/`p95`/`p99` latency, total `tokens/sec`, and `nvidia-smi` peak VRAM (`10 Hz` threaded monitor).
- **Single-engine, dual-engine, and auto-detect benchmarking (`vqb bench`):** supports `--engine auto | vllm | ollama | both` and authenticated endpoints via `--api-key`, `VQB_API_KEY`, or `OPENAI_API_KEY`.
- **Universal hardware detection & multi-tier profiles** (`vqb doctor`, `vqb profiles`, `configs/profiles.yaml`): adapts automatically across NVIDIA GPUs (`6 GB` → `40 GB+`), Apple Silicon (`Metal`), and CPU-only hosts.
- **Deterministic Quality Gate (`evals.py`):** checks `structured_json` validity (`json.loads`), `coding` Python syntax (`ast.parse`), and ~650–800-token `long_context` prefill factual recall alongside speed metrics.
- **Publication-ready reports & charts (`vqb compare`, `vqb plot`):** renders unified Markdown tables with Quality Breakdown and 2×2 PNG charts (`docs/benchmark_charts.png`).
- **Interactive streaming chat (`vqb chat`):** multi-turn terminal chat with live `TTFT`, `tok/s`, and WSL2 UTF-8 input sanitization.
- **AI-agent discoverability & automation:** includes `llms.txt`, `AGENTS.md`, `--json` outputs (`vqb doctor --json`, `vqb profiles --json`), and Linux + macOS GitHub Actions CI.

### Reference Hardware Benchmarks
- Measured on NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` VRAM, WSL2): `vLLM 0.35.0` (`AWQ-4bit`, `MarlinLinearKernel`) reached `886.8 tok/s` vs `Ollama 0.40.22` (`GGUF-Q4_K_M`) `379.4 tok/s` at `C=8`, with `80.0%` vs `90.0%` quality gate pass rate and `3848 MiB` vs `1763 MiB` peak VRAM.
