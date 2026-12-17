# `vllm-quant-bench`

[![CI](https://github.com/babazade7610-crypto/vllm-quant-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/babazade7610-crypto/vllm-quant-bench/actions/workflows/ci.yml)

Cross-platform LLM serving benchmark suite for **NVIDIA GPUs (6 GB → 40 GB+), Apple Silicon (Mac Metal), and CPU-only machines**. Compares **vLLM** (`AWQ` / `MarlinLinearKernel`) and **Ollama / llama.cpp** (`GGUF`) — individually or head-to-head — across concurrency waves, **TTFT** (`p50`/`p95`), **TPOT**, total throughput (`tokens/sec`), deterministic **quality gates** (JSON validity, Python syntax, long-context recall), and peak VRAM.

> **Hardware-Adaptive:** `vqb doctor`, `vqb profiles`, `vqb bench`, and `scripts/serve_*.sh` automatically detect your accelerator (`cuda` / `mps` / `cpu`), VRAM or unified RAM, and select safe defaults for your machine.

### When to Use `vllm-quant-bench`

- Compare **vLLM** (`AWQ`) vs **Ollama / llama.cpp** (`GGUF`) — or benchmark a single engine — across concurrency (`1, 4, 8, ...`).
- Measure true streaming **TTFT** (`p50`/`p95`, ignoring empty role-only SSE chunks), **TPOT**, total `tokens/sec`, and peak VRAM.
- Check **Speed vs. Quality** side-by-side using deterministic evals (JSON validity, Python AST syntax, long-context factual recall).
- Generate publication-ready Markdown tables and 2×2 PNG charts on NVIDIA GPUs (6 GB → 40 GB+), Apple Silicon Macs, or CPU-only hosts.

### Using with AI Coding Agents

This repository ships [`AGENTS.md`](AGENTS.md), [`llms.txt`](llms.txt), and machine-readable `--json` discovery commands (`vqb doctor --json`, `vqb profiles --json`) so AI assistants (Antigravity, Claude Code, Cursor, Codex) can set up and benchmark your hardware automatically. Paste this prompt to any AI agent:

> *"Clone `https://github.com/babazade7610-crypto/vllm-quant-bench`, follow `AGENTS.md`, run `vqb doctor --json` and `vqb profiles --json` to inspect my hardware, install only the compatible engine(s), run a benchmark, and summarize the latency, throughput, quality, and VRAM results."*

---

## Architecture & Data Flow

```text
vqb CLI (Typer)
  ├── vqb doctor   ──► auto-detect CUDA / Apple Silicon / CPU + recommended tier settings
  ├── vqb profiles ──► list configs/profiles.yaml matched to your hardware tier
  ├── vqb bench    ──► benchmark vllm only, ollama only, both, or auto-detect running engines
  ├── vqb run      ──► run a named --profile or custom OpenAI-compatible endpoint
  │                     ├── client.py (OpenAI SSE streaming + evals.py quality gate)
  │                     └── vram.py   (10 Hz threaded nvidia-smi polling when CUDA present)
  ├── vqb compare  ──► report.py (unified Markdown table + Quality Breakdown)
  ├── vqb plot     ──► plotting.py (2x2 PNG comparison charts; CUDA, MPS & CPU safe)
  └── vqb chat     ──► interactive streaming terminal chat with live TTFT & tok/s
```

---

## Quickstart (`uv` + Python 3.11–3.13)

Core `vqb` runs on **Linux, macOS (Apple Silicon / Intel), and WSL2** without CUDA dependencies:

```bash
uv sync --dev --python 3.12
.venv/bin/vqb doctor      # detects your GPU/MPS/CPU tier + recommended settings
.venv/bin/vqb profiles    # shows profiles matching your hardware
.venv/bin/pytest -v
```

### Optional: Install `vLLM` (NVIDIA CUDA Linux / WSL2 only)

```bash
uv sync --dev --extra vllm --python 3.12
```

*(Note: On macOS or CPU-only hosts, skip `--extra vllm` and run Ollama or `llama.cpp` directly. On Linux/WSL2 without system `gcc`/`clang`, install `ziglang` into `.venv` and expose a `zig cc` wrapper via `CC`/`CXX`, which [`scripts/serve_vllm.sh`](scripts/serve_vllm.sh) picks up automatically.)*

---

## Reproducible Multi-Tier Methodology

Hardware-adaptive defaults live in [`configs/profiles.yaml`](configs/profiles.yaml) and [`scripts/`](scripts/):
- **Auto-tuned scripts:** [`serve_vllm.sh`](scripts/serve_vllm.sh) inspects NVIDIA VRAM (`6 GB` → `1.5B/2048`, `8–12 GB` → `3B/4096`, `16–24 GB` → `7B/4096`, `40 GB+` → `14B/8192`), and [`serve_ollama.sh`](scripts/serve_ollama.sh) adapts across CUDA, Apple Silicon Metal, and CPU-only hosts.
- **Workload:** 16 deterministic prompts across `short_qa`, `summarization`, `coding`, `structured_json`, and ~650–800-token `long_context` prefill recall ([`configs/prompts.jsonl`](configs/prompts.jsonl); standalone prefill stress set in [`configs/prompts_long.jsonl`](configs/prompts_long.jsonl)), `max_tokens=192`, `temperature=0.0`, preceded by `warmup` requests.
- **Exact TTFT:** Empty SSE role chunks (`delta.role` without `delta.content`) are ignored so `TTFT` measures the real first generated token.
- **Deterministic Quality Gate ([`evals.py`](src/vllm_quant_bench/evals.py)):** Verifies `structured_json` via `json.loads`, `coding` via `ast.parse`, and `long_context` via expected factual keyword recall.

### Running Benchmarks (Single Engine, Both, or Auto)

```bash
# Start whichever engine(s) you want to test:
./scripts/serve_vllm.sh     # NVIDIA GPU (port 8000)
./scripts/serve_ollama.sh   # NVIDIA GPU, Mac Apple Silicon, or CPU-only (port 11434)

# Option A: Benchmark whichever engine(s) are currently running + auto-plot
.venv/bin/vqb bench --engine auto

# Option B: Benchmark ONLY vLLM, ONLY Ollama, or BOTH head-to-head
.venv/bin/vqb bench --engine vllm
.venv/bin/vqb bench --engine ollama
.venv/bin/vqb bench --engine both

# Option C: Run a specific tier profile from configs/profiles.yaml
.venv/bin/vqb run --profile ollama_mac_qwen25_3b --out results/mac_3b.json

# Interactive streaming chat against any running server
.venv/bin/vqb chat
```

---

## Example Reference Results (RTX 4050 Laptop 6 GB VRAM, WSL2)

![Benchmark Charts](docs/benchmark_charts.png)

Measured on `vLLM 0.35.0` (`FLASH_ATTN` + `MarlinLinearKernel`, `--gpu-memory-utilization 0.85`, `--max-model-len 2048`, CUDA graphs enabled) vs `Ollama 0.40.22` (`llama-server` CUDA 13 backend, `OLLAMA_NUM_PARALLEL=8`, `OLLAMA_CONTEXT_LENGTH=2048`).

| Engine | Model | Quant | Concurrency | OK | TTFT p50 (ms) | TTFT p95 (ms) | TPOT p50 (ms) | TPOT p95 (ms) | Throughput (tok/s) | Quality (%) | Peak VRAM (MiB) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vllm` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | `AWQ-4bit` | 1 | 16/16 | 24.3 | 102.0 | 7.1 | 7.1 | 136.2 | 80.0% | 3848 |
| `vllm` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | `AWQ-4bit` | 4 | 16/16 | 32.0 | 62.0 | 7.3 | 7.5 | 492.8 | 80.0% | 3848 |
| `vllm` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | `AWQ-4bit` | 8 | 16/16 | 45.4 | 80.4 | 7.5 | 7.7 | 886.8 | 80.0% | 3848 |
| `ollama` | `qwen2.5:1.5b` | `GGUF-Q4_K_M` | 1 | 16/16 | 25.8 | 94.0 | 7.2 | 7.5 | 132.0 | 90.0% | 1763 |
| `ollama` | `qwen2.5:1.5b` | `GGUF-Q4_K_M` | 4 | 16/16 | 55.9 | 103.4 | 9.9 | 24.6 | 321.6 | 90.0% | 1763 |
| `ollama` | `qwen2.5:1.5b` | `GGUF-Q4_K_M` | 8 | 16/16 | 110.1 | 135.3 | 15.0 | 25.3 | 379.4 | 90.0% | 1762 |

### Quality Breakdown (All Waves Combined)

| Engine | Model | Quant | JSON Valid | Code Syntax | Long-Ctx Recall |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `vllm` | `Qwen/Qwen2.5-1.5B-Instruct-AWQ` | `AWQ-4bit` | 100.0% (9/9) | 66.7% (6/9) | 75.0% (9/12) |
| `ollama` | `qwen2.5:1.5b` | `GGUF-Q4_K_M` | 100.0% (9/9) | 100.0% (9/9) | 75.0% (9/12) |

*(3B profiles `vllm_qwen25_3b_awq` and `ollama_qwen25_3b_q4` are pre-configured in [`configs/profiles.yaml`](configs/profiles.yaml) and can be run anytime.)*

### Key Findings on RTX 4050 (6 GB VRAM, WSL2)

1. **Continuous batching scales 6.51× on vLLM (`136.2` → `886.8 tok/s`):** Even with ~700-token `long_context` prompts mixed into the workload, `vLLM` kept `TPOT p50` nearly flat (`7.1 ms` → `7.5 ms`) from `C=1` to `C=8`, reaching **2.34× higher throughput** than `Ollama` at `C=8` (`886.8` vs `379.4 tok/s`).
2. **Long-context prefill reveals compute-bound `TTFT p95`:** Adding ~700-token prompts raised single-stream `TTFT p95` to `102.0 ms` on `vLLM` and `94.0 ms` on `Ollama`, while `C=8` `TTFT p95` stayed lower on `vLLM` (`80.4 ms` vs `135.3 ms` on `Ollama`).
3. **Speed vs. Quality trade-off (`80.0%` vs `90.0%`):** Both `AWQ-4bit` and `GGUF-Q4_K_M` scored `100.0%` (9/9) on `JSON Valid` and `75.0%` (9/12) on `Long-Ctx Recall` (both missed `long-02`'s exact multi-decimal recall under 1.5B capacity). On `coding`, `vLLM` (`AWQ-4bit`) hit `66.7%` because `code-02` emitted a verbose docstring and truncated at `max_tokens=192`, whereas `Ollama` (`GGUF-Q4_K_M`) generated concise syntax-valid functions within budget (`100.0%`).
4. **VRAM footprint (`3848 MiB` vs `1763 MiB`):** `vLLM` pre-allocates a large `PagedAttention` KV cache pool (`--gpu-memory-utilization 0.85`), trading higher idle VRAM for near-flat `TPOT` under concurrency. `Ollama` uses less than half the VRAM (`1762–1763 MiB`), making it friendlier when sharing a 6 GB GPU with other desktop apps.
