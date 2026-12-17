# AGENTS.md — Instructions for AI Coding Agents

This repository (`vllm-quant-bench`) is designed to be inspected, installed, and operated cleanly by AI coding agents (Claude Code, Cursor, Antigravity, Codex, Copilot).

## 1. Inspect Hardware First (Always Run Before Installing Heavy Extras)

```bash
uv sync --dev --python 3.12
.venv/bin/vqb doctor --json
.venv/bin/vqb profiles --json
```

Read `hardware.accelerator`, `hardware.hardware_tier`, `recommendation`, and `endpoints` from `vqb doctor --json`:
- If `hardware.accelerator == "cuda"` (Linux / WSL2): you may install vLLM with `uv sync --dev --extra vllm --python 3.12`.
- If `hardware.accelerator` is `"mps"` (Apple Silicon) or `"cpu"`: **do NOT install `--extra vllm`** (CUDA vLLM wheels do not run on macOS/CPU-only). Use Ollama (`./scripts/serve_ollama.sh`) or `llama.cpp` instead.

## 2. Guardrails & Troubleshooting

- **Do not run vLLM and Ollama simultaneously on <=8 GB VRAM GPUs** unless total weights + KV cache clearly fit. Run one engine, benchmark (`vqb bench --engine vllm`), stop it, verify `nvidia-smi` is idle, then start and benchmark the second engine.
- **WSL2 / minimal Linux without `gcc`:** If vLLM fails with `RuntimeError: Failed to find C compiler`, either install `gcc` or install `ziglang` into `.venv` (`uv pip install --python .venv/bin/python ziglang`) and wrap `python -m ziglang cc "$@"` via `CC` and `CXX`.
- **Re-syncing dependencies:** If `ziglang` was installed via `uv pip`, always pass `--extra vllm` when running `uv sync` on CUDA hosts, and re-install `ziglang` if pruned.
- **Never commit** `.venv/`, `.env`, model weights (`.safetensors`, `.gguf`), or raw `results/*.json`.

## 3. Standard Agent Workflow

```bash
# 1. Start an engine (adaptive defaults based on detected hardware)
./scripts/serve_vllm.sh    # OR ./scripts/serve_ollama.sh

# 2. Benchmark running engine(s) and generate Markdown + PNG charts
.venv/bin/vqb bench --engine auto

# 3. Or run a specific profile from configs/profiles.yaml
.venv/bin/vqb run --profile <matching_profile_name> --out results/run.json --md-out results/run.md

# 4. Verify code health before committing
.venv/bin/ruff check src tests
.venv/bin/pytest -v
```
