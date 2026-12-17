#!/usr/bin/env bash
set -euo pipefail

# Launch vLLM OpenAI-compatible server with hardware-adaptive defaults.
# Explicit environment variables (MODEL, GPU_MEM_UTIL, MAX_MODEL_LEN, MAX_NUM_SEQS) override auto-detection.

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "Error: nvidia-smi not found. vLLM CUDA serving requires an NVIDIA GPU." >&2
  echo "On macOS (Apple Silicon) or CPU-only hosts, use ./scripts/serve_ollama.sh or llama.cpp instead." >&2
  exit 1
fi

VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]')"
if [[ -z "${VRAM_MIB}" ]] || ! [[ "${VRAM_MIB}" =~ ^[0-9]+$ ]]; then
  echo "Error: Could not read NVIDIA VRAM via nvidia-smi." >&2
  exit 1
fi

if (( VRAM_MIB < 7500 )); then
  DEFAULT_MODEL="Qwen/Qwen2.5-1.5B-Instruct-AWQ"
  DEFAULT_MEM_UTIL="0.85"
  DEFAULT_MAX_LEN="2048"
  DEFAULT_MAX_SEQS="16"
elif (( VRAM_MIB < 14000 )); then
  DEFAULT_MODEL="Qwen/Qwen2.5-3B-Instruct-AWQ"
  DEFAULT_MEM_UTIL="0.88"
  DEFAULT_MAX_LEN="4096"
  DEFAULT_MAX_SEQS="32"
elif (( VRAM_MIB < 32000 )); then
  DEFAULT_MODEL="Qwen/Qwen2.5-7B-Instruct-AWQ"
  DEFAULT_MEM_UTIL="0.90"
  DEFAULT_MAX_LEN="4096"
  DEFAULT_MAX_SEQS="64"
else
  DEFAULT_MODEL="Qwen/Qwen2.5-14B-Instruct-AWQ"
  DEFAULT_MEM_UTIL="0.92"
  DEFAULT_MAX_LEN="8192"
  DEFAULT_MAX_SEQS="128"
fi

MODEL="${MODEL:-${DEFAULT_MODEL}}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-${DEFAULT_MEM_UTIL}}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-${DEFAULT_MAX_LEN}}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-${DEFAULT_MAX_SEQS}}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
QUANTIZATION="${QUANTIZATION:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"
if [[ -z "${HF_HOME:-}" ]] && [[ -d "${PROJECT_DIR}/../.tooling/hf-cache" ]]; then
  export HF_HOME="${PROJECT_DIR}/../.tooling/hf-cache"
fi
VLLM_BIN="${VLLM_BIN:-${PROJECT_DIR}/.venv/bin/vllm}"

if [[ ! -x "${VLLM_BIN}" ]]; then
  if command -v vllm >/dev/null 2>&1; then
    VLLM_BIN="$(command -v vllm)"
  else
    echo "Error: vllm binary not found. Install optional extra: uv sync --extra vllm" >&2
    exit 1
  fi
fi

EXTRA_ARGS=()
if [[ -n "${QUANTIZATION}" ]]; then
  EXTRA_ARGS+=("--quantization" "${QUANTIZATION}")
fi
if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  EXTRA_ARGS+=("--enforce-eager")
fi

if [[ -z "${CC:-}" ]] && ! command -v gcc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1; then
  ZIG_CC="${PROJECT_DIR}/../.tooling/bin/zig-cc"
  ZIG_CXX="${PROJECT_DIR}/../.tooling/bin/zig-cxx"
  if [[ -x "${ZIG_CC}" ]]; then
    export CC="${ZIG_CC}"
    export CXX="${ZIG_CXX}"
  fi
fi

echo "Starting vLLM (detected ${VRAM_MIB} MiB VRAM): model=${MODEL} host=${HOST}:${PORT} gpu_mem=${GPU_MEM_UTIL} max_len=${MAX_MODEL_LEN} max_seqs=${MAX_NUM_SEQS} enforce_eager=${ENFORCE_EAGER}"

exec "${VLLM_BIN}" serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
