#!/usr/bin/env bash
set -euo pipefail

# Launch Ollama with cross-platform hardware-adaptive defaults (NVIDIA CUDA, Apple Silicon, or CPU-only).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if command -v nvidia-smi >/dev/null 2>&1; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]')"
  if [[ "${VRAM_MIB}" =~ ^[0-9]+$ ]] && (( VRAM_MIB >= 14000 )); then
    DEFAULT_MODEL="qwen2.5:7b"
    DEFAULT_PARALLEL="16"
    DEFAULT_CTX="4096"
  elif [[ "${VRAM_MIB}" =~ ^[0-9]+$ ]] && (( VRAM_MIB >= 7500 )); then
    DEFAULT_MODEL="qwen2.5:3b"
    DEFAULT_PARALLEL="8"
    DEFAULT_CTX="4096"
  else
    DEFAULT_MODEL="qwen2.5:1.5b"
    DEFAULT_PARALLEL="8"
    DEFAULT_CTX="2048"
  fi
elif [[ "${OS_NAME}" == "Darwin" ]] && [[ "${ARCH_NAME}" == "arm64" ]]; then
  DEFAULT_MODEL="qwen2.5:3b"
  DEFAULT_PARALLEL="4"
  DEFAULT_CTX="4096"
else
  DEFAULT_MODEL="qwen2.5:0.5b"
  DEFAULT_PARALLEL="2"
  DEFAULT_CTX="2048"
fi

MODEL="${MODEL:-${DEFAULT_MODEL}}"
if [[ -z "${OLLAMA_MODELS:-}" ]] && [[ -d "${PROJECT_DIR}/../.tooling/ollama-models" ]]; then
  export OLLAMA_MODELS="${PROJECT_DIR}/../.tooling/ollama-models"
fi
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-${DEFAULT_PARALLEL}}"
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-${DEFAULT_CTX}}"
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

LOCAL_OLLAMA="${PROJECT_DIR}/../.tooling/ollama/bin/ollama"
if [[ -x "${LOCAL_OLLAMA}" ]]; then
  OLLAMA_BIN="${LOCAL_OLLAMA}"
elif command -v ollama >/dev/null 2>&1; then
  OLLAMA_BIN="$(command -v ollama)"
else
  echo "Error: ollama binary not found at ${LOCAL_OLLAMA} or in PATH." >&2
  exit 1
fi

if curl -fsS "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
  echo "Ollama is already running at http://${OLLAMA_HOST}; pulling ${MODEL}..."
  "${OLLAMA_BIN}" pull "${MODEL}"
  echo "Ollama ready with ${MODEL} (using existing server)."
  exit 0
fi

echo "Starting Ollama (${OS_NAME}/${ARCH_NAME}): bin=${OLLAMA_BIN} host=${OLLAMA_HOST} num_parallel=${OLLAMA_NUM_PARALLEL} ctx=${OLLAMA_CONTEXT_LENGTH}"
"${OLLAMA_BIN}" serve &
SERVER_PID=$!

trap 'kill "${SERVER_PID}" 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  if curl -fsS "http://${OLLAMA_HOST}/api/tags" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo "Ensuring model is pulled: ${MODEL}"
"${OLLAMA_BIN}" pull "${MODEL}"
echo "Ollama ready with ${MODEL} (Ctrl+C to stop)"
wait "${SERVER_PID}"
