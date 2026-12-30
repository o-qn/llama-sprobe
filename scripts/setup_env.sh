#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${ROOT}/.cache/huggingface"
mkdir -p "${HF_HOME}" "${ROOT}/models" "${ROOT}/data" "${ROOT}/results"

echo "[llama-sprobe] Project root : ${ROOT}"
echo "[llama-sprobe] HF_HOME      : ${HF_HOME}"

if [ ! -d "${ROOT}/.venv" ]; then
    echo "[llama-sprobe] Creating Python 3.12 virtualenv with uv..."
    uv venv --python 3.12 "${ROOT}/.venv"
fi

echo "[llama-sprobe] Installing Python dependencies..."
uv pip install --python "${ROOT}/.venv/bin/python" -e "${ROOT}"
echo "[llama-sprobe] Python environment ready: ${ROOT}/.venv/bin/python"
