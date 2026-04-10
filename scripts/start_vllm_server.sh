#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

RUN_TAG="${CIK_RUN_TAG:-vllm_server}"
LOG_DIR="${CIK_LOG_DIR:-${ROOT}/logs/${RUN_TAG}}"
CACHE_ROOT="${CIK_CACHE_ROOT:-${ROOT}/cache/${RUN_TAG}}"
PORT="${CIK_VLLM_PORT:-8000}"
HOST="${CIK_VLLM_HOST:-127.0.0.1}"
MODEL="${CIK_VLLM_MODEL_NAME:?CIK_VLLM_MODEL_NAME must be set}"
TP_SIZE="${CIK_VLLM_TP_SIZE:-1}"
GPU_MEM_UTIL="${CIK_VLLM_GPU_MEM_UTIL:-0.90}"
VLLM_PY="${CIK_VLLM_PY:-/projects/bcqc/mweng/conda/envs/vllm-env/bin/python}"
LOG_FILE="${LOG_DIR}/vllm_server.log"

mkdir -p "${LOG_DIR}" "${CACHE_ROOT}"

export PYTHONUNBUFFERED=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${CACHE_ROOT}}"
export HF_HOME="${HF_HOME:-${CACHE_ROOT}}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TORCH_HOME="${TORCH_HOME:-${HF_HOME}/torch}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${CACHE_ROOT}/vllm}"
mkdir -p "${HF_HOME}" "${HUGGINGFACE_HUB_CACHE}" "${TRANSFORMERS_CACHE}" "${TORCH_HOME}" "${VLLM_CACHE_ROOT}"

: > "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Starting vLLM for ${MODEL} on ${HOST}:${PORT}" >> "${LOG_FILE}"
echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Cache root: ${CACHE_ROOT}" >> "${LOG_FILE}"

if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] HF token not set; this is only valid for public models." >> "${LOG_FILE}"
fi

if command -v ss >/dev/null 2>&1 && ss -ltn | awk '{print $4}' | grep -q ":${PORT}$"; then
  echo "Port ${PORT} is already in use." >&2
  exit 1
fi

exec "${VLLM_PY}" -m vllm.entrypoints.openai.api_server \
  --model "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --enforce-eager \
  >> "${LOG_FILE}" 2>&1
