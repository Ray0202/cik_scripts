#!/bin/bash
#SBATCH --job-name=cik_llama3_70b_llmp
#SBATCH --account=bcqc-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:4
#SBATCH --gpu-bind=closest
#SBATCH --constraint=scratch
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

RUN_TAG="${CIK_RUN_TAG:-llama3_70b_llmp_vllm}"
LOG_DIR="${CIK_LOG_DIR:-${ROOT}/logs/${RUN_TAG}}"
CACHE_ROOT="${CIK_CACHE_ROOT:-${ROOT}/cache/${RUN_TAG}}"
OUTPUT_DIR="${CIK_OUTPUT_DIR:-${ROOT}/outputs/${RUN_TAG}}"
START_SCRIPT="${ROOT}/scripts/start_vllm_server.sh"
CIK_PY="${CIK_PY:-/projects/bcqc/mweng/conda/envs/cik/bin/python}"

VLLM_PORT="${CIK_VLLM_PORT:-8000}"
VLLM_HOST="${CIK_VLLM_HOST:-127.0.0.1}"
VLLM_BASE_URL="http://${VLLM_HOST}:${VLLM_PORT}/v1"
MODEL_NAME="${CIK_VLLM_MODEL_NAME:-meta-llama/Meta-Llama-3-70B-Instruct}"
EXP_SPEC="${CIK_EXP_SPEC:-configs/config_llmp_llama3_70b_vllm.json}"
PARQUET_PATH="${CIK_PARQUET_PATH:-${ROOT}/data/test-00000-of-00001.parquet}"
N_SAMPLES="${CIK_N_SAMPLES:-25}"
METRICS="${CIK_METRICS:-MAE,RMSE,CAWE,DTR,TWCRPS}"
MAX_ROWS="${CIK_MAX_ROWS:-}"

mkdir -p "${ROOT}/logs" "${LOG_DIR}" "${CACHE_ROOT}" "${OUTPUT_DIR}"

module purge
module load cuda

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export PYTHONUNBUFFERED=1
export CIK_RUN_TAG="${RUN_TAG}"
export CIK_LOG_DIR="${LOG_DIR}"
export CIK_CACHE_ROOT="${CACHE_ROOT}"
export CIK_VLLM_HOST="${VLLM_HOST}"
export CIK_VLLM_PORT="${VLLM_PORT}"
export CIK_VLLM_MODEL_NAME="${MODEL_NAME}"
export CIK_VLLM_TP_SIZE="${CIK_VLLM_TP_SIZE:-4}"
export CIK_VLLM_GPU_MEM_UTIL="${CIK_VLLM_GPU_MEM_UTIL:-0.95}"
export CIK_LLMP_VLLM_BASE_URL="${VLLM_BASE_URL}"
export CIK_LLMP_VLLM_API_KEY="${CIK_LLMP_VLLM_API_KEY:-EMPTY}"
export CIK_LLMP_VLLM_MODEL="${MODEL_NAME}"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    kill "${SERVER_PID}" >/dev/null 2>&1 || true
    wait "${SERVER_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

bash "${START_SCRIPT}" &
SERVER_PID=$!

for _ in $(seq 1 180); do
  if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
    echo "vLLM server process exited before becoming ready. See ${LOG_DIR}/vllm_server.log" >&2
    exit 1
  fi
  if curl -fsS "${VLLM_BASE_URL}/models" >/dev/null 2>&1; then
    echo "vLLM is ready at ${VLLM_BASE_URL}"
    break
  fi
  sleep 10
done

if ! curl -fsS "${VLLM_BASE_URL}/models" >/dev/null 2>&1; then
  echo "Timed out waiting for vLLM at ${VLLM_BASE_URL}" >&2
  exit 1
fi

CMD=(
  "${CIK_PY}" -u run_baselines_parquet.py
  --exp-spec "${EXP_SPEC}"
  --parquet "${PARQUET_PATH}"
  --n-samples "${N_SAMPLES}"
  --metrics "${METRICS}"
  --output "${OUTPUT_DIR}"
)

if [[ -n "${MAX_ROWS}" ]]; then
  CMD+=(--max-rows "${MAX_ROWS}")
fi

"${CMD[@]}"
