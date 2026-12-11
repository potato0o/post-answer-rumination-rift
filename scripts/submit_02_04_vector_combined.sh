#!/bin/bash

# Submit combined stages 2-4 after raw traces already exist:
#   sbatch scripts/submit_02_04_vector_combined.sh
#
# Optional dependency on a stage-1 job:
#   sbatch --dependency=afterok:<JOB_ID> scripts/submit_02_04_vector_combined.sh
#
# Optional smoke run:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,MAX_RECORDS=10,MAX_ACCEPTED=1,OVERWRITE=1 scripts/submit_02_04_vector_combined.sh
#SBATCH --job-name=RIFT-combined
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RIFT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_NAME="${MODEL_NAME:-qwen3_8b}"
MODEL_CONFIG="${MODEL_CONFIG:-${RIFT_DIR}/configs/models/${MODEL_NAME}.yaml}"
TASK_CONFIG="${TASK_CONFIG:-${RIFT_DIR}/configs/tasks/math.yaml}"
RUN_CONFIG="${RUN_CONFIG:-${RIFT_DIR}/configs/runs/rift_vector_math.yaml}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
MAX_RECORDS="${MAX_RECORDS:-}"
MAX_ACCEPTED="${MAX_ACCEPTED:-}"
PROCESS_ALL="${PROCESS_ALL:-0}"
OVERWRITE="${OVERWRITE:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${RIFT_DIR}/logs"

RIFT_CACHE_ROOT="${RIFT_CACHE_ROOT:-${TMPDIR:-/tmp}/rift-cache-${USER:-user}}"
mkdir -p "${RIFT_CACHE_ROOT}/numba" "${RIFT_CACHE_ROOT}/outlines" "${RIFT_CACHE_ROOT}/datasets"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${RIFT_CACHE_ROOT}/numba}"
export OUTLINES_CACHE_DIR="${OUTLINES_CACHE_DIR:-${RIFT_CACHE_ROOT}/outlines}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${RIFT_CACHE_ROOT}/datasets}"
export TOKENIZERS_PARALLELISM=false

cd "${RIFT_DIR}"

COMMON_ARGS=(
  --model-config "${MODEL_CONFIG}"
  --task-config "${TASK_CONFIG}"
  --run-config "${RUN_CONFIG}"
)

OVERWRITE_ARG=()
if [[ "${OVERWRITE}" == "1" ]]; then
  OVERWRITE_ARG=(--overwrite)
fi

COMBINED_ARGS=()
if [[ -n "${MAX_RECORDS}" ]]; then
  COMBINED_ARGS+=(--max-records "${MAX_RECORDS}")
fi
if [[ -n "${MAX_ACCEPTED}" ]]; then
  COMBINED_ARGS+=(--max-accepted "${MAX_ACCEPTED}")
fi
if [[ "${PROCESS_ALL}" == "1" ]]; then
  COMBINED_ARGS+=(--process-all)
fi

echo "RIFT combined filter/extract and vector computation"
echo "MODEL_CONFIG=${MODEL_CONFIG}"
echo "TASK_CONFIG=${TASK_CONFIG}"
echo "RUN_CONFIG=${RUN_CONFIG}"
echo "MAX_RECORDS=${MAX_RECORDS:-all available raw traces}"
echo "MAX_ACCEPTED=${MAX_ACCEPTED:-run target unless PROCESS_ALL=1}"
echo "PROCESS_ALL=${PROCESS_ALL}"
echo "OVERWRITE=${OVERWRITE}"
echo

echo "[1/2] Combined filter, entropy replay, and hidden-state cache"
"${PYTHON_BIN}" "${RIFT_DIR}/scripts/02_filter_extract_hidden.py" \
  "${COMMON_ARGS[@]}" \
  --device-map "${DEVICE_MAP}" \
  "${COMBINED_ARGS[@]}" \
  "${OVERWRITE_ARG[@]}"

echo "[2/2] Compute steering vectors"
"${PYTHON_BIN}" "${RIFT_DIR}/scripts/04_compute_steering_vector.py" \
  "${COMMON_ARGS[@]}" \
  "${OVERWRITE_ARG[@]}"

echo "Combined stages 2-4 finished successfully."
