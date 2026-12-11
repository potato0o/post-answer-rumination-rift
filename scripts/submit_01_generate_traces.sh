#!/bin/bash

# Submit stage 1 only:
#   sbatch scripts/submit_01_generate_traces.sh
#
# Optional smoke run:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,MAX_PROMPTS=10,OVERWRITE=1 scripts/submit_01_generate_traces.sh
#
# Resume a crashed run with batching:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,BATCH_SIZE=4,RESUME=1 scripts/submit_01_generate_traces.sh
#
# Legacy/debug entropy-at-generation mode:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,INCLUDE_ENTROPY=1,OVERWRITE=1 scripts/submit_01_generate_traces.sh

#SBATCH --job-name=RIFT-gen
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
MAX_PROMPTS="${MAX_PROMPTS:-}"
OVERWRITE="${OVERWRITE:-0}"
OVERWRITE_PROMPTS="${OVERWRITE_PROMPTS:-0}"
BATCH_SIZE="${BATCH_SIZE:-2}"
RESUME="${RESUME:-0}"
INCLUDE_ENTROPY="${INCLUDE_ENTROPY:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${RIFT_DIR}/logs"

RIFT_CACHE_ROOT="${RIFT_CACHE_ROOT:-${TMPDIR:-/tmp}/rift-cache-${USER:-user}}"
mkdir -p "${RIFT_CACHE_ROOT}/numba" "${RIFT_CACHE_ROOT}/outlines" "${RIFT_CACHE_ROOT}/datasets"
export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-${RIFT_CACHE_ROOT}/numba}"
export OUTLINES_CACHE_DIR="${OUTLINES_CACHE_DIR:-${RIFT_CACHE_ROOT}/outlines}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${RIFT_CACHE_ROOT}/datasets}"
export TOKENIZERS_PARALLELISM=false

cd "${RIFT_DIR}"

ARGS=(
  --model-config "${MODEL_CONFIG}"
  --task-config "${TASK_CONFIG}"
  --run-config "${RUN_CONFIG}"
  --device-map "${DEVICE_MAP}"
)

if [[ -n "${MAX_PROMPTS}" ]]; then
  ARGS+=(--max-prompts "${MAX_PROMPTS}")
fi

if [[ "${OVERWRITE}" == "1" ]]; then
  ARGS+=(--overwrite)
fi

if [[ "${OVERWRITE_PROMPTS}" == "1" ]]; then
  ARGS+=(--overwrite-prompts)
fi

ARGS+=(--batch-size "${BATCH_SIZE}")

if [[ "${RESUME}" == "1" ]]; then
  ARGS+=(--resume)
fi

if [[ "${INCLUDE_ENTROPY}" == "1" ]]; then
  ARGS+=(--include-entropy)
fi

echo "[1/1] Generate reusable raw traces"
echo "MODEL_CONFIG=${MODEL_CONFIG}"
echo "TASK_CONFIG=${TASK_CONFIG}"
echo "RUN_CONFIG=${RUN_CONFIG}"
echo "MAX_PROMPTS=${MAX_PROMPTS:-all configured prompts}"
echo "OVERWRITE=${OVERWRITE}"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "RESUME=${RESUME}"
echo "INCLUDE_ENTROPY=${INCLUDE_ENTROPY}"

"${PYTHON_BIN}" "${RIFT_DIR}/scripts/01_generate_traces.py" "${ARGS[@]}"

echo "Raw trace generation finished successfully."
