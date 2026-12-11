#!/bin/bash

# Submit one eval dataset/method run:
#   sbatch scripts/submit_05_run_eval.sh
#
# Example GSM8K smoke run:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,DATASET=gsm8k_test,MAX_EXAMPLES=10,RUN_NAME=smoke_gsm8k,OVERWRITE=1 scripts/submit_05_run_eval.sh
# Example full AIME run:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,DATASET=aime_2024_2025,RUN_NAME=aime_no_steer,OVERWRITE=1 scripts/submit_05_run_eval.sh
#
# Example RIFT steering smoke run:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,DATASET=gsm8k_test,METHOD=rift,LAYER=24,LAMBDA=1.0,START_TOKEN=10,MAX_EXAMPLES=10,RUN_NAME=smoke_gsm8k_rift_l24_lam1_start10,OVERWRITE=1 scripts/submit_05_run_eval.sh
#
# Example RIFT steering with hidden-norm-relative strength:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,DATASET=gsm8k_test,METHOD=rift,LAYER=24,STEERING_RATIO=0.38,START_TOKEN=0,MAX_EXAMPLES=20,RUN_NAME=smoke_gsm8k_rift_l24_ratio038_start0,OVERWRITE=1 scripts/submit_05_run_eval.sh
#
# Example RIFT steering only inside the think block:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,DATASET=gsm8k_test,METHOD=rift,LAYER=24,LAMBDA=12,START_TOKEN=100,STOP_AT_THINK_END=1,MAX_EXAMPLES=20,RUN_NAME=smoke_gsm8k_rift_l24_lam12_start100_thinkonly,OVERWRITE=1 scripts/submit_05_run_eval.sh
#
# Resume an interrupted run:
#   sbatch --export=ALL,MODEL_NAME=qwen3_8b,DATASET=gsm8k_test,RUN_NAME=smoke_gsm8k,RESUME=1 scripts/submit_05_run_eval.sh

#SBATCH --job-name=RIFT-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RIFT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODEL_NAME="${MODEL_NAME:-qwen3_8b}"
MODEL_CONFIG="${MODEL_CONFIG:-${RIFT_DIR}/configs/models/${MODEL_NAME}.yaml}"
DATASET="${DATASET:-aime_2024_2025}"
METHOD="${METHOD:-no_steer}"
LAYER="${LAYER:-}"
LAMBDA="${LAMBDA:-}"
STEERING_RATIO="${STEERING_RATIO:-}"
START_TOKEN="${START_TOKEN:-}"
STOP_AT_THINK_END="${STOP_AT_THINK_END:-0}"
VECTOR_PATH="${VECTOR_PATH:-}"
EVAL_DIR="${EVAL_DIR:-${RIFT_DIR}/data/eval_sets}"
OUTPUT_DIR="${OUTPUT_DIR:-${RIFT_DIR}/results/eval_runs}"
RUN_NAME="${RUN_NAME:-}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
BATCH_SIZE="${BATCH_SIZE:-1}"
MAX_EXAMPLES="${MAX_EXAMPLES:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-}"
SEED="${SEED:-42}"
OVERWRITE="${OVERWRITE:-0}"
RESUME="${RESUME:-0}"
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
  --dataset "${DATASET}"
  --method "${METHOD}"
  --eval-dir "${EVAL_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --device-map "${DEVICE_MAP}"
  --batch-size "${BATCH_SIZE}"
  --seed "${SEED}"
)

if [[ -n "${RUN_NAME}" ]]; then
  ARGS+=(--run-name "${RUN_NAME}")
fi

if [[ -n "${MAX_EXAMPLES}" ]]; then
  ARGS+=(--max-examples "${MAX_EXAMPLES}")
fi

if [[ -n "${MAX_NEW_TOKENS}" ]]; then
  ARGS+=(--max-new-tokens "${MAX_NEW_TOKENS}")
fi

if [[ -n "${LAYER}" ]]; then
  ARGS+=(--layer "${LAYER}")
fi

if [[ -n "${LAMBDA}" ]]; then
  ARGS+=(--lambda "${LAMBDA}")
fi

if [[ -n "${STEERING_RATIO}" ]]; then
  ARGS+=(--steering-ratio "${STEERING_RATIO}")
fi

if [[ -n "${START_TOKEN}" ]]; then
  ARGS+=(--start-token "${START_TOKEN}")
fi

if [[ "${STOP_AT_THINK_END}" == "1" ]]; then
  ARGS+=(--stop-at-think-end)
fi

if [[ -n "${VECTOR_PATH}" ]]; then
  ARGS+=(--vector-path "${VECTOR_PATH}")
fi

if [[ "${OVERWRITE}" == "1" ]]; then
  ARGS+=(--overwrite)
fi

if [[ "${RESUME}" == "1" ]]; then
  ARGS+=(--resume)
fi

echo "[1/1] Run RIFT eval"
echo "MODEL_CONFIG=${MODEL_CONFIG}"
echo "DATASET=${DATASET}"
echo "METHOD=${METHOD}"
echo "LAYER=${LAYER:-none}"
echo "LAMBDA=${LAMBDA:-none}"
echo "STEERING_RATIO=${STEERING_RATIO:-none}"
echo "START_TOKEN=${START_TOKEN:-none}"
echo "STOP_AT_THINK_END=${STOP_AT_THINK_END}"
echo "VECTOR_PATH=${VECTOR_PATH:-method default}"
echo "EVAL_DIR=${EVAL_DIR}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "RUN_NAME=${RUN_NAME:-auto timestamp}"
echo "DEVICE_MAP=${DEVICE_MAP}"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "MAX_EXAMPLES=${MAX_EXAMPLES:-all}"
echo "MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-model config}"
echo "SEED=${SEED}"
echo "OVERWRITE=${OVERWRITE}"
echo "RESUME=${RESUME}"

"${PYTHON_BIN}" "${RIFT_DIR}/scripts/05_run_eval.py" "${ARGS[@]}"

echo "RIFT eval finished successfully."
