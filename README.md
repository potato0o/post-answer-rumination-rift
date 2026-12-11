# Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models [AAAI 2027]

Official PyTorch implementation of the paper *Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models*.

This repository contains the reference implementation of
Rumination-Informed Finalization Transition Steering (RIFT). The pipeline
extracts layer-wise steering vectors from frozen reasoning traces and applies
them during evaluation.

## Repository layout

```text
configs/                    Model, task, and run configurations
data/eval_data_preparation/ Benchmark preparation utilities
scripts/                    Extraction, evaluation, and Slurm entry points
src/rift/                   Reusable RIFT implementation
```

Only RIFT and unsteered evaluation are implemented in this release.

## Installation

Create and activate a Python environment, then install all RIFT and evaluation
dependencies:

```bash
pip install --no-deps -r requirements.txt
```

For LiveCodeBench, register the pinned official evaluator source after installing
the requirements:

```bash
bash scripts/install_livecodebench_evaluator.sh
```

Model profiles use public Hugging Face model identifiers by default. To load a
local checkpoint instead, add an optional `local_path` field to the relevant
file under `configs/models/`. Keep machine-specific paths in an uncommitted
local copy of the config.

## Extract a RIFT vector

Run all commands from the repository root.

Stage 1 generates reusable raw traces:

```bash
python3 scripts/01_generate_traces.py \
  --model-config configs/models/qwen3_8b.yaml \
  --task-config configs/tasks/math.yaml \
  --run-config configs/runs/rift_vector_math.yaml
```

Stages 2 and 3 filter the traces, replay accepted examples, and cache hidden
states:

```bash
python3 scripts/02_filter_extract_hidden.py \
  --model-config configs/models/qwen3_8b.yaml \
  --task-config configs/tasks/math.yaml \
  --run-config configs/runs/rift_vector_math.yaml
```

Stage 4 computes the RIFT vector:

```bash
python3 scripts/04_compute_steering_vector.py \
  --model-config configs/models/qwen3_8b.yaml \
  --task-config configs/tasks/math.yaml \
  --run-config configs/runs/rift_vector_math.yaml
```

## Evaluate

Prepare the desired evaluation sets as described in
`data/eval_data_preparation/README.md`, then run either unsteered generation or
RIFT steering:

```bash
python3 scripts/05_run_eval.py \
  --model-config configs/models/qwen3_8b.yaml \
  --dataset gsm8k_test \
  --method rift \
  --layer 24 \
  --steering-ratio 0.3 \
  --start-token 50
```

The supported test sets are `gsm8k_test`, `aime_2024_2025`,
`gpqa_diamond`, and `livecodebench_v6`.

Use `--lambda` instead of `--steering-ratio` for a fixed intervention strength.
The two options are mutually exclusive. Pass `--stop-at-think-end` to disable
steering after the generated `</think>` marker.

## Slurm

The provided Slurm scripts resolve the repository location dynamically and do
not assume a particular cluster, partition, module system, or environment name.
Activate the Python environment before submission and provide site-specific
scheduler options on the command line when needed:

```bash
sbatch --partition=<PARTITION> scripts/submit_01_generate_traces.sh
sbatch --dependency=afterok:<JOB_ID> \
  --partition=<PARTITION> scripts/submit_02_04_vector_combined.sh
```

A small smoke run can be submitted with:

```bash
sbatch --export=ALL,MODEL_NAME=qwen3_8b,MAX_PROMPTS=10,OVERWRITE=1 \
  scripts/submit_01_generate_traces.sh
```

The scripts use `python3` by default. Set `PYTHON_BIN` to select another Python
executable. Resource requests in the `#SBATCH` headers are starting points and
may be overridden at submission time.
