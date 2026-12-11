# Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models

**Yee Zhing Liew, Anwar P.P. Abdul Majeed, Andrew Huey Ping Tan** · **AAAI 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.11290v1-b31b1b.svg)](https://arxiv.org/abs/2612.11290v1)
[![Project Page](https://img.shields.io/badge/Project%20Page-rift.yeez.dpdns.org-2563eb.svg)](https://rift.yeez.dpdns.org/)

[![Vanilla Rumination vs. RIFT Steering](assets/rift-trace-demo.gif)](https://rift.yeez.dpdns.org/)

*Side-by-side comparison on GSM8K: vanilla decoding falls into prolonged post-answer rumination, whereas **RIFT** preserves productive solving and a brief verification before transitioning cleanly into the final answer. Try the [interactive trace inspector](https://rift.yeez.dpdns.org/) on the project page or view the [HD MP4 demo](assets/rift-trace-demo.mp4).*

## Overview

This repository contains the official PyTorch implementation of **Rumination-Informed Finalization Transition Steering (RIFT)**. RIFT is a training-free latent steering method that extracts layer-wise finalization directions from same-trace contrasts between post-answer rumination and natural exit windows in frozen reasoning traces, shortening redundant continuation after answer stabilization while largely preserving productive reasoning.

- **Paper:** [https://arxiv.org/abs/2612.11290v1](https://arxiv.org/abs/2612.11290v1)
- **Project Page:** [https://rift.yeez.dpdns.org/](https://rift.yeez.dpdns.org/)

## Repository Layout

```text
assets/                     Demo media for README showcase
configs/                    Model, task, and run configurations
data/eval_data_preparation/ Benchmark preparation utilities
scripts/                    Extraction, evaluation, and Slurm entry points
src/rift/                   Reusable RIFT implementation
```

## Installation

Create and activate a Python environment, then install all RIFT and evaluation dependencies:

```bash
pip install --no-deps -r requirements.txt
```

For LiveCodeBench, register the pinned official evaluator source after installing the requirements:

```bash
bash scripts/install_livecodebench_evaluator.sh
```

Model profiles use public Hugging Face model identifiers by default. To load a local checkpoint instead, add an optional `local_path` field to the relevant file under `configs/models/`. Keep machine-specific paths in an uncommitted local copy of the config.

## Extract a RIFT Vector

Run all commands from the repository root.

**Stage 1** generates reusable raw traces:

```bash
python3 scripts/01_generate_traces.py \
  --model-config configs/models/qwen3_8b.yaml \
  --task-config configs/tasks/math.yaml \
  --run-config configs/runs/rift_vector_math.yaml
```

**Stages 2 and 3** filter the traces, replay accepted examples, and cache hidden states:

```bash
python3 scripts/02_filter_extract_hidden.py \
  --model-config configs/models/qwen3_8b.yaml \
  --task-config configs/tasks/math.yaml \
  --run-config configs/runs/rift_vector_math.yaml
```

**Stage 4** computes the RIFT steering vector:

```bash
python3 scripts/04_compute_steering_vector.py \
  --model-config configs/models/qwen3_8b.yaml \
  --task-config configs/tasks/math.yaml \
  --run-config configs/runs/rift_vector_math.yaml
```

## Evaluate

Prepare the desired evaluation sets as described in [data/eval_data_preparation/README.md](data/eval_data_preparation/README.md), then run either unsteered generation or RIFT steering:

```bash
python3 scripts/05_run_eval.py \
  --model-config configs/models/qwen3_8b.yaml \
  --dataset gsm8k_test \
  --method rift \
  --layer 24 \
  --steering-ratio 0.3 \
  --start-token 50
```

Supported test sets: `gsm8k_test`, `aime_2024_2025`, `gpqa_diamond`, and `livecodebench_v6`.

Use `--lambda` instead of `--steering-ratio` for a fixed intervention strength (the two options are mutually exclusive). Pass `--stop-at-think-end` to disable steering after the generated `</think>` marker.

## Slurm

The provided Slurm scripts resolve the repository location dynamically and do not assume a particular cluster, partition, module system, or environment name. Activate the Python environment before submission and provide site-specific scheduler options on the command line when needed:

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

The scripts use `python3` by default. Set `PYTHON_BIN` to select another Python executable. Resource requests in the `#SBATCH` headers are starting points and may be overridden at submission time.

## Citation

If you find this work useful, please consider citing:

```bibtex
@misc{liew2026postanswerrumination,
  title={Post-Answer Rumination, Not Long Reasoning: Same-Trace Steering for Large Reasoning Models},
  author={Yee Zhing Liew and Anwar P. P. Abdul Majeed and Andrew Huey Ping Tan},
  year={2026},
  eprint={2612.11290},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2612.11290v1},
  note={AAAI 2027}
}
```
