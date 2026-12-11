# Eval Data Preparation

This directory contains the one-time utilities for freezing benchmark inputs
into local JSONL files. Main eval jobs should read from `data/eval_sets/` and
should not download or reshuffle datasets.

## Quick Local Check

The default command prepares the already-local AIME 2024+2025 file:

```bash
python3 data/eval_data_preparation/prepare_eval_sets.py --overwrite
```

## Prepare Specific Datasets

```bash
python3 data/eval_data_preparation/prepare_eval_sets.py \
  --datasets gsm8k aime gpqa livecodebench \
  --lcb-release v6 \
  --overwrite
```

Use `--max-records N` for smoke snapshots.

If LiveCodeBench download fails due to a transient SSL or Xet/LFS issue, fetch
the raw file first and rerun the prep script:

```bash
hf download livecodebench/code_generation_lite test6.jsonl \
  --type dataset \
  --local-dir data/eval_data_preparation/livecodebench_raw

python3 data/eval_data_preparation/prepare_eval_sets.py \
  --datasets livecodebench \
  --lcb-release v6 \
  --overwrite
```

## Outputs

```text
data/eval_sets/gsm8k_test.jsonl
data/eval_sets/aime_2024_2025.jsonl
data/eval_sets/gpqa_diamond.jsonl
data/eval_sets/livecodebench_v6.jsonl
data/eval_sets/dataset_manifest.json
```

## Notes

- GSM8K is loaded from Hugging Face dataset `openai/gsm8k`, config `main`,
  split `test`. The script first tries the Hugging Face Dataset Viewer API, so
  it does not require the Python `datasets` package for GSM8K.
- AIME is copied from `data/aime/aime_2024_2025.jsonl` and normalized into the
  shared eval schema.
- GPQA-Diamond uses the gated Hugging Face dataset `Idavidrein/gpqa`. You must
  have accepted the dataset terms and be logged in with a token before running
  that portion.
- LiveCodeBench uses `livecodebench/code_generation_lite`, split `test`, and a
  pinned release version. The prep script streams the repo's raw `test*.jsonl`
  files directly instead of using the deprecated Hugging Face dataset loading
  script path. The output is a lightweight generation manifest by default; later
  scoring should use the official LiveCodeBench evaluator.
