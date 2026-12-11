#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path


RIFT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RIFT_ROOT))

from src.rift.config import ensure_model_in_run, load_model_config, load_run_config, load_task_config, output_dir
from src.rift.generation import generate_traces_batched, load_or_create_math_prompts
from src.rift.io import assert_can_write
from src.rift.model_profiles import load_model, load_tokenizer


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 01: free-generate raw RIFT traces.")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--run-config", required=True)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=2,
                        help="Number of prompts per model.generate() call (default: 2).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--overwrite-prompts", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing raw_traces.jsonl by skipping already-generated prompts.")
    parser.add_argument("--include-entropy", action="store_true",
                        help="Legacy/debug mode: store per-token entropy during generation.")
    parser.add_argument("--prepare-prompts-only", action="store_true",
                        help="Create or load the shared prompt cache and exit before loading the model.")
    return parser.parse_args()


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r") as f:
        return sum(1 for _ in f)


def main():
    args = parse_args()
    model_config = load_model_config(args.model_config)
    task_config = load_task_config(args.task_config)
    run_config = load_run_config(args.run_config)
    ensure_model_in_run(model_config, run_config)
    if task_config["task"] != "math":
        raise ValueError("Stage 01 currently supports math only.")

    if args.prepare_prompts_only:
        prompts = load_or_create_math_prompts(task_config, run_config, overwrite=args.overwrite_prompts)
        if args.max_prompts is not None:
            prompts = prompts[: args.max_prompts]
        print("Prepared {} prompts at {}".format(len(prompts), RIFT_ROOT / run_config["source"]["prompts_path"]))
        return

    out_dir = output_dir(model_config, task_config, "frozen")
    raw_path = out_dir / "raw_traces.jsonl"

    # Resume support
    existing_count = 0
    if args.resume and raw_path.exists():
        existing_count = _count_lines(raw_path)
        if existing_count > 0:
            print("Resuming: found {} existing traces, skipping first {} prompts".format(
                existing_count, existing_count))
    elif not args.resume:
        assert_can_write(str(raw_path), overwrite=args.overwrite)
        if raw_path.exists() and args.overwrite:
            raw_path.unlink()

    prompts = load_or_create_math_prompts(task_config, run_config, overwrite=args.overwrite_prompts)
    if args.max_prompts is not None:
        prompts = prompts[: args.max_prompts]

    # Skip already-processed prompts
    prompts = prompts[existing_count:]

    if not prompts:
        print("All prompts already processed ({} traces exist)".format(existing_count))
        return

    print("Generating {} traces (batch_size={}, include_entropy={})".format(
        len(prompts), args.batch_size, args.include_entropy))

    tokenizer = load_tokenizer(model_config)
    model = load_model(model_config, device_map=args.device_map)
    count = generate_traces_batched(
        prompts, model, tokenizer, model_config, task_config, str(raw_path),
        batch_size=args.batch_size,
        include_entropy=args.include_entropy,
    )
    print("Wrote {} new raw traces to {} (total: {})".format(count, raw_path, existing_count + count))


if __name__ == "__main__":
    main()
