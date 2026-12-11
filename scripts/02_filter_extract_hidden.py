#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path


RIFT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RIFT_ROOT))

from src.rift.activation_cache import append_record_cache, save_npz_cache
from src.rift.config import (
    ensure_model_in_run,
    load_model_config,
    load_run_config,
    load_task_config,
    output_dir,
    selected_layers,
)
from src.rift.entropy import candidate_entropies_from_logits, candidate_logit_plan
from src.rift.gates import finalize_trace_with_entropy, prepare_trace_for_entropy
from src.rift.io import assert_can_write, read_jsonl, write_json, write_jsonl
from src.rift.model_profiles import load_model
from src.rift.replay import exact_replay_ids, replay_hidden_states_and_logits
from src.rift.reports import filter_report


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combined stage 02/03: filter traces, recompute candidate entropy, and cache hidden states."
    )
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--run-config", required=True)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-accepted", type=int, default=None)
    parser.add_argument("--process-all", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _clear_outputs(paths, overwrite: bool) -> None:
    if not overwrite:
        return
    for path in paths:
        if path.exists():
            path.unlink()


def _replay_error_record(raw_record, exc):
    return {
        "id": raw_record.get("id"),
        "model_name": raw_record.get("model_name"),
        "filter_status": "parse_error",
        "reason": "replay/filter error: {}".format(exc),
        "question": raw_record.get("question"),
        "ground_truth_answer": raw_record.get("ground_truth_answer"),
        "final_answer_text": None,
        "early_answer_text": None,
    }


def main():
    args = parse_args()
    model_config = load_model_config(args.model_config)
    task_config = load_task_config(args.task_config)
    run_config = load_run_config(args.run_config)
    ensure_model_in_run(model_config, run_config)
    layers = selected_layers(model_config, run_config)

    frozen_dir = output_dir(model_config, task_config, "frozen")
    activation_dir = output_dir(model_config, task_config, "activations")
    raw_path = frozen_dir / "raw_traces.jsonl"
    accepted_path = frozen_dir / "accepted_manifest.jsonl"
    rejected_path = frozen_dir / "rejected_manifest.jsonl"
    report_path = frozen_dir / "filter_report.json"
    metadata_path = activation_dir / "metadata.json"
    layer_paths = [activation_dir / "layer_{}.npz".format(layer) for layer in layers]
    output_paths = [accepted_path, rejected_path, report_path, metadata_path] + layer_paths

    for path in output_paths:
        assert_can_write(str(path), overwrite=args.overwrite)
    _clear_outputs(output_paths, args.overwrite)

    if not raw_path.exists():
        raise FileNotFoundError("Missing raw traces: {}".format(raw_path))

    if args.process_all:
        target_accepted = None
    elif args.max_accepted is not None:
        target_accepted = int(args.max_accepted)
    else:
        target_accepted = int(run_config["target_accepted_traces"])

    print("Combined filter/extract")
    print("Raw traces: {}".format(raw_path))
    print("Layers: {}".format(layers))
    print("Target accepted: {}".format(target_accepted if target_accepted is not None else "all"))

    model = load_model(model_config, device_map=args.device_map)
    accepted = []
    rejected = []
    activation_cache = {}
    processed = 0
    replayed = 0

    for raw_record in read_jsonl(str(raw_path)):
        if args.max_records is not None and processed >= args.max_records:
            break
        if target_accepted is not None and len(accepted) >= target_accepted:
            break
        processed += 1

        prepared = prepare_trace_for_entropy(raw_record, task_config["gates"])
        if prepared.get("filter_status") != "needs_entropy":
            rejected.append(prepared)
            continue

        try:
            input_ids = exact_replay_ids(raw_record)
            prompt_len = len(raw_record.get("prompt_token_ids", []))
            candidates = prepared.get("candidates", [])
            logit_positions, logit_ranges = candidate_logit_plan(prompt_len, candidates)
            hidden_by_layer, selected_logits = replay_hidden_states_and_logits(
                model,
                input_ids,
                layers,
                logit_positions,
            )
            replayed += 1
            candidate_entropies = candidate_entropies_from_logits(
                selected_logits,
                logit_ranges,
                model_config,
                task_config["gates"],
            )
            filtered = finalize_trace_with_entropy(raw_record, prepared, candidate_entropies)
        except Exception as exc:
            rejected.append(_replay_error_record(raw_record, exc))
            continue

        if filtered.get("filter_status") != "accepted":
            rejected.append(filtered)
            continue

        if append_record_cache(activation_cache, filtered, hidden_by_layer, run_config):
            accepted.append(filtered)
        else:
            rejected.append(_replay_error_record(raw_record, "accepted trace had unusable activation windows"))

        if processed % 10 == 0 or len(accepted) % 10 == 0:
            print(
                "Processed {} traces, replayed {}, accepted {}".format(
                    processed,
                    replayed,
                    len(accepted),
                )
            )

    write_jsonl(str(accepted_path), accepted)
    write_jsonl(str(rejected_path), rejected)
    report = filter_report(accepted + rejected)
    report.update(
        {
            "num_processed_records": processed,
            "num_replayed_records": replayed,
            "target_accepted_traces": target_accepted,
            "stopped_at_target": target_accepted is not None and len(accepted) >= target_accepted,
        }
    )
    write_json(str(report_path), report)
    metadata = save_npz_cache(
        activation_cache,
        str(activation_dir),
        dtype=run_config.get("activation_cache", {}).get("dtype", "float16"),
    )

    print("Accepted {} / {} processed traces".format(len(accepted), processed))
    print("Replayed {} traces for entropy/hidden states".format(replayed))
    print("Wrote {}".format(accepted_path))
    print("Wrote {}".format(rejected_path))
    print("Wrote {}".format(report_path))
    print("Wrote activation caches to {}".format(activation_dir))
    print(metadata)


if __name__ == "__main__":
    main()
