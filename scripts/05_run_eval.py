#!/usr/bin/env python3
import argparse
import re
import sys
from array import array
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


RIFT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RIFT_ROOT))

from src.rift.config import RIFT_ROOT as CONFIG_ROOT
from src.rift.config import load_model_config, load_task_config, portable_path
from src.rift.eval_scoring import (
    dataset_file_name,
    dataset_task_config_path,
    format_eval_question,
    score_record,
    summarize_scores,
)
from src.rift.generation import token_char_offsets
from src.rift.io import append_jsonl, assert_can_write, read_jsonl, write_json, write_jsonl
from src.rift.livecodebench_scoring import (
    ensure_livecodebench_available,
    load_livecodebench_samples,
    score_livecodebench_generations,
)
from src.rift.model_profiles import generation_kwargs, load_model, load_tokenizer, render_prompt
from src.rift.text import repair_tokenizer_artifacts


SUPPORTED_DATASETS = (
    "gsm8k_test",
    "aime_2024_2025",
    "gpqa_diamond",
    "livecodebench_v6",
)
STEERING_METHODS = {"rift"}
SUPPORTED_METHODS = {"no_steer"} | STEERING_METHODS

REPETITION_ABORT_MIN_GENERATED_TOKENS = 5000
REPETITION_ABORT_CHECK_EVERY_TOKENS = 256
REPETITION_ABORT_TAIL_TOKENS = 768
REPETITION_ABORT_MIN_REPEATS = 4
REPETITION_ABORT_MIN_SEGMENT_CHARS = 20
REPETITION_ABORT_MIN_TOKEN_CYCLE_TOKENS = 32
REPETITION_ABORT_MAX_TOKEN_PATTERN_TOKENS = 64
REPETITION_ABORT_TOKEN_COLLAPSE_MIN_TOKENS = 128
REPETITION_ABORT_TOKEN_COLLAPSE_TOP_RATIO = 0.45
REPETITION_ABORT_TOKEN_COLLAPSE_UNIQUE_RATIO = 0.12
REPETITION_ABORT_ARTIFACT_TAIL_CHARS = 6000
REPETITION_ABORT_ARTIFACT_MIN_HITS = 40
REPETITION_ABORT_ARTIFACT_MIN_CHAR_RATIO = 0.35
CHAT_END_MARKERS = ("<|end|>", "<|im_end|>", "<|eot_id|>")
ARTIFACT_TOKEN_NAME_RE = re.compile(r"Return|Generate|Example|Problem|Task")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run one RIFT eval dataset with one method."
    )
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--method", default="no_steer")
    parser.add_argument("--layer", type=int, default=None,
                        help="Transformer layer index used for RIFT steering.")
    parser.add_argument("--lambda", dest="steering_lambda", type=float, default=None,
                        help="Fixed RIFT activation steering strength.")
    parser.add_argument("--steering-ratio", type=float, default=None,
                        help="Adaptive steering strength as a fraction of the current final-position hidden-state norm.")
    parser.add_argument("--start-token", type=int, default=None,
                        help="Start steering after this many generated tokens. 0 means steer from the first generated token.")
    parser.add_argument("--stop-at-think-end", action="store_true",
                        help="For steering methods, stop applying the vector after the generated </think> marker is observed.")
    parser.add_argument("--vector-path", default=None,
                        help="Optional path to a torch vector file. Defaults depend on --method.")
    parser.add_argument("--eval-dir", default=str(CONFIG_ROOT / "data" / "eval_sets"))
    parser.add_argument("--output-dir", default=str(CONFIG_ROOT / "results" / "eval_runs"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--lcb-raw-dir",
        default=str(CONFIG_ROOT / "data" / "eval_data_preparation" / "livecodebench_raw"),
        help="Directory containing raw LiveCodeBench test*.jsonl files for official scoring.",
    )
    parser.add_argument(
        "--lcb-num-process-evaluate",
        type=int,
        default=12,
        help="Number of official LiveCodeBench evaluator worker processes.",
    )
    parser.add_argument(
        "--lcb-timeout",
        type=int,
        default=6,
        help="Per-test timeout, in seconds, passed to the official LiveCodeBench evaluator.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        from transformers import set_seed

        set_seed(seed)
    except Exception:
        pass


def _run_name(args) -> str:
    if args.run_name:
        return args.run_name
    return "eval_{}".format(datetime.now().strftime("%Y%m%d_%H%M%S"))


def _validate_args(args) -> None:
    if args.method not in SUPPORTED_METHODS:
        raise ValueError(
            "Method '{}' is not implemented. Use one of: {}.".format(
                args.method,
                ", ".join(sorted(SUPPORTED_METHODS)),
            )
        )
    if args.method in STEERING_METHODS:
        if args.layer is None:
            raise ValueError("--method {} requires --layer.".format(args.method))
        has_lambda = args.steering_lambda is not None
        has_ratio = getattr(args, "steering_ratio", None) is not None
        if has_lambda == has_ratio:
            raise ValueError(
                "--method {} requires exactly one of --lambda or --steering-ratio.".format(
                    args.method
                )
            )
        if has_ratio and float(args.steering_ratio) < 0.0:
            raise ValueError("--steering-ratio must be non-negative.")
        if args.start_token is None:
            raise ValueError("--method {} requires --start-token.".format(args.method))
    elif (
        args.layer is not None
        or args.steering_lambda is not None
        or getattr(args, "steering_ratio", None) is not None
        or args.start_token is not None
        or args.vector_path
        or bool(getattr(args, "stop_at_think_end", False))
    ):
        raise ValueError("--layer, --lambda, --steering-ratio, --start-token, --stop-at-think-end, and --vector-path are only valid with steering methods.")
    if args.start_token is not None and args.start_token < 0:
        raise ValueError("--start-token must be non-negative.")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.max_examples is not None and args.max_examples < 0:
        raise ValueError("--max-examples must be non-negative.")
    if args.lcb_num_process_evaluate <= 0:
        raise ValueError("--lcb-num-process-evaluate must be positive.")
    if args.lcb_timeout <= 0:
        raise ValueError("--lcb-timeout must be positive.")
    if args.overwrite and args.resume:
        raise ValueError("--overwrite and --resume are mutually exclusive.")


def _eval_dataset_path(eval_dir: Path, dataset_name: str) -> Path:
    return eval_dir / dataset_file_name(dataset_name)


def _load_eval_records(
    eval_dir: Path,
    dataset_name: str,
    max_examples: int = None,
) -> List[Dict[str, Any]]:
    path = eval_dir / dataset_file_name(dataset_name)
    if not path.exists():
        raise FileNotFoundError("Missing eval dataset: {}".format(path))
    records = list(read_jsonl(str(path)))
    if max_examples is not None:
        records = records[:max_examples]
    return records


def _prepare_output_paths(base_dir: Path, overwrite: bool, resume: bool) -> Tuple[Path, Path, Path]:
    generations_path = base_dir / "generations.jsonl"
    scores_path = base_dir / "scores.jsonl"
    metrics_path = base_dir / "metrics.json"
    base_dir.mkdir(parents=True, exist_ok=True)

    if overwrite:
        for path in (generations_path, scores_path, metrics_path):
            if path.exists():
                path.unlink()
    elif not resume:
        for path in (generations_path, scores_path, metrics_path):
            assert_can_write(str(path), overwrite=False)
    return generations_path, scores_path, metrics_path


def _existing_ids(path: Path) -> set:
    if not path.exists():
        return set()
    return {row.get("example_id") for row in read_jsonl(str(path)) if row.get("example_id")}


def _existing_scores(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return list(read_jsonl(str(path)))


def _generation_kwargs(model_config: Dict[str, Any], max_new_tokens: int = None) -> Dict[str, Any]:
    kwargs = generation_kwargs(model_config)
    if max_new_tokens is not None:
        kwargs["max_new_tokens"] = int(max_new_tokens)
    return kwargs


def _default_vector_path(model_config: Dict[str, Any], method: str) -> Path:
    if method == "rift":
        return CONFIG_ROOT / "data" / "vectors" / model_config["short_name"] / "math" / "v_rift.pt"
    raise ValueError("No default vector path is defined for method '{}'.".format(method))


def _load_steering_vector(model_config: Dict[str, Any], args):
    import torch

    vector_path = Path(args.vector_path) if args.vector_path else _default_vector_path(model_config, args.method)
    if not vector_path.exists():
        raise FileNotFoundError("Missing {} vector file: {}".format(args.method.upper(), vector_path))
    try:
        data = torch.load(str(vector_path), map_location="cpu", weights_only=True)
    except TypeError:
        data = torch.load(str(vector_path), map_location="cpu")
    vectors = data.get("vectors")
    if not isinstance(vectors, dict):
        raise ValueError("Vector file {} does not contain a vectors mapping.".format(vector_path))
    vector = vectors.get(args.layer)
    if vector is None:
        vector = vectors.get(str(args.layer))
    if vector is None:
        available = sorted(str(key) for key, value in vectors.items() if value is not None)
        raise ValueError(
            "Layer {} was not found in {}. Available layers: {}".format(
                args.layer,
                vector_path,
                ", ".join(available),
            )
        )
    if not hasattr(vector, "ndim") or vector.ndim != 1:
        raise ValueError("Layer {} vector must be 1D, got shape {}.".format(args.layer, getattr(vector, "shape", None)))
    return vector.float(), vector_path


def _get_nested_attr(root, dotted_path: str):
    value = root
    for name in dotted_path.split("."):
        if not hasattr(value, name):
            return None
        value = getattr(value, name)
    return value


def _model_layers(model):
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "backbone.layers"):
        layers = _get_nested_attr(model, path)
        if layers is not None:
            return layers, path
    raise ValueError(
        "Could not find transformer layers on model. Tried model.layers, transformer.h, gpt_neox.layers, backbone.layers."
    )


def _steering_strength_mode(args) -> str:
    if getattr(args, "steering_ratio", None) is not None:
        return "hidden_norm_ratio"
    return "fixed_lambda"


def _record_steered_hidden_norms(state: Dict[str, Any], hidden_norms) -> None:
    values = state.get("_steered_hidden_norms")
    if values is None:
        return
    for value in hidden_norms.detach().float().cpu().tolist():
        values.append(float(value))
    state["steered_positions"] = int(state.get("steered_positions", 0)) + int(hidden_norms.numel())


def _apply_steering_to_output(output, vector, state: Dict[str, Any]):
    import torch

    hidden = output[0] if isinstance(output, tuple) else output
    if not hasattr(hidden, "ndim") or hidden.ndim != 3:
        return output
    hidden_last = hidden[:, -1, :]
    hidden_norms = torch.linalg.vector_norm(hidden_last.float(), dim=-1)
    _record_steered_hidden_norms(state, hidden_norms)

    vector_on_device = vector.to(device=hidden.device, dtype=hidden.dtype)
    if state["steering_strength_mode"] == "hidden_norm_ratio":
        vector_norm = max(float(state["vector_norm"]), 1.0e-12)
        strengths = (
            float(state["steering_sign"])
            * float(state["configured_steering_ratio"])
            * hidden_norms
            / vector_norm
        )
        steer = vector_on_device.unsqueeze(0) * strengths.to(dtype=hidden.dtype).unsqueeze(-1)
    else:
        steer = vector_on_device.unsqueeze(0) * float(state["effective_lambda"])

    steered = hidden.clone()
    steered[:, -1, :] = steered[:, -1, :] + steer
    if isinstance(output, tuple):
        return (steered,) + output[1:]
    return steered


class _CompositeHookHandle(object):
    def __init__(self, handles):
        self.handles = [handle for handle in handles if handle is not None]

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def _effective_steering_strength(args) -> float:
    if getattr(args, "steering_lambda", None) is None:
        return None
    return float(args.steering_lambda)


def _steering_operation(args) -> str:
    if _steering_strength_mode(args) == "hidden_norm_ratio":
        return "hidden + steering_ratio * ||hidden|| / ||vector|| * vector(layer)"
    return "hidden + lambda * vector(layer)"


def _reset_steering_state_for_generate(state: Dict[str, Any]) -> None:
    state["seen_prefill"] = False
    state["monitor_seen_prefill"] = False
    state["current_generated_tokens_seen"] = 0
    state["current_think_end_seen"] = False
    state["current_think_end_seen_at_generated_token"] = None
    state["recent_generated_token_ids"] = []
    state["recent_generated_token_ids_by_row"] = {}
    state["generate_calls"] = int(state.get("generate_calls", 0)) + 1


def _advance_generated_token_counters(state: Dict[str, Any], generated_tokens: int) -> None:
    generated_tokens = int(generated_tokens)
    state["current_generated_tokens_seen"] += generated_tokens
    state["generated_tokens_seen"] += generated_tokens
    state["total_generated_tokens_seen"] += generated_tokens


def _extract_forward_input_ids(args_tuple, kwargs):
    if kwargs and kwargs.get("input_ids") is not None:
        return kwargs.get("input_ids")
    if args_tuple:
        return args_tuple[0]
    return None


def _rows_from_input_ids(input_ids) -> List[List[int]]:
    if input_ids is None or not hasattr(input_ids, "detach"):
        return []
    values = input_ids.detach().cpu().tolist()
    if not values:
        return []
    if isinstance(values[0], int):
        return [[int(token) for token in values]]
    return [[int(token) for token in row] for row in values]


def _think_end_token_ids(tokenizer) -> List[int]:
    if tokenizer is None:
        return []
    encoded = tokenizer("</think>", add_special_tokens=False)
    return _token_id_values(encoded)


def _suffix_matches(sequence: List[int], suffix: List[int]) -> bool:
    if not suffix or len(sequence) < len(suffix):
        return False
    return sequence[-len(suffix) :] == suffix


def _register_think_end_monitor(model, tokenizer, state: Dict[str, Any]):
    if not bool(state.get("stop_at_think_end")):
        return None
    marker_ids = _think_end_token_ids(tokenizer)
    if not marker_ids:
        raise ValueError("Could not tokenize </think>; cannot use --stop-at-think-end.")
    state["think_end_token_ids"] = marker_ids
    max_tail = max(1, len(marker_ids))

    def pre_hook(_module, args_tuple, kwargs):
        rows = _rows_from_input_ids(_extract_forward_input_ids(args_tuple, kwargs))
        if not rows:
            return None

        # The first model forward for generate() is the prompt prefill. Later
        # cached forwards carry generated token ids, usually one token per row.
        if not state["monitor_seen_prefill"]:
            state["monitor_seen_prefill"] = True
            state["monitor_prefill_calls_seen"] = int(state.get("monitor_prefill_calls_seen", 0)) + 1
            return None

        recent_by_row = dict(state.get("recent_generated_token_ids_by_row", {}))
        for row_index, row in enumerate(rows):
            row_key = str(row_index)
            recent = list(recent_by_row.get(row_key, []))
            recent.extend(row)
            recent = recent[-max_tail:]
            recent_by_row[row_key] = recent
            state["think_end_detection_checks"] = int(state.get("think_end_detection_checks", 0)) + 1
            if _suffix_matches(recent, marker_ids):
                state["recent_generated_token_ids_by_row"] = recent_by_row
                state["recent_generated_token_ids"] = recent_by_row.get("0", [])
                if not state.get("current_think_end_seen"):
                    state["think_end_detections"] = int(state.get("think_end_detections", 0)) + 1
                    state["current_think_end_seen_at_generated_token"] = int(
                        state.get("current_generated_tokens_seen", 0)
                    )
                state["current_think_end_seen"] = True
                return None
        state["recent_generated_token_ids_by_row"] = recent_by_row
        state["recent_generated_token_ids"] = recent_by_row.get("0", [])
        return None

    try:
        return model.register_forward_pre_hook(pre_hook, with_kwargs=True)
    except TypeError:
        raise RuntimeError(
            "--stop-at-think-end requires a PyTorch version that supports "
            "register_forward_pre_hook(..., with_kwargs=True)."
        )


def _should_steer_current_forward(state: Dict[str, Any], args) -> bool:
    if bool(getattr(args, "stop_at_think_end", False)) and bool(state.get("current_think_end_seen")):
        return False
    return state["current_generated_tokens_seen"] >= int(args.start_token)


def _register_steering_hook(model, vector, args, tokenizer=None):
    import torch

    layers, layer_path = _model_layers(model)
    if args.layer < 0 or args.layer >= len(layers):
        raise ValueError(
            "Invalid layer {} for {} with {} layers.".format(
                args.layer,
                layer_path,
                len(layers),
            )
        )

    vector_norm = float(torch.linalg.vector_norm(vector.float()))
    if vector_norm <= 0.0:
        raise ValueError("Layer {} steering vector has zero norm.".format(args.layer))

    state = {
        "seen_prefill": False,
        "monitor_seen_prefill": False,
        "current_generated_tokens_seen": 0,
        "generated_tokens_seen": 0,
        "total_generated_tokens_seen": 0,
        "generate_calls": 0,
        "prefill_calls_seen": 0,
        "monitor_prefill_calls_seen": 0,
        "steered_calls": 0,
        "steered_positions": 0,
        "steering_strength_mode": _steering_strength_mode(args),
        "configured_lambda": (
            float(args.steering_lambda)
            if getattr(args, "steering_lambda", None) is not None
            else None
        ),
        "configured_steering_ratio": (
            float(args.steering_ratio)
            if getattr(args, "steering_ratio", None) is not None
            else None
        ),
        "effective_lambda": _effective_steering_strength(args),
        "steering_sign": 1.0,
        "vector_norm": vector_norm,
        "vector_operation": _steering_operation(args),
        "stop_at_think_end": bool(getattr(args, "stop_at_think_end", False)),
        "think_end_token_ids": [],
        "current_think_end_seen": False,
        "current_think_end_seen_at_generated_token": None,
        "think_end_detections": 0,
        "think_end_detection_checks": 0,
        "recent_generated_token_ids": [],
        "recent_generated_token_ids_by_row": {},
        "_steered_hidden_norms": array("d"),
    }

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if not hasattr(hidden, "ndim") or hidden.ndim != 3:
            return output

        # The first generate() forward pass processes the full prompt prefill
        # and its final-position logits sample the first generated token. Later
        # cached passes process generated tokens and sample the following token.
        if not state["seen_prefill"]:
            state["seen_prefill"] = True
            state["prefill_calls_seen"] = int(state.get("prefill_calls_seen", 0)) + 1
            should_steer = _should_steer_current_forward(state, args)
            _advance_generated_token_counters(state, 1)
            if should_steer:
                state["steered_calls"] += 1
                return _apply_steering_to_output(output, vector, state)
            return output

        generated_tokens = int(hidden.shape[1])
        should_steer = _should_steer_current_forward(state, args)
        _advance_generated_token_counters(state, generated_tokens)
        if not should_steer:
            return output

        state["steered_calls"] += 1
        return _apply_steering_to_output(output, vector, state)

    think_end_handle = _register_think_end_monitor(model, tokenizer, state)
    layer_handle = layers[args.layer].register_forward_hook(hook)
    handle = _CompositeHookHandle([think_end_handle, layer_handle])
    return handle, layer_path, state


def _value_at_percentile(sorted_values: List[float], percentile: float) -> float:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (float(percentile) / 100.0) * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return float(sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction)


def _summarize_values(values: Iterable[float]) -> Dict[str, Any]:
    items = [float(value) for value in values]
    if not items:
        return {"count": 0}
    ordered = sorted(items)
    count = len(items)
    total = sum(items)
    return {
        "count": count,
        "min": float(ordered[0]),
        "p05": _value_at_percentile(ordered, 5),
        "p25": _value_at_percentile(ordered, 25),
        "median": _value_at_percentile(ordered, 50),
        "p75": _value_at_percentile(ordered, 75),
        "p95": _value_at_percentile(ordered, 95),
        "max": float(ordered[-1]),
        "mean": float(total / count),
    }


def _constant_summary(value: float, count: int) -> Dict[str, Any]:
    if count <= 0:
        return {"count": 0}
    value = float(value)
    return {
        "count": int(count),
        "min": value,
        "p05": value,
        "p25": value,
        "median": value,
        "p75": value,
        "p95": value,
        "max": value,
        "mean": value,
    }


def _steering_scale_summary(state: Dict[str, Any]) -> Dict[str, Any]:
    hidden_norms = [float(value) for value in state.get("_steered_hidden_norms", [])]
    count = len(hidden_norms)
    vector_norm = float(state.get("vector_norm") or 0.0)
    mode = state.get("steering_strength_mode")
    summary = {
        "reference": "pre-injection final-position hidden state at the steered layer",
        "strength_mode": mode,
        "vector_norm": vector_norm,
        "hidden_norm": _summarize_values(hidden_norms),
    }
    if count <= 0:
        summary.update(
            {
                "effective_lambda": {"count": 0},
                "update_norm": {"count": 0},
                "relative_strength": {"count": 0},
            }
        )
        return summary

    if mode == "hidden_norm_ratio":
        ratio = float(state.get("configured_steering_ratio") or 0.0)
        sign = float(state.get("steering_sign") or 1.0)
        lambda_scale = sign * ratio / max(vector_norm, 1.0e-12)
        summary["configured_steering_ratio"] = ratio
        summary["effective_lambda"] = _summarize_values(value * lambda_scale for value in hidden_norms)
        summary["update_norm"] = _summarize_values(abs(ratio) * value for value in hidden_norms)
        summary["relative_strength"] = _constant_summary(abs(ratio), count)
        return summary

    effective_lambda = float(state.get("effective_lambda") or 0.0)
    update_norm = abs(effective_lambda) * vector_norm
    relative_strengths = [
        update_norm / value
        for value in hidden_norms
        if value > 0.0
    ]
    summary["configured_lambda"] = state.get("configured_lambda")
    summary["effective_lambda"] = _constant_summary(effective_lambda, count)
    summary["update_norm"] = _constant_summary(update_norm, count)
    summary["relative_strength"] = _summarize_values(relative_strengths)
    return summary


def _steering_runtime_report(state: Dict[str, Any]) -> Dict[str, Any]:
    if not state:
        return {}
    report = {
        key: value
        for key, value in state.items()
        if not str(key).startswith("_")
    }
    report["steering_scale"] = _steering_scale_summary(state)
    return report


def _steering_config(model_config: Dict[str, Any], args, vector_path: Path = None, layer_path: str = None) -> Dict[str, Any]:
    if args.method not in STEERING_METHODS:
        return {"enabled": False}
    if _steering_strength_mode(args) == "hidden_norm_ratio":
        application = (
            "apply {} to the final-position hidden state at the selected layer whenever at least start_token generated tokens already exist; "
            "the effective lambda is recomputed on each steered forward from the current pre-injection hidden-state norm; "
            "start_token=0 steers the prefill logits for the first generated token; "
            "when stop_at_think_end is true, disable steering after the generated </think> marker is observed"
        ).format(_steering_operation(args))
    else:
        application = (
            "apply {} to the final-position hidden state at the selected layer whenever at least start_token generated tokens already exist; "
            "start_token=0 steers the prefill logits for the first generated token; "
            "when stop_at_think_end is true, disable steering after the generated </think> marker is observed"
        ).format(_steering_operation(args))
    return {
        "enabled": True,
        "method": args.method,
        "layer": args.layer,
        "strength_mode": _steering_strength_mode(args),
        "lambda": args.steering_lambda,
        "steering_ratio": getattr(args, "steering_ratio", None),
        "effective_lambda": _effective_steering_strength(args),
        "vector_operation": _steering_operation(args),
        "start_token": args.start_token,
        "stop_at_think_end": bool(getattr(args, "stop_at_think_end", False)),
        "think_end_marker": "</think>" if bool(getattr(args, "stop_at_think_end", False)) else None,
        "vector_path": portable_path(
            vector_path
            or (
                Path(args.vector_path)
                if args.vector_path
                else _default_vector_path(model_config, args.method)
            )
        ),
        "hook_layer_path": layer_path,
        "application": application,
    }


def _normalize_repetition_segment(segment: str) -> str:
    value = re.sub(r"\s+", " ", str(segment)).strip()
    value = value.strip("`*_~\"' ")
    return value.lower()


def _has_repeated_segments(segments: Iterable[str]) -> Tuple[bool, str]:
    current = None
    current_count = 0
    for segment in segments:
        normalized = _normalize_repetition_segment(segment)
        if len(normalized) < REPETITION_ABORT_MIN_SEGMENT_CHARS:
            continue
        if normalized == current:
            current_count += 1
        else:
            current = normalized
            current_count = 1
        if current_count >= REPETITION_ABORT_MIN_REPEATS:
            return True, normalized
    return False, ""


def _sentence_segments(text: str) -> List[str]:
    return [
        match.group(0)
        for match in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", text)
    ]


def _detect_repeated_token_cycle(token_ids: List[int]) -> Tuple[bool, str]:
    if not token_ids:
        return False, ""
    tail = list(token_ids[-256:])
    max_pattern = min(
        REPETITION_ABORT_MAX_TOKEN_PATTERN_TOKENS,
        len(tail) // REPETITION_ABORT_MIN_REPEATS,
    )
    for pattern_len in range(1, max_pattern + 1):
        required_repeats = max(
            REPETITION_ABORT_MIN_REPEATS,
            (REPETITION_ABORT_MIN_TOKEN_CYCLE_TOKENS + pattern_len - 1) // pattern_len,
        )
        if pattern_len * required_repeats > len(tail):
            continue
        pattern = tail[-pattern_len:]
        matched = True
        for repeat_index in range(2, required_repeats + 1):
            start = len(tail) - repeat_index * pattern_len
            if tail[start : start + pattern_len] != pattern:
                matched = False
                break
        if matched:
            return True, "token_pattern_len={}".format(pattern_len)
    return False, ""


def _detect_token_collapse(token_ids: List[int]) -> Tuple[bool, str]:
    if not token_ids:
        return False, ""
    tail = list(token_ids[-REPETITION_ABORT_TAIL_TOKENS:])
    if len(tail) < REPETITION_ABORT_TOKEN_COLLAPSE_MIN_TOKENS:
        return False, ""

    counts = {}
    for token_id in tail:
        counts[int(token_id)] = counts.get(int(token_id), 0) + 1

    top_token, top_count = max(counts.items(), key=lambda item: item[1])
    top_ratio = float(top_count) / float(len(tail))
    unique_ratio = float(len(counts)) / float(len(tail))
    if (
        top_ratio >= REPETITION_ABORT_TOKEN_COLLAPSE_TOP_RATIO
        and unique_ratio <= REPETITION_ABORT_TOKEN_COLLAPSE_UNIQUE_RATIO
    ):
        return True, "top_token={} top_ratio={:.2f} unique_ratio={:.2f}".format(
            top_token,
            top_ratio,
            unique_ratio,
        )
    return False, ""


def _detect_artifact_token_name_stream(text: str) -> Tuple[bool, str]:
    tail = str(text)[-REPETITION_ABORT_ARTIFACT_TAIL_CHARS:]
    if not tail:
        return False, ""

    matches = list(ARTIFACT_TOKEN_NAME_RE.finditer(tail))
    if len(matches) < REPETITION_ABORT_ARTIFACT_MIN_HITS:
        return False, ""

    nonspace_len = len(re.sub(r"\s+", "", tail))
    if nonspace_len <= 0:
        return False, ""

    artifact_chars = sum(len(match.group(0)) for match in matches)
    artifact_ratio = float(artifact_chars) / float(nonspace_len)
    if artifact_ratio >= REPETITION_ABORT_ARTIFACT_MIN_CHAR_RATIO:
        return True, "artifact_word_hits={} artifact_ratio={:.2f}".format(
            len(matches),
            artifact_ratio,
        )
    return False, ""


def _detect_repeated_output(text: str, token_ids: List[int] = None) -> Tuple[bool, str, str]:
    token_repeated, token_sample = _detect_repeated_token_cycle(token_ids or [])
    if token_repeated:
        return True, "repeated_token_cycle", token_sample

    collapse_detected, collapse_sample = _detect_token_collapse(token_ids or [])
    if collapse_detected:
        return True, "token_collapse", collapse_sample

    artifact_detected, artifact_sample = _detect_artifact_token_name_stream(str(text))
    if artifact_detected:
        return True, "artifact_token_name_stream", artifact_sample

    line_repeated, line_sample = _has_repeated_segments(str(text).splitlines())
    if line_repeated:
        return True, "repeated_line", line_sample

    sentence_repeated, sentence_sample = _has_repeated_segments(_sentence_segments(str(text)))
    if sentence_repeated:
        return True, "repeated_sentence", sentence_sample

    return False, "", ""


def _first_token_id(value) -> int:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        return _first_token_id(value[0])
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _token_id_values(value) -> List[int]:
    if value is None:
        return []
    if hasattr(value, "get"):
        try:
            input_ids = value.get("input_ids")
        except Exception:
            input_ids = None
        if input_ids is not None:
            return _token_id_values(input_ids)
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    elif not isinstance(value, (str, bytes)) and hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            pass
    if isinstance(value, (list, tuple, set)):
        token_ids = []
        for item in value:
            token_ids.extend(_token_id_values(item))
        return token_ids
    token_id = _first_token_id(value)
    return [] if token_id is None else [token_id]


def _append_unique_token_id(token_ids: List[int], token_id: int) -> None:
    if token_id is None:
        return
    token_id = int(token_id)
    if token_id not in token_ids:
        token_ids.append(token_id)


def _single_token_id_for_marker(tokenizer, marker: str) -> int:
    unk_id = _first_token_id(getattr(tokenizer, "unk_token_id", None))
    token_id = None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        token_id = _first_token_id(convert(marker))
        if token_id is not None and (unk_id is None or token_id != unk_id):
            return token_id

    ids = _token_id_values(tokenizer(marker, add_special_tokens=False))
    if len(ids) == 1:
        token_id = _first_token_id(ids[0])
        if token_id is not None and (unk_id is None or token_id != unk_id):
            return token_id
    return None


def _generation_eos_token_ids(tokenizer, configured_eos_token_id) -> List[int]:
    token_ids = []
    for token_id in _token_id_values(configured_eos_token_id):
        _append_unique_token_id(token_ids, token_id)
    for token_id in _token_id_values(getattr(tokenizer, "eos_token_id", None)):
        _append_unique_token_id(token_ids, token_id)
    for marker in CHAT_END_MARKERS:
        _append_unique_token_id(token_ids, _single_token_id_for_marker(tokenizer, marker))
    return token_ids


def _set_generation_eos_token_ids(kwargs: Dict[str, Any], token_ids: List[int]) -> None:
    if not token_ids:
        return
    kwargs["eos_token_id"] = token_ids[0] if len(token_ids) == 1 else token_ids


def _repetition_metadata(reason: str, sample: str, generated_token_count: int) -> Dict[str, Any]:
    return {
        "reason": reason,
        "sample": sample,
        "generated_token_count_at_detection": int(generated_token_count),
    }


class _RepeatedOutputAbortLogitsProcessor(object):
    def __init__(
        self,
        tokenizer,
        prompt_length: int,
        eos_token_id: int,
        min_generated_tokens: int = REPETITION_ABORT_MIN_GENERATED_TOKENS,
        check_every: int = REPETITION_ABORT_CHECK_EVERY_TOKENS,
        tail_tokens: int = REPETITION_ABORT_TAIL_TOKENS,
    ):
        self.tokenizer = tokenizer
        self.prompt_length = int(prompt_length)
        self.eos_token_id = int(eos_token_id)
        self.min_generated_tokens = int(min_generated_tokens)
        self.check_every = max(1, int(check_every))
        self.tail_tokens = max(1, int(tail_tokens))
        self.aborted = set()
        self._next_checks = {}
        self._metadata = {}

    def __call__(self, input_ids, scores):
        batch_size = int(input_ids.shape[0])
        for batch_index in range(batch_size):
            if batch_index in self.aborted:
                self._force_eos(scores, batch_index)
                continue

            generated = input_ids[batch_index, self.prompt_length :]
            generated_count = int(generated.shape[-1])
            if generated_count <= self.min_generated_tokens:
                continue

            next_check = self._next_checks.get(batch_index, self.min_generated_tokens + 1)
            if generated_count < next_check:
                continue
            while next_check <= generated_count:
                next_check += self.check_every
            self._next_checks[batch_index] = next_check

            tail_token_ids = generated[-self.tail_tokens :].detach().cpu().tolist()
            tail_text = repair_tokenizer_artifacts(
                self.tokenizer.decode(tail_token_ids, skip_special_tokens=False)
            )
            detected, reason, sample = _detect_repeated_output(tail_text, tail_token_ids)
            if not detected:
                continue

            self.aborted.add(batch_index)
            self._metadata[batch_index] = _repetition_metadata(
                reason,
                sample,
                generated_count,
            )
            self._force_eos(scores, batch_index)
        return scores

    def _force_eos(self, scores, batch_index: int) -> None:
        scores[batch_index, :] = float("-inf")
        scores[batch_index, self.eos_token_id] = 0.0

    def abort_metadata(self, batch_index: int):
        return self._metadata.get(batch_index)


def _append_logits_processor(kwargs: Dict[str, Any], processor) -> None:
    existing = kwargs.get("logits_processor")
    if existing is None:
        try:
            from transformers import LogitsProcessorList

            kwargs["logits_processor"] = LogitsProcessorList([processor])
        except Exception:
            kwargs["logits_processor"] = [processor]
        return

    try:
        existing.append(processor)
        kwargs["logits_processor"] = existing
    except AttributeError:
        kwargs["logits_processor"] = list(existing) + [processor]


def _build_repetition_abort_processor(tokenizer, prompt_length: int, eos_token_id) -> _RepeatedOutputAbortLogitsProcessor:
    eos_id = _first_token_id(eos_token_id)
    if eos_id is None:
        eos_id = _first_token_id(getattr(tokenizer, "eos_token_id", None))
    if eos_id is None:
        return None
    return _RepeatedOutputAbortLogitsProcessor(
        tokenizer=tokenizer,
        prompt_length=prompt_length,
        eos_token_id=eos_id,
    )


def _generate_batch(
    batch_records: List[Dict[str, Any]],
    model,
    tokenizer,
    model_config: Dict[str, Any],
    task_config: Dict[str, Any],
    args,
    steering_state: Dict[str, Any] = None,
) -> List[Dict[str, Any]]:
    import torch

    eval_questions = [format_eval_question(record) for record in batch_records]
    prompts = [
        render_prompt(question, tokenizer, model_config, task_config)
        for question in eval_questions
    ]
    prompt_token_ids = [
        tokenizer(prompt, add_special_tokens=False)["input_ids"]
        for prompt in prompts
    ]

    device = getattr(model, "device", None) or next(model.parameters()).device
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    max_input_len = inputs["input_ids"].shape[1]

    kwargs = _generation_kwargs(model_config, max_new_tokens=args.max_new_tokens)
    kwargs.update(
        {
            "return_dict_in_generate": True,
            "output_scores": False,
            "pad_token_id": tokenizer.pad_token_id,
            "use_cache": True,
        }
    )
    _set_generation_eos_token_ids(
        kwargs,
        _generation_eos_token_ids(tokenizer, kwargs.get("eos_token_id")),
    )
    repetition_abort_processor = _build_repetition_abort_processor(
        tokenizer,
        max_input_len,
        kwargs.get("eos_token_id"),
    )
    if repetition_abort_processor is not None:
        kwargs.setdefault("eos_token_id", repetition_abort_processor.eos_token_id)
        _append_logits_processor(kwargs, repetition_abort_processor)

    if steering_state is not None:
        _reset_steering_state_for_generate(steering_state)

    with torch.no_grad():
        output = model.generate(**inputs, **kwargs)

    records = []
    for index, source_record in enumerate(batch_records):
        gen_tokens = output.sequences[index][max_input_len:].detach().cpu().tolist()
        while gen_tokens and gen_tokens[-1] == tokenizer.pad_token_id:
            gen_tokens.pop()
        repetition_abort = (
            repetition_abort_processor.abort_metadata(index)
            if repetition_abort_processor is not None
            else None
        )
        completion = None
        offsets = []
        if repetition_abort is None:
            completion = repair_tokenizer_artifacts(
                tokenizer.decode(gen_tokens, skip_special_tokens=False)
            )
            detected, reason, sample = _detect_repeated_output(completion, gen_tokens)
            if detected:
                repetition_abort = _repetition_metadata(
                    reason,
                    sample,
                    len(gen_tokens),
                )
                completion = None
            else:
                offsets = token_char_offsets(
                    tokenizer,
                    gen_tokens,
                    completion,
                )
        records.append(
            {
                "example_id": source_record["id"],
                "dataset": source_record["dataset"],
                "method": args.method,
                "model_name": model_config["short_name"],
                "model_family": model_config.get("model_family"),
                "prompt_text": prompts[index],
                "question": source_record.get("question"),
                "choices": source_record.get("choices"),
                "answer": source_record.get("answer"),
                "completion_text": completion,
                "degenerate_repetition_detected": repetition_abort is not None,
                "generation_stop_reason": "repeated_output" if repetition_abort is not None else None,
                "repetition_abort_reason": repetition_abort.get("reason") if repetition_abort is not None else None,
                "repetition_abort_sample": repetition_abort.get("sample") if repetition_abort is not None else None,
                "repetition_abort_generated_token_count": (
                    repetition_abort.get("generated_token_count_at_detection")
                    if repetition_abort is not None
                    else None
                ),
                "prompt_token_count": len(prompt_token_ids[index]),
                "generated_token_count": len(gen_tokens),
                "generated_token_ids": gen_tokens,
                "generated_token_char_offsets": offsets,
            }
        )

    del output
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return records


def _iter_batches(records: List[Dict[str, Any]], batch_size: int) -> Iterable[List[Dict[str, Any]]]:
    for start in range(0, len(records), batch_size):
        yield records[start : start + batch_size]


def main() -> None:
    args = parse_args()
    args.method = str(args.method).lower()
    _validate_args(args)
    _set_seed(args.seed)

    model_config = load_model_config(args.model_config)
    task_config = load_task_config(dataset_task_config_path(args.dataset))
    run_name = _run_name(args)
    output_base = (
        Path(args.output_dir)
        / run_name
        / model_config["short_name"]
        / args.method
        / args.dataset
    )
    generations_path, scores_path, metrics_path = _prepare_output_paths(
        output_base,
        overwrite=args.overwrite,
        resume=args.resume,
    )

    eval_dataset_path = _eval_dataset_path(
        Path(args.eval_dir),
        args.dataset,
    )
    records = _load_eval_records(
        Path(args.eval_dir),
        args.dataset,
        args.max_examples,
    )
    completed_ids = _existing_ids(generations_path) if args.resume else set()
    remaining = [record for record in records if record.get("id") not in completed_ids]
    is_livecodebench = args.dataset == "livecodebench_v6"
    if is_livecodebench:
        ensure_livecodebench_available()
        load_livecodebench_samples(records, Path(args.lcb_raw_dir))

    print("RIFT eval")
    print("model={}".format(model_config["short_name"]))
    print("dataset={} total={} remaining={}".format(args.dataset, len(records), len(remaining)))
    print("eval_dataset_file={}".format(eval_dataset_path))
    print("method={}".format(args.method))
    if args.method in STEERING_METHODS:
        print("{}_layer={}".format(args.method, args.layer))
        print("{}_strength_mode={}".format(args.method, _steering_strength_mode(args)))
        if _steering_strength_mode(args) == "hidden_norm_ratio":
            print("{}_steering_ratio={}".format(args.method, args.steering_ratio))
        else:
            print("{}_lambda={}".format(args.method, args.steering_lambda))
            print("{}_effective_lambda={}".format(args.method, _effective_steering_strength(args)))
        print("{}_vector_operation={}".format(args.method, _steering_operation(args)))
        print("{}_start_token={}".format(args.method, args.start_token))
        print("{}_stop_at_think_end={}".format(args.method, bool(getattr(args, "stop_at_think_end", False))))
    print("output={}".format(output_base))
    if is_livecodebench:
        print("lcb_raw_dir={}".format(args.lcb_raw_dir))
        print("lcb_num_process_evaluate={}".format(args.lcb_num_process_evaluate))
        print("lcb_timeout={}".format(args.lcb_timeout))

    score_rows = [] if is_livecodebench else (_existing_scores(scores_path) if args.resume else [])
    vector_path = None
    layer_path = None
    hook_state = None
    if remaining:
        tokenizer = load_tokenizer(model_config)
        model = load_model(model_config, device_map=args.device_map)
        hook_handle = None
        if args.method in STEERING_METHODS:
            vector, vector_path = _load_steering_vector(model_config, args)
            expected_hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
            if expected_hidden_size is not None and int(vector.numel()) != int(expected_hidden_size):
                raise ValueError(
                    "Vector dim {} does not match model hidden_size {}.".format(
                        int(vector.numel()),
                        int(expected_hidden_size),
                    )
                )
            hook_handle, layer_path, hook_state = _register_steering_hook(model, vector, args, tokenizer=tokenizer)
            print("{} steering hook registered at {}[{}] using {}".format(
                args.method.upper(),
                layer_path,
                args.layer,
                vector_path,
            ))
            print("{} steering starts after {} generated tokens".format(args.method.upper(), args.start_token))
            if bool(getattr(args, "stop_at_think_end", False)):
                print("{} steering stops after generated </think>".format(args.method.upper()))

        try:
            from tqdm.auto import tqdm
        except ImportError:
            def tqdm(value, **kwargs):
                return value

        try:
            desc = "Generating" if is_livecodebench else "Evaluating"
            for batch in tqdm(list(_iter_batches(remaining, args.batch_size)), desc=desc):
                generation_rows = _generate_batch(
                    batch,
                    model,
                    tokenizer,
                    model_config,
                    task_config,
                    args,
                    steering_state=hook_state,
                )
                for source_record, generation in zip(batch, generation_rows):
                    append_jsonl(str(generations_path), generation)
                    if not is_livecodebench:
                        score = score_record(source_record, generation["completion_text"])
                        score_row = {
                            "example_id": source_record["id"],
                            "dataset": source_record["dataset"],
                            "method": args.method,
                            "model_name": model_config["short_name"],
                            "generated_token_count": generation["generated_token_count"],
                            "prompt_token_count": generation["prompt_token_count"],
                            "generation_stop_reason": generation.get("generation_stop_reason"),
                            "degenerate_repetition_detected": bool(
                                generation.get("degenerate_repetition_detected")
                            ),
                        }
                        score_row.update(score)
                        append_jsonl(str(scores_path), score_row)
                        score_rows.append(score_row)
        finally:
            if hook_handle is not None:
                hook_handle.remove()

    if is_livecodebench:
        print("Evaluating LiveCodeBench generations with official evaluator")
        generation_rows = list(read_jsonl(str(generations_path))) if generations_path.exists() else []
        score_rows = score_livecodebench_generations(
            records,
            generation_rows,
            Path(args.lcb_raw_dir),
            num_process_evaluate=args.lcb_num_process_evaluate,
            timeout=args.lcb_timeout,
        )
        write_jsonl(str(scores_path), score_rows)

    generation_config = _generation_kwargs(
        model_config,
        max_new_tokens=args.max_new_tokens,
    )
    metrics = summarize_scores(
        score_rows,
        max_generated_tokens=generation_config.get("max_new_tokens"),
    )
    metrics_payload = {
        "run_name": run_name,
        "model_name": model_config["short_name"],
        "dataset": args.dataset,
        "method": args.method,
        "generation_config": generation_config,
        "num_requested_examples": len(records),
        "num_resumed_examples": len(completed_ids),
        "eval_dataset_file": portable_path(eval_dataset_path),
        "generations_path": portable_path(generations_path),
        "scores_path": portable_path(scores_path),
        "repetition_abort": {
            "enabled": True,
            "min_generated_tokens": REPETITION_ABORT_MIN_GENERATED_TOKENS,
            "check_every_tokens": REPETITION_ABORT_CHECK_EVERY_TOKENS,
            "tail_tokens": REPETITION_ABORT_TAIL_TOKENS,
            "min_repeats": REPETITION_ABORT_MIN_REPEATS,
            "token_collapse_top_ratio": REPETITION_ABORT_TOKEN_COLLAPSE_TOP_RATIO,
            "token_collapse_unique_ratio": REPETITION_ABORT_TOKEN_COLLAPSE_UNIQUE_RATIO,
            "artifact_min_hits": REPETITION_ABORT_ARTIFACT_MIN_HITS,
            "artifact_min_char_ratio": REPETITION_ABORT_ARTIFACT_MIN_CHAR_RATIO,
            "num_aborted": sum(
                1
                for row in score_rows
                if row.get("generation_stop_reason") == "repeated_output"
            ),
        },
        "steering": _steering_config(model_config, args, vector_path=vector_path, layer_path=layer_path),
        "steering_runtime": _steering_runtime_report(hook_state),
    }
    if is_livecodebench:
        metrics_payload["lcb_eval_config"] = {
            "raw_dir": portable_path(Path(args.lcb_raw_dir)),
            "num_process_evaluate": args.lcb_num_process_evaluate,
            "timeout": args.lcb_timeout,
            "evaluator": "lcb_runner.evaluation.compute_code_generation_metrics.codegen_metrics",
        }
    metrics.update(metrics_payload)
    write_json(str(metrics_path), metrics)

    print("pass_at_1_accuracy={}".format(metrics.get("pass_at_1_accuracy")))
    print("median_generated_tokens={}".format(metrics.get("median_generated_tokens")))
    print("num_token_counted_examples={}".format(metrics.get("num_token_counted_examples")))
    print("metrics={}".format(metrics_path))


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit("ERROR: {}".format(exc))
