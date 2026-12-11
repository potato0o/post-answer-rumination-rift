from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml


RIFT_ROOT = Path(__file__).resolve().parents[2]


def portable_path(path: Path) -> str:
    """Return a report-safe path without embedding a user's absolute directory."""

    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(RIFT_ROOT))
    except ValueError:
        return str(Path("<external>") / resolved.name)


def resolve_path(path: str) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value
    cwd_path = value.resolve()
    if cwd_path.exists():
        return cwd_path
    return (RIFT_ROOT / value).resolve()


def load_yaml(path: str) -> Dict[str, Any]:
    yaml_path = resolve_path(path)
    with yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("Expected YAML mapping at {}".format(yaml_path))
    return data


def _require_keys(data: Dict[str, Any], keys: Iterable[str], path: str) -> None:
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError("{} is missing required keys: {}".format(path, ", ".join(missing)))


def load_model_config(path: str) -> Dict[str, Any]:
    data = load_yaml(path)
    _require_keys(
        data,
        ["model_id", "short_name", "generation", "system_prompt", "prompt_policy"],
        path,
    )
    _require_keys(data["generation"], ["do_sample", "temperature", "top_p", "max_new_tokens"], path)
    _require_keys(data["system_prompt"], ["enabled", "content"], path)
    _require_keys(data["prompt_policy"], ["instruction_location", "force_prefill"], path)
    data["_config_path"] = portable_path(resolve_path(path))
    return data


def load_task_config(path: str) -> Dict[str, Any]:
    data = load_yaml(path)
    _require_keys(data, ["task", "answer_format", "user_suffix", "parser"], path)
    if data.get("task") == "math":
        _require_keys(data, ["dataset", "gates"], path)
    data["_config_path"] = portable_path(resolve_path(path))
    return data


def load_run_config(path: str) -> Dict[str, Any]:
    data = load_yaml(path)
    _require_keys(
        data,
        ["run_name", "task", "target_accepted_traces", "seed", "models", "layers", "spans", "vector"],
        path,
    )
    data["_config_path"] = portable_path(resolve_path(path))
    return data


def model_load_path(model_config: Dict[str, Any]) -> str:
    local_path = model_config.get("local_path")
    if local_path and Path(local_path).exists():
        return local_path
    return model_config["model_id"]


def output_dir(model_config: Dict[str, Any], task_config: Dict[str, Any], kind: str) -> Path:
    return RIFT_ROOT / "data" / kind / model_config["short_name"] / task_config["task"]


def model_config_path_from_name(short_name: str) -> Path:
    return RIFT_ROOT / "configs" / "models" / "{}.yaml".format(short_name)


def ensure_model_in_run(model_config: Dict[str, Any], run_config: Dict[str, Any]) -> None:
    models = run_config.get("models") or []
    if model_config["short_name"] not in models:
        raise ValueError(
            "Model {} is not listed in run config models: {}".format(
                model_config["short_name"], ", ".join(models)
            )
        )


def selected_layers(model_config: Dict[str, Any], run_config: Dict[str, Any]) -> List[int]:
    max_layers = model_config.get("num_hidden_layers")
    layer_spec = run_config["layers"]
    if isinstance(layer_spec, str) and layer_spec.lower() == "all":
        if max_layers is None:
            raise ValueError("layers: all requires num_hidden_layers in {}".format(model_config["short_name"]))
        return list(range(int(max_layers)))

    layers = [int(layer) for layer in layer_spec]
    if max_layers is not None:
        bad = [layer for layer in layers if layer < 0 or layer >= int(max_layers)]
        if bad:
            raise ValueError("Invalid layers for {}: {}".format(model_config["short_name"], bad))
    return layers
