import json
from pathlib import Path
from typing import Dict, Iterable, List

from .config import portable_path
from .spans import build_windows


CACHE_KEYS = ("E", "R", "C")


def _positions_to_absolute(prompt_len: int, positions: List[int], source: str) -> List[int]:
    if source == "prompt":
        return positions
    return [prompt_len + pos for pos in positions]


def collect_layer_cache(manifest_records: Iterable[Dict], hidden_by_record: Dict, run_config: Dict) -> Dict[int, Dict]:
    cache = {}
    for record in manifest_records:
        append_record_cache(cache, record, hidden_by_record[record["id"]], run_config)
    return cache


def _ensure_layer_cache(cache: Dict[int, Dict], layer: int) -> Dict:
    if layer not in cache:
        cache[layer] = {"ids": []}
        for key in CACHE_KEYS:
            cache[layer][key] = []
    return cache[layer]


def append_record_cache(cache: Dict[int, Dict], record: Dict, hidden_by_layer: Dict, run_config: Dict) -> bool:
    windows = build_windows(record, run_config)
    if windows is None:
        return False
    prompt_len = len(record.get("prompt_token_ids", []))
    for layer, hidden in hidden_by_layer.items():
        layer = int(layer)
        layer_cache = _ensure_layer_cache(cache, layer)
        layer_cache["ids"].append(record["id"])
        layer_cache["E"].append(hidden[_positions_to_absolute(prompt_len, windows["E"], "trace")])
        layer_cache["R"].append(hidden[_positions_to_absolute(prompt_len, windows["R"], "trace")])
        c_positions = windows["C_prompt"] + _positions_to_absolute(prompt_len, windows["C_trace"], "trace")
        layer_cache["C"].append(hidden[c_positions])
    return True


def save_npz_cache(cache: Dict[int, Dict], output_dir: str, dtype: str = "float16") -> Dict:
    import numpy as np

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"format": "npz", "dtype": dtype, "layers": {}, "num_records": 0}
    for layer, data in cache.items():
        path = out / "layer_{}.npz".format(layer)
        arrays = {"ids": np.array(data["ids"], dtype=object)}
        for key in CACHE_KEYS:
            values = np.empty(len(data[key]), dtype=object)
            values[:] = [item.float().numpy().astype(dtype) for item in data[key]]
            arrays[key] = values
        np.savez_compressed(str(path), **arrays)
        metadata["layers"][str(layer)] = {
            "path": portable_path(path),
            "num_records": len(data["ids"]),
        }
        metadata["num_records"] = max(metadata["num_records"], len(data["ids"]))
    with (out / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
    return metadata


def load_npz_layer(path: str) -> Dict:
    import numpy as np

    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}
