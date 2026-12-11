#!/usr/bin/env python3
import argparse
import math
import sys
from pathlib import Path


RIFT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RIFT_ROOT))

from src.rift.activation_cache import load_npz_layer
from src.rift.config import (
    ensure_model_in_run,
    load_model_config,
    load_run_config,
    load_task_config,
    output_dir,
    portable_path,
    selected_layers,
)
from src.rift.io import assert_can_write, read_json, write_json
from src.rift.vector_math import (
    combine_vectors,
    compute_content_basis,
    compute_state_direction,
    compute_trajectory_direction,
    remove_content_subspace,
    safe_normalize,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Stage 04: compute RIFT steering vectors from activation caches.")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--run-config", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _stack_trace_array(items, index):
    import torch

    return torch.tensor(items[index]).float()


def _aggregate(vectors, eps):
    import torch

    usable = [vector for vector in vectors if vector is not None]
    if not usable:
        return None
    return safe_normalize(torch.stack(usable, dim=0).mean(dim=0), eps=eps)


def _norm(vector):
    import torch

    return float(torch.linalg.vector_norm(vector.float())) if vector is not None else None


def _cosine(left, right):
    import torch

    if left is None or right is None:
        return None
    denom = torch.linalg.vector_norm(left.float()) * torch.linalg.vector_norm(right.float())
    if float(denom) == 0.0:
        return None
    return float(torch.dot(left.float(), right.float()) / denom)


def _filter_report_hint(report_path: Path) -> str:
    if not report_path.exists():
        return " Filter report was not found at {}.".format(report_path)
    report = read_json(str(report_path))
    return (
        " Filter report: processed={processed}, accepted={accepted}, rejections={rejections}.".format(
            processed=report.get("num_processed_records", report.get("num_records")),
            accepted=report.get("num_accepted"),
            rejections=report.get("rejection_counts", {}),
        )
    )


def _validate_activation_cache(activation_dir: Path, layers, report_path: Path):
    metadata_path = activation_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            "Missing activation metadata at {}. Run stage 02/03 first to create hidden-state caches.".format(
                metadata_path
            )
        )

    metadata = read_json(str(metadata_path))
    if int(metadata.get("num_records") or 0) <= 0 or not metadata.get("layers"):
        raise RuntimeError(
            "No activation records found in {}. Stage 02 accepted zero traces, so no layer_*.npz files were written. "
            "Check rejected_manifest.jsonl, then generate more raw traces or relax the gates before running stage 04.{}".format(
                activation_dir,
                _filter_report_hint(report_path),
            )
        )

    missing = []
    for layer in layers:
        path = activation_dir / "layer_{}.npz".format(layer)
        if not path.exists():
            missing.append(path)
    if missing:
        available = sorted(str(layer) for layer in metadata.get("layers", {}).keys())
        preview = ", ".join(str(path) for path in missing[:8])
        if len(missing) > 8:
            preview += ", ..."
        raise FileNotFoundError(
            "Activation cache is incomplete for the configured layers. Missing {} file(s): {}. "
            "Available cached layers in metadata: {}. Re-run stage 02/03 with --overwrite after changing the run config.".format(
                len(missing),
                preview,
                ", ".join(available) if available else "none",
            )
        )


def main():
    args = parse_args()
    model_config = load_model_config(args.model_config)
    task_config = load_task_config(args.task_config)
    run_config = load_run_config(args.run_config)
    ensure_model_in_run(model_config, run_config)
    layers = selected_layers(model_config, run_config)

    activation_dir = output_dir(model_config, task_config, "activations")
    frozen_dir = output_dir(model_config, task_config, "frozen")
    _validate_activation_cache(activation_dir, layers, frozen_dir / "filter_report.json")

    vector_dir = output_dir(model_config, task_config, "vectors")
    beta = float(run_config["vector"]["beta"])
    if not math.isfinite(beta):
        raise ValueError("run config vector.beta must be finite.")
    vector_dir.mkdir(parents=True, exist_ok=True)
    output_names = ["v_state.pt", "v_traj.pt", "v_rift.pt", "vector_report.json"]
    for name in output_names:
        assert_can_write(str(vector_dir / name), overwrite=args.overwrite)

    import torch

    eps = float(run_config["vector"].get("eps", 1.0e-8))
    rank = int(run_config["vector"]["content_rank"])
    state_by_layer = {}
    traj_by_layer = {}
    base_layer_reports = {}

    for layer in layers:
        cache = load_npz_layer(str(activation_dir / "layer_{}.npz".format(layer)))
        ids = list(cache["ids"])
        state_dirs = []
        traj_dirs = []
        for index in range(len(ids)):
            E = _stack_trace_array(cache["E"], index)
            R = _stack_trace_array(cache["R"], index)
            C = _stack_trace_array(cache["C"], index)
            state = compute_state_direction(E, R)
            basis = compute_content_basis(C, rank)
            clean = safe_normalize(remove_content_subspace(state, basis), eps=eps)
            traj = compute_trajectory_direction(E, R)
            traj = safe_normalize(traj, eps=eps) if traj is not None else None
            if clean is not None:
                state_dirs.append(clean)
            if traj is not None:
                traj_dirs.append(traj)
        v_state = _aggregate(state_dirs, eps=eps)
        v_traj = _aggregate(traj_dirs, eps=eps)
        state_by_layer[layer] = v_state.cpu() if v_state is not None else None
        traj_by_layer[layer] = v_traj.cpu() if v_traj is not None else None
        base_layer_reports[str(layer)] = {
            "num_records": len(ids),
            "num_state_dirs": len(state_dirs),
            "num_traj_dirs": len(traj_dirs),
            "v_state_norm": _norm(v_state),
            "v_traj_norm": _norm(v_traj),
            "cosine_v_state_v_traj": _cosine(v_state, v_traj),
        }

    torch.save({"vectors": state_by_layer, "kind": "state", "model_name": model_config["short_name"]}, str(vector_dir / "v_state.pt"))
    torch.save({"vectors": traj_by_layer, "kind": "trajectory", "model_name": model_config["short_name"]}, str(vector_dir / "v_traj.pt"))

    rift_by_layer = {}
    layer_reports = {}
    for layer in layers:
        v_rift = combine_vectors(
            state_by_layer[layer],
            traj_by_layer[layer],
            beta=beta,
            eps=eps,
        )
        rift_by_layer[layer] = v_rift.cpu() if v_rift is not None else None
        report = dict(base_layer_reports[str(layer)])
        report["v_rift_norm"] = _norm(v_rift)
        layer_reports[str(layer)] = report

    torch.save(
        {
            "vectors": rift_by_layer,
            "kind": "rift",
            "model_name": model_config["short_name"],
            "beta": beta,
        },
        str(vector_dir / "v_rift.pt"),
    )
    write_json(
        str(vector_dir / "vector_report.json"),
        {
            "layers": layer_reports,
            "beta": beta,
            "content_rank": rank,
            "vector_path": portable_path(vector_dir / "v_rift.pt"),
        },
    )
    print("Wrote beta={} RIFT vector to {}".format(beta, vector_dir / "v_rift.pt"))
    print("Wrote vectors to {}".format(vector_dir))


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit("ERROR: {}".format(exc))
