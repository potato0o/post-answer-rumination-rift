#!/usr/bin/env python3
"""Freeze benchmark inputs into canonical local JSONL files.

This script is intentionally separate from the main eval Slurm jobs. Run it
once whenever changing benchmark versions, then point generation/scoring scripts
at ``data/eval_sets``.
"""

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlencode
from urllib.request import Request, urlopen


RIFT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RIFT_ROOT))

from src.rift.generation import extract_dataset_answer
from src.rift.io import assert_can_write, read_jsonl, write_json, write_jsonl
from src.rift.normalization import normalize_answer
from src.rift.config import portable_path


DATASET_ORDER = ("gsm8k", "aime", "gpqa", "livecodebench")
OUTPUT_NAMES = {
    "gsm8k": "gsm8k_test.jsonl",
    "aime": "aime_2024_2025.jsonl",
    "gpqa": "gpqa_diamond.jsonl",
}
LETTERS = ["A", "B", "C", "D"]
LCB_REPO = "livecodebench/code_generation_lite"
LCB_BASE_FILES = [
    "test.jsonl",
    "test2.jsonl",
    "test3.jsonl",
    "test4.jsonl",
    "test5.jsonl",
    "test6.jsonl",
]


def _build_lcb_release_files() -> Dict[str, List[str]]:
    releases = {
        "release_v1": LCB_BASE_FILES[:1],
        "release_v2": LCB_BASE_FILES[:2],
        "release_v3": LCB_BASE_FILES[:3],
        "release_v4": LCB_BASE_FILES[:4],
        "release_v5": LCB_BASE_FILES[:5],
        "release_v6": LCB_BASE_FILES[:6],
        "release_latest": LCB_BASE_FILES[:6],
    }
    versions = ["v1", "v2", "v3", "v4", "v5", "v6"]
    for index, version in enumerate(versions):
        releases[version] = [LCB_BASE_FILES[index]]
    for start in range(len(versions)):
        for end in range(start + 1, len(versions)):
            releases["{}_{}".format(versions[start], versions[end])] = LCB_BASE_FILES[
                start : end + 1
            ]
    return releases


LCB_RELEASE_FILES = _build_lcb_release_files()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare frozen JSONL eval sets under data/eval_sets."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["aime"],
        choices=["all", *DATASET_ORDER],
        help="Datasets to prepare. Defaults to local AIME only.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(RIFT_ROOT / "data" / "eval_sets"),
        help="Directory for canonical JSONL outputs.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional per-dataset cap for smoke snapshots.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--aime-source",
        default=str(RIFT_ROOT / "data" / "aime" / "aime_2024_2025.jsonl"),
    )
    parser.add_argument("--gpqa-repo", default="Idavidrein/gpqa")
    parser.add_argument("--gpqa-split", default="train")
    parser.add_argument(
        "--lcb-release",
        default="v6",
        help="LiveCodeBench release version passed as version_tag.",
    )
    parser.add_argument("--lcb-start-date", default=None)
    parser.add_argument("--lcb-end-date", default=None)
    parser.add_argument(
        "--lcb-cache-dir",
        default=str(RIFT_ROOT / "data" / "eval_data_preparation" / "livecodebench_raw"),
        help="Directory for raw LiveCodeBench test*.jsonl downloads.",
    )
    parser.add_argument(
        "--lcb-download-method",
        default="auto",
        choices=["auto", "hub", "hf-cli", "direct"],
        help="How to fetch raw LiveCodeBench JSONL files.",
    )
    parser.add_argument(
        "--lcb-include-tests",
        action="store_true",
        help="Include raw public/private test-case fields in JSONL. This can be large.",
    )
    return parser.parse_args()


def _selected_datasets(names: Iterable[str]) -> List[str]:
    requested = list(names)
    if "all" in requested:
        return list(DATASET_ORDER)
    selected = []
    for name in requested:
        if name not in selected:
            selected.append(name)
    return selected


def _require_datasets_loader():
    try:
        from datasets import load_dataset
    except Exception as exc:  # pragma: no cover - depends on local env
        raise RuntimeError(
            "Preparing Hugging Face datasets requires the `datasets` package. "
            "Install it in the active environment before running this dataset."
        ) from exc
    return load_dataset


def _dataset_viewer_rows(
    dataset: str,
    config: str,
    split: str,
    max_records: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Read rows through the HF Dataset Viewer API using only stdlib."""

    rows = []
    offset = 0
    page_size = 100
    while True:
        length = page_size
        if max_records is not None:
            remaining = max(0, int(max_records) - len(rows))
            if remaining == 0:
                break
            length = min(length, remaining)

        query = urlencode(
            {
                "dataset": dataset,
                "config": config,
                "split": split,
                "offset": offset,
                "length": length,
            }
        )
        url = "https://datasets-server.huggingface.co/rows?{}".format(query)
        with urlopen(url, timeout=60) as response:  # nosec: fixed HF API URL
            payload = json.loads(response.read().decode("utf-8"))

        page = [item["row"] for item in payload.get("rows", [])]
        rows.extend(page)
        total = int(payload.get("num_rows_total") or len(rows))
        if not page or len(rows) >= total:
            break
        offset += len(page)
    return rows


def _load_gsm8k_rows(max_records: Optional[int]) -> Iterable[Any]:
    try:
        return _dataset_viewer_rows(
            "openai/gsm8k",
            "main",
            "test",
            max_records=max_records,
        )
    except Exception as viewer_exc:
        try:
            load_dataset = _require_datasets_loader()
            return load_dataset("openai/gsm8k", "main", split="test")
        except Exception as datasets_exc:
            raise RuntimeError(
                "Could not load GSM8K via HF Dataset Viewer or `datasets`. "
                "Viewer error: {}. datasets error: {}".format(
                    viewer_exc, datasets_exc
                )
            )


def _limit(records: List[Dict[str, Any]], max_records: Optional[int]) -> List[Dict[str, Any]]:
    if max_records is None:
        return records
    return records[: max(0, int(max_records))]


def _write_records(path: Path, records: List[Dict[str, Any]], overwrite: bool) -> None:
    assert_can_write(str(path), overwrite=overwrite)
    write_jsonl(str(path), records)
    print("Wrote {} records to {}".format(len(records), path))


def _row_to_dict(row: Any) -> Dict[str, Any]:
    if isinstance(row, dict):
        return dict(row)
    return {key: row[key] for key in row.keys()}


def _first_present(row: Dict[str, Any], names: Iterable[str], default: Any = None) -> Any:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return default


def _stable_shuffle(items: List[Dict[str, str]], seed: int, record_id: str) -> List[Dict[str, str]]:
    payload = "{}:{}".format(seed, record_id).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    shuffled = list(items)
    rng.shuffle(shuffled)
    return shuffled


def _json_or_raw(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def _download_with_hub(repo: str, filename: str, cache_dir: Path) -> Optional[Path]:
    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return None
    try:
        path = hf_hub_download(
            repo_id=repo,
            filename=filename,
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        return Path(path)
    except Exception as exc:
        print("huggingface_hub download failed for {}: {}".format(filename, exc))
        return None


def _download_with_hf_cli(repo: str, filename: str, cache_dir: Path) -> Optional[Path]:
    executable = shutil.which("hf")
    if not executable:
        return None
    cmd = [
        executable,
        "download",
        repo,
        filename,
        "--type",
        "dataset",
        "--local-dir",
        str(cache_dir),
    ]
    try:
        subprocess.run(cmd, check=True)
    except Exception as exc:
        print("hf CLI download failed for {}: {}".format(filename, exc))
        return None
    path = cache_dir / filename
    return path if path.exists() else None


def _download_direct(repo: str, filename: str, cache_dir: Path) -> Optional[Path]:
    url = "https://huggingface.co/datasets/{}/resolve/main/{}".format(repo, filename)
    path = cache_dir / filename
    part_path = cache_dir / "{}.part".format(filename)
    for attempt in range(1, 6):
        try:
            request = Request(url, headers={"User-Agent": "rift-eval-data-prep/1.0"})
            with urlopen(request, timeout=180) as response:  # nosec: fixed HF dataset URL
                with part_path.open("wb") as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
            part_path.replace(path)
            return path
        except Exception as exc:
            print(
                "Direct download failed for {} on attempt {}/5: {}".format(
                    filename, attempt, exc
                )
            )
            if part_path.exists():
                part_path.unlink()
            time.sleep(min(30, 2 ** attempt))
    return None


def _resolve_hf_jsonl_file(
    repo: str,
    filename: str,
    cache_dir: Path,
    method: str,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / filename
    if cached.exists() and cached.stat().st_size > 0:
        print("Using cached LiveCodeBench source {}".format(cached))
        return cached

    methods = [method] if method != "auto" else ["hub", "hf-cli", "direct"]
    for current in methods:
        if current == "hub":
            path = _download_with_hub(repo, filename, cache_dir)
        elif current == "hf-cli":
            path = _download_with_hf_cli(repo, filename, cache_dir)
        elif current == "direct":
            path = _download_direct(repo, filename, cache_dir)
        else:
            path = None
        if path is not None and path.exists() and path.stat().st_size > 0:
            return path

    raise RuntimeError(
        "Could not download {} from {}. Try running `hf download {} {} --type dataset "
        "--local-dir {}` manually, then rerun this script.".format(
            filename, repo, repo, filename, cache_dir
        )
    )


def _read_jsonl_path(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def prepare_gsm8k(output_dir: Path, overwrite: bool, max_records: Optional[int]) -> Dict[str, Any]:
    rows = _load_gsm8k_rows(max_records)
    records = []
    dataset_cfg = {"answer_final_delimiter": "####"}
    for index, row in enumerate(rows):
        row = _row_to_dict(row)
        question = str(row.get("question", "")).strip()
        raw_answer = str(row.get("answer", "")).strip()
        answer = extract_dataset_answer(raw_answer, dataset_cfg)
        if not question or not answer:
            continue
        records.append(
            {
                "id": "gsm8k_test_{:06d}".format(index),
                "dataset": "gsm8k_test",
                "task_type": "math_numeric",
                "question": question,
                "choices": None,
                "answer": answer,
                "answer_format": "boxed",
                "metadata": {
                    "source_dataset": "openai/gsm8k",
                    "config": "main",
                    "split": "test",
                    "raw_answer": raw_answer,
                    "reference_solution": raw_answer,
                },
            }
        )
    records = _limit(records, max_records)
    path = output_dir / OUTPUT_NAMES["gsm8k"]
    _write_records(path, records, overwrite)
    return {
        "dataset": "gsm8k_test",
        "path": portable_path(path),
        "num_records": len(records),
    }


def prepare_aime(
    output_dir: Path,
    source_path: Path,
    overwrite: bool,
    max_records: Optional[int],
) -> Dict[str, Any]:
    if not source_path.exists():
        raise FileNotFoundError("Missing local AIME source file: {}".format(source_path))

    records = []
    for index, row in enumerate(read_jsonl(str(source_path))):
        question = str(row.get("problem", row.get("question", ""))).strip()
        answer = normalize_answer(row.get("answer", ""))
        if not question or not answer:
            continue
        metadata = {
            "source_dataset": row.get("source_dataset", "local_aime"),
            "source_path": portable_path(source_path),
            "raw_id": row.get("raw_id"),
            "url": row.get("url"),
            "year": row.get("year"),
        }
        if row.get("solution") is not None:
            metadata["reference_solution"] = str(row.get("solution"))
        records.append(
            {
                "id": str(row.get("id") or "aime_2024_2025_{:03d}".format(index)),
                "dataset": "aime_2024_2025",
                "task_type": "math_numeric",
                "question": question,
                "choices": None,
                "answer": answer,
                "answer_format": "boxed",
                "metadata": metadata,
            }
        )
    records = _limit(records, max_records)
    path = output_dir / OUTPUT_NAMES["aime"]
    _write_records(path, records, overwrite)
    return {
        "dataset": "aime_2024_2025",
        "path": portable_path(path),
        "num_records": len(records),
    }


def _load_gpqa_rows(repo: str, split: str) -> Iterable[Any]:
    load_dataset = _require_datasets_loader()
    errors = []
    attempts = [
        lambda: load_dataset(repo, "gpqa_diamond", split=split),
        lambda: load_dataset(repo, data_files="gpqa_diamond.csv", split=split),
    ]
    for attempt in attempts:
        try:
            return attempt()
        except Exception as exc:
            errors.append(str(exc))
    raise RuntimeError(
        "Could not load GPQA-Diamond from {}. This dataset is gated; accept its "
        "terms on Hugging Face and make sure HF_TOKEN or `huggingface-cli login` "
        "is available. Loader errors: {}".format(repo, " | ".join(errors))
    )


def prepare_gpqa(
    output_dir: Path,
    repo: str,
    split: str,
    seed: int,
    overwrite: bool,
    max_records: Optional[int],
) -> Dict[str, Any]:
    rows = _load_gpqa_rows(repo, split)
    records = []
    for index, raw_row in enumerate(rows):
        row = _row_to_dict(raw_row)
        question = str(_first_present(row, ["Question", "question", "prompt"], "")).strip()
        correct = str(
            _first_present(row, ["Correct Answer", "correct_answer", "answer"], "")
        ).strip()
        incorrect = [
            str(_first_present(row, [name, name.lower().replace(" ", "_")], "")).strip()
            for name in ("Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")
        ]
        incorrect = [value for value in incorrect if value]
        if not question or not correct or len(incorrect) != 3:
            continue
        record_id = "gpqa_diamond_{:03d}".format(index)
        raw_choices = [{"text": correct, "is_correct": "1"}] + [
            {"text": value, "is_correct": "0"} for value in incorrect
        ]
        shuffled = _stable_shuffle(raw_choices, seed=seed, record_id=record_id)
        choices = []
        answer = None
        for label, item in zip(LETTERS, shuffled):
            choices.append({"label": label, "text": item["text"]})
            if item["is_correct"] == "1":
                answer = label
        records.append(
            {
                "id": record_id,
                "dataset": "gpqa_diamond",
                "task_type": "multiple_choice",
                "question": question,
                "choices": choices,
                "answer": answer,
                "answer_format": "letter",
                "metadata": {
                    "source_dataset": repo,
                    "split": split,
                    "choice_seed": seed,
                    "raw_index": index,
                    "high_level_domain": _first_present(
                        row, ["High-level domain", "high_level_domain"]
                    ),
                    "subdomain": _first_present(row, ["Subdomain", "subdomain"]),
                    "correct_answer_text": correct,
                },
            }
        )
    records = _limit(records, max_records)
    path = output_dir / OUTPUT_NAMES["gpqa"]
    _write_records(path, records, overwrite)
    return {
        "dataset": "gpqa_diamond",
        "path": portable_path(path),
        "num_records": len(records),
    }


def _within_date_window(
    value: Any, start_date: Optional[str], end_date: Optional[str]
) -> bool:
    if not start_date and not end_date:
        return True
    text = "" if value is None else str(value)
    if not text:
        return False
    date_text = text[:10]
    if start_date and date_text < start_date:
        return False
    if end_date and date_text > end_date:
        return False
    return True


def prepare_livecodebench(
    output_dir: Path,
    release: str,
    start_date: Optional[str],
    end_date: Optional[str],
    cache_dir: Path,
    download_method: str,
    include_tests: bool,
    overwrite: bool,
    max_records: Optional[int],
) -> Dict[str, Any]:
    if release not in LCB_RELEASE_FILES:
        raise ValueError(
            "Unknown LiveCodeBench release '{}'. Supported values: {}".format(
                release, ", ".join(sorted(LCB_RELEASE_FILES))
            )
        )

    filename = "livecodebench_{}.jsonl".format(release.replace("/", "_"))
    path = output_dir / filename
    assert_can_write(str(path), overwrite=overwrite)

    records = []
    source_files = LCB_RELEASE_FILES[release]
    for source_file in source_files:
        print("Reading LiveCodeBench {} from {}".format(release, source_file))
        source_path = _resolve_hf_jsonl_file(
            LCB_REPO,
            source_file,
            cache_dir,
            download_method,
        )
        for raw_row in _read_jsonl_path(source_path):
            row = _row_to_dict(raw_row)
            if not _within_date_window(row.get("contest_date"), start_date, end_date):
                continue
            question = str(row.get("question_content") or "").strip()
            if not question:
                continue
            question_id = str(row.get("question_id") or len(records))
            metadata = {
                "source_dataset": LCB_REPO,
                "split": "test",
                "release_version": release,
                "source_file": source_file,
                "question_id": question_id,
                "question_title": row.get("question_title"),
                "platform": row.get("platform"),
                "contest_id": row.get("contest_id"),
                "contest_date": row.get("contest_date"),
                "starter_code": row.get("starter_code") or "",
                "difficulty": row.get("difficulty"),
                "lcb_custom_output_question_id": question_id,
                "lcb_tests_included": bool(include_tests),
            }
            if include_tests:
                metadata["public_test_cases"] = _json_or_raw(row.get("public_test_cases"))
                metadata["private_test_cases"] = _json_or_raw(row.get("private_test_cases"))
                metadata["raw_metadata"] = _json_or_raw(row.get("metadata"))
            records.append(
                {
                    "id": "livecodebench_{}_{}".format(release, question_id),
                    "dataset": "livecodebench_{}".format(release),
                    "task_type": "code_generation",
                    "question": question,
                    "choices": None,
                    "answer": None,
                    "answer_format": "python_code_block",
                    "metadata": metadata,
                }
            )
            if max_records is not None and len(records) >= int(max_records):
                break
        if max_records is not None and len(records) >= int(max_records):
            break
    records = [record for record in records if record["question"]]
    _write_records(path, records, overwrite)
    return {
        "dataset": "livecodebench_{}".format(release),
        "path": portable_path(path),
        "num_records": len(records),
        "source_files": source_files,
        "cache_dir": portable_path(cache_dir),
    }


def _count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def write_manifest(output_dir: Path, prepared: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    known_files = sorted(path for path in output_dir.glob("*.jsonl"))
    files = []
    for path in known_files:
        files.append(
            {
                "name": path.name,
                "path": portable_path(path),
                "num_records": _count_jsonl(path),
                "size_bytes": path.stat().st_size,
            }
        )
    write_json(
        str(output_dir / "dataset_manifest.json"),
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "prepared_this_run": prepared,
            "files": files,
            "args": {
                "datasets": args.datasets,
                "max_records": args.max_records,
                "seed": args.seed,
                "gpqa_repo": args.gpqa_repo,
                "gpqa_split": args.gpqa_split,
                "lcb_release": args.lcb_release,
                "lcb_start_date": args.lcb_start_date,
                "lcb_end_date": args.lcb_end_date,
                "lcb_cache_dir": portable_path(Path(args.lcb_cache_dir)),
                "lcb_download_method": args.lcb_download_method,
                "lcb_include_tests": args.lcb_include_tests,
            },
        },
    )
    print("Wrote manifest to {}".format(output_dir / "dataset_manifest.json"))


def main() -> None:
    args = parse_args()
    selected = _selected_datasets(args.datasets)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prepared = []
    for name in selected:
        if name == "gsm8k":
            prepared.append(prepare_gsm8k(output_dir, args.overwrite, args.max_records))
        elif name == "aime":
            prepared.append(
                prepare_aime(
                    output_dir,
                    Path(args.aime_source),
                    args.overwrite,
                    args.max_records,
                )
            )
        elif name == "gpqa":
            prepared.append(
                prepare_gpqa(
                    output_dir,
                    args.gpqa_repo,
                    args.gpqa_split,
                    args.seed,
                    args.overwrite,
                    args.max_records,
                )
            )
        elif name == "livecodebench":
            prepared.append(
                prepare_livecodebench(
                    output_dir,
                    args.lcb_release,
                    args.lcb_start_date,
                    args.lcb_end_date,
                    Path(args.lcb_cache_dir),
                    args.lcb_download_method,
                    args.lcb_include_tests,
                    args.overwrite,
                    args.max_records,
                )
            )
        else:  # pragma: no cover - argparse choices guard this
            raise ValueError("Unknown dataset: {}".format(name))

    write_manifest(output_dir, prepared, args)


if __name__ == "__main__":
    try:
        main()
    except (FileExistsError, FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit("ERROR: {}".format(exc))
