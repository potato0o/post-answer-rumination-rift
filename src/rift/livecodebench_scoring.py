import base64
import json
import pickle
import re
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from .io import read_jsonl


LCB_INSTALL_HELP = (
    "LiveCodeBench scoring requires the optional official evaluator. "
    "Install requirements.txt, then run `bash scripts/install_livecodebench_evaluator.sh`."
)

_FENCED_BLOCK_RE = re.compile(r"```[ \t]*([^\r\n`]*)\r?\n(.*?)```", re.DOTALL)
_FENCE_START_RE = re.compile(r"```[ \t]*([^\r\n`]*)\r?\n")
_CHAT_END_MARKERS = ("<|im_end|>", "<|end|>", "<|eot_id|>")


def ensure_livecodebench_available() -> None:
    _load_codegen_metrics()


def extract_livecodebench_code(completion_text: Any) -> str:
    text = "" if completion_text is None else str(completion_text)
    blocks = [
        (match.start(), match.end(), match.group(1).strip().lower(), match.group(2))
        for match in _FENCED_BLOCK_RE.finditer(text)
    ]
    python_blocks = [
        content
        for _start, _end, language, content in blocks
        if _is_python_language(language)
    ]
    if python_blocks:
        return _clean_code_text(python_blocks[-1])

    unclosed = _extract_unclosed_final_fence(text, blocks)
    if unclosed is not None:
        return _clean_code_text(unclosed)

    if blocks:
        return _clean_code_text(blocks[-1][3])

    raw = text
    if "</think>" in raw:
        raw = raw.rsplit("</think>", 1)[-1]
    elif "<think>" in raw:
        return ""
    return _clean_code_text(raw)


def _clean_code_text(text: Any) -> str:
    value = "" if text is None else str(text)
    for marker in _CHAT_END_MARKERS:
        if marker in value:
            value = value.split(marker, 1)[0]
    return value.strip()


def _extract_unclosed_final_fence(
    text: str,
    closed_blocks: List[Tuple[int, int, str, str]],
) -> Optional[str]:
    closed_starts = {start for start, _end, _language, _content in closed_blocks}
    for match in reversed(list(_FENCE_START_RE.finditer(text))):
        if match.start() in closed_starts:
            continue
        closing = text.find("```", match.end())
        if closing != -1:
            continue
        language = match.group(1).strip().lower()
        if _is_python_language(language) or not language:
            return text[match.end() :]
    return None


def load_livecodebench_samples(
    records: Iterable[Dict[str, Any]],
    raw_dir: Path,
) -> List[Dict[str, str]]:
    records = list(records)
    if not records:
        return []

    raw_by_file = _load_raw_rows_by_file(records, raw_dir)
    samples = []
    for record in records:
        source_file, question_id = _record_lcb_source(record)
        raw_row = raw_by_file[source_file].get(question_id)
        if raw_row is None:
            raise ValueError(
                "Missing LiveCodeBench raw row for question_id '{}' in {}.".format(
                    question_id,
                    raw_dir / source_file,
                )
            )
        samples.append(_raw_row_to_sample(raw_row, source_file, question_id))
    return samples


def score_livecodebench_generations(
    records: Iterable[Dict[str, Any]],
    generation_rows: Iterable[Dict[str, Any]],
    raw_dir: Path,
    num_process_evaluate: int = 12,
    timeout: int = 6,
    codegen_metrics_func: Optional[Callable[..., Any]] = None,
) -> List[Dict[str, Any]]:
    records = list(records)
    if not records:
        return []

    samples = load_livecodebench_samples(records, raw_dir)
    generations_by_id = {
        str(row.get("example_id")): row
        for row in generation_rows
        if row.get("example_id") is not None
    }

    ordered_generations = []
    code_lists = []
    for record in records:
        example_id = str(record.get("id"))
        generation = generations_by_id.get(example_id)
        if generation is None:
            raise ValueError(
                "Missing LiveCodeBench generation for example_id '{}'.".format(
                    example_id
                )
            )
        if generation.get("degenerate_repetition_detected"):
            code = ""
        else:
            code = extract_livecodebench_code(generation.get("completion_text"))
        ordered_generations.append((record, generation, code))
        code_lists.append([code])

    codegen_metrics = codegen_metrics_func or _load_codegen_metrics()
    metrics = codegen_metrics(
        samples,
        code_lists,
        k_list=[1],
        num_process_evaluate=int(num_process_evaluate),
        timeout=int(timeout),
        debug=False,
    )
    results = metrics[1] if len(metrics) > 1 else {}
    metadata = metrics[2] if len(metrics) > 2 else []

    score_rows = []
    for index, item in enumerate(ordered_generations):
        record, generation, code = item
        result_group = _result_group(results, index)
        generation_results = result_group[0] if result_group else []
        lcb_metadata = _metadata_group(metadata, index)
        if generation.get("degenerate_repetition_detected"):
            score_rows.append(
                {
                    "example_id": record["id"],
                    "dataset": record["dataset"],
                    "method": generation.get("method"),
                    "model_name": generation.get("model_name"),
                    "generated_token_count": generation.get("generated_token_count"),
                    "prompt_token_count": generation.get("prompt_token_count"),
                    "generation_stop_reason": generation.get("generation_stop_reason"),
                    "degenerate_repetition_detected": True,
                    "prediction": None,
                    "answer": None,
                    "answer_format_valid": False,
                    "correct": False,
                    "score_status": "scored",
                    "lcb_results": [],
                    "lcb_metadata": _jsonable(lcb_metadata),
                }
            )
            continue
        correct = _all_tests_pass(generation_results)
        score_rows.append(
            {
                "example_id": record["id"],
                "dataset": record["dataset"],
                "method": generation.get("method"),
                "model_name": generation.get("model_name"),
                "generated_token_count": generation.get("generated_token_count"),
                "prompt_token_count": generation.get("prompt_token_count"),
                "generation_stop_reason": generation.get("generation_stop_reason"),
                "degenerate_repetition_detected": bool(
                    generation.get("degenerate_repetition_detected")
                ),
                "prediction": code,
                "answer": None,
                "answer_format_valid": bool(code.strip()),
                "correct": correct,
                "score_status": "scored",
                "lcb_results": _jsonable(generation_results),
                "lcb_metadata": _jsonable(lcb_metadata),
            }
        )
    return score_rows


def _load_codegen_metrics():
    try:
        from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    except Exception as exc:
        raise RuntimeError(LCB_INSTALL_HELP) from exc
    return codegen_metrics


def _load_raw_rows_by_file(
    records: Iterable[Dict[str, Any]],
    raw_dir: Path,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    source_files = sorted({_record_lcb_source(record)[0] for record in records})
    raw_by_file = {}
    for source_file in source_files:
        path = raw_dir / source_file
        if not path.exists():
            raise FileNotFoundError(
                "Missing LiveCodeBench raw test file: {}. Re-run data prep or fetch "
                "the raw LCB file before scoring.".format(path)
            )
        rows = {}
        for row in read_jsonl(str(path)):
            question_id = str(row.get("question_id") or "")
            if question_id:
                rows[question_id] = row
        raw_by_file[source_file] = rows
    return raw_by_file


def _record_lcb_source(record: Mapping[str, Any]) -> Tuple[str, str]:
    metadata = record.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise ValueError("LiveCodeBench record metadata must be a mapping.")
    source_file = str(metadata.get("source_file") or "").strip()
    question_id = str(
        metadata.get("question_id")
        or metadata.get("lcb_custom_output_question_id")
        or ""
    ).strip()
    if not source_file or not question_id:
        raise ValueError(
            "LiveCodeBench record '{}' is missing metadata.source_file or "
            "metadata.question_id.".format(record.get("id"))
        )
    return source_file, question_id


def _is_python_language(language: str) -> bool:
    parts = language.split()
    return bool(parts and parts[0] == "python")


def _raw_row_to_sample(
    raw_row: Mapping[str, Any],
    source_file: str,
    question_id: str,
) -> Dict[str, str]:
    public_tests = _decode_test_cases(
        raw_row.get("public_test_cases"),
        source_file,
        question_id,
        "public_test_cases",
    )
    private_tests = _decode_test_cases(
        raw_row.get("private_test_cases"),
        source_file,
        question_id,
        "private_test_cases",
    )
    tests = public_tests + private_tests
    if not tests:
        raise ValueError(
            "LiveCodeBench raw row '{}' in {} has no public or private tests.".format(
                question_id,
                source_file,
            )
        )
    metadata = _decode_metadata(raw_row.get("metadata"), source_file, question_id)
    input_output = {
        "inputs": [str(test.get("input") or "") for test in tests],
        "outputs": [str(test.get("output") or "") for test in tests],
        "fn_name": metadata.get("func_name"),
    }
    return {"input_output": json.dumps(input_output)}


def _decode_test_cases(
    value: Any,
    source_file: str,
    question_id: str,
    field_name: str,
) -> List[Dict[str, Any]]:
    if value in (None, ""):
        return []
    if isinstance(value, list):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            try:
                decoded = base64.b64decode(value.encode("utf-8"))
                unpickled = pickle.loads(zlib.decompress(decoded))
                parsed = (
                    json.loads(unpickled)
                    if isinstance(unpickled, (str, bytes, bytearray))
                    else unpickled
                )
            except Exception as exc:
                raise ValueError(
                    "Could not parse LiveCodeBench {} for question_id '{}' in {}.".format(
                        field_name,
                        question_id,
                        source_file,
                    )
                ) from exc
    else:
        raise ValueError(
            "Unexpected LiveCodeBench {} type for question_id '{}' in {}: {}.".format(
                field_name,
                question_id,
                source_file,
                type(value).__name__,
            )
        )

    if isinstance(parsed, str):
        parsed = json.loads(parsed)
    if not isinstance(parsed, list):
        raise ValueError(
            "LiveCodeBench {} for question_id '{}' in {} must decode to a list.".format(
                field_name,
                question_id,
                source_file,
            )
        )
    for test in parsed:
        if not isinstance(test, dict):
            raise ValueError(
                "LiveCodeBench {} for question_id '{}' in {} contains a non-object test.".format(
                    field_name,
                    question_id,
                    source_file,
                )
            )
    return parsed


def _decode_metadata(value: Any, source_file: str, question_id: str) -> Dict[str, Any]:
    if value in (None, ""):
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(
        "LiveCodeBench metadata for question_id '{}' in {} must decode to a mapping.".format(
            question_id,
            source_file,
        )
    )


def _result_group(results: Any, index: int) -> List[Any]:
    if isinstance(results, Mapping):
        return list(results.get(index, []))
    if isinstance(results, list) and index < len(results):
        return list(results[index])
    return []


def _metadata_group(metadata: Any, index: int) -> Any:
    if isinstance(metadata, list) and index < len(metadata):
        group = metadata[index]
        if isinstance(group, list) and group:
            return _loads_json_if_possible(group[0])
        return _loads_json_if_possible(group)
    if isinstance(metadata, Mapping):
        return _loads_json_if_possible(metadata.get(index))
    return None


def _loads_json_if_possible(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def _all_tests_pass(test_results: Any) -> bool:
    if not isinstance(test_results, list) or not test_results:
        return False
    for value in test_results:
        try:
            if not value > 0:
                return False
        except Exception:
            if value is not True:
                return False
    return True


def _jsonable(value: Any) -> Any:
    if hasattr(value, "item") and callable(value.item):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
