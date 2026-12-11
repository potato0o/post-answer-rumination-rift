import re
from statistics import median
from typing import Any, Dict, Iterable, List, Optional

from .normalization import answers_match, normalize_answer


MATH_DATASETS = {"gsm8k_test", "aime_2024_2025"}
QA_DATASETS = {"gpqa_diamond"}
CODE_DATASETS = {"livecodebench_v6"}


def dataset_task_config_path(dataset_name: str) -> str:
    if dataset_name in MATH_DATASETS:
        return "configs/tasks/math.yaml"
    if dataset_name in QA_DATASETS:
        return "configs/tasks/qa.yaml"
    if dataset_name in CODE_DATASETS:
        return "configs/tasks/code.yaml"
    raise ValueError("Unsupported dataset: {}".format(dataset_name))


def dataset_file_name(dataset_name: str) -> str:
    mapping = {
        "gsm8k_test": "gsm8k_test.jsonl",
        "aime_2024_2025": "aime_2024_2025.jsonl",
        "gpqa_diamond": "gpqa_diamond.jsonl",
        "livecodebench_v6": "livecodebench_v6.jsonl",
    }
    if dataset_name not in mapping:
        raise ValueError("Unsupported dataset: {}".format(dataset_name))
    return mapping[dataset_name]


def format_eval_question(record: Dict[str, Any]) -> str:
    question = str(record.get("question") or "").strip()
    if record.get("task_type") != "multiple_choice":
        return question

    choices = record.get("choices") or []
    lines = [question, "", "Choices:"]
    for choice in choices:
        lines.append("{}. {}".format(choice.get("label"), choice.get("text")))
    return "\n".join(lines).strip()


def _extract_boxed_values(text: str) -> List[str]:
    values = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.end()
        depth = 1
        chars = []
        for char in text[start:]:
            if char == "{":
                depth += 1
                chars.append(char)
            elif char == "}":
                depth -= 1
                if depth == 0:
                    values.append("".join(chars).strip())
                    break
                chars.append(char)
            else:
                chars.append(char)
    return values


def extract_math_prediction(text: Any) -> Optional[str]:
    value = "" if text is None else str(text)
    boxed = _extract_boxed_values(value)
    if boxed:
        return normalize_answer(boxed[-1])

    marker_patterns = [
        r"(?:final\s+answer|the\s+answer\s+is|answer\s*:)\s*([^\n]+)",
        r"(?:therefore|thus|so),?\s+(?:the\s+)?answer\s+is\s*([^\n]+)",
    ]
    for pattern in marker_patterns:
        matches = re.findall(pattern, value, flags=re.IGNORECASE)
        if matches:
            candidate = _last_numeric_like(matches[-1])
            if candidate is not None:
                return normalize_answer(candidate)

    candidate = _last_numeric_like(value)
    return normalize_answer(candidate) if candidate is not None else None


def _last_numeric_like(text: str) -> Optional[str]:
    scrubbed = re.sub(
        r"\\frac\s*\{[-+]?\d+(?:\.\d+)?\}\s*\{[-+]?\d+(?:\.\d+)?\}",
        lambda match: " " * (match.end() - match.start()),
        text,
    )
    matches = [
        (match.start(), match.group(0))
        for match in re.finditer(
            r"\\frac\s*\{[-+]?\d+(?:\.\d+)?\}\s*\{[-+]?\d+(?:\.\d+)?\}",
            text,
        )
    ]
    matches.extend(
        (match.start(), match.group(0))
        for match in re.finditer(r"[-+]?\d[\d,]*(?:\.\d+)?", scrubbed)
    )
    if not matches:
        return None
    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


def extract_gpqa_prediction(text: Any) -> Optional[str]:
    value = "" if text is None else str(text)

    json_matches = re.findall(
        r"\{[^{}]*[\"']answer[\"']\s*:\s*[\"']([A-Da-d])[\"'][^{}]*\}",
        value,
    )
    if json_matches:
        return json_matches[-1].upper()

    marker_matches = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|:)?\s*[\(\[]?([A-Da-d])[\)\]]?",
        value,
        flags=re.IGNORECASE,
    )
    if marker_matches:
        return marker_matches[-1].upper()

    return None


def score_record(record: Dict[str, Any], completion_text: str) -> Dict[str, Any]:
    dataset = record.get("dataset")
    if dataset in MATH_DATASETS:
        prediction = extract_math_prediction(completion_text)
        valid = prediction is not None
        correct = bool(valid and answers_match(prediction, record.get("answer")))
        return {
            "prediction": prediction,
            "answer": record.get("answer"),
            "answer_format_valid": valid,
            "correct": correct,
            "score_status": "scored",
        }

    if dataset in QA_DATASETS:
        prediction = extract_gpqa_prediction(completion_text)
        valid = prediction is not None
        correct = bool(valid and prediction == str(record.get("answer")).strip().upper())
        return {
            "prediction": prediction,
            "answer": record.get("answer"),
            "answer_format_valid": valid,
            "correct": correct,
            "score_status": "scored",
        }

    if dataset in CODE_DATASETS:
        return {
            "prediction": None,
            "answer": None,
            "answer_format_valid": None,
            "correct": None,
            "score_status": "requires_official_livecodebench_evaluator",
        }

    raise ValueError("Unsupported dataset for scoring: {}".format(dataset))


def _maybe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_successful_generation_for_token_stats(
    row: Dict[str, Any],
    generated_token_count: int,
    max_generated_tokens: Optional[int],
) -> bool:
    if row.get("degenerate_repetition_detected"):
        return False
    if row.get("generation_stop_reason") == "repeated_output":
        return False
    if max_generated_tokens is not None and generated_token_count >= max_generated_tokens:
        return False
    return True


def summarize_scores(
    score_records: Iterable[Dict[str, Any]],
    max_generated_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    rows = list(score_records)
    max_generated_tokens = _maybe_int(max_generated_tokens)
    all_token_counts = []
    token_counts = []
    num_token_missing = 0
    for row in rows:
        token_count = _maybe_int(row.get("generated_token_count"))
        if token_count is None:
            num_token_missing += 1
            continue
        all_token_counts.append(token_count)
        if _is_successful_generation_for_token_stats(
            row,
            token_count,
            max_generated_tokens,
        ):
            token_counts.append(token_count)
    scored = [row for row in rows if row.get("score_status") == "scored"]
    valid_values = [
        bool(row.get("answer_format_valid"))
        for row in rows
        if row.get("answer_format_valid") is not None
    ]
    num_correct = sum(1 for row in scored if row.get("correct") is True)
    return {
        "num_examples": len(rows),
        "num_scored": len(scored),
        "num_correct": num_correct if scored else None,
        "pass_at_1_accuracy": (num_correct / len(scored)) if scored else None,
        "median_generated_tokens": median(token_counts) if token_counts else None,
        "mean_generated_tokens": (sum(token_counts) / len(token_counts)) if token_counts else None,
        "total_generated_tokens": sum(token_counts),
        "num_token_counted_examples": len(token_counts),
        "num_token_excluded_examples": len(all_token_counts) - len(token_counts),
        "num_token_missing_examples": num_token_missing,
        "total_generated_tokens_all_examples": sum(all_token_counts),
        "max_generated_tokens_excluded": max_generated_tokens,
        "answer_format_valid_rate": (
            sum(1 for value in valid_values if value) / len(valid_values)
        ) if valid_values else None,
        "score_status": "scored" if scored else "requires_official_livecodebench_evaluator",
    }
