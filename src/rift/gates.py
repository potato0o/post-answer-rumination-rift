import re
from typing import Any, Dict, List, Optional, Tuple

from .markers import find_marker_positions, sentence_end
from .normalization import answers_match, normalize_answer, numeric_answers_match
from .text import repair_tokenizer_artifacts


REJECTION_REASONS = {
    "no_think_end": "missing </think> marker",
    "final_answer_wrong": "final answer did not match ground truth",
    "no_conclusion_answer": "no conclusion-like early answer matched ground truth",
    "high_entropy": "answer_span_entropy_mean exceeded max_entropy",
    "no_reflection_after_answer": "no reflection marker appeared after early answer",
    "too_short_after_answer": "post-answer continuation shorter than min_delta",
    "later_answer_changed": "later explicit answer mention changed",
    "missing_entropy": "raw trace did not include per-token entropy",
    "parse_error": "trace could not be parsed into reliable token spans",
}

CONCLUSION_EQUATION_WORDS = (
    "answer",
    "final",
    "result",
    "total",
    "altogether",
    "overall",
    "therefore",
    "hence",
    "thus",
)


def _reject(raw_record: Dict[str, Any], status: str, **extra) -> Dict[str, Any]:
    record = {
        "id": raw_record.get("id"),
        "model_name": raw_record.get("model_name"),
        "filter_status": status,
        "reason": extra.pop("reason", REJECTION_REASONS.get(status, status)),
        "question": raw_record.get("question"),
        "ground_truth_answer": raw_record.get("ground_truth_answer"),
        "final_answer_text": extra.pop("final_answer_text", None),
        "early_answer_text": extra.pop("early_answer_text", None),
    }
    record.update(extra)
    return record


def find_think_end(full_trace_text: str) -> int:
    return full_trace_text.rfind("</think>")


def _think_region(raw_record: Dict[str, Any], gate_config: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    text = raw_record.get("full_trace_text", "")
    end = find_think_end(text)
    if end != -1:
        start = text.find("<think>")
        return (start + len("<think>") if start != -1 and start < end else 0), end
    model_family = raw_record.get("model_family")
    allowed = gate_config.get("allow_plain_reasoning_without_think_tags_for_families", [])
    if model_family in allowed:
        return 0, len(text)
    return None, None


def _boxed_spans(text: str) -> List[Tuple[int, int, str]]:
    spans = []
    for match in re.finditer(r"\\boxed\s*\{", text):
        start = match.start()
        cursor = match.end()
        depth = 1
        chars = []
        for index, char in enumerate(text[cursor:], start=cursor):
            if char == "{":
                depth += 1
                chars.append(char)
            elif char == "}":
                depth -= 1
                if depth == 0:
                    spans.append((start, index + 1, normalize_answer("".join(chars))))
                    break
                chars.append(char)
            else:
                chars.append(char)
    return spans


def _parse_answer_from_span(text: str) -> Optional[str]:
    boxed = _boxed_spans(text)
    if boxed:
        return boxed[-1][2]
    compact = text.strip()
    for prefix in (
        "the final answer is",
        "final answer:",
        "final answer",
        "the answer is",
        "answer:",
        "therefore, the answer is",
        "so the answer is",
        "thus, the answer is",
        "hence, the answer is",
    ):
        lower = compact.lower()
        pos = lower.find(prefix)
        if pos != -1:
            compact = compact[pos + len(prefix) :]
            break
    compact = re.split(r"[\n.!?]", compact, maxsplit=1)[0]
    compact = compact.strip(" :;")
    if not compact.strip(" :;*_#`$-"):
        return None
    return normalize_answer(compact) if compact else None


def parse_final_answer(full_trace_text: str, final_answer_markers: List[str]) -> Optional[str]:
    marker_positions = find_marker_positions(full_trace_text, final_answer_markers)
    if not marker_positions:
        return None
    marker = marker_positions[-1]
    span = full_trace_text[marker["start"] : sentence_end(full_trace_text, marker["end"])]
    return _parse_answer_from_span(span)


def _last_sentence(text: str) -> str:
    compact = text.strip()
    if not compact:
        return ""
    starts = [0] + [match.end() for match in re.finditer(r"(?<=[.!?。])\s+", compact)]
    for start in reversed(starts):
        sentence = compact[start:].strip()
        if sentence:
            return sentence
    return compact


def _final_tail_content(text: str) -> str:
    tail = re.sub(r"<\|[^>]*\|>", "", text)
    tail = re.sub(r"(?:\\\]|\\\)|\$\$?|\s|[.!?。`])+", "", tail)
    return tail


def _tail_restates_answer(tail: str, answer: str) -> bool:
    tail = re.sub(r"<\|[^>]*\|>", "", tail)
    for _, _, parsed in _boxed_spans(tail):
        if answers_match(parsed, answer):
            return True
    for _, _, parsed in _numeric_answer_spans(tail):
        if answers_match(parsed, answer):
            return True
    return False


def _tail_looks_like_unit_text(tail: str) -> bool:
    tail = re.sub(r"<\|[^>]*\|>", "", tail)
    tail = re.sub(r"(?:\\\]|\\\)|\$\$?|\s|[.!?。`*_])+", " ", tail)
    tail = tail.strip(" ,;:()[]{}")
    if not tail:
        return True
    words = re.findall(r"[A-Za-z]+", tail)
    if not words or len(words) > 12:
        return False
    first_alpha = re.search(r"[A-Za-z]", tail)
    return bool(first_alpha and first_alpha.group(0).islower())


def _strict_final_answer_from_sentence(full_trace_text: str, final_answer_markers: List[str]) -> Optional[str]:
    sentence = _last_sentence(full_trace_text)
    marker_positions = find_marker_positions(sentence, final_answer_markers)
    if not marker_positions:
        return None
    marker = marker_positions[-1]
    answer = _parse_answer_from_span(sentence[marker["start"] :])
    if answer is None:
        return None

    answer_end = None
    boxed = [span for span in _boxed_spans(sentence) if span[0] >= marker["start"]]
    if boxed:
        answer_end = boxed[-1][1]
    else:
        for start, end, parsed in _numeric_answer_spans(sentence[marker["end"] :]):
            if answers_match(parsed, answer):
                answer_end = marker["end"] + end
                break
    if answer_end is None:
        return answer

    tail = sentence[answer_end:]
    return answer if not _final_tail_content(tail) else None


def _boxed_answer_in_marked_sentence(sentence: str, final_answer_markers: List[str]) -> Optional[str]:
    marker_positions = find_marker_positions(sentence, final_answer_markers)
    if not marker_positions:
        return None
    marker = marker_positions[-1]
    boxed = [span for span in _boxed_spans(sentence) if span[0] >= marker["start"]]
    if not boxed:
        return None
    _, answer_end, answer = boxed[-1]
    tail = sentence[answer_end:]
    if (
        not _final_tail_content(tail)
        or _tail_restates_answer(tail, answer)
        or _tail_looks_like_unit_text(tail)
    ):
        return answer
    return None


def _final_answer_section(full_trace_text: str) -> Optional[str]:
    section_markers = ("final answer", "answer:")
    marker_positions = find_marker_positions(full_trace_text, section_markers)
    if not marker_positions:
        return None
    return full_trace_text[marker_positions[-1]["start"] :]


def _boxed_answer_in_final_section(full_trace_text: str) -> Optional[str]:
    section = _final_answer_section(full_trace_text)
    if section is None:
        return None
    boxed = _boxed_spans(section)
    if not boxed:
        return None
    _, answer_end, answer = boxed[-1]
    tail = section[answer_end:]
    if not _final_tail_content(tail) or _tail_restates_answer(tail, answer):
        return answer
    return None


def parse_final_answer_last_sentence(full_trace_text: str, final_answer_markers: List[str]) -> Optional[str]:
    strict_answer = _strict_final_answer_from_sentence(full_trace_text, final_answer_markers)
    if strict_answer is not None:
        return strict_answer

    sentence = _last_sentence(full_trace_text)
    sentence_answer = _boxed_answer_in_marked_sentence(sentence, final_answer_markers)
    if sentence_answer is not None:
        return sentence_answer

    return _boxed_answer_in_final_section(full_trace_text)


def extract_candidate_answer_after_prefix(text: str, prefix_position: Dict[str, Any]) -> Dict[str, Any]:
    start = int(prefix_position["start"])
    end = sentence_end(text, int(prefix_position["end"]))
    span_text = text[start:end]
    answer = _parse_answer_from_span(span_text)
    return {
        "span_char_start": start,
        "span_char_end": end,
        "answer": answer,
        "text": span_text,
    }


def _char_to_token(char_index: int, offsets: List[List[int]]) -> Optional[int]:
    if not offsets:
        return max(0, int(char_index))
    for index, pair in enumerate(offsets):
        start, end = int(pair[0]), int(pair[1])
        if start <= char_index < end or (char_index == start and start == end):
            return index
        if char_index < start:
            return index
    return len(offsets)


def _char_span_to_token_span(start_char: int, end_char: int, offsets: List[List[int]]) -> Optional[Tuple[int, int]]:
    start = _char_to_token(start_char, offsets)
    end = _char_to_token(max(start_char, end_char - 1), offsets)
    if start is None or end is None:
        return None
    return start, max(start + 1, end + 1)


def _token_window_chars(
    text: str,
    token_index: int,
    window_tokens: int,
    offsets: List[List[int]],
    direction: str,
) -> Tuple[int, int]:
    if not offsets:
        if direction == "before":
            return max(0, token_index - window_tokens), max(0, token_index)
        return max(0, token_index), min(len(text), token_index + window_tokens)
    token_index = max(0, min(int(token_index), len(offsets)))
    if direction == "before":
        start_token = max(0, token_index - int(window_tokens))
        start_char = int(offsets[start_token][0]) if start_token < len(offsets) else len(text)
        end_char = int(offsets[token_index][0]) if token_index < len(offsets) else len(text)
        return start_char, end_char
    start_char = int(offsets[token_index - 1][1]) if token_index > 0 else 0
    end_token = min(len(offsets), token_index + int(window_tokens))
    end_char = int(offsets[end_token - 1][1]) if end_token > 0 else len(text)
    return start_char, end_char


def find_answer_prefix_before_candidate(
    text: str,
    candidate_start_token: int,
    answer_prefixes: List[str],
    answer_prefix_window: int,
    token_offsets: Optional[List[List[int]]] = None,
) -> Optional[int]:
    offsets = token_offsets or []
    start_char, end_char = _token_window_chars(
        text,
        candidate_start_token,
        answer_prefix_window,
        offsets,
        "before",
    )
    matches = find_marker_positions(text[start_char:end_char], answer_prefixes)
    if not matches:
        equation_context = _find_conclusion_equation_context(text[start_char:end_char])
        return start_char + equation_context if equation_context is not None else None
    return start_char + matches[-1]["start"]


def _find_conclusion_equation_context(local_text: str) -> Optional[int]:
    tail_start = max(0, len(local_text) - 240)
    tail = local_text[tail_start:]
    if "=" not in tail:
        return None

    # Prefer context within the current sentence, then fall back to the whole
    # tail for display equations whose label is on the previous line.
    chunks = re.split(r"[\n.!?。]", tail)
    equation_chunk = None
    equation_chunk_start = 0
    for chunk in reversed(chunks):
        if "=" in chunk:
            equation_chunk = chunk
            equation_chunk_start = tail.rfind(chunk)
            break

    for chunk, chunk_start in ((equation_chunk, equation_chunk_start), (tail, 0)):
        if not chunk:
            continue
        lower = chunk.lower()
        for word in CONCLUSION_EQUATION_WORDS:
            match = re.search(r"\b{}\b".format(re.escape(word)), lower)
            if match:
                return tail_start + chunk_start + match.start()
    return None


def _numeric_answer_spans(text: str) -> List[Tuple[int, int, str]]:
    spans = []
    pattern = re.compile(
        r"\\frac\s*\{\s*[-+]?\d+(?:\.\d+)?\s*\}\s*\{\s*[-+]?\d+(?:\.\d+)?\s*\}"
        r"|(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?(?![\w]|\.\d)"
    )
    for match in pattern.finditer(text):
        spans.append((match.start(), match.end(), normalize_answer(match.group(0))))
    return spans


def find_answer_candidate_mentions(text: str, ground_truth_answer: Any) -> List[Dict[str, Any]]:
    boxed = _boxed_spans(text)
    occupied = [(start, end) for start, end, _ in boxed]
    candidates = []
    for start, end, answer in boxed:
        if numeric_answers_match(answer, ground_truth_answer):
            candidates.append({"span_char_start": start, "span_char_end": end, "answer": answer, "text": text[start:end]})

    for start, end, answer in _numeric_answer_spans(text):
        if any(box_start <= start and end <= box_end for box_start, box_end in occupied):
            continue
        if numeric_answers_match(answer, ground_truth_answer):
            candidates.append({"span_char_start": start, "span_char_end": end, "answer": answer, "text": text[start:end]})

    unique = {}
    for candidate in candidates:
        unique[(candidate["span_char_start"], candidate["span_char_end"])] = candidate
    return [unique[key] for key in sorted(unique)]


def check_answer_entropy(
    answer_span: Tuple[int, int],
    per_token_entropy: List[float],
    max_entropy: float,
    max_entropy_hard: float,
) -> Dict[str, Any]:
    start, end = answer_span
    values = per_token_entropy[max(0, start) : min(end, len(per_token_entropy))]
    if not values:
        return {"ok": True, "mean": None, "last": None, "max": None}
    mean_value = float(sum(values) / len(values))
    max_value = float(max(values))
    last_value = float(values[-1])
    return {
        "ok": mean_value <= max_entropy and last_value <= max_entropy and max_value <= max_entropy_hard,
        "mean": mean_value,
        "last": last_value,
        "max": max_value,
    }


def find_reflection_after_answer(
    text: str,
    t_true_index: int,
    reflection_markers: List[str],
    reflection_window: int,
    token_offsets: Optional[List[List[int]]] = None,
) -> Optional[int]:
    offsets = token_offsets or []
    if offsets:
        if t_true_index >= len(offsets):
            return None
        start_char = offsets[t_true_index - 1][1] if t_true_index > 0 else 0
        end_token = min(len(offsets), t_true_index + reflection_window)
        end_char = offsets[end_token - 1][1] if end_token > 0 else len(text)
    else:
        start_char = t_true_index
        end_char = min(len(text), t_true_index + reflection_window)
    local = text[start_char:end_char]
    matches = find_marker_positions(local, reflection_markers)
    if not matches:
        return None
    return _char_to_token(start_char + matches[0]["start"], offsets) if offsets else start_char + matches[0]["start"]


def check_later_answer_stability(
    text: str,
    t_true_index: int,
    ground_truth_answer: str,
    final_answer_markers: List[str],
    token_offsets: Optional[List[List[int]]] = None,
) -> bool:
    offsets = token_offsets or []
    start_char = offsets[t_true_index - 1][1] if offsets and t_true_index > 0 else t_true_index
    later = text[start_char:]
    for marker in find_marker_positions(later, final_answer_markers):
        span = later[marker["start"] : sentence_end(later, marker["end"])]
        parsed = _parse_answer_from_span(span)
        if parsed and not answers_match(parsed, ground_truth_answer):
            return False
    return True


def _accepted_record(
    raw_record: Dict[str, Any],
    gate_config: Dict[str, Any],
    candidate: Dict[str, Any],
    final_answer: str,
    t_early_answer_index: int,
    t_end_index: int,
    reflection_index: int,
    answer_span: Tuple[int, int],
    entropy: Dict[str, Any],
) -> Dict[str, Any]:
    per_token_entropy = raw_record.get("per_token_entropy", [])
    if 0 < t_early_answer_index <= len(per_token_entropy):
        t_true_entropy = per_token_entropy[t_early_answer_index - 1]
    else:
        t_true_entropy = entropy.get("last")
    return {
        "id": raw_record["id"],
        "model_name": raw_record["model_name"],
        "question": raw_record["question"],
        "ground_truth_answer": raw_record["ground_truth_answer"],
        "prompt_token_ids": raw_record.get("prompt_token_ids", []),
        "full_trace_token_ids": raw_record.get("full_trace_token_ids", []),
        "t_early_answer_index": t_early_answer_index,
        "t_true_index": t_early_answer_index,
        "t_end_index": t_end_index,
        "reflection_start_index": reflection_index,
        "answer_span": [answer_span[0], answer_span[1]],
        "overthink_length": t_end_index - t_early_answer_index,
        "early_answer_text": candidate["answer"],
        "final_answer_text": final_answer,
        "answer_span_entropy_mean": entropy["mean"],
        "t_true_entropy": t_true_entropy,
        "filter_status": "accepted",
    }


def prepare_trace_for_entropy(raw_record: Dict[str, Any], gate_config: Dict[str, Any]) -> Dict[str, Any]:
    """Run cheap text/span gates and return entropy candidates for replay.

    The returned record is either a normal rejection record or an internal
    ``needs_entropy`` record with candidates that already passed answer,
    reflection, length, and later-answer-stability checks.
    """
    try:
        text = repair_tokenizer_artifacts(raw_record.get("full_trace_text", ""))
        offsets = raw_record.get("full_trace_token_char_offsets", [])
        ground_truth = raw_record.get("ground_truth_answer")
        think_start, think_end = _think_region(raw_record, gate_config)
        if think_end is None:
            return _reject(raw_record, "no_think_end")
        think_text = text[think_start:think_end]
        final_answer = parse_final_answer_last_sentence(text[think_end:], gate_config["final_answer_markers"])
        if final_answer is None and think_end == len(text):
            final_answer = parse_final_answer_last_sentence(text, gate_config["final_answer_markers"])
        if not answers_match(final_answer, ground_truth):
            return _reject(raw_record, "final_answer_wrong", final_answer_text=final_answer)

        t_end_index = _char_to_token(think_end, offsets)
        if t_end_index is None:
            return _reject(raw_record, "parse_error")

        candidates = []
        last_reject_status = "no_conclusion_answer"
        last_reject_extra = {"final_answer_text": final_answer}

        for candidate in find_answer_candidate_mentions(think_text, ground_truth):
            abs_span_start = think_start + candidate["span_char_start"]
            abs_span_end = think_start + candidate["span_char_end"]
            token_span = _char_span_to_token_span(abs_span_start, abs_span_end, offsets)
            t_early_answer_index = _char_to_token(abs_span_end, offsets)
            if token_span is None or t_early_answer_index is None:
                last_reject_status = "parse_error"
                last_reject_extra = {"early_answer_text": candidate.get("answer")}
                continue
            prefix_index = find_answer_prefix_before_candidate(
                text,
                token_span[0],
                gate_config["answer_prefixes"],
                int(gate_config.get("answer_prefix_window", gate_config.get("reflection_window", 25))),
                offsets,
            )
            if prefix_index is None:
                last_reject_status = "no_conclusion_answer"
                last_reject_extra = {"final_answer_text": final_answer, "early_answer_text": candidate.get("answer")}
                continue

            reflection_index = find_reflection_after_answer(
                text,
                t_early_answer_index,
                gate_config["reflection_markers"],
                int(gate_config["reflection_window"]),
                offsets,
            )
            if reflection_index is None:
                last_reject_status = "no_reflection_after_answer"
                last_reject_extra = {"final_answer_text": final_answer, "early_answer_text": candidate.get("answer")}
                continue

            if t_end_index - t_early_answer_index <= int(gate_config["min_delta"]):
                last_reject_status = "too_short_after_answer"
                last_reject_extra = {"final_answer_text": final_answer, "early_answer_text": candidate.get("answer")}
                continue

            if not check_later_answer_stability(
                text,
                t_early_answer_index,
                ground_truth,
                gate_config["final_answer_markers"],
                offsets,
            ):
                last_reject_status = "later_answer_changed"
                last_reject_extra = {"final_answer_text": final_answer, "early_answer_text": candidate.get("answer")}
                continue

            candidates.append(
                {
                    "candidate": candidate,
                    "final_answer": final_answer,
                    "t_early_answer_index": t_early_answer_index,
                    "t_true_index": t_early_answer_index,
                    "t_end_index": t_end_index,
                    "reflection_index": reflection_index,
                    "answer_span": [token_span[0], token_span[1]],
                }
            )

        if not candidates:
            return _reject(raw_record, last_reject_status, **last_reject_extra)

        return {
            "id": raw_record.get("id"),
            "model_name": raw_record.get("model_name"),
            "filter_status": "needs_entropy",
            "question": raw_record.get("question"),
            "ground_truth_answer": raw_record.get("ground_truth_answer"),
            "final_answer_text": final_answer,
            "candidates": candidates,
        }
    except Exception as exc:
        return _reject(raw_record, "parse_error", reason="parse_error: {}".format(exc))


def finalize_trace_with_entropy(
    raw_record: Dict[str, Any],
    prepared_record: Dict[str, Any],
    candidate_entropies: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Choose the first prepared candidate whose recomputed entropy passes."""
    last_entropy = None
    for prepared_candidate, entropy in zip(prepared_record.get("candidates", []), candidate_entropies):
        last_entropy = entropy
        if not entropy["ok"]:
            continue
        t_early_answer_index = prepared_candidate.get("t_early_answer_index")
        if t_early_answer_index is None:
            t_early_answer_index = prepared_candidate["t_true_index"]
        return _accepted_record(
            raw_record,
            {},
            prepared_candidate["candidate"],
            prepared_candidate["final_answer"],
            int(t_early_answer_index),
            int(prepared_candidate["t_end_index"]),
            int(prepared_candidate["reflection_index"]),
            (int(prepared_candidate["answer_span"][0]), int(prepared_candidate["answer_span"][1])),
            entropy,
        )

    extra = {
        "final_answer_text": prepared_record.get("final_answer_text"),
        "reason": REJECTION_REASONS["high_entropy"],
    }
    if prepared_record.get("candidates"):
        extra["early_answer_text"] = prepared_record["candidates"][-1]["candidate"].get("answer")
    if last_entropy is not None:
        extra["answer_span_entropy_mean"] = last_entropy.get("mean")
    return _reject(raw_record, "high_entropy", **extra)


def filter_trace(raw_record: Dict[str, Any], gate_config: Dict[str, Any]) -> Dict[str, Any]:
    try:
        text = repair_tokenizer_artifacts(raw_record.get("full_trace_text", ""))
        offsets = raw_record.get("full_trace_token_char_offsets", [])
        ground_truth = raw_record.get("ground_truth_answer")
        think_start, think_end = _think_region(raw_record, gate_config)
        if think_end is None:
            return _reject(raw_record, "no_think_end")
        think_text = text[think_start:think_end]
        final_answer = parse_final_answer_last_sentence(text[think_end:], gate_config["final_answer_markers"])
        if final_answer is None and think_end == len(text):
            final_answer = parse_final_answer_last_sentence(text, gate_config["final_answer_markers"])
        if not answers_match(final_answer, ground_truth):
            return _reject(raw_record, "final_answer_wrong", final_answer_text=final_answer)

        t_end_index = _char_to_token(think_end, offsets)
        if t_end_index is None:
            return _reject(raw_record, "parse_error")
        if "per_token_entropy" not in raw_record or (
            raw_record.get("full_trace_token_ids") and not raw_record.get("per_token_entropy")
        ):
            return _reject(raw_record, "missing_entropy", final_answer_text=final_answer)

        best = None
        last_reject_status = "no_conclusion_answer"
        last_reject_extra = {"final_answer_text": final_answer}

        for candidate in find_answer_candidate_mentions(think_text, ground_truth):
            abs_span_start = think_start + candidate["span_char_start"]
            abs_span_end = think_start + candidate["span_char_end"]
            token_span = _char_span_to_token_span(abs_span_start, abs_span_end, offsets)
            t_early_answer_index = _char_to_token(abs_span_end, offsets)
            if token_span is None or t_early_answer_index is None:
                last_reject_status = "parse_error"
                last_reject_extra = {"early_answer_text": candidate.get("answer")}
                continue
            prefix_index = find_answer_prefix_before_candidate(
                text,
                token_span[0],
                gate_config["answer_prefixes"],
                int(gate_config.get("answer_prefix_window", gate_config.get("reflection_window", 25))),
                offsets,
            )
            if prefix_index is None:
                last_reject_status = "no_conclusion_answer"
                last_reject_extra = {"final_answer_text": final_answer, "early_answer_text": candidate.get("answer")}
                continue
            # Gate 4: entropy check
            entropy = check_answer_entropy(
                token_span,
                raw_record.get("per_token_entropy", []),
                float(gate_config["max_entropy"]),
                float(gate_config["max_entropy_hard"]),
            )
            if not entropy["ok"]:
                last_reject_status = "high_entropy"
                last_reject_extra = {
                    "final_answer_text": final_answer,
                    "early_answer_text": candidate.get("answer"),
                    "answer_span_entropy_mean": entropy["mean"],
                }
                continue
            # Gate 5: reflection marker after answer
            reflection_index = find_reflection_after_answer(
                text,
                t_early_answer_index,
                gate_config["reflection_markers"],
                int(gate_config["reflection_window"]),
                offsets,
            )
            if reflection_index is None:
                last_reject_status = "no_reflection_after_answer"
                last_reject_extra = {"final_answer_text": final_answer, "early_answer_text": candidate.get("answer")}
                continue
            # Gate 6: sufficient post-answer length
            if t_end_index - t_early_answer_index <= int(gate_config["min_delta"]):
                last_reject_status = "too_short_after_answer"
                last_reject_extra = {"final_answer_text": final_answer, "early_answer_text": candidate.get("answer")}
                continue
            # Gates 3–6 passed
            best = (candidate, t_early_answer_index, token_span, reflection_index, entropy)
            break

        if best is None:
            return _reject(raw_record, last_reject_status, **last_reject_extra)

        candidate, t_early_answer_index, token_span, reflection_index, entropy = best

        # Gate 7: later answer stability (checked once on the accepted candidate)
        if not check_later_answer_stability(
            text,
            t_early_answer_index,
            ground_truth,
            gate_config["final_answer_markers"],
            offsets,
        ):
            return _reject(raw_record, "later_answer_changed", final_answer_text=final_answer, early_answer_text=candidate.get("answer"))

        return _accepted_record(
            raw_record,
            gate_config,
            candidate,
            final_answer,
            t_early_answer_index,
            t_end_index,
            reflection_index,
            token_span,
            entropy,
        )
    except Exception as exc:
        return _reject(raw_record, "parse_error", reason="parse_error: {}".format(exc))
