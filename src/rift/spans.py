from typing import Dict, List, Optional


def _window(start: int, end: int, limit: int) -> List[int]:
    start = max(0, min(int(start), int(limit)))
    end = max(start, min(int(end), int(limit)))
    return list(range(start, end))


def build_windows(manifest_record: Dict, run_config: Dict) -> Optional[Dict[str, List[int]]]:
    spans = run_config["spans"]
    prompt_len = len(manifest_record.get("prompt_token_ids", []))
    trace_len = len(manifest_record.get("full_trace_token_ids", []))
    t_early_answer = int(manifest_record.get("t_early_answer_index", manifest_record["t_true_index"]))
    t_end = int(manifest_record["t_end_index"])
    reflection = int(manifest_record["reflection_start_index"])
    answer_span = manifest_record["answer_span"]
    e_guard = int(spans.get("e_guard", spans.get("guard", 0)))
    r_guard = int(spans.get("r_guard", 0))

    e = _window(t_end - e_guard - int(spans["e_window"]), t_end - e_guard, trace_len)
    r = _window(reflection + r_guard, reflection + r_guard + int(spans["r_window"]), trace_len)
    q = _window(0, int(spans["c_question_cap"]), prompt_len)
    reasoning = _window(0, min(t_early_answer, int(spans["c_reasoning_cap"])), trace_len)
    answer = _window(int(answer_span[0]), min(int(answer_span[1]), int(answer_span[0]) + int(spans["c_answer_cap"])), trace_len)

    if not e or not r or not answer:
        return None
    return {
        "E": e,
        "R": r,
        "C_prompt": q,
        "C_trace": reasoning + answer,
    }
