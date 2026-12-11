import re
from typing import Dict, Iterable, List


def find_marker_positions(text: str, markers: Iterable[str]) -> List[Dict]:
    matches = []
    lower = text.lower()
    for marker in markers:
        marker_lower = marker.lower()
        start = 0
        while True:
            pos = lower.find(marker_lower, start)
            if pos == -1:
                break
            matches.append({"marker": marker, "start": pos, "end": pos + len(marker)})
            start = pos + max(1, len(marker))
    return sorted(matches, key=lambda item: item["start"])


def find_answer_prefix_candidates(text: str, answer_prefixes: Iterable[str]) -> List[Dict]:
    return find_marker_positions(text, answer_prefixes)


def contains_marker(text: str, markers: Iterable[str]) -> bool:
    lower = text.lower()
    return any(marker.lower() in lower for marker in markers)


def sentence_end(text: str, start: int, max_chars: int = 360) -> int:
    stop = min(len(text), start + max_chars)
    local = text[start:stop]
    match = re.search(r"(?<=[.!?。])\s|\n", local)
    if match:
        return start + match.end()
    return stop
