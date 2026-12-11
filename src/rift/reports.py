from collections import Counter
from statistics import mean, median
from typing import Dict, Iterable, List

from .io import write_json


def filter_report(records: Iterable[Dict]) -> Dict:
    rows = list(records)
    counts = Counter(row.get("filter_status", "unknown") for row in rows)
    accepted = counts.get("accepted", 0)
    return {
        "num_records": len(rows),
        "num_accepted": accepted,
        "acceptance_rate": accepted / len(rows) if rows else 0.0,
        "rejection_counts": {key: value for key, value in sorted(counts.items()) if key != "accepted"},
    }


def vector_report(layer_reports: Dict, output_path: str) -> Dict:
    report = {"layers": layer_reports}
    write_json(output_path, report)
    return report


def audit_summary(raw_count: int, accepted: List[Dict], rejected: List[Dict]) -> Dict:
    overthink = [row.get("overthink_length") for row in accepted if row.get("overthink_length") is not None]
    entropies = [row.get("answer_span_entropy_mean") for row in accepted if row.get("answer_span_entropy_mean") is not None]
    return {
        "num_raw_traces": raw_count,
        "num_accepted_traces": len(accepted),
        "acceptance_rate": len(accepted) / raw_count if raw_count else 0.0,
        "rejection_count_by_filter_status": dict(Counter(row.get("filter_status") for row in rejected)),
        "mean_overthink_length": mean(overthink) if overthink else None,
        "median_overthink_length": median(overthink) if overthink else None,
        "mean_answer_entropy": mean(entropies) if entropies else None,
    }
