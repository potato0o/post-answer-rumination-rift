from typing import Dict, Iterable, List, Sequence, Tuple

from .gates import check_answer_entropy
from .generation import entropy_from_logits


def apply_generation_warpers(logits, model_config: Dict):
    """Approximate generation-time sampling warpers for entropy replay."""
    import torch

    scores = logits.float()
    generation = model_config.get("generation", {})
    if not bool(generation.get("do_sample", False)):
        return scores

    temperature = generation.get("temperature")
    if temperature not in (None, 1, 1.0):
        scores = scores / float(temperature)

    top_k = int(generation.get("top_k") or 0)
    if 0 < top_k < scores.shape[-1]:
        kth_values = torch.topk(scores, top_k, dim=-1).values[..., -1, None]
        scores = scores.masked_fill(scores < kth_values, float("-inf"))

    top_p = generation.get("top_p")
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_scores, dim=-1)
        remove_sorted = torch.cumsum(sorted_probs, dim=-1) > float(top_p)
        remove_sorted[..., 1:] = remove_sorted[..., :-1].clone()
        remove_sorted[..., 0] = False
        remove = torch.zeros_like(remove_sorted).scatter(dim=-1, index=sorted_indices, src=remove_sorted)
        scores = scores.masked_fill(remove, float("-inf"))

    min_p = float(generation.get("min_p") or 0.0)
    if min_p > 0.0:
        probs = torch.softmax(scores, dim=-1)
        max_probs = probs.max(dim=-1, keepdim=True).values
        remove = probs < (min_p * max_probs)
        scores = scores.masked_fill(remove, float("-inf"))

    return scores


def trace_logit_positions(prompt_len: int, trace_span: Sequence[int]) -> List[int]:
    start, end = int(trace_span[0]), int(trace_span[1])
    return list(range(prompt_len + start - 1, prompt_len + end - 1))


def candidate_logit_plan(prompt_len: int, candidates: Iterable[Dict]) -> Tuple[List[int], List[Tuple[int, int]]]:
    positions: List[int] = []
    ranges: List[Tuple[int, int]] = []
    for candidate in candidates:
        start = len(positions)
        positions.extend(trace_logit_positions(prompt_len, candidate["answer_span"]))
        ranges.append((start, len(positions)))
    return positions, ranges


def candidate_entropies_from_logits(
    selected_logits,
    logit_ranges: Sequence[Tuple[int, int]],
    model_config: Dict,
    gate_config: Dict,
) -> List[Dict]:
    warped = apply_generation_warpers(selected_logits, model_config)
    entropy_values = entropy_from_logits(warped).detach().cpu().tolist()
    results = []
    for start, end in logit_ranges:
        values = entropy_values[start:end]
        results.append(
            check_answer_entropy(
                (0, len(values)),
                values,
                float(gate_config["max_entropy"]),
                float(gate_config["max_entropy_hard"]),
            )
        )
    return results
