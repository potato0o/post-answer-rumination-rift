from typing import Dict, Iterable, List


def replay_hidden_states(model, input_ids: List[int], layers: Iterable[int]):
    import torch

    device = getattr(model, "device", None) or next(model.parameters()).device
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        output = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    hidden_states = output.hidden_states
    result = {}
    for layer in layers:
        # HF hidden_states[0] is embeddings; layer k output is hidden_states[k + 1].
        result[int(layer)] = hidden_states[int(layer) + 1][0].detach().cpu()
    return result


def replay_hidden_states_and_logits(
    model,
    input_ids: List[int],
    layers: Iterable[int],
    logit_positions: Iterable[int],
):
    import torch

    device = getattr(model, "device", None) or next(model.parameters()).device
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    positions = [int(position) for position in logit_positions]
    if any(position < 0 or position >= len(input_ids) for position in positions):
        raise ValueError("Logit positions out of bounds for replay length {}".format(len(input_ids)))
    position_tensor = torch.tensor(positions, dtype=torch.long, device=device) if positions else None
    with torch.no_grad():
        output = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    hidden_states = output.hidden_states
    result = {}
    for layer in layers:
        result[int(layer)] = hidden_states[int(layer) + 1][0].detach().cpu()
    if position_tensor is None:
        logits = output.logits.new_empty((0, output.logits.shape[-1])).detach().cpu()
    else:
        logits = output.logits[0].index_select(0, position_tensor).detach().cpu()
    return result, logits


def exact_replay_ids(manifest_record: Dict) -> List[int]:
    return list(manifest_record.get("prompt_token_ids", [])) + list(manifest_record.get("full_trace_token_ids", []))
