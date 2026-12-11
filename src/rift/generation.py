
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

from .config import RIFT_ROOT
from .io import append_jsonl, read_jsonl, write_jsonl
from .model_profiles import generation_kwargs, render_prompt
from .normalization import normalize_answer
from .text import repair_tokenizer_artifacts


def extract_dataset_answer(answer, dataset_config: Dict) -> str:
    value = "" if answer is None else str(answer)
    delimiter = dataset_config.get("answer_final_delimiter")
    if delimiter and delimiter in value:
        value = value.rsplit(str(delimiter), 1)[-1]
    return normalize_answer(value)


def load_or_create_math_prompts(task_config: Dict, run_config: Dict, overwrite: bool = False) -> List[Dict]:
    prompt_path = RIFT_ROOT / run_config["source"]["prompts_path"]
    if prompt_path.exists() and not overwrite:
        return list(read_jsonl(str(prompt_path)))

    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError("Dataset prompt loading requires `datasets`: {}".format(exc))

    dataset_cfg = task_config["dataset"]
    args = [dataset_cfg["repo"]]
    if dataset_cfg.get("config"):
        args.append(dataset_cfg["config"])
    rows = load_dataset(
        *args,
        split=dataset_cfg.get("split", "train"),
        streaming=bool(dataset_cfg.get("streaming", True)),
    )
    max_records = int(run_config.get("source", {}).get("max_prompt_records") or run_config["target_accepted_traces"])
    records = []
    for index, row in enumerate(rows):
        if len(records) >= max_records:
            break
        question = row.get(dataset_cfg.get("question_field", "problem"))
        answer = row.get(dataset_cfg.get("answer_field", "expected_answer"))
        solution = row.get(dataset_cfg.get("solution_field", "generated_solution"))
        if question is None or answer in (None, ""):
            continue
        ground_truth = extract_dataset_answer(answer, dataset_cfg)
        if not ground_truth:
            continue
        records.append(
            {
                "id": "{}_{:06d}".format(dataset_cfg.get("id_prefix", "math_train"), index),
                "question": str(question),
                "ground_truth_answer": ground_truth,
                "source": dataset_cfg["repo"],
                "problem_source": row.get("problem_source"),
                "reference_solution": str(solution) if solution is not None else "",
            }
        )
    write_jsonl(str(prompt_path), records)
    return records


def token_char_offsets(tokenizer, token_ids: List[int], text: str) -> List[List[int]]:
    offsets = []
    cursor = 0
    for token_id in token_ids:
        token_text = repair_tokenizer_artifacts(
            tokenizer.decode([token_id], skip_special_tokens=False)
        )
        if token_text and text.startswith(token_text, cursor):
            start = cursor
            cursor += len(token_text)
            offsets.append([start, cursor])
            continue
        found = text.find(token_text, cursor) if token_text else cursor
        if found == -1:
            start = cursor
            cursor = min(len(text), cursor + len(token_text))
            offsets.append([start, cursor])
        else:
            offsets.append([found, found + len(token_text)])
            cursor = found + len(token_text)
    return offsets


def entropy_from_logits(logits):
    import torch

    log_probs = torch.log_softmax(logits.float(), dim=-1)
    probs = torch.exp(log_probs)
    # Generation processors often mask disallowed tokens with -inf. For those
    # positions p=0 and log(p)=-inf, and the entropy term should be 0.
    entropy_terms = torch.nan_to_num(probs * log_probs, nan=0.0, neginf=0.0, posinf=0.0)
    return -entropy_terms.sum(dim=-1)


_entropy_from_logits = entropy_from_logits


def per_token_entropy(scores) -> List[float]:
    entropies = []
    for score in scores:
        entropies.append(float(_entropy_from_logits(score[0]).detach().cpu()))
    return entropies


def generate_trace(
    prompt_record: Dict,
    model,
    tokenizer,
    model_config: Dict,
    task_config: Dict,
    include_entropy: bool = False,
) -> Dict:
    import torch

    prompt_text = render_prompt(prompt_record["question"], tokenizer, model_config, task_config)
    inputs = tokenizer([prompt_text], return_tensors="pt", add_special_tokens=False)
    device = getattr(model, "device", None) or next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    prompt_token_ids = inputs["input_ids"][0].detach().cpu().tolist()
    kwargs = generation_kwargs(model_config)
    kwargs.update(
        {
            "return_dict_in_generate": True,
            "output_scores": include_entropy,
            "pad_token_id": tokenizer.pad_token_id,
            "use_cache": True,
        }
    )
    with torch.no_grad():
        output = model.generate(**inputs, **kwargs)
    sequence = output.sequences[0].detach().cpu().tolist()
    trace_token_ids = sequence[len(prompt_token_ids) :]
    trace_text = repair_tokenizer_artifacts(
        tokenizer.decode(trace_token_ids, skip_special_tokens=False)
    )
    trace_record = {
        "id": "{}_math_{}".format(model_config["short_name"], prompt_record["id"].split("_")[-1]),
        "model_name": model_config["short_name"],
        "model_family": model_config.get("model_family"),
        "prompt_id": prompt_record.get("id"),
        "prompt_source": prompt_record.get("source"),
        "question": prompt_record["question"],
        "ground_truth_answer": prompt_record["ground_truth_answer"],
        "prompt_token_ids": prompt_token_ids,
        "full_trace_text": trace_text,
        "full_trace_token_ids": trace_token_ids,
        "full_trace_token_char_offsets": token_char_offsets(tokenizer, trace_token_ids, trace_text),
    }
    if include_entropy:
        trace_record["per_token_entropy"] = per_token_entropy(list(getattr(output, "scores", []) or []))
    return trace_record


def generate_traces(
    prompt_records: Iterable[Dict],
    model,
    tokenizer,
    model_config: Dict,
    task_config: Dict,
    output_path: str,
    include_entropy: bool = False,
) -> int:
    count = 0
    for record in prompt_records:
        append_jsonl(
            output_path,
            generate_trace(
                record,
                model,
                tokenizer,
                model_config,
                task_config,
                include_entropy=include_entropy,
            ),
        )
        count += 1
    return count


def per_token_entropy_batch(scores: List, batch_size: int) -> List[List[float]]:
    """Per-token entropy vectorized across the batch dimension.

    Iterates over generation timesteps (one score tensor per step) but
    computes entropy for all batch elements at once per step to keep peak
    memory proportional to ``batch_size * vocab_size``.
    """
    import torch

    if not scores:
        return [[] for _ in range(batch_size)]
    all_entropies: List[List[float]] = [[] for _ in range(batch_size)]
    for score in scores:
        entropy = _entropy_from_logits(score).detach().cpu().tolist()
        for i in range(batch_size):
            all_entropies[i].append(entropy[i])
    return all_entropies


def generate_traces_batched(
    prompt_records: Iterable[Dict],
    model,
    tokenizer,
    model_config: Dict,
    task_config: Dict,
    output_path: str,
    batch_size: int = 2,
    include_entropy: bool = False,
) -> int:
    """Generate traces in batches for better GPU utilization.

    Semantically equivalent to :func:`generate_traces` but packs multiple
    prompts into each ``model.generate()`` call.  Default *batch_size* is 2
    because entropy collection stores ``(batch * seq_len * vocab)`` floats
    in memory when enabled.
    """
    import torch
    try:
        from tqdm.auto import tqdm
    except ImportError:
        def tqdm(*args, **kwargs):
            class DummyPbar:
                def update(self, *a, **k): pass
                def close(self): pass
            return DummyPbar()

    records = list(prompt_records)
    if not records:
        return 0

    count = 0
    total = len(records)
    device = getattr(model, "device", None) or next(model.parameters()).device
    pad_id = tokenizer.pad_token_id

    pbar = tqdm(total=total, desc="Generating traces")
    for batch_start in range(0, total, batch_size):
        batch_records = records[batch_start : batch_start + batch_size]
        actual_batch_size = len(batch_records)

        # Render prompts
        batch_prompts = [
            render_prompt(rec["question"], tokenizer, model_config, task_config)
            for rec in batch_records
        ]

        # Tokenize individually for clean prompt_token_ids (no padding)
        prompt_token_ids_list = [
            tokenizer(p, add_special_tokens=False)["input_ids"]
            for p in batch_prompts
        ]

        # Tokenize as batch with left padding for generation
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        max_input_len = inputs["input_ids"].shape[1]

        kwargs = generation_kwargs(model_config)
        kwargs.update(
            {
                "return_dict_in_generate": True,
                "output_scores": include_entropy,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
        )
        with torch.no_grad():
            output = model.generate(**inputs, **kwargs)

        if include_entropy:
            batch_entropies = per_token_entropy_batch(
                list(getattr(output, "scores", []) or []),
                actual_batch_size,
            )
        else:
            batch_entropies = [[] for _ in range(actual_batch_size)]

        for i, rec in enumerate(batch_records):
            gen_tokens = output.sequences[i][max_input_len:].detach().cpu().tolist()

            # Strip trailing pad tokens added for batch alignment
            while gen_tokens and gen_tokens[-1] == pad_id:
                gen_tokens.pop()

            trace_text = repair_tokenizer_artifacts(
                tokenizer.decode(gen_tokens, skip_special_tokens=False)
            )

            trace_record = {
                "id": "{}_math_{}".format(
                    model_config["short_name"], rec["id"].split("_")[-1]
                ),
                "model_name": model_config["short_name"],
                "model_family": model_config.get("model_family"),
                "prompt_id": rec.get("id"),
                "prompt_source": rec.get("source"),
                "question": rec["question"],
                "ground_truth_answer": rec["ground_truth_answer"],
                "prompt_token_ids": prompt_token_ids_list[i],
                "full_trace_text": trace_text,
                "full_trace_token_ids": gen_tokens,
                "full_trace_token_char_offsets": token_char_offsets(
                    tokenizer, gen_tokens, trace_text
                ),
            }
            if include_entropy:
                trace_record["per_token_entropy"] = batch_entropies[i][: len(gen_tokens)]
            append_jsonl(output_path, trace_record)
            count += 1

        pbar.update(actual_batch_size)

        del output
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pbar.close()
    return count
