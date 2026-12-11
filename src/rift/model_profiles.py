from typing import Dict, List

from .config import model_load_path


def load_tokenizer(model_config: Dict):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_load_path(model_config),
        trust_remote_code=bool(model_config.get("trust_remote_code", True)),
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def load_model(model_config: Dict, device_map: str = "auto"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_load_path(model_config),
        device_map=device_map,
        torch_dtype="auto",
        trust_remote_code=bool(model_config.get("trust_remote_code", True)),
    )
    model.eval()
    return model


def generation_kwargs(model_config: Dict) -> Dict:
    generation = dict(model_config["generation"])
    return {key: value for key, value in generation.items() if value is not None}


def build_messages(question: str, model_config: Dict, task_config: Dict) -> List[Dict[str, str]]:
    content = "{}\n\nQuestion:\n{}".format(task_config["user_suffix"], question).strip()
    if model_config["system_prompt"].get("enabled"):
        return [
            {"role": "system", "content": model_config["system_prompt"].get("content") or ""},
            {"role": "user", "content": content},
        ]
    return [{"role": "user", "content": content}]


def render_prompt(question: str, tokenizer, model_config: Dict, task_config: Dict) -> str:
    messages = build_messages(question, model_config, task_config)
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    thinking = model_config.get("thinking_mode", {})
    if thinking.get("method") == "enable_thinking_true":
        kwargs["enable_thinking"] = True
    try:
        prompt = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        prompt = tokenizer.apply_chat_template(messages, **kwargs)
    force_prefill = model_config.get("prompt_policy", {}).get("force_prefill")
    if force_prefill and not prompt.endswith(force_prefill):
        prompt += force_prefill
    return prompt
