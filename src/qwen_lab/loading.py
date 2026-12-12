"""Load only the language model and fail on incomplete pretrained weights."""
import torch

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"


def select_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("This starter supports CPU and CUDA only.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in this PyTorch installation.")
    return device


def select_dtype(value: str, device: torch.device) -> torch.dtype:
    if value == "auto":
        if device.type == "cpu":
            value = "float32"
        else:
            with torch.cuda.device(device):
                value = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    return getattr(torch, value)


def load_model(model_id: str, revision: str, device: torch.device,
               dtype: torch.dtype, attention: str):
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

    config = AutoConfig.from_pretrained(model_id, revision=revision)
    text_config = config.get_text_config()
    if text_config.model_type != "qwen3_5_text":
        raise ValueError("Expected a Qwen 3.5 text configuration.")
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        model_id, revision=revision, config=text_config, dtype=dtype,
        device_map={"": str(device)}, attn_implementation=attention,
        output_loading_info=True,
    )
    missing = list(info.get("missing_keys", []))
    # A tied output head may not have a separate tensor in the checkpoint.
    if model.lm_head.weight is model.model.embed_tokens.weight:
        missing = [key for key in missing if key != "lm_head.weight"]
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Pretrained text weights did not load completely: {info}")
    unexpected = [key for key in info.get("unexpected_keys", [])
                  if not key.startswith(("mtp.", "model.visual.", "visual."))]
    if unexpected:
        raise RuntimeError(f"Unexpected checkpoint tensors: {unexpected}")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    return model.eval(), tokenizer


def encode(tokenizer, text: str, device: torch.device, chat: bool = False):
    if chat:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if ids.shape[1] == 0:
        raise ValueError("The prompt must contain at least one token.")
    return ids.to(device)
