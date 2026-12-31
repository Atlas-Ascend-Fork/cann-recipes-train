"""Hugging Face checkpoint configuration loading helpers."""

import json
import os

import torch

# Matches TorchTitan-NPU's DeepSeek-V4.1 build_image_token_layout.
DSV41_IMAGE_TOKEN_ID_OFFSET = 16


def config_field(config, name: str):
    """Read a field from an HF config object or a plain dict."""
    value = getattr(config, name, None)
    if value is None and isinstance(config, dict):
        value = config.get(name)
    return value


def resolve_dsv41_image_config(hf_config) -> tuple[int, int]:
    """Resolve the vocabulary size and image placeholder shared by rollout and training."""
    text = config_field(hf_config, "text_config")
    vocab_size = config_field(hf_config, "vocab_size")
    if vocab_size is None:
        vocab_size = config_field(text, "vocab_size")
    if vocab_size is None:
        raise ValueError("DeepSeek-V4.1 requires vocab_size in the checkpoint config or text_config.")
    vocab_size = int(vocab_size)
    image_id = vocab_size - DSV41_IMAGE_TOKEN_ID_OFFSET
    if image_id < 0:
        raise ValueError(f"vocab_size={vocab_size} is too small for the reserved image token.")

    for node in (hf_config, text, config_field(hf_config, "vision_config")):
        published = config_field(node, "image_token_id")
        if published is not None and int(published) != image_id:
            raise ValueError(
                f"DeepSeek-V4.1 checkpoint declares image_token_id={published}, "
                f"expected vocab_size - {DSV41_IMAGE_TOKEN_ID_OFFSET} = {image_id}."
            )
    return vocab_size, image_id


def load_hf_config(checkpoint_path):
    """Load HF config, falling back to local metadata for unknown architectures."""
    try:
        from transformers import AutoConfig

        return AutoConfig.from_pretrained(checkpoint_path, trust_remote_code=True)
    except (ValueError, KeyError):
        config_path = os.path.join(checkpoint_path, "config.json")
        with open(config_path, encoding="utf-8") as f:
            config_dict = json.load(f)

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}

        def fix_dtype(config):
            if "torch_dtype" in config:
                config["torch_dtype"] = dtype_map.get(config["torch_dtype"], config["torch_dtype"])
            if "dtype" in config:
                config["dtype"] = dtype_map.get(config["dtype"], config["dtype"])

        fix_dtype(config_dict)
        config = type("HFConfig", (), config_dict)()
        if "text_config" in config_dict:
            fix_dtype(config_dict["text_config"])
            config.text_config = type("TextConfig", (), config_dict["text_config"])()
        return config
