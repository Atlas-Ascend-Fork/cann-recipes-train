# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Load checkpoint configurations also supported by the rollout backend."""

from transformers import AutoConfig, PretrainedConfig


def _normalize_glm5_next_gate(config_dict):
    linear = (config_dict.get("text_config") or config_dict).get("linear_attn_config") or {}
    # Older checkpoints encode sigmoid gates bounded by -5 as safe_gate=True.
    # Use gate_lower_bound to keep training and inference on the same formula.
    if "safe_gate" in linear and "gate_lower_bound" not in linear:
        linear["gate_lower_bound"] = -5.0 if linear["safe_gate"] else None


def load_hf_config(path, **kwargs):
    config_dict, _ = PretrainedConfig.get_config_dict(path, **kwargs)
    if config_dict.get("model_type") == "glm5_next":
        try:
            from transformers import Glm5NextConfig
        except ImportError:
            # The Ascend image uses a Transformers release without this schema.
            from vllm.transformers_utils.configs.glm5_next import Glm5NextConfig

        _normalize_glm5_next_gate(config_dict)
        return Glm5NextConfig.from_dict(config_dict)
    return AutoConfig.from_pretrained(path, **kwargs)


def vllm_model_config_overrides(path, overrides):
    """Translate legacy checkpoint fields while preserving explicit server overrides."""
    config_dict, _ = PretrainedConfig.get_config_dict(path)
    if config_dict.get("model_type") != "glm5_next":
        return overrides
    values = dict(overrides or {})
    text = config_dict.get("text_config") or config_dict
    text_override = values.get("text_config", {})
    linear = {**(text.get("linear_attn_config") or {}), **(text_override.get("linear_attn_config") or {})}
    if not linear:
        return overrides
    _normalize_glm5_next_gate({"linear_attn_config": linear})
    values["text_config"] = {
        "linear_lower_bound": linear.get("gate_lower_bound"),
        **text_override,
        "linear_attn_config": linear,
    }
    return values
