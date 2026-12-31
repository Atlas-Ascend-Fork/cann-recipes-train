# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DeepSeek-V4 RoPE implementation aligned with vLLM Ascend.

The reference implementation in ``vllm_ascend.ops.rope_dsv4`` uses separate
DeepSeek/YaRN frequency groups for dense and compressed layers and interleaved
rotation. Here HF owns initialization of the non-persistent inverse frequencies;
cos/sin are computed only for requested positions. Rotation uses
``torch_npu.npu_rotary_mul`` on Ascend and a CPU reference path.
"""

from __future__ import annotations

__all__ = [
    "DeepSeekV4RotaryEmbedding",
    "apply_rotary",
    "slice_rope",
    "rope_sequence_dim",
    "expand_rope_for_hc",
]

from typing import Optional

import torch
import torch_npu  # type: ignore
from torch import nn
from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4RotaryEmbedding as _HFDeepseekV4RotaryEmbedding,
)


def _normalize_2d_frequency(
    frequency: torch.Tensor,
    *,
    batch: int,
    seq_len: int,
) -> torch.Tensor:
    if frequency.shape[0] != seq_len:
        raise ValueError(
            f"RoPE frequency sequence length {frequency.shape[0]} does not "
            f"match input sequence length {seq_len}"
        )
    return frequency.unsqueeze(0).expand(batch, -1, -1)


def _normalize_3d_frequency(
    frequency: torch.Tensor,
    *,
    batch: int,
    seq_len: int,
) -> torch.Tensor:
    if frequency.shape[0] == 1 and batch != 1 and frequency.shape[1] == seq_len:
        return frequency.expand(batch, -1, -1)
    if frequency.shape[:2] != (batch, seq_len):
        raise ValueError(
            f"Expected per-batch RoPE frequencies [{batch}, {seq_len}, R], "
            f"got {tuple(frequency.shape)}"
        )
    return frequency


def _as_batch_sequence_frequency(
    frequency: torch.Tensor,
    *,
    batch: int,
    seq_len: int,
    rotary_dim: int,
) -> torch.Tensor:
    """Normalize [S,R], [B,S,R], [S,1,1,R], or vLLM cache [B,S,1,1,R] frequencies."""
    rope_sequence_dim(frequency)
    if frequency.shape[-1] != rotary_dim:
        raise ValueError(
            f"RoPE frequency dimension {frequency.shape[-1]} does not match "
            f"rotary dimension {rotary_dim}"
        )
    if frequency.ndim in (4, 5):
        singleton_dim = frequency.ndim - 3
        frequency = frequency.squeeze(singleton_dim).squeeze(singleton_dim)
    normalizer = {
        2: _normalize_2d_frequency,
        3: _normalize_3d_frequency,
    }.get(frequency.ndim)
    if normalizer is None:
        raise ValueError(f"Unsupported RoPE frequency shape {tuple(frequency.shape)}")
    return normalizer(frequency, batch=batch, seq_len=seq_len)


def rope_sequence_dim(freq: torch.Tensor) -> int:
    if freq.ndim == 2:
        return 0
    if freq.ndim == 3:
        return 1
    if freq.ndim in (4, 5) and freq.shape[-3:-1] == (1, 1):
        return freq.ndim - 4
    raise ValueError(f"Unsupported RoPE shape {tuple(freq.shape)}")


def slice_rope(
    frequency: torch.Tensor,
    start: int,
    end: Optional[int] = None,
) -> torch.Tensor:
    """Slice the sequence axis for shared and per-batch frequency tables."""
    if rope_sequence_dim(frequency) == 0:
        return frequency[start:end]
    return frequency[:, start:end]


def expand_rope_for_hc(freq: torch.Tensor, hc_mult: int) -> torch.Tensor:
    if rope_sequence_dim(freq) == 0 or freq.size(0) == 1:
        return freq
    return freq.repeat_interleave(hc_mult, dim=0)


def _apply_rotary_reference(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Reference interleaved rotation used when no Ascend kernel is present."""
    if x.ndim not in (3, 4):
        raise ValueError(f"DeepSeek-V4 RoPE expects a 3-D or 4-D tensor, got {x.ndim}")
    rotary_dim = cos.shape[-1]
    if rotary_dim > x.shape[-1] or rotary_dim % 2:
        raise ValueError(
            f"RoPE dimension must be even and no larger than x's last dimension; "
            f"got rotary_dim={rotary_dim}, x.shape={tuple(x.shape)}"
        )
    batch, seq_len = x.shape[:2]
    cos = _as_batch_sequence_frequency(cos, batch=batch, seq_len=seq_len, rotary_dim=rotary_dim)
    sin = _as_batch_sequence_frequency(sin, batch=batch, seq_len=seq_len, rotary_dim=rotary_dim)
    if x.ndim == 4:
        cos = cos.unsqueeze(2)
        sin = sin.unsqueeze(2)
    x_rope, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    x_pairs = x_rope.reshape(*x_rope.shape[:-1], -1, 2)
    rotated = torch.stack((-x_pairs[..., 1], x_pairs[..., 0]), dim=-1).flatten(-2)
    return torch.cat([x_rope * cos + rotated * sin, x_pass], dim=-1).to(
        dtype=x.dtype
    )


def _apply_rotary_npu(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply Ascend's interleaved rotary kernel to batch-major tensors."""
    if x.ndim not in (3, 4):
        raise ValueError(f"DeepSeek-V4 NPU RoPE expects a 3-D or 4-D tensor, got {x.ndim}")
    dtype = x.dtype
    batch, seq_len = x.shape[:2]
    rotary_dim = cos.shape[-1]
    frequencies_cos = _as_batch_sequence_frequency(cos, batch=batch, seq_len=seq_len, rotary_dim=rotary_dim)
    frequencies_sin = _as_batch_sequence_frequency(sin, batch=batch, seq_len=seq_len, rotary_dim=rotary_dim)
    heads = x.shape[2] if x.ndim == 4 else 1
    x_rope = x[..., :rotary_dim]
    x_kernel = x_rope.reshape(batch * seq_len, heads, 1, rotary_dim).float()
    cos_kernel = frequencies_cos.reshape(batch * seq_len, 1, 1, rotary_dim).float()
    sin_kernel = frequencies_sin.reshape(batch * seq_len, 1, 1, rotary_dim).float()
    y = torch_npu.npu_rotary_mul(x_kernel, cos_kernel, sin_kernel, rotary_mode="interleave")
    y = y.reshape(batch, seq_len, heads, rotary_dim)
    if x.ndim == 3:
        y = y.squeeze(2)
    y = y.to(dtype)
    if rotary_dim == x.shape[-1]:
        return y
    return torch.cat([y, x[..., rotary_dim:]], dim=-1)


def apply_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply vLLM Ascend's interleaved RoPE, dispatching on the tensor device."""
    if inverse:
        sin = -sin
    if x.device.type == "npu":
        return _apply_rotary_npu(x, cos, sin)
    else:
        return _apply_rotary_reference(x, cos, sin)


def _extract_main_rope_parameters(config):
    nested = getattr(config, "rope_parameters", None)
    if nested and any(isinstance(v, dict) for v in nested.values()):
        return dict(nested["main"])
    flat = getattr(config, "rope_scaling", None) or nested
    if not isinstance(flat, dict) or not flat:
        raise ValueError("DSpark requires nested rope_parameters or a flat rope_scaling dict")
    main = dict(flat)
    main.setdefault("rope_type", main.pop("type", "default"))
    return main


def _ensure_main_rope_metadata(config, main):
    # HF reads these values from the group, while V4.1 can store them at the top level.
    main.setdefault("rope_theta", getattr(config, "rope_theta", 10000.0))
    if "partial_rotary_factor" not in main:
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        main["partial_rotary_factor"] = getattr(config, "qk_rope_head_dim", 64) / head_dim


def _normalize_model_type_rope(config, main):
    if config.model_type == "deepseek_v41":
        # V4.1 DSpark uses sliding-window attention with plain RoPE.
        return {
            "rope_type": "default",
            "rope_theta": main["rope_theta"],
            "partial_rotary_factor": main["partial_rotary_factor"],
        }
    return main


def _normalize_rope_config(config):
    """Give the HF frequency provider only the draft's default RoPE group."""
    import copy as _copy

    main = _extract_main_rope_parameters(config)
    _ensure_main_rope_metadata(config, main)
    main = _normalize_model_type_rope(config, main)
    normalized = _copy.copy(config)
    normalized.rope_parameters = {"main": main}
    return normalized


class DeepSeekV4RotaryEmbedding(nn.Module):
    """Provide the shared default cos/sin table using HF V4 frequencies."""

    def __init__(self, config):
        super().__init__()
        config = _normalize_rope_config(config)
        self.frequency_provider = _HFDeepseekV4RotaryEmbedding(config)
        self.rope_head_dim = int(getattr(config, "qk_rope_head_dim", 64))
        rope_parameters = getattr(config, "rope_parameters", None) or {}
        if isinstance(rope_parameters, dict) and isinstance(
            rope_parameters.get("main"), dict
        ):
            rope_parameters = rope_parameters["main"]
        if not isinstance(rope_parameters, dict) or not rope_parameters:
            # Older DeepSeek-V4 checkpoints expose the same fields under the
            # Transformers ``rope_scaling`` name.  vLLM normalizes this into
            # ``rope_parameters`` before constructing ComplexExpRotaryEmbedding.
            rope_parameters = dict(getattr(config, "rope_scaling", {}) or {})
        self.factor = float(rope_parameters.get("factor", 1.0))
        self.beta_fast = float(rope_parameters.get("beta_fast", 32))
        self.beta_slow = float(rope_parameters.get("beta_slow", 1))
        self.original_seq_len = int(
            rope_parameters.get(
                "original_max_position_embeddings",
                getattr(config, "max_position_embeddings", 2048),
            )
        )
        self.max_position_embeddings = max(1, int(self.original_seq_len * self.factor))
        self.rope_theta = float(config.rope_parameters["main"]["rope_theta"])
        self._output_dtype = torch.float32

    @torch.no_grad()
    def forward(
        self,
        position_ids: torch.LongTensor,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        output_dtype = self._output_dtype if dtype is None else dtype
        device = position_ids.device if device is None else device
        positions = position_ids.to(device=device, dtype=torch.long)
        min_position = int(positions.min().item()) if positions.numel() else 0
        if min_position < -self.max_position_embeddings:
            raise IndexError("RoPE negative position exceeds cache length")
        if min_position < 0:
            positions = torch.where(
                positions < 0,
                positions + self.max_position_embeddings,
                positions,
            )
        inv_freq = self.frequency_provider.main_inv_freq.to(device=device)
        scaling = self.frequency_provider.main_attention_scaling
        angles = positions.float().unsqueeze(-1) * inv_freq
        return (
            (angles.cos() * scaling).repeat_interleave(2, dim=-1).to(
                dtype=output_dtype
            ),
            (angles.sin() * scaling).repeat_interleave(2, dim=-1).to(
                dtype=output_dtype
            ),
        )

    def _apply(self, fn, recurse=True):
        # Preserve table output dtype without rounding the underlying frequencies.
        frequency = self.frequency_provider.main_inv_freq
        self._output_dtype = fn(
            torch.empty(0, device=frequency.device, dtype=self._output_dtype)
        ).dtype

        def keep_frequency_fp32(tensor):
            converted = fn(tensor)
            if converted.dtype != torch.float32:
                if tensor.is_meta:
                    return converted.float()
                return tensor.to(device=converted.device, dtype=torch.float32)
            return converted

        return super()._apply(keep_frequency_fp32, recurse=recurse)
