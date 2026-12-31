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

"""Build DeepSeek-V4.1 visual patch tensors and token layouts for packed RL inputs."""

import torch

from vime.utils.hf_config import resolve_dsv41_image_config

from ...multimodal import (
    VisionModelKwargs,
    as_image_grid,
    iter_sample_inputs,
    pad_patch_items,
    split_patches,
)

# Accept current processor output and field aliases in historical rollout dumps.
_PATCH_KEYS = ("pixel_values", "patches", "image_patches")
_GRID_KEYS = ("image_grid", "grid_hw", "image_grid_hw", "image_grids")
_VIDEO_KEYS = ("pixel_values_videos", "video_grid", "video_grid_hw", "video_grid_thw")


def bind(model, *, hf_config, args):
    """Bind the vision recipe's translator to the model and checkpoint geometry."""
    encoder = getattr(model, "vision_encoder", None)
    if encoder is None:
        raise ValueError(
            "The DeepSeek-V4.1 vision translator was attached to a model with no "
            "vision_encoder"
        )
    vocab_size, image_token_id = resolve_dsv41_image_config(hf_config)
    _check_model_vocab_size(model, vocab_size)
    downsample_ratio = int(encoder.aligner.downsample_ratio)
    patch_dim = int(encoder.patch_embed.proj.in_features)

    def translate(samples, packed_ids, position_ids) -> dict:
        kwargs = build_vision_model_kwargs(
            samples,
            packed_ids,
            position_ids,
            image_token_id=image_token_id,
            vocab_size=vocab_size,
            downsample_ratio=downsample_ratio,
            patch_dim=patch_dim,
        )
        return {**kwargs.item_indexed, **kwargs.token_indexed}

    return translate


def _select_input(inputs, aliases):
    return next((inputs[key] for key in aliases if inputs.get(key) is not None), None)


def _check_model_vocab_size(model, vocab_size: int) -> None:
    """A padded vocabulary would shift the placeholder onto a text token."""
    built = getattr(getattr(model, "lm_head", None), "out_features", None)
    if built is None:
        built = getattr(getattr(model, "tok_embeddings", None), "num_embeddings", None)
    if built is not None and int(built) != vocab_size:
        raise ValueError(
            f"The checkpoint config says vocab_size={vocab_size} but the built model has "
            f"{int(built)} rows. The image placeholder would map to the wrong token."
        )


def _as_grid(grid, sample_index: int) -> torch.Tensor:
    """Normalize one sample's grid to a CPU ``(n_items, 2)`` int64 tensor of raw patches."""
    if not isinstance(grid, torch.Tensor):
        grid = torch.as_tensor(grid)
    if grid.ndim in (1, 2) and grid.shape[-1] == 3:
        raise ValueError(f"Sample {sample_index}: DeepSeek-V4.1 expects (H, W), not Qwen's image_grid_thw.")
    grid = as_image_grid(grid, sample_index, grid_width=2)
    if not grid.numel():
        raise ValueError(f"Sample {sample_index} has vision inputs but no image grid rows.")
    if grid.min() < 1:
        raise ValueError(
            f"Sample {sample_index}: {_GRID_KEYS[0]!r} has a non-positive extent "
            f"({grid.tolist()}); every image must cover at least one patch."
        )
    return grid


def _patch_items(patches, grid_cpu: torch.Tensor, sample_index: int, *, patch_dim: int) -> list[torch.Tensor]:
    """Cut one sample's patch tensor into one ``(h*w, patch_dim)`` tensor per image."""
    if not isinstance(patches, torch.Tensor):
        raise ValueError(
            f"Sample {sample_index}: {_PATCH_KEYS[0]!r} must be a tensor, got {type(patches)!r}."
        )
    if not patches.is_floating_point():
        # PatchEmbed is a plain Linear (vision/encoder.py) with no rescale, so
        # raw 0-255 integers would reach the tower unnormalized without raising.
        raise ValueError(
            f"Sample {sample_index}: {_PATCH_KEYS[0]!r} has dtype {patches.dtype}, expected a "
            "float. DSv4.1 patches are mean/std normalized (vision/data.py); integer "
            "pixel values would be fed to the vision tower unscaled."
        )
    if patches.ndim not in (2, 3) or patches.shape[-1] != patch_dim:
        raise ValueError(
            f"Sample {sample_index}: {_PATCH_KEYS[0]!r} has shape {tuple(patches.shape)}, expected "
            f"(total_patches, {patch_dim}) or (n_items, max_patches, {patch_dim}); patch_dim is "
            "3 * patch_size**2 from the tower's PatchEmbed."
        )
    counts = [h * w for h, w in grid_cpu.tolist()]
    if patches.ndim == 2:
        return split_patches(patches, counts, sample_index)
    max_count = max(counts)
    if patches.shape[0] != len(counts) or patches.shape[1] < max_count:
        raise ValueError(
            f"Sample {sample_index}: {_PATCH_KEYS[0]!r} is {tuple(patches.shape)} but the grid "
            f"{grid_cpu.tolist()} needs {len(counts)} item(s) of up to {max_count} "
            "patches."
        )
    return [patches[index, :count] for index, count in enumerate(counts)]


def build_token_streams(
    packed_ids: torch.Tensor,
    grids_cpu: torch.Tensor,
    *,
    image_token_id: int,
    vocab_size: int,
    downsample_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(token_types, image_feature_indices)``, each ``(1, T)``.

    Forward-construct each image's layout with the model's own builder and write it at
    the next contiguous placeholder positions. ``feature_base`` accumulates in grid-row
    order because that is the order ``_scatter_visual_features`` concatenates features
    in (``model.py``).
    """
    from torchtitan_npu.models.deepseek_v4_1.vision.data import TEXT, build_image_token_layout

    packed_ids_cpu = packed_ids.detach().to(device="cpu", dtype=torch.long)
    if packed_ids_cpu.ndim != 1:
        raise ValueError(
            f"packed_ids must be the flat (T,) stream from build_packed_microbatch, got "
            f"{tuple(packed_ids.shape)}."
        )
    positions = torch.nonzero(packed_ids_cpu == image_token_id).flatten()

    total = packed_ids_cpu.numel()
    token_types = torch.full((total,), TEXT, dtype=torch.long)
    feature_indices = torch.full((total,), -1, dtype=torch.long)
    feature_base = 0
    cursor = 0
    for image_index, (height, width) in enumerate(grids_cpu.tolist()):
        _, types, feature_ids = build_image_token_layout(
            [(height, width)],
            span_start=0,
            vocab_size=vocab_size,
            downsample_ratio=downsample_ratio,
        )
        length = types.numel()
        if cursor + length > positions.numel():
            raise ValueError(
                f"The packed token stream has {positions.numel()} image placeholder token(s), "
                f"but its {len(grids_cpu)} image(s) need {cursor + length}."
            )
        start = int(positions[cursor])
        end = int(positions[cursor + length - 1])
        if end - start + 1 != length:
            raise ValueError(
                f"Image {image_index}: its {length} image placeholder token(s) are not "
                f"contiguous in the packed token stream (positions {start}..{end})."
            )
        span = slice(start, start + length)
        token_types[span] = types
        valid = feature_ids >= 0
        feature_indices[span] = torch.where(valid, feature_ids + feature_base, -1)
        feature_base += int(valid.sum())
        cursor += length
    if cursor != positions.numel():
        raise ValueError(
            f"The packed token stream has {positions.numel()} image placeholder token(s), "
            f"but its {len(grids_cpu)} image(s) need {cursor}."
        )
    return (
        token_types.unsqueeze(0).to(device=packed_ids.device),
        feature_indices.unsqueeze(0).to(device=packed_ids.device),
    )


def build_vision_model_kwargs(
    samples,
    packed_ids: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    image_token_id: int,
    vocab_size: int,
    downsample_ratio: int,
    patch_dim: int,
) -> VisionModelKwargs:
    """Translate one micro-batch's processor outputs into DeepSeek-V4.1 forward kwargs.

    ``samples`` is one dict (or None) per sample, in the order ``packed_ids`` was
    concatenated; that shared order ties the grid rows, the feature numbering and the
    placeholder runs into one sequence. ``position_ids`` is unused (no MRoPE), kept for
    the seam's uniform signature. A text-only micro-batch follows TorchTitan-NPU's
    vision SFT convention so every FSDP rank participates in the vision tower.
    """
    items: list[torch.Tensor] = []
    grids: list[torch.Tensor] = []
    for sample_index, mm_inputs in iter_sample_inputs(samples):
        if _select_input(mm_inputs, _VIDEO_KEYS) is not None:
            raise NotImplementedError(
                f"Sample {sample_index} carries video inputs ({_VIDEO_KEYS}): DeepSeek-V4.1's "
                "vision path is images only -- its token protocol and ImagePatchProcessor have "
                "no temporal axis (vision/data.py)."
            )
        patches = _select_input(mm_inputs, _PATCH_KEYS)
        grid = _select_input(mm_inputs, _GRID_KEYS)
        if patches is None or grid is None:
            raise ValueError(
                f"Sample {sample_index} has only one or neither of {_PATCH_KEYS} / {_GRID_KEYS}; "
                f"both are required, got keys {sorted(mm_inputs)}."
            )
        grid_cpu = _as_grid(grid, sample_index)
        items.extend(_patch_items(patches, grid_cpu, sample_index, patch_dim=patch_dim))
        grids.append(grid_cpu)

    if not items:
        from torchtitan_npu.models.deepseek_v4_1.vision.data import TEXT

        # Run the tower, but scatter no features into text embeddings.
        tokens = packed_ids.unsqueeze(0)
        return VisionModelKwargs(
            item_indexed={
                "pixel_values": tokens.new_zeros((1, 1, patch_dim), dtype=torch.bfloat16),
                "image_grid": tokens.new_ones((1, 2), dtype=torch.long),
            },
            token_indexed={
                "token_types": torch.full_like(tokens, TEXT, dtype=torch.long),
                "image_feature_indices": torch.full_like(tokens, -1, dtype=torch.long),
            },
        )

    pixel_values = pad_patch_items(items)
    grid_cpu = torch.cat(grids, dim=0)
    token_types, feature_indices = build_token_streams(
        packed_ids,
        grid_cpu,
        image_token_id=image_token_id,
        vocab_size=vocab_size,
        downsample_ratio=downsample_ratio,
    )
    return VisionModelKwargs(
        item_indexed={
            "pixel_values": pixel_values,
            # The tower reads the grid to host ints once per forward
            # (vision/encoder.py), so it travels with the patches.
            "image_grid": grid_cpu.to(device=pixel_values.device),
        },
        token_indexed={"token_types": token_types, "image_feature_indices": feature_indices},
    )
