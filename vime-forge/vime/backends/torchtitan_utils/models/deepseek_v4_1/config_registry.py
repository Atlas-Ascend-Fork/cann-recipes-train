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

"""VIME DeepSeek-V4.1 text and vision RL recipes."""

import os
from dataclasses import replace

from torchtitan.components.checkpoint import CheckpointManager
from torchtitan.components.optimizer import LRSchedulersContainer
from torchtitan.config import OverrideConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan.trainer import Trainer
from torchtitan_npu.models.deepseek_v4_1 import _ENGRAM_V41_FLASH_GEOMETRY, _attach_engram, model_registry
from torchtitan_npu.models.deepseek_v4_1.config_registry import EngramTableParamGroupConfig, _v41_optimizer_config
from torchtitan_npu.models.deepseek_v4_1.parallelize import parallelize_deepseek_v4_1

from ...multimodal import vision_recipe
from . import vision_inputs


_VIME_OVERRIDES = [
    "torchtitan_npu.override.common.rms_norm.asc",
    "torchtitan_npu.override.common.rope.asc_partial",
    "torchtitan_npu.override.common.swiglu_group.asc",
    "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
    "torchtitan_npu.override.deepseek_v4_1.sparse_attn.asc",
    "torchtitan_npu.override.deepseek_v4_1.lightning_indexer.asc",
    "torchtitan_npu.override.deepseek_v4_1.compressor.asc",
    "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_premix",
    "torchtitan_npu.override.deepseek_v4_1.mhc.asc_hc_post",
    "torchtitan_npu.override.common.token_dispatcher.asc_deepep",
    "torchtitan_npu.override.common.optimizer.swap_optimizer",
]


def _parallelize_vime_dsv41(model, **kwargs):
    """Validate V4.1's CP backend contract at the model recipe boundary."""
    parallelism = kwargs["parallelism"]
    cp_degree = int(parallelism.context_parallel_degree)
    if cp_degree > 1 and parallelism.spmd_backend != "spmd_types":
        raise ValueError("VIME DeepSeek V4.1 CP requires spmd_types")
    return parallelize_deepseek_v4_1(model, **kwargs)


def _no_engram_spec(flavor: str):
    spec = model_registry(flavor, moe_comm_backend="deepep")
    for layer in spec.model.layers:
        layer.engram = None
    return replace(spec, parallelize_fn=_parallelize_vime_dsv41)


def _vime_rl_config(model_spec) -> Trainer.Config:
    return Trainer.Config(
        model_spec=model_spec,
        optimizer=replace(_v41_optimizer_config(model_spec), name="Muon"),
        lr_scheduler=LRSchedulersContainer.Config(
            warmup_steps=0,
            decay_type="linear",
            min_lr_factor=1.0,
        ),
        training=TrainingConfig(
            max_norm=1.0,
            dtype="float32",
            mixed_precision_param="bfloat16",
            mixed_precision_reduce="float32",
            seq_len=4096,
            local_batch_size=1,
            disable_cuda_graphs=True,
            enable_cpu_offload=False,
        ),
        parallelism=ParallelismConfig(
            spmd_backend="partial_dtensor",
            context_parallel_load_balancer=None,
        ),
        activation_checkpoint=FullAC.Config(),
        override=OverrideConfig(imports=list(_VIME_OVERRIDES)),
        checkpoint=CheckpointManager.Config(
            enable=True,
            interval=1,
            initial_load_in_hf=True,
            initial_load_model_only=True,
        ),
    )


def vime_dsv41_flash_text() -> Trainer.Config:
    """Full V4.1 text model, with Engram removed for the first VIME phase."""
    return _vime_rl_config(_no_engram_spec("deepseek_v4_1_flash_text"))


def _frozen_engram_rl_config(spec) -> Trainer.Config:
    spec = replace(spec, parallelize_fn=_parallelize_vime_dsv41)
    config = _vime_rl_config(spec)
    # 4096 packed tokens per rank, 24 N-gram heads per token in the Flash recipe.
    config.override.imports.append((
        "torchtitan_npu.override.deepseek_v4_1.engram.host_offload_mxfp8",
        {"num_max_tokens_per_rank": int(os.environ.get("ENGRAM_MAX_TOKENS_PER_RANK", 98_304))},
    ))
    # The native optimizer rejects a named group containing only frozen parameters.
    config.optimizer.param_groups = [
        group for group in config.optimizer.param_groups if not isinstance(group, EngramTableParamGroupConfig)
    ]
    return config


def vime_dsv41_flash_40layers_384experts_text_engram() -> Trainer.Config:
    """Native text model with frozen MXFP8 Host tables and trainable dense gate weights."""
    return _frozen_engram_rl_config(model_registry("deepseek_v4_1_flash_text", moe_comm_backend="deepep"))


# Keep existing launch configurations working.
vime_dsv41_flash_text_engram = vime_dsv41_flash_40layers_384experts_text_engram


def vime_dsv41_flash_40layers_16experts_text_engram_1of16() -> Trainer.Config:
    """16-expert Flash checkpoint with one million base rows per Engram hash head."""
    spec = model_registry("deepseek_v4_1_flash_40layers_16experts_text", moe_comm_backend="deepep")
    geometry = replace(_ENGRAM_V41_FLASH_GEOMETRY, vocab_size_per_ngram=(1_000_000,) * 3)
    _attach_engram(spec.model, geometry)
    return _frozen_engram_rl_config(spec)


def vime_dsv41_flash_40layers_16experts_text() -> Trainer.Config:
    """16-expert text fixture, with the same no-Engram and Indexer contract."""
    return _vime_rl_config(_no_engram_spec("deepseek_v4_1_flash_40layers_16experts_text"))


@vision_recipe(vision_inputs.bind)
def vime_dsv41_flash_40layers_16experts_vl() -> Trainer.Config:
    """16-expert Flash fixture with its vision tower, sized for single-node runs."""
    return _vime_rl_config(_no_engram_spec("deepseek_v4_1_flash_40layers_16experts_vision"))


def vime_dsv41_flash_40layers_24experts_text() -> Trainer.Config:
    """40-layer Flash fixture with 24 routed experts."""
    return _vime_rl_config(_no_engram_spec("deepseek_v4_1_flash_40layers_24experts_text"))


@vision_recipe(vision_inputs.bind)
def vime_dsv41_flash_vl() -> Trainer.Config:
    """Flash recipe with its vision tower and image-aware MoE routing."""
    return _vime_rl_config(_no_engram_spec("deepseek_v4_1_flash"))
