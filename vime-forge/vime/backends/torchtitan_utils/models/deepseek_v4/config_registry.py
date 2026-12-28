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

"""VIME-owned DeepSeek-V4 recipes."""

from dataclasses import replace

from torchtitan.components.optimizer import LRSchedulersContainer
from torchtitan.config import OverrideConfig
from torchtitan.distributed.activation_checkpoint import FullAC
from torchtitan_npu.config.configs import (
    ExtensionConfig,
    KVNormQuantizationConfig,
    ParallelismConfig,
    QuantizationExtensionConfig,
    TrainingConfig,
)
from torchtitan_npu.extensions.torchtitan.components.checkpoint import CheckpointManager
from torchtitan_npu.extensions.torchtitan.trainer import TrainerEx
from torchtitan_npu.models.deepseek_v4 import model_registry
from torchtitan_npu.models.deepseek_v4 import _deepseek_v4_flash
from torchtitan_npu.models.deepseek_v4.config_registry import _dsv4_optimizer_config


_VIME_OVERRIDES = [
    "torchtitan_npu.override.common.rms_norm.asc",
    "torchtitan_npu.override.common.rope.asc_partial",
    "torchtitan_npu.override.common.swiglu_group.asc",
    "torchtitan_npu.override.common.swiglu_group.asc_shared_experts",
    "torchtitan_npu.override.deepseek_v4.sparse_attn.asc",
    "torchtitan_npu.override.deepseek_v4.compressor.asc",
    "torchtitan_npu.override.deepseek_v4.lightning_indexer.asc",
    "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_pre",
    "torchtitan_npu.override.deepseek_v4.mhc.asc_hc_post",
    "torchtitan_npu.override.common.token_dispatcher.asc_deepep",
    "torchtitan_npu.override.common.optimizer.swap_optimizer",
]

# Keep the four projections validated by the known 32/64/128-way FSDP layouts.  This is a
# temporary fixed list because config_registry is evaluated before the runtime
# world size and effective FSDP shard degree are known.  Remove this workaround
# once torchtitan-npu selects pre-quantization FQNs from the actual local shape.
_DSV4_PREQUANTIZE_FQNS = [
    ".attention.wq_b",
    ".attention.wo_a",
    ".attention.indexer.wq_b",
    ".moe.routed_experts.inner_experts",
]


def _vime_rl_config(model_spec, *, lr: float = 1e-6, **config_kwargs) -> TrainerEx.Config:
    quantization = QuantizationExtensionConfig(
        enable_quantized_training=True,
        recipe="all_block_fp8",
        enable_fsdp_prequantize=True,
        fsdp_prequantize_dtype="fp8",
        fsdp_prequantize_fqns=list(_DSV4_PREQUANTIZE_FQNS),
        li_quantization="fp8",
        kv_norm_quantization=KVNormQuantizationConfig(
            format="mxfp8",
            block_size=64,
            fqns=[".attention.kv_norm", ".attention.compressor.norm"],
        ),
    )
    return TrainerEx.Config(
        **config_kwargs,
        model_spec=model_spec,
        extension=ExtensionConfig(quantization=quantization),
        optimizer=replace(_dsv4_optimizer_config(model_spec, lr=lr), name="Muon"),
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
            # VIME owns save scheduling and only calls the manager on selected
            # rollouts. Avoid filtering those calls a second time.
            interval=1,
            initial_load_in_hf=True,
            initial_load_model_only=True,
        ),
    )


def _derived_spec(*, n_layers: int, num_experts: int, compress_ratios: tuple[int, ...], num_mtp_layers: int = 0):
    """Derive a small RL model while preserving upstream ModelSpec hooks.

    The private upstream builder is used only as a config factory: it creates
    every nested router/expert config consistently for the requested expert
    count. The resulting ModelSpec hooks still come from the public registry.
    """
    if len(compress_ratios) != n_layers:
        raise ValueError("compress_ratios must contain one entry per DSV4 layer")
    spec = model_registry("deepseek_v4_flash", num_mtp_layers=num_mtp_layers, moe_comm_backend="deepep")
    model = _deepseek_v4_flash(
        num_experts=num_experts,
        num_mtp_layers=num_mtp_layers,
        moe_comm_backend="deepep",
    )
    model = replace(
        model,
        n_layers=n_layers,
        # Keep the upstream list container: TorchTitan's config traversal
        # descends into lists, so per-layer NPU overrides remain discoverable.
        layers=model.layers[:n_layers],
        compress_ratios=compress_ratios,
    )
    flavor = f"vime_dsv4_flash_{n_layers}layers_{num_experts}experts"
    if num_mtp_layers:
        flavor += "_mtp"
    return replace(spec, model=model, flavor=flavor)


def vime_dsv4_flash_43layers_16experts_fa_mxfp8() -> TrainerEx.Config:
    """43-layer 16-expert recipe with block-FP8 weights, MXFP8 KV fake quantization and FP8 LI."""
    return _vime_rl_config(
        _derived_spec(n_layers=43, num_experts=16, compress_ratios=(1, 1, 4) + 20 * (128, 4)),
    )


def vime_dsv4_flash_4layers_256experts_fa_mxfp8() -> TrainerEx.Config:
    """Four-layer RL recipe with block-FP8 weights, MXFP8 KV fake quantization and FP8 LI."""
    return _vime_rl_config(
        _derived_spec(n_layers=4, num_experts=256, compress_ratios=(1, 1, 4, 128)),
    )


def vime_dsv4_flash_43layers_256experts_fa_mxfp8() -> TrainerEx.Config:
    """43-layer RL recipe with block-FP8 weights, MXFP8 KV fake quantization and FP8 LI."""
    return _vime_rl_config(
        _derived_spec(n_layers=43, num_experts=256, compress_ratios=(1, 1, 4) + 20 * (128, 4)),
    )


# DSV4 reads gradient isolation from config.loss. VIME computes and weights the MTP loss.
def vime_dsv4_flash_3layers_256experts_mtp_fa_mxfp8() -> TrainerEx.Config:
    """Three-layer DSV4 flash recipe with one model-side MTP module. MXFP8 KV fake quantization and FP8 LI."""
    from torchtitan_npu.models.deepseek_v4.mtp import MTPChunkedLossWrapper

    return _vime_rl_config(
        _derived_spec(
            n_layers=3,
            num_experts=256,
            compress_ratios=(1, 1, 4),
            num_mtp_layers=1,
        ),
        loss=MTPChunkedLossWrapper.Config(mtp_isolate_gradients=True),
    )


def vime_dsv4_flash_43layers_256experts_mtp_fa_mxfp8() -> TrainerEx.Config:
    """43-layer DSV4 flash recipe with one model-side MTP module. MXFP8 KV fake quantization and FP8 LI."""
    from torchtitan_npu.models.deepseek_v4.mtp import MTPChunkedLossWrapper

    return _vime_rl_config(
        _derived_spec(
            n_layers=43,
            num_experts=256,
            compress_ratios=(1, 1, 4) + 20 * (128, 4),
            num_mtp_layers=1,
        ),
        loss=MTPChunkedLossWrapper.Config(mtp_isolate_gradients=True),
    )
