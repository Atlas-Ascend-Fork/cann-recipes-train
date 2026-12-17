# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Place lazily initialized optimizer state in the training TMS pool."""

from functools import wraps

from torch.optim import Adam, AdamW


def _track_adam_state(optimizer, region):
    init_group = optimizer._init_group

    @wraps(init_group)
    def init_group_with_tms(group, *args, **kwargs):
        if any(param.grad is not None and not optimizer.state.get(param) for param in group["params"]):
            with region(tag="training", enable_cpu_backup=True):
                return init_group(group, *args, **kwargs)
        return init_group(group, *args, **kwargs)

    optimizer._init_group = init_group_with_tms


def _track_muon_state(optimizer, region):
    momentum = optimizer._momentum

    @wraps(momentum)
    def momentum_with_tms(layout, grad):
        if "momentum_buffer" not in optimizer.state.get(layout.param, {}):
            with region(tag="training", enable_cpu_backup=True):
                return momentum(layout, grad)
        return momentum(layout, grad)

    optimizer._momentum = momentum_with_tms


def track_optimizer_state_in_tms(optimizers, region):
    for optimizer in optimizers:
        if getattr(optimizer, "_torchtitan_npu_checkpoint_locations", None) is not None:
            # NovaSwap owns the optimizer-state allocations and its transfers.
            continue
        if isinstance(optimizer, (Adam, AdamW)):
            _track_adam_state(optimizer, region)
            continue

        from torchtitan.distributed.flex_shard.dist_muon import DistMuon

        if isinstance(optimizer, DistMuon):
            _track_muon_state(optimizer, region)
