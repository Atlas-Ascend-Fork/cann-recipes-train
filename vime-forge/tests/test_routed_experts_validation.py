# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU routing validation across dense and MoE layers."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vime.observability.rollout_data_utils import validate_rollout_routed_experts_for_replay

NUM_GPUS = 0


def args(frequency):
    return SimpleNamespace(num_layers=2, moe_router_topk=2, moe_layer_freq=frequency, num_experts=4)


@pytest.mark.parametrize("frequency", [[0, 1], (0, 1)])
@pytest.mark.parametrize("dense_value", [0, -1, 99])
def test_dense_placeholders_do_not_participate_in_expert_validation(frequency, dense_value):
    data = torch.tensor([[[dense_value, dense_value], [1, 2]], [[dense_value, dense_value], [2, 3]]])
    validate_rollout_routed_experts_for_replay([data], args(frequency))


@pytest.mark.parametrize("moe_ids, message", [([1, 1], "duplicate"), ([-1, 2], "outside"), ([1, 4], "outside")])
def test_invalid_moe_routing_still_fails(moe_ids, message):
    data = torch.tensor([[[0, 0], moe_ids]])
    with pytest.raises(ValueError, match=message):
        validate_rollout_routed_experts_for_replay([data], args([0, 1]))


def test_missing_moe_capture_still_fails():
    with pytest.raises(ValueError, match="all zero"):
        validate_rollout_routed_experts_for_replay([torch.zeros((2, 2, 2), dtype=torch.int64)], args([0, 1]))


def test_default_frequency_still_validates_all_layers():
    with pytest.raises(ValueError, match="duplicate"):
        validate_rollout_routed_experts_for_replay([torch.tensor([[[1, 1], [2, 3]]])], args(None))


def test_topk_one_expert_zero_remains_valid():
    config = SimpleNamespace(num_layers=2, moe_router_topk=1, moe_layer_freq=[0, 1], num_experts=4)
    validate_rollout_routed_experts_for_replay([torch.zeros((2, 2, 1), dtype=torch.int64)], config)


def test_no_moe_layers_need_no_expert_ids():
    validate_rollout_routed_experts_for_replay([torch.zeros((2, 2, 2), dtype=torch.int64)], args([0, 0]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
