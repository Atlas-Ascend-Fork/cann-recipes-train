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

from __future__ import annotations

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vime.agent.adapters.common import _routed_experts_from_choice, _turn_record_from_choice
from vime.agent.trajectory import TrajectoryManager, TurnRecord
from vime.observability.rollout_data_utils import (
    collect_rollout_routed_experts,
    load_debug_rollout_data,
    save_debug_rollout_data,
)
from vime.utils.routing_replay import _routing_replay_forward_hook
from vime.utils.types import Sample


def _route(rows: int, marker: int) -> np.ndarray:
    return np.full((rows, 2, 2), marker, dtype=np.int32)


def _encode(route: np.ndarray) -> str:
    buffer = io.BytesIO()
    np.save(buffer, route)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _args(*, replay: bool, num_experts: int = 8) -> SimpleNamespace:
    return SimpleNamespace(
        use_rollout_routing_replay=replay,
        num_layers=2,
        moe_router_topk=2,
        num_experts=num_experts,
    )


def test_choice_parser_decodes_routed_experts() -> None:
    expected = _route(3, 7)
    actual = _routed_experts_from_choice({"routed_experts": _encode(expected)})
    assert actual is not None
    np.testing.assert_array_equal(actual, expected)

    turn = _turn_record_from_choice(
        [1, 2],
        {"token_ids": [3, 4], "finish_reason": "stop", "routed_experts": _encode(expected)},
    )
    np.testing.assert_array_equal(turn.rollout_routed_experts, expected)


def test_choice_parser_rejects_invalid_route() -> None:
    with pytest.raises(ValueError, match="Invalid vLLM routed_experts payload"):
        _routed_experts_from_choice({"routed_experts": "not-base64"})


@pytest.mark.parametrize(
    "route, error",
    [
        (np.full((1, 2, 2), 1.5), "requires integer expert ids"),
        (np.full((1, 2, 2), 2**32, dtype=np.uint64), "exceed the int32 range"),
    ],
)
def test_choice_parser_rejects_expert_ids_that_cannot_be_converted(route, error) -> None:
    with pytest.raises(ValueError, match=error):
        _routed_experts_from_choice({"routed_experts": _encode(route)})


def test_multiturn_sample_keeps_latest_complete_route() -> None:
    manager = TrajectoryManager(require_routed_experts=True)
    manager.record_turn(
        "sid",
        turn=TurnRecord([1, 2], [3, 4], "tool_calls", rollout_routed_experts=_route(3, 1)),
        prompt_messages=[{"role": "user", "content": "start"}],
        response_message={"role": "assistant", "tool_calls": [{"id": "call"}]},
    )
    manager.record_turn(
        "sid",
        turn=TurnRecord([1, 2, 3, 4, 5], [6], "stop", rollout_routed_experts=_route(5, 2)),
        prompt_messages=[
            {"role": "user", "content": "start"},
            {"role": "assistant", "tool_calls": [{"id": "call"}]},
            {"role": "tool", "content": "done"},
        ],
        response_message={"role": "assistant", "content": "final"},
    )

    samples = manager.get_trajectory("sid", base_sample=Sample(index=0))
    assert len(samples) == 1
    assert samples[0].tokens == [1, 2, 3, 4, 5, 6]
    np.testing.assert_array_equal(samples[0].rollout_routed_experts, _route(5, 2))


def test_empty_context_exhaustion_turn_does_not_replace_route() -> None:
    manager = TrajectoryManager(require_routed_experts=True)
    assistant_call = {"role": "assistant", "tool_calls": [{"id": "call"}]}
    manager.record_turn(
        "sid",
        turn=TurnRecord([1, 2], [3, 4], "tool_calls", rollout_routed_experts=_route(3, 1)),
        prompt_messages=[{"role": "user", "content": "start"}],
        response_message=assistant_call,
    )
    manager.record_turn(
        "sid",
        turn=TurnRecord([1, 2, 3, 4, 5], [], "length"),
        prompt_messages=[{"role": "user", "content": "start"}, assistant_call, {"role": "tool", "content": "done"}],
        response_message={"role": "assistant", "content": ""},
    )

    samples = manager.get_trajectory("sid", base_sample=Sample(index=0))
    assert len(samples) == 1
    np.testing.assert_array_equal(samples[0].rollout_routed_experts, _route(3, 1))


def test_nonempty_turn_without_route_is_rejected_in_replay() -> None:
    manager = TrajectoryManager(require_routed_experts=True)
    manager.record_turn(
        "sid",
        turn=TurnRecord([1], [2], "stop"),
        prompt_messages=[{"role": "user", "content": "start"}],
        response_message={"role": "assistant", "content": "answer"},
    )
    with pytest.raises(ValueError, match="requires routed experts"):
        manager.get_trajectory("sid", base_sample=Sample(index=0))


def test_route_is_truncated_with_sample() -> None:
    manager = TrajectoryManager(require_routed_experts=True)
    manager.record_turn(
        "sid",
        turn=TurnRecord([1, 2], [3, 4, 5], "stop", rollout_routed_experts=_route(4, 1)),
        prompt_messages=[{"role": "user", "content": "start"}],
        response_message={"role": "assistant", "content": "answer"},
    )
    sample = manager.get_trajectory("sid", base_sample=Sample(index=0), max_sample_tokens=4)[0]
    assert len(sample.tokens) == 4
    assert sample.rollout_routed_experts is not None
    assert sample.rollout_routed_experts.shape[0] == 3


def test_rollout_route_collection_requires_a_complete_batch() -> None:
    samples = [
        Sample(index=0, tokens=[1, 2], response_length=1, rollout_routed_experts=_route(1, 1)),
        Sample(index=1, tokens=[3, 4], response_length=1, loss_mask=[1]),
    ]
    with pytest.raises(ValueError, match="missing routed experts"):
        collect_rollout_routed_experts(samples, _args(replay=True))


def test_rollout_route_collection_rejects_row_mismatch() -> None:
    with pytest.raises(ValueError, match=r"expected 2 from len\(tokens\)-1"):
        collect_rollout_routed_experts(
            [Sample(index=0, tokens=[1, 2, 3], response_length=2, rollout_routed_experts=_route(1, 1))],
            _args(replay=True),
        )


@pytest.mark.parametrize("dtype", [torch.uint8, torch.uint16])
def test_rollout_route_collection_allows_uint_expert_ids(dtype) -> None:
    route = torch.tensor([[[0, 255], [0, 0]]], dtype=dtype)
    args = _args(replay=True, num_experts=256)
    args.moe_layer_freq = [1, 0]
    routes = collect_rollout_routed_experts(
        [Sample(index=0, tokens=[1, 2], response_length=1, rollout_routed_experts=route)],
        args,
    )
    torch.testing.assert_close(routes[0], route.to(torch.int32))


@pytest.mark.parametrize(
    "expert_ids, error",
    [([0, 0], "all zero for MoE layers"), ([3, 3], "duplicate expert ids")],
)
def test_rollout_route_collection_rejects_invalid_captures(expert_ids, error) -> None:
    route = torch.tensor([[expert_ids, [0, 3]]])
    sample = Sample(index=0, tokens=[1, 2], response_length=1, loss_mask=[1], rollout_routed_experts=route)
    with pytest.raises(ValueError, match=error):
        collect_rollout_routed_experts([sample], _args(replay=True))


def test_rollout_route_collection_fills_only_missing_masked_route() -> None:
    captured = torch.tensor([[[0, 1], [0, 3]]], dtype=torch.int32)
    samples = [
        Sample(index=0, tokens=[0, 0], response_length=1, remove_sample=True, loss_mask=[0]),
        Sample(
            index=1, tokens=[1, 2], response_length=1, remove_sample=True, loss_mask=[0],
            rollout_routed_experts=captured,
        ),
    ]
    routes = collect_rollout_routed_experts(samples, _args(replay=True))
    torch.testing.assert_close(routes[0], torch.zeros_like(captured))
    assert samples[0].rollout_routed_experts is None
    assert routes[1] is captured


def test_rollout_route_collection_validates_existing_masked_capture() -> None:
    sample = Sample(
        index=0, tokens=[1, 2], response_length=1, remove_sample=True, loss_mask=[0],
        rollout_routed_experts=torch.tensor([[[3, 3], [0, 3]]]),
    )
    with pytest.raises(ValueError, match="duplicate expert ids"):
        collect_rollout_routed_experts([sample], _args(replay=True))


@pytest.mark.parametrize("stored_placeholder", [False, True])
def test_rollout_route_collection_with_debug_dump(tmp_path, stored_placeholder) -> None:
    route = torch.zeros((1, 2, 2), dtype=torch.int32) if stored_placeholder else None
    sample = Sample(
        index=0, tokens=[0, 0], response_length=1, remove_sample=True, loss_mask=[0],
        rollout_routed_experts=route,
    )
    path = str(tmp_path / "{rollout_id}.pt")
    save_debug_rollout_data(path, [sample], rollout_id=0, evaluation=False)
    samples = load_debug_rollout_data(path, rollout_id=0)
    args = _args(replay=True)
    args.load_debug_rollout_data = path
    routes = collect_rollout_routed_experts(samples, args)
    torch.testing.assert_close(routes[0], torch.zeros((1, 2, 2), dtype=torch.int32))


def test_missing_route_without_finalized_loss_mask_is_rejected() -> None:
    with pytest.raises(ValueError, match="missing routed experts"):
        collect_rollout_routed_experts(
            [Sample(index=0, tokens=[1, 2, 3], response_length=2, remove_sample=True)],
            _args(replay=True),
        )


def test_torchtitan_replay_gathers_recorded_route_scores(monkeypatch) -> None:
    class Replay:
        @staticmethod
        def pop_forward():
            return torch.tensor([[2, 1], [3, 0]], dtype=torch.int32)

    module = SimpleNamespace(routing_replay=Replay(), route_norm=False, route_scale=1.0)
    full_scores = torch.tensor(
        [[10.0, 11.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0]],
    )
    original_ids = torch.zeros((2, 2), dtype=torch.int64)
    monkeypatch.setenv("ROUTING_REPLAY_STAGE", "replay_forward")

    scores, route_ids, _ = _routing_replay_forward_hook(
        module,
        (),
        (torch.zeros_like(original_ids, dtype=full_scores.dtype), original_ids, full_scores),
    )

    assert torch.equal(route_ids, torch.tensor([[2, 1], [3, 0]], dtype=torch.int32))
    assert torch.equal(scores, torch.tensor([[12.0, 11.0], [23.0, 20.0]]))


@pytest.mark.parametrize("stage", ["replay_forward", "replay_backward"])
@pytest.mark.parametrize("keep_placeholder_ids", [False, True], ids=["local-or-alltoall", "elastic-buffer"])
def test_replay_masks_placeholder_scores_and_gradients(monkeypatch, stage, keep_placeholder_ids) -> None:
    route_ids = torch.tensor([[0, 1], [0, 0]], dtype=torch.int32)

    class Replay:
        @staticmethod
        def pop_forward():
            return route_ids

        pop_backward = pop_forward

    module = SimpleNamespace(routing_replay=Replay(), route_norm=True, route_scale=2.0)
    full_scores = torch.tensor([[1.0, 3.0], [2.0, 4.0]], requires_grad=True)
    monkeypatch.setenv("ROUTING_REPLAY_STAGE", stage)

    original_ids = torch.tensor([[1, 0], [1, 0]], dtype=torch.int64)
    scores, replayed_ids, _ = _routing_replay_forward_hook(
        module,
        (),
        (torch.zeros_like(full_scores), original_ids, full_scores),
        mask_placeholder_scores=True,
        keep_placeholder_ids=keep_placeholder_ids,
    )

    expected_ids = route_ids if keep_placeholder_ids else torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    torch.testing.assert_close(replayed_ids, expected_ids)
    torch.testing.assert_close(scores, torch.tensor([[0.5, 1.5], [0.0, 0.0]]))
    scores.backward(torch.tensor([[1.0, 0.0], [float("nan"), float("nan")]]))
    torch.testing.assert_close(full_scores.grad, torch.tensor([[0.375, -0.125], [0.0, 0.0]]))


def test_rollout_route_collection_rejects_out_of_range_expert() -> None:
    with pytest.raises(ValueError, match="ids out of range"):
        collect_rollout_routed_experts(
            [Sample(index=0, tokens=[1, 2], response_length=1,
                    rollout_routed_experts=torch.tensor([[[0, 1], [2, 8]]]))],
            _args(replay=True),
        )
