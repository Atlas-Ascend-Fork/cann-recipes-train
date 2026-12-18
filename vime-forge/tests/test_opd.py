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

"""Regression tests for TorchTitan full-vocabulary and Top-K OPD."""

import argparse
import os
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard

from vime.utils.arguments import (
    configure_distribution_opd,
    get_vime_extra_args_provider,
    validate_opd_args,
    validate_opd_vocab_size,
)

with patch("vime.utils.accelerator.is_available", return_value=False):
    from vime.backends.torchtitan_utils.loss import (
        compute_advantages_and_returns,
        get_distribution_opd_losses,
        iter_opd_logits,
        loss_function,
    )
    from vime.backends.torchtitan_utils.opd import teacher_forward_context
    from vime.backends.torchtitan_utils.opd_loss import global_topk_ids, reverse_kl
    from vime.backends.torchtitan_utils.weights_backuper import TitanWeightsBackuper


def options(**overrides):
    defaults = dict(
        use_opd=True,
        loss_type="full_opd_loss",
        opd_log_prob_top_k=-1,
        opd_objective="direct_kl",
        opd_kl_coef=0.7,
        log_probs_chunk_size=2,
        vocab_size=5,
        calculate_per_token_loss=True,
        advantage_estimator="grpo",
        custom_advantage_function_path=None,
        normalize_advantages=False,
        use_kl_cov=False,
        eps_clip=0.2,
        eps_clip_high=0.2,
    )
    return SimpleNamespace(**(defaults | overrides))


def packed_batch():
    return dict(
        total_lengths=[4],
        response_lengths=[2],
        packed_ids=torch.arange(4),
        cu_seqlens=torch.tensor([0, 4]),
        loss_masks=[torch.tensor([1.0, 0.0])],
        rollout_mask_sums=[torch.tensor(1.0)],
        rewards=[1.0],
    )


def dense_kl(student, teacher):
    lp, lq = student.log_softmax(-1), teacher.detach().log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1)


def check_kl_against_dense(group=None):
    rank, world = (0, 1) if group is None else (group.rank(), group.size())
    shard = slice(rank * 4, (rank + 1) * 4)
    vocab_size = world * 4 - 1
    rng = torch.Generator().manual_seed(77)
    s = torch.randn(3, world * 4, generator=rng, dtype=torch.float64)
    q = torch.randn(s.shape, generator=rng, dtype=s.dtype)
    s[0, vocab_size - 1], s[:, -1], q[:, -1] = -2000, 10000, -10000
    s.requires_grad_()
    student = s[:, shard].detach().requires_grad_()
    teacher = q[:, shard].requires_grad_()
    weights = s.new_tensor([0.25, 1.0, 2.0])

    for k in (-1, 2):
        if k == -1:
            expected = dense_kl(s[:, :vocab_size], q[:, :vocab_size])
        else:
            selected = s[:, :vocab_size].topk(k, dim=-1).indices
            expected = dense_kl(s.gather(-1, selected), q.gather(-1, selected))
        gradient = torch.autograd.grad(expected @ weights, s)[0][:, shard]

        for objective in ("direct_kl", "pg_surrogate"):
            actual = reverse_kl(
                student,
                teacher,
                top_k=k,
                vocab_size=vocab_size,
                tp_group=group,
                chunk_size=2,
                objective=objective,
            )
            torch.testing.assert_close(actual, expected)
            actual_grad, teacher_grad = torch.autograd.grad(actual @ weights, (student, teacher), allow_unused=True)
            torch.testing.assert_close(actual_grad, gradient)
            assert teacher_grad is None


def test_full_and_topk_objectives_match_dense():
    check_kl_against_dense()


def opd_cli_args(*cli_flags):
    parser = get_vime_extra_args_provider()(argparse.ArgumentParser())
    args = parser.parse_args(["--use-opd", "--opd-type", "torchtitan", "--rollout-batch-size", "2", *cli_flags])
    args.train_backend = "torchtitan"
    return args


def test_sampled_opd_keeps_existing_advantage_path():
    args = opd_cli_args("--rollout-temperature", "0.8", "--use-tis")
    validate_opd_args(args)
    batch = packed_batch()
    batch["log_probs"] = [torch.tensor([-2.0, -3.0])]
    batch["teacher_log_probs"] = [torch.tensor([-1.0, -2.0])]
    compute_advantages_and_returns(args, batch, None)
    torch.testing.assert_close(batch["advantages"][0], torch.full((2,), 1 + args.opd_kl_coef))


@pytest.mark.parametrize(
    "cli_flags",
    [
        ("--opd-log-prob-top-k", "0"),
        ("--opd-log-prob-top-k", "1"),
        ("--loss-type", "sft_loss"),
        ("--loss-type", "policy_loss"),
        ("--num-steps-per-rollout", "2"),
    ],
)
def test_distribution_opd_rejects_incompatible_options(cli_flags):
    args = opd_cli_args("--loss-type", "full_opd_loss", "--opd-log-prob-top-k", "-1", *cli_flags)
    with pytest.raises(ValueError):
        validate_opd_args(args)


def test_opd_topk_checks_vocab_size_after_it_is_known():
    args = opd_cli_args("--loss-type", "full_opd_loss", "--opd-log-prob-top-k", "6")
    validate_opd_args(args)
    validate_opd_vocab_size(args.opd_log_prob_top_k, 6)
    with pytest.raises(ValueError, match="exceeds the model vocabulary"):
        validate_opd_vocab_size(args.opd_log_prob_top_k, 5)


def test_distribution_opd_validates_then_configures_async():
    args = opd_cli_args(
        "--loss-type",
        "full_opd_loss",
        "--opd-log-prob-top-k",
        "2",
        "--opd-objective",
        "pg_surrogate",
        "--log-probs-chunk-size",
        "32",
        "--use-tis",
        "--rollout-function-path",
        "vime.rollout.fully_async_rollout.generate_rollout_fully_async",
    )
    initial_settings = vars(args).copy()
    validate_opd_args(args)
    assert vars(args) == initial_settings
    configure_distribution_opd(args)
    assert args.opd_objective == "pg_surrogate"
    assert args.global_batch_size == args.rollout_batch_size * args.n_samples_per_prompt
    assert args.log_probs_chunk_size == 32
    assert args.calculate_per_token_loss
    assert not (args.use_tis or args.use_kl_loss or args.compute_advantages_and_returns or args.rewards_normalization)


@pytest.mark.parametrize(("k", "objective"), [(-1, "direct_kl"), (2, "pg_surrogate")])
def test_pure_distillation_loss_does_not_require_task_fields(k, objective):
    args = options(opd_log_prob_top_k=k, opd_objective=objective)
    batch = packed_batch()
    del batch["rewards"]
    rng = torch.Generator().manual_seed(42)
    logits = torch.randn(4, 5, generator=rng, requires_grad=True)
    teacher_logits = torch.randn(4, 5, generator=rng)
    batch["opd_teacher_logits"] = list(iter_opd_logits(teacher_logits, batch))
    student, teacher = logits[1:2], teacher_logits[1:2]
    ids = student.detach().topk(k).indices if k > 0 else None
    if ids is not None:
        student, teacher = student.gather(-1, ids), teacher.gather(-1, ids)

    actual, metrics = loss_function(args, logits, batch, None, vocab_parallel=False, divisor=2, dp_size=1)
    kl = dense_kl(student, teacher).sum()
    expected = args.opd_kl_coef * kl / 2
    metric = "opd_pg_surrogate_loss" if objective == "pg_surrogate" else "opd_kl_loss"
    assert set(metrics) == {"loss", metric}
    torch.testing.assert_close(metrics[metric], kl.detach())
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])


def check_rollout_logprob_diff(group=None):
    batch = packed_batch()
    # Token 4 is on the second TP rank and outside Top-2. The last column is padding.
    scores = torch.tensor([3.0, 2.0, 0.0, 1.0, -1.0, 100.0])
    batch["packed_ids"][2] = 4
    batch["rollout_log_probs"] = [torch.tensor([-2.0, -torch.inf])]
    expected = (scores[:5].log_softmax(-1)[4] + 2).abs()
    local = scores if group is None else scores.chunk(2)[group.rank()]
    logits = local.repeat(4, 1).requires_grad_()
    batch["opd_teacher_logits"] = [logits[1:2].detach()]
    for k in (-1, 2):
        args = options(opd_log_prob_top_k=k, log_probs_chunk_size=1)
        _, metrics = loss_function(args, logits, batch, group, vocab_parallel=group is not None, divisor=1, dp_size=1)
        diff = metrics["train_rollout_logprob_abs_diff"]
        assert not diff.requires_grad
        torch.testing.assert_close(diff, expected)


def test_rollout_logprob_diff_uses_full_vocabulary():
    check_rollout_logprob_diff()


@pytest.mark.parametrize("k", [-1, 2])
def test_cp_scores_local_response_rows(k):
    student = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 2.0]], requires_grad=True)
    teacher = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    batch = dict(
        total_lengths=[2, 4],
        response_lengths=[1, 2],
        local_response_lengths=[0, 1],
        cp_response_index_spans=[
            SimpleNamespace(length=0, local_logit_start=0, global_target_start=1),
            SimpleNamespace(length=1, local_logit_start=1, global_target_start=5),
        ],
        cu_seqlens=torch.tensor([0, 2, 6]),
        packed_ids=torch.tensor([0, 0, 0, 0, 0, 1]),
        rollout_log_probs=[torch.empty(0), torch.tensor([-2.0])],
        loss_masks=[torch.empty(0), torch.ones(1)],
    )
    batch["opd_teacher_logits"] = list(iter_opd_logits(teacher, batch))
    args = options(vocab_size=3, opd_log_prob_top_k=k)
    empty, local = get_distribution_opd_losses(args, student, batch, None)
    assert empty.numel() == 0
    cols = [2, 0] if k == 2 else [0, 1, 2]
    expected = dense_kl(student[1:, cols], teacher[1:, cols])
    torch.testing.assert_close(local, expected)
    torch.testing.assert_close(
        torch.autograd.grad(local.sum(), student)[0], torch.autograd.grad(expected.sum(), student)[0]
    )
    _, metrics = loss_function(args, student, batch, None, vocab_parallel=False, divisor=1, dp_size=1)
    torch.testing.assert_close(metrics["train_rollout_logprob_abs_diff"], (student[1].log_softmax(-1)[1] + 2).abs())


def test_teacher_forward_preserves_actor_buffers_and_replay(monkeypatch):
    model = torch.nn.Embedding.from_pretrained(torch.eye(5), freeze=False)
    model.register_buffer("tokens_seen", torch.zeros((), dtype=torch.long))
    weights = TitanWeightsBackuper([model])
    weights.backup("actor")
    with torch.no_grad():
        model.weight.copy_(torch.arange(25.0).reshape(5, 5))
    teacher = model.weight.detach().clone()
    weights.backup("teacher")
    weights.restore("actor")
    model.tokens_seen.fill_(7)
    replay = SimpleNamespace(forward_index=2, backward_index=1, top_indices_list=[0, 1, 2])
    monkeypatch.setenv("ROUTING_REPLAY_STAGE", "replay_backward")
    batch = packed_batch()
    weights.backup_buffers("actor")
    with teacher_forward_context([model], weights.restore, [replay]):
        assert os.environ["ROUTING_REPLAY_STAGE"] == "fallthrough"
        assert not model.training and not torch.is_grad_enabled()
        model.tokens_seen.add_(1)
        (target,) = iter_opd_logits(model(batch["packed_ids"]), batch)

    assert os.environ["ROUTING_REPLAY_STAGE"] == "replay_backward"
    assert (replay.forward_index, replay.backward_index) == (2, 1)
    assert model.training and model.tokens_seen.item() == 7
    torch.testing.assert_close(target, teacher[1:2])
    torch.testing.assert_close(model.weight, torch.eye(5))


def _tp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        group = dist.group.WORLD
        check_kl_against_dense(group)
        check_rollout_logprob_diff(group)
        tied = torch.full((1, 4), -torch.inf)
        for vocab_size in (7, 3):
            ids = global_topk_ids(tied, vocab_size, vocab_size=vocab_size, tp_group=group)
            torch.testing.assert_close(ids.sort(-1).values, torch.arange(vocab_size).unsqueeze(0))
            peers = [torch.empty_like(ids) for _ in range(2)]
            dist.all_gather(peers, ids, group=group)
            torch.testing.assert_close(peers[0], peers[1])

        # An empty response must still return a local scalar and backpropagate zero.
        local = torch.randn(2, 4, requires_grad=True)
        mesh = DeviceMesh("cpu", [0, 1], mesh_dim_names=("tp",))
        logits = DTensor.from_local(local, mesh, [Shard(1)])
        empty = torch.empty(0)
        batch = dict(
            total_lengths=[2],
            response_lengths=[0],
            packed_ids=torch.arange(2),
            cu_seqlens=torch.tensor([0, 2]),
            loss_masks=[empty],
            rollout_mask_sums=[torch.tensor(0.0)],
            opd_teacher_logits=[local[:0]],
        )
        loss, _ = loss_function(options(vocab_size=7), logits, batch, group, vocab_parallel=True, divisor=1, dp_size=1)
        assert not isinstance(loss, DTensor)
        loss.backward()
        torch.testing.assert_close(local.grad, torch.zeros_like(local))
    finally:
        dist.destroy_process_group()


def test_two_rank_vocab_shards(tmp_path):
    mp.spawn(_tp_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
