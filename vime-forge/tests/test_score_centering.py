# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Equation-level regressions from vime main's test_score_centering.py."""

from argparse import Namespace

import pytest
import torch

from vime.utils.score_centering import importance_weights, score_centering_correction, validate_score_centering_args
from vime.utils.types import Sample


def args(mode="none", **overrides):
    values = dict(
        rollout_data_transport="object-store",
        pg_loss_type=None,
        use_score_centering=True,
        score_centering_top_k=3,
        use_tis=mode != "none",
        tis_clip_low=0.5 if mode == "mis" else 0.0,
        tis_clip=5.0 if mode == "mis" else 2.0,
        custom_tis_function_path="vime.backends.megatron_utils.loss.icepop_function" if mode == "mis" else None,
        rollout_temperature=0.8,
        rollout_top_p=1.0,
        rollout_top_k=-1,
        allgather_cp=False,
        log_probs_chunk_size=2,
        entropy_coef=0.0,
        use_kl_loss=False,
        use_rollout_logprobs=False,
        loss_type="policy_loss",
        advantage_estimator="grpo",
        opd_full_vocab=False,
        opd_teacher_top_k=0,
        use_opsm=False,
        eps_clip=0.2,
        eps_clip_high=0.2,
        eps_clip_c=None,
        get_mismatch_metrics=False,
        custom_pg_loss_reducer_function_path=None,
        calculate_per_token_loss=False,
        use_unbiased_kl=False,
    )
    return Namespace(**(values | overrides))



def dense_reference(logits, ids, q_head, targets, sampled_q, advantage, mode, temperature=1.0, low=None, high=None):
    """Explicitly reconstruct every tail token, then sum weighted scores over V."""
    logp = (logits.float() / temperature).log_softmax(-1)
    with torch.no_grad():
        p = logp.exp()
        rho = (1 - q_head.exp().sum(-1)).clamp_min(1e-6) / (1 - p.gather(-1, ids).sum(-1)).clamp_min(1e-6)
        q = p * rho[:, None]
        q.scatter_(-1, ids, q_head.exp())

        # Independent weight implementation for the oracle.
        def weight(r):
            if mode == "none":
                return torch.ones_like(r)
            if mode == "tis":
                return torch.maximum(
                    torch.minimum(r, torch.tensor(2.0 if high is None else high)),
                    torch.tensor(0.0 if low is None else low),
                )
            return torch.where((r >= (0.5 if low is None else low)) & (r <= (5 if high is None else high)), r, 0)

        coeff = q * weight(p / q)
        w = weight((logp.gather(-1, targets[:, None]).squeeze(-1) - sampled_q).exp())
    return -advantage * (w * logp.gather(-1, targets[:, None]).squeeze(-1) - (coeff * logp).sum(-1))



@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
def test_topk_gradient_matches_full_reconstructed_distribution(mode):
    torch.manual_seed(71)
    logits = (torch.randn(5, 11) * 2).requires_grad_()
    q = (torch.randn(5, 11) * 2).log_softmax(-1).requires_grad_()
    q_head, ids = q.topk(3)
    targets = torch.tensor([0, 7, 2, 10, 4])  # includes actions outside the head
    adv = torch.tensor([1.0, -2.0, 0.5, 0.0, -1.0])
    logp = logits.log_softmax(-1)
    correction, _, _ = score_centering_correction(logp.gather(-1, ids), q_head, mode=mode)
    sampled = logp.gather(-1, targets[:, None]).squeeze(-1)
    sampled_q = q.gather(-1, targets[:, None]).squeeze(-1)
    w = importance_weights((sampled - sampled_q).exp(), mode).detach()
    loss = (-adv * (w * sampled - correction)).sum()
    ref = dense_reference(logits, ids, q_head, targets, sampled_q, adv, mode).sum()
    torch.testing.assert_close(
        torch.autograd.grad(loss, logits)[0], torch.autograd.grad(ref, logits)[0], atol=2e-6, rtol=2e-6
    )
    assert torch.autograd.grad(loss, q, allow_unused=True)[0] is None



@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
def test_constant_reward_has_zero_expected_gradient(mode):
    # Full vocabulary head: expectation over all sampled actions cancels drift.
    logits = torch.tensor([1.0, -1.0, 0.2, 2.0], requires_grad=True)
    q = torch.tensor([0.15, 0.55, 0.25, 0.05])
    logp = logits.log_softmax(-1)
    correction, _, _ = score_centering_correction(logp[None], q.log()[None], mode=mode)
    w = importance_weights((logp - q.log()).exp(), mode).detach()
    expected_loss = (q * (-w * logp + correction)).sum()
    torch.testing.assert_close(
        torch.autograd.grad(expected_loss, logits)[0], torch.zeros_like(logits), atol=2e-7, rtol=0
    )



def test_on_policy_correction_zero_and_tiny_tails_finite():
    p = torch.tensor([[0.0, -90.0, -95.0]], requires_grad=True)
    correction, _, _ = score_centering_correction(p, p.detach())
    assert correction.item() == 0
    correction, _, _ = score_centering_correction(p, torch.tensor([[-0.01, -8.0, -9.0]]), mode="tis")
    correction.sum().backward()
    assert torch.isfinite(correction).all() and torch.isfinite(p.grad).all()



def test_missing_topk_fails_before_token_append():
    s = Sample(tokens=[9])
    with pytest.raises(ValueError, match="requires sampler top-k"):
        s.append_response_tokens(args(), tokens=[3], log_probs=[-0.5])
    assert s.tokens == [9]
    assert s.response_length == 0



@pytest.mark.parametrize(
    "overrides",
    [
        dict(pg_loss_type="ppo"),
        dict(rollout_top_p=0.0),
        dict(rollout_top_k=8),
        dict(rollout_temperature=0),
        dict(score_centering_top_k=0),
        dict(train_backend="fsdp"),
        dict(custom_generate_function_path="vime.rollout.vllm_streaming_rollout.generate_streaming"),
        dict(use_opd=True),
        dict(loss_type="sft_loss"),
        dict(use_tis=True, tis_clip_low=6),
    ],
)
def test_invalid_configuration(overrides):
    with pytest.raises(ValueError):
        validate_score_centering_args(args(**overrides))
