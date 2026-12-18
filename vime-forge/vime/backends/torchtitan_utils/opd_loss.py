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

"""Reverse KL over TorchTitan's full vocabulary or student Top-K."""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _partition(group):
    return (0, 1) if group is None else (group.rank(), group.size())


def _reduce(value, group, op=dist.ReduceOp.SUM):
    if group is not None and group.size() > 1:
        dist.all_reduce(value, op=op, group=group)
    return value


def _log_distribution(logits, valid, group):
    x = logits.masked_fill(~valid, -torch.inf)
    maximum = _reduce(x.amax(-1, keepdim=True), group, dist.ReduceOp.MAX)
    shifted = x - maximum
    exp = shifted.exp()
    normalizer = _reduce(exp.sum(-1, keepdim=True), group)
    logp = shifted - normalizer.log()
    # Padding contributes zero to the probability and the KL products.
    return logp.masked_fill(~valid, 0), exp / normalizer


class _FullReverseKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher, valid, group):
        lp, p = _log_distribution(student, valid, group)
        lq, _ = _log_distribution(teacher, valid, group)
        delta = lp - lq
        kl = _reduce((p * delta).sum(-1), group)
        ctx.save_for_backward(p, delta, kl)
        return kl

    @staticmethod
    def backward(ctx, grad_output):
        p, delta, kl = ctx.saved_tensors
        return grad_output.unsqueeze(-1) * p * (delta - kl.unsqueeze(-1)), None, None, None


class _VocabLogSoftmax(torch.autograd.Function):
    """Shard-local log probabilities with a global softmax Jacobian."""

    @staticmethod
    def forward(ctx, logits, valid, group):
        logp, probability = _log_distribution(logits, valid, group)
        ctx.save_for_backward(probability, valid)
        ctx.group = group
        return logp

    @staticmethod
    def backward(ctx, grad_output):
        probability, valid = ctx.saved_tensors
        local_grad = grad_output.masked_fill(~valid, 0)
        total = _reduce(local_grad.sum(-1, keepdim=True), ctx.group)
        return local_grad - probability * total, None, None


class _ReplicatedVocabSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local_sum, group):
        return _reduce(local_sum.clone(), group)

    @staticmethod
    def backward(ctx, grad_output):
        # Each TP rank starts with the same derivative of the global loss.
        return grad_output, None


def _on_policy_surrogate(logp, teacher_logp):
    old = logp.detach()
    weighted_cost = old.exp() * (old - teacher_logp)
    ratio = (logp - old).exp()
    return (weighted_cost * ratio).sum(-1)


class _GatherTokens(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, ids, group):
        width = logits.size(-1)
        local_ids = ids - group.rank() * width
        owned = (local_ids >= 0) & (local_ids < width)
        safe_ids = local_ids.clamp(0, width - 1)
        values = logits.gather(-1, safe_ids).masked_fill(~owned, 0)
        ctx.save_for_backward(safe_ids, owned)
        ctx.shape = logits.shape
        return _reduce(values, group)

    @staticmethod
    def backward(ctx, grad_output):
        ids, owned = ctx.saved_tensors
        grad = grad_output.new_zeros(ctx.shape)
        grad.scatter_add_(-1, ids, grad_output.masked_fill(~owned, 0))
        return grad, None, None


def gather_vocab_logits(logits, ids, *, tp_group=None):
    """Gather global candidate IDs, returning gradients to their owning ranks."""
    if tp_group is None:
        return logits.gather(-1, ids)
    return _GatherTokens.apply(logits, ids, tp_group)


def _topk_chunk(logits, k, vocab_size, group):
    rank, world = _partition(group)
    width = logits.size(-1)
    start = rank * width
    valid_width = min(width, max(0, vocab_size - start))
    slots = min(k, width)
    local_k = min(slots, valid_width)
    values, ids = logits[:, :valid_width].topk(local_k, dim=-1)
    ids = ids + start
    if world == 1:
        return ids

    if local_k < slots:
        values = F.pad(values, (0, slots - local_k), value=-torch.inf)
        ids = F.pad(ids, (0, slots - local_k), value=vocab_size)
    all_values = [torch.empty_like(values) for _ in range(world)]
    all_ids = [torch.empty_like(ids) for _ in range(world)]
    dist.all_gather(all_values, values, group=group)
    dist.all_gather(all_ids, ids, group=group)
    values = torch.cat(all_values, dim=-1)
    ids = torch.cat(all_ids, dim=-1)
    # Identical gathered candidates give each rank the same tie order. Padding
    # is gathered after valid IDs and therefore loses ties at -inf.
    order = values.argsort(dim=-1, descending=True, stable=True)[:, :k]
    return ids.gather(-1, order)


@torch.no_grad()
def global_topk_ids(logits, k, *, vocab_size=None, tp_group=None, chunk_size=None):
    """Select global student candidates over the effective vocabulary."""
    _, world = _partition(tp_group)
    padded_size = logits.size(-1) * world
    vocab_size = padded_size if vocab_size is None else vocab_size
    if not 1 <= k <= vocab_size <= padded_size:
        raise ValueError("top-k must be between 1 and the effective vocabulary size")
    if logits.size(0) == 0:
        return torch.empty((0, k), dtype=torch.long, device=logits.device)
    chunks = (logits,) if chunk_size is None else logits.split(chunk_size)
    return torch.cat([_topk_chunk(chunk, k, vocab_size, tp_group) for chunk in chunks])


def reverse_kl(
    student, teacher, *, top_k=-1, vocab_size=None, tp_group=None, chunk_size=64, objective="direct_kl"
):
    """Compute reverse KL on the full vocabulary or the training student's global Top-K."""
    if student.shape != teacher.shape:
        raise ValueError("OPD teacher and student vocab shards must match")
    if student.size(0) == 0:
        return student.sum(-1)

    teacher = teacher.detach()
    valid = None
    if top_k > 0:
        ids = global_topk_ids(student, top_k, vocab_size=vocab_size, tp_group=tp_group, chunk_size=chunk_size)
        student = gather_vocab_logits(student, ids, tp_group=tp_group)
        teacher = gather_vocab_logits(teacher, ids, tp_group=tp_group)
    else:
        rank, world = _partition(tp_group)
        width = student.size(-1)
        vocab_size = width * world if vocab_size is None else vocab_size
        if not 0 < vocab_size <= width * world:
            raise ValueError("effective vocabulary size must fit the padded vocabulary")
        valid = torch.arange(width, device=student.device) + rank * width < vocab_size

    dtype = torch.float64 if student.dtype == torch.float64 else torch.float32

    def operation(s, t):
        s, t = s.to(dtype), t.to(dtype)
        if valid is not None:
            if objective == "direct_kl":
                return _FullReverseKL.apply(s, t, valid, tp_group)
            lp = _VocabLogSoftmax.apply(s, valid, tp_group)
            lq, _ = _log_distribution(t, valid, tp_group)
            return _ReplicatedVocabSum.apply(_on_policy_surrogate(lp, lq), tp_group)

        lp, lq = s.log_softmax(-1), t.log_softmax(-1)
        if objective == "pg_surrogate":
            return _on_policy_surrogate(lp, lq)
        return (lp.exp() * (lp - lq)).sum(-1)

    chunks = zip(student.split(chunk_size), teacher.split(chunk_size), strict=True)
    return torch.cat([checkpoint(operation, s, t, use_reentrant=False) for s, t in chunks])
