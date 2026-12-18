# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""D=1 Multi-Token Prediction loss for the TorchTitan actor training path.

The model owns MTP-layer construction and returns ``[main_logits, mtp_logits]``.
Vime owns only response-masked supervision and combines this auxiliary objective
with its existing RL loss before the common distributed backward scale.
"""

import torch
import torch.nn.functional as F
from torchtitan.components.loss import IGNORE_INDEX

from .loss import _build_vocab_parallel_ce, _packed_logits_2d, _to_local_logits


_VOCAB_PARALLEL_CE = None


def build_packed_next_token_labels(batch):
    """Build global response-masked next-token labels for MTP preparation."""
    packed_ids = batch["packed_ids"]
    response_offsets = batch["response_offsets"]
    labels = torch.full_like(packed_ids, IGNORE_INDEX)
    doc_start = 0
    for (response_start, response_end), length, total_length, response_mask in zip(
        response_offsets, batch["seqlens"][: len(response_offsets)], batch["total_lengths"],
        batch["mtp_loss_masks"], strict=True,
    ):
        doc_end = doc_start + length
        # Each document's physical length includes alignment padding after its real response.
        if response_end != doc_start + int(total_length) or not doc_start <= response_start <= response_end <= doc_end:
            raise ValueError("Invalid packed MTP sample or response length.")
        if response_mask.numel() != response_end - response_start:
            raise ValueError("Packed MTP response mask length must match the response length.")
        target_start = max(response_start, doc_start + 1)
        if target_start < response_end:
            mask = response_mask.reshape(-1)[target_start - response_start:]
            labels[target_start - 1 : response_end - 1] = packed_ids[target_start:response_end].masked_fill(
                mask == 0, IGNORE_INDEX
            )
        doc_start = doc_end
    return labels.unsqueeze(0)


def resolve_mtp_labels(logits, tokens, next_token_labels, model_kwargs):
    """Read D=1 labels before normalizing the model output."""
    mtp_labels = getattr(logits, "mtp_labels", None)
    if mtp_labels is not None:
        if mtp_labels.shape != (*tokens.shape, 1):
            raise ValueError("DeepSeek-V4 must return one D=1 MTP label per local token.")
        return mtp_labels[..., 0]

    if next_token_labels is None:
        raise ValueError("DeepSeek-V4 must provide MTP labels before CP sharding.")

    from torchtitan.models.deepseek_v3.mtp import roll_mtp_sequence

    # With no CP mesh, use the same label shift as DSV4's native loss.
    return roll_mtp_sequence(
        next_token_labels, shift=1, positions=model_kwargs["positions"], fill_value=IGNORE_INDEX,
    )


def _per_token_cross_entropy(logits, labels, tp_group, *, vocab_parallel):
    """Return one cross-entropy value per packed token, shape [T]."""
    # Each row of [T, V_local] matches one global vocabulary ID in labels [T].
    # With TP, the CE kernel reduces across vocabulary shards to normalize over
    # the full vocabulary. Without TP, each row already contains all logits.
    logits = logits.float().contiguous()
    if vocab_parallel:
        if tp_group is None:
            raise ValueError("MTP vocab_parallel=True requires a tensor-parallel process group.")
        global _VOCAB_PARALLEL_CE
        if _VOCAB_PARALLEL_CE is None:
            _VOCAB_PARALLEL_CE = _build_vocab_parallel_ce()
        return _VOCAB_PARALLEL_CE.apply(logits, labels.contiguous(), tp_group)
    return F.cross_entropy(logits, labels, reduction="none")


def mtp_loss_function(args, mtp_logits, batch, tp_group, *, vocab_parallel, mtp_labels):
    """Compute response-masked D=1 future-token CE as an RL-compatible numerator.

    The returned loss is deliberately *not* a global mean.  It has the same
    aggregation unit as the RL reducer: a token sum for per-token training, or
    a contribution to the sum of per-rollout MTP means. The caller applies the global
    ``dp_size / divisor`` scale exactly once after adding RL and MTP losses.
    """
    # Like the RL head, each CP rank owns a single packed stream of T tokens.
    mtp_logits = _packed_logits_2d(_to_local_logits(mtp_logits))
    if mtp_labels.shape != (1, mtp_logits.shape[0]):
        raise ValueError("Packed MTP labels must have shape [1, T] matching the local logits.")
    mtp_labels = mtp_labels[0]
    ignored = mtp_labels.eq(IGNORE_INDEX)
    labels = mtp_labels.masked_fill(ignored, 0)
    loss_mask = (~ignored).float()
    valid_tokens = loss_mask.sum()
    if mtp_logits.shape[0] == 0:
        # Keep a graph-connected scalar for degenerate short micro-batches;
        # avoid invoking CE with an empty flattened vocabulary tensor.
        raw_ce = mtp_logits.sum() * 0.0
    else:
        per_token_ce = _per_token_cross_entropy(
            mtp_logits, labels, tp_group, vocab_parallel=vocab_parallel
        )
        masked_ce = per_token_ce * loss_mask
        if args.calculate_per_token_loss:
            # The outer divisor is the global response-token count.
            raw_ce = masked_ce.sum()
        else:
            # All samples in the same rollout share one denominator across DP and CP.
            denoms = batch["rollout_mtp_mask_sums"]
            spans = batch.get("mtp_cp_response_spans")
            if spans is not None:
                sample_losses = (
                    masked_ce[span.local_logit_start : span.local_logit_start + span.length]
                    for span in spans
                )
            else:
                if batch.get("cp_response_index_spans") is not None:
                    raise ValueError("CP per-rollout MTP loss requires local response spans.")
                # Prompt and padding rows are already masked. Exclude the optional row-tail document.
                sample_losses = masked_ce.split(batch["seqlens"])[: len(batch["response_offsets"])]
            raw_ce = masked_ce.sum() * 0.0
            for sample_ce, denom in zip(sample_losses, denoms, strict=True):
                if sample_ce.numel():
                    raw_ce = raw_ce + sample_ce.sum() / torch.clamp_min(
                        torch.as_tensor(denom, device=masked_ce.device), 1.0
                    )
    weighted_loss = args.mtp_loss_scaling_factor * raw_ce
    return weighted_loss, {
        # These two are reducer numerators and are divided once by the actor's
        # global divisor during metric aggregation.
        "mtp_loss": raw_ce.detach(),
        "mtp_weighted_loss": weighted_loss.detach(),
        "mtp_valid_tokens": valid_tokens.detach(),
    }
