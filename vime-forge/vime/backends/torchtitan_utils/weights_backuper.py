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

"""Multi-tag CPU weight snapshot/restore for FSDP2 model parts.

Mirrors the weights_backuper interface the actor uses (backup / restore / copy / backup_tags). A
snapshot holds a CPU copy of the local shard of every parameter and buffer, so it is per-rank and
takes no collective; restore writes those copies straight back into the live tensors.

Reading the tensors rather than ``state_dict`` avoids the ``FusedQKVLinear`` hooks, which
all-gather the fused weights and hand back fresh allocations only ``load_state_dict`` can write.
"""

import torch
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor


def _local(tensor: torch.Tensor) -> torch.Tensor:
    """The shard this rank owns, sharing storage with ``tensor`` so copy_ lands on the model."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _reshard(model) -> None:
    """Put every FSDP unit back on its sharded layout, so snapshot and restore always see the same
    one. The tied tok_embeddings / norm / lm_head group has reshard_after_forward False and stays
    all-gathered otherwise; the walk is because ``FSDPModule.reshard`` is not recursive.
    """
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.reshard()


def _live_tensors(model) -> dict[str, torch.Tensor]:
    # Non-persistent buffers included on purpose: the MoE expert bias and token counts are updated
    # in place by every forward, and a ref forward must not leave its counts behind.
    tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    for name, module in model.named_modules():
        if getattr(module, "uses_host_offload", False):
            for attr in ("_quantized_storage", "_quantized_scale"):
                tensor = getattr(module, attr, None)
                if tensor is not None:
                    # restore() uses copy_ and does not trigger the table's checkpoint load hook.
                    tensors[f"{name}.{attr}"] = tensor.view(torch.uint8)
    return tensors


class TitanWeightsBackuper:
    def __init__(self, model_parts, *, enable_mtp_training: bool = False):
        self._model_parts = model_parts
        self._enable_mtp_training = enable_mtp_training
        self._backups: dict[str, list[dict]] = {}

    @property
    def backup_tags(self):
        return list(self._backups)

    def get(self, tag: str):
        return self._backups[tag]

    @torch.no_grad()
    def backup(self, tag: str) -> None:
        """Snapshot the current weights. Call between steps, never between a forward and its
        backward: the reshard would throw away an all-gather that backward still needs.

        Refreshing an existing tag copies in place into the stored CPU tensor. Rebuilding the
        snapshot and only then replacing the dict entry briefly holds two full per-rank copies,
        and the freed copy's pages are nerver returned by the host allocator, so resident memory
        crept up on every training step.
        """
        for m in self._model_parts:
            _reshard(m)
        if self._can_fresh_inplace(tag):
            for m, snapshot in zip(self._model_parts, self._backups[tag], strict=True):
                live = _live_tensors(m)
                for name, saved in snapshot.items():
                    saved.copy_(_local(live[name]))
            return
        self._backups.pop(tag, None)
        self._backups[tag] = [
            {name: _local(t).detach().to("cpu", copy=True) for name, t in _live_tensors(m).items()}
            for m in self._model_parts
        ]

    @torch.no_grad()
    def backup_buffers(self, tag: str) -> None:
        """Refresh buffers in an existing snapshot whose parameters are still current."""
        for model, snapshot in zip(self._model_parts, self._backups[tag], strict=True):
            for name, buffer in model.named_buffers():
                snapshot[name].copy_(_local(buffer))

    @torch.no_grad()
    def restore(self, tag: str) -> None:
        """Write a snapshot back into the live model. Same call-site rule as backup."""
        for m, snapshot in zip(self._model_parts, self._backups[tag], strict=True):
            if self._enable_mtp_training and isinstance(m, FSDPModule):
                # With MTP, reusing the backbone's token embedding during a no-grad
                # forward can trigger an FSDP prefetch of the old tag's weights.
                # Clear the pending all-gather before restoring the new shards so
                # the next forward cannot reuse stale weights.
                reset_iter_state = getattr(m, "reset_iter_state", None)
                # The initial actor restore can run before FSDP's lazy init.
                if reset_iter_state is not None and m._get_fsdp_state()._is_root is True:
                    reset_iter_state()
            _reshard(m)
            live = _live_tensors(m)
            assert live.keys() == snapshot.keys(), (
                f"weight snapshot '{tag}' does not match the model: "
                f"missing={sorted(live.keys() - snapshot.keys())[:5]}, "
                f"unexpected={sorted(snapshot.keys() - live.keys())[:5]}"
            )
            for name, saved in snapshot.items():
                target = _local(live[name])
                assert target.shape == saved.shape and target.dtype == saved.dtype, (
                    f"weight snapshot '{tag}' does not match {name}: model has "
                    f"{tuple(target.shape)}/{target.dtype}, snapshot has "
                    f"{tuple(saved.shape)}/{saved.dtype}"
                )
                target.copy_(saved)

    @torch.no_grad()
    def copy(self, *, src_tag: str, dst_tag: str) -> None:
        self._backups[dst_tag] = [
            {name: t.clone() for name, t in snapshot.items()} for snapshot in self._backups[src_tag]
        ]

    def _can_fresh_inplace(self, tag: str) -> bool:
        parts = self._backups.get(tag)
        if parts is None or len(parts) != len(self._model_parts):
            return False
        for m, snapshot in zip(self._model_parts, parts, strict=True):
            live = _live_tensors(m)
            if snapshot.keys() != live.keys():
                return False
            for name, saved in snapshot.items():
                t = _local(live[name])
                if not isinstance(saved, torch.Tensor) or saved.shape != t.shape or saved.dtype != t.dtype:
                    return False
        return True
