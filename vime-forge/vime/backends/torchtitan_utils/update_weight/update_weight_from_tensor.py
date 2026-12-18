# Adapted from
# https://github.com/vllm-project/vime/blob/5ab8cc75/vime/backends/megatron_utils/update_weight/update_weight_from_tensor.py
# which is derived from THUDM's slime at:
# https://github.com/THUDM/slime/blob/v0.3.1/slime/backends/megatron_utils/update_weight/update_weight_from_tensor.py
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2025 Zhipu AI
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

"""NPU IPC weight sync for colocated TorchTitan and vLLM engines."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING

import ray
import torch
import torch.distributed as dist

from vime.utils import accelerator
from vime.utils.distributed_utils import get_gloo_group
from vime.utils.weight_sync import should_flush_cache

if TYPE_CHECKING:
    from vllm_ascend.distributed.weight_transfer.vmm_ipc import VmmWeightExporter

from ..arguments import validate_colocated_weight_sync

logger = logging.getLogger(__name__)


_LAYER_PREFIX = re.compile(r"^(?:.*\.)?(?:layers|mtp)\.\d+(?=\.|$)")


def _weight_layer(name):
    match = _LAYER_PREFIX.match(name)
    return match.group() if match else name.rsplit(".", 1)[0]


def _iter_weight_buckets(weights, limit, *, by_layer):
    """Split packed buckets at layer boundaries and preserve legacy IPC chunking."""
    bucket = []
    bucket_bytes = 0
    layer = None
    for name, weight in weights:
        weight_bytes = weight.nbytes
        if by_layer:
            next_layer = _weight_layer(name)
            if bucket and (layer != next_layer or bucket_bytes + weight_bytes > limit):
                yield bucket
                bucket, bucket_bytes = [], 0
            layer = next_layer
        if not weight.is_contiguous():
            from .weight_quantization import view_as_uint8

            # NPU copy kernels do not support every packed MX dtype.
            weight = view_as_uint8(weight).contiguous().view(weight.dtype)
        bucket.append((name, weight))
        bucket_bytes += weight_bytes
        # An oversized tensor is its own bucket in packed mode. Legacy IPC
        # sends after reaching the budget and can exceed it by one tensor.
        if bucket_bytes >= limit:
            yield bucket
            bucket, bucket_bytes = [], 0
    if bucket:
        yield bucket


class UpdateWeightFromTensor:
    """Push TorchTitan's HF-named tensors to colocated NPU vLLM engines.

    ``weights_iter_factory`` must be invoked by every training rank because its
    DTensor materialisation can use collectives.  Every rank must also enter
    NPU IPC with identically ordered buckets: the transport all-gathers the
    local IPC handles and only its global rank zero issues the HTTP request.
    """

    def __init__(self, args, weights_iter_factory):
        validate_colocated_weight_sync(args)
        if not accelerator.device_type() == "npu":
            raise RuntimeError("TorchTitan colocated weight sync is currently supported on NPU only.")
        self.args = args
        self._packed = args.offload_train
        self._weights_iter_factory = weights_iter_factory
        self.weight_version = getattr(args, "update_weight_start_version", 0)
        self.rollout_engines = []
        self._ipc_gather_group = None
        self._ipc_gather_src = None
        self._ipc_engine = None
        os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    def connect_rollout_engines(
        self,
        rollout_engines,
        rollout_engine_lock,
        engine_gpu_counts: Sequence[int] | None = None,
        engine_gpu_offsets: Sequence[int] | None = None,
        engine_parallel_configs=None,
    ) -> None:
        del rollout_engine_lock, engine_parallel_configs
        rollout_engines = list(rollout_engines)
        if engine_gpu_counts is None:
            engine_gpu_counts = [self.args.rollout_num_gpus_per_engine] * len(rollout_engines)
        if engine_gpu_offsets is None:
            engine_gpu_offsets = []
            offset = 0
            for count in engine_gpu_counts:
                engine_gpu_offsets.append(offset)
                offset += count

        total_actor_gpus = self.args.actor_num_nodes * self.args.actor_num_gpus_per_node
        # Unlike Megatron's mixed colocated/distributed updater, TorchTitan's
        # NPU IPC path requires every rollout engine to be colocated.
        if any(offset + count > total_actor_gpus for offset, count in zip(
            engine_gpu_offsets, engine_gpu_counts, strict=True
        )):
            raise RuntimeError("TorchTitan IPC updater only supports fully colocated rollout engines.")

        rank = dist.get_rank()
        if self._ipc_gather_group is None:
            # Keep the group construction identical to the Megatron backend:
            # every rank creates every slot group, while only the local slot
            # retains its group handle and source rank.
            for offset, count in zip(engine_gpu_offsets, engine_gpu_counts, strict=True):
                group_ranks = list(range(offset, offset + count))
                new_group = dist.new_group(ranks=group_ranks, backend="gloo")
                if rank in group_ranks:
                    self._ipc_gather_group = new_group
                    self._ipc_gather_src = offset

        self._ipc_engine = None
        for engine, start, count in zip(
            rollout_engines, engine_gpu_offsets, engine_gpu_counts, strict=True
        ):
            if start <= rank < start + count:
                self._ipc_engine = engine
                break
        if self._ipc_engine is None:
            raise RuntimeError(f"Training rank {rank} is not assigned to a colocated rollout engine.")

        if rank == 0:
            init_info = {"packed": True} if self._packed else {}
            ray.get([
                engine.init_weight_transfer_engine.remote({"init_info": init_info})
                for engine in rollout_engines
                if engine not in self.rollout_engines
            ])
        self.rollout_engines = rollout_engines

    @torch.no_grad()
    def update_weights(self) -> None:
        if self._ipc_engine is None or self._ipc_gather_src is None:
            raise RuntimeError("connect_rollout_engines must run before update_weights.")

        self.weight_version += 1
        rank = dist.get_rank()
        if rank == 0 and not self.args.offload_rollout:
            # sleep() already paused and cleared the offloaded engines. A DP
            # pause here would execute dummy forwards before KV restoration.
            flush_cache = should_flush_cache(
                self.args.flush_cache_interval,
                self.weight_version,
                getattr(self.args, "update_weight_start_version", 0),
            )
            mode = "abort" if flush_cache else "in_place"
            ray.get([engine.pause_generation.remote(mode=mode) for engine in self.rollout_engines])
            if flush_cache:
                ray.get([engine.flush_cache.remote() for engine in self.rollout_engines])
            else:
                ray.get([engine.invalidate_unsalted_prefix_cache.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

        if rank == self._ipc_gather_src:
            # get_hf_per_tensor emits checkpoint names/layouts, including packed
            # experts and scales. Let the model loader shard and postprocess them.
            ray.get(self._ipc_engine.start_weight_update.remote())
        dist.barrier(group=get_gloo_group())

        send_bucket = self._send_bucket
        vmm_exporter = None
        if self._packed or getattr(self.args, "offload_train", False):
            from vllm_ascend.distributed.weight_transfer.vmm_ipc import VmmWeightExporter

            # Packed buffers need VMM even while the training model is asleep:
            # exporting an ordinary buffer requires a torch_npu IPC event.
            # Unpacked reload retains its exported storage through FINISH.
            vmm_exporter = VmmWeightExporter()
            send_bucket = partial(send_bucket, vmm_exporter=vmm_exporter)

        try:
            limit = int(getattr(self.args, "update_weight_buffer_size", 512 * 1024 * 1024))
            # Buckets are transport chunks. Keep the reload session open until
            # all layers have arrived so FINISH never sees an incomplete layer.
            for bucket in _iter_weight_buckets(self._weights_iter_factory(), limit, by_layer=self._packed):
                send_bucket(bucket)
            dist.barrier(group=get_gloo_group())
            torch.npu.synchronize()

            if rank == self._ipc_gather_src:
                ray.get(self._ipc_engine.finish_weight_update.remote(weight_version=str(self.weight_version)))
                if vmm_exporter is not None and not self._packed:
                    logger.info("Weight sync exported %d mapped NPU allocations", vmm_exporter.allocation_count)
            dist.barrier(group=get_gloo_group())
        finally:
            if vmm_exporter is not None:
                vmm_exporter.close()

        # Split wake restores weights before this update and KV cache afterwards.
        # Keep scheduling paused until rollout_manager.onload_kv() completes.
        if rank == 0 and not self.args.offload_rollout:
            ray.get([engine.continue_generation.remote() for engine in self.rollout_engines])
        dist.barrier(group=get_gloo_group())

    def capture_train_forward_weights(self, rollout_id: int) -> None:
        """IPC transfer does not currently emit weight-consistency manifests."""
        del rollout_id

    def _send_bucket(
        self, bucket: list[tuple[str, torch.Tensor]], *, vmm_exporter: VmmWeightExporter | None = None
    ) -> None:
        """Send one bucket using the slot-local trainer ranks.

        Vime owns the reload session. Packed mode exports one buffer for this
        bucket and waits for the receiver to synchronize its owned copies.
        """
        from vllm.distributed.weight_transfer.base import WeightSource
        from vllm.distributed.weight_transfer.clients import HTTPVLLMWeightSyncClient
        from vllm_ascend.distributed.weight_transfer.npu_ipc_engine import NPUIPCTrainerWeightTransferEngine

        url = ray.get(self._ipc_engine.get_url.remote())
        if url is None:
            raise RuntimeError("NPU IPC colocate requires a vLLM engine HTTP URL")

        process_group = self._ipc_gather_group
        gather_src = self._ipc_gather_src
        is_sender = dist.get_rank() == gather_src

        class _BucketSource(WeightSource):
            def __iter__(self):
                return iter(bucket)

            def metadata(self) -> list:
                # The NPU IPC engine only iterates the source on the send path.
                return []

        class _SlotScopedNPUIPCTrainerEngine(NPUIPCTrainerWeightTransferEngine):
            """NPU IPC trainer engine scoped to one colocation slot's group.

            The stock engine all-gathers IPC handles over the default process
            group and treats global rank 0 as the sender. VIME's colocated layout
            groups each engine slot's co-located ranks (``_ipc_gather_group``) and
            lets that slot's source rank ship, so thread the slot group through
            the collectives.
            """

            def __init__(self, *, process_group=None, **kwargs):
                super().__init__(**kwargs)
                self._process_group = process_group
                self._packed_send_error = None

            @staticmethod
            def _merge_gathered_handles(handles, gathered):
                merged = []
                for param_idx in range(len(handles)):
                    merged_handle = {}
                    for rank_handles in gathered:
                        if rank_handles is not None:
                            merged_handle.update(rank_handles[param_idx])
                    merged.append(merged_handle)
                return merged

            def send(self, source):
                return self._send(source)

            def post_send_sync(self) -> None:
                self._post_send_sync()

            def _all_gather_and_merge_handles(self, handles):
                pg = self._process_group
                if not torch.distributed.is_initialized() or torch.distributed.get_world_size(group=pg) == 1:
                    return handles
                world_size = torch.distributed.get_world_size(group=pg)
                gathered = [None] * world_size
                if self.packed:
                    metadata = tuple((name, weight.shape, weight.dtype) for name, weight in bucket)
                    torch.distributed.all_gather_object(gathered, (metadata, handles), group=pg)
                    if any(other != metadata for other, _ in gathered):
                        raise RuntimeError("Packed TorchTitan IPC ranks disagree on bucket metadata.")
                    gathered = [rank_handles for _, rank_handles in gathered]
                else:
                    torch.distributed.all_gather_object(gathered, handles, group=pg)
                torch.distributed.barrier(group=pg)
                torch.npu.synchronize()
                if self.is_sender:
                    return self._merge_gathered_handles(handles, gathered)
                return [{} for _ in handles]

            def _do_send(self, **kwargs):
                if not self.packed:
                    return super()._do_send(**kwargs)
                try:
                    super()._do_send(**kwargs)
                except Exception as error:
                    # Peers are waiting for this bucket's status and cannot
                    # continue if the engine rejected the transfer.
                    self._packed_send_error = str(error) or type(error).__name__
                return None

            def _post_send_sync(self) -> None:
                pg = self._process_group
                multi_rank = dist.is_initialized() and dist.get_world_size(group=pg) > 1
                if self.packed:
                    status = [self._packed_send_error]
                    if multi_rank:
                        dist.broadcast_object_list(status, src=gather_src, group=pg)
                    if status[0] is not None:
                        raise RuntimeError(f"Packed TorchTitan IPC update failed: {status[0]}")
                elif multi_rank:
                    dist.barrier(group=pg)
                torch.npu.synchronize()

        engine = _SlotScopedNPUIPCTrainerEngine(
            client=HTTPVLLMWeightSyncClient(url),
            source=_BucketSource(),
            is_sender=is_sender,
            packed=self._packed,
            packed_buffer_size_bytes=sum(weight.nbytes for _, weight in bucket),
            vmm_exporter=vmm_exporter,
            process_group=process_group,
        )
        logger.debug("Sending %d TorchTitan tensors to colocated vLLM engine", len(bucket))
        weight_refs = None
        try:
            weight_refs = engine.send(engine.source)
            if not self._packed:
                engine.post_send_sync()
        finally:
            # IPC rebuild handles do not own the sender storage. Keep the
            # contiguous tensors alive through the slot barrier, then release
            # the bucket before the iterator materializes the next one.
            del weight_refs
            bucket.clear()
