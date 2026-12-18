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

"""torchtitan weight iteration and HF format conversion utilities."""
import logging
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.utils.stateless import _reparametrize_module
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor

from ..weights_backuper import TitanWeightsBackuper, _live_tensors
from .weight_sync_filter import WeightSyncFilter
from .weight_quantization import iter_block_mx_tensors, iter_named_tensors, quantize_and_gather_weight, view_as_uint8

logger = logging.getLogger(__name__)


def _state_dict_sections(model):
    for name, child in model.named_children():
        if isinstance(child, (nn.ModuleDict, nn.ModuleList)):
            for sub_name, sub in child.named_children():
                yield sub, f"{name}.{sub_name}.", True
        else:
            yield child, f"{name}.", True
    yield model, "", False


def _section_state_dict(module, prefix, recurse, fsdp_param_dtypes):
    if recurse and fsdp_param_dtypes is None:
        return module.state_dict(prefix=prefix)
    state = _FSDPExportStateDict(fsdp_param_dtypes) if fsdp_param_dtypes is not None else {}
    if recurse:
        return module.state_dict(destination=state, prefix=prefix, keep_vars=True)
    state.update(module.named_parameters(recurse=False))
    state.update(module.named_buffers(recurse=False))
    return state


def _state_dict_chunks(model, *, fsdp_param_dtypes=None):
    """Yield one transformer block at a time, with keys matching the whole-model state dict."""
    for module, prefix, recurse in _state_dict_sections(model):
        state = _section_state_dict(module, prefix, recurse, fsdp_param_dtypes)
        if state:
            yield state


class _FSDPExportStateDict(OrderedDict):
    """Apply FSDP forward dtypes before save hooks split or rename parameters."""

    def __init__(self, param_dtypes):
        super().__init__()
        self._param_dtypes = param_dtypes
        self._metadata = OrderedDict()

    @torch.no_grad()
    def __setitem__(self, name, tensor):
        dtype = (
            self._param_dtypes.get(id(tensor))
            if isinstance(self._param_dtypes, dict)
            else self._param_dtypes
        )
        if dtype is not None and tensor.is_floating_point():
            local_tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
            if isinstance(local_tensor, nn.Parameter):
                local_tensor = local_tensor.data
            if not callable(getattr(local_tensor, "to_inference_weight", None)):
                tensor = tensor.to(dtype)
        super().__setitem__(name, tensor)


def _collect_fsdp_param_dtypes(model_parts):
    """Map current sharded parameters to their effective FSDP forward dtypes."""
    dtypes = {}
    # No public API exposes each parameter's effective FSDP dtype.
    for model in model_parts:
        state = fully_shard.state(model)
        state._lazy_init()
        for fsdp_state in state._state_ctx.all_states:
            for group in fsdp_state._fsdp_param_groups:
                for param in group.fsdp_params:
                    if param.param_dtype is not None:
                        dtypes[id(param.sharded_param)] = param.param_dtype
    return dtypes


def _hf_params_dict(model_parts, sd_adapter, raw_params=None, *, fsdp_param_dtypes=None, tie_head=True):
    """Build the full HF state for EP export and precision guard.

    EP export needs every expert tensor in hand to pair with the names gathered from the
    other EP ranks. Non-EP export streams through _state_dict_chunks.

    The state dict comes from the module, not from DCP's ``get_model_state_dict``: ``to_hf``
    expects the keys the state-dict hooks produce (``FusedQKVLinear`` presents ``wqkv`` as
    ``wq`` / ``wk`` / ``wv``), which DCP's attribute walk cannot resolve.

    Optional ``raw_params`` must use the same state-dict keys, allowing gradients and optimizer
    state to share this path.
    """
    if raw_params is not None:
        params = _FSDPExportStateDict(fsdp_param_dtypes) if fsdp_param_dtypes is not None else {}
        params.update(raw_params)
    else:
        params = {}
        for model in model_parts:
            for chunk in _state_dict_chunks(model, fsdp_param_dtypes=fsdp_param_dtypes):
                params.update(chunk)

    if sd_adapter is not None:
        params = sd_adapter.to_hf(params)

    if tie_head and "model.embed_tokens.weight" in params and "lm_head.weight" not in params:
        params["lm_head.weight"] = params["model.embed_tokens.weight"]

    return params


TIED_EMBED = "model.embed_tokens.weight"
TIED_HEAD = "lm_head.weight"


def _tied_head_missing(saw_embedding, saw_head):
    """True when the head must be synthesized from a tied embedding table.

    Export asks about tensors, the pre-check about names: one rule, one answer.
    """
    return saw_embedding and not saw_head


def _move_local_weight(weight, device):
    if weight.device == device:
        return weight
    flatten = getattr(weight, "__tensor_flatten__", None)
    if callable(flatten):
        names, metadata = flatten()
        tensors = {
            name: _move_local_weight(getattr(weight, name), device) for name in names
        }
        return type(weight).__tensor_unflatten__(tensors, metadata, weight.shape, weight.stride())
    raw = view_as_uint8(weight)
    if raw.dtype != weight.dtype:
        return raw.to(device=device).view(weight.dtype)
    return weight.to(device=device)


class _CpuWeightShard:
    def __init__(self, weight, host):
        self.layout = None
        if isinstance(weight, DTensor):
            self.layout = (weight.device_mesh, weight.placements, weight.shape, weight.stride())
        self.host = host

    def materialize(self, device):
        weight = _move_local_weight(self.host, torch.device(device))
        if self.layout is None:
            return weight
        mesh, placements, shape, stride = self.layout
        return DTensor.from_local(weight, mesh, placements, run_check=False, shape=shape, stride=stride)


class CpuWeightSnapshot:
    """Use the actor's original-dtype CPU shards for both restore and IPC export."""

    def __init__(self, model_parts, sd_adapter, *, fsdp_param_dtypes=None, backuper=None):
        self.model_parts = model_parts
        self.sd_adapter = sd_adapter
        self.fsdp_param_dtypes = fsdp_param_dtypes or {}
        self.backuper = backuper if backuper is not None else TitanWeightsBackuper(model_parts)

    def capture(self):
        started = time.monotonic()
        self.backuper.backup("actor")
        logger.info("CPU IPC weight snapshot captured in %.3f s", time.monotonic() - started)

    def restore(self):
        self.backuper.restore("actor")

    @torch.no_grad()
    def export_chunks(self, device):
        for model, snapshot in zip(self.model_parts, self.backuper.get("actor"), strict=True):
            live = _live_tensors(model)
            host_by_id = {id(tensor): snapshot[name] for name, tensor in live.items()}
            for module, prefix, recurse in _state_dict_sections(model):
                state = self._export_section(module, prefix, recurse, host_by_id, device)
                if state:
                    yield state
                del state

    def _export_section(self, module, prefix, recurse, host_by_id, device):
        # Run state-dict hooks over staging tensors while the original NPU storage
        # is unmapped. Staging keeps the training dtype until the usual export cast.
        live = dict(module.named_parameters(recurse=recurse))
        live.update(module.named_buffers(recurse=recurse))
        staged = {
            name: _CpuWeightShard(tensor, host_by_id[id(tensor)]).materialize(device)
            for name, tensor in live.items()
        }
        dtypes = {
            id(staged[name]): self.fsdp_param_dtypes[id(tensor)]
            for name, tensor in live.items()
            if id(tensor) in self.fsdp_param_dtypes
        }
        with _reparametrize_module(module, staged):
            state = _section_state_dict(module, prefix, recurse, dtypes)
        return self.sd_adapter.to_hf(state) if state and self.sd_adapter is not None else state


@torch.no_grad()
def _get_export_tensors(param, device):
    """Export either inference payload/scale or a full ordinary tensor."""
    local_weight = param.to_local() if isinstance(param, DTensor) else param

    # Wrapper tensors are Tensor subclasses; classify them before ordinary tensors.
    if isinstance(local_weight, nn.Parameter):
        local_weight = local_weight.data
    if callable(getattr(local_weight, "to_inference_weight", None)):
        # Quantized wrappers export packed data and scales.
        return quantize_and_gather_weight(param, device, wrapper=local_weight)
    else:
        # Ordinary parameters only need to be materialized from their FSDP/TP shards.
        return (param.full_tensor() if isinstance(param, DTensor) else param,)


def _ep_all_gather(tensor, ep_group, ep_size):
    """Gather one EP tensor using a HCCL-supported transport dtype."""
    # Make the byte view contiguous: NPU copy kernels do not support every MX dtype.
    transport_tensor = view_as_uint8(tensor).contiguous()
    gathered = [torch.empty_like(transport_tensor) for _ in range(ep_size)]
    dist.all_gather(gathered, transport_tensor, group=ep_group)
    return [item.view(tensor.dtype) for item in gathered]


def mtp_draft_weight(name: str) -> bool:
    """Select checkpoint tensors consumed by the DSV4 draft loader."""
    return name.startswith("mtp.") or name in {"embed.weight", "head.weight"}


def mtp_main_weight(name: str) -> bool:
    return not name.startswith("mtp.")


def _hf_chunks(model_parts, sd_adapter, raw_params, *, param_dtypes, ep_enabled, tie_head):
    """Yield HF chunks in export order; the only place chunks are built.

    Export walks it with tensors, the filter pre-check with dtype conversion off.
    """
    if ep_enabled:
        yield _hf_params_dict(model_parts, sd_adapter, raw_params,
                              fsdp_param_dtypes=param_dtypes, tie_head=tie_head)
        return
    if raw_params is not None:
        chunk = _FSDPExportStateDict(param_dtypes) if param_dtypes is not None else {}
        chunk.update(raw_params)
        # Gradients and optimizer state arrive keyed by model names; callers such as the
        # precision guard expect HF names, so this branch converts like the one below.
        yield sd_adapter.to_hf(chunk) if sd_adapter is not None else chunk
        return
    for model in model_parts:
        for chunk in _state_dict_chunks(model, fsdp_param_dtypes=param_dtypes):
            yield sd_adapter.to_hf(chunk) if sd_adapter is not None else chunk


def _export_plan(model_parts, sd_adapter, raw_params, *, ep_enabled):
    """Return ``(names, expert_names, tied)`` exactly as the export will see them.

    Names only: a dtype cannot rename a weight, so no second converted state dict.
    """
    names, expert_names = [], []
    for chunk in _hf_chunks(model_parts, sd_adapter, raw_params, param_dtypes=None,
                            ep_enabled=ep_enabled, tie_head=False):
        for name in chunk:
            (expert_names if ep_enabled and ".experts." in name else names).append(name)
    tied = _tied_head_missing(TIED_EMBED in names, TIED_HEAD in names)
    if tied:
        # Export synthesizes this name for a tied checkpoint; the check must see it too.
        names.append(TIED_HEAD)
    return names, expert_names, tied


def _check_tied_pair(export_filter, tied):
    """Reject a config that excludes one half of a tied embedding/head pair.

    One tensor under two names: the EP branch would leak it, streaming would drop it.
    """
    if not tied:
        return
    excluded = {name: export_filter.is_excluded(name) for name in (TIED_EMBED, TIED_HEAD)}
    if len(set(excluded.values())) > 1:
        raise RuntimeError(
            f"sync-exclude splits a tied embedding/head pair: {excluded}. "
            "They share one tensor, so exclude both names or neither; excluding one "
            "would either leak it to rollout (expert-parallel export) or drop it "
            "(streaming export), depending on the parallel config."
        )


def _check_expert_patterns(export_filter, expert_names):
    """Reject a pattern that also claims expert weights.

    Under EP they are gathered index-aligned and never reach the filter.
    """
    if not expert_names:
        return
    hit = [p.pattern for p in export_filter.exclude_patterns
           if any(p.search(name) for name in expert_names)]
    if hit:
        raise RuntimeError(
            f"sync-exclude patterns match expert weights, which are synced by design and "
            f"never pass the filter: {hit}. Narrow the pattern to dense names only."
        )


def _validate_export_filter(export_filter, model_parts, sd_adapter, raw_params, *, ep_enabled):
    """Reject a bad pattern, a split tied pair, or an expert pattern before any session."""
    names, expert_names, tied = _export_plan(
        model_parts, sd_adapter, raw_params, ep_enabled=ep_enabled,
    )
    _check_tied_pair(export_filter, tied)
    # Before validate_names: an expert-only pattern matches no dense name and would
    # otherwise be reported as a typo.
    _check_expert_patterns(export_filter, expert_names)
    export_filter.validate_names(names)


def get_hf_per_tensor(
    model_parts,
    sd_adapter,
    device,
    *,
    param_dtype: torch.dtype | None = None,
    fsdp_param_dtypes=None,
    parallel_dims=None,
    raw_params=None,
    yield_experts_on_all_ranks=False,
    use_block_mx_quant: bool = False,
    cpu_snapshot=None,
    sync_exclude_patterns: list[str] | None = None,
) -> Callable[..., Iterator[tuple[str, torch.Tensor]]]:
    """Return a reusable HF weight factory; all ranks must consume each iterator.

    Use either a uniform ``param_dtype`` or collected per-parameter FSDP dtypes.

    ``sync_exclude_patterns`` builds the filter here, applied to final HF names after
    ``to_hf`` and before ``_get_export_tensors``; expert EP params are never filtered.
    """
    format_tensors = iter_block_mx_tensors if use_block_mx_quant else iter_named_tensors
    export_filter = (
        WeightSyncFilter(sync_exclude_patterns, strict=True) if sync_exclude_patterns else None
    )
    if export_filter is not None:
        # A typo must fail here: the session below streams buckets on every rank, and the
        # colocated path never reaches finish_weight_update() if the iterator raises.
        # The same predicate the export uses, so check and export agree on the branch.
        _validate_export_filter(
            export_filter, model_parts, sd_adapter, raw_params,
            ep_enabled=_get_ep_group(parallel_dims)[0] is not None,
        )

    def _iter_weights(*, name_filter=None):
        ep_group, ep_size = _get_ep_group(parallel_dims)
        param_dtypes = param_dtype if param_dtype is not None else fsdp_param_dtypes
        if cpu_snapshot is not None:
            # The snapshot already runs to_hf per section; names match _hf_chunks.
            chunks = cpu_snapshot.export_chunks(device)
        else:
            chunks = _hf_chunks(model_parts, sd_adapter, raw_params, param_dtypes=param_dtypes,
                                ep_enabled=ep_group is not None, tie_head=True)
        expert_params, tied_embedding, saw_lm_head = [], None, False
        round_log = export_filter.begin_round() if export_filter is not None else None
        for chunk in chunks:
            for name, param in chunk.items():
                if name_filter is not None and not name_filter(name):
                    continue
                if ep_group is not None and ".experts." in name:
                    expert_params.append((name, param))
                    continue
                saw_lm_head = saw_lm_head or name == TIED_HEAD
                # Filter before materialization: an excluded weight costs no gather and
                # derives no quantized scale, and every rank decides alike.
                if round_log is not None and not round_log.should_export(name):
                    continue
                export_tensors = _get_export_tensors(param, device)
                if name == TIED_EMBED:
                    tied_embedding = param if cpu_snapshot is not None else export_tensors
                yield from format_tensors(name, export_tensors)

            if cpu_snapshot is not None and ep_group is not None:
                yield from _iter_ep_weights(
                    expert_params, ep_group, ep_size, device, yield_experts_on_all_ranks, format_tensors
                )
                expert_params.clear()
            del chunk

        # Tied lm_head is synthesized from the embedding; ask name_filter, then the filter.
        if (
            _tied_head_missing(tied_embedding is not None, saw_lm_head)
            and (name_filter is None or name_filter(TIED_HEAD))
        ):
            if round_log is None or round_log.should_export(TIED_HEAD):
                if cpu_snapshot is not None:
                    tied_embedding = _get_export_tensors(tied_embedding, device)
                yield from format_tensors(TIED_HEAD, tied_embedding)
        if ep_group is not None and cpu_snapshot is None:
            yield from _iter_ep_weights(
                expert_params, ep_group, ep_size, device, yield_experts_on_all_ranks, format_tensors
            )
        if round_log is not None:
            logger.info("[sync-exclude] %s", round_log.summary())

    return _iter_weights


def _iter_ep_weights(expert_params, ep_group, ep_size, device, yield_experts_on_all_ranks, format_tensors):
    ep_names = [None] * ep_size
    dist.all_gather_object(ep_names, [name for name, _ in expert_params], group=ep_group)
    assert all(len(names) == len(expert_params) for names in ep_names), (
        f"EP ranks hold different expert counts {[len(names) for names in ep_names]}; "
        "names and tensors would be paired wrongly"
    )
    is_src = not dist.is_initialized() or dist.get_rank() == 0
    for index, (_, param) in enumerate(expert_params):
        # Restore TP/FSDP shards before gathering experts across EP ranks.
        export_tensors = _get_export_tensors(param, device)
        gathered = [_ep_all_gather(tensor, ep_group, ep_size) for tensor in export_tensors]
        if is_src or yield_experts_on_all_ranks:
            for ep_rank, expert_tensors in enumerate(zip(*gathered)):
                yield from format_tensors(ep_names[ep_rank][index], expert_tensors)


def _get_ep_group(parallel_dims):
    """Return (ep_group, ep_size) or (None, 1) when EP is not enabled."""
    if parallel_dims is None or parallel_dims.ep <= 1:
        return None, 1
    ep_mesh = parallel_dims.get_optional_mesh(["ep"])
    ep_group = ep_mesh.get_group() if ep_mesh is not None else None
    return ep_group, parallel_dims.ep
