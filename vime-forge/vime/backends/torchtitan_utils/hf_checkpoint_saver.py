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

"""Run a TorchTitan HF export and synchronize recoverable export failures."""

import json
import logging
import os
import shutil
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from safetensors import SafetensorError
from safetensors.torch import save_file

from vime.utils.distributed_utils import get_gloo_group

logger = logging.getLogger(__name__)

# Flush the HF export into a new safetensors shard once the pending CPU tensors reach this size.
_HF_EXPORT_SHARD_BYTES = 10 * 1024**3
_HF_WEIGHT_FILE_NAMES = {
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
}
_HF_WEIGHT_FILE_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack")
_HF_EXPORT_TENSOR_CONVERSION_RULES = {
    ".ffn.gate.tid2eid": torch.int32,
}


class HFExportError(RuntimeError):
    """An optional HF output could not be written or published."""


def _finalize_shard_names(path: Path, count: int) -> dict[str, str]:
    rename_map = {}
    for index in range(1, count + 1):
        old = f"model-{index:05d}.safetensors"
        new = f"model-{index:05d}-of-{count:05d}.safetensors"
        os.replace(path / old, path / new)
        rename_map[old] = new
    return rename_map


class _HFShardWriter:
    """Accumulate CPU tensors into bounded safetensors shards."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.shard: dict[str, torch.Tensor] = {}
        self.weight_map: dict[str, str] = {}
        self.shard_bytes = 0
        self.shard_id = 1
        self.total_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        if name in self.shard or name in self.weight_map:
            raise HFExportError(f"Duplicate HF tensor while saving: {name}")
        nbytes = tensor.numel() * tensor.element_size()
        if self.shard and self.shard_bytes + nbytes > _HF_EXPORT_SHARD_BYTES:
            self.flush()
        self.shard[name] = tensor
        self.shard_bytes += nbytes

    def discard_pending(self) -> None:
        self.shard = {}
        self.shard_bytes = 0

    def flush(self) -> None:
        if not self.shard:
            return
        filename = f"model-{self.shard_id:05d}.safetensors"
        try:
            save_file(self.shard, self.path / filename, metadata={"format": "pt"})
        except (OSError, SafetensorError) as exc:
            raise HFExportError(f"Could not write {filename}: {exc}") from exc
        self.weight_map.update({name: filename for name in self.shard})
        logger.info(
            "torchtitan HF shard saved: %s (%.2f GiB, %d tensors)",
            filename,
            self.shard_bytes / 1024**3,
            len(self.shard),
        )
        self.total_bytes += self.shard_bytes
        self.discard_pending()
        self.shard_id += 1

    def finalize(self) -> dict:
        """Rename completed shards and return their index for publication."""
        if not self.weight_map:
            raise ValueError("No HF tensors were produced during export")
        rename_map = _finalize_shard_names(self.path, self.shard_id - 1)
        weight_map = {name: rename_map[filename] for name, filename in self.weight_map.items()}
        return {"metadata": {"total_size": self.total_bytes}, "weight_map": weight_map}


def _convert_tensor_for_hf_export(name: str, tensor: torch.Tensor) -> torch.Tensor:
    """Convert the special HF tensor dtype and packed dtypes for storage."""
    cpu_tensor = tensor.detach().cpu().contiguous()
    for suffix, target_dtype in _HF_EXPORT_TENSOR_CONVERSION_RULES.items():
        if not name.endswith(suffix):
            continue
        if cpu_tensor.dtype != target_dtype:
            converted = cpu_tensor.to(target_dtype)
            if not torch.equal(converted.to(dtype=cpu_tensor.dtype), cpu_tensor):
                raise HFExportError(
                    f"Values in {name} cannot be represented as {target_dtype}; "
                    "refusing lossy HF export"
                )
            cpu_tensor = converted
        break
    if cpu_tensor.dtype in (torch.float4_e2m1fn_x2, torch.float8_e8m0fnu):
        cpu_tensor = cpu_tensor.view(torch.uint8)
    return cpu_tensor


def _drain_and_write_hf_tensors(tensors, writer: _HFShardWriter | None) -> HFExportError | None:
    """Drain all tensors and stream rank zero's tensors to the shard writer."""
    write_error: HFExportError | None = None
    for name, tensor in tensors:
        if writer is not None and write_error is None:
            try:
                writer.add(name, _convert_tensor_for_hf_export(name, tensor))
            except Exception as error:  # noqa: BLE001
                # Keep draining: remaining tensors still drive collectives on every rank.
                writer.discard_pending()
                write_error = HFExportError(
                    f"{type(error).__name__} while processing {name!r}: {error}"
                )
        del tensor
    if writer is not None and write_error is None:
        try:
            writer.flush()
        except Exception as error:  # noqa: BLE001
            writer.discard_pending()
            write_error = (
                error
                if isinstance(error, HFExportError)
                else HFExportError(f"{type(error).__name__} while flushing final HF shard: {error}")
            )
    return write_error


def _collect_and_write_hf_tensors(tensor_factory, writer):
    """Collect tensors on all ranks and synchronize tensor-stage errors."""
    tensor_error = None
    rank_zero_write_error = None
    records = [None]
    try:
        rank_zero_write_error = _drain_and_write_hf_tensors(tensor_factory(), writer)
    except Exception as exc:
        if writer is not None:
            writer.discard_pending()
        tensor_error = RuntimeError(
            f"{type(exc).__name__} while collecting HF tensors: {exc}"
        )
    finally:
        message = str(tensor_error) if tensor_error is not None else None
        if dist.is_initialized():
            try:
                group = get_gloo_group()
                records = [None] * dist.get_world_size(group)
                dist.all_gather_object(records, message, group=group)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError("Failed to gather HF export error states") from exc
        else:
            records = [message]
    for rank, message in enumerate(records):
        if message is not None:
            raise RuntimeError(
                f"HF export tensor collection failed on rank {rank}: {message}"
            ) from tensor_error
    return rank_zero_write_error


def _raise_if_rank_zero_failed(stage: str, error: Exception | None) -> None:
    """Broadcast a rank-zero export error and raise it consistently on all ranks."""
    status = [f"{type(error).__name__}: {error}" if error is not None else None]
    if dist.is_initialized():
        try:
            dist.broadcast_object_list(status, src=0, group=get_gloo_group())
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Failed to broadcast HF export {stage} status") from exc
    if status[0] is not None:
        raise HFExportError(f"HF export {stage} failed: {status[0]}") from error


def _is_hf_weight_file(path: Path) -> bool:
    return path.name in _HF_WEIGHT_FILE_NAMES or path.name.endswith(_HF_WEIGHT_FILE_SUFFIXES)


def _copy_hf_assets(source: Path, output: Path) -> None:
    """Copy top-level assets and named chat templates from the source checkpoint."""
    for item in chain(source.iterdir(), source.glob("chat_templates/*.jinja")):
        if not item.is_file() or _is_hf_weight_file(item):
            continue
        dest = output / item.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, dest)


def _clear_existing_hf_weights(path: Path) -> None:
    """Remove weight artifacts before writing a fresh HF export."""
    for item in path.iterdir():
        if item.is_file() and _is_hf_weight_file(item):
            item.unlink()


def _prepare_hf_export(hf_checkpoint, output_dir):
    source = Path(hf_checkpoint).resolve()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    _clear_existing_hf_weights(output)
    _copy_hf_assets(source, output)
    return output, _HFShardWriter(output)


def _finalize_and_publish_hf_export(writer, output):
    """Finalize shards and publish the index last."""
    index_data = writer.finalize()
    with TemporaryDirectory(dir=output, prefix=".hf-meta-") as tmp:
        index_path = Path(tmp) / "model.safetensors.index.json"
        with index_path.open("w", encoding="utf-8") as file:
            json.dump(index_data, file, indent=2)
        os.replace(index_path, output / index_path.name)


def save_hf_model_to_path(tensor_factory, hf_checkpoint, output_dir):
    is_rank0 = not dist.is_initialized() or dist.get_rank() == 0
    writer = None
    output = None
    if is_rank0:
        output, writer = _prepare_hf_export(hf_checkpoint, output_dir)

    collect_and_write_error = _collect_and_write_hf_tensors(tensor_factory, writer)
    _raise_if_rank_zero_failed("collect and write", collect_and_write_error)

    publication_error = None
    if is_rank0:
        try:
            _finalize_and_publish_hf_export(writer, output)
        except Exception as error:  # noqa: BLE001
            publication_error = error
    _raise_if_rank_zero_failed("publication", publication_error)
