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
"""Qwen3.8-27B Agentic SFT recipe with offline-tokenized FFD packing on TorchTitan-NPU.

Data flow:
  1. `prepare_agentic_data.py` writes a single merged tokenized JSONL (`input_ids`,
     unshifted `labels` with `-100` masks including excluded failed tool calls) and
     its byte-offset `.index.json`.
  2. Every rank deterministically computes the exact same First-Fit-Decreasing (FFD)
     pack plan from `.index.json` (zero communication, verified by `plan_hash`).
  3. TorchTitan passes the batch mesh (`dp_world_size = dp_replicate * dp_shard`,
     e.g., 2 on 1 node or 4 on 2 nodes) to `PackedTrajectoryDataLoader`. All 8 CP
     ranks in the same DP group read the same pack via `seek(offset) + read(bytes)`,
     apply a single intra-document causal shift, reset `positions` per document, and
     let TorchTitan slice sequences into 8 contiguous CP segments.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import importlib
from importlib.metadata import distribution
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
from typing import TYPE_CHECKING, Any
import zlib


def _preload_npu_backend() -> None:
    # Register the NPU backend and patches BEFORE TorchTitan resolves device_type at import time.
    for module_name in ("torch", "torch_npu", "torchtitan_npu"):
        importlib.import_module(module_name)


if __name__ == "__main__" and os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD") == "0":
    _preload_npu_backend()

IGNORE_INDEX = -100

if TYPE_CHECKING:
    from torchtitan.trainer import Trainer


class JsonlRecords:
    """Byte-offset random-access reader for offline-tokenized Agentic SFT JSONL."""

    def __init__(self, path: str | Path, max_tokens: int = 262144) -> None:
        self.path = Path(path)
        self.index_path = self.path.with_suffix(".index.json")
        if not self.path.is_file():
            raise FileNotFoundError(f"Tokenized JSONL not found: {self.path}")
        if not self.index_path.is_file():
            raise FileNotFoundError(
                f"Companion index not found: {self.index_path}. "
                "Generate it with npu_opgen/agentic_sft/data_process/prepare_agentic_data.py."
            )
        self.manifest = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.entries: list[dict[str, Any]] = self.manifest["index"]
        if self.path.stat().st_size != self.manifest["bytes"]:
            raise ValueError(
                f"JSONL size differs from index: actual={self.path.stat().st_size}, "
                f"indexed={self.manifest['bytes']}"
            )
        if self.manifest.get("labels_pre_shifted", False):
            raise ValueError("Expected unshifted labels (labels_pre_shifted=false)")
        over = [e for e in self.entries if e["tokens"] > max_tokens]
        if over:
            raise ValueError(
                f"{len(over)} record(s) exceed capacity={max_tokens}, e.g. "
                f"{over[0]['id']} ({over[0]['tokens']} tokens). "
                "Re-run prepare_agentic_data.py with --max-tokens matching SEQ_LEN."
            )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        entry = self.entries[idx]
        with self.path.open("rb") as handle:
            handle.seek(entry["offset"])
            row = json.loads(handle.read(entry["bytes"]))
        if "input_ids" not in row or "labels" not in row:
            raise ValueError(
                f"Record {entry['id']} is missing pre-tokenized input_ids/labels. "
                "Run data_process/prepare_agentic_data.py first."
            )
        if row["id"] != entry["id"] or len(row["input_ids"]) != entry["tokens"]:
            raise ValueError(
                f"Index mismatch at row {idx}: id={row['id']} vs {entry['id']}, "
                f"tokens={len(row['input_ids'])} vs {entry['tokens']}"
            )
        if len(row["labels"]) != len(row["input_ids"]):
            raise ValueError(f"Record {row['id']}: len(labels) != len(input_ids)")
        return row

    def verify_sha256(self) -> None:
        hasher = hashlib.sha256()
        with self.path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(block)
        if hasher.hexdigest() != self.manifest["sha256"]:
            raise ValueError("Tokenized JSONL SHA-256 differs from its index")


def aligned_targets(row: dict[str, Any]) -> list[int]:
    """Perform the single intra-document causal shift so logits[t] predicts labels[t+1]."""

    return row["labels"][1:] + [IGNORE_INDEX]


def make_ffd_plan(
    lengths: list[int],
    capacity: int,
) -> tuple[list[list[int]], str]:
    """Deterministic First-Fit-Decreasing pack plan shared identically by all ranks."""

    order = sorted(range(len(lengths)), key=lambda idx: (-lengths[idx], idx))
    packs: list[list[int]] = []
    used: list[int] = []
    for idx in order:
        length = lengths[idx]
        if length > capacity:
            raise ValueError(f"Record index {idx} has {length} tokens > capacity {capacity}")
        placed = False
        for bin_idx, current in enumerate(used):
            if current + length <= capacity:
                packs[bin_idx].append(idx)
                used[bin_idx] = current + length
                placed = True
                break
        if not placed:
            packs.append([idx])
            used.append(length)
    plan_hash = hashlib.sha256(
        json.dumps(packs, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return packs, plan_hash


def assemble_pack(
    records: JsonlRecords,
    doc_indices: list[int],
    *,
    capacity: int,
    pad_multiple: int,
    pad_token_id: int,
    pad_to_capacity: bool,
) -> tuple[list[int], list[int], list[int], dict[str, int]]:
    """Assemble one packed sample with intra-document shift, per-doc positions, and padding."""

    ids: list[int] = []
    positions: list[int] = []
    targets: list[int] = []
    supervised = 0

    for doc_idx in doc_indices:
        row = records[doc_idx]
        doc_ids = row["input_ids"]
        doc_targets = aligned_targets(row)
        doc_len = len(doc_ids)
        ids.extend(doc_ids)
        positions.extend(range(doc_len))
        targets.extend(doc_targets)
        supervised += sum(1 for tok in doc_targets if tok != IGNORE_INDEX)

    raw_tokens = len(ids)
    if raw_tokens > capacity:
        raise ValueError(f"Assembled pack has {raw_tokens} tokens > capacity {capacity}")

    if pad_to_capacity:
        target_len = capacity
    elif raw_tokens == 0:
        target_len = pad_multiple
    else:
        target_len = min(capacity, math.ceil(raw_tokens / pad_multiple) * pad_multiple)

    extra = target_len - raw_tokens
    if extra > 0:
        ids.extend([pad_token_id] * extra)
        targets.extend([IGNORE_INDEX] * extra)
        # Padding starts at position 0 so varlen attention / GDN treats it as an isolated segment.
        positions.extend(range(extra))

    stats = {
        "docs": len(doc_indices),
        "tokens": raw_tokens,
        "padded": extra,
        "supervised": supervised,
    }
    return ids, positions, targets, stats


try:
    from torchtitan.components.dataloader import BaseDataLoader as _BaseDataLoader
    from torchtitan.tools.logging import logger as _logger
except ImportError:  # Allows standalone unit testing without TorchTitan installed.
    import logging

    class _BaseDataLoader:  # type: ignore[no-redef]
        @dataclass(kw_only=True, slots=True)
        class Config:
            pass

    _logger = logging.getLogger(__name__)


def _validate_loader_config(
    config: PackedTrajectoryDataLoader.Config,
    dp_rank: int,
    dp_world_size: int,
    local_batch_size: int,
) -> None:
    if not config.jsonl_path:
        raise ValueError("PackedTrajectoryDataLoader requires jsonl_path")
    if local_batch_size != 1:
        raise ValueError("PackedTrajectoryDataLoader requires local_batch_size=1")
    if not (0 <= dp_rank < dp_world_size) or config.epochs < 1 or config.grad_accum < 1:
        raise ValueError("Invalid dp_rank, dp_world_size, epochs, or grad_accum")
    if config.pad_multiple <= 0 or config.capacity % config.pad_multiple != 0:
        raise ValueError(
            f"capacity ({config.capacity}) must be divisible by pad_multiple ({config.pad_multiple})"
        )


class PackedTrajectoryDataLoader(_BaseDataLoader):
    """Deterministic FFD-packed multi-turn trajectory dataloader for TorchTitan-NPU."""

    @dataclass(kw_only=True, slots=True)
    class Config(_BaseDataLoader.Config):
        jsonl_path: str = ""
        capacity: int = 262144
        pad_multiple: int = 512
        pad_to_capacity: bool = False
        pad_token_id: int = 0
        epochs: int = 1
        seed: int = 42
        grad_accum: int = 1

    def __init__(
        self,
        config: PackedTrajectoryDataLoader.Config,
        *,
        dp_rank: int,
        dp_world_size: int,
        local_batch_size: int,
        tokenizer: Any = None,
        **kwargs: Any,
    ) -> None:
        _validate_loader_config(config, dp_rank, dp_world_size, local_batch_size)
        self.config = config
        self.rank = dp_rank
        self.world = dp_world_size
        eos_id = getattr(tokenizer, "eos_id", None) if tokenizer is not None else None
        self.pad_token_id = eos_id if eos_id is not None else config.pad_token_id
        self.records = JsonlRecords(config.jsonl_path, max_tokens=config.capacity)
        lengths = [entry["tokens"] for entry in self.records.entries]
        self.packs, self.plan_hash = make_ffd_plan(lengths, capacity=config.capacity)
        if not self.packs:
            raise ValueError("Tokenized dataset contains 0 packs")

        self.steps_per_epoch = math.ceil(len(self.packs) / (self.world * config.grad_accum))
        self.microsteps = self.steps_per_epoch * config.grad_accum
        self.cursor = 0
        self.cached_epoch = -1
        self.order: list[int] = []
        _logger.info(
            "[OPSFT_PLAN] records=%d packs=%d capacity=%d pad_multiple=%d "
            "dp_world=%d steps_per_epoch=%d epochs=%d plan_hash=%s",
            len(self.records),
            len(self.packs),
            config.capacity,
            config.pad_multiple,
            self.world,
            self.steps_per_epoch,
            config.epochs,
            self.plan_hash[:12],
        )

    def __iter__(self):
        import torch

        total_microsteps = self.microsteps * self.config.epochs
        while self.cursor < total_microsteps:
            epoch, microstep = divmod(self.cursor, self.microsteps)
            if epoch != self.cached_epoch:
                self.order = list(range(len(self.packs)))
                random.Random(self.config.seed + epoch).shuffle(self.order)
                self.cached_epoch = epoch

            item = microstep * self.world + self.rank
            self.cursor += 1
            if item >= len(self.order):
                # Keep equal collective counts at epoch boundaries without repeating data.
                dummy_len = self.config.capacity if self.config.pad_to_capacity else self.config.pad_multiple
                ids = [self.pad_token_id] * dummy_len
                positions = list(range(dummy_len))
                targets = [IGNORE_INDEX] * dummy_len
                stats = {"docs": 0, "tokens": 0, "padded": dummy_len, "supervised": 0}
            else:
                doc_indices = self.packs[self.order[item]]
                ids, positions, targets, stats = assemble_pack(
                    self.records,
                    doc_indices,
                    capacity=self.config.capacity,
                    pad_multiple=self.config.pad_multiple,
                    pad_token_id=self.pad_token_id,
                    pad_to_capacity=self.config.pad_to_capacity,
                )

            _logger.info(
                "[OPSFT_PACK] epoch=%d microstep=%d dp_rank=%d docs=%d tokens=%d padded=%d supervised=%d",
                epoch,
                microstep,
                self.rank,
                stats["docs"],
                stats["tokens"],
                stats["padded"],
                stats["supervised"],
            )
            yield (
                {
                    "input": torch.tensor([ids], dtype=torch.int64),
                    "positions": torch.tensor([positions], dtype=torch.int64),
                },
                torch.tensor([targets], dtype=torch.int64),
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "cursor": self.cursor,
            "dp_rank": self.rank,
            "dp_world_size": self.world,
            "epochs": self.config.epochs,
            "seed": self.config.seed,
            "grad_accum": self.config.grad_accum,
            "sha256": self.records.manifest["sha256"],
            "plan_hash": self.plan_hash,
            "capacity": self.config.capacity,
            "pad_multiple": self.config.pad_multiple,
            "pad_to_capacity": self.config.pad_to_capacity,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        # The dataloader state is replicated, not per-rank: ``cursor`` counts
        # global microsteps (identical on every rank by construction) and each
        # rank derives its own pack index from ``microstep * world + rank``.
        # DCP therefore stores a single entry written by one rank, so
        # ``dp_rank`` is diagnostic only and must not be compared.
        current = self.state_dict()
        for key, expected in current.items():
            if key in ("cursor", "dp_rank"):
                continue
            if state.get(key) != expected:
                raise ValueError(
                    f"Resume dataloader state mismatch on {key!r}: "
                    f"checkpoint={state.get(key)!r} vs current={expected!r}"
                )
        cursor = state.get("cursor", -1)
        if not (0 <= cursor <= self.microsteps * self.config.epochs):
            raise ValueError(f"Invalid resume cursor: {cursor}")
        self.cursor = cursor
        self.cached_epoch = -1


_BASE_GDN_OVERRIDE = "torchtitan_npu.override.qwen3_5.gated_delta.context_parallel"
_FLA_OVERRIDE = (
    "torchtitan_npu.override.qwen3_5.fla.operators",
    {"context_parallel": True, "force_fp32": True},
)
VIRTUAL_OPTIMIZER_OVERRIDE = "torchtitan_npu.override.common.optimizer.virtual"
_VIRTUAL_OPTIMIZER = VIRTUAL_OPTIMIZER_OVERRIDE


@dataclass(frozen=True, slots=True)
class _RuntimeSettings:
    jsonl_path: str
    hf_assets_path: str
    epochs: int
    grad_accum: int
    seed: int
    num_chunks: int
    pad_multiple: int
    pad_to_capacity: bool
    global_batch_size: int
    total_steps: int
    checkpoint_interval: int
    checkpoint_keep: int
    warmup_steps: int
    peak_lr: float
    load_only: bool


def _compute_total_steps(
    jsonl_path: str,
    *,
    capacity: int,
    dp_world_size: int,
    grad_accum: int,
    epochs: int,
) -> int:
    records = JsonlRecords(jsonl_path, max_tokens=capacity)
    packs, _ = make_ffd_plan([e["tokens"] for e in records.entries], capacity=capacity)
    steps_per_epoch = math.ceil(len(packs) / (dp_world_size * grad_accum))
    return steps_per_epoch * epochs


def _resolve_pad_multiple(cp_degree: int, num_chunks: int) -> int:
    min_multiple = cp_degree * num_chunks
    pad_multiple = int(os.environ.get("PAD_MULTIPLE", str(max(512, min_multiple))))
    if pad_multiple % min_multiple != 0:
        raise ValueError(
            f"PAD_MULTIPLE ({pad_multiple}) must be divisible by CP * QWEN_LOSS_NUM_CHUNKS ({min_multiple})"
        )
    return pad_multiple


def _resolve_checkpoint_settings() -> tuple[int, int, bool]:
    checkpoint_interval = int(os.environ.get("CHECKPOINT_INTERVAL", "300"))
    checkpoint_keep = int(os.environ.get("CHECKPOINT_KEEP", "3"))
    if checkpoint_keep and checkpoint_keep < 2:
        raise ValueError("CHECKPOINT_KEEP must be 0 (keep all) or at least 2")
    load_only = os.environ.get("CKPT_LOAD_ONLY", "0") == "1"
    return checkpoint_interval, checkpoint_keep, load_only


def _resolve_runtime_settings(
    *,
    seq_len: int,
    cp_degree: int,
    dp_shard_degree: int,
    default_num_chunks: int,
    default_pad_to_capacity: bool,
) -> _RuntimeSettings:
    jsonl_path = os.environ["TOKENIZED_JSONL"]
    hf_assets_path = os.environ["HF_ASSETS_PATH"]
    epochs = int(os.environ.get("EPOCHS", "3"))
    grad_accum = int(os.environ.get("GRAD_ACCUM", "1"))
    num_chunks = int(os.environ.get("QWEN_LOSS_NUM_CHUNKS", str(default_num_chunks)))
    pad_multiple = _resolve_pad_multiple(cp_degree, num_chunks)
    pad_to_capacity = (
        os.environ.get("PAD_TO_CAPACITY", "1" if default_pad_to_capacity else "0") == "1"
    )
    steps_env = os.environ.get("STEPS", "")
    total_steps = (
        int(steps_env)
        if steps_env
        else _compute_total_steps(
            jsonl_path,
            capacity=seq_len,
            dp_world_size=dp_shard_degree,
            grad_accum=grad_accum,
            epochs=epochs,
        )
    )
    ckpt_interval, ckpt_keep, load_only = _resolve_checkpoint_settings()
    return _RuntimeSettings(
        jsonl_path=jsonl_path,
        hf_assets_path=hf_assets_path,
        epochs=epochs,
        grad_accum=grad_accum,
        seed=int(os.environ.get("SEED", "42")),
        num_chunks=num_chunks,
        pad_multiple=pad_multiple,
        pad_to_capacity=pad_to_capacity,
        global_batch_size=dp_shard_degree * grad_accum,
        total_steps=total_steps,
        checkpoint_interval=ckpt_interval,
        checkpoint_keep=ckpt_keep,
        warmup_steps=int(os.environ.get("WARMUP_STEPS", "20")),
        peak_lr=float(os.environ.get("PEAK_LR", "1e-5")),
        load_only=load_only,
    )


def _apply_data_and_parallel_config(
    config: Trainer.Config,
    rt: _RuntimeSettings,
    *,
    seq_len: int,
    cp_degree: int,
    dp_shard_degree: int,
) -> None:
    config.hf_assets_path = rt.hf_assets_path
    config.dataloader = PackedTrajectoryDataLoader.Config(
        jsonl_path=rt.jsonl_path,
        capacity=seq_len,
        pad_multiple=rt.pad_multiple,
        pad_to_capacity=rt.pad_to_capacity,
        epochs=rt.epochs,
        seed=rt.seed,
        grad_accum=rt.grad_accum,
    )
    config.training = replace(
        config.training,
        seq_len=seq_len,
        local_batch_size=1,
        global_batch_size=rt.global_batch_size,
        steps=rt.total_steps,
        max_norm=1.0,
        mixed_precision_param="bfloat16",
        mixed_precision_reduce="float32",
    )
    config.parallelism = replace(
        config.parallelism,
        context_parallel_degree=cp_degree,
        context_parallel_load_balancer=None,
        data_parallel_shard_degree=dp_shard_degree,
        data_parallel_replicate_degree=1,
        tensor_parallel_degree=1,
        pipeline_parallel_degree=1,
        spmd_backend=os.environ.get("SPMD_BACKEND", "spmd_types"),
        fsdp_reshard_after_forward="always",
    )


def _apply_optimizer_and_ckpt_config(config: Trainer.Config, rt: _RuntimeSettings) -> None:
    from torchtitan.components.optimizer import LRSchedulersContainer, default_adamw

    # Always replace the default in-tree GDN kernel with official FLA (force_fp32);
    # falling back to the default GDN kernel OOMs at 256K sequence length.
    gdn_index = config.override.imports.index(_BASE_GDN_OVERRIDE)
    config.override.imports[gdn_index] = _FLA_OVERRIDE

    if os.environ.get("VIRTUAL_OPTIMIZER", "1") == "1":
        if VIRTUAL_OPTIMIZER_OVERRIDE not in config.override.imports:
            config.override.imports.append(VIRTUAL_OPTIMIZER_OVERRIDE)

    config.loss.num_chunks = rt.num_chunks
    config.optimizer = default_adamw(
        lr=rt.peak_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.0,
        fused=True,
    )
    config.lr_scheduler = LRSchedulersContainer.Config(
        warmup_steps=rt.warmup_steps,
        total_steps=rt.total_steps,
        decay_ratio=1.0,
        decay_type="cosine",
        min_lr_factor=0.1,
    )
    config.checkpoint = replace(
        config.checkpoint,
        enable=True,
        load_only=rt.load_only,
        initial_load_path=rt.hf_assets_path,
        initial_load_in_hf=True,
        initial_load_model_only=True,
        interval=rt.checkpoint_interval,
        last_save_model_only=True,
        last_save_in_hf=True,
        export_dtype="bfloat16",
        async_mode="disabled",
        keep_latest_k=rt.checkpoint_keep,
    )
    config.debug.seed = rt.seed
    config.metrics.log_freq = 1
    config.comm.init_timeout_seconds = int(os.environ.get("INIT_TIMEOUT_SECONDS", "3600"))
    config.comm.train_timeout_seconds = int(os.environ.get("TRAIN_TIMEOUT_SECONDS", "900"))


def _build_agentic_config(
    *,
    seq_len: int,
    cp_degree: int,
    dp_shard_degree: int,
    default_num_chunks: int,
    default_pad_to_capacity: bool = False,
) -> Trainer.Config:
    from torchtitan_npu.models.qwen3_5.config_registry import qwen35_27b_long_text_sft

    rt = _resolve_runtime_settings(
        seq_len=seq_len,
        cp_degree=cp_degree,
        dp_shard_degree=dp_shard_degree,
        default_num_chunks=default_num_chunks,
        default_pad_to_capacity=default_pad_to_capacity,
    )

    # The TorchTitan-NPU long-text base config builds a ChatDataLoader eagerly and
    # reads DATA_FILES at construction time. This recipe replaces that dataloader
    # right below, so a placeholder is enough and no DATA_FILES is required.
    placeholder_data_files = "DATA_FILES" not in os.environ
    if placeholder_data_files:
        os.environ["DATA_FILES"] = os.devnull
    try:
        config = qwen35_27b_long_text_sft()
    finally:
        if placeholder_data_files:
            del os.environ["DATA_FILES"]

    _apply_data_and_parallel_config(
        config,
        rt,
        seq_len=seq_len,
        cp_degree=cp_degree,
        dp_shard_degree=dp_shard_degree,
    )
    _apply_optimizer_and_ckpt_config(config, rt)
    return config


def _resolve_dp_shard_degree(cp_degree: int, default_dp: int) -> int:
    dp_env = os.environ.get("DP_SHARD", "")
    if dp_env:
        dp_degree = int(dp_env)
        if dp_degree < 1:
            raise ValueError(f"DP_SHARD must be >= 1, got {dp_degree}")
        return dp_degree

    nodes_env = os.environ.get("NNODES", "")
    nproc_env = os.environ.get("NPROC_PER_NODE", "")
    if nodes_env or nproc_env:
        nodes = int(nodes_env or "1")
        nproc = int(nproc_env or "16")
        world = nodes * nproc
        if world < cp_degree or world % cp_degree != 0:
            raise ValueError(f"world_size ({world}) must be divisible by CP ({cp_degree})")
        return world // cp_degree

    return default_dp


def qwen38_27b_agentic_256k() -> Trainer.Config:
    """Single-node 16-die 256K Agentic SFT: CP8 x FSDP2, global batch size 2."""

    cp_degree = int(os.environ.get("CP", "8"))
    return _build_agentic_config(
        seq_len=int(os.environ.get("SEQ_LEN", "262144")),
        cp_degree=cp_degree,
        dp_shard_degree=_resolve_dp_shard_degree(cp_degree, default_dp=2),
        default_num_chunks=32,
        default_pad_to_capacity=False,
    )


def qwen38_27b_agentic_256k_dual_node() -> Trainer.Config:
    """Dual-node 32-die 256K Agentic SFT: CP8 x FSDP4, global batch size 4."""

    cp_degree = int(os.environ.get("CP", "8"))
    return _build_agentic_config(
        seq_len=int(os.environ.get("SEQ_LEN", "262144")),
        cp_degree=cp_degree,
        dp_shard_degree=_resolve_dp_shard_degree(cp_degree, default_dp=4),
        default_num_chunks=32,
        default_pad_to_capacity=False,
    )


def qwen38_27b_agentic_64k() -> Trainer.Config:
    """Single-node 16-die 64K Agentic SFT validation: CP8 x FSDP2, fixed 64K packs."""

    cp_degree = int(os.environ.get("CP", "8"))
    return _build_agentic_config(
        seq_len=int(os.environ.get("SEQ_LEN", "65536")),
        cp_degree=cp_degree,
        dp_shard_degree=_resolve_dp_shard_degree(cp_degree, default_dp=2),
        default_num_chunks=8,
        default_pad_to_capacity=True,
    )


# ---------------------------------------------------------------------------
# DCP metadata collectives must not run on the NPU/HCCL group
# ---------------------------------------------------------------------------
# TorchTitan's async checkpoint modes create a gloo process group (``self.pg``)
# and pass it to ``dcp.save``/``dcp.load``. The synchronous path -- the only one
# available with swap-backed optimizer moments, because the NPU writer
# specialization is written for ``async_mode="disabled"`` -- passes no process
# group at all, so torch.distributed.checkpoint falls back to the *default*
# group, i.e. HCCL. DCP's plan exchange is a pickled-object collective
# (``_DistWrapper.gather_object/broadcast_object/all_gather_object``), and HCCL
# emulates those with CPU-tensor all-gathers. At 32 ranks that path can stall:
# a run was aborted after
#   "Watchdog caught collective operation timeout: WorkHCCL(SeqNum=...,
#    OpType=ALLGATHER, NumelIn=64, NumelOut=2048) ran for 900272 ms"
# inside ``dcp_save`` at step 900, after two earlier saves had succeeded.
# Routing the same collectives over gloo (CPU rendezvous, no NPU staging) is
# what upstream does for async saves, so install it for the sync path too.
_DCP_GLOO_GROUP: object | None = None
_HF_EXPORT_ASSETS = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "crc32.txt",
    "README.md",
    "LICENSE",
)
_DEFAULT_CRC_NAMES = (
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


def get_dcp_gloo_group():
    """Lazily create one cached gloo group shared by save and load."""

    global _DCP_GLOO_GROUP
    import torch.distributed as dist

    if _DCP_GLOO_GROUP is None:
        _DCP_GLOO_GROUP = dist.new_group(backend="gloo")
    return _DCP_GLOO_GROUP


def install_dcp_gloo_object_collectives() -> None:
    """Default ``process_group`` of ``dcp.save``/``dcp.load`` to a gloo group."""
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp

    for name in ("save", "load"):
        original = getattr(dcp, name)
        if getattr(original, "_qwen38_dcp_gloo", False):
            continue

        def wrapper(*args, _original=original, **kwargs):
            if dist.is_available() and dist.is_initialized():
                kwargs.setdefault("process_group", get_dcp_gloo_group())
            return _original(*args, **kwargs)

        setattr(wrapper, "_qwen38_dcp_gloo", True)
        setattr(dcp, name, wrapper)
    _logger.info(
        "[dcp-gloo] DCP metadata object collectives (save/load) are routed over "
        "gloo instead of the NPU HCCL process group"
    )


_dcp_gloo_group = get_dcp_gloo_group
_install_dcp_gloo_object_collectives = install_dcp_gloo_object_collectives


def _shard_payload(path: Path) -> tuple[int, int]:
    """Return (payload bytes, tensor count) from a safetensors header."""
    with path.open("rb") as fh:
        head = fh.read(8)
        (header_len,) = struct.unpack("<Q", head)
        header = json.loads(fh.read(header_len))
    payload = 0
    count = 0
    for key, info in header.items():
        if key == "__metadata__":
            continue
        count += 1
        _, end = info["data_offsets"]
        payload = max(payload, end)
    return payload, count


def _verify_hf_shards(export: Path, index: dict[str, Any]) -> tuple[bool, list[str]]:
    shards = sorted(set(index["weight_map"].values()))
    missing = [name for name in shards if not (export / name).is_file()]
    payload_total = 0
    tensors_on_disk = 0
    for name in shards:
        shard_path = export / name
        if not shard_path.is_file():
            continue
        payload, count = _shard_payload(shard_path)
        payload_total += payload
        tensors_on_disk += count
    expected = index.get("metadata", {}).get("total_size")
    size_mismatch = expected is not None and payload_total != expected
    tensor_mismatch = tensors_on_disk != len(index["weight_map"])
    if missing or size_mismatch or tensor_mismatch:
        _logger.warning(
            "[hf-export] WARNING: export %s looks incomplete "
            "(missing=%s, payload=%d, index_total=%s, tensors=%d/%d); skipping finalization",
            export.name,
            missing[:4],
            payload_total,
            expected,
            tensors_on_disk,
            len(index["weight_map"]),
        )
        return False, shards
    return True, shards


def _copy_base_hf_assets(assets_dir: Path, export: Path) -> list[str]:
    copied: list[str] = []
    for name in _HF_EXPORT_ASSETS:
        src = assets_dir / name
        dst = export / name
        if src.is_file() and not dst.is_file():
            shutil.copy2(src, dst)
            copied.append(name)
    return copied


def _regenerate_crc32_manifest(assets_dir: Path, export: Path) -> int:
    # crc32.txt must describe the files that are actually shipped rather than
    # copying a potentially stale manifest from the base asset directory.
    crc_names = list(_DEFAULT_CRC_NAMES)
    base_manifest = assets_dir / "crc32.txt"
    if base_manifest.is_file():
        for line in base_manifest.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] not in crc_names:
                crc_names.append(parts[1])
    crc_lines = []
    for name in crc_names:
        target = export / name
        if target.is_file():
            crc_lines.append(f"{zlib.crc32(target.read_bytes()) & 0xFFFFFFFF:08x}  {name}")
    if crc_lines:
        (export / "crc32.txt").write_text("\n".join(crc_lines) + "\n", encoding="utf-8")
    return len(crc_lines)


def _resolve_checkpoint_roots(dump: str) -> list[Path]:
    default_root = Path(dump) / "checkpoint"
    resume_dir = os.environ.get("RESUME_DIR", "")
    if not resume_dir:
        return [default_root]
    resume_path = Path(resume_dir)
    if not resume_path.is_absolute():
        resume_path = Path(dump) / resume_path
    if resume_path == default_root:
        return [default_root]
    return [resume_path, default_root]


def _find_latest_hf_export(dump: str) -> Path | None:
    roots = _resolve_checkpoint_roots(dump)
    for ckpt_root in roots:
        candidates = sorted(
            (p for p in ckpt_root.glob("step-*") if (p / "model.safetensors.index.json").is_file()),
            key=lambda p: p.stat().st_mtime,
        )
        if candidates:
            return candidates[-1]
    _logger.info("[hf-export] no HF export found under %s", ", ".join(str(r) for r in roots))
    return None


def _log_hf_export_summary(
    export: Path,
    index: dict[str, Any],
    shards: list[str],
    meta: tuple[list[str], int, bool],
) -> None:
    copied, crc_count, removed_staging = meta
    total_gb = sum(p.stat().st_size for p in export.iterdir() if p.is_file()) / 2**30
    mtp = [k for k in index["weight_map"] if k.startswith("mtp.")]
    files = sorted(p.name for p in export.iterdir())
    _logger.info(
        "[hf-export] finalized %s : %d files, %d shards, %.2f GiB, %d tensors (%d mtp.*), "
        "assets_copied=%s, crc32_entries=%d, staging_removed=%s",
        export,
        len(files),
        len(shards),
        total_gb,
        len(index["weight_map"]),
        len(mtp),
        copied or "none (already present)",
        crc_count,
        removed_staging,
    )
    if not mtp:
        _logger.warning(
            "[hf-export] WARNING: export has no mtp.* tensors; check "
            "text_config.mtp_num_hidden_layers in the base config"
        )


def _finalize_hf_export() -> None:
    """Make the final HF export directly loadable (weights + config + tokenizer)."""
    if os.environ.get("RANK", "0") != "0":
        return
    if os.environ.get("HF_EXPORT_FINALIZE", "1") != "1":
        _logger.info("[hf-export] finalization disabled (HF_EXPORT_FINALIZE=0)")
        return

    dump = os.environ.get("DUMP_FOLDER", "")
    assets = os.environ.get("HF_ASSETS_PATH", "")
    if not dump or not assets:
        _logger.info("[hf-export] DUMP_FOLDER/HF_ASSETS_PATH unset; leaving export as weights only")
        return

    export = _find_latest_hf_export(dump)
    if export is None:
        return

    index = json.loads((export / "model.safetensors.index.json").read_text(encoding="utf-8"))
    valid, shards = _verify_hf_shards(export, index)
    if not valid:
        return

    assets_dir = Path(assets)
    copied = _copy_base_hf_assets(assets_dir, export)
    crc_count = _regenerate_crc32_manifest(assets_dir, export)

    staging = export / "sharded"
    removed_staging = False
    if staging.is_dir() and os.environ.get("HF_EXPORT_CLEAN_SHARDED", "1") == "1":
        shutil.rmtree(staging, ignore_errors=True)
        removed_staging = not staging.exists()

    _log_hf_export_summary(export, index, shards, (copied, crc_count, removed_staging))


def _train() -> None:
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))

    if os.environ.get("DCP_OBJECT_GLOO", "1") == "1":
        install_dcp_gloo_object_collectives()

    import fla
    from fla.utils.hardware import device_platform

    wheel = distribution("fla-core")
    expected = Path(wheel.locate_file("fla/__init__.py")).resolve()
    if (
        wheel.version != "0.6.0"
        or device_platform != "npu"
        or Path(fla.__file__).resolve() != expected
    ):
        raise RuntimeError(
            f"Expected FLA 0.6.0 on NPU at {expected}, got {fla.__file__} on {device_platform}"
        )

    from torchtitan_npu.train import main

    main()

    # Turn the weights-only HF export into a directly loadable/servable directory
    # (config + tokenizer + chat template), matching the previous full-SFT
    # deliverable layout of 31 files.
    _finalize_hf_export()


if __name__ == "__main__":
    _train()
