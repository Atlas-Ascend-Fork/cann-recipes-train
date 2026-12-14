#!/usr/bin/env python3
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
"""Cheap pre-flight gate for the Qwen3.8-27B Agentic SFT recipe.

Builds the training config on CPU (no NPU, no torchrun), applies the real
``override.imports`` path, and verifies the invariants that silently go wrong
when someone edits the recipe:

* the GDN linear-attention layers really resolve to the official FLA kernel
  (``FLAConvContextParallelGatedDeltaNet`` + ``FLAGatedDeltaKernel`` with
  ``backend=fla_chunked`` and ``force_fp32=True``) and **no** in-tree Triton
  fallback node survives;
* the full-attention layers resolve to the CANN TND implementation
  (``AscVarlenAttention``), not plain/Flex attention;
* the optimizer container is the swap-backed ``VirtualOptimizersContainer``;
* the checkpoint policy is usable (``keep_latest_k`` is 0 or >= 2);
* the step count derived from the tokenized index matches
  ``epochs * ceil(packs / dp_shard)`` and the FFD plan is reproducible.

Usage (inside the runtime container):
    export HF_ASSETS_PATH=/model
    export TOKENIZED_JSONL=/data/tokenized_merged.jsonl
    python3 check_config.py                 # 2 nodes when NNODES=2, else 1
    python3 check_config.py --config qwen38_27b_agentic_64k
    SEQ_LEN=131072 python3 check_config.py  # single node 128K

Exit code 0 = the recipe is wired as intended. Non-zero = do not start training.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import os
import sys
import traceback

# Same import order as agentic_recipe.py: the NPU backend must be registered
# before TorchTitan resolves device_type at import time.
import torch  # noqa: F401
import torch_npu  # noqa: F401
import torchtitan_npu  # noqa: F401
from torchtitan.config import apply_overrides

import agentic_recipe as recipe

LOGGER = logging.getLogger(__name__)
EXPECTED_GDN_LAYERS = 48
EXPECTED_FULL_ATTN_LAYERS = 16
_FLA_KERNEL = "FLAGatedDeltaKernel.Config"
_FALLBACK_KERNEL = "TritonGatedDeltaKernel.Config"
_FLA_GDN = "FLAConvContextParallelGatedDeltaNet.Config"
_ASC_ATTN = "AscVarlenAttention.Config"
_PLAIN_ATTN = ("VarlenAttention.Config", "FlexAttention.Config")


def _walk(node, path: str = ""):
    """Yield (dotted_path, config_node) for a dataclass/list/dict config tree."""
    yield path, node
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        for field in dataclasses.fields(node):
            try:
                value = getattr(node, field.name)
            except (AttributeError, KeyError, TypeError):
                continue
            yield from _walk(value, f"{path}.{field.name}" if path else field.name)
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            yield from _walk(value, f"{path}[{index}]")
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _walk(value, f"{path}.{key}")


def _check_fla_import(notes: list[str], failures: list[str]) -> None:
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.modules.causal_conv1d import causal_conv1d  # noqa: F401

        notes.append(f"fla kernels: {chunk_gated_delta_rule.__module__}")
    except (ImportError, OSError, RuntimeError) as error:
        failures.append(f"cannot import FLA kernels: {error!r}")


def _collect_layer_nodes(cfg):
    gdn_kernels, gdn_containers, attn_nodes = [], [], []
    for path, node in _walk(cfg):
        name = type(node).__qualname__
        if name in (_FLA_KERNEL, _FALLBACK_KERNEL):
            gdn_kernels.append(
                (path, name, getattr(node, "backend", None), getattr(node, "force_fp32", None))
            )
        if name == _FLA_GDN:
            gdn_containers.append(path)
        if "vision_encoder" in path:
            continue
        if name == _ASC_ATTN or name in _PLAIN_ATTN:
            attn_nodes.append((path, name))
    return gdn_kernels, gdn_containers, attn_nodes


def _check_gdn_and_attention(cfg, notes: list[str], failures: list[str]) -> None:
    gdn_kernels, gdn_containers, attn_nodes = _collect_layer_nodes(cfg)

    fallback = [item for item in gdn_kernels if item[1] != _FLA_KERNEL]
    fla_kernels = [item for item in gdn_kernels if item[1] == _FLA_KERNEL]
    if fallback:
        failures.append(
            f"{len(fallback)} non-FLA GDN kernel node(s): training would use the "
            f"in-tree Triton fallback, e.g. {fallback[0][0]}"
        )
    if len(fla_kernels) != EXPECTED_GDN_LAYERS:
        failures.append(
            f"{len(fla_kernels)} FLA GDN kernel node(s), expected {EXPECTED_GDN_LAYERS}"
        )
    for path, _, backend, force_fp32 in fla_kernels:
        if backend != "fla_chunked":
            failures.append(f"{path}: kernel backend={backend!r}, expected 'fla_chunked'")
        if force_fp32 is not True:
            failures.append(f"{path}: force_fp32={force_fp32!r}, expected True")
    if len(gdn_containers) != EXPECTED_GDN_LAYERS:
        failures.append(
            f"{len(gdn_containers)} {_FLA_GDN} node(s), expected {EXPECTED_GDN_LAYERS}"
        )
    notes.append(f"{_FLA_GDN}: {len(gdn_containers)}")

    asc = [item for item in attn_nodes if item[1] == _ASC_ATTN]
    other = [item for item in attn_nodes if item[1] != _ASC_ATTN]
    if len(asc) != EXPECTED_FULL_ATTN_LAYERS:
        failures.append(
            f"{len(asc)} {_ASC_ATTN} node(s), expected {EXPECTED_FULL_ATTN_LAYERS}"
        )
    if other:
        failures.append(
            f"{len(other)} attention node(s) are not CANN TND, e.g. {other[0][0]} -> {other[0][1]}"
        )
    notes.append(f"{_ASC_ATTN}: {len(asc)}")


def _check_optimizer_and_checkpoint(cfg, notes: list[str], failures: list[str]) -> None:
    opt_name = type(cfg.optimizer).__qualname__
    if "Virtual" not in opt_name:
        failures.append(
            f"optimizer is {opt_name}, expected a Virtual*OptimizersContainer "
            "(swap-backed AdamW moments)"
        )
    notes.append(f"optimizer: {opt_name}")

    keep = cfg.checkpoint.keep_latest_k
    if keep != 0 and keep < 2:
        failures.append(f"checkpoint.keep_latest_k={keep} leaves no fallback history")
    notes.append(
        "checkpoint: interval=%s keep=%s async=%s load_only=%s"
        % (cfg.checkpoint.interval, keep, cfg.checkpoint.async_mode, cfg.checkpoint.load_only)
    )


def _check_dataset_and_schedule(cfg, dp: int, notes: list[str], failures: list[str]) -> None:
    dl = cfg.dataloader
    try:
        records = recipe.JsonlRecords(dl.jsonl_path, max_tokens=dl.capacity)
        packs, plan_hash = recipe.make_ffd_plan(
            [entry["tokens"] for entry in records.entries], capacity=dl.capacity
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        failures.append(f"cannot read the tokenized dataset: {error!r}")
        return

    steps_per_epoch = math.ceil(len(packs) / (dp * dl.grad_accum))
    steps_env = os.environ.get("STEPS", "")
    expected_steps = int(steps_env) if steps_env else steps_per_epoch * dl.epochs
    if cfg.training.steps != expected_steps:
        failures.append(
            f"training.steps={cfg.training.steps} but expected {expected_steps} "
            f"({len(packs)} packs / (dp={dp} * grad_accum={dl.grad_accum}) "
            f"x epochs={dl.epochs}, STEPS={steps_env or '<unset>'})"
        )
    if cfg.lr_scheduler.total_steps != cfg.training.steps:
        failures.append(
            f"lr_scheduler.total_steps={cfg.lr_scheduler.total_steps} != "
            f"training.steps={cfg.training.steps}"
        )
    notes.append(
        f"dataset: records={len(records)} packs={len(packs)} capacity={dl.capacity} "
        f"plan_hash={plan_hash[:12]}"
    )
    notes.append(
        f"schedule: dp={dp} grad_accum={dl.grad_accum} steps/epoch={steps_per_epoch} "
        f"total_steps={cfg.training.steps} warmup={cfg.lr_scheduler.warmup_steps}"
    )


def _check_resume_compat(cfg, dp: int, notes: list[str], failures: list[str]) -> None:
    dl = cfg.dataloader
    try:
        loader = recipe.PackedTrajectoryDataLoader(
            dl,
            dp_world_size=max(dp, 1),
            dp_rank=0,
            tokenizer=None,
            seq_len=cfg.training.seq_len,
            local_batch_size=1,
        )
        state = loader.state_dict()
        state["dp_rank"] = max(dp - 1, 1)
        target_cursor = min(3000, loader.microsteps * dl.epochs)
        state["cursor"] = target_cursor
        loader.load_state_dict(state)
        if loader.cursor != target_cursor:
            failures.append("dataloader cursor was not restored from its state dict")
        bad = dict(state, plan_hash="deadbeef")
        try:
            loader.load_state_dict(bad)
        except ValueError:
            pass
        else:
            failures.append("dataloader accepted a mismatched plan_hash (resume safety lost)")
        notes.append(
            "resume: state_dict loadable from another rank, mismatched plan_hash rejected"
        )
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        failures.append(f"dataloader resume round-trip failed: {error!r}")


def _resolve_config_factory(config_arg: str | None):
    nodes = int(os.environ.get("NNODES", "1"))
    config_name = config_arg or (
        "qwen38_27b_agentic_256k_dual_node" if nodes >= 2 else "qwen38_27b_agentic_256k"
    )
    return config_name, getattr(recipe, config_name, None)


def _fail(failures: list[str]) -> int:
    LOGGER.error("\nFAILED:")
    for failure in failures:
        LOGGER.error("  - %s", failure)
    return 1


def _run_config_checks(config_name: str, build) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    notes: list[str] = [f"config: {config_name}"]
    if recipe.VIRTUAL_OPTIMIZER_OVERRIDE != "torchtitan_npu.override.common.optimizer.virtual":
        failures.append(f"VIRTUAL_OPTIMIZER_OVERRIDE drifted: {recipe.VIRTUAL_OPTIMIZER_OVERRIDE!r}")

    _check_fla_import(notes, failures)
    cfg = build()
    replacements = apply_overrides(cfg.override, cfg)
    if not replacements:
        failures.append("apply_overrides produced no replacements")
    notes.append(f"overrides applied: {len(replacements)}")

    _check_gdn_and_attention(cfg, notes, failures)
    _check_optimizer_and_checkpoint(cfg, notes, failures)

    dp = (
        cfg.parallelism.data_parallel_replicate_degree
        * cfg.parallelism.data_parallel_shard_degree
    )
    _check_dataset_and_schedule(cfg, dp, notes, failures)
    notes.append(
        "parallelism: cp=%s dp_shard=%s spmd=%s seq_len=%s gbs=%s num_chunks=%s"
        % (
            cfg.parallelism.context_parallel_degree,
            cfg.parallelism.data_parallel_shard_degree,
            cfg.parallelism.spmd_backend,
            cfg.training.seq_len,
            cfg.training.global_batch_size,
            cfg.loss.num_chunks,
        )
    )
    _check_resume_compat(cfg, dp, notes, failures)
    return notes, failures


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=None,
        help="Recipe config factory (default: dual-node when NNODES=2, else 256K single-node)",
    )
    args = parser.parse_args(argv)

    for required in ("HF_ASSETS_PATH", "TOKENIZED_JSONL"):
        if not os.environ.get(required):
            return _fail([f"{required} is not set"])

    config_name, build = _resolve_config_factory(args.config)
    if build is None:
        return _fail([f"agentic_recipe has no config factory {config_name!r}"])

    notes, failures = _run_config_checks(config_name, build)
    LOGGER.info("== Qwen3.8-27B agentic SFT config gate ==")
    for note in notes:
        LOGGER.info("  %s", note)
    if failures:
        return _fail(failures)
    LOGGER.info("\nOK: FLA GDN + CANN TND attention + virtual optimizer are wired as intended.")
    return 0


if __name__ == "__main__":
    try:
        EXIT_CODE = main()
    except (OSError, ValueError, RuntimeError, ImportError, KeyError):
        traceback.print_exc()
        EXIT_CODE = 2
    sys.exit(EXIT_CODE)
