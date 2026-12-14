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
"""2-rank gloo smoke test for the DCP object-collective shim.

Verifies that after ``install_dcp_gloo_object_collectives()`` a plain
``dcp.save`` / ``dcp.load`` (no explicit process group, exactly how the sync
checkpoint path calls them) works with a gloo default group and with the shim
injecting a cached gloo group -- i.e. the metadata object collectives no longer
depend on HCCL.

Run:  torchrun --nproc_per_node=2 check_dcp_gloo.py
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torchtitan_npu  # noqa: F401

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agentic_recipe as recipe  # noqa: E402

LOGGER = logging.getLogger(__name__)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    work_dir: Path | None = None
    try:
        recipe.install_dcp_gloo_object_collectives()
        _require(getattr(dcp.save, "_qwen38_dcp_gloo", False), "save shim not installed")
        _require(getattr(dcp.load, "_qwen38_dcp_gloo", False), "load shim not installed")

        shared_root = [tempfile.mkdtemp(prefix="dcpgloo-shared-") if rank == 0 else ""]
        dist.broadcast_object_list(shared_root, src=0)
        work_dir = Path(shared_root[0])
        ckpt_default = work_dir / "default"
        ckpt_explicit = work_dir / "explicit"

        state = {"weight": torch.arange(8, dtype=torch.float32), "note": "shared"}
        dcp.save(state, checkpoint_id=str(ckpt_default))
        loaded = {"weight": torch.zeros(8), "note": ""}
        dcp.load(loaded, checkpoint_id=str(ckpt_default))
        _require(torch.equal(loaded["weight"], state["weight"]), f"weight mismatch: {loaded}")
        _require(loaded["note"] == "shared", f"note mismatch: {loaded}")

        dcp.save(
            state,
            checkpoint_id=str(ckpt_explicit),
            process_group=recipe.get_dcp_gloo_group(),
        )
        dist.barrier()
        if rank == 0:
            LOGGER.info(
                "DCP_GLOO_SHIM_OK: %d ranks, save/load over injected gloo group",
                dist.get_world_size(),
            )
        return 0
    finally:
        if dist.is_initialized():
            dist.barrier()
        if rank == 0 and work_dir is not None and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
