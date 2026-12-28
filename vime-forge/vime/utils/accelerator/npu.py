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

"""Ascend NPU accelerator implementation."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import torch

from .torch_accelerator import TorchAccelerator


logger = logging.getLogger(__name__)

_PHYSICAL_CORES_PER_CLUSTER = 8


def _thread_affinities() -> dict[int, list[int]]:
    masks = {}
    for path in Path("/proc/self/task").iterdir():
        tid = int(path.name)
        try:
            masks[tid] = sorted(os.sched_getaffinity(tid))
        except ProcessLookupError:
            continue  # A short-lived thread exited during enumeration.
    if os.getpid() not in masks:
        raise RuntimeError("Missing process leader in thread affinity snapshot")
    return masks


def _restore_thread_affinities(before: dict[int, list[int]]) -> list[int]:
    failed = []
    for tid, cpus in before.items():
        try:
            if os.sched_getaffinity(tid) == set(cpus):
                continue
            os.sched_setaffinity(tid, cpus)
            if os.sched_getaffinity(tid) != set(cpus):
                failed.append(tid)
        except ProcessLookupError:
            continue
        except OSError:
            failed.append(tid)
    return failed


def _bind_process_threads(target: set[int], run: Callable) -> tuple[dict[int, list[int]], set[int]]:
    """Apply one mask to the current process and verify all surviving threads."""
    before = _thread_affinities()
    cpu_list = ",".join(map(str, sorted(target)))
    try:
        run(["taskset", "-acp", cpu_list, str(os.getpid())], text=True, timeout=30)
        after = _thread_affinities()
        mismatches = [tid for tid, cpus in after.items() if set(cpus) != target]
        if mismatches:
            raise RuntimeError(f"CPU affinity mismatch for TIDs {mismatches}")
    except Exception as exc:
        # taskset can fail after changing only a subset of the threads.
        failed = _restore_thread_affinities(before)
        if failed:
            raise RuntimeError(f"{exc}, could not restore affinity for TIDs {failed}") from exc
        raise
    return before, set(after)


def _parse_cpu_list(value: str) -> set[int]:
    result: set[int] = set()
    for item in value.strip().split(","):
        if not item:
            continue
        if "-" in item:
            first, last = map(int, item.split("-", 1))
            if first < 0 or last < first:
                raise ValueError(f"Invalid CPU range: {item}")
            result.update(range(first, last + 1))
        else:
            cpu = int(item)
            if cpu < 0:
                raise ValueError(f"Invalid CPU: {cpu}")
            result.add(cpu)
    return result


def _parse_cpu_nodes(text: str) -> dict[int, int]:
    result = {}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        # Match vLLM-Ascend behavior: ignore non-data rows and accept NODE=-1
        # for offline or otherwise unassigned CPUs. Those CPUs are filtered by
        # the allowed CPU set before a binding pool is constructed.
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        if not re.fullmatch(r"-?\d+", fields[1]):
            raise RuntimeError(f"Invalid lscpu CPU,NODE row: {line!r}")
        result[int(fields[0])] = int(fields[1])
    if not result:
        raise RuntimeError("lscpu returned no CPU/NUMA mapping")
    return result


def _parse_threads_per_core(text: str) -> int:
    match = re.search(r"^[ \t]*Thread\(s\) per core:[ \t]*(\d+)\s*$", text, re.MULTILINE)
    if not match:
        raise RuntimeError("lscpu returned no threads per core")
    return int(match.group(1))


def _group_npus_by_numa(
    affinity: dict[int, set[int]], cpu_nodes: dict[int, int], allowed: set[int]
) -> dict[int, list[int]]:
    groups = defaultdict(list)
    for npu in sorted(affinity):
        cpus = affinity[npu] & allowed
        if not cpus:
            continue
        if not cpus <= cpu_nodes.keys():
            raise RuntimeError(f"NPU {npu} references CPUs missing from lscpu")
        nodes = {cpu_nodes[cpu] for cpu in cpus}
        if len(nodes) != 1:
            raise RuntimeError(f"NPU {npu} affinity spans multiple NUMA nodes")
        groups[nodes.pop()].append(npu)
    return groups


def _resolve_ray_npu_id() -> int | None:
    try:
        import ray
        if not ray.is_initialized():
            return None
        assigned = ray.get_runtime_context().get_accelerator_ids() or {}
        ids = assigned.get("NPU") or []
        if len(ids) == 1:
            ray_id = int(ids[0])
            # The topology command uses host-physical NPU numbers.  Accept a
            # Ray ID only when it is present in the visible physical-device
            # list, otherwise reject binding instead of guessing a CPU pool.
            visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
            if visible:
                visible_ids = [item.strip() for item in visible.split(",") if item.strip()]
                if str(ray_id) not in visible_ids:
                    raise RuntimeError(
                        "Ray NPU ID does not match ASCEND_RT_VISIBLE_DEVICES: "
                        f"ray_id={ray_id}, visible={visible_ids}"
                    )
            return ray_id
        if ids:
            raise RuntimeError(f"Expected one assigned NPU, got {ids}")
        raise RuntimeError(f"Ray did not assign an NPU to the binding worker: {assigned}")
    except ImportError:
        pass
    return None


def _resolve_visible_npu_id() -> int:
    local = os.environ.get("LOCAL_RANK")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
    if local is None or not visible:
        raise RuntimeError(
            "Need explicit physical NPU, Ray assignment, or "
            "LOCAL_RANK + ASCEND_RT_VISIBLE_DEVICES"
        )
    ids = [item.strip() for item in visible.split(",") if item.strip()]
    index = int(local)
    if not 0 <= index < len(ids):
        raise RuntimeError(f"LOCAL_RANK {index} outside visible NPU list")
    return int(ids[index])


def _parse_npu_topology(text: str) -> dict[int, set[int]]:
    """Parse complete NPU CPU affinity rows; reject partial topology output."""
    result: dict[int, set[int]] = {}
    malformed_rows: list[str] = []
    header_ids = None
    row_pattern = re.compile(
        r"^\s*NPU(\d+)\s+.*?\s+(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)\s*$"
    )
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or not re.match(r"^NPU\d+\b", stripped):
            continue
        if re.fullmatch(r"(?:NPU\d+\s+)+CPU\s+Affinity", stripped):
            header_ids = {int(item[3:]) for item in stripped.split()[:-2]}
            continue
        match = row_pattern.match(line)
        if not match:
            malformed_rows.append(stripped)
            continue
        npu = int(match.group(1))
        if npu in result:
            raise RuntimeError(f"Duplicate NPU CPU affinity row for NPU {npu}")
        cpus = _parse_cpu_list(match.group(2))
        if not cpus:
            raise RuntimeError(f"Empty CPU affinity for NPU {npu}")
        result[npu] = cpus
    if not result and not malformed_rows:
        raise RuntimeError("No NPU CPU affinity rows found in npu-smi topology")
    if malformed_rows:
        raise RuntimeError(
            f"Malformed NPU CPU affinity rows ({len(malformed_rows)}): "
            f"{malformed_rows[0]!r}"
        )
    if header_ids is not None and header_ids != set(result):
        raise RuntimeError("NPU topology rows do not match the header")
    return result


def _resolve_physical_npu_id(explicit: int | None = None) -> int:
    if explicit is not None:
        result = int(explicit)
    else:
        result = _resolve_ray_npu_id()
        if result is None:
            result = _resolve_visible_npu_id()
    if result < 0:
        raise ValueError("Physical NPU ID must be nonnegative")
    return result


def _build_binding_plan(
    affinity: dict[int, set[int]], cpu_nodes: dict[int, int], allowed: set[int], threads_per_core: int
) -> dict[int, set[int]]:
    """Use the vLLM-Ascend 950 worker layout across all NPUs sharing a cpuset."""
    if threads_per_core not in (1, 2):
        raise RuntimeError(f"Unsupported threads per core on Ascend 950: {threads_per_core}")
    width = _PHYSICAL_CORES_PER_CLUSTER * threads_per_core
    groups = _group_npus_by_numa(affinity, cpu_nodes, allowed)
    plan = {}
    for node, npus in groups.items():
        # vLLM-Ascend reserves NUMA 0 CPUs other than CPU 0 for UVB polling.
        pool = sorted(
            cpu for cpu, numa in cpu_nodes.items()
            if numa == node and cpu in allowed and (node != 0 or cpu == 0)
        )
        if len(pool) < len(npus) * width:
            raise RuntimeError(f"Insufficient CPUs on NUMA {node} for {len(npus)} NPUs")
        for index, npu in enumerate(npus):
            start = index * width
            plan[npu] = set(pool[start:start + width])
    return plan


def _configure_a5_cpu_binding(
    physical_npu_id: int | None = None, *,
    run: Callable = subprocess.check_output,
) -> dict:
    """Bind this process strictly; the public router handles failures as warnings."""
    if not hasattr(os, "sched_getaffinity"):
        raise RuntimeError("Linux sched affinity required")
    npu = _resolve_physical_npu_id(physical_npu_id)
    env = {**os.environ, "LC_ALL": "C"}
    affinity = _parse_npu_topology(
        run(["npu-smi", "info", "-t", "topo"], text=True, env=env, timeout=15)
    )
    if npu not in affinity:
        raise RuntimeError(f"Resolved physical NPU {npu} is absent from npu-smi topology")
    cpu_nodes = _parse_cpu_nodes(
        run(["lscpu", "-p=CPU,NODE"], text=True, env=env, timeout=15)
    )
    allowed = set(os.sched_getaffinity(0))
    threads_per_core = _parse_threads_per_core(run(["lscpu"], text=True, env=env, timeout=15))
    plan = _build_binding_plan(affinity, cpu_nodes, allowed, threads_per_core)
    if npu not in plan:
        raise RuntimeError(f"No CPU pool for NPU {npu} in the current cpuset")
    target = plan[npu]
    before, bound = _bind_process_threads(target, run)
    evidence = {
        "pid": os.getpid(), "rank": os.environ.get("RANK"), "npu": npu,
        "numa": cpu_nodes[min(target)], "cpus": sorted(target),
        "tids": sorted(bound), "allowed_before": sorted(allowed),
        "thread_affinity_before": before,
    }
    logger.info(
        "VIME_CPU_BINDING rank=%s npu=%s numa=%s cpus=%s threads=%d",
        evidence["rank"], npu, evidence["numa"], evidence["cpus"], len(bound),
    )
    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("VIME_CPU_BINDING %s", json.dumps(evidence, sort_keys=True))
    return evidence


class NPUAccelerator(TorchAccelerator):
    name = "npu"
    device_type = "npu"
    communication_backend_name = "hccl"

    def _module(self) -> Any:
        return getattr(torch, "npu", None)

    def is_available(self) -> bool:
        module = self._module()
        checker = getattr(module, "is_available", None)
        try:
            return bool(module is not None and checker is not None and checker() and module.device_count() > 0)
        except (ImportError, RuntimeError):
            return False

    @property
    def visible_devices_env(self) -> str:
        return "ASCEND_RT_VISIBLE_DEVICES"

    def configure_cpu_binding(self, num_gpus_per_node: int) -> bool:
        if os.environ.get("VIME_TRAIN_CPU_BINDING", "0") != "1":
            return False

        try:
            import torch_npu

            device_name = torch_npu.npu.get_device_name()
            if device_name.startswith("Ascend950"):
                _configure_a5_cpu_binding()
                return True
            logger.info("Skipping CPU binding for unsupported NPU %s", device_name)
        except Exception as exc:
            logger.warning(
                "CPU binding failed for rank %s; falling back to unbound execution: %s",
                os.environ.get("RANK"),
                exc,
            )
        return False

    def supports(self, capability: str) -> bool:
        if capability in {"npu", "hccl"}:
            return True
        return super().supports(capability)

    def patch_device_compat(self) -> None:
        return None
