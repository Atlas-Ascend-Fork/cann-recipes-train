"""Runtime-selectable, backend-neutral accelerator API for Vime.

The module-level functions are compatibility shims for the historical
``vime.utils.accelerator`` API. New code can use :func:`get_accelerator`
when it needs capability inspection or dependency injection.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import torch

from .base import Accelerator
from .cuda import CUDAAccelerator
from .npu import NPUAccelerator

logger = logging.getLogger(__name__)

_BACKENDS = {"npu": NPUAccelerator(), "cuda": CUDAAccelerator()}
_ACCELERATOR: Accelerator | None = None
_SELECTION_LOCK = threading.RLock()


def _requested_name() -> str | None:
    value = os.environ.get("VIME_ACCELERATOR", "").strip().lower()
    if value and value != "auto":
        return value
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").strip() not in {"", "-1"}:
        return "npu"
    return None


def get_accelerator() -> Accelerator:
    global _ACCELERATOR
    if _ACCELERATOR is not None:
        return _ACCELERATOR
    with _SELECTION_LOCK:
        if _ACCELERATOR is not None:
            return _ACCELERATOR
        requested = _requested_name()
        if requested is not None:
            backend = _BACKENDS.get(requested)
            if backend is None:
                raise ValueError(f"Unknown accelerator {requested!r}; supported backends: cuda, npu")
            if not backend.is_available():
                raise RuntimeError(f"Requested accelerator {requested!r} is unavailable")
            _ACCELERATOR = backend
            logger.info("Selected accelerator %s (explicit)", backend.name)
            return backend

        for backend in _BACKENDS.values():
            if backend.is_available():
                _ACCELERATOR = backend
                logger.info("Selected accelerator %s (auto)", backend.name)
                return backend
        raise RuntimeError(
            "No usable accelerator was detected. Install a CUDA or Ascend NPU runtime "
            "and make a device visible to Vime."
        )


def initialize_accelerator() -> Accelerator | None:
    """Finalize runtime selection when a backend is requested or available.

    Explicit requests retain ``get_accelerator``'s fail-fast behavior. An
    environment without accelerator hardware remains importable for CPU-only
    tooling and documentation.
    """
    if _ACCELERATOR is not None:
        return _ACCELERATOR
    with _SELECTION_LOCK:
        if _requested_name() is not None or any(backend.is_available() for backend in _BACKENDS.values()):
            return get_accelerator()
        return None


def is_available() -> bool:
    """Return whether a supported accelerator is available without failing on CPU-only hosts."""
    return initialize_accelerator() is not None


def set_accelerator(accelerator: Accelerator) -> None:
    global _ACCELERATOR
    if not isinstance(accelerator, Accelerator):
        raise TypeError(f"Expected Accelerator, got {type(accelerator).__name__}")
    if accelerator.device_type not in _BACKENDS:
        raise ValueError(f"Unsupported accelerator device type {accelerator.device_type!r}")
    if not accelerator.is_available():
        raise RuntimeError(f"Cannot install unavailable accelerator backend {accelerator.name!r}")
    with _SELECTION_LOCK:
        _ACCELERATOR = accelerator


def reset_accelerator() -> None:
    """Reset the singleton; intended for tests and process initialization."""
    global _ACCELERATOR
    with _SELECTION_LOCK:
        _ACCELERATOR = None


def _backend() -> Accelerator:
    return get_accelerator()


def device_type() -> str:
    return _backend().device_type


def accelerator_module() -> Any:
    return _backend().accelerator_module()


def device(index: int | str | torch.device | None = None) -> torch.device:
    return _backend().device(index)


def device_name(index: int | str | torch.device | None = None) -> str:
    return _backend().device_name(index)


def set_device(index: int | str | torch.device) -> None:
    return _backend().set_device(index)


def current_device() -> int | str:
    return _backend().current_device()


def device_count() -> int:
    return _backend().device_count()


def synchronize(device_arg: int | str | torch.device | None = None) -> None:
    return _backend().synchronize(device_arg)


def current_stream(device_arg: int | str | torch.device | None = None) -> Any:
    return _backend().current_stream(device_arg)


def default_stream(device_arg: int | str | torch.device | None = None) -> Any:
    return _backend().default_stream(device_arg)


def stream(stream_arg: Any):
    return _backend().stream(stream_arg)


def new_stream(*args, **kwargs) -> Any:
    stream_type = _backend().Stream
    if stream_type is None:
        raise NotImplementedError(f"Accelerator {_backend().name!r} does not support streams")
    return stream_type(*args, **kwargs)


def new_event(*args, **kwargs) -> Any:
    event_type = _backend().Event
    if event_type is None:
        raise NotImplementedError(f"Accelerator {_backend().name!r} does not support events")
    return event_type(*args, **kwargs)


def empty_cache() -> None:
    return _backend().empty_cache()


def ipc_collect() -> None:
    return _backend().ipc_collect()


def configure_cpu_binding(num_gpus_per_node: int) -> bool:
    return _backend().configure_cpu_binding(num_gpus_per_node)


def set_allocator_expandable_segments() -> bool:
    return _backend().set_allocator_expandable_segments()


def mem_get_info(device_arg: int | str | torch.device | None = None) -> tuple[int, int]:
    return _backend().mem_get_info(device_arg)


def memory_allocated(device_arg: int | str | torch.device | None = None) -> int:
    return _backend().memory_allocated(device_arg)


def memory_reserved(device_arg: int | str | torch.device | None = None) -> int:
    return _backend().memory_reserved(device_arg)


def get_device_properties(device_arg: int | str | torch.device | None = None) -> Any:
    return _backend().get_device_properties(device_arg)


def memory_module() -> Any:
    return _backend().memory_module()


def attach_oom_observer(callback) -> bool:
    return _backend().attach_oom_observer(callback)


def supports(capability: str) -> bool:
    return _backend().supports(capability)


def autocast(*args, **kwargs):
    return _backend().autocast(*args, **kwargs)


def manual_seed(seed: int) -> None:
    return _backend().manual_seed(seed)


def manual_seed_all(seed: int) -> None:
    return _backend().manual_seed_all(seed)


def get_rng_state(device_arg: int | str | torch.device | None = None) -> torch.Tensor:
    return _backend().get_rng_state(device_arg)


def set_rng_state(state: torch.Tensor, device_arg: int | str | torch.device | None = None) -> None:
    return _backend().set_rng_state(state, device_arg)


def initial_seed() -> int:
    return _backend().initial_seed()


def distributed_device_id(index: int | str | torch.device | None = None) -> torch.device | None:
    return _backend().distributed_device_id(index)


def post_import_torch() -> None:
    return _backend().post_import_torch()


def patch_device_compat() -> None:
    return _backend().patch_device_compat()


def is_accelerator_backend(backend: str) -> bool:
    """Return whether a distributed backend uses CUDA or Ascend collectives."""
    return any(part.strip().rsplit(":", 1)[-1] in {"nccl", "hccl"} for part in backend.lower().split(","))


def process_group_backend(default: str = "nccl") -> str:
    return _backend().communication_backend(default)


def weight_update_backend(default: str = "nccl") -> str:
    return _backend().weight_update_backend(default)


def visible_devices_env_key() -> str:
    return _backend().visible_devices_env


def resource_name() -> str:
    return _backend().resource_name


def resolve_visible_device_id(physical_device_id: int | float | str) -> int:
    return _backend().resolve_visible_device_id(physical_device_id)
