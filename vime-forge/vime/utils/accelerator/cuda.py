# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA CUDA accelerator implementation."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

from .torch_accelerator import TorchAccelerator

logger = logging.getLogger(__name__)


class CUDAAccelerator(TorchAccelerator):
    name = "cuda"
    device_type = "cuda"
    communication_backend_name = "nccl"

    def _module(self) -> Any:
        return torch.cuda

    def is_available(self) -> bool:
        # PyTorch also exposes torch.cuda on ROCm builds.
        if torch.version.cuda is None or torch.version.hip is not None:
            return False
        try:
            return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
        except (ImportError, RuntimeError):
            return False

    def configure_cpu_binding(self, num_gpus_per_node: int) -> bool:
        if torch.version.hip is not None:
            logger.info("Detected ROCm/HIP environment, skipping NUMA affinity setup")
            return False

        try:
            import pynvml

            pynvml.nvmlInit()
            try:
                local_rank = int(os.environ["RANK"]) % num_gpus_per_node
                handle = pynvml.nvmlDeviceGetHandleByIndex(local_rank)
                pynvml.nvmlDeviceSetCpuAffinity(handle)
                logger.info("Set NUMA affinity for GPU %s", local_rank)
            finally:
                pynvml.nvmlShutdown()
            return True
        except ImportError:
            logger.info("Warning: pynvml not available, skipping NUMA affinity setup")
        except Exception as exc:
            logger.info("Warning: Failed to set NUMA affinity: %s", exc)
        return False

    def attach_oom_observer(self, callback) -> bool:
        attach = getattr(torch._C, "_cuda_attach_out_of_memory_observer", None)
        if attach is None:
            return False
        attach(callback)
        return True

    def supports(self, capability: str) -> bool:
        if capability == "nvml_affinity":
            return True
        if capability == "bf16":
            checker = getattr(torch.cuda, "is_bf16_supported", None)
            return bool(checker and checker())
        if capability in {"cuda_int4_extension", "vllm_fp8_utils", "strict_fp32_logits", "triton_kernels"}:
            return True
        return super().supports(capability)
