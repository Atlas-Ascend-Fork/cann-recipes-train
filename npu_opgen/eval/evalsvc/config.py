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
"""Fixed startup configuration for a single service instance."""

import os
from dataclasses import dataclass
from pathlib import Path

BENCH_COMMIT = "420ac33c07cf3fc3a6c280df797ba2a97acc9579"
SOCS = {"ascend910b", "ascend910_93", "ascend950"}
MAX_SOURCE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class Settings:
    bench: Path
    data: Path
    devices: tuple[int, ...]
    soc: str
    compile_workers: int = 2
    compile_timeout: int = 900
    evaluate_timeout: int = 3600
    utils: Path | None = None

    @classmethod
    def from_env(cls):
        def required(name):
            value = os.environ.get(f"EVALSVC_{name}", "").strip()
            if not value:
                raise ValueError(f"EVALSVC_{name} is required")
            return value

        devices = tuple(int(part) for part in required("DEVICE_POOL").split(","))
        if min(devices) < 0 or len(set(devices)) != len(devices):
            raise ValueError("EVALSVC_DEVICE_POOL requires distinct nonnegative device IDs")
        # 未设置、空或空白时留空：服务首次编译前自动探测一次并缓存；显式值保持校验并优先。
        soc = os.environ.get("EVALSVC_SOC_VERSION", "").strip()
        utils = os.getenv("EVALSVC_UTILS_DIR")
        if soc and soc not in SOCS:
            raise ValueError("invalid EVALSVC_SOC_VERSION")
        limits = {
            "compile_workers": int(os.environ.get("EVALSVC_COMPILE_WORKERS", "2")),
            "compile_timeout": int(os.environ.get("EVALSVC_COMPILE_TIMEOUT", "900")),
            "evaluate_timeout": int(os.environ.get("EVALSVC_EVALUATE_TIMEOUT", "3600")),
        }
        if min(limits.values()) < 1:
            raise ValueError("worker count and timeouts must be positive")
        return cls(
            Path(required("BENCH_REPO")).resolve(),
            Path(required("DATA_DIR")).resolve(),
            devices,
            soc,
            utils=Path(utils).resolve() if utils else None,
            **limits,
        )
