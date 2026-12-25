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
"""探测编译所用 SoC 型号。

探测在短命子进程中完成，主进程不导入 torch_npu；只使用配置卡池的首个可见设备。
结果（含失败时为空串）按服务生命周期缓存一次；失败时不传 --soc，交由官方
build.sh 自行兜底并提示手动设置 EVALSVC_SOC_VERSION。编译阶段仍隐藏设备。
"""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

LOG = logging.getLogger(__name__)

MARK = "<<<SOC_PROBE>>>"
SOC_PROBE_TIMEOUT = 60

#: SoC 名称到模板 NPU_ARCH 取值的映射，与旧版服务及官方 build.sh 的判定保持一致。
SOC_PREFIXES = (
    ("Ascend910B", "ascend910b"),
    ("Ascend910_93", "ascend910_93"),
    ("Ascend910_95", "ascend950"),
    ("Ascend950", "ascend950"),
)

_PROBE = """
import json
out = {}
try:
    import torch
    import torch_npu
    out["soc_name"] = torch.npu.get_device_name(0) or ""
except Exception as exc:
    out["error"] = "%%s: %%s" %% (type(exc).__name__, exc)
print("%(mark)s" + json.dumps(out))
"""


def map_soc_name(name: str) -> str:
    """把 ``torch.npu.get_device_name`` 的返回值映射成 NPU_ARCH 取值。"""
    text = (name or "").strip()
    for prefix, arch in SOC_PREFIXES:
        if text.startswith(prefix):
            return arch
    return ""


def _stop_probe(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except OSError:
        try:
            process.kill()
        except OSError:
            pass


def _probe_payload(stdout: str) -> dict | None:
    for line in stdout.splitlines():
        _, found, tail = line.partition(MARK)
        if not found:
            continue
        try:
            parsed = json.loads(tail)
        except (TypeError, ValueError):
            LOG.warning("SoC 自动探测输出 JSON 无法解析：%r", line[:200])
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def probe(
    environment: Mapping[str, str],
    cwd: Path,
    *,
    python_bin: str = sys.executable,
    timeout: float | None = None,
) -> str:
    """在短命子进程中探测一次 SoC 型号；失败、超时或异常输出均返回空串。"""
    limit = SOC_PROBE_TIMEOUT if timeout is None else timeout
    try:
        process = subprocess.Popen(
            [python_bin, "-c", _PROBE % {"mark": MARK}],
            cwd=str(cwd), env=dict(environment), text=True, errors="replace",
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        LOG.warning("SoC 自动探测无法启动：%s", exc)
        return ""
    try:
        stdout, stderr = process.communicate(timeout=limit)
    except subprocess.TimeoutExpired:
        _stop_probe(process)
        process.communicate()
        LOG.warning("SoC 自动探测超时（%s 秒），已终止探测进程", limit)
        return ""
    payload = _probe_payload(stdout)
    if payload is None:
        detail = [part.strip() for part in stderr.splitlines() if part.strip()]
        LOG.warning(
            "SoC 自动探测无可用输出（退出码 %s，stderr：%s）",
            process.returncode, detail[-1][:200] if detail else "(空)",
        )
        return ""
    error = payload.get("error")
    if error:
        LOG.warning("SoC 自动探测失败：%s", str(error)[:500])
        return ""
    name = payload.get("soc_name")
    if not isinstance(name, str):
        LOG.warning("SoC 自动探测返回字段异常：%r", name)
        return ""
    soc = map_soc_name(name)
    if not soc:
        LOG.warning("无法识别 SoC 型号 %r", name)
    return soc
