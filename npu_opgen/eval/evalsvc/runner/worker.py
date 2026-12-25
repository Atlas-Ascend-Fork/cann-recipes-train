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
"""Child-process entry point for toolchain checks, import, and evaluation."""

import ctypes
import importlib.util
import json
import logging
import os
import platform
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

from aclnn_guard import detect_aclnn_hijack

HIJACK_MARKER = "[evalsvc:aclnn] "
LOG = logging.getLogger(__name__)


def probe(bench: Path) -> None:
    for required in ("src/kernel_eval/cli.py", "tasks/metadata/VERSION"):
        with (bench / required).open("rb") as source:
            if not source.read(1):
                raise RuntimeError(f"empty benchmark input: {required}")
    home = Path(os.environ["ASCEND_HOME_PATH"])
    metadata = home / f"{platform.machine()}-linux" / "ascend_toolkit_install.info"
    if "version=9.2.0" not in metadata.read_text(encoding="utf-8").splitlines():
        raise RuntimeError("expected CANN 9.2.0 toolkit")
    ctypes.CDLL("libascend_hal.so")
    for name in ("cmake", "gcc", "g++"):
        subprocess.run([name, "--version"], stdout=subprocess.DEVNULL, check=True)
    imports = (
        "import build, wheel, torch, torch_npu, pip; "
        "from cann_bench_utils import cann_bench_warmup, cann_bench_cache_clean"
    )
    subprocess.run([sys.executable, "-c", imports], check=True)
    subprocess.run([sys.executable, "-m", "kernel_eval.cli", "eval", "--help"],
                   stdout=subprocess.DEVNULL, check=True)


def require_private_package(install: Path) -> None:
    spec = importlib.util.find_spec("cann_bench")
    if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(install):
        raise ImportError("cann_bench must resolve to this job's installed wheel")


def configure_vendor(install: Path) -> None:
    vendors = sorted(path for path in (install / "cann_bench" / "opp").glob("*") if path.is_dir())
    if not vendors:
        return
    libs = [path / "op_api" / "lib" for path in vendors if (path / "op_api" / "lib").is_dir()]
    home = Path(os.environ["ASCEND_HOME_PATH"]).resolve()
    relative = Path("opp/built-in/op_impl/ai_core/tbe/op_host/lib/linux") / platform.machine()
    candidates = (home / relative, home.parent.parent / relative)
    op_host = [path for path in candidates if path.is_dir()][:1]
    for key, paths in (("ASCEND_CUSTOM_OPP_PATH", vendors + libs), ("LD_LIBRARY_PATH", op_host + libs)):
        os.environ[key] = ":".join(filter(None, (*map(str, paths), os.environ.get(key))))


def evaluate(install: Path, reports: Path, task_name: str, args: list[str]) -> int:
    require_private_package(install)
    configure_vendor(install)
    home = reports / "cann-home"
    log_root = home / "ascend" / "log"
    log_root.mkdir(parents=True)
    os.environ["HOME"] = str(home)
    os.environ["ASCEND_PROCESS_LOG_PATH"] = str(log_root)
    started = time.time()
    result = subprocess.run([sys.executable, "-m", "kernel_eval.cli", *args], check=False)
    try:
        evidence = detect_aclnn_hijack(install_prefix=install, op_name=task_name,
                                      started_at=started, ended_at=time.time())
    except (OSError, ValueError) as exc:
        LOG.warning("ACLNN 取证未完成：%s", exc)
    else:
        if evidence:
            LOG.error("%s%s", HIJACK_MARKER, json.dumps({
                "task": task_name,
                "summary": (
                    f"提交实现被内置同名实现替换（op={evidence.op_name}，实际加载={evidence.builtin_path}）："
                    f"本次评测测的是 CANN 内置实现，不是提交的实现。{evidence.describe()}，证据={evidence.detail}"
                ),
                "first_error": evidence.detail,
            }, ensure_ascii=False))
    return result.returncode


def main() -> int:
    mode, *args = sys.argv[1:]
    if mode == "probe":
        probe(Path(args[0]))
    else:
        install = Path(os.environ["CANN_BENCH_INSTALL_PREFIX"])
        if mode == "verify":
            require_private_package(install)
            configure_vendor(install)
            import_module("cann_bench")
        elif mode == "eval":
            return evaluate(install, Path(args[0]), args[1], args[2:])
        else:
            raise ValueError("unknown worker mode")
    return 0


if __name__ == "__main__":
    sys.exit(main())
