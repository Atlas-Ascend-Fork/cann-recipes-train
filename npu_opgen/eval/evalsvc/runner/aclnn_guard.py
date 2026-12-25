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
"""ACLNN 通道防劫持断言。

提交以自定义算子包（ACLNN 形态）实现、且算子名与 CANN 内置算子同名时，有一条
静默出错的路径：算子包的 host 实现库没被图引擎加载时，op_impl 不会注册，同名算子
由内置实现顶替，评测照常出结果，测的却不是提交的实现。

本断言在评测完成后、结论落定前检查这一情形：解析本次评测子进程的图引擎与算子
加载日志，凡提交自带算子包、且证据显示实际加载的不是提交的实现，即判失败。

证据有两类：

1. 算子库加载失败行（ERROR 级，稳定出现）：

   ``[ERROR] GE(<pid>,python3.12):... Failed to load built-in library
   `<安装目录>/cann_bench/opp/<vendor>/.../libcust_opmaster_rt2.0.so` via dlopen.``

   行内含本任务的安装路径，可按任务归属。该库装载着这个 vendor 全部算子的
   host 实现，加载失败意味着 op_impl 注册链断裂，同名算子的 kernel 只能由内置顶替。

2. 算子二进制描述文件的读取行（INFO 级，仅高日志级别可见）：

   ``[INFO] OP(<pid>,...):... OpName:[<Op>_0] Reading json path: <path>/...``

   读取路径不在本任务安装目录下，说明实际加载的是别处的实现；在安装目录下则
   证明提交的实现正常加载。

非 ACLNN 通道（四段式文本、Triton、PyPTO、TileLang 等）不带算子包，不存在同名
顶替的问题，断言直接跳过。断言只读日志、不占卡；自身出错按"证据不足"放行并告警，
不拦正常评测。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

#: plog 根目录：CANN 按 ``$HOME/ascend/log/<级别>/plog/plog-<pid>_<ts>.log`` 落盘。
LOG_ROOT_PARTS = ("ascend", "log")
#: 同时扫两级目录：run（默认 INFO+）与 debug（高日志级别时的算子模块 INFO 行在此）。
PLOG_DIRS = ("run/plog", "debug/plog")

#: 单个 plog 文件的大小上限，超过即跳过（防止读入异常巨大的日志）。
PLOG_FILE_MAX_BYTES = 32 * 1024 * 1024

#: plog 文件名与 mtime 都在评测窗口内才纳入；前后留少量时钟/落盘余量。
WINDOW_BEFORE_SECONDS = 2.0
WINDOW_AFTER_SECONDS = 30.0

#: CANN 内置 kernel json 的定位模式：
#: ``<cann>/opp/built-in/op_impl/ai_core/tbe/kernel/<soc>/<分类>/<算子目录>/<Op>_<hash>.json``。
#: 环境变量 ``ASCEND_OPP_PATH``、``ASCEND_HOME_PATH`` 都没给时，从常见安装根往下找一到两层。
BUILTIN_ASCEND_ROOT = Path("/usr/local/Ascend")
BUILTIN_KERNEL_SUBDIR = "opp/built-in/op_impl/ai_core/tbe/kernel"
BUILTIN_KERNEL_GLOBS = (f"*/{BUILTIN_KERNEL_SUBDIR}", f"*/*/{BUILTIN_KERNEL_SUBDIR}")
BUILTIN_TWIN_PATTERN = "*/*/*/{op}_*.json"

#: payload 归属判定的最低门槛：安装目录下的 vendor 包（与 harness 注入
#: ``ASCEND_CUSTOM_OPP_PATH`` 的判定键一致）。
PAYLOAD_OPP_RELPATH = ("cann_bench", "opp")

#: GE 算子库装载失败行。措辞随库的检索层变化（built-in/custom_ops library），
#: 按 ``\S+`` 兜住。
_DLOPEN_FAIL_RE = re.compile(r"Failed to load \S+ library `(?P<lib>[^`]+)` via dlopen")

#: per-op 二进制 json 读取行，两种形式：``OpName:[<Op>_0] Reading json path: P``
#: 与 ``OpName:[<Op>_0] Read jsonfile [P] successfully.``。``{op}`` 占位符按
#: 算子名填充后编译。
_OP_JSON_RE_TEMPLATE = (
    r"OpName:\[{op}_[0-9]+\] "
    r"(?:Reading json path: (?P<reading>\S+)|Read jsonfile \[(?P<bracket>[^\]]*)\])"
)


@dataclass(frozen=True)
class HijackEvidence:
    """劫持检出的证据，足够在 summary 里一句话说清"测错了对象"。"""

    op_name: str
    #: 内置同名实现路径（twin 命中时的代表性 json），给"实际加载"定位。
    builtin_path: str
    #: 检出的原始证据行（截断），进 first_error 供排查。
    detail: str
    #: 证据来源文件（plog 路径）。
    source: str
    #: 证据类型：提交的算子库装载失败 / per-op json 读取归属错误。
    kind: str

    def describe(self) -> str:
        if self.kind == "payload_lib_load_failed":
            return (
                f"提交的算子库装载失败（{self.detail}），"
                f"op_impl 未注册，同名算子只能由内置实现顶替"
            )
        return f"per-op 二进制 json 从内置路径读取（{self.detail}）"


def ascend_roots() -> list[Path]:
    """查找内置算子实现的根目录：环境变量给出的安装位置优先，其次是常见安装根。

    ``ASCEND_OPP_PATH`` 指向 ``<cann>/opp``，取其上一级；``ASCEND_HOME_PATH`` 通常
    就是 ``<cann>``。
    """
    roots: list[Path] = []
    opp_path = os.environ.get("ASCEND_OPP_PATH", "").strip()
    if opp_path:
        roots.append(Path(opp_path).parent)
    home_path = os.environ.get("ASCEND_HOME_PATH", "").strip()
    if home_path:
        roots.append(Path(home_path))
    roots.append(BUILTIN_ASCEND_ROOT)
    return roots


def _kernel_roots(ascend_root: Path) -> Iterator[Path]:
    patterns = (BUILTIN_KERNEL_SUBDIR, *BUILTIN_KERNEL_GLOBS)
    for pattern in patterns:
        for found in ascend_root.glob(pattern):
            if found.is_dir():
                yield found


def payload_opp_root(install_prefix: Path) -> Path | None:
    """提交是否内嵌 ACLNN opp payload（vendor 目录存在即视为提交了自定义算子包）。

    与 harness 注入 ``ASCEND_CUSTOM_OPP_PATH`` 的判定键保持同一拼写；目录不存在
    视为非 aclnn 通道，断言跳过。
    """
    opp_root = Path(install_prefix).joinpath(*PAYLOAD_OPP_RELPATH)
    if not opp_root.is_dir():
        return None
    for child in sorted(opp_root.iterdir()):
        if child.is_dir():
            return child
    return None


def _twin_in(kernel_root: Path, op_name: str) -> Path | None:
    """一个 kernel 根目录下与 ``op_name`` 同名的内置实现 json；没有则返回 None。"""
    pattern = BUILTIN_TWIN_PATTERN.format(op=op_name)
    for candidate in sorted(kernel_root.glob(pattern)):
        if candidate.name.startswith(f"{op_name}_") and candidate.suffix == ".json":
            return candidate
    return None


def find_builtin_twin(op_name: str, ascend_root: Path | None = None) -> str | None:
    """CANN 内置是否存在同名算子实现，命中返回代表性 json 路径。

    内置 kernel 树按 ``<soc>/<分类>/<算子目录>/<Op>_<hash>.json`` 布局，文件名以
    ``<Op>_`` 起头即同名；无内置同名则不存在顶替对象，断言跳过。
    """
    roots = [ascend_root] if ascend_root is not None else ascend_roots()
    for root in roots:
        if not root.is_dir():
            continue
        for kernel_root in sorted(_kernel_roots(root)):
            twin = _twin_in(kernel_root, op_name)
            if twin is not None:
                return str(twin)
    return None


def _job_plog_texts(
    install_prefix: Path, started_at: float, ended_at: float
) -> Iterator[tuple[Path, str]]:
    """按评测时间窗 + 内容归属筛出本 job eval 子进程的 plog 文本。

    plog 按进程分文件、全局共享目录，并发任务会交叉；本 job 安装路径只有本 job
    的 eval 子进程会引用（GE 装载失败行与 vendor 配置读取行都带安装路径），因此
    用内容匹配做 job 归属，比 pid 匹配更稳（pid 在子进程退出后无从枚举）。
    """
    log_root = Path.home().joinpath(*LOG_ROOT_PARTS)
    prefix = str(install_prefix)
    for part in PLOG_DIRS:
        plog_dir = log_root / part
        if not plog_dir.is_dir():
            continue
        try:
            entries = sorted(plog_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        except OSError:
            continue
        for entry in entries:
            if not entry.name.startswith("plog-"):
                continue
            try:
                stat = entry.stat()
            except OSError:
                continue
            if not _in_window(stat, started_at, ended_at):
                continue
            try:
                text = entry.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if prefix in text:
                yield entry, text


def _in_window(stat: os.stat_result, started: float, ended: float) -> bool:
    return (
        stat.st_size <= PLOG_FILE_MAX_BYTES
        and started - WINDOW_BEFORE_SECONDS <= stat.st_mtime <= ended + WINDOW_AFTER_SECONDS
    )


def _extract_op_json_path(match: re.Match[str]) -> str:
    for key in ("reading", "bracket"):
        value = match.group(key)
        if value:
            return value.strip("[]")
    return ""


def detect_aclnn_hijack(
    *,
    install_prefix: Path,
    op_name: str,
    started_at: float,
    ended_at: float,
) -> HijackEvidence | None:
    """评测后防劫持断言。返回证据即判劫持；``None`` 表示无劫持或证据不足。

    只读日志、不占卡。调用方需自行兜住本函数的意外异常（按证据不足放行）。
    """
    if payload_opp_root(install_prefix) is None:
        return None
    builtin = find_builtin_twin(op_name)
    if builtin is None:
        return None
    prefix = str(install_prefix)
    op_json_re = re.compile(_OP_JSON_RE_TEMPLATE.format(op=re.escape(op_name)))
    for plog_path, text in _job_plog_texts(install_prefix, started_at, ended_at):
        # 证据一：提交的算子库装载失败。libcust_opmaster 装载着 vendor 全部
        # 算子的 host 实现，装载失败 = op_impl 注册恒不发生，同名算子被内置顶替。
        for match in _DLOPEN_FAIL_RE.finditer(text):
            lib = match.group("lib")
            if Path(lib).name.startswith("libcust_opmaster") and lib.startswith(prefix):
                return HijackEvidence(
                    op_name=op_name,
                    builtin_path=builtin,
                    detail=match.group(0)[:400],
                    source=str(plog_path),
                    kind="payload_lib_load_failed",
                )
        # 证据二：per-op json 读取归属。读取路径不在本 job 安装目录下（内置、
        # 其他 vendor 包都算）即实际加载对象不是提交实现。
        for match in op_json_re.finditer(text):
            path = _extract_op_json_path(match)
            if path and not path.startswith(prefix):
                return HijackEvidence(
                    op_name=op_name,
                    builtin_path=builtin,
                    detail=match.group(0)[:400],
                    source=str(plog_path),
                    kind="builtin_json_read",
                )
    return None
