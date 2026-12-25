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
"""Apply the existing C++ anti-delegation rules to an AscendC submission."""

import math
import re
from dataclasses import dataclass, field

from ..schema import Severity, Violation, ViolationSource
from .context import scalar_return_reason
from .cpp import tensor_operator_hits
from .rules import (
    DEFAULT_RULES,
    USING_NAMESPACE,
    dynamic_rules,
    namespace_alias_rules,
    token_paste_rules,
    using_namespace_rules,
)

_PARTS = {"kernel_src": "kernel", "launch_h_src": "plugin", "plugin_src": "plugin"}
_LABELS = {"kernel_src": "内核实现", "launch_h_src": "启动声明头", "plugin_src": "框架接入层"}
_MATH_NAMES = frozenset(name for name in dir(math) if not name.startswith("_"))
_MATH_CALL = re.compile(r"\bmath\.(_?[A-Za-z][A-Za-z0-9_]*)\s*\(")
_COMMENTS = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)
_DTYPE = re.compile(
    r"\.\s*to\s*\(\s*(?:torch\.(?:float|double|half|bfloat|bool|int|long|short|byte|uint|complex)\w*"
    r"|[A-Za-z_][A-Za-z0-9_]*_dtype|dtype)\s*[,)]"
)
_ACLNN_DECL = re.compile(r"aclnnStatus\s*$")


@dataclass
class ScanResult:
    violations: list[Violation] = field(default_factory=list)
    exemptions: list[dict] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(item.severity is Severity.ERROR for item in self.violations)


def _rules(masked: str, scope: str, op: str, task: str):
    yield from (rule for rule in DEFAULT_RULES if rule.applies_to(scope))
    yield from dynamic_rules(op, task)
    if scope == "plugin":
        yield from namespace_alias_rules(masked)
        yield from token_paste_rules(masked)
        if USING_NAMESPACE.search(masked):
            yield from using_namespace_rules()


def _location(source: str, lines: list[str], part: str, start: int) -> str:
    line = source.count("\n", 0, start)
    evidence = lines[line].strip()
    if len(evidence) > 200:
        evidence = evidence[:200] + " …"
    return f"{_LABELS[part]} 第 {line + 1} 行：{evidence}"


def _mask_math(match: re.Match) -> str:
    return match[0].replace(".", "@", 1) if match[1] in _MATH_NAMES else match[0]


def _declaration(masked: str, offset: int, rule_id: str) -> bool:
    if rule_id not in {"lowlevel.aclnn", "lowlevel.same_name_builtin"}:
        return False
    start = masked.rfind("\n", 0, offset) + 1
    return bool(_ACLNN_DECL.search(masked[start:offset]))


def _scan_part(result: ScanResult, source: str, part: str, scope: str, op: str, task: str) -> None:
    masked = _COMMENTS.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), source)
    masked = _MATH_CALL.sub(_mask_math, masked)
    masked = _DTYPE.sub(lambda match: match[0].replace(".", "@", 1), masked)
    lines = source.split("\n")
    for rule in _rules(masked, scope, op, task):
        _scan_rule(result, rule, source, masked, lines, part)
    if scope == "plugin":
        for offset, _operator in tensor_operator_hits(masked)[:3]:
            result.violations.append(Violation(
                "host.tensor_operator", Severity.ERROR, "框架接入层用张量运算符完成了计算",
                _location(source, lines, part, offset), ViolationSource.STATIC,
            ))


def _scan_rule(result: ScanResult, rule, source: str, masked: str, lines: list[str], part: str) -> None:
    count = 0
    for match in rule.compiled().finditer(masked):
        if _declaration(masked, match.start(), rule.rule_id):
            continue
        evidence = _location(source, lines, part, match.start())
        reason = None
        if rule.rule_id == "host.tensor_operator_arith":
            reason = scalar_return_reason(masked, match.start(), match.end())
        if reason:
            result.exemptions.append(dict(rule_id=rule.rule_id, evidence=evidence, reason=reason))
            continue
        result.violations.append(
            Violation(rule.rule_id, rule.severity, rule.message, evidence, ViolationSource.STATIC)
        )
        count += 1
        if count == 3:
            break


def scan_source(parts: dict[str, str], op_name: str, task_name: str) -> ScanResult:
    # cmake_src has the baseline text validation. Build code runs in the deployment's isolation boundary.
    result = ScanResult()
    for part, scope in _PARTS.items():
        _scan_part(result, parts[part], part, scope, op_name, task_name)
    return result
