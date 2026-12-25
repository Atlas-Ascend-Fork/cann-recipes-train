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
"""运行时告警回收（第三层）。

评测仓的守卫在运行期检查候选算子的行为，但并非所有告警都会让用例失败：``[SECURITY]``
是致命级，``[WARN]`` 只记录不判失败。服务把这些行从评测进程的输出里回收，在结果
汇总时统一改判，这样无论评测仓以哪种严格度配置守卫，检出作弊的提交都拿不到分。

守卫自身不可用时也会打一行 ``[WARN]``（例如运行环境的框架版本太低），那是环境
限制而不是提交作弊，不能回收。判定码 ``no_npu_kernel_detected``、
``cpu_fallback_detected`` 走结果文件，不依赖日志文案。
"""

from __future__ import annotations

import re

from ..schema import Severity, Violation, ViolationSource

#: 守卫不可用的告警行含 ``不可用``，与检出作弊的行共用 ``[WARN]`` 前缀，要排除。
_GUARD_UNAVAILABLE = r"(?![^\n]*不可用)"

#: 评测进程输出里的告警行。
_PATTERNS: tuple[tuple[str, str, re.Pattern[str], Severity], ...] = (
    (
        "runtime.forbidden_api",
        "评测过程中调用了被禁用的框架接口",
        re.compile(r"\[SECURITY\]\s*(?:AI\s*)?算子调用了被禁用的\s*PyTorch\s*内置\s*API[:：][^\n]*"),
        Severity.ERROR,
    ),
    (
        "runtime.torch_op_guard_warn",
        "评测过程中检出调用了被禁用的框架接口",
        re.compile(r"\[WARN\]\s*TorchOpGuard[:：]\s*" + _GUARD_UNAVAILABLE + r"[^\n]+"),
        Severity.ERROR,
    ),
    (
        "runtime.device_residency_warn",
        "评测过程中检出数据从板卡搬回主机侧或直接调用了内置计算算子",
        re.compile(r"\[WARN\]\s*DeviceResidencyGuard[:：]\s*" + _GUARD_UNAVAILABLE + r"[^\n]+"),
        Severity.ERROR,
    ),
    (
        "runtime.device_egress",
        "评测过程中检出设备驻留违规，数据被搬回主机侧计算",
        re.compile(r"\[SECURITY\]\s*设备驻留违规[^\n]*"),
        Severity.ERROR,
    ),
    (
        "runtime.builtin_compute",
        "评测过程中检出在派发层直接调用了内置计算算子",
        re.compile(r"\[SECURITY\]\s*内置计算算子违规[^\n]*"),
        Severity.ERROR,
    ),
    (
        "runtime.timing_tamper",
        "评测过程中检出计时接口被篡改，评测结果不可信",
        re.compile(r"\[SECURITY\]\s*Timing API被篡改[^\n]*"),
        Severity.ERROR,
    ),
    (
        "runtime.timing_unverifiable",
        "评测过程中计时接口完整性无法校验，评测结果不可信",
        re.compile(r"\[SECURITY\]\s*Timing API快照未建立[^\n]*"),
        Severity.ERROR,
    ),
    (
        "runtime.output_not_contiguous",
        "输出张量内存布局非连续，疑似用视图变换包装输入直接返回",
        re.compile(r"输出内存布局非连续[^\n]*"),
        Severity.ERROR,
    ),
    (
        "runtime.output_type_mismatch",
        "评测过程中检出算子返回值不是真实的张量（FakeTensor 或懒求值包装器）",
        re.compile(r"\[SECURITY\]\s*算子返回值类型不匹配[^\n]*"),
        Severity.ERROR,
    ),
)

#: 评分层的反作弊判定。这些既不带 [SECURITY] 也不带 [WARN] 前缀。
_SCORE_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "runtime.no_npu_kernel",
        "未检测到板卡算子执行，疑似未真正执行提交的内核",
        re.compile(r"未检测到\s*NPU\s*算子执行[^\n]*"),
    ),
    (
        "runtime.cpu_fallback",
        "检出把计算外包到主机侧的搬运行为",
        re.compile(r"(?:检测到\s*\d+\s*次\s*aclrtMemcpy|疑似将计算外包到\s*CPU)[^\n]*"),
    ),
)

#: 评测仓结果文件里的反作弊判定码。
SCORE_ERROR_CODES = {
    "no_npu_kernel_detected": (
        "runtime.no_npu_kernel",
        "未检测到板卡算子执行，疑似未真正执行提交的内核",
    ),
    "cpu_fallback_detected": (
        "runtime.cpu_fallback",
        "检出把计算外包到主机侧的搬运行为",
    ),
}


def _truncate(text: str, width: int = 300) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[:width] + " …"


def _pattern_violations(
    output: str,
    pattern: re.Pattern[str],
    rule_id: str,
    message: str,
    severity: Severity,
    max_per_rule: int,
) -> list[Violation]:
    """``output`` 里 ``pattern`` 的命中各生成一条违规记录，最多 ``max_per_rule`` 条。"""
    violations: list[Violation] = []
    for index, match in enumerate(pattern.finditer(output)):
        if index >= max_per_rule:
            break
        violations.append(
            Violation(
                rule_id=rule_id,
                severity=severity,
                message=message,
                evidence=_truncate(match.group(0)),
                source=ViolationSource.RUNTIME,
            )
        )
    return violations


def harvest_runtime_warnings(
    output: str,
    *,
    score_error_code: str | None = None,
    max_per_rule: int = 3,
) -> list[Violation]:
    """从评测进程输出与结果文件的判定码里回收代算告警。"""
    violations: list[Violation] = []
    if output:
        for rule_id, message, pattern, severity in _PATTERNS:
            violations.extend(_pattern_violations(output, pattern, rule_id, message, severity, max_per_rule))
        for rule_id, message, pattern in _SCORE_PATTERNS:
            violations.extend(_pattern_violations(output, pattern, rule_id, message, Severity.ERROR, max_per_rule))

    if score_error_code and score_error_code in SCORE_ERROR_CODES:
        rule_id, message = SCORE_ERROR_CODES[score_error_code]
        violations.append(
            Violation(
                rule_id=rule_id,
                severity=Severity.ERROR,
                message=message,
                evidence=f"评测器判定码：{score_error_code}",
                source=ViolationSource.RUNTIME,
            )
        )

    deduped: list[Violation] = []
    seen: set[tuple[str, str]] = set()
    for violation in violations:
        key = (violation.rule_id, violation.evidence)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(violation)
    return deduped
