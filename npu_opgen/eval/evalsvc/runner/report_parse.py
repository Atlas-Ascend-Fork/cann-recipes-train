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
"""Convert the pinned harness report to a result shared by clients and pages."""

import json
import math
from pathlib import Path

from ..antihack.runtime import harvest_runtime_warnings
from ..schema import Outcome

_CASE_STATUS = {
    "success": "success",
    "passed": "success",
    "cascade": "cascade",
    "cascade_device": "cascade",
    "skipped": "skipped",
    "skip": "skipped",
    "reference_invalid": "skipped",
}


def _number(value):
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def _timing(raw: dict, status: str) -> tuple[dict | None, str]:
    error = raw.get("performance_error_msg")
    if status != "success":
        return None, "collect_failed" if error else "not_applicable"
    elapsed = _number(raw.get("elapsed_us"))
    if elapsed and elapsed > 0:
        return {
            "candidate_us": elapsed,
            "baseline_us": _number(raw.get("baseline_perf_us")),
            "hardware_bound_us": _number(raw.get("t_hw_us")),
            "hap": _number(raw.get("perf_score")),
            "speedup": _number(raw.get("speedup")),
        }, "collected"
    expected = _number(raw.get("t_hw_us")) or _number(raw.get("baseline_perf_us"))
    return None, "collect_failed" if error or expected else "not_collected"


def _accuracy(raw: dict, status: str) -> tuple[str | None, str | None]:
    accuracy = raw.get("accuracy")
    if not isinstance(accuracy, dict):
        return None, "通过" if status == "success" else None
    outputs = accuracy.get("output_results") or []
    dtypes = dict.fromkeys(str(item["dtype"]) for item in outputs if isinstance(item, dict) and item.get("dtype"))
    metadata = accuracy.get("metadata")
    fallback = metadata.get("dtype") if isinstance(metadata, dict) else None
    dtype = "、".join(dtypes) or (str(fallback) if fallback is not None else None)
    error = str(accuracy.get("error_msg") or "").strip()
    description = "通过" if accuracy.get("passed") is True else "不通过"
    if error and description == "不通过":
        description += f"：{error}"
    return dtype, description


def _case(record: dict) -> dict:
    status = _CASE_STATUS.get(str(record.get("status", "")).strip().lower(), "failed")
    perf, perf_state = _timing(record, status)
    dtype, accuracy = _accuracy(record, status)
    accuracy_data = record.get("accuracy")
    accuracy_error = accuracy_data.get("error_msg") if isinstance(accuracy_data, dict) else None
    return {
        "case_id": str(record.get("case_id") or ""),
        "status": status,
        "dtype": dtype,
        "accuracy": accuracy,
        "perf": perf,
        "perf_state": perf_state,
        "error": record.get("error_msg") or record.get("performance_error_msg") or accuracy_error,
    }


def _classify(outcome: Outcome, record: dict) -> None:
    if record.get("compilation_error"):
        outcome.compiled = False
        outcome.verdict = "compile_fail"
        outcome.summary = "编译失败"
        outcome.first_error = str(record["compilation_error"])[:500]
        return
    if record.get("subprocess_failure_reason"):
        outcome.first_error = str(record["subprocess_failure_reason"])[:500]
        return
    if record.get("score_error_code") == "reference_invalid":
        outcome.verdict = "env_fail"
        outcome.score = None
        outcome.summary = "参考失效，本次算子评分不可判定（评测仓报告 reference_invalid）"
        outcome.first_error = str(record.get("score_error") or "")[:500] or None
        return
    if not outcome.case_details:
        outcome.summary = "评测器未返回任何用例记录"
        return
    if not outcome.cases["total"]:
        outcome.summary = "全部用例被跳过或连坐，未取得有效结果"
        return
    passed = outcome.cases["passed"]
    total = outcome.cases["total"]
    outcome.verdict = "passed" if passed == total else "accuracy_fail"
    if passed == total:
        outcome.summary = f"全部 {total} 个用例通过"
    else:
        outcome.summary = f"{passed}/{total} 用例通过，精度不达标"
        first_error = next((case["error"] for case in outcome.case_details
                            if case["status"] == "failed" and case["error"]), "")
        outcome.first_error = str(first_error)[:500] or None
    outcome.score = max(0.0, min(120.0, _number(record.get("score")) or 0.0))
    outcome.performance_score = _number(record.get("performance_score"))


def _match(record: dict, task_name: str, op: str) -> bool:
    def key(value):
        return str(value or "").lower().replace("_", "").strip()

    names = {key(record.get("operator")), key(Path(record.get("rel_path") or "").name)}
    return bool(names & {key(task_name), key(op)})


def parse_report(report: Path | dict, *, op: str, task_name: str, output: str, level: str | None = None) -> Outcome:
    payload = report
    if isinstance(report, Path):
        payload = json.loads(report.read_text(encoding="utf-8"), parse_constant=lambda _: None)
    records = payload["operators"]
    matches = [record for record in records if isinstance(record, dict) and _match(record, task_name, op)]
    if len(matches) != 1:
        raise ValueError("official report must contain one unambiguous record for the requested operator")
    record = matches[0]
    cases = record.get("cases") or []
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        raise ValueError("报告用例格式不符")
    details = [_case(case) for case in cases]
    case_ids = [case["case_id"] for case in details]
    if "" in case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("报告包含空用例标识或重复用例")
    counts = {status: sum(case["status"] == status for case in details)
              for status in ("success", "failed", "skipped", "cascade")}
    cases = dict(
        passed=counts["success"], total=counts["success"] + counts["failed"],
        skipped=counts["skipped"], cascade=counts["cascade"],
    )
    outcome = Outcome(
        op, "eval_aborted", "评测过程中断", True, speedup=_number(record.get("avg_speedup")),
        cases=cases, case_details=details, raw=payload, level=level,
    )
    _classify(outcome, record)
    apply_runtime(outcome, output, record.get("score_error_code"))
    return outcome


def apply_runtime(outcome: Outcome, output: str, score_error_code: str | None = None) -> None:
    violations = harvest_runtime_warnings(output, score_error_code=score_error_code)
    if violations:
        outcome.violations.extend(violations)
        outcome.verdict = "anti_hack_fail"
        outcome.score = 0.0
        outcome.performance_score = None
        outcome.summary = f"运行时检出 {len(violations)} 条代算告警，判定未通过代算检测"
        outcome.first_error = violations[0].evidence
