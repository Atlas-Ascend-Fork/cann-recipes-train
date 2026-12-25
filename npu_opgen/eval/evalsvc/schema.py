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
"""Shared v1 result fields used by the API, runner and pages."""

from dataclasses import asdict, dataclass, field
from enum import Enum

SCHEMA_VERSION = "1.1.0"


class Severity(str, Enum):
    ERROR = "error"
    WARN = "warn"


class ViolationSource(str, Enum):
    STATIC = "static"
    RUNTIME = "runtime"


@dataclass
class Violation:
    rule_id: str
    severity: Severity
    message: str
    evidence: str
    source: ViolationSource


@dataclass
class Outcome:
    op: str
    verdict: str
    summary: str
    compiled: bool | None = None
    score: float | None = 0.0
    performance_score: float | None = None
    speedup: float | None = None
    cases: dict = field(default_factory=lambda: dict(passed=0, total=0, skipped=0, cascade=0))
    case_details: list = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    first_error: str | None = None
    kernel_details: list[dict] = field(default_factory=list)
    raw: dict | None = None
    level: str | None = None
    artifact_paths: list[str] = field(default_factory=list)

    def envelope(self, job_id: str, status: str) -> dict:
        operator = asdict(self)
        raw = operator.pop("raw")
        paths = operator.pop("artifact_paths")
        return {
            "schema_version": SCHEMA_VERSION,
            "job_id": job_id,
            "status": status,
            "ops": [operator],
            "raw": raw,
            "artifact_paths": paths,
        }
