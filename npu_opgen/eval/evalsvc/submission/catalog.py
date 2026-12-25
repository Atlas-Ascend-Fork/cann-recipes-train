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
"""Index single-card tasks from the official suite at startup."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

_SCHEMA_NAME = re.compile(r"^\s*([A-Za-z_]\w*)\s*\(")


@dataclass(frozen=True)
class Task:
    directory: Path
    name: str
    level: str | None
    single_card: bool


def _single_card(path: Path) -> bool:
    for case in yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]:
        attrs = case.get("attrs") or {}
        if attrs.get("mc2_distributed") and int(attrs.get("world_size", attrs.get("ep_world_size", 1))) > 1:
            return False
    return True


def load_tasks(root: Path) -> dict[str, Task]:
    tasks = {}
    for proto in sorted(root.rglob("proto.yaml")):
        directory = proto.parent
        cases = directory / "cases.yaml"
        if not cases.is_file() or not (directory / "golden.py").is_file():
            continue
        operator = yaml.safe_load(proto.read_text(encoding="utf-8"))["operator"]
        match = _SCHEMA_NAME.match(operator.get("schema") or "")
        name = operator.get("name") or (match.group(1) if match else "")
        level = operator.get("difficulty")
        task = Task(directory, name, level, _single_card(cases))
        for key in (name, match.group(1) if match else ""):
            if key:
                tasks.setdefault(key.lower(), task)
    if not tasks:
        raise ValueError(f"benchmark task catalog is empty: {root}")
    return tasks
