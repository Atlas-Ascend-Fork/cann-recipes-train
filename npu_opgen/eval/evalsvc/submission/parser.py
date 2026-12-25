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
"""Read four top-level string assignments without executing the submission."""

import ast
import re
from dataclasses import dataclass

FOUR_PART_VARS = ("kernel_src", "launch_h_src", "plugin_src", "cmake_src")
_FRAGMENT = re.compile(r"\bTORCH_LIBRARY_FRAGMENT\s*\(\s*cann_bench\s*,\s*([A-Za-z_]\w*)\s*\)")
_NAME = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class ParsedSubmission:
    op_name: str
    parts: dict[str, str]


def _string(node: ast.AST | None) -> str | None:
    pending = [node]
    chunks = []
    while pending:
        item = pending.pop()
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            chunks.append(item.value)
        elif isinstance(item, ast.BinOp) and isinstance(item.op, ast.Add):
            pending.extend((item.right, item.left))
        else:
            return None
    return "".join(chunks)


def _assigned_parts(tree: ast.Module) -> dict[str, str]:
    parts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if isinstance(target, ast.Name) and target.id in FOUR_PART_VARS:
                parts[target.id] = _source_part(target.id, node.value)
    return parts


def _source_part(name: str, node: ast.AST | None) -> str:
    value = _string(node)
    if not value or not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be a nonempty string without NUL")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must contain valid Unicode text") from exc
    return value


def _registered_name(source: str) -> str:
    fragments = _FRAGMENT.findall(source)
    for binding in dict.fromkeys([*fragments, "m"]):
        pattern = rf'\b{re.escape(binding)}\s*\.\s*def\s*\(\s*["\x27]\s*([A-Za-z_]\w*)\s*\('
        matches = set(re.findall(pattern, source))
        if not matches:
            continue
        if len(matches) != 1:
            break
        name = next(iter(matches))
        if _NAME.fullmatch(name):
            return name
        break
    raise ValueError("plugin_src must register exactly one cann_bench operator")


def parse_submission(text: str) -> ParsedSubmission:
    try:
        tree = ast.parse(text)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError(f"invalid source assignment syntax: {exc}") from exc
    parts = _assigned_parts(tree)
    missing = set(FOUR_PART_VARS) - parts.keys()
    if missing:
        raise ValueError(f"missing source parts: {', '.join(sorted(missing))}")
    return ParsedSubmission(_registered_name(parts["plugin_src"]), parts)
