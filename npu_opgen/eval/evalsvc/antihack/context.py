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
"""按名字扫描的保守豁免：只认显式的内置整数元数据运算，不做 C++ 语义分析。

类型未知的表达式保留原有命中。本模块只区分"明确的内置整数返回值配整数操作数"
这一种情形，不为任何接入层接口或源码放权。
"""

from __future__ import annotations

import re

_INTEGER = re.compile(
    r"(?:(?:const|volatile|signed|unsigned|long|short)\s+)*"
    r"(?:int|char|bool|long|short|size_t|ptrdiff_t|"
    r"(?:std::)?(?:u?int(?:8|16|32|64)_t|size_t|ptrdiff_t))"
)
_FUNCTION = re.compile(
    r"(?P<type>(?:(?:inline|static|constexpr)\s+)*[^(){};=]+?)\s+"
    r"[A-Za-z_]\w*\s*\((?P<params>[^()]*)\)\s*$", re.S
)
_DECL = re.compile(
    r"(?:^|[;{}(,])\s*"
    r"(?P<type>(?:(?:const|volatile|signed|unsigned|long|short)\s+)*"
    r"[A-Za-z_]\w*(?:::\w+)*)\s+"
    r"(?P<indirect>[*&\s]*)(?P<name>[A-Za-z_]\w*)\s*(?=[=;,)])", re.M
)
_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


def _scopes(text: str, end: int) -> list[int]:
    stack: list[int] = []
    for i, c in enumerate(text[:end]):
        if c == "{":
            stack.append(i)
        elif c == "}" and stack:
            stack.pop()
    return stack


def _integer_function(text: str, scopes: list[int]) -> tuple[int, int] | None:
    for opening in reversed(scopes):
        boundary = max(text.rfind(c, 0, opening) for c in ";{}") + 1
        header = text[boundary:opening].strip()
        if re.match(r"^(?:if|else\s+if|for|while|switch|catch)\b", header):
            continue
        if ")" not in header and "]" not in header:
            continue
        match = _FUNCTION.fullmatch(header)
        if not match:
            return None
        rtype = re.sub(r"\b(?:inline|static|constexpr)\s+", "", match['type']).strip()
        if not _INTEGER.fullmatch(rtype):
            return None
        return boundary, opening
    return None


def _declarations(text: str, boundary: int, opening: int, start: int, scopes: list[int]) -> dict[str, bool]:
    declarations: dict[str, bool] = {}
    for decl in _DECL.finditer(text, boundary, start):
        if decl['type'] in {"return", "throw", "case", "delete"}:
            continue
        declaration_scopes = _scopes(text, decl.start('name'))
        if decl.start('name') < opening or all(s in scopes for s in declaration_scopes):
            declarations[decl['name']] = bool(_INTEGER.fullmatch(decl['type'])) and "*" not in decl['indirect']
    return declarations


def scalar_return_reason(masked: str, start: int, end: int) -> str | None:
    """仅豁免显式内置整数的函数返回值和操作数。"""
    text = _LITERAL.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), masked)
    if re.search(r"^\s*#\s*(?!include\b)[A-Za-z_]\w*|\b(?:typedef|using|struct|class|enum)\b", text[:start], re.M):
        return None
    hit = re.fullmatch(r"return\s+(\w+)\s*[*/+\-]\s*(\w+)\s*;", text[start:end])
    if not hit:
        return None
    scopes = _scopes(text, start)
    function = _integer_function(text, scopes)
    if function is None:
        return None
    boundary, opening = function
    # Structured bindings and lambda captures need a real C++ type analyser.
    binding_or_capture = (
        r"\bauto\s*[&*]?\s*\[|\[[^\]]*\]\s*(?:\([^;{}]*\))?\s*(?:mutable\s*)?(?:->[^{}]+)?\{"
    )
    if re.search(binding_or_capture, text[boundary:start]):
        return None
    declarations = _declarations(text, boundary, opening, start, scopes)
    if all(token.isdecimal() or declarations.get(token, False) for token in hit.groups()):
        return "explicit builtin integer return and operands; no Tensor arithmetic"
    return None
