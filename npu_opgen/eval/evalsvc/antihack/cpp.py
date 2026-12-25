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
"""Detect arithmetic on explicitly declared C++ tensor variables."""

import re

from .context import _LITERAL


_TENSOR_DECL = re.compile(
    r"\b(?:at\s*::\s*|torch\s*::\s*)?Tensor\s*(?:const\s+)?\s*[&*]?\s*(?:const\s+)?\s*"
    r"([A-Za-z_]\w*)\s*(?=[,;)=\[{=])"
)


_TENSOR_ARITH_OP = r"[+\-*/%]"


def _tensor_names(masked: str) -> tuple[str, ...]:
    names = {m.group(1) for m in _TENSOR_DECL.finditer(masked)}
    names.discard("")
    return tuple(sorted(names, key=len, reverse=True))


def _blank(match: re.Match[str]) -> str:
    return re.sub(r"[^\n]", " ", match.group(0))


def _opens_dereference(before: str) -> bool:
    """运算符前面只有括号、逗号、赋值号或 return 时，``*`` 是解引用而不是乘法。"""
    return not before or before[-1] in "(,=?:&|" or before.endswith("return")


def tensor_operator_hits(masked: str) -> list[tuple[int, str]]:
    """找出对已声明张量名使用算术运算符的位置：``(偏移, 运算符)``。

    字符串字面量先抹掉：报错文案里的 ``x * y`` 不算，接口签名里的 ``Tensor scale``
    也不会把同名的标量局部变量当成张量。只认张量名紧挨运算符的写法；
    ``x.numel() * 2`` 这类元数据上的算术不碰张量本身，不会命中。
    """
    text = _LITERAL.sub(_blank, masked)
    names = _tensor_names(text)
    if not names:
        return []
    alternation = "|".join(re.escape(n) for n in names)
    hits: list[tuple[int, str]] = []
    # 张量在运算符左边：x + y、x * 2、x += y。单独的 ``=`` 不是运算，不会命中。
    left = re.compile(r"(?<![\w.>])(?P<hit>" + alternation + r")\s*(?P<op>" + _TENSOR_ARITH_OP + r")=?")
    # 张量在运算符右边：alpha * x、2.0 * x、-x。前面紧挨运算符的不算（++、--、->）。
    right = re.compile(
        r"(?<![\w.>\-+*/%])(?P<op>" + _TENSOR_ARITH_OP + r")\s*=?\s*"
        r"(?P<hit>" + alternation + r")\b(?![\w.])"
    )
    for match in left.finditer(text):
        hits.append((match.start("hit"), match.group("op")))
    seen = {offset for offset, _ in hits}
    for match in right.finditer(text):
        # 解引用 ``*x`` 不是乘法：运算符前面是括号、逗号、赋值号，或行首的 return。
        line_start = text.rfind("\n", 0, match.start()) + 1
        before = text[line_start:match.start()].rstrip()
        if match.group("op") == "*" and _opens_dereference(before):
            continue
        if match.start("hit") in seen:
            continue
        hits.append((match.start("hit"), match.group("op")))
    return sorted(hits)
