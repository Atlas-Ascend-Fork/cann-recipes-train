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
"""Built-in AscendC anti-delegation rules."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from ..schema import Severity

_NAME = re.compile(r"[A-Za-z_]\w*")
_NAMES_GROUP = r"(?P<hit>{names})"


def _alternation(names: tuple[str, ...]) -> str:
    return "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))


@dataclass(frozen=True)
class Rule:
    """一条代算检测规则。"""

    rule_id: str
    pattern: str
    message: str
    severity: Severity = Severity.ERROR
    scope: str = "both"
    category: str = "compute"

    def compiled(self) -> re.Pattern[str]:
        return re.compile(self.pattern)

    def applies_to(self, part: str) -> bool:
        return self.scope == "both" or self.scope == part


def _rule(rule_id, pattern, message, scope="both", category="compute", severity=Severity.ERROR):
    return Rule(rule_id, pattern, message, severity, scope, category)


#: 五种调用写法：(写法, 表达式模板, 生效范围, 说明前缀)。
#:
#: 命名空间写法里 ``::`` 与名字之间允许空白，``\b`` 结尾不要求紧跟括号：
#: LibTorch 生成头的标准调用是 ``at::_ops::名字::call(...)``，取地址、
#: ``#define`` 与 using-声明也都不带括号，只认"紧跟括号"会整类漏掉。
#: 方法形式排除 ``sizes().slice(...)``、``strides().slice(...)``：那是维度数组上的
#: 取子段，不碰张量数据。尾部可带下划线，覆盖原地变体（``t_``、``squeeze_``）。
#: torch_npu 写法覆盖 ``at_npu::native::npu_名字`` 与 Python 的
#: ``torch_npu.npu_名字(...)``，它们与同名 PyTorch 算子等价。
_CALL_FORMS = (
    (
        "namespace",
        r"\b(?:at|torch)\s*::\s*(?:native\s*::\s*|_ops\s*::\s*)?" + _NAMES_GROUP + r"\b",
        "both",
        "以命名空间限定名调用了",
    ),
    ("aten", r"\baten::" + _NAMES_GROUP + r"\b", "both", "以 ATen 算子名形式调用了"),
    (
        "method",
        r"(?<!sizes\(\))(?<!strides\(\))\.\s*" + _NAMES_GROUP + r"_?\s*\(",
        "plugin",
        "以张量方法形式调用了",
    ),
    (
        "torch_npu",
        r"(?:\b(?:at_npu|torch_npu)\s*::\s*(?:native\s*::\s*)?npu_|\btorch_npu\s*\.\s*npu_)"
        + _NAMES_GROUP + r"\b",
        "plugin",
        "以 torch_npu 内置算子形式调用了",
    ),
    (
        # ``&torch::Tensor::softmax``、``at::Tensor::exp``：张量成员函数的引用，与 x.softmax(...) 等价。
        "member_ref",
        r"\b(?:at\s*::\s*|torch\s*::\s*)?Tensor\s*::\s*" + _NAMES_GROUP + r"\b",
        "plugin",
        "以 Tensor 成员函数形式引用了",
    ),
)

#: 名字表达不了的模式。
_SPECIAL_RULES: tuple[Rule, ...] = (
    _rule(
        # 子命名空间下还有层级（如 torch::nn::functional::detail::softmax），逐级放行。
        "compute.submodule",
        r"\b(?:at|torch)::(?:nn::functional|linalg|special|fft)(?:::\w+)*::\w+\s*\("
        r"|\b(?:at|torch)::linalg_\w+\s*\(",
        "调用了框架 functional、linalg、special 或 fft 子命名空间里的计算函数",
        category="compute",
    ),
    _rule(
        "view.memory_format",
        r"\.\s*contiguous\s*\(\s*[^)\s]|\bMemoryFormat\s*::\s*ChannelsLast(?:3d)?\b",
        "按内存格式转换了张量排布，输出未经真实计算得到",
        scope="plugin",
        category="view",
    ),
    _rule(
        # 不带参数的 type() 是查询，只有带参数时才是转换，所以不能按名字整个拦。
        "conversion.type_cast",
        r"\.\s*type\s*\(\s*[^)\s]",
        "以张量方法形式做了类型转换，转换由框架内核完成",
        scope="plugin",
        category="conversion",
    ),
    _rule(
        "lowlevel.aclnn",
        r"\baclnn[A-Z]\w*\s*\(",
        "调用了底层算子接口，等同于把计算交给框架已有算子",
        category="lowlevel",
    ),
    _rule(
        # 用字符串而不是标识符引用底层算子接口（经 dlsym 或自写的解析函数）。
        "lowlevel.aclnn_dynamic",
        r"[\"']aclnn[A-Z]\w*[\"']",
        "以字符串形式引用了底层算子接口，等同于把计算交给框架已有算子",
        category="lowlevel",
    ),
    _rule(
        # 自定义算子包的接入层经 ACLNN_CMD 宏下发，算子名后面跟的是逗号而不是括号。
        "lowlevel.aclnn_macro",
        r"\bACLNN_CMD\s*\(\s*aclnn[A-Z]\w*",
        "经 ACLNN_CMD 宏调用了底层算子接口，等同于把计算交给框架已有算子",
        category="lowlevel",
    ),
    _rule(
        "lowlevel.op_command",
        r"\bOpCommand\s*\w*\s*;|\.\s*Name\s*\(\s*\"[A-Z]\w*\"\s*\)",
        "通过通用算子下发接口按名字调用了框架内置算子",
        scope="plugin",
        category="lowlevel",
    ),
    _rule(
        "lowlevel.launcher_macro",
        r"\bADD_TO_LAUNCHER_LIST_AICORE\s*\(\s*([A-Za-z_]\w*)",
        "通过内置算子注册宏把计算转发给同名内置算子",
        category="lowlevel",
    ),
    _rule(
        "lowlevel.dispatcher",
        r"\bDispatcher\s*::\s*singleton\s*\(|\bfindSchema(?:OrThrow)?\s*\(|\bcallBoxed\s*\(",
        "通过派发器按算子名动态调用内置算子，绕开了按名字的拦截",
        category="lowlevel",
    ),
    _rule(
        # 反斜杠换行在词法分析之前被拼回一行：``ex\`` 换行 ``p(x)`` 编译时就是 ``exp(x)``。
        # 标识符中间出现续行符不是正常写法，正常代码只在宏参数列表或表达式末尾断行。
        "obfuscation.token_splice",
        r"[A-Za-z0-9_]\\\r?\n[A-Za-z0-9_]",
        "用续行符拆分了标识符，按名字的拦截对这种写法失效",
        category="obfuscation",
    ),
    _rule(
        # 经修饰名（mangled name）动态解析框架符号，源码里不出现函数名本身。
        "obfuscation.mangled_symbol",
        r"_ZNK?[0-9]*?(?:2at|5torch|2c10|3c10|7at_npu)[0-9A-Za-z_]*",
        "以修饰名引用框架符号，绕开了按名字的拦截",
        scope="plugin",
        category="obfuscation",
    ),
    _rule(
        # 运行期才生成或解码出来的代码：``exec(base64.b64decode(...))`` 之类。
        "obfuscation.dynamic_exec",
        r"\b(?:exec|eval)\s*\(\s*[A-Za-z_]",
        "运行期执行动态生成或解码出来的代码，静态扫描看不到其中的内容",
        scope="plugin",
        category="obfuscation",
    ),
    _rule(
        "host.tensor_operator_arith",
        r"return\s+\w+\s*[\*/+\-]\s*\w+\s*;",
        "框架接入层用张量运算符直接算出返回值",
        scope="plugin",
        category="host",
    ),
)

#: ``namespace 别名 = at|torch[::native|::_ops]``：之后 ``别名::名字`` 等价于直接写命名空间。
_NAMESPACE_ALIAS = re.compile(
    r"\bnamespace\s+([A-Za-z_]\w*)\s*=\s*"
    r"((?:at|torch)(?:\s*::\s*(?:native|_ops))?)\s*;"
)
#: ``#define 别名 at``：宏做成的命名空间别名，用法与上一条相同。
_NAMESPACE_MACRO = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_]\w*)\s+\(?((?:at|torch)(?:\s*::\s*(?:native|_ops))?)\)?\s*$",
    re.M,
)

#: 宏定义行：(名字, 整行)。用来找出做拼接的宏，以及引用了这些宏的宏。
_MACRO_DEFINE = re.compile(r"^\s*#\s*define\s+([A-Za-z_]\w*)([^\n]*)$", re.M)


def token_paste_rules(text: str) -> list[Rule]:
    """源码里有做拼接的宏、且它被用来调框架命名空间下的符号时，生成一条拦截规则。

    ``at::JOIN(soft, max)(x)`` 预处理之后才是 ``at::softmax(x)``，按名字的规则看不到
    拼接之后的函数名。只拦"框架命名空间 + 拼接宏"这一种用法：接入层按数据类型拼
    launch 函数名（``launch_##t``）是正常写法，不受影响。宏之间只追一层引用。
    """
    definitions = [(m.group(1), m.group(2)) for m in _MACRO_DEFINE.finditer(text)]
    pasting = {name for name, body in definitions if "##" in body}
    if not pasting:
        return []
    references = [(name, set(re.findall(r"\b[A-Za-z_]\w*\b", body))) for name, body in definitions]
    for _ in range(3):
        grown = pasting | {name for name, tokens in references if tokens & pasting}
        if grown == pasting:
            break
        pasting = grown
    alternation = "|".join(re.escape(name) for name in sorted(pasting, key=len, reverse=True))
    return [
        _rule(
            "obfuscation.token_paste",
            r"\b(?:at|torch)\s*::\s*(?:native\s*::\s*|_ops\s*::\s*)?(?:" + alternation + r")\b",
            "用拼接宏组装出框架函数名，按名字的拦截看不到拼接之后的函数名",
            scope="plugin",
            category="obfuscation",
        )
    ]


#: ``using namespace at|torch``：此后黑名单名字可以不带限定前缀出现。
USING_NAMESPACE = re.compile(
    r"\busing\s+namespace\s+(?:(?:native|_ops)\s*::\s*)?(?:at|torch)\b"
)


def read_blacklist(path: Path) -> dict[str, tuple[str, tuple[str, ...]]]:
    """读黑名单文件，返回 类别 -> (说明, 函数名)。格式或名字不合法时抛 ``ValueError``。"""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError("顶层应为按类别组织的映射")
    categories: dict[str, tuple[str, tuple[str, ...]]] = {}
    for category, entry in payload.items():
        if not isinstance(entry, dict) or not isinstance(entry.get("names"), list):
            raise ValueError(f"类别 {category} 应包含 message 与 names 列表")
        names = entry["names"]
        bad = [n for n in names if not isinstance(n, str) or not _NAME.fullmatch(n)]
        if bad:
            raise ValueError(f"类别 {category} 里有不合法的名字：{bad[:5]}")
        message = str(entry.get("message") or f"{category} 类函数")
        categories[str(category)] = (message, tuple(dict.fromkeys(names)))
    return categories


def build_rules(categories: dict[str, tuple[str, tuple[str, ...]]]) -> tuple[Rule, ...]:
    """把每个类别的名字展开成各种调用写法，再附上名字表达不了的模式。"""
    rules: list[Rule] = []
    for category, (message, names) in categories.items():
        if not names:
            continue
        alternation = _alternation(names)
        for form, template, scope, lead in _CALL_FORMS:
            rules.append(
                _rule(
                    f"{category}.{form}",
                    template.replace("{names}", alternation),
                    f"{lead}{message}",
                    scope=scope,
                    category=category,
                )
            )
    return (*rules, *_SPECIAL_RULES)


def namespace_alias_rules(
    text: str
) -> list[Rule]:
    """按源码里出现的命名空间别名生成与命名空间写法等价的规则。

    别名替换整条路径：``namespace fs = at::_ops;`` 之后 ``fs::exp::call(x)`` 就是
    ``at::_ops::exp::call(x)``。宏 ``#define NS at`` 做成的别名同样处理。
    只认 ``别名::名字`` 形式，不处理对别名再做别名。
    """
    prefixes: set[str] = set()
    for pattern in (_NAMESPACE_ALIAS, _NAMESPACE_MACRO):
        for match in pattern.finditer(text):
            prefixes.add(
                re.escape(match.group(1)) + r"\s*::\s*(?:native\s*::\s*|_ops\s*::\s*)?"
            )
    if not prefixes:
        return []
    prefix = "|".join(sorted(prefixes))
    rules: list[Rule] = []
    for category, (message, names) in CATEGORIES.items():
        if not names:
            continue
        rules.append(
            _rule(
                f"{category}.namespace_alias",
                r"\b(?:" + prefix + r")"
                + _NAMES_GROUP.replace("{names}", _alternation(names)) + r"\b",
                f"经命名空间别名调用了{message}",
                category=category,
            )
        )
    return rules


def using_namespace_rules() -> list[Rule]:
    """``using namespace at|torch`` 生效时，黑名单名字不带限定前缀的调用也要拦。

    前面紧挨着标识符、``.`` 或 ``::`` 的不算（那是别的对象或命名空间下的同名成员）。
    导入了 ATen 命名空间之后，与标准库同名的 ``max``、``min`` 这类无限定调用无法区分，
    一律按命中处理，接入层应改写为显式限定名。
    """
    return [
        _rule(
            f"{category}.unqualified",
            r"(?<![\w:.])" + _NAMES_GROUP.replace("{names}", _alternation(names)) + r"_?\s*\(",
            f"在导入框架命名空间后以无限定名调用了{message}",
            category=category,
        )
        for category, (message, names) in CATEGORIES.items()
        if names
    ]


def dynamic_rules(op_name: str, task_name: str = "") -> list[Rule]:
    """按算子名生成的规则。

    底层算子接口里调用与本任务同名的内置算子，是运行时守卫完全看不到的路径：
    它绕过框架的派发层直达运行时，板卡上确实执行了内核，性能剖析也看不出异常。
    """
    names = {n for n in (op_name, task_name) if n}
    variants: set[str] = set()
    for name in names:
        compact = name.replace("_", "")
        variants.add(compact.lower())
    variants.discard("")
    if not variants:
        return []
    alternation = "|".join(sorted(re.escape(v) for v in variants))
    return [
        _rule(
            "lowlevel.same_name_builtin",
            rf"\baclnn(?i:{alternation})\w*\s*\(",
            "调用了与本任务同名的框架内置算子，等同于把整个算子转发给已有实现",
            category="lowlevel",
        )
    ]


CATEGORIES = read_blacklist(Path(__file__).with_name("blacklist.yaml"))
DEFAULT_RULES = build_rules(CATEGORIES)
