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
"""Copy the trusted build template into a job-specific directory."""

import shutil
from pathlib import Path

from .parser import ParsedSubmission

TEMPLATE = Path("examples/direct_launch_example")
_LAYOUT = {
    "kernel_src": "op_kernel/{op}_kernel.cpp",
    "launch_h_src": "op_kernel/{op}_launch.h",
    "plugin_src": "op_plugin/{op}_plugin.cpp",
    "cmake_src": "CMakeLists.txt",
}
_IGNORE = shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__", ".git")


def assemble(template: Path, workspace: Path, submission: ParsedSubmission) -> None:
    shutil.copytree(template, workspace, ignore=_IGNORE)
    # A protected benchmark checkout can still serve as a writable job template.
    workspace.chmod(0o700)
    for path in workspace.rglob("*"):
        path.chmod(path.stat().st_mode | 0o200)
    ops = workspace / "csrc" / "ops"
    op = submission.op_name
    # Keep the template's two reference implementations unless replaced by the submission.
    for child in ops.iterdir():
        if child.is_dir() and (child.name == op or child.name not in {"add", "sqrt"}):
            shutil.rmtree(child)
    for part, layout in _LAYOUT.items():
        path = ops / op / layout.format(op=op)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(submission.parts[part], encoding="utf-8")
    with (workspace / "cann_bench" / "__init__.py").open("a", encoding="utf-8") as package:
        package.write(
            f'\nif hasattr(torch.ops.cann_bench, "{op}"):\n'
            f'    globals()["{op}"] = lambda *args, **kwargs: torch.ops.cann_bench.{op}(*args, **kwargs)\n'
        )
