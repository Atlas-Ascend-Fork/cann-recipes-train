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

import logging
import pathlib
import re
import shlex
import yaml


logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

root = pathlib.Path("/app/vime-forge/docker")
patch_root = pathlib.Path("/app/npu_patch")
lock = yaml.safe_load((root / "release-lock.yaml").read_text())
mapping = {
    "vllm.patch": "vllm",
    "vllm-ascend.patch": "vllm_ascend",
    "vllm-router.patch": "vllm_router",
    "torchtitan-npu.patch": "torchtitan_npu",
}
entries = {item["path"]: item for item in lock["patches"]["files"]}
components = lock["components"]
assignments = []
for name in (*mapping.values(), "torchtitan", "sgl_kernel_npu", "ops_transformer", "ops_nn"):
    component = components[name]
    if name in ("ops_transformer", "ops_nn"):
        repo_url = f"https://gitcode.com/cann/{name.replace('_', '-')}"
        pr = component.get("pr", "")
        match = re.fullmatch(rf"{re.escape(repo_url)}/pull/([1-9][0-9]*)", pr)
        if not match:
            raise ValueError(f"invalid GitCode PR for {name}: {pr}")
        repo = f"{repo_url}.git"
        ref = f"refs/merge-requests/{match.group(1)}/head"
        commit = ""
    else:
        repo = component["repo"]
        commit = component.get("commit", "")
        ref = component.get("ref", "")
        if name in mapping.values() and not commit:
            raise ValueError(f"missing required component commit: {name}")
        if not commit and not re.fullmatch(r"refs/tags/[A-Za-z0-9_.-]+", ref):
            raise ValueError(f"expected an explicit tag ref for {name}: {ref}")
    if not isinstance(repo, str) or not repo.startswith("https://") or any(c.isspace() for c in repo):
        raise ValueError(f"invalid repository URL for {name}: {repo}")
    if commit and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"invalid component commit for {name}: {commit}")
    for suffix, value in (("REPO", repo), ("COMMIT", commit), ("REF", commit or ref)):
        assignments.append(f"{name.upper()}_{suffix}={shlex.quote(value)}\n")

for name in mapping:
    if name not in entries:
        raise ValueError(f"missing patch entry in release lock: {name}")
    patch_path = patch_root / name
    if not patch_path.is_file():
        raise ValueError(f"missing patch file: {name}")
    logger.info("patch=%s bytes=%s", patch_path, patch_path.stat().st_size)

# Only publish shell configuration after every component and patch validates.
pathlib.Path("/app/patch-commits.env").write_text("".join(assignments))
