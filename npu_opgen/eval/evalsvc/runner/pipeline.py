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
"""Run one AscendC submission through the pinned official single-device harness."""

import json
import logging
import math
import os
import shutil
import stat
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from urllib.parse import quote

from ..antihack.static_scan import scan_source
from ..config import BENCH_COMMIT, Settings
from ..proc import Processes, WorkerError
from ..schema import Outcome
from ..submission.assembler import TEMPLATE, assemble
from ..submission.catalog import Task, load_tasks
from ..submission.parser import ParsedSubmission, parse_submission
from .build_env import probe as probe_soc
from .report_parse import apply_runtime, parse_report

_PYTHON = sys.executable
_WORKER = [_PYTHON, str(Path(__file__).with_name("worker.py").resolve())]
_MAX_REPORT_BYTES = 32 * 1024 * 1024
_ACLNN_MARKER = "[evalsvc:aclnn] "
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    source: ParsedSubmission
    task: Task


@dataclass(frozen=True)
class Job:
    job_id: str
    root: Path
    stop: Event

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def install(self) -> Path:
        return self.root / "install"

    @property
    def reports(self) -> Path:
        return self.root / "reports"


class Harness:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.tasks = {}
        self.tasks_version = ""
        self.executor = Processes(settings.data)
        self._soc: str | None = None
        self._soc_lock = Lock()

    def start(self) -> None:
        self.executor.recover()
        bench = self.settings.bench
        _check_checkout(bench)
        with (bench / "tasks/metadata/VERSION").open(encoding="utf-8") as version:
            self.tasks_version = version.readline().strip()
        with TemporaryDirectory(prefix="evalsvc-probe-", dir=self.settings.data) as directory:
            root = Path(directory)
            log = root / "probe.log"
            code = self.executor.run(
                [*_WORKER, "probe", str(bench)], cwd=root, env=self._environment(root),
                log=log, stop=Event(), timeout=90,
            )
            if code:
                raise WorkerError(f"deployment cannot load the official toolchain: {_last_line(log)}")
        self.tasks = load_tasks(bench / "tasks")

    def precheck(self, source: str, filename: str) -> Candidate | Outcome:
        try:
            parsed = parse_submission(source)
        except ValueError as exc:
            op = Path(filename).stem or "unknown"
            return Outcome(op, "parse_fail", str(exc), first_error=str(exc))
        task = self.tasks.get(parsed.op_name)
        if task is None or not task.single_card:
            return Outcome(parsed.op_name, "unsupported_task", "任务不存在或需要多卡")
        scan = scan_source(parsed.parts, parsed.op_name, task.name)
        if scan.blocked:
            return Outcome(
                parsed.op_name, "anti_hack_fail", f"源码规则扫描命中 {len(scan.violations)} 条代算违规",
                violations=scan.violations, first_error=scan.violations[0].evidence, level=task.level,
            )
        return Candidate(parsed, task)

    def compile(self, job: Job, candidate: Candidate) -> Outcome | None:
        assemble(self.settings.bench / TEMPLATE, job.workspace, candidate.source)
        soc = self._soc_version()
        cutoff = time.monotonic() + self.settings.compile_timeout
        log = job.root / "logs" / "compile.log"
        try:
            build = ["bash", "build.sh"]
            # 探测失败时不传 --soc：不传空值、不猜默认架构，交由官方 build.sh 自行兜底；
            # 构建环境保持隐藏设备（ASCEND_RT_VISIBLE_DEVICES=-1），失败时由官方提示 --soc=。
            if soc:
                build.append(f"--soc={soc}")
            if self._worker(job, build, log, cutoff, cwd=job.workspace):
                return _stage_failure(candidate, "构建命令失败", log)
            return self._install(job, candidate, log, cutoff)
        except TimeoutError:
            return _stage_failure(candidate, "构建或安装超时", log)

    def evaluate(self, job: Job, candidate: Candidate, card: int) -> Outcome:
        job.reports.mkdir(mode=0o700)
        total = self.settings.evaluate_timeout
        operator_timeout = total - min(30, total // 10)
        log = job.root / "logs" / "evaluate.log"
        try:
            command = evaluation_command(job, candidate, self.settings.bench, operator_timeout)
            code = self._worker(job, command, log, time.monotonic() + total, card=card)
        except TimeoutError:
            return Outcome(
                candidate.source.op_name, "timeout_fail", f"正式评测超时（{total} 秒）",
                True, score=None, level=candidate.task.level,
            )
        task_path = candidate.task.directory.relative_to(self.settings.bench / "tasks").as_posix()
        return read_result(job, candidate, task_path, self.tasks_version, log, code)

    def _soc_version(self) -> str:
        if self.settings.soc:
            return self.settings.soc
        with self._soc_lock:
            if self._soc is None:
                self._soc = self._detect_soc()
            return self._soc

    def _detect_soc(self) -> str:
        if not self.settings.devices:
            LOG.warning(
                "卡池为空，无法自动探测 SoC 型号，构建将交由官方 build.sh 兜底；"
                "如仍无法识别，请手动设置 EVALSVC_SOC_VERSION 为 ascend910b、ascend910_93 或 ascend950"
            )
            return ""
        visible = self.settings.devices[0]
        with TemporaryDirectory(prefix="evalsvc-soc-", dir=self.settings.data) as directory:
            root = Path(directory)
            soc = probe_soc(self._environment(root, card=visible), root, python_bin=_PYTHON)
        if soc:
            LOG.info("自动探测到 SoC 型号：%s（使用配置卡池设备 %s）", soc, visible)
            return soc
        LOG.warning(
            "无法自动探测 SoC 型号，构建不传 --soc 并交由官方 build.sh 兜底；"
            "如仍无法识别，请手动设置 EVALSVC_SOC_VERSION 为 ascend910b、ascend910_93 或 ascend950"
        )
        return ""

    def _environment(self, root: Path, card: int | None = None) -> dict[str, str]:
        scratch = root / "tmp"
        scratch.mkdir(mode=0o700, exist_ok=True)
        install = root / "install"
        paths = [self.settings.bench / "src", install]
        if self.settings.utils is not None:
            paths.append(self.settings.utils)
        paths.extend(Path(p) for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if Path(p).is_absolute())
        visible = str(card) if card is not None else "-1"
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env.update(
            HOME=str(scratch), TMPDIR=str(scratch), XDG_CACHE_HOME=str(scratch / "cache"),
            PATH=os.pathsep.join((str(Path(_PYTHON).parent), os.environ.get("PATH", os.defpath))),
            PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE="1",
            PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", PIP_CONFIG_FILE=os.devnull,
            ASCEND_RT_VISIBLE_DEVICES=visible, BENCH_DEVICE_VISIBILITY=visible,
            CANN_BENCH_INSTALL_PREFIX=str(install),
        )
        return env

    def _install(self, job: Job, candidate: Candidate, log: Path, cutoff: float) -> Outcome | None:
        wheel = _wheel(job.workspace)
        if wheel is None:
            return _stage_failure(candidate, "构建未产生唯一 wheel", log)
        job.install.mkdir(mode=0o700)
        install = [_PYTHON, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
                   "--no-deps", "--no-index", "--target", str(job.install), str(wheel)]
        if self._worker(job, install, log, cutoff):
            return _stage_failure(candidate, "任务私有安装失败", log)
        if self._worker(job, [*_WORKER, "verify"], log, cutoff):
            return _stage_failure(candidate, "算子扩展导入自检失败", log)
        return None

    def _worker(
        self, job: Job, command: list[str], log: Path, cutoff: float, *,
        cwd: Path | None = None, card: int | None = None,
    ) -> int:
        return self.executor.run(
            command, cwd=cwd or job.root, env=self._environment(job.root, card),
            log=log, stop=job.stop, timeout=cutoff - time.monotonic(),
        )


def _check_checkout(bench: Path) -> None:
    git = shutil.which("git")
    if not git or not (bench / ".git").exists():
        raise ValueError("cann-bench must be an actual Git checkout")
    command = [git, "--no-optional-locks", "-C", str(bench)]
    commit = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True, timeout=10).strip()
    dirty = subprocess.check_output(
        [*command, "status", "--porcelain", "--untracked-files=all", "--ignored=matching"],
        timeout=30,
    )
    if commit != BENCH_COMMIT or dirty:
        raise ValueError(f"cann-bench must be a clean checkout of {BENCH_COMMIT}")
    if not (bench / TEMPLATE / "build.sh").is_file():
        raise ValueError("cann-bench direct launch template is missing")


def _wheel(workspace: Path) -> Path | None:
    dist = workspace / "dist"
    if dist.is_symlink():
        return None
    candidates = [file for file in dist.glob("cann_bench-*.whl") if not file.is_symlink() and file.is_file()]
    return candidates[0] if len(candidates) == 1 else None


def _last_line(log: Path) -> str:
    lines = reversed(log.read_text(encoding="utf-8", errors="replace").splitlines())
    for line in lines:
        stripped = line.strip()
        if stripped:
            return stripped[:500]
    return ""


def _stage_failure(candidate: Candidate, message: str, log: Path) -> Outcome:
    return Outcome(candidate.source.op_name, "compile_fail", message, False,
                   first_error=_last_line(log) if log.is_file() else None,
                   level=candidate.task.level)


def evaluation_command(job: Job, candidate: Candidate, bench: Path, operator_timeout: int) -> list[str]:
    task = candidate.task.directory
    if not task.is_relative_to(bench / "tasks"):
        raise ValueError("task is outside the benchmark")
    return [
        *_WORKER, "eval", str(job.reports), candidate.task.name, "eval",
        "--bench-name", "cann", "--source-dir", str(job.workspace),
        "--task-dir", str(task), "--device", "npu", "--device-id", "0",
        "--reports-dir", str(job.reports), "--eval-code", job.job_id, "--skip-install",
        "--operator", candidate.task.name, "--warmup", "5", "--repeat", "20",
        "--processes-per-card", "1", "--no-perf-restore-inputs", "--perf-batch-cases",
        "--torch-op-guard-mode", "block",
        "--timeout-per-operator", str(operator_timeout),
    ]


def _plain_stat(path: Path) -> os.stat_result | None:
    try:
        info = path.lstat()
    except (OSError, ValueError):
        return None
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return None
    return info


def _directory(path: Path) -> bool:
    info = _plain_stat(path)
    return info is not None and stat.S_ISDIR(info.st_mode)


def _regular_file(path: Path) -> os.stat_result | None:
    info = _plain_stat(path)
    if info is not None and stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        return info
    return None


def _valid_component(part: str) -> bool:
    return part not in {"", ".", ".."} and not any(char in part for char in "\\:\0\r\n")


def artifact_file(root: Path, rel_path: str) -> Path | None:
    """Resolve a controller-relative path without crossing links or special files."""
    parts = rel_path.split("/")
    if len(parts) < 2 or not all(map(_valid_component, parts)):
        return None
    directory = root
    for part in parts[:-1]:
        directory /= part
        if not _directory(directory):
            return None
    path = directory / parts[-1]
    return path if _regular_file(path) is not None and os.access(path, os.R_OK) else None


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("报告包含重复字段")
        result[key] = value
    return result


def _finite_float(value: str) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _load_report(job: Job, rel_path: str) -> dict:
    path = artifact_file(job.root, rel_path)
    if path is None:
        raise ValueError("缺少本次评测的约定报告，或报告不是可读的普通文件")
    if any(entry != path and entry.suffix.lower() == ".json" for entry in job.reports.iterdir()):
        raise ValueError("评测阶段存在冲突的报告文件")
    with path.open("rb") as source:
        content = source.read(_MAX_REPORT_BYTES + 1)
    if len(content) > _MAX_REPORT_BYTES:
        raise ValueError("报告超过大小限额")
    return json.loads(content, object_pairs_hook=_unique_keys,
                      parse_float=_finite_float, parse_constant=lambda _: None)


def _matches_job(report, job: Job, candidate: Candidate, task_path: str, tasks_version: str) -> bool:
    if not isinstance(report, dict) or report.get("eval_code") != job.job_id:
        return False
    if (report.get("result_stage", "evaluate") != "evaluate" or report.get("tasks_version") != tasks_version
            or report.get("total_operators") != 1):
        return False
    operators = report.get("operators")
    if not isinstance(operators, list) or len(operators) != 1 or not isinstance(operators[0], dict):
        return False
    record = operators[0]
    return record.get("operator") == candidate.task.name and record.get("rel_path") == task_path


def _aclnn_failure(outcome: Outcome, output: str, task_name: str) -> None:
    for line in output.splitlines():
        if not line.startswith(_ACLNN_MARKER):
            continue
        try:
            evidence = json.loads(line[len(_ACLNN_MARKER):])
            summary, detail = evidence["summary"], evidence["first_error"]
            if evidence["task"] != task_name:
                continue
        except (ValueError, TypeError, KeyError):
            continue
        if isinstance(summary, str) and isinstance(detail, str) and detail:
            outcome.verdict = "eval_aborted"
            outcome.score = 0.0
            outcome.performance_score = None
            outcome.summary = summary[:2000]
            outcome.first_error = detail[:500]
            return


def _profiler_files(job: Job, task_path: str):
    root = job.reports / "prof_data"
    for part in task_path.split("/"):
        if not _directory(root):
            return
        root /= part
    if not _directory(root):
        return
    for directory, children, filenames in os.walk(root):
        folder = Path(directory)
        children[:] = sorted(name for name in children if _valid_component(name) and _directory(folder / name))
        for filename in sorted(filenames):
            if not _valid_component(filename):
                continue
            path = folder / filename
            relative = path.relative_to(job.root).as_posix()
            info = _regular_file(path)
            if info is not None and os.access(path, os.R_OK):
                yield relative, info.st_size


def _collect_artifacts(outcome: Outcome, job: Job, task_path: str, rel_path: str) -> None:
    outcome.artifact_paths.append(rel_path)
    for profiler_path in (task_path, f"_batched/{task_path}"):
        for relative, size in _profiler_files(job, profiler_path):
            outcome.artifact_paths.append(relative)
            if relative.endswith("/kernel_details.csv"):
                outcome.kernel_details.append(dict(
                    path=relative, url=f"/download/{job.job_id}/{quote(relative)}", size_bytes=size,
                ))


def read_result(
    job: Job, candidate: Candidate, task_path: str, tasks_version: str, log: Path, exit_code: int,
) -> Outcome:
    op, level = candidate.source.op_name, candidate.task.level
    output = log.read_text(encoding="utf-8", errors="replace")
    rel_path = f"reports/{job.job_id}.json"
    try:
        report = _load_report(job, rel_path)
        if not _matches_job(report, job, candidate, task_path, tasks_version):
            raise ValueError("报告任务标识、算子、题集、路径或阶段不符")
        outcome = parse_report(report, op=op, task_name=candidate.task.name, output=output, level=level)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
        outcome = Outcome(op, "eval_aborted", "缺少有效正式报告", True, first_error=str(exc)[:500], level=level)
        apply_runtime(outcome, output)
    else:
        if exit_code and outcome.verdict == "passed":
            reason = f"报告声称通过，但评测命令异常退出 ({exit_code})"
            outcome = Outcome(op, "eval_aborted", reason, True, first_error=reason, level=level)
    if outcome.raw is not None:
        _collect_artifacts(outcome, job, task_path, rel_path)
    # Apply ACLNN last, keeping earlier runtime violations as evidence.
    _aclnn_failure(outcome, output, candidate.task.name)
    return outcome
