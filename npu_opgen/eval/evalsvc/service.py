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
"""Build jobs independently and hand off ready candidates in FIFO order."""

import logging
import re
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from queue import Queue
from threading import Event, Lock, Thread
from uuid import uuid4

from filelock import FileLock

from .config import Settings
from .proc import ScopeError
from .runner.pipeline import Candidate, Harness, Job
from .schema import Outcome
from .store.db import Store

LOG = logging.getLogger(__name__)
_JOB_ID = re.compile(r"job_[0-9a-f]{16,32}")


@dataclass
class Active:
    job: Job
    filename: str
    phase: str = "queued"
    op: str = "unknown"
    done: Event = field(default_factory=Event)
    cleanup_failed: bool = False


class Service:
    def __init__(self, settings: Settings, harness: Harness | None = None):
        self.settings = settings
        self.harness = harness or Harness(settings)
        self.store = Store(settings.data / "history.sqlite3")
        self.instance = FileLock(str(settings.data / "instance.lock"))
        self.lock = Lock()
        self.active: dict[str, Active] = {}
        self.compile_queue: Queue = Queue()
        self.ready: Queue = Queue()
        self.compilers: list[Thread] = []
        self.runners: list[Thread] = []
        self.cards = set(settings.devices)
        self.build_slots = settings.compile_workers
        self.closing = False

    @staticmethod
    def _thread(target, name: str, *args) -> Thread:
        thread = Thread(target=target, args=args, name=name)
        thread.start()
        return thread

    @staticmethod
    def _interruption(op: str) -> Outcome:
        return Outcome(op, "eval_aborted", "任务已中断")

    @staticmethod
    def _service_interruption(op: str, summary: str, detail: str) -> Outcome:
        return Outcome(op, "env_fail", summary, score=None, first_error=detail[:500])

    @staticmethod
    def _error(active: Active, exc: Exception) -> Outcome:
        if isinstance(exc, InterruptedError):
            return Service._interruption(active.op)
        LOG.exception("job %s failed in %s", active.job.job_id, active.phase)
        active.cleanup_failed = isinstance(exc, ScopeError)
        return Outcome(active.op, "env_fail", "评测环境异常", score=None, first_error=str(exc)[:500])

    def job(self, job_id: str) -> Job:
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError("invalid job ID")
        return Job(job_id, self.settings.data / "jobs" / job_id, Event())

    def start(self) -> None:
        self.settings.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.instance.acquire(timeout=0)
        try:
            self.harness.start()
            self.store.start()
            for row in self.store.recoverable():
                job = self.job(row["job_id"])
                if not row["terminal"]:
                    self._finish_recovered(job, row)
        except BaseException:
            self.instance.release()
            raise
        self.compilers = [
            self._thread(self._compile, f"compile-{i}") for i in range(self.settings.compile_workers)
        ]
        self.runners = [
            self._thread(self._evaluate, f"card-{device}", device) for device in self.settings.devices
        ]

    def close(self) -> None:
        with self.lock:
            self.closing = True
            for active in list(self.active.values()):
                self._stop(active)
        for _ in self.compilers:
            self.compile_queue.put(None)
        for thread in self.compilers:
            thread.join()
        for _ in self.runners:
            self.ready.put(None)
        for thread in self.runners:
            thread.join()
        self.instance.release()

    def submit(self, filename: str, alias: str, source: str) -> str:
        with self.lock:
            if self.closing or not self.cards or not self.build_slots:
                raise RuntimeError("service has no available evaluation workers")
            job = self.job(f"job_{uuid4().hex}")
            job.root.mkdir(mode=0o700, parents=True)
            (job.root / "logs").mkdir()
            (job.root / "submission.txt").write_text(source, encoding="utf-8")
            active = Active(job, filename, op=PurePosixPath(filename).stem or "unknown")
            self.store.insert(job.job_id, filename, alias, active.op)
            self.active[job.job_id] = active
            self.compile_queue.put(active)
        return job.job_id

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            active = self.active.get(job_id)
            if active is None:
                row = self.store.get(job_id)
                if row and row["status"] == "cleanup_failed":
                    raise ScopeError("job process cleanup was unconfirmed")
                return row is not None
            self._stop(active)
        if not active.done.wait(35) or active.cleanup_failed:
            raise ScopeError("job process cleanup was unconfirmed")
        return True

    def _finish_recovered(self, job: Job, row: dict) -> None:
        op = row["op"]
        if op == "unknown":
            op = PurePosixPath(row["filename"]).stem or op
        phase = row.get("phase") or "unknown"
        outcome = self._service_interruption(
            op, "服务重启恢复遗留任务已中断",
            f"任务在 {phase} 阶段因服务重启未完成，已标记为环境故障",
        )
        self.store.finish(job.job_id, "interrupted", outcome)

    def _stop(self, active: Active) -> None:
        active.job.stop.set()
        if active.phase in {"queued", "waiting_device"}:
            self._finish(active, self._interruption(active.op))

    def _finish(self, active: Active, outcome: Outcome) -> None:
        # Caller holds self.lock. Do not acknowledge cancellation until process cleanup completes.
        status = "done"
        if active.cleanup_failed:
            status = "cleanup_failed"
        elif active.job.stop.is_set():
            if self.closing:
                status = "interrupted"
                outcome = self._service_interruption(
                    active.op, "服务停机中断",
                    f"任务在 {active.phase} 阶段因服务停机未完成，已标记为环境故障",
                )
            else:
                status = "cancelled"
                outcome = self._interruption(active.op)
        self.store.finish(active.job.job_id, status, outcome)
        self.active.pop(active.job.job_id)
        active.done.set()

    def _phase(self, active: Active, phase: str, card: int | None = None) -> None:
        self.store.phase(active.job.job_id, phase, active.op, card)
        active.phase = phase

    def _build(self, active: Active) -> Candidate | Outcome:
        submitted = (active.job.root / "submission.txt").read_text(encoding="utf-8")
        result = self.harness.precheck(submitted, active.filename)
        if isinstance(result, Outcome):
            return result
        with self.lock:
            active.op = result.source.op_name
            self._phase(active, "compiling")
        if active.job.stop.is_set():
            return self._interruption(active.op)
        return self.harness.compile(active.job, result) or result

    def _compile(self) -> None:
        while (active := self.compile_queue.get()) is not None:
            with self.lock:
                if active.done.is_set():
                    continue
                self._phase(active, "precheck")
            try:
                result = self._build(active)
            except Exception as exc:
                result = self._error(active, exc)
            with self.lock:
                if active.cleanup_failed:
                    self._finish(active, result)
                    self._disable_compiler()
                    break
                if isinstance(result, Outcome):
                    self._finish(active, result)
                elif active.job.stop.is_set():
                    self._finish(active, self._interruption(active.op))
                elif not self.cards:
                    self._finish(active, Outcome(active.op, "env_fail", "没有可用板卡"))
                else:
                    self._phase(active, "waiting_device")
                    self.ready.put((active, result))

    def _evaluate(self, card: int) -> None:
        while (ready := self.ready.get()) is not None:
            active, candidate = ready
            with self.lock:
                if active.done.is_set():
                    continue
                self._phase(active, "evaluating", card)
            try:
                outcome = self.harness.evaluate(active.job, candidate, card)
            except Exception as exc:
                outcome = self._error(active, exc)
            with self.lock:
                self._finish(active, outcome)
                if active.cleanup_failed:
                    self._disable(card)
                    break

    def _disable(self, card: int) -> None:
        self.cards.remove(card)
        if not self.cards:
            for active in list(self.active.values()):
                if active.phase == "waiting_device":
                    self._finish(active, Outcome(active.op, "env_fail", "没有可用板卡"))

    def _disable_compiler(self) -> None:
        self.build_slots -= 1
        if not self.build_slots:
            for active in list(self.active.values()):
                if active.phase == "queued":
                    self._finish(active, Outcome(active.op, "env_fail", "没有可用构建进程"))
