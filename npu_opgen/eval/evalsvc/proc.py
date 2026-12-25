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
"""Run ordinary job subprocesses and reap their descendants on Linux."""

import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from threading import Event
from uuid import uuid4

POLL = 0.1
CLEANUP_TIMEOUT = 10
PROC = Path("/proc")


class ScopeError(RuntimeError):
    """The service could not confirm that a worker and its descendants exited."""


class WorkerError(RuntimeError):
    """The deployment environment failed independently of the submission."""


def _start_time(pid: int) -> str:
    return (PROC / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]


def _wait(process: subprocess.Popen, stop: Event, deadline: float) -> int:
    while not stop.is_set():
        code = process.poll()
        if code is not None:
            return code
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("worker exceeded its deadline")
        stop.wait(min(POLL, remaining))
    raise InterruptedError("job was cancelled")


def _signal_worker(record: Path, pid: int, started: str) -> None:
    try:
        fd = os.pidfd_open(pid)
        try:
            args = (PROC / str(pid) / "cmdline").read_bytes().split(b"\0")
            if _start_time(pid) == started and os.fsencode(record) in args:
                signal.pidfd_send_signal(fd, signal.SIGTERM)
        finally:
            os.close(fd)
    except (ProcessLookupError, FileNotFoundError):
        pass


class Processes:
    def __init__(self, data: Path):
        self.data = data
        self.records = data / "processes"
        self.boot = ""
        self.namespace = ""

    def recover(self) -> None:
        if sys.platform != "linux":
            raise ValueError("cann-bench execution requires Linux")
        if self.data.stat().st_mode & 0o077:
            raise ValueError("EVALSVC_DATA_DIR must be private to the service (0700)")
        os.close(os.pidfd_open(os.getpid()))
        self.boot = (PROC / "sys/kernel/random/boot_id").read_text().strip()
        self.namespace = (PROC / "self/ns/pid").readlink().name
        self.records.mkdir(mode=0o700, exist_ok=True)
        for record in self.records.glob("*.json"):
            self._stop(record)
        # An unfinished record write cannot have released its child.
        for pending in self.records.glob("*.pending"):
            pending.unlink()

    def run(
        self, command: list[str], *, cwd: Path, env: dict[str, str], log: Path, stop: Event, timeout: float,
    ) -> int:
        if stop.is_set():
            raise InterruptedError("job was cancelled before worker start")
        if timeout <= 0:
            raise TimeoutError("worker exceeded its deadline before start")
        deadline = time.monotonic() + timeout
        record = self.records / f"{uuid4().hex}.json"
        pending = record.with_suffix(".pending")
        gate, child = socket.socketpair()
        with gate, child, log.open("ab") as output:
            process = subprocess.Popen(
                [sys.executable, "-I", __file__, str(child.fileno()), str(record), *command],
                cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                pass_fds=(child.fileno(),), start_new_session=True,
            )
            child.close()
            try:
                gate.settimeout(min(CLEANUP_TIMEOUT, timeout))
                if gate.recv(1) != b"R":
                    raise WorkerError("worker could not start its process supervisor")
                if stop.is_set():
                    raise InterruptedError("job was cancelled before worker start")
                with pending.open("w", encoding="utf-8") as stream:
                    json.dump((self.boot, self.namespace, process.pid, _start_time(process.pid)), stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(record)
                gate.sendall(b"G")
                return _wait(process, stop, deadline)
            finally:
                self._cleanup_worker(process, record, pending, gate)

    def _cleanup_worker(
        self, process: subprocess.Popen, record: Path, pending: Path, gate: socket.socket,
    ) -> None:
        gate.close()
        pending.unlink(missing_ok=True)
        try:
            self._stop(record)
        finally:
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired as exc:
                raise ScopeError(f"worker exit unconfirmed: {process.pid}") from exc

    def _stop(self, record: Path) -> None:
        try:
            try:
                boot, namespace, pid, started = json.loads(record.read_text())
            except FileNotFoundError:
                return
            if boot != self.boot:
                record.unlink(missing_ok=True)
                return
            if namespace != self.namespace:
                raise ValueError("worker belongs to a different PID namespace")
            _signal_worker(record, pid, started)
            deadline = time.monotonic() + CLEANUP_TIMEOUT + 2
            while record.exists() and time.monotonic() < deadline:
                time.sleep(POLL)
            if record.exists():
                raise ValueError("worker did not confirm descendant cleanup")
        except (OSError, ValueError, TypeError) as exc:
            raise ScopeError(f"worker cleanup unconfirmed: {record.name}: {exc}") from exc


def _reap_children() -> None:
    deadline = time.monotonic() + CLEANUP_TIMEOUT
    while True:
        try:
            if os.waitpid(-1, os.WNOHANG)[0]:
                continue
        except ChildProcessError:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("worker still has descendants after SIGKILL")
        for child in (PROC / "thread-self/children").read_text().split():
            try:
                os.kill(int(child), signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(POLL)


def _supervise(fd: int, record: Path, command: list[str]) -> int:
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    # Adopt orphaned descendants so even children that change session can be reaped.
    libc = ctypes.CDLL(None, use_errno=True)
    pr_set_child_subreaper = 36
    if libc.prctl(pr_set_child_subreaper, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER")
    with socket.socket(fileno=fd) as gate:
        gate.sendall(b"R")
        if gate.recv(1) != b"G":
            record.unlink(missing_ok=True)
            return 0
    try:
        if stop.is_set():
            return 0
        process = subprocess.Popen(command)
        try:
            code = _wait(process, stop, float("inf"))
            return code if code >= 0 else 128 - code
        except InterruptedError:
            return 1
    finally:
        _reap_children()
        record.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(_supervise(int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]))
