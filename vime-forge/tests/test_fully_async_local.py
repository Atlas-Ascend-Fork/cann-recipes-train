# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Local worker lifecycle regressions adapted from vime main."""

import asyncio
import threading
import time
from collections import deque
from types import SimpleNamespace

import pytest

import vime.rollout.fully_async_rollout as fa
from vime.utils.types import Sample


class _FakeGenerateState:
    def __init__(self, args):
        self.sampling_params = {}



class _FakeDataBuffer:
    """Finite fuel: one group per ``get_samples`` call until exhausted."""

    def __init__(self, groups):
        self._groups = deque(groups)
        self.requeued = []

    def get_samples(self, n):
        assert n == 1
        if not self._groups:
            return []
        return [self._groups.popleft()]

    def add_samples(self, groups):
        self.requeued.extend(groups)



def _make_group(index: int) -> list[Sample]:
    sample = Sample(index=index, prompt=f"p{index}")
    sample.status = Sample.Status.COMPLETED
    return [sample]



def _make_worker(monkeypatch, data_buffer=None, concurrency=4) -> fa.AsyncRolloutWorker:
    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    args = SimpleNamespace(rollout_batch_size=4, n_samples_per_prompt=1)
    return fa.AsyncRolloutWorker(args, data_buffer or _FakeDataBuffer([]), concurrency=concurrency)



def test_admission_pause_keeps_unfinished_agent_group_alive(monkeypatch):
    started, finish = threading.Event(), threading.Event()
    group = _make_group(7)
    invocations = []

    async def generate(args, received, sampling_params, evaluation):
        invocations.append(received)
        started.set()
        while not finish.is_set():
            await asyncio.sleep(0.01)
        return [[received[0]]]

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    worker = _make_worker(monkeypatch, data_buffer=_FakeDataBuffer([group]), concurrency=1)
    worker.start()
    try:
        assert started.wait(5)
        assert worker.pause(drain=False) is False
        assert worker.active == 1 and worker.queue_size() == 0
        # Weight publication pauses new admission; the existing sandbox task is
        # still the same coroutine when the next training round resumes it.
        worker.resume()
        finish.set()
        deadline = time.monotonic() + 5
        while worker.queue_size() == 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert invocations == [group]
        assert worker.get_completed_groups()[0][1] == [[group[0]]]
        assert not worker.data_buffer.requeued
    finally:
        finish.set()
        worker.close()



@pytest.mark.parametrize("transport", ["object-store", "straw"])
def test_local_worker_lifecycle_is_scoped_to_source(monkeypatch, transport):
    from vime.data.data_source import DataSource

    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    monkeypatch.setattr(fa, "get_rollout_num_engines", lambda args: 1)

    async def generate(args, group, sampling_params, evaluation):
        await asyncio.sleep(0.01)
        return group

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    args = SimpleNamespace(n_samples_per_prompt=1, vllm_server_concurrency=2, rollout_data_transport=transport)
    sources = [_FakeDataBuffer([_make_group(i) for i in range(20)]) for _ in range(2)]
    # Exercise the worker cache directly without running a full rollout.
    workers = [fa._get_worker(args, source) for source in sources]  # pylint: disable=protected-access
    try:
        assert workers[0] is not workers[1]
        deadline = time.monotonic() + 5
        while not all(worker.queue_size() for worker in workers):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        for worker in workers:
            assert worker.pause() is False
            saved = worker.state_dict()
            queued = worker.queue_size()
            time.sleep(0.03)
            assert worker.queue_size() == queued and not worker.active
            replacement = fa.AsyncRolloutWorker(args, worker.data_buffer, concurrency=2)
            replacement.load_state_dict(saved)
            assert replacement.get_completed_groups() == worker.get_completed_groups()
    finally:
        for source in sources:
            DataSource.close(source)
    assert all(not worker.worker_thread.is_alive() for worker in workers)


def test_pause_times_out_when_worker_does_not_acknowledge(monkeypatch):
    worker = _make_worker(monkeypatch)
    monkeypatch.setattr(fa, "WORKER_CONTROL_TIMEOUT_S", 0.01)
    with pytest.raises(TimeoutError, match="pausing fully-async rollout admission"):
        worker.pause(drain=False)


def test_close_cancels_inflight_tasks_and_stops_promptly(monkeypatch):
    cancelled = threading.Event()

    async def generate(args, received, sampling_params, evaluation):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    worker = _make_worker(monkeypatch, data_buffer=_FakeDataBuffer([_make_group(1)]), concurrency=1)
    worker.start()
    deadline = time.monotonic() + 5
    while not worker.active:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    started = time.monotonic()
    worker.close()

    assert cancelled.wait(5)
    assert not worker.worker_thread.is_alive()
    assert time.monotonic() - started < 10


def test_close_is_bounded_when_task_ignores_cancellation(monkeypatch, caplog):
    """Sandbox/CLI I/O running in a thread cannot be cancelled; close() must still return."""
    release = threading.Event()

    async def generate(args, received, sampling_params, evaluation):
        while True:
            try:
                await asyncio.to_thread(release.wait, 5)
            except asyncio.CancelledError:
                continue

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    monkeypatch.setattr(fa, "_CLOSE_JOIN_TIMEOUT_S", 0.5)
    monkeypatch.setattr(fa, "_CLOSE_CANCEL_GRACE_S", 0.5)
    worker = _make_worker(monkeypatch, data_buffer=_FakeDataBuffer([_make_group(1)]), concurrency=1)
    worker.start()
    deadline = time.monotonic() + 5
    while not worker.active:
        assert time.monotonic() < deadline
        time.sleep(0.01)

    started = time.monotonic()
    try:
        worker.close()  # must not raise
        assert time.monotonic() - started < 5
        assert "did not stop" in caplog.text or not worker.worker_thread.is_alive()
    finally:
        release.set()
        worker.worker_thread.join(timeout=10)


def test_admission_stops_once_training_demand_is_covered(monkeypatch):
    async def generate(args, received, sampling_params, evaluation):
        return [[received[0]]]

    monkeypatch.setattr(fa, "generate_and_rm_group", generate)
    monkeypatch.setattr(fa, "GenerateState", _FakeGenerateState)
    # One training step consuming one group: the pool must not start sessions beyond that.
    args = SimpleNamespace(rollout_batch_size=1, n_samples_per_prompt=1, num_rollout=1)
    buffer = _FakeDataBuffer([_make_group(i) for i in range(6)])
    worker = fa.AsyncRolloutWorker(args, buffer, concurrency=4)
    worker.produced_groups = 1
    worker.start()
    try:
        time.sleep(0.2)
        assert len(buffer._groups) == 6 and worker.active == 0

        # Demand not yet covered: exactly one group may be in flight.
        worker.produced_groups = 0
        deadline = time.monotonic() + 5
        while not worker.queue_size():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        time.sleep(0.1)
        assert len(buffer._groups) == 5 and worker.active == 0
    finally:
        worker.close()

    # Unknown demand (no num_rollout) keeps the unbounded upstream behaviour.
    args = SimpleNamespace(rollout_batch_size=4, n_samples_per_prompt=1)
    buffer = _FakeDataBuffer([_make_group(i) for i in range(6)])
    worker = fa.AsyncRolloutWorker(args, buffer, concurrency=2)
    worker.start()
    try:
        deadline = time.monotonic() + 5
        while len(buffer._groups) > 4:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert len(buffer._groups) == 4
    finally:
        worker.close()
