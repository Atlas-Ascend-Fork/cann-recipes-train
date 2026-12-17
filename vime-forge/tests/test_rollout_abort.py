# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from vime.agent.adapters.common import close_session_on_cancel
from vime.backends.vllm_utils import server_control
from vime.rollout import vllm_rollout
from vime.utils.types import Sample


def _configure_abort(monkeypatch, workers):
    state = SimpleNamespace(aborted=False, cancellable_tasks=set(), active_server_generations=1, pendings=set())
    monkeypatch.setattr(vllm_rollout, "GenerateState", lambda args: state)
    monkeypatch.setattr(vllm_rollout, "get_live_router_workers", AsyncMock(return_value=workers))
    return SimpleNamespace(
        vllm_router_ip="router",
        vllm_router_port=8000,
        rollout_external=False,
        rollout_health_check_timeout=5,
        partial_rollout=False,
    )


def test_rollout_abort_waits_for_prefill_before_pausing_decode(monkeypatch):
    args = _configure_abort(
        monkeypatch,
        [{"url": "http://decode", "worker_type": "decode"}, {"url": "http://prefill", "worker_type": "prefill"}],
    )
    calls = []
    prefill_drained = False

    async def post(url, *args, **kwargs):
        nonlocal prefill_drained
        calls.append(url)
        if url.startswith("http://prefill/pause"):
            await asyncio.sleep(0)
            prefill_drained = True
        if url.startswith("http://decode/pause"):
            assert prefill_drained

    monkeypatch.setattr(server_control, "post", post)
    assert asyncio.run(vllm_rollout.abort(args, 0)) == []
    assert calls == [
        "http://prefill/pause?mode=abort&clear_cache=false",
        "http://decode/pause?mode=abort&clear_cache=false",
        "http://prefill/resume",
        "http://decode/resume",
    ]


def test_rollout_abort_leaves_decode_running_when_prefill_pause_fails(monkeypatch):
    args = _configure_abort(
        monkeypatch,
        [{"url": "http://prefill", "worker_type": "prefill"}, {"url": "http://decode", "worker_type": "decode"}],
    )
    calls = []

    async def post(url, *args, **kwargs):
        calls.append(url)
        if url.startswith("http://prefill/pause"):
            raise TimeoutError("prefill handoff did not complete")

    monkeypatch.setattr(server_control, "post", post)
    with pytest.raises(RuntimeError, match="prefill handoff did not complete"):
        asyncio.run(vllm_rollout.abort(args, 0))
    assert calls == ["http://prefill/pause?mode=abort&clear_cache=false", "http://prefill/resume"]


def test_rollout_abort_pauses_regular_workers_together(monkeypatch):
    args = _configure_abort(
        monkeypatch,
        [{"url": "http://worker1", "worker_type": "regular"}, {"url": "http://worker2"}],
    )
    started = set()

    async def post(url, *args, **kwargs):
        if "/pause?" in url:
            started.add(url)
            await asyncio.sleep(0)
            assert len(started) == 2

    monkeypatch.setattr(server_control, "post", post)
    assert asyncio.run(vllm_rollout.abort(args, 0)) == []


def test_rollout_abort_cancels_agent_session_without_pausing_servers(monkeypatch):
    state = SimpleNamespace(aborted=False, cancellable_tasks=set(), active_server_generations=0, pendings=set())
    monkeypatch.setattr(vllm_rollout, "GenerateState", lambda args: state)
    post = AsyncMock()
    monkeypatch.setattr(server_control, "post", post)
    adapter = SimpleNamespace(shutdown_session=AsyncMock())
    sample = Sample()

    async def run():
        entered = asyncio.Event()
        sandbox_exited = asyncio.Event()

        @asynccontextmanager
        async def sandbox():
            try:
                yield
            finally:
                adapter.shutdown_session.assert_awaited_once_with("session", wait_timeout=0)
                sandbox_exited.set()

        async def generate():
            async with sandbox(), close_session_on_cancel(adapter, "session"):
                entered.set()
                await asyncio.Future()

        async def group():
            return [await vllm_rollout._run_request_abortable_generate(state, sample, generate())]

        task = asyncio.create_task(group())
        state.pendings.add(task)
        await entered.wait()
        assert await vllm_rollout.abort(SimpleNamespace(partial_rollout=False), 0) == []
        assert sandbox_exited.is_set()
        assert task.result() == [sample]
        assert sample.status == Sample.Status.ABORTED
        assert not state.cancellable_tasks

    asyncio.run(asyncio.wait_for(run(), timeout=2))
    post.assert_not_awaited()
