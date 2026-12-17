# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import threading
from concurrent.futures import FIRST_COMPLETED, Future, wait
from concurrent.futures import TimeoutError as FutureTimeout
from types import SimpleNamespace

import pytest
import ray

from vime.rollout import fully_async_distributed
from vime.rollout.filter_hub.base_types import DynamicFilterOutput
from vime.rollout.fully_async_distributed import DistributedRollout, RolloutScheduler, _GenerationActor


@pytest.fixture(autouse=True)
def short_worker_timeouts(monkeypatch):
    monkeypatch.setattr(fully_async_distributed, "WORKER_CONTROL_TIMEOUT_S", 0.1)
    monkeypatch.setattr(fully_async_distributed, "WORKER_RESULT_TIMEOUT_S", 0.1)


@pytest.fixture
def fake_ray(monkeypatch):
    killed = []

    def get(ref, *, timeout):
        try:
            return ref.result(timeout=timeout)
        except FutureTimeout as error:
            raise ray.exceptions.GetTimeoutError("worker did not reply") from error

    def wait_refs(refs, num_returns, timeout):
        done, remaining = wait(refs, timeout=timeout, return_when=FIRST_COMPLETED)
        return list(done)[:num_returns], list(remaining)

    monkeypatch.setattr(ray, "get", get)
    monkeypatch.setattr(ray, "wait", wait_refs)
    monkeypatch.setattr(ray, "kill", lambda worker, **kwargs: killed.append(worker))
    monkeypatch.setattr(ray, "cancel", lambda ref: ref.cancel())
    return killed


def result(value=None, *, error=None):
    ref = Future()
    if error is None:
        ref.set_result(value)
    else:
        ref.set_exception(error)
    return ref


def worker(**methods):
    return SimpleNamespace(**{name: SimpleNamespace(remote=callback) for name, callback in methods.items()})


def args():
    return SimpleNamespace(
        rollout_data_transport="object-store", rollout_batch_size=1,
        rollout_cleanup_timeout=0.5,
    )


@pytest.mark.parametrize("failure", ["start_timeout", "result_timeout", "crash"])
def test_worker_failure_surfaces_and_retires(fake_ray, failure):
    start = Future() if failure == "start_timeout" else result()
    reply = (
        result(error=ray.exceptions.RayActorError("worker exited"))
        if failure == "crash"
        else Future()
    )
    w = worker(start=lambda _: start, next=lambda: reply)
    scheduler = RolloutScheduler(args(), [w], [1])
    try:
        with pytest.raises(RuntimeError, match="All rollout workers are unavailable"):
            scheduler.generate(0, prefetch=0)
        assert fake_ray == [w]
    finally:
        scheduler.close()
    assert not scheduler.thread.is_alive()


def test_drain_retires_hung_worker_and_preserves_survivor(fake_ray):
    slow = worker(start=lambda _: result(), next=Future, pause=result)
    fast = worker(start=lambda _: result(), next=Future, pause=result)
    # The fast worker drains normally when admission pauses.
    in_flight = Future()
    fast.next.remote = lambda: in_flight
    fast.pause.remote = lambda: (in_flight.set_result(None), result())[1]
    scheduler = RolloutScheduler(args(), [slow, fast], [1, 1])
    scheduler.ready.append((["ready"], DynamicFilterOutput(keep=True)))
    # Consume a batch while leaving both producers active for the drain.
    from vime.rollout import fully_async_distributed as module


    with pytest.MonkeyPatch.context() as patches:
        patches.setattr(module, "finalize_rollout_groups", lambda _a, _i, groups, *_args, **_kw: groups)
        try:
            assert scheduler.generate(0, prefetch=2) == [["ready"]]
            with scheduler.condition:
                assert scheduler.condition.wait_for(lambda: len(scheduler.pending) == 2, timeout=1)
            assert scheduler.pause(drain=True) is False
            assert fake_ray == [slow]
            assert scheduler.state_dict() == {"ready": []}
        finally:
            scheduler.close()


def test_checkpoint_timeout_recovers_results_before_taking_snapshot(fake_ray, monkeypatch):
    slow = worker(state_dict=Future)
    fast = worker(state_dict=lambda: result({"cursor": 4}))
    scheduler = DistributedRollout.__new__(DistributedRollout)
    RolloutScheduler.__init__(scheduler, args(), [slow, fast], [1, 1])

    scheduler.condition = threading.Condition(threading.Lock())

    def recover(i, positions):
        assert scheduler.condition.acquire(blocking=False)
        scheduler.condition.release()
        return [([i], DynamicFilterOutput(keep=True))]

    monkeypatch.setattr(scheduler, "_recover_worker_results", recover)
    state = scheduler.state_dict()
    assert state["readers"] == [None, {"cursor": 4}]
    assert state["scheduler"]["ready"][0][0] == [0]
    assert fake_ray == [slow]


def test_restore_waits_outside_lock_and_handles_timeout(fake_ray, monkeypatch):
    slow = worker(load_state_dict=lambda _: Future())
    fast = worker(load_state_dict=lambda _: result())
    scheduler = DistributedRollout.__new__(DistributedRollout)
    RolloutScheduler.__init__(scheduler, args(), [slow, fast], [1, 1])
    get = ray.get

    scheduler.condition = threading.Condition(threading.Lock())

    def check_lock(ref, *, timeout):
        assert scheduler.condition.acquire(blocking=False)
        scheduler.condition.release()
        return get(ref, timeout=timeout)

    monkeypatch.setattr(ray, "get", check_lock)
    scheduler.load_state_dict({"scheduler": {"ready": []}, "readers": [{"cursor": 1}, {"cursor": 2}]})
    assert scheduler.capacities == [0, 1]
    assert fake_ray == [slow]


def test_close_kills_workers_even_when_collector_cannot_join(fake_ray):
    w = worker(close=lambda: result())
    scheduler = DistributedRollout.__new__(DistributedRollout)
    RolloutScheduler.__init__(scheduler, args(), [w], [1])
    scheduler.thread = SimpleNamespace(join=lambda *, timeout: None, is_alive=lambda: True)
    with pytest.raises(TimeoutError, match="stopping the rollout collector"):
        scheduler.close()
    assert fake_ray == [w]


def test_router_probe_accepts_bracketed_ipv6(monkeypatch):
    import contextlib

    calls = []

    def connect(address, *, timeout):
        calls.append((address, timeout))
        return contextlib.nullcontext()

    monkeypatch.setattr("socket.create_connection", connect)
    # Test address parsing without constructing or starting Ray workers.
    fully_async_distributed._check_router_connection("[::1]", 8000)  # pylint: disable=protected-access
    assert calls == [(("::1", 8000), 10)]


def test_worker_start_timeout_kills_partially_started_workers(monkeypatch):
    w = worker(dataset_size=lambda: Future())
    source = SimpleNamespace(
        manager_restored=True, reader_config=lambda _: SimpleNamespace(reader_id="reader"),
    )
    options = []
    killed = []
    settings = args()
    settings.rollout_all_samples_process_path = None
    settings.vllm_server_concurrency = settings.n_samples_per_prompt = 1

    def remote(_cls):
        def with_options(**kwargs):
            options.append(kwargs)
            return SimpleNamespace(remote=lambda *_: w)

        return SimpleNamespace(options=with_options)

    def get(_refs, *, timeout):
        assert timeout == 0.1
        raise ray.exceptions.GetTimeoutError("no free CPU on selected node")

    monkeypatch.setattr(ray, "nodes", lambda: [
        {"Alive": True, "Resources": {"CPU": 1}, "NodeID": "01" * 28, "NodeManagerAddress": "127.0.0.1"},
    ])
    monkeypatch.setattr(ray, "remote", remote)
    monkeypatch.setattr(ray, "get", get)
    monkeypatch.setattr(ray, "kill", lambda actor, **kwargs: killed.append(actor))
    monkeypatch.setattr("vime.rollout.fully_async_distributed.get_rollout_num_engines", lambda _: 1)
    monkeypatch.setattr("vime.rollout.fully_async_distributed.add_default_ray_env_vars", dict)
    with pytest.raises(TimeoutError, match="available Ray CPUs"):
        DistributedRollout(settings, source)
    assert killed == [w]
    assert options[0]["num_cpus"] == 1
    assert "num_gpus" not in options[0]



def test_health_monitor_grace_is_not_reset_after_resume(monkeypatch):
    from vime.utils.health_monitor import RolloutHealthMonitor

    settings = SimpleNamespace(
        rollout_health_check_first_wait=600.0, rollout_health_check_interval=30.0,
        rollout_health_check_timeout=30.0,
    )
    monitor = RolloutHealthMonitor(None, settings)
    waits, probes = [], []

    def wait_without_sleep(timeout):
        waits.append(timeout)
        if len(waits) == 2:
            monitor.pause()
            monitor.resume()
        return len(waits) == 3

    # Drive the monitor synchronously with a controlled clock.
    stop_event = monitor._stop_event  # pylint: disable=protected-access
    monkeypatch.setattr(stop_event, "wait", wait_without_sleep)
    monkeypatch.setattr(monitor, "_run_health_checks", lambda: probes.append(True))
    monitor.resume()
    monitor._health_monitor_loop()  # pylint: disable=protected-access
    assert waits == [600.0, 30.0, 30.0]
    assert len(probes) == 2



def test_result_timeout_makes_the_manager_unfit_for_reuse():
    scheduler = RolloutScheduler(args(), [], [])
    scheduler.result_timeout = scheduler.control_timeout = 0.01
    try:
        with pytest.raises(TimeoutError, match="No distributed rollout result"):
            scheduler.generate(0, prefetch=0)
        with pytest.raises(TimeoutError, match="No distributed rollout result"):
            scheduler.pause(drain=False)
    finally:
        scheduler.close()


def test_close_logs_worker_timeout_and_terminates_workers(fake_ray, caplog):
    w = worker(close=Future)
    settings = args()
    settings.rollout_cleanup_timeout = 0.01
    scheduler = DistributedRollout.__new__(DistributedRollout)
    RolloutScheduler.__init__(scheduler, settings, [w], [1])

    scheduler.close()

    assert fake_ray == [w]
    assert "timed out during shutdown" in caplog.text


def test_health_monitor_repeats_interrupted_first_grace(monkeypatch):
    from vime.utils.health_monitor import RolloutHealthMonitor

    settings = SimpleNamespace(
        rollout_health_check_first_wait=600.0, rollout_health_check_interval=30.0,
        rollout_health_check_timeout=30.0,
    )
    monitor = RolloutHealthMonitor(None, settings)
    waits, probes = [], []

    def wait_without_sleep(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            monitor.pause()
        elif len(waits) == 2:
            monitor.resume()
        return timeout == 30

    # Drive the monitor synchronously with a controlled clock.
    stop_event = monitor._stop_event  # pylint: disable=protected-access
    monkeypatch.setattr(stop_event, "wait", wait_without_sleep)
    monkeypatch.setattr(monitor, "_run_health_checks", lambda: probes.append(True))
    monitor.resume()
    monitor._health_monitor_loop()  # pylint: disable=protected-access

    assert waits == [600.0, 0.5, 600.0, 30.0]
    assert len(probes) == 1


def test_extra_cpu_nodes_do_not_block_healthy_rollout_workers(fake_ray, monkeypatch):
    class DataSource:
        manager_restored = True
        controller = None
        dataset_size = 10

        def __len__(self):
            return self.dataset_size

        @staticmethod
        def reader_config(reader_id):
            return SimpleNamespace(reader_id=reader_id)

    settings = args()
    settings.rollout_all_samples_process_path = None
    settings.vllm_server_concurrency = 16
    settings.n_samples_per_prompt = 8
    settings.vllm_router_ip, settings.vllm_router_port = "router", 8000
    ids = [f"{i:02x}" * 28 for i in range(1, 4)]
    nodes = [
        {"Alive": True, "Resources": {"CPU": 1}, "NodeID": node_id, "NodeManagerAddress": f"127.0.0.{i + 1}"}
        for i, node_id in enumerate(ids)
    ]
    launched = []

    def remote(target):
        def options(**kwargs):
            node_id = kwargs["scheduling_strategy"].node_id
            assert kwargs["num_cpus"] == 1
            assert "num_gpus" not in kwargs
            if target is _GenerationActor:
                def start(reader, concurrency):
                    launched.append((node_id, reader.reader_id, concurrency))
                    return worker(dataset_size=lambda: result(10))
                return SimpleNamespace(remote=start)
            probe = result(error=ray.exceptions.RayError("unreachable")) if node_id == ids[0] else result()
            return SimpleNamespace(remote=lambda *_: probe)
        return SimpleNamespace(options=options)

    get = ray.get
    monkeypatch.setattr(ray, "nodes", lambda: nodes)
    monkeypatch.setattr(ray, "remote", remote)
    monkeypatch.setattr(ray, "get", lambda refs, *, timeout: (
        [get(ref, timeout=timeout) for ref in refs] if isinstance(refs, list) else get(refs, timeout=timeout)
    ))
    monkeypatch.setattr(fully_async_distributed, "get_rollout_num_engines", lambda _: 1)
    monkeypatch.setattr(fully_async_distributed, "add_default_ray_env_vars", dict)

    scheduler = DistributedRollout(settings, DataSource())

    assert launched == [(ids[1], "fully_async_0", 8), (ids[2], "fully_async_1", 8)]
    assert scheduler.capacities == [1, 1]
