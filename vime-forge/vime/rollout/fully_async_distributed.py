# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Process execution and bounded prefetch owned by the fully-async rollout function."""

import asyncio
import copy
import logging
import socket
import threading
import time
from collections import Counter, deque
from dataclasses import asdict

import ray
from ray.exceptions import GetTimeoutError, RayActorError, RayError
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from straw.protocol import CommitReceipt

from vime.data.transport import (
    DiskPayloadRef,
    RolloutGroupRef,
    discard_rollout_group,
    pack_rollout_payload,
    publish_rollout_async,
    unpack_rollout_payload,
)
from vime.observability import logging_utils
from vime.observability.rollout_data_utils import validate_rollout_id_annotated
from vime.ray.utils import add_default_ray_env_vars
from vime.rollout import WORKER_CONTROL_TIMEOUT_S, WORKER_RESULT_TIMEOUT_S
from vime.rollout.base_types import finalize_rollout_groups, iter_samples, prepare_retry_group
from vime.rollout.filter_hub.base_types import DynamicFilterOutput, MetricGatherer, call_dynamic_filter
from vime.rollout.sample_hooks import rollout_context
from vime.utils.async_utils import get_async_loop
from vime.utils.http_utils import get_rollout_num_engines, init_http_client
from vime.utils.misc import load_function
from vime.utils.types import Sample


def _check_router_connection(router_ip, router_port):
    if router_ip and router_port:
        with socket.create_connection((router_ip.strip("[]"), router_port), timeout=10):
            pass


class RolloutScheduler:
    """Collect results from autonomous workers into global training batches.

    Each worker maintains its own generation concurrency. This collector bounds
    completed prefetch, so slow training applies backpressure to local pools.
    """

    def __init__(self, args, workers, capacities, *, controller=None):
        self.args = args
        self.controller = controller
        self.workers = workers
        self.capacities = capacities
        self.capacity = sum(capacities)
        self.ready = deque()
        self.collecting = set()
        self.pending = {}
        self.controls = {}
        self.deadlines = {}
        self.retiring = set()
        self.control_timeout = WORKER_CONTROL_TIMEOUT_S
        self.result_timeout = WORKER_RESULT_TIMEOUT_S
        self.cleanup_timeout = getattr(args, "rollout_cleanup_timeout", 60.0)
        self.configurations = {}
        self.running_workers = set()
        self.demand = self.prefetch = 0
        self.rollout_id = 0
        self.paused = True
        self.closed = False
        self.error = None
        self.condition = threading.Condition()
        self.thread = None

    def _retire_worker(self, worker, reason):
        """Remove a worker and recover its durable results without holding the scheduler lock."""
        with self.condition:
            if self.closed or not self.capacities[worker]:
                return
            self.retiring.add(worker)
            refs = [ref for ref, owner in self.pending.items() if owner == worker]
            controls = [ref for ref, (owner, _) in self.controls.items() if owner == worker]
            for ref in refs:
                del self.pending[ref]
            for ref in controls:
                del self.controls[ref]
            for ref in refs + controls:
                del self.deadlines[ref]
            self.running_workers.discard(worker)
            self.capacities[worker] = 0
            self.capacity = sum(self.capacities)
            self.prefetch = min(self.prefetch, self.capacity)
            delivered_positions = self.collecting | {
                group.receipt.position
                for group, _ in self.ready
                if isinstance(group, RolloutGroupRef) and group.receipt
            }
        try:
            for ref in refs + controls:
                ray.cancel(ref)
            ray.kill(self.workers[worker], no_restart=True)
            recovered = self._recover_worker_results(worker, delivered_positions)
            with self.condition:
                self.ready.extend(recovered)
                if not self.capacity:
                    raise RuntimeError(f"All rollout workers are unavailable; last worker {worker}: {reason}")
            logging.getLogger(__name__).warning(
                "Retired rollout worker %d: %s; remaining capacity=%d", worker, reason, self.capacity
            )
        except Exception as error:
            with self.condition:
                if self.error is None:
                    self.error = error
            raise
        finally:
            with self.condition:
                self.retiring.remove(worker)
                self.condition.notify_all()

    def _recover_worker_results(self, worker, delivered_positions):
        return []

    def _run(self):
        configurations = self.configurations
        try:
            while True:
                with self.condition:
                    if self.error is not None:
                        return
                    desired = (self.paused, self.rollout_id)
                    configuring = {worker for worker, _ in self.controls.values()}
                    for i, worker in enumerate(self.workers):
                        if not self.capacities[i] or i in configuring or configurations.get(i) == desired:
                            continue
                        if self.paused and i not in self.running_workers:
                            configurations[i] = desired
                            continue
                        # Control RPCs share the wait loop with results. Never
                        # hold the condition lock waiting for a remote worker.
                        ref = worker.pause.remote() if self.paused else worker.start.remote(self.rollout_id)
                        self.controls[ref] = (i, desired)
                        self.deadlines[ref] = time.monotonic() + self.control_timeout
                    # One outstanding result request per worker. These requests
                    # only consume results; workers refill their pools locally.
                    waiting = set(self.pending.values())
                    for i in self.running_workers - waiting:
                        if not self.paused and len(self.pending) + len(self.ready) >= self.demand + self.prefetch:
                            break
                        ref = self.workers[i].next.remote()
                        self.pending[ref] = i
                        self.deadlines[ref] = time.monotonic() + self.result_timeout
                    refs = [*self.controls, *self.pending]
                    if not refs:
                        self.condition.notify_all()
                        self.condition.wait(timeout=0.05)
                        continue
                done, _ = ray.wait(refs, num_returns=len(refs), timeout=0.01)
                for ref in done:
                    with self.condition:
                        if self.error is not None:
                            return
                        if ref not in self.deadlines:
                            continue
                        control = self.controls.get(ref)
                        worker = control[0] if control is not None else self.pending[ref]
                    try:
                        output = ray.get(ref, timeout=0)
                    except (RayActorError, GetTimeoutError) as error:
                        self._retire_worker(worker, error)
                        continue
                    with self.condition:
                        del self.deadlines[ref]
                        if control is not None:
                            del self.controls[ref]
                            configurations[worker] = control[1]
                        else:
                            del self.pending[ref]
                        if control is not None:
                            if not control[1][0]:
                                self.running_workers.add(worker)
                        elif output is None:
                            self.running_workers.discard(worker)
                        else:
                            self.ready.append(output)
                        self.condition.notify_all()

                now = time.monotonic()
                with self.condition:
                    expired = {}
                    for ref, deadline in self.deadlines.items():
                        if deadline <= now:
                            control = self.controls.get(ref)
                            worker = control[0] if control is not None else self.pending[ref]
                            expired[worker] = "control" if control is not None else "result"
                for worker, rpc in expired.items():
                    self._retire_worker(worker, f"{rpc} RPC timed out")
        except Exception as error:
            with self.condition:
                if self.error is None:
                    self.error = error
                self.condition.notify_all()
        finally:
            with self.condition:
                for ref in (*self.controls, *self.pending):
                    ray.cancel(ref)
                self.controls.clear()
                self.pending.clear()
                self.deadlines.clear()
                self.running_workers.clear()
                self.condition.notify_all()

    def generate(self, rollout_id, *, prefetch):
        groups = []
        dropped_count = 0
        drop_reasons = Counter()
        metric_gatherer = MetricGatherer()
        with self.condition:
            if not self.condition.wait_for(
                lambda: not self.retiring or self.error is not None, timeout=self.control_timeout
            ):
                raise TimeoutError("Timed out recovering results from a retired rollout worker")
            if self.error is not None:
                raise self.error
            if self.demand:
                raise RuntimeError("A rollout batch is already being collected")
            # The previous batch is durable before the next collection starts.
            self.collecting.clear()
            self.rollout_id = rollout_id
            self.demand = self.args.rollout_batch_size
            self.prefetch = min(prefetch, self.capacity)
            self.paused = False
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name="rollout-collect", daemon=True)
                self.thread.start()
            self.condition.notify_all()
            # Allow the collector to retire a slow worker and recover its queued result.
            progress_timeout = self.result_timeout + self.control_timeout
            deadline = time.monotonic() + progress_timeout
            while self.demand:
                if self.error is not None:
                    raise self.error
                if not self.ready:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # Detach must replace this manager so Straw can recover the partial batch.
                        self.error = TimeoutError(f"No distributed rollout result for {progress_timeout:g}s")
                        self.condition.notify_all()
                        raise self.error
                    self.condition.wait(timeout=remaining)
                    continue
                group, verdict = self.ready.popleft()
                deadline = time.monotonic() + progress_timeout
                metric_gatherer.on_group_completed(verdict)
                # Fully async continuously replaces rejected groups. The
                # finite-batch keep_when_insufficient fallback does not apply.
                if not verdict.keep:
                    reason = verdict.reason or "dynamic_filter"
                    dropped_count += 1
                    drop_reasons[reason] += 1
                else:
                    groups.append(group)
                    if isinstance(group, RolloutGroupRef) and group.receipt:
                        self.collecting.add(group.receipt.position)
                    self.demand -= 1
                self.condition.notify_all()

        metrics = {f"rollout/dynamic_filter/drop_{reason}": count for reason, count in drop_reasons.items()}
        metrics["rollout/dynamic_filter/dropped_groups"] = dropped_count
        metrics["rollout/dynamic_filter/dropped_ratio"] = dropped_count / (len(groups) + dropped_count)
        metrics.update(metric_gatherer.collect())
        # Publish a manifest of group references outside the scheduler lock.
        return finalize_rollout_groups(self.args, rollout_id, groups, metrics, controller=self.controller)

    def pause(self, *, drain=True):
        """Stop admission; optionally wait for in-flight results to become durable."""
        with self.condition:
            was_paused = self.paused
            self.paused = True
            self.condition.notify_all()
            # A timed-out RPC can take one more control window to recover durable results.
            timeout = self.control_timeout + (self.result_timeout if drain else self.control_timeout)
            deadline = time.monotonic() + timeout
            while self.error is None:
                unsettled = bool(self.controls or self.retiring) or any(
                    self.configurations.get(worker) != (True, self.rollout_id) for worker in self.running_workers
                )
                if drain:
                    unsettled |= bool(self.pending or self.running_workers)
                if not unsettled:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    action = "draining" if drain else "pausing"
                    raise TimeoutError(f"Timed out {action} distributed rollout after {timeout:g}s")
                self.condition.wait(timeout=remaining)
            if self.error is not None:
                raise self.error
            return was_paused

    def resume(self):
        with self.condition:
            self.paused = False
            self.condition.notify_all()

    def state_dict(self):
        with self.condition:
            if self.controls or self.pending or self.running_workers or self.retiring or not self.paused:
                raise RuntimeError("Pause scheduling before saving rollout state")
            return {"ready": list(self.ready)}

    def load_state_dict(self, state):
        with self.condition:
            if self.thread is not None:
                raise RuntimeError("Restore rollout state before starting generation")
            self.ready = deque(state["ready"])

    def close(self, *, timeout=None):
        if timeout is None:
            timeout = self.cleanup_timeout
        with self.condition:
            self.closed = True
            # Unblock consumers and pause() callers waiting for in-flight work.
            if self.error is None:
                self.error = RuntimeError("Rollout scheduler is closed")
            self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout=timeout)
            if self.thread.is_alive():
                raise TimeoutError("Timed out stopping the rollout collector")


class _GenerationActor:
    """Maintain a local generation pool and expose completed groups to the collector."""

    def __init__(self, reader_config, concurrency):
        from vime.rollout.vllm_rollout import GenerateState

        logging_utils.configure_logger(prefix=f" fully-async-{reader_config.reader_id}")
        self.args = copy.copy(reader_config.args)
        self.args.use_distributed_post = False
        self.args.use_wandb = self.args.use_tensorboard = False
        self.args.dump_details = None
        init_http_client(self.args, concurrency=concurrency)
        self.state = GenerateState(self.args, concurrency=concurrency)
        self.data_source = reader_config.open(self.args)
        self.dynamic_filter = (
            load_function(self.args.dynamic_sampling_filter_path) if self.args.dynamic_sampling_filter_path else None
        )

        self.capacity = (concurrency // self.args.n_samples_per_prompt) * getattr(
            self.args, "fully_async_group_prefetch_factor", 1
        )
        self.running = False
        self.rollout_id = 0
        self.producer = None

    def dataset_size(self):
        return len(self.data_source)

    async def start(self, rollout_id):
        future = asyncio.run_coroutine_threadsafe(self._start(rollout_id), get_async_loop().loop)
        await asyncio.wrap_future(future)

    async def _start(self, rollout_id):
        self.rollout_id = rollout_id
        self.running = True
        if self.producer is None or self.producer.done():
            if self.producer is not None:
                self.producer.result()
            # Keep completed results bounded even when training stops consuming.
            # At most one queued result plus one result per pool slot stays local.
            if self.producer is None:
                self.outputs = asyncio.Queue(maxsize=1)
            self._slot_tasks = set()
            self._pool_changed = asyncio.Event()
            self.producer = asyncio.create_task(self._produce())
        self._pool_changed.set()

    async def pause(self):
        future = asyncio.run_coroutine_threadsafe(self._pause(), get_async_loop().loop)
        await asyncio.wrap_future(future)

    async def _pause(self):
        self.running = False
        if changed := getattr(self, "_pool_changed", None):
            changed.set()

    async def next(self):
        future = asyncio.run_coroutine_threadsafe(self._next(), get_async_loop().loop)
        return await asyncio.wrap_future(future)

    async def _next(self):
        take = asyncio.create_task(self.outputs.get())
        try:
            await asyncio.wait((take, self.producer), return_when=asyncio.FIRST_COMPLETED)
            if take.done():
                return take.result()
            self.producer.result()  # Propagate custom generation errors.
            if not self.outputs.empty():
                return await take
            return None
        finally:
            take.cancel()
            await asyncio.gather(take, return_exceptions=True)

    async def _produce(self):
        async def generate_slot(group):
            while self.running or group is not None:
                output = await self._generate_group(self.rollout_id, group)
                group = None
                if output is not None:  # Aborted groups have been returned to the durable queue.
                    await self.outputs.put(output)
                del output

        tasks = self._slot_tasks
        changed = None
        try:
            while self.running or tasks:
                self._pool_changed.clear()
                if self.running and len(tasks) < self.capacity:
                    groups = await self.data_source.get_samples_async(min(64, self.capacity - len(tasks)))
                    tasks.update(asyncio.create_task(generate_slot(group)) for group in groups)
                    # Spread startup callbacks across loop turns to reduce
                    # asyncio pressure. Each slot also refills itself locally.
                    await asyncio.sleep(0.001)
                    continue
                if not tasks:
                    break
                # Resume must replenish slots that exited while paused, even
                # when another group remains alive across many training steps.
                changed = asyncio.create_task(self._pool_changed.wait())
                done, _ = await asyncio.wait((*tasks, changed), return_when=asyncio.FIRST_COMPLETED)
                changed.cancel()
                await asyncio.gather(changed, return_exceptions=True)
                changed = None
                for task in done & tasks:
                    tasks.remove(task)
                    task.result()
        finally:
            if changed is not None:
                changed.cancel()
                await asyncio.gather(changed, return_exceptions=True)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _generate_group(self, rollout_id, group=None):
        from vime.rollout.vllm_rollout import generate_and_rm_group

        if group is None:
            group = (await self.data_source.get_samples_async(1))[0]
        if not self.running:
            # A queue fetch may finish after the pause acknowledgement. Preserve
            # its borrowed group without admitting a new generation request.
            await self._rebuffer(group)
            return None
        # Completed local-buffer groups keep their rewards and loss masks.
        if not all(
            sample.status in (Sample.Status.COMPLETED, Sample.Status.TRUNCATED) and sample.reward is not None
            for sample in iter_samples(group)
        ):
            retry_group = [sample if isinstance(sample, list) else copy.deepcopy(sample) for sample in group]
            with rollout_context(rollout_id):
                group = await generate_and_rm_group(self.args, group, self.state.sampling_params.copy())
            if any(sample.status in (Sample.Status.ABORTED, Sample.Status.PENDING) for sample in iter_samples(group)):
                # Preserve successful trajectories while restarting only the
                # interrupted agent sessions from their original inputs.
                await self._rebuffer(prepare_retry_group(retry_group, group))
                return None
        validate_rollout_id_annotated([group])
        samples = list(iter_samples(group))
        for sample in samples:
            if sample.index is None:
                raise ValueError("Distributed generation must preserve the source sample index")
            if sample.rollout_id is None:
                sample.rollout_id = sample.index
        verdict = call_dynamic_filter(self.dynamic_filter, self.args, group)
        if not verdict.keep:
            await asyncio.to_thread(
                discard_rollout_group,
                group,
                self.args,
                verdict.reason or "dynamic_filter",
                controller=self.data_source.controller,
            )
            return None, verdict
        if self.args.rollout_data_transport == "straw":
            group = await publish_rollout_async(
                group, self.args, rollout_id, group=True, controller=self.data_source.controller
            )
        else:
            if getattr(self.data_source, "controller", None) is not None:
                accepted = await publish_rollout_async(
                    group, self.args, rollout_id, group=True, controller=self.data_source.controller
                )
                if accepted.receipt is not None:
                    for sample in iter_samples(group):
                        sample.__dict__.pop("_queue_lease", None)
                        sample._queue_receipt = asdict(accepted.receipt)
            group = await asyncio.to_thread(self.data_source.materialize_samples, group)
        return group, verdict

    async def _rebuffer(self, group):
        if not hasattr(self, "_pending_rebuffers"):
            self._pending_rebuffers = deque()
            self._rebuffer_task = None
        future = asyncio.get_running_loop().create_future()
        self._pending_rebuffers.append((group, future))
        if self._rebuffer_task is None:
            self._rebuffer_task = asyncio.create_task(self._flush_rebuffers())
        await asyncio.shield(future)

    async def _flush_rebuffers(self):
        try:
            await asyncio.sleep(0.01)
            while self._pending_rebuffers:
                batch = [self._pending_rebuffers.popleft() for _ in range(min(64, len(self._pending_rebuffers)))]
                try:
                    await asyncio.to_thread(self.data_source.add_samples, [group for group, _ in batch])
                except Exception as error:
                    for _, future in [*batch, *self._pending_rebuffers]:
                        future.set_exception(error)
                    self._pending_rebuffers.clear()
                    return
                for _, future in batch:
                    future.set_result(None)
        finally:
            self._rebuffer_task = None

    def state_dict(self):
        return self.data_source.state_dict(include_pending=False)

    def load_state_dict(self, state):
        state = unpack_rollout_payload(state)
        if isinstance(state, dict) and state.get("worker_state") == 1:
            # Older worker snapshots wrapped the reader with RNG state.
            state = state["reader"]
        self.data_source.load_state_dict(state)

    async def close(self):
        future = asyncio.run_coroutine_threadsafe(self._close(), get_async_loop().loop)
        await asyncio.wrap_future(future)

    async def _close(self):
        self.running = False
        if self.producer is not None:
            self.producer.cancel()
            await asyncio.gather(self.producer, return_exceptions=True)
        if getattr(self, "_rebuffer_task", None) is not None:
            await self._rebuffer_task
        # to_thread writes can outlive cancelled awaiters. Drain them before
        # closing their files or killing this process.
        await asyncio.get_running_loop().shutdown_default_executor()
        self.data_source.close()
        from vime.data.transport import seal_rollout_store

        seal_rollout_store(self.args)


class DistributedRollout(RolloutScheduler):
    """Persistent fully-async execution; the data source coordinates checkpointing."""

    def _recover_worker_results(self, worker, delivered_positions):
        if self.args.rollout_data_transport != "straw":
            return []
        # A worker can publish a result and die before its reply reaches us.
        delivered = pack_rollout_payload(sorted(delivered_positions), self.args, self.rollout_id)
        ref = ray.get(
            self.controller.recover_reader_results.remote(self.reader_ids[worker], delivered.manifest),
            timeout=self.control_timeout,
        )
        recovered = []
        for value in DiskPayloadRef(ref, self.args.rollout_data_dir).load():
            receipt = CommitReceipt.from_dict(value)
            payload = DiskPayloadRef(receipt.result_ref, self.args.rollout_data_dir)
            index = next(iter_samples(payload.load())).index
            group = RolloutGroupRef(receipt.result_ref, payload.root, index, receipt)
            recovered.append((group, DynamicFilterOutput(keep=True)))
        return recovered

    def __init__(self, args, data_source):
        if args.rollout_all_samples_process_path is not None:
            raise ValueError("--rollout-all-samples-process-path is not supported by distributed fully-async rollout")
        control_timeout = WORKER_CONTROL_TIMEOUT_S
        recovered = []
        # A new queue restores whole-job progress. A replacement manager keeps
        # the live queue and has already recovered old readers through the source.
        if (
            not data_source.manager_restored
            and data_source.restore_plan.mode == "resume"
            and "fully_async" not in data_source._restored_consumers
        ):
            ref = ray.get(data_source.controller.recover_pending_rollout.remote(), timeout=control_timeout)
            values = DiskPayloadRef(ref, args.rollout_data_dir).load()
            for value in values:
                receipt = CommitReceipt.from_dict(value)
                payload = DiskPayloadRef(receipt.result_ref, args.rollout_data_dir)
                index = next(iter_samples(payload.load())).index
                recovered.append(
                    (
                        RolloutGroupRef(receipt.result_ref, payload.root, index, receipt),
                        DynamicFilterOutput(keep=True),
                    )
                )
            logging.getLogger(__name__).info(
                "Recovered %d accepted groups from the interrupted rollout",
                len(recovered),
            )
        nodes = sorted(
            (node for node in ray.nodes() if node["Alive"] and node["Resources"].get("CPU", 0) >= 1),
            key=lambda node: (node["NodeManagerAddress"], node["NodeID"]),
        )
        total_groups = args.vllm_server_concurrency * get_rollout_num_engines(args) // args.n_samples_per_prompt
        if not nodes or total_groups < 1:
            raise ValueError("Distributed rollout needs a Ray CPU and concurrency for at least one prompt group")
        restored = getattr(data_source, "_restored_consumers", {}).get("fully_async")
        target_workers = len(restored["readers"]) if restored is not None else total_groups
        target_workers = min(target_workers, len(nodes), total_groups)
        if len(nodes) > 1:
            deadline = time.monotonic() + control_timeout
            # CPU workers only need a reachable Router. Select nodes before creating readers.
            probe = ray.remote(_check_router_connection)
            pending = {
                probe.options(
                    num_cpus=1,
                    scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                ).remote(getattr(args, "vllm_router_ip", None), getattr(args, "vllm_router_port", None)): i
                for i, node in enumerate(nodes)
            }
            selected = []
            try:
                while pending and len(selected) < target_workers:
                    done, _ = ray.wait(list(pending), num_returns=1, timeout=max(0, deadline - time.monotonic()))
                    if not done:
                        break
                    ref = done[0]
                    i = pending.pop(ref)
                    try:
                        ray.get(ref, timeout=0)
                    except RayError as error:
                        logging.getLogger(__name__).warning(
                            "Skipping rollout node %s: %s", nodes[i]["NodeManagerAddress"], error
                        )
                    else:
                        selected.append(i)
            finally:
                for ref in pending:
                    ray.cancel(ref)
            nodes = [nodes[i] for i in sorted(selected)]
            if not nodes:
                raise TimeoutError("No rollout worker node has available Ray CPUs and Router connectivity")
        groups_per_worker, remainder = divmod(total_groups, len(nodes))
        total_concurrency = total_groups * args.n_samples_per_prompt
        prefetch_factor = getattr(args, "fully_async_group_prefetch_factor", 1)
        workers, capacities, reader_ids = [], [], []
        try:
            for i, node in enumerate(nodes):
                capacity = groups_per_worker + (i < remainder)
                capacities.append(capacity * prefetch_factor)
                reader = data_source.reader_config(f"fully_async_{i}")
                reader_ids.append(reader.reader_id)
                workers.append(
                    ray.remote(_GenerationActor)
                    .options(
                        num_cpus=1,
                        max_concurrency=3,  # Result consumption, lifecycle control, and checkpoint access.
                        max_restarts=0,
                        max_task_retries=0,
                        scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False),
                        runtime_env={"env_vars": {**add_default_ray_env_vars(), "VIME_ACCELERATOR": "auto"}},
                    )
                    .remote(reader, capacity * args.n_samples_per_prompt)
                )
            try:
                sizes = ray.get([worker.dataset_size.remote() for worker in workers], timeout=control_timeout)
            except GetTimeoutError as error:
                raise TimeoutError(
                    f"Rollout workers did not start within {control_timeout:g}s; "
                    "check available Ray CPUs, shared storage and router connectivity"
                ) from error
            if any(size != len(data_source) for size in sizes):
                raise ValueError(f"Replicated datasets differ in size: owner={len(data_source)}, workers={sizes}")
        except Exception:
            # A partially started worker set is not usable. Release its actors
            # while leaving accepted data in the independently owned queue.
            for worker in workers:
                ray.kill(worker)
            raise
        super().__init__(args, workers, capacities, controller=data_source.controller)
        self.reader_ids = reader_ids
        self.ready.extend(recovered)
        logging.getLogger(__name__).info(
            "Fully-async rollout: %d nodes, dataset=%d, concurrency=%d, group_capacity=%d",
            len(nodes),
            len(data_source),
            total_concurrency,
            sum(capacities),
        )

    def state_dict(self):
        super().state_dict()  # Validate that all rollout work is paused and drained.
        deadline = time.monotonic() + self.control_timeout
        refs = {
            i: worker.state_dict.remote()
            for i, worker in enumerate(self.workers)
            if self.capacities[i]
        }
        readers = [None] * len(self.workers)
        for i, ref in refs.items():
            remaining = max(0, deadline - time.monotonic())
            try:
                readers[i] = ray.get(ref, timeout=remaining)
            except (RayActorError, GetTimeoutError) as error:
                self._retire_worker(i, error)
        # Retirement may have recovered durable results after the initial check.
        return {"scheduler": super().state_dict(), "readers": readers}

    def load_state_dict(self, state):
        if len(state["readers"]) != len(self.workers):
            raise ValueError("Restore fully-async rollout with the same number of worker nodes")
        super().load_state_dict(state["scheduler"])
        deadline = time.monotonic() + self.control_timeout
        refs = {
            i: worker.load_state_dict.remote(reader)
            for i, (worker, reader) in enumerate(zip(self.workers, state["readers"], strict=True))
            if reader is not None
        }
        for i in range(len(self.workers)):
            if i not in refs:
                self._retire_worker(i, "disabled in checkpoint")
                continue
            try:
                ray.get(refs[i], timeout=max(0, deadline - time.monotonic()))
            except (RayActorError, GetTimeoutError) as error:
                self._retire_worker(i, error)

    def close(self):
        deadline = time.monotonic() + self.cleanup_timeout
        try:
            super().close(timeout=max(0, deadline - time.monotonic()))
            refs = [
                worker.close.remote()
                for worker, capacity in zip(self.workers, self.capacities, strict=True)
                if capacity
            ]
            for ref in refs:
                try:
                    ray.get(ref, timeout=max(0, deadline - time.monotonic()))
                except GetTimeoutError:
                    logging.getLogger(__name__).warning("Rollout worker timed out during shutdown; terminating it")
                except RayActorError:
                    logging.getLogger(__name__).warning("Rollout worker unavailable during shutdown", exc_info=True)
        finally:
            for worker in self.workers:
                ray.kill(worker, no_restart=True)
