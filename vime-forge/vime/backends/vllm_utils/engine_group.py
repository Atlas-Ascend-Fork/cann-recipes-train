"""vLLM engine groups and their rollout-facing lifecycle."""

import dataclasses
import logging
import os
from typing import Any, Literal

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from vime.backends.vllm_utils.server_control import unregister_worker
from vime.backends.vllm_utils.vllm_config import ServerGroupConfig, validate_ascend_kv_preserving_sleep
from vime.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST, add_default_ray_env_vars
from vime.utils import accelerator

GPU_MEMORY_TYPE_KV_CACHE = "kv_cache"
GPU_MEMORY_TYPE_WEIGHTS = "weights"
GPU_MEMORY_TYPE_CUDA_GRAPH = "cuda_graph"

logger = logging.getLogger(__name__)


def reset_weights_update_groups(groups, *, timeout):
    """Reset every serving peer together, then retire only failed engines.

    Prefill and decode may share one NCCL weight-update group. Destroying that
    group can wait for its peers, so sending resets to one server group and
    waiting before contacting the next group can deadlock healthy engines.
    """
    # Retire unresponsive actors before asking healthy peers to destroy their
    # shared NCCL group; otherwise the healthy reset can wait on the stuck peer.
    probes = {
        engine.get_url.remote(): (group_index, index // group.nodes_per_engine)
        for group_index, group in enumerate(groups)
        for index, engine in enumerate(group.all_engines)
        if engine is not None
    }
    if probes:
        ray.wait(list(probes), num_returns=len(probes), timeout=timeout)
    unresponsive = set()
    for ref, (group_index, engine_id) in probes.items():
        try:
            ray.get(ref, timeout=0)
        except Exception as error:
            logger.warning("Retiring unresponsive engine before trainer reset: %s", error)
            unresponsive.add((group_index, engine_id))
    for group_index, engine_id in sorted(unresponsive):
        groups[group_index].retire_engine(engine_id, timeout=timeout)

    resets = {
        engine.reset_weights_update_groups.remote(): (group_index, index // group.nodes_per_engine)
        for group_index, group in enumerate(groups)
        for index, engine in enumerate(group.all_engines)
        if engine is not None
    }
    if resets:
        ray.wait(list(resets), num_returns=len(resets), timeout=timeout)
    failed = set()
    for ref, engine in resets.items():
        try:
            ray.get(ref, timeout=0)
        except Exception as error:
            logger.warning("Retiring engine %s after trainer reset failed: %s", engine, error)
            failed.add(engine)
    for group_index, engine_id in sorted(failed):
        groups[group_index].retire_engine(engine_id, timeout=timeout)


@dataclasses.dataclass
class ServerGroup:
    """A group of homogeneous vLLM engines with the same configuration.

    All engines in a group share the same tp_size / nodes_per_engine / pg.
    A RolloutServer may contain multiple ServerGroups (e.g. prefill vs decode
    in PD disaggregation).
    """

    args: Any
    pg: Any  # (placement_group, reordered_bundle_indices, reordered_gpu_ids)
    all_engines: list
    num_gpus_per_engine: int
    # Also marks surviving engines that a replacement trainer must reconnect.
    num_new_engines: int
    worker_type: str = "regular"  # "regular", "prefill", "decode", or "placeholder"
    rank_offset: int = 0  # cumulative engine count before this group
    gpu_offset: int = 0  # cumulative GPU count before this group
    vllm_overrides: dict = dataclasses.field(default_factory=dict)
    needs_offload: bool = False  # True when this group's GPUs overlap with megatron
    model_path: str | None = None  # checkpoint path for update_weights_from_disk
    router_ip: str | None = None
    router_port: int | None = None
    # Retain addresses outside the actors: deregistration must still work when
    # an actor dies or cannot answer get_url(). Keys index all_engines locally.
    engine_urls: dict[int, str] = dataclasses.field(default_factory=dict)
    register_to_router: bool = True

    @property
    def nodes_per_engine(self):
        return max(1, self.num_gpus_per_engine // self.args.num_gpus_per_node)

    @property
    def engines(self):
        """Node-0 engines only (for multi-node serving)."""
        return self.all_engines[:: self.nodes_per_engine]

    def parallel_config(self) -> dict[str, Any]:
        """Return the VLLM parallel args that affect rank-local expert routing."""
        from vime.backends.vllm_utils.vllm_engine import _resolve_parallel_sizes

        overrides = {key.replace("-", "_"): value for key, value in self.vllm_overrides.items()}
        tp_size, pp_size, pcp_size, dp_size = _resolve_parallel_sizes(
            self.args,
            gpus_per_engine=self.num_gpus_per_engine,
            overrides=overrides,
        )
        enable_expert_parallel = bool(
            overrides.get(
                "enable_expert_parallel",
                getattr(self.args, "vllm_enable_expert_parallel", False),
            )
        )
        return {
            "worker_type": self.worker_type,
            "tp_size": tp_size,
            "pp_size": pp_size,
            "pcp_size": pcp_size,
            "dp_size": dp_size,
            "enable_expert_parallel": enable_expert_parallel,
            "ep_size": tp_size * pcp_size * dp_size if enable_expert_parallel else 1,
        }

    def retire_engine(self, engine_id, *, timeout):
        """Remove one serving unit from routing and terminate all of its nodes."""
        first = engine_id * self.nodes_per_engine
        if self.worker_type != "encoder":
            unregister_worker(
                f"http://{self.router_ip or self.args.vllm_router_ip}:{self.router_port or self.args.vllm_router_port}",
                self.engine_urls[first],
                timeout=timeout,
            )
        engines = self.all_engines[first:first + self.nodes_per_engine]
        shutdowns = [engine.shutdown.remote() for engine in engines if engine is not None]
        try:
            if shutdowns:
                if self.needs_offload:
                    # Shared-GPU training must wait for confirmed server exit;
                    # failed or timed-out shutdown must stop the handoff.
                    ray.get(shutdowns, timeout=timeout)
                else:
                    ray.wait(shutdowns, num_returns=len(shutdowns), timeout=timeout)
        finally:
            for engine in engines:
                if engine is not None:
                    ray.kill(engine, no_restart=True)
        self.all_engines[first:first + self.nodes_per_engine] = [None] * self.nodes_per_engine

    def start_engines(self, port_cursors: dict[str, int] | None = None) -> tuple[list, dict[str, int]]:
        """Create Ray actors, allocate ports, and fire ``engine.init()`` without waiting.

        Returns ``(init_handles, port_cursors)`` where *init_handles* is a list
        of Ray ObjectRefs and *port_cursors* maps node IP → next free port.
        The caller should ``ray.get()`` on the handles to block until the
        engines are healthy, and pass *port_cursors* to the next server group
        so that different groups on the same node don't race for ports.

        Placeholder groups (worker_type="placeholder") skip engine creation entirely.
        """
        if port_cursors is None:
            port_cursors = {}
        if self.args.debug_train_only or self.worker_type == "placeholder":
            self.num_new_engines = 0
            return [], port_cursors

        num_gpus_per_engine_on_node = min(self.num_gpus_per_engine, self.args.num_gpus_per_node)

        pg, reordered_bundle_indices, reordered_gpu_ids = self.pg
        num_engines = len(self.all_engines)
        required_gpu_slots = self.gpu_offset + num_engines * num_gpus_per_engine_on_node
        if num_engines and not (
            self.gpu_offset >= 0 and num_gpus_per_engine_on_node > 0 and required_gpu_slots <= len(reordered_gpu_ids)
        ):
            raise ValueError(
                "Invalid rollout server group GPU placement: "
                f"worker_type={self.worker_type}, "
                f"gpu_offset={self.gpu_offset}, "
                f"num_gpus_per_engine={self.num_gpus_per_engine}, "
                f"num_gpus_per_engine_on_node={num_gpus_per_engine_on_node}, "
                f"num_engines={num_engines}, "
                f"required_gpu_slots={required_gpu_slots}, "
                f"len(reordered_gpu_ids)={len(reordered_gpu_ids)}, "
                f"rollout_num_gpus={self.args.rollout_num_gpus}, "
                f"rollout_num_gpus_per_engine={self.args.rollout_num_gpus_per_engine}. "
                "Please align --rollout-num-gpus, --rollout-num-gpus-per-engine, "
                "and --vllm-config server_groups."
            )

        from vime.backends.vllm_utils.vllm_engine import VLLMEngine

        RolloutRayActor = ray.remote(VLLMEngine)

        rollout_engines = []
        for i in range(len(self.all_engines)):
            if self.all_engines[i] is not None:
                # Startup and recovery share this slot map. Reuse live processes;
                # only empty slots need new actors.
                continue

            global_rank = self.rank_offset + i
            num_gpus = 0.2
            num_cpus = num_gpus

            # Get the base GPU ID from placement group using gpu_offset.
            gpu_index = self.gpu_offset + i * num_gpus_per_engine_on_node
            base_gpu_id = int(reordered_gpu_ids[gpu_index])

            scheduling_strategy = PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_capture_child_tasks=True,
                placement_group_bundle_index=reordered_bundle_indices[gpu_index],
            )

            env_vars = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST}
            # expandable_segments breaks vLLM custom all-reduce CUDA
            # IPC. Strip only that key, keeping any other allocator settings.
            _alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
            env_vars["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(
                kv for kv in _alloc.split(",") if kv and not kv.strip().startswith("expandable_segments")
            )
            resource_options = {
                "num_cpus": num_cpus,
                "scheduling_strategy": scheduling_strategy,
                "runtime_env": {
                    "env_vars": add_default_ray_env_vars(env_vars),
                },
            }
            if accelerator.resource_name() == "GPU":
                resource_options["num_gpus"] = num_gpus
            else:
                resource_options["resources"] = {accelerator.resource_name(): num_gpus}
            rollout_engine = RolloutRayActor.options(
                **resource_options,
            ).remote(
                self.args,
                rank=global_rank,
                worker_type=self.worker_type,
                base_gpu_id=base_gpu_id,
                vllm_overrides=self.vllm_overrides,
                num_gpus_per_engine=self.num_gpus_per_engine,
            )

            rollout_engines.append((global_rank, rollout_engine))
            self.all_engines[i] = rollout_engine

        self.num_new_engines = len(rollout_engines)

        if self.num_new_engines == 0:
            return [], port_cursors

        addr_and_ports, port_cursors = _allocate_rollout_engine_addr_and_ports_normal(
            args=self.args,
            rollout_engines=rollout_engines,
            worker_type=self.worker_type,
            num_gpus_per_engine=self.num_gpus_per_engine,
            rank_offset=self.rank_offset,
            port_cursors=port_cursors,
        )

        # Cache URLs before init can fail. Deregistration must remain possible
        # even if the actor dies before answering get_url().
        for rank, _engine in rollout_engines:
            address = addr_and_ports[rank]
            host = address["host"]
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            self.engine_urls[rank - self.rank_offset] = f"http://{host}:{address['port']}"
        init_handles = [
            engine.init.remote(
                **(addr_and_ports[rank]),
                router_ip=self.router_ip,
                router_port=self.router_port,
                register_to_router=self.register_to_router,
            )
            for rank, engine in rollout_engines
        ]
        return init_handles, port_cursors

    def offload(self, level: int = 2, *, mode: Literal["keep", "abort"] = "keep"):
        """Fire release_memory_occupation on all engines (non-blocking).

        Returns a list of Ray ObjectRefs.  Skipped for groups that do not
        overlap with megatron GPUs (``needs_offload=False``).
        """
        if not self.needs_offload:
            return []
        return [
            engine.release_memory_occupation.remote(level=level, mode=mode)
            for engine in self.engines
            if engine is not None
        ]

    def onload(self, tags: list[str] | None = None):
        """Fire resume_memory_occupation on all engines (non-blocking).

        Returns a list of Ray ObjectRefs.  Skipped for groups that do not
        overlap with megatron GPUs (``needs_offload=False``).
        """
        if not self.needs_offload:
            return []
        return [engine.resume_memory_occupation.remote(tags=tags) for engine in self.engines if engine is not None]


@dataclasses.dataclass
class RolloutServer:
    """A model served behind a shared router, with one or more server groups."""

    server_groups: list[ServerGroup]
    router_ip: str | None = None
    router_port: int | None = None
    prometheus_port: int | None = None
    model_name: str = "default"
    update_weights: bool = True

    @property
    def engines(self):
        """All node-0 engines across all groups (placeholder groups contribute nothing)."""
        return [e for g in self.server_groups for e in g.engines]

    @property
    def all_engines(self):
        """All engines (including non-node-0) across all groups."""
        return [e for g in self.server_groups for e in g.all_engines]

    @property
    def num_new_engines(self):
        return sum(g.num_new_engines for g in self.server_groups)

    @num_new_engines.setter
    def num_new_engines(self, value):
        for g in self.server_groups:
            g.num_new_engines = value

    @property
    def engine_gpu_counts(self) -> list[int]:
        """Per-engine GPU count for all node-0 engines, parallel to ``engines``."""
        return [g.num_gpus_per_engine for g in self.server_groups for _ in g.engines]

    @property
    def engine_gpu_offsets(self) -> list[int]:
        """Per-engine GPU offset for all node-0 engines, parallel to ``engines``.

        Accounts for placeholder groups that occupy GPU slots without creating engines.
        """
        offsets = []
        for g in self.server_groups:
            for j in range(len(g.engines)):
                offsets.append(g.gpu_offset + j * g.num_gpus_per_engine)
        return offsets

    @property
    def engine_parallel_configs(self) -> list[dict[str, Any]]:
        """Per-engine VLLM parallel config, parallel to ``engines``."""
        return [g.parallel_config() for g in self.server_groups for _ in g.engines]

    @property
    def nodes_per_engine(self):
        """Nodes per engine.  Only valid when all active groups share the same value."""
        values = {g.nodes_per_engine for g in self.server_groups if g.worker_type != "placeholder"}
        if len(values) != 1:
            raise ValueError(f"Heterogeneous nodes_per_engine across groups: {values}")
        return values.pop()

    def recover(self):
        """Recover dead engines across all active groups, overlapping init."""
        dead_per_group = [[i for i, engine in enumerate(g.all_engines) if engine is None] for g in self.server_groups]

        all_handles = []
        port_cursors: dict[str, int] = {}
        for g in self.server_groups:
            handles, port_cursors = g.start_engines(port_cursors)
            all_handles.extend(handles)
        if all_handles:
            ray.get(all_handles)

        release_handles = []
        updatable_new_engines = []
        non_updatable_groups_engines: list[tuple[str, list]] = []
        for g, dead_indices in zip(self.server_groups, dead_per_group, strict=True):
            logger.info(f"Recovered {g.num_new_engines} dead rollout engines (worker_type={g.worker_type})")
            assert g.num_new_engines == len(dead_indices), "num_new_engines does not match dead_indices length"
            if g.needs_offload and dead_indices:
                # Fresh engines allocate all memory at startup. Restore offload
                # state before weight sync to avoid conflicts with colocated training.
                new_engines = [g.all_engines[i] for i in dead_indices]
                release_handles.extend(
                    engine.release_memory_occupation.remote(level=2 if self.update_weights else 1)
                    for engine in new_engines
                )
                if self.update_weights:
                    updatable_new_engines.extend(new_engines)
                elif g.model_path:
                    non_updatable_groups_engines.append((g.model_path, new_engines))

        if release_handles:
            ray.get(release_handles)
            all_resume_engines = updatable_new_engines[:]
            for _model_path, engines in non_updatable_groups_engines:
                all_resume_engines.extend(engines)
            if all_resume_engines:
                ray.get(
                    [
                        engine.resume_memory_occupation.remote(tags=[GPU_MEMORY_TYPE_WEIGHTS])
                        for engine in all_resume_engines
                    ]
                )

    def _drain_store_before_sleep(self, *, prefill_waited: bool) -> None:
        from vime.backends.vllm_utils.vllm_config import _uses_ascend_store

        engines = []
        to_pause = []
        for group in self.server_groups:
            if not group.needs_offload:
                continue
            overrides = {key.replace("-", "_"): value for key, value in group.vllm_overrides.items()}
            transfer = overrides.get("kv_transfer_config", getattr(group.args, "vllm_kv_transfer_config", None))
            if _uses_ascend_store(transfer):
                group_engines = [engine for engine in group.engines if engine is not None]
                engines.extend(group_engines)
                if not (prefill_waited and group.worker_type == "prefill"):
                    to_pause.extend(group_engines)
        if not engines:
            return

        # Store writes can target another replica's segment. All producers
        # must stop scheduling and drain before any engine sleeps. In abort
        # mode, prefill already completed its pause in wait mode.
        if to_pause:
            ray.get([engine.pause_generation.remote(mode="keep") for engine in to_pause])
        ray.get([engine.drain_kv_transfer.remote() for engine in engines])
        logger.info("Drained Ascend Store transfers on %d engines before sleep", len(engines))

    def offload(self, *, mode: Literal["keep", "abort"] | None = None):
        """Offload rollout memory, draining decode reads before prefill sleeps."""
        # The initial/legacy offload uses level 2. Only a keep weight update
        # uses level 3 to back up KV while discarding the soon-to-be-reloaded weights.
        level = (3 if mode == "keep" else 2) if self.update_weights else 1
        sleep_mode = mode or "keep"
        pd_groups = [g for g in self.server_groups if g.worker_type in ("prefill", "decode")]
        if pd_groups:
            # Let D finish its synchronous reads while the P pool is still
            # resident. No new transfers can start once all D ranks sleep.
            if mode == "keep":
                if not all(g.needs_offload for g in pd_groups):
                    raise ValueError("Colocated P/D keep requires all P and D groups to share the offload boundary.")
            if mode == "abort":
                # Finish published prefill handoffs while D can still read.
                ray.get([
                    engine.pause_generation.remote(mode="wait")
                    for group in pd_groups
                    if group.worker_type == "prefill" and group.needs_offload
                    for engine in group.engines
                    if engine is not None
                ])
            if mode in ("keep", "abort"):
                self._drain_store_before_sleep(prefill_waited=mode == "abort")
            decode_handles = [
                ref
                for group in pd_groups
                if group.worker_type == "decode"
                for ref in group.offload(level, mode=sleep_mode)
            ]
            if decode_handles:
                ray.get(decode_handles)
        handles = [
            ref
            for group in self.server_groups
            if group.worker_type != "decode"
            for ref in group.offload(level, mode=sleep_mode)
        ]
        return ray.get(handles) if handles else []

    def resume_retained_requests(self):
        if not self.update_weights:
            return []
        return [
            engine.continue_generation.remote()
            for group in self.server_groups
            if group.needs_offload
            for engine in group.engines
            if engine is not None
        ]

    def onload(self, tags: list[str] | None = None):
        """Resume memory occupation across all groups (concurrent)."""
        handles = []
        for g in self.server_groups:
            handles.extend(g.onload(tags))
        return ray.get(handles) if handles else []

    def onload_weights(self):
        """Restore weights for offloaded groups."""
        handles = []
        for g in self.server_groups:
            if not g.needs_offload:
                continue
            handles.extend(g.onload(tags=[GPU_MEMORY_TYPE_WEIGHTS]))
        return ray.get(handles) if handles else []

    def onload_kv(self):
        """Resume KV cache and CUDA graphs for offloaded groups."""
        handles = []
        for g in self.server_groups:
            handles.extend(g.onload(tags=[GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_CUDA_GRAPH]))
        return ray.get(handles) if handles else []


@dataclasses.dataclass
class ServerGroupPlacement:
    """Track rank and GPU offsets while materializing configured server groups."""

    args: Any
    pg: Any
    rollout_pg_offset: int
    megatron_num_gpus: int
    engine_offset: int = 0
    gpu_offset: int = 0
    update_weights: bool = False

    def create(
        self,
        group_config: ServerGroupConfig,
        router_ip: str | None,
        router_port: int | None,
        *,
        overrides_extra: dict | None = None,
    ) -> ServerGroup:
        gpus_per_engine = group_config.num_gpus_per_engine
        assert gpus_per_engine is not None, "ModelConfig.resolve() must set num_gpus_per_engine before deployment"
        num_gpus_per_engine_on_node = min(gpus_per_engine, self.args.num_gpus_per_node)
        num_engines = group_config.num_gpus // num_gpus_per_engine_on_node

        group_abs_start = self.rollout_pg_offset + self.gpu_offset
        needs_offload = self.args.offload_rollout and group_abs_start < self.megatron_num_gpus
        overrides = dict(group_config.overrides)
        if overrides_extra:
            for key, value in overrides_extra.items():
                overrides.setdefault(key, value)
        if self.args.offload_rollout and not needs_offload:
            overrides.setdefault("enable_sleep_mode", False)
        if (
            needs_offload
            and self.update_weights
            and group_config.worker_type not in ("placeholder", "encoder")
            and self.args.flush_cache_interval != 1
        ):
            validate_ascend_kv_preserving_sleep(self.args, overrides, worker_type=group_config.worker_type)
        logger.info(
            f"Engine group '{group_config.worker_type}' gpu_offset={self.gpu_offset} "
            f"(abs={group_abs_start}): needs_offload={needs_offload}"
        )

        group = ServerGroup(
            args=self.args,
            pg=self.pg,
            all_engines=[None] * num_engines if group_config.worker_type != "placeholder" else [],
            num_gpus_per_engine=gpus_per_engine,
            num_new_engines=0,
            worker_type=group_config.worker_type,
            rank_offset=self.engine_offset,
            gpu_offset=self.gpu_offset,
            vllm_overrides=overrides,
            needs_offload=needs_offload,
            model_path=overrides.get("model_path", self.args.hf_checkpoint),
            router_ip=router_ip,
            router_port=router_port,
        )
        self.engine_offset += num_engines
        self.gpu_offset += group_config.num_gpus
        return group


def _allocate_rollout_engine_addr_and_ports_normal(
    *,
    args,
    rollout_engines,
    worker_type="regular",
    num_gpus_per_engine=None,
    rank_offset=0,
    base_port=15000,
    port_cursors: dict[str, int] | None = None,
):
    """Allocate ports only for ranks being started, sharing one cursor per physical node."""
    gpus_per_engine = num_gpus_per_engine or args.rollout_num_gpus_per_engine
    nodes_per_engine = max(1, gpus_per_engine // args.num_gpus_per_node)
    slot_base = os.environ.get("VIME_VLLM_ENGINE_PORT_BASE")
    if slot_base is not None:
        base_port = int(slot_base)
    end_port = int(slot_base) + 499 if slot_base is not None else 65535
    addr_and_ports: dict[int, dict] = {}
    node_port_cursor = dict(port_cursors or {})

    dist_init_ports = {}
    for rank, engine in rollout_engines:
        host, _ = ray.get(engine._get_current_node_ip_and_free_port.remote())

        def port(consecutive=1):
            _, allocated_port = ray.get(
                engine._get_current_node_ip_and_free_port.remote(
                    start_port=node_port_cursor.get(host, base_port),
                    consecutive=consecutive,
                    end_port=end_port,
                )
            )
            node_port_cursor[host] = allocated_port + consecutive
            return allocated_port

        rank_ports = addr_and_ports[rank] = {"host": host, "port": port(), "nccl_port": port()}
        if worker_type == "encoder":
            rank_ports["disaggregation_bootstrap_port"] = port(gpus_per_engine)
        if (rank - rank_offset) % nodes_per_engine == 0:
            if worker_type in ("prefill", "decode"):
                rank_ports["disaggregation_bootstrap_port"] = port()
            dist_init_ports[rank] = port(30 + args.vllm_dp_size)

    for rank, rank_ports in addr_and_ports.items():
        leader = rank - (rank - rank_offset) % nodes_per_engine
        leader_ports = addr_and_ports[leader]
        rank_ports["dist_init_addr"] = f"{leader_ports['host']}:{dist_init_ports[leader]}"
        if rank != leader and worker_type in ("prefill", "decode"):
            rank_ports["disaggregation_bootstrap_port"] = leader_ports["disaggregation_bootstrap_port"]

    for rank, _ in rollout_engines:
        for key in ["port", "nccl_port", "dist_init_addr"]:
            assert key in addr_and_ports[rank], f"Engine {rank} {key} is not set."
        logger.info(f"Ports for engine {rank}: {addr_and_ports[rank]}")

    return addr_and_ports, node_port_cursor
