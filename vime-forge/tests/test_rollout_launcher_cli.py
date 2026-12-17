# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "torchtitan"


@pytest.fixture(scope="module")
def launcher_fixture(tmp_path_factory):
    """Run launcher functions with fixed Bash code and separate arguments."""
    path = tmp_path_factory.mktemp("torchtitan") / "launcher.sh"
    path.write_text(r'''#!/bin/bash

source "$1/common/launcher.sh" || exit
case "$2" in
    derive-mode)
        cli_defaults
        MODE="$3"
        unset EVAL_ON
        cli_derive_mode
        printf '%s|%s|%s|%s|%s\n' "$TRAIN_ENTRY" "$TIS_ON" "$ROLLOUT_FN" "$EVAL_ON" "$ROLLOUT_TRANSPORT"
        ;;
    preflight)
        source "$1/common/default.sh" || exit
        preflight_cli
        ;;
    check-transport)
        # args: MODE then the effective TRAIN_ARGS
        source "$1/common/launcher.sh" || exit
        MODE="$3"; shift 3
        cli_check_transport_args "$@" && echo ok
        ;;
    *)
        exit 2
        ;;
esac
''', encoding="utf-8")
    path.chmod(0o700)
    return path


@pytest.mark.parametrize(
    ("mode", "entry", "tis"),
    [("sync", "train.py", "0"), ("async", "train_async.py", "1"), ("fully-async", "train.py", "1")],
)
def test_launcher_derives_training_entry(mode, entry, tis, launcher_fixture):
    result = subprocess.check_output(
        [str(launcher_fixture), str(SCRIPTS), "derive-mode", mode], text=True, timeout=10
    )
    fa = mode == "fully-async"
    rollout_fn = "vime.rollout.fully_async_rollout.generate_rollout_fully_async" if fa else ""
    transport = "straw" if fa else ""
    eval_default = "off" if fa else "on"
    assert result.strip() == f"{entry}|{tis}|{rollout_fn}|{eval_default}|{transport}"


@pytest.mark.parametrize("name", ["run-qwen3-4B.sh", "run-qwen3-30B-A3B.sh", "run-qwen35.sh"])
def test_launcher_exposes_help(name):
    output = subprocess.check_output([str(SCRIPTS / name), "--help"], cwd=ROOT, text=True, timeout=10)
    assert "--local" in output
    assert "--update-weights-interval" not in (SCRIPTS / name).read_text()



@pytest.mark.parametrize(
    ("slot", "overrides", "diagnostic"),
    [
        (12, {}, ""),
        (13, {}, ""),
        (22, {}, "VIME_RAY_DASHBOARD_AGENT_PORT"),
        (30, {}, "HCCL port region"),
        (36, {}, "RAY_MIN_WORKER_PORT"),
        (13, {"VIME_VLLM_ENGINE_PORT_BASE": "42500"}, ""),
        (13, {"VIME_VLLM_ENGINE_PORT_BASE": "43500"}, "overlap"),
        (13, {"RAY_MIN_WORKER_PORT": "44000", "RAY_MAX_WORKER_PORT": "43999"}, "RAY_MIN_WORKER_PORT"),
    ],
)
def test_launcher_port_preflight(slot, overrides, diagnostic, launcher_fixture):
    env = {**os.environ, "VIME_SLOT": str(slot), **overrides}
    result = subprocess.run(
        [str(launcher_fixture), str(SCRIPTS), "preflight"], env=env, text=True, capture_output=True, timeout=10
    )
    if diagnostic:
        assert result.returncode == 2
        assert diagnostic in result.stderr
    else:
        assert result.returncode == 0, result.stderr



@pytest.mark.parametrize("base_port", [12000, 21000])
def test_engine_port_allocation_stays_inside_slot(monkeypatch, base_port):
    from types import SimpleNamespace

    from vime.backends.vllm_utils import engine_group
    from vime.utils import misc

    monkeypatch.setenv("VIME_VLLM_ENGINE_PORT_BASE", str(base_port))
    monkeypatch.setattr(engine_group.ray, "get", lambda value: value)
    monkeypatch.setattr(misc, "is_port_available", lambda port: port >= base_port + 500)

    def allocate(**kwargs):
        return "127.0.0.1", misc.get_free_port(**kwargs)

    engine = SimpleNamespace(_get_current_node_ip_and_free_port=SimpleNamespace(remote=allocate))
    args = SimpleNamespace(rollout_num_gpus_per_engine=1, num_gpus_per_node=1, vllm_dp_size=1)
    with pytest.raises(RuntimeError, match=rf"{base_port}\.\.{base_port + 499}"):
        # Check the allocator without launching serving actors.
        engine_group._allocate_rollout_engine_addr_and_ports_normal(  # pylint: disable=protected-access
            args=args, rollout_engines=[(0, engine)]
        )


@pytest.mark.parametrize(
    ("connector", "interval", "global_salt", "overrides", "update_weights", "reject"),
    [
        ("AscendStoreConnector", 1, False, {}, True, False),
        ("MooncakeConnectorStoreV1", 0, False, {}, True, True),
        ("MooncakeConnectorStoreV1", 2, False, {}, True, True),
        ("AscendStoreConnector", 0, True, {}, True, False),
        ("AscendStoreConnector", 0, True, {"enable-weight-version-cache-salt": False}, True, True),
        ("AscendStoreConnector", 0, False, {"enable-weight-version-cache-salt": True}, True, False),
        ("AscendStoreConnector", 0, False, {}, False, False),
        ("MooncakeConnectorV1", 0, False, {}, True, False),
        ("MultiConnector", 0, False, {}, True, True),
    ],
)
def test_weight_updates_validate_effective_store_cache_config(
    connector, interval, global_salt, overrides, update_weights, reject
):
    from types import SimpleNamespace

    from vime.backends.vllm_utils.vllm_config import ModelConfig, ServerGroupConfig

    transfer = {"kv_connector": connector}
    if connector == "MultiConnector":
        transfer["kv_connector_extra_config"] = {"connectors": [{"kv_connector": "AscendStoreConnector"}]}
    model = ModelConfig(
        "actor", server_groups=[ServerGroupConfig("regular", 1, overrides=overrides)], update_weights=update_weights
    )
    args = SimpleNamespace(
        hf_checkpoint="test",
        rollout_num_gpus_per_engine=1,
        train_backend="torchtitan",
        flush_cache_interval=interval,
        vllm_kv_transfer_config=transfer,
        vllm_enable_weight_version_cache_salt=global_salt,
    )
    if reject:
        with pytest.raises(ValueError, match="enable-weight-version-cache-salt"):
            model.resolve(args)
    else:
        model.resolve(args)


@pytest.mark.parametrize("salt_enabled", [True, False])
def test_keep_invalidates_only_unsalted_engine(salt_enabled):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vime.backends.vllm_utils.vllm_engine import VLLMEngine

    engine = SimpleNamespace(enable_weight_version_cache_salt=salt_enabled, flush_cache=Mock())
    VLLMEngine.invalidate_unsalted_prefix_cache(engine)
    if salt_enabled:
        engine.flush_cache.assert_not_called()
    else:
        engine.flush_cache.assert_called_once_with(reset_running_requests=False, reset_external=False)


def _check_transport(launcher_fixture, mode, *args):
    return subprocess.run(
        [str(launcher_fixture), str(SCRIPTS), "check-transport", mode, *args],
        text=True,
        capture_output=True,
        timeout=10,
    )


def test_check_transport_accepts_straw_with_dumps(launcher_fixture):
    result = _check_transport(
        launcher_fixture, "fully-async", "--rollout-data-transport", "straw", "--save-debug-rollout-data", "x.pt"
    )
    assert result.returncode == 0 and result.stdout.strip() == "ok"


def test_check_transport_accepts_object_store_without_dumps(launcher_fixture):
    result = _check_transport(launcher_fixture, "fully-async", "--rollout-data-transport", "object-store")
    assert result.returncode == 0 and result.stdout.strip() == "ok"


def test_check_transport_rejects_object_store_override_with_dumps(launcher_fixture):
    result = _check_transport(
        launcher_fixture,
        "fully-async",
        "--rollout-data-transport",
        "straw",
        "--rollout-data-transport",
        "object-store",
        "--save-debug-rollout-data",
        "x.pt",
    )
    assert result.returncode == 2 and "keeps no trajectory dumps" in result.stderr


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_check_transport_ignores_other_modes(launcher_fixture, mode):
    result = _check_transport(launcher_fixture, mode, "--save-debug-rollout-data", "x.pt")
    assert result.returncode == 0 and result.stdout.strip() == "ok"


@pytest.mark.parametrize("offload", [False, True])
def test_rollout_admission_at_training_boundaries(monkeypatch, offload):
    from types import SimpleNamespace

    import train as driver

    calls = []

    class Manager:
        def __getattr__(self, name):
            def call(*args):
                calls.append(name)
                return False if name == "pause_rollout_admission" else None

            return SimpleNamespace(remote=call)

    actor = SimpleNamespace(
        async_train=lambda *args: calls.append("train"),
        update_weights=lambda: calls.append("update_weights"),
        clear_memory=lambda: None,
    )
    monkeypatch.setattr(driver.ray, "get", lambda value: value)
    monkeypatch.setattr(driver, "create_training_models", lambda *args: (actor, None))
    monkeypatch.setattr(driver, "should_run_periodic_action", lambda *args: False)
    for name in ("set_perf_timeline_step", "start_perf_span", "end_perf_span"):
        monkeypatch.setattr(driver.ptl, name, lambda *args: None)
    args = SimpleNamespace(
        release_train=False, offload_rollout=offload, offload_train=offload,
        num_rollout=2, start_rollout_id=0, eval_interval=None, save_interval=None,
        check_weight_update_equal=False, use_critic=False,
    )

    driver.train(args, None, Manager(), None, None)

    if offload:
        assert calls[:4] == ["onload_weights", "update_weights", "onload_kv", "training_ready"]
        assert calls[4:13] == [
            "generate", "pause_rollout_admission", "offload", "train", "training_completed",
            "onload_weights", "update_weights", "onload_kv", "resume_rollout_admission",
        ]
        assert calls[13:] == [
            "generate", "pause_rollout_admission", "offload", "train", "training_completed",
            "onload_weights", "update_weights", "onload_kv",
        ]
    else:
        assert calls == [
            "update_weights", "training_ready",
            "generate", "train", "training_completed", "pause_rollout_admission",
            "update_weights", "resume_rollout_admission",
            "generate", "train", "training_completed", "pause_rollout_admission", "update_weights",
        ]


@pytest.mark.parametrize(("prepared", "interval"), [(False, 0), (True, 0), (True, 1)])
def test_colocated_keep_restores_all_kv_before_resuming(monkeypatch, prepared, interval):
    from types import SimpleNamespace

    from vime.ray import rollout

    calls = []
    keep_kv = prepared and interval == 0

    class Server:
        def __init__(self, name):
            self.name = name

        def offload(self, *, mode=None):
            calls.append(("sleep", self.name, mode))

        def onload_kv(self):
            calls.append(("restore", self.name))

        def resume_retained_requests(self):
            calls.append(("resume", self.name))
            return []

    manager = SimpleNamespace(
        args=SimpleNamespace(flush_cache_interval=interval),
        _training_prepared=prepared,
        health_monitoring_pause=lambda: None,
        servers={"first": Server("first"), "second": Server("second")},
    )
    monkeypatch.setattr(rollout.ray, "get", lambda value: value)
    manager_cls = rollout.RolloutManager.__ray_metadata__.modified_class
    manager_cls.offload(manager)
    manager_cls.onload_kv(manager)

    mode = ("keep" if keep_kv else "abort") if prepared else None
    expected = [
        ("sleep", "first", mode),
        ("sleep", "second", mode),
        ("restore", "first"),
        ("restore", "second"),
    ]
    if keep_kv:
        expected.extend([("resume", "first"), ("resume", "second")])
    assert calls == expected


@pytest.mark.parametrize(
    ("prepared", "current_version", "expected"),
    [(False, 0, {}), (True, 1, {"mode": "keep"}), (True, 2, {"mode": "abort"}), (True, 3, {"mode": "keep"})],
)
def test_colocated_periodic_refresh_uses_next_published_version(prepared, current_version, expected):
    from types import SimpleNamespace

    from vime.ray.rollout import RolloutManager

    calls = []
    manager = SimpleNamespace(
        args=SimpleNamespace(flush_cache_interval=2, update_weight_start_version=0),
        _training_prepared=prepared,
        servers={"default": SimpleNamespace(offload=lambda **kwargs: calls.append(kwargs))},
        health_monitoring_pause=lambda: None,
        get_weight_version=lambda: current_version,
    )
    RolloutManager.__ray_metadata__.modified_class.offload(manager)
    assert calls == [expected]


@pytest.mark.parametrize(
    ("mode", "level", "sleep_mode"), [(None, 2, "keep"), ("keep", 3, "keep"), ("abort", 2, "abort")]
)
@pytest.mark.parametrize("store_roles", [(), ("prefill",), ("prefill", "decode")])
def test_pd_offload_sleeps_decode_before_prefill(monkeypatch, mode, level, sleep_mode, store_roles):
    from types import SimpleNamespace

    from vime.backends.vllm_utils import engine_group

    calls = []

    def group(name, role):
        def offload(level, *, mode):
            calls.append((name, level, mode))
            return [name]

        return SimpleNamespace(
            worker_type=role,
            args=SimpleNamespace(vllm_kv_transfer_config=None),
            vllm_overrides=(
                {"kv_transfer_config": {"kv_connector": "AscendStoreConnector"}}
                if role in store_roles
                else {}
            ),
            needs_offload=True,
            offload=offload,
            engines=[SimpleNamespace(
                pause_generation=SimpleNamespace(remote=lambda *, mode: ("pause", name, mode)),
                drain_kv_transfer=SimpleNamespace(remote=lambda: ("drain", name)),
            )],
        )

    monkeypatch.setattr(engine_group.ray, "get", lambda refs: calls.append(tuple(refs)))
    group_roles = [("prefill", "prefill"), ("prefill_b", "prefill"), ("decode", "decode")]
    engine_group.RolloutServer([group(name, role) for name, role in group_roles]).offload(mode=mode)
    expected = []
    if mode == "abort":
        expected.append((("pause", "prefill", "wait"), ("pause", "prefill_b", "wait")))
    store_engines = [name for name, role in group_roles if role in store_roles]
    if mode in ("keep", "abort") and store_engines:
        to_pause = store_engines if mode == "keep" else [name for name in store_engines if name == "decode"]
        if to_pause:
            expected.append(tuple(("pause", name, "keep") for name in to_pause))
        expected.append(tuple(("drain", name) for name in store_engines))
    assert calls == expected + [
        ("decode", level, sleep_mode),
        ("decode",),
        ("prefill", level, sleep_mode),
        ("prefill_b", level, sleep_mode),
        ("prefill", "prefill_b"),
    ]


@pytest.mark.parametrize("slot_base", [None, 12000, 14600])
@pytest.mark.parametrize("two_nodes", [False, True])
def test_pd_ports_are_reserved_only_for_started_ranks(monkeypatch, two_nodes, slot_base):
    from types import SimpleNamespace

    from vime.backends.vllm_utils import engine_group

    if slot_base is None:
        monkeypatch.delenv("VIME_VLLM_ENGINE_PORT_BASE", raising=False)
    else:
        monkeypatch.setenv("VIME_VLLM_ENGINE_PORT_BASE", str(slot_base))
    base_port = slot_base if slot_base is not None else 15000
    monkeypatch.setattr(engine_group.ray, "get", lambda value: value)

    def engine(host):
        def allocate(start_port=10000, consecutive=1, *, end_port=65535):
            assert start_port + consecutive - 1 <= end_port
            return host, start_port

        return SimpleNamespace(_get_current_node_ip_and_free_port=SimpleNamespace(remote=allocate))

    a, b = engine("10.0.0.1"), engine("10.0.0.2")
    args = SimpleNamespace(rollout_num_gpus_per_engine=1, num_gpus_per_node=8, vllm_dp_size=1)
    allocate = engine_group._allocate_rollout_engine_addr_and_ports_normal
    prefill, cursors = allocate(args=args, rollout_engines=[(0, a), (1, a)], worker_type="prefill")
    assert cursors == {"10.0.0.1": base_port + 68}
    decode, cursors = allocate(
        args=args, rollout_engines=[(2, a), (3, b if two_nodes else a)], worker_type="decode",
        rank_offset=2, port_cursors=cursors,
    )
    assert set(prefill) == {0, 1}
    assert set(decode) == {2, 3}
    if two_nodes:
        assert cursors == {"10.0.0.1": base_port + 102, "10.0.0.2": base_port + 34}
    else:
        assert cursors == {"10.0.0.1": base_port + 136}
    replacement, cursors = allocate(
        args=args, rollout_engines=[(3, a)], worker_type="decode", rank_offset=2, port_cursors=cursors,
    )
    assert set(replacement) == {3}
    assert cursors["10.0.0.1"] == base_port + (136 if two_nodes else 170)
    joined, _ = allocate(
        args=args, rollout_engines=[(8, a), (9, b)], worker_type="prefill", rank_offset=8, num_gpus_per_engine=16,
    )
    assert joined[8]["dist_init_addr"] == joined[9]["dist_init_addr"]
    assert joined[8]["disaggregation_bootstrap_port"] == joined[9]["disaggregation_bootstrap_port"]


@pytest.mark.parametrize(
    ("offset", "worker_type", "interval", "salt", "reject"),
    [
        (0, "regular", 0, False, True),
        (0, "regular", 2, True, False),
        (0, "regular", 1, False, False),
        (1, "regular", 0, False, False),
        (0, "prefill", 0, False, True),
    ],
)
def test_only_offloaded_keep_groups_require_kv_salt(monkeypatch, offset, worker_type, interval, salt, reject):
    from types import SimpleNamespace

    from vime.backends.vllm_utils.engine_group import ServerGroupPlacement
    from vime.backends.vllm_utils.vllm_config import ServerGroupConfig
    from vime.utils import accelerator

    monkeypatch.setattr(accelerator, "resource_name", lambda: "NPU")
    args = SimpleNamespace(
        num_gpus_per_node=8, offload_rollout=True, flush_cache_interval=interval, hf_checkpoint="model"
    )
    placement = ServerGroupPlacement(args, None, offset, 1, update_weights=True)
    overrides = {"enable-weight-version-cache-salt": salt}
    if worker_type == "regular":
        overrides["kv-transfer-config"] = {"kv_connector": "MooncakeConnectorV1"}
    group = ServerGroupConfig(worker_type, 1, num_gpus_per_engine=1, overrides=overrides)
    if reject:
        with pytest.raises(ValueError, match="enable-weight-version-cache-salt"):
            placement.create(group, None, None)
    else:
        placement.create(group, None, None)



def test_colocated_flush_every_update_drains_prefill_before_abort_sleep(monkeypatch):
    from types import SimpleNamespace

    from vime.backends.vllm_utils import engine_group
    from vime.ray import rollout

    events = []

    def group(kind, transfer=None):
        return engine_group.ServerGroup(
            args=SimpleNamespace(num_gpus_per_node=8),
            pg=None,
            all_engines=[SimpleNamespace(
                pause_generation=SimpleNamespace(remote=lambda *, mode: events.append(("pause", kind, mode))),
                drain_kv_transfer=SimpleNamespace(remote=lambda: events.append(("drain", kind))),
                release_memory_occupation=SimpleNamespace(
                    remote=lambda *, level, mode: events.append(("sleep", kind, level, mode))
                ),
            )],
            num_gpus_per_engine=1,
            num_new_engines=0,
            worker_type=kind,
            vllm_overrides={"kv_transfer_config": transfer},
            needs_offload=True,
        )

    prefill = group("prefill", {"kv_connector": "AscendStoreConnector"})
    decode = group("decode")
    manager = SimpleNamespace(
        args=SimpleNamespace(flush_cache_interval=1),
        _training_prepared=True,
        health_monitoring_pause=lambda: None,
        servers={"model": engine_group.RolloutServer([prefill, decode])},
    )
    monkeypatch.setattr(rollout.ray, "get", lambda value: value)
    rollout.RolloutManager.__ray_metadata__.modified_class.offload(manager)
    assert events == [
        ("pause", "prefill", "wait"),
        ("drain", "prefill"),
        ("sleep", "decode", 2, "abort"),
        ("sleep", "prefill", 2, "abort"),
    ]
