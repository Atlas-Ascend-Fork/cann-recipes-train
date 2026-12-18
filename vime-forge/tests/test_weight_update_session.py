# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the TorchTitan IPC reload session."""

import sys
from collections import defaultdict
from contextlib import contextmanager
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

NUM_GPUS = 0


@pytest.fixture
def weight_package(monkeypatch):
    root_package = "staged_torch_weights_under_test"
    package = f"{root_package}.update_weight"
    source = Path(__file__).resolve().parents[1] / "vime/backends/torchtitan_utils/update_weight"
    root = ModuleType(root_package)
    root.__path__ = [str(source.parent)]
    monkeypatch.setitem(sys.modules, root_package, root)
    parent = ModuleType(package)
    parent.__path__ = [str(source)]
    parent.__spec__ = ModuleSpec(package, loader=None, is_package=True)
    monkeypatch.setitem(sys.modules, package, parent)
    return package, source


@pytest.fixture
def weight_update(weight_package):
    # Resolve relative imports without running TorchTitan's NPU package initializer.
    package, source = weight_package
    spec = spec_from_file_location(
        f"{package}.update_weight_from_tensor", source / "update_weight_from_tensor.py"
    )
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("buffer_bytes", "bucket_count"), [(4, 9), (16, 3), (64, 1)])
@pytest.mark.parametrize(
    ("interval", "prior_version", "expected_cache_events"),
    [
        (0, 0, [("pause", "abort"), "flush"]),
        (0, 1, [("pause", "in_place"), "invalidate_unsalted"]),
        (1, 1, [("pause", "abort"), "flush"]),
        (3, 2, [("pause", "in_place"), "invalidate_unsalted"]),
        (3, 3, [("pause", "abort"), "flush"]),
    ],
)
def test_complete_weight_update_uses_one_reload_session(
    monkeypatch, weight_update, buffer_bytes, bucket_count, interval, prior_version, expected_cache_events
):
    events = []
    tensors = [(f"layer.part_{i}", torch.tensor([float(i)])) for i in range(9)]
    pending = {}
    published = {}

    def start():
        events.append("start")
        pending.clear()

    def finish(*, weight_version):
        events.append(("finish", weight_version))
        assert set(pending) == {name for name, _ in tensors}
        published.update(pending)

    engine = SimpleNamespace(
        init_weight_transfer_engine=SimpleNamespace(remote=lambda info: events.append(info)),
        pause_generation=SimpleNamespace(remote=lambda *, mode: events.append(("pause", mode))),
        flush_cache=SimpleNamespace(remote=lambda: events.append("flush")),
        invalidate_unsalted_prefix_cache=SimpleNamespace(remote=lambda: events.append("invalidate_unsalted")),
        start_weight_update=SimpleNamespace(remote=start),
        finish_weight_update=SimpleNamespace(remote=finish),
        continue_generation=SimpleNamespace(remote=lambda: events.append("continue")),
    )
    group = object()
    monkeypatch.setattr(
        weight_update,
        "dist",
        SimpleNamespace(get_rank=lambda: 0, barrier=lambda *, group: None, new_group=lambda **_: group),
    )
    monkeypatch.setattr(weight_update, "get_gloo_group", lambda: group)
    monkeypatch.setattr(weight_update, "ray", SimpleNamespace(get=lambda value: value))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)

    # Stub accelerator discovery and group creation so the test can use CPU tensors.
    monkeypatch.setattr(weight_update.accelerator, "device_type", lambda: "npu")
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    settings = SimpleNamespace(
        offload_train=False,
        offload_rollout=False,
        update_weight_buffer_size=buffer_bytes,
        flush_cache_interval=interval,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
    )
    updater = weight_update.UpdateWeightFromTensor(settings, lambda: iter(tensors))
    updater.weight_version = prior_version
    updater.connect_rollout_engines([engine], None, engine_gpu_counts=[1], engine_gpu_offsets=[0])

    def send(bucket):
        events.append("send")
        pending.update((name, tensor.clone()) for name, tensor in bucket)

    monkeypatch.setattr(updater, "_send_bucket", send)
    updater.update_weights()

    expected_events = [
        {"init_info": {}},
        *expected_cache_events,
        "start",
        *(["send"] * bucket_count),
        ("finish", str(prior_version + 1)),
        "continue",
    ]
    assert events == expected_events
    for name, expected in tensors:
        torch.testing.assert_close(published[name], expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))


@pytest.mark.parametrize("prefix", ["model.layers", "layers", "mtp"])
def test_packed_ipc_keeps_layer_order_and_bounds_buckets(weight_update, prefix):
    tensors = [
        (f"{prefix}.{layer}.{param}", torch.zeros(size, dtype=torch.uint8))
        for layer, param, size in [
            (0, "attn.a", 3), (0, "ffn.b", 3), (0, "ffn.c", 7), (1, "attn.a", 2), (2, "attn.a", 2)
        ]
    ]
    batches = list(weight_update._iter_weight_buckets(iter(tensors), 6, by_layer=True))
    assert [[name for name, _ in batch] for batch in batches] == [
        [f"{prefix}.0.attn.a", f"{prefix}.0.ffn.b"],
        [f"{prefix}.0.ffn.c"],
        [f"{prefix}.1.attn.a"],
        [f"{prefix}.2.attn.a"],
    ]


@pytest.fixture
def weight_common(weight_package, monkeypatch):
    package, source = weight_package
    spec = spec_from_file_location(f"{package}.common", source / "common.py")
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    return module


def test_cpu_snapshot_keeps_source_values_and_hf_order(weight_common):
    module = weight_common
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False) for _ in range(2)])
    snapshot = module.CpuWeightSnapshot(
        [model], SimpleNamespace(to_hf=lambda chunk: {f"model.{k}": v for k, v in chunk.items()}),
    )
    snapshot.capture()
    original = [layer.weight.detach().clone() for layer in model.layers]
    for layer in model.layers:
        layer.weight.detach().zero_()
    factory = module.get_hf_per_tensor([model], None, torch.device("cpu"), cpu_snapshot=snapshot)
    weights = list(factory())
    assert [name for name, _ in weights] == ["model.layers.0.weight", "model.layers.1.weight"]
    for (_, value), expected in zip(weights, original, strict=True):
        torch.testing.assert_close(value, expected)



def test_cpu_snapshot_shares_unconverted_weights_with_training_restore(weight_common):
    model = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    original = torch.tensor([[1.00000003, 2.0], [3.0, 4.0]], dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(original)
    conversions = []

    def to_hf(chunk):
        conversions.append(True)
        return {f"hf.{key}": value for key, value in chunk.items()}

    snapshot = weight_common.CpuWeightSnapshot(
        [model], SimpleNamespace(to_hf=to_hf), fsdp_param_dtypes={id(model.weight): torch.float32},
    )
    snapshot.capture()
    assert conversions == []
    with torch.no_grad():
        model.weight.zero_()

    factory = weight_common.get_hf_per_tensor([model], None, torch.device("cpu"), cpu_snapshot=snapshot)
    ((name, exported),) = factory()
    assert name == "hf.weight"
    torch.testing.assert_close(exported, original.float())
    torch.testing.assert_close(model.weight, torch.zeros_like(original))

    snapshot.restore()
    torch.testing.assert_close(model.weight, original, rtol=0, atol=0)


def test_cpu_snapshot_restores_local_dtensor_layout(weight_common, tmp_path):
    from torch.distributed import destroy_process_group, init_process_group
    from torch.distributed.tensor import DTensor, Shard, init_device_mesh

    init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,))
        local = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        weight = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        shard = weight_common._CpuWeightShard(weight, local.clone())
        local.zero_()

        rebuilt = shard.materialize("cpu")
        assert rebuilt.device_mesh == mesh
        assert rebuilt.placements == (Shard(0),)
        torch.testing.assert_close(rebuilt.full_tensor(), torch.arange(6, dtype=torch.float32).reshape(2, 3))
    finally:
        destroy_process_group()


def test_cpu_packed_update_uses_one_reload_session(weight_update, monkeypatch):
    events = []
    weights = [
        ("layers.0.attn.weight", torch.zeros(2, dtype=torch.uint8)),
        ("layers.0.ffn.weight", torch.zeros(2, dtype=torch.uint8)),
        ("layers.1.attn.weight", torch.zeros(2, dtype=torch.uint8)),
    ]
    engine = SimpleNamespace(
        init_weight_transfer_engine=SimpleNamespace(remote=lambda info: events.append(info)),
        start_weight_update=SimpleNamespace(remote=lambda: events.append("start")),
        finish_weight_update=SimpleNamespace(remote=lambda **info: events.append(info)),
    )
    group = object()
    monkeypatch.setattr(
        weight_update,
        "dist",
        SimpleNamespace(get_rank=lambda: 0, barrier=lambda **_: None, new_group=lambda **_: group),
    )
    monkeypatch.setattr(weight_update, "ray", SimpleNamespace(get=lambda value: value))
    monkeypatch.setattr(weight_update, "get_gloo_group", lambda: group)
    monkeypatch.setattr(weight_update.accelerator, "device_type", lambda: "npu")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(synchronize=lambda: None), raising=False)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    settings = SimpleNamespace(
        offload_train=True,
        offload_rollout=True,
        update_weight_buffer_size=8,
        actor_num_nodes=1,
        actor_num_gpus_per_node=1,
    )

    exporter = SimpleNamespace(close=lambda: events.append("close VMM"))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.distributed.weight_transfer.vmm_ipc",
        SimpleNamespace(VmmWeightExporter=lambda: exporter),
    )
    updater = weight_update.UpdateWeightFromTensor(settings, lambda: iter(weights))

    def send_bucket(bucket, *, vmm_exporter):
        assert vmm_exporter is exporter
        events.append([name for name, _ in bucket])

    monkeypatch.setattr(updater, "_send_bucket", send_bucket)
    updater.connect_rollout_engines([engine], None, engine_gpu_counts=[1], engine_gpu_offsets=[0])
    updater.update_weights()

    assert events == [
        {"init_info": {"packed": True}},
        "start",
        ["layers.0.attn.weight", "layers.0.ffn.weight"],
        ["layers.1.attn.weight"],
        {"weight_version": "1"},
        "close VMM",
    ]


@pytest.fixture
def optimizer_memory():
    source = Path(__file__).resolve().parents[1] / "vime/backends/torchtitan_utils/optimizer_memory.py"
    spec = spec_from_file_location("optimizer_memory_under_test", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("optimizer_type", [torch.optim.Adam, torch.optim.AdamW])
def test_plain_optimizer_creates_state_inside_tms_region(optimizer_memory, optimizer_type, monkeypatch):
    active = False
    regions = []

    @contextmanager
    def region(*, tag, enable_cpu_backup):
        nonlocal active
        assert not active
        active = True
        regions.append((tag, enable_cpu_backup))
        try:
            yield
        finally:
            active = False

    p = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    reference_p = torch.nn.Parameter(p.detach().clone())
    optim = optimizer_type([p], lr=0.01, foreach=True)
    reference = optimizer_type([reference_p], lr=0.01, foreach=True)
    init = optim._init_group

    def check_init(group, *args, **kwargs):
        assert active == any(
            param.grad is not None and not optim.state.get(param) for param in group["params"]
        )
        return init(group, *args, **kwargs)

    monkeypatch.setattr(optim, "_init_group", check_init)
    optimizer_memory.track_optimizer_state_in_tms([optim], region)
    for _ in range(2):
        p.grad = reference_p.grad = torch.tensor([0.2, -0.5])
        optim.step()
        reference.step()
    assert regions == [("training", True)]
    torch.testing.assert_close(p, reference_p, rtol=0, atol=0)
    for name in ("step", "exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(optim.state[p][name], reference.state[reference_p][name], rtol=0, atol=0)



def test_optimizer_tms_leaves_novaswap_adamw_alone(optimizer_memory):
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
    optimizer._torchtitan_npu_checkpoint_locations = {}
    original = optimizer._init_group

    def unexpected_region(**kwargs):
        pytest.fail("NovaSwap should manage its own state")

    optimizer_memory.track_optimizer_state_in_tms([optimizer], unexpected_region)
    assert optimizer._init_group == original
    optimizer.param_groups[0]["params"][0].grad = torch.ones(1)
    optimizer.step()


def test_plain_muon_creates_momentum_inside_tms(optimizer_memory, monkeypatch):
    muon = pytest.importorskip("torchtitan.distributed.flex_shard.dist_muon")
    optimizer = muon.DistMuon.__new__(muon.DistMuon)
    optimizer.state = defaultdict(dict)
    layout = SimpleNamespace(param=torch.nn.Parameter(torch.ones(2)))
    active = False
    regions = []

    @contextmanager
    def region(*, tag, enable_cpu_backup):
        nonlocal active
        active = True
        regions.append((tag, enable_cpu_backup))
        try:
            yield
        finally:
            active = False

    momentum = optimizer._momentum

    def check_momentum(layout, grad):
        assert active == ("momentum_buffer" not in optimizer.state[layout.param])
        return momentum(layout, grad)

    monkeypatch.setattr(optimizer, "_momentum", check_momentum)
    optimizer_memory.track_optimizer_state_in_tms([optimizer], region)
    grad = torch.ones(2)
    assert optimizer._momentum(layout, grad) is optimizer._momentum(layout, grad)
    assert regions == [("training", True)]


def test_ipc_reconnect_initializes_only_replaced_engines(weight_update, monkeypatch):
    events = []

    def engine(name):
        return SimpleNamespace(
            init_weight_transfer_engine=SimpleNamespace(remote=lambda info: events.append((name, info)))
        )

    monkeypatch.setattr(weight_update.accelerator, "device_type", lambda: "npu")
    monkeypatch.setattr(weight_update, "dist", SimpleNamespace(get_rank=lambda: 0, new_group=lambda **_: object()))
    monkeypatch.setattr(weight_update, "ray", SimpleNamespace(get=lambda refs: refs))
    settings = SimpleNamespace(offload_train=False, actor_num_nodes=1, actor_num_gpus_per_node=2)
    updater = weight_update.UpdateWeightFromTensor(settings, iter)
    stable, failed, replacement = engine("stable"), engine("failed"), engine("replacement")
    topology = dict(engine_gpu_counts=[1, 1], engine_gpu_offsets=[0, 1])
    updater.connect_rollout_engines([stable, failed], None, **topology)
    updater.connect_rollout_engines([stable, replacement], None, **topology)
    assert [name for name, _ in events] == ["stable", "failed", "replacement"]
