# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Transport regression adapted from vime main's test_rollout_straw_transport.py."""

import pickle
from types import SimpleNamespace

import pytest
import torch

from vime.data.transport import DiskPayloadRef


@pytest.fixture
def args(tmp_path):
    return SimpleNamespace(
        rollout_data_transport="straw", rollout_data_dir=str(tmp_path), rollout_sample_filter_path=None, save=None
    )



@pytest.mark.parametrize("transport", ["object-store", "nixl", "straw"])
def test_train_partitions_preserve_top_p_and_multimodal(args, monkeypatch, transport):
    from vime.data import batch_builder as rollout
    from vime.utils.data import process_rollout_data

    args.rollout_data_transport = transport
    if transport != "straw":
        args.rollout_data_dir = None
    manager = rollout.BatchBuilder(
        SimpleNamespace(
            **vars(args),
            global_batch_size=2,
            use_dynamic_batch_size=True,
            custom_reward_post_process_path=None,
            custom_convert_samples_to_train_data_path=None,
        )
    )
    manager.rollout_id = 0
    manager.train_parallel_config = {
        "dp_size": 2,
        "cp_size": 1,
        "vpp_size": 1,
        "microbatch_group_size_per_vp_stage": 1,
    }
    monkeypatch.setattr(rollout, "build_dp_schedule", lambda *a, **kw: ([[1], [0]], [[[0]], [[0]]], [1], [2]))
    sent = []

    def put(value, **kwargs):
        if transport == "straw":
            assert isinstance(value, DiskPayloadRef)
            assert len(pickle.dumps(value)) < 2048
        else:
            assert isinstance(value, dict)
            assert kwargs == ({"_tensor_transport": "nixl"} if transport == "nixl" else {})
        sent.append(value)
        return value

    monkeypatch.setattr(rollout.ray, "put", put)
    monkeypatch.setattr(rollout.ray, "get", lambda value: value)
    refs = manager.split_by_dp(
        dict(
            tokens=[[10, 11], [20, 21, 22]],
            rollout_ids=[0, 1],
            response_lengths=[1, 2],
            loss_masks=[[1], [0, 1]],
            rollout_top_p_token_ids=[[11], [21, 22]],
            rollout_top_p_token_offsets=[[0, 1], [0, 1, 2]],
            rollout_top_p_log_probs=[[-0.2], [-0.3, -0.4]],
            rollout_log_probs=[[-0.2], [-0.3, -0.4]],
            raw_reward=[1.0, 2.0],
            rewards=[-1.0, 1.0],
            multimodal_train_inputs=[None, {"pixel_values": torch.ones(3, 20, 20)}],
        )
    )
    assert len(sent) == 2
    batch = process_rollout_data(refs, 0, 2)
    assert batch["tokens"][0].tolist() == [20, 21, 22]
    assert batch["loss_masks"][0].tolist() == [0, 1]
    assert batch["total_lengths"] == [3]
    assert batch["local_raw_reward"] == [2.0]
    assert batch["rollout_top_p_token_offsets"][0].tolist() == [0, 1, 2]
    torch.testing.assert_close(batch["rollout_top_p_log_probs"][0], torch.tensor([-0.3, -0.4]))
    assert batch["multimodal_train_inputs"][0]["pixel_values"].shape == (3, 20, 20)



@pytest.mark.parametrize("transport", ["object-store", "nixl", "straw"])
def test_ghost_padding_is_recomputed_for_a_new_dp_layout(args, monkeypatch, transport):
    from vime.data import batch_builder
    from vime.data.transport import pack_rollout_payload

    args.rollout_data_transport = transport
    args.global_batch_size = 1
    args.use_dynamic_batch_size = True
    args.max_tokens_per_gpu = 8
    args.balance_by_flops = args.balance_data = False
    args.custom_reward_post_process_path = args.custom_convert_samples_to_train_data_path = None
    builder = batch_builder.BatchBuilder(args)
    monkeypatch.setattr(batch_builder.ray, "put", lambda value, **kwargs: value)
    data = {
        "tokens": [[7] * 8 for _ in range(3)],
        "total_lengths": [8, 8, 8],
        "rollout_ids": [1, 1, 1],
        "response_lengths": [2, 2, 2],
        "loss_masks": [torch.ones(2, dtype=torch.int32) for _ in range(3)],
        "sample_indices": [0, 1, 2],
        "raw_reward": [0.0, 1.0, 0.5],
    }
    conversion = pack_rollout_payload(data, args, 0)

    for dp_size in (4, 3, 5):
        builder.train_parallel_config = {
            "dp_size": dp_size,
            "cp_size": 1,
            "vpp_size": 1,
            "microbatch_group_size_per_vp_stage": 1,
        }
        batches = [box.inner for box in builder.split_by_dp(conversion)]
        if transport == "straw":
            batches = [batch.load() for batch in batches]
        assert len(batches) == dp_size
        assert sorted(batch["sample_indices"][0] for batch in batches) == list(range(3 - dp_size, 3))
        for batch in batches:
            assert batch["num_microbatches"] == [1]
            assert batch.get("num_ghost_samples", 0) == dp_size - 3
            assert len(batch["raw_reward"]) == len(batch["total_lengths"]) == dp_size
            expected_mask = [0, 0] if batch["sample_indices"][0] < 0 else [1, 1]
            assert batch["loss_masks"][0].tolist() == expected_mask

    assert data["sample_indices"] == [0, 1, 2]
    assert [mask.tolist() for mask in data["loss_masks"]] == [[1, 1]] * 3


def test_shared_storage_probe_reports_missing_mount(args, monkeypatch):
    from vime.data import transport as rollout_transport

    monkeypatch.setattr(rollout_transport.ray, "nodes", lambda: [])

    def fail(*a, **kw):
        raise FileNotFoundError("node cannot see shared file")

    monkeypatch.setattr(rollout_transport.ray, "get", fail)
    with pytest.raises(RuntimeError, match="All rollout/training nodes must share the run"):
        rollout_transport.check_rollout_storage(args)




def test_retired_worker_recovers_undelivered_straw_result(args, monkeypatch):
    import ray
    from straw.errors import StaleAttempt

    from vime.data.data_source import RolloutDataSource
    from vime.data.queue_data_source import QueueDataSource, RolloutQueueController
    from vime.data.transport import pack_rollout_group
    from vime.rollout.base_types import iter_samples
    from vime.rollout.filter_hub.base_types import DynamicFilterOutput
    from vime.rollout.fully_async_distributed import DistributedRollout, RolloutScheduler
    from vime.utils.data import Dataset
    from vime.utils.types import Sample

    args.n_samples_per_prompt = 2
    args.rollout_seed = 31
    args.rollout_shuffle = False
    args.buffer_filter_path = None

    def init(source, config):
        source.args, source.metadata = config, {}
        source.sample_offset = source.epoch_id = source.sample_group_index = source.sample_index = 0
        source.dataset = Dataset.__new__(Dataset)
        source.dataset.origin_samples = source.dataset.samples = [Sample(prompt=str(i)) for i in range(7)]
        source.dataset.seed = 31
        source.dataset.epoch_id = 0

    class LocalHandle:
        def __init__(self, controller):
            self._controller = controller

        def __getattr__(self, name):
            return SimpleNamespace(remote=getattr(self._controller, name))

    monkeypatch.setattr(RolloutDataSource, "__init__", init)
    monkeypatch.setattr(ray, "get", lambda ref, **_: ref)
    monkeypatch.setattr(ray, "kill", lambda *_args, **_kwargs: None)

    controller = RolloutQueueController(args)
    handle = LocalHandle(controller)
    source = QueueDataSource(args, controller=handle, reader_generation="test")
    reader = source.reader_config("fully_async_0").open()
    args.rollout_batch_size = 1
    try:
        delivered, lost, incomplete = reader.get_samples(3)
        packed = []
        for group in (delivered, lost):
            for sample in iter_samples(group):
                sample.tokens, sample.response_length = [1, 2], 1
                sample.reward, sample.status = 1.0, Sample.Status.COMPLETED
            packed.append(pack_rollout_group(group, args, 0, controller=handle))

        scheduler = DistributedRollout.__new__(DistributedRollout)
        RolloutScheduler.__init__(scheduler, args, [object(), object()], [1, 1], controller=handle)
        scheduler.reader_ids = [reader.reader_id, "survivor"]
        scheduler.ready.append((packed[0], DynamicFilterOutput(keep=True)))
        # Inject a lost reply at the retirement boundary without starting a Ray worker.
        scheduler._retire_worker(0, "lost reply")  # pylint: disable=protected-access

        assert [group.receipt.position for group, _ in scheduler.ready] == [
            group.receipt.position for group in packed
        ]
        # The incomplete sample carries the lease of the task that must be requeued.
        task_id = incomplete[0]._queue_lease["task_id"]  # pylint: disable=protected-access
        assert controller.status(task_id)["state"] == "pending"
        with pytest.raises(StaleAttempt):
            controller.take(reader.reader_id, 1)
    finally:
        reader.close()
        source.close()
        controller.close()
