# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call


BACKEND = Path(__file__).resolve().parents[2] / "vime-forge/vime/backends/torchtitan_utils"
MAIN = ["layers.0.weight", "embed.weight", "head.weight"]
DRAFT = [
    "embed.weight", "head.weight",
    "mtp.0.e_proj.weight", "mtp.0.e_proj.weight_scale",
    "mtp.0.h_proj.weight", "mtp.0.h_proj.weight_scale",
]


def _load(path, scope, *names):
    """Load production definitions without importing the NPU and Ray runtimes."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    exec(compile(tree, str(path), "exec"), scope)


class MTPWeightTransferTests(unittest.TestCase):
    def setUp(self):
        def broadcast(group_name, group, version, engines, named_tensors):
            self.engine.broadcast([name for name, _ in named_tensors])

        self.engine = Mock()
        self.broadcast = Mock(side_effect=broadcast)
        self.ray = Mock()
        self.ray.get.side_effect = lambda refs: refs
        tensor = SimpleNamespace(numel=lambda: 1, element_size=lambda: 2)
        scope = dict(
            torch=SimpleNamespace(no_grad=lambda: lambda fn: fn, cuda=Mock()),
            dist=Mock(get_rank=lambda: 0), get_gloo_group=lambda: None,
            ray=self.ray, _broadcast=self.broadcast,
            DTensor=(), nn=SimpleNamespace(Parameter=()),
            quantize_and_gather_weight=lambda param, device, wrapper: (tensor, tensor),
        )
        _load(BACKEND.parents[1] / "utils/weight_sync.py", scope, "should_flush_cache")
        weights = BACKEND / "update_weight"
        _load(weights / "weight_quantization.py", scope, "iter_named_tensors")
        _load(weights / "common.py", scope, "mtp_main_weight", "mtp_draft_weight",
              "get_hf_per_tensor", "_get_ep_group", "_get_export_tensors")
        _load(weights / "update_weight_from_distributed.py", scope, "UpdateWeightFromDistributed")

        params = dict.fromkeys(MAIN, tensor)
        for proj in ("e_proj", "h_proj"):
            params[f"mtp.0.{proj}.weight"] = SimpleNamespace(to_inference_weight=Mock())
        export = scope["get_hf_per_tensor"]([], None, "npu", raw_params=params)
        self.factory = Mock(wraps=export)
        args = SimpleNamespace(vllm_speculative_config={"method": "mtp"}, update_weight_buffer_size=128, flush_cache_interval=0)
        self.updater = scope["UpdateWeightFromDistributed"](args, self.factory, num_mtp_layers=1)
        self.updater.rollout_engines = [self.engine]
        self.updater.non_prefill_engines = [self.engine]
        self.updater.rollout_engine_lock = Mock()
        self.updater.rollout_engine_lock.acquire.remote.return_value = True

    def test_main_then_draft_share_embedding_and_head(self):
        self.updater.update_weights()
        self.assertEqual(self.engine.mock_calls, [
            call.pause_generation.remote(mode="abort"),
            call.flush_cache.remote(),
            call.start_weight_update.remote(),
            call.broadcast(MAIN),
            call.finish_weight_update.remote(weight_version=None),
            call.start_draft_weight_update.remote(),
            call.broadcast(DRAFT),
            call.finish_weight_update.remote(weight_version="1"),
            call.continue_generation.remote(),
        ])

    def test_without_speculative_rollout_only_sends_main(self):
        self.updater.args.vllm_speculative_config = None
        self.updater.update_weights()
        self.engine.broadcast.assert_called_once_with(MAIN)
        self.engine.start_draft_weight_update.remote.assert_not_called()

    def test_non_mtp_uses_unfiltered_export_once(self):
        self.updater.num_mtp_layers = 0
        self.updater.update_weights()
        self.factory.assert_called_once_with()
        self.engine.finish_weight_update.remote.assert_called_once_with(weight_version="1")
        self.engine.start_draft_weight_update.remote.assert_not_called()

    def test_preserved_cache_publishes_version_only_after_draft(self):
        self.updater.weight_version = 1
        self.updater.update_weights()
        self.engine.pause_generation.remote.assert_called_once_with(mode="in_place")
        self.engine.invalidate_unsalted_prefix_cache.remote.assert_called_once_with()
        self.engine.flush_cache.remote.assert_not_called()
        self.assertEqual(self.engine.finish_weight_update.remote.call_args_list, [
            call(weight_version=None), call(weight_version="2"),
        ])

    def test_non_source_participates_in_both_exports_without_broadcast(self):
        self.updater._is_src = False
        self.updater.update_weights()
        self.assertEqual(self.factory.call_count, 2)
        self.broadcast.assert_not_called()
        self.assertEqual(self.engine.mock_calls, [])

    def test_failed_draft_does_not_publish_version_or_resume(self):
        self.broadcast.side_effect = [None, RuntimeError("draft failed")]
        with self.assertRaisesRegex(RuntimeError, "draft failed"):
            self.updater.update_weights()
        self.engine.finish_weight_update.remote.assert_called_once_with(weight_version=None)
        self.engine.continue_generation.remote.assert_not_called()

    def test_broadcast_error_releases_lock(self):
        self.broadcast.side_effect = RuntimeError("broadcast failed")
        with self.assertRaisesRegex(RuntimeError, "broadcast failed"):
            self.updater.update_weights()
        self.engine.start_draft_weight_update.remote.assert_not_called()
        self.engine.continue_generation.remote.assert_not_called()
        self.updater.rollout_engine_lock.release.remote.assert_called_once_with()

    def test_remote_error_releases_lock(self):
        # Acquire succeeds, waiting for the broadcast fails, release succeeds.
        self.ray.get.side_effect = [True, RuntimeError("remote failed"), None]
        with self.assertRaisesRegex(RuntimeError, "remote failed"):
            self.updater._flush([])
        self.broadcast.assert_called_once()
        self.updater.rollout_engine_lock.release.remote.assert_called_once_with()

    def test_colocated_sync_rejects_mtp_training_or_rollout(self):
        scope = {}
        _load(BACKEND / "arguments.py", scope, "validate_colocated_weight_sync")
        for args in (dict(enable_mtp_training=True), dict(vllm_speculative_config={"method": "mtp"})):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "--colocate.*MTP"):
                scope["validate_colocated_weight_sync"](SimpleNamespace(**args))


if __name__ == "__main__":
    unittest.main()
