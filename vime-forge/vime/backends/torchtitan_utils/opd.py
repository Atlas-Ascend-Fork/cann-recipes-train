#!/bin/bash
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

"""Contracts for local, sampled-token on-policy distillation.

This module does not import Ray, Megatron or TorchTitan so its probability and
state-management contracts can also be checked on CPU.
"""

import os
from contextlib import contextmanager
from pathlib import Path

import torch


def teacher_checkpoint_path(args):
    """Resolve TorchTitan's HF/DCP teacher path before loading.

    The TorchTitan loader accepts HF safetensors and DCP step directories. The
    format is inferred from the resolved path; teacher quantization follows the
    student's initial HF loading setting.
    """
    value = args.opd_teacher_load
    if not value:
        raise ValueError("--opd-teacher-load is required for a local teacher")
    path = Path(value)
    step = args.opd_teacher_ckpt_step
    if step is not None:
        path = path / f"step-{step}"
    if (path / ".metadata").is_file():
        return str(path.resolve())
    if not any(path.glob("*.safetensors")):
        raise ValueError(f"Teacher checkpoint has no HF weights or DCP metadata: {path}")
    return str(path.resolve())


def validate_response_scores(rollout_data, scores, name):
    lengths = rollout_data["response_lengths"]
    if scores is None or len(scores) != len(lengths):
        raise ValueError(f"OPD requires {name} for every sample")
    for i, (score, length) in enumerate(zip(scores, lengths, strict=True)):
        if score.ndim != 1 or score.numel() != length:
            raise ValueError(f"OPD {name}[{i}] must have response length {length}")


@torch.no_grad()
def apply_opd_to_advantages(args, rollout_data, advantages, student_log_probs):
    """Apply the sampled reverse-KL signal; returns remain untouched."""
    teacher = rollout_data.get("teacher_log_probs")
    validate_response_scores(rollout_data, teacher, "teacher_log_probs")
    validate_response_scores(rollout_data, student_log_probs, "log_probs")
    beta = args.opd_kl_coef
    sampled_kls = []
    for i, (adv, old, target) in enumerate(
        zip(advantages, student_log_probs, teacher, strict=True)
    ):
        sampled_kl = old.detach().float() - target.detach().to(
            device=old.device, dtype=torch.float32
        )
        advantages[i] = adv.detach().float() - beta * sampled_kl
        sampled_kls.append(sampled_kl)
    rollout_data["opd_reverse_kl"] = sampled_kls


@contextmanager
def teacher_forward_context(model_parts, switch_model, replays):
    """Isolate the teacher from the actor's weights, module modes and replay."""
    modes = [
        (m, m.training) for root in model_parts for m in root.modules()
    ]
    stage = os.environ.get("ROUTING_REPLAY_STAGE")
    cursors = [
        (r, r.forward_index, r.backward_index, len(r.top_indices_list)) for r in replays
    ]
    completed = False
    try:
        os.environ["ROUTING_REPLAY_STAGE"] = "fallthrough"
        switch_model("teacher")
        for model in model_parts:
            model.eval()
        with torch.no_grad():
            yield
        completed = True
    finally:
        try:
            switch_model("actor")
        finally:
            for module, training in modes:
                module.training = training
            if stage is None:
                os.environ.pop("ROUTING_REPLAY_STAGE", None)
            else:
                os.environ["ROUTING_REPLAY_STAGE"] = stage
            changed = False
            for replay, forward, backward, count in cursors:
                changed |= (
                    replay.forward_index,
                    replay.backward_index,
                    len(replay.top_indices_list),
                ) != (forward, backward, count)
                replay.forward_index, replay.backward_index = forward, backward
            if completed and changed:
                raise RuntimeError(
                    "Teacher forward consumed or modified student routing replay"
                )
