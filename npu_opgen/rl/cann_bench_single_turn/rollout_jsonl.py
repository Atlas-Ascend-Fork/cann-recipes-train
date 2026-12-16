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

"""Per-sample snapshots: generated immediately, atomically finalized after reward."""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)


def sample_record(sample, snapshot, reward, *, schema, rollout_step, evaluation, label):
    return {
        "schema": schema,
        "snapshot": snapshot,
        "rollout_step": rollout_step,
        "evaluation": evaluation,
        "group_index": sample.group_index,
        "sample_index": sample.index,
        "sample_rollout_id": sample.rollout_id,
        "session_id": sample.session_id,
        "status": sample.status.value,
        "remove_sample": sample.remove_sample,
        "prompt": sample.prompt,
        "response": sample.response,
        "reward": reward,
        "label": label,
        "response_token_count": sample.response_length,
        "total_token_count": len(sample.tokens),
        "prompt_token_count": len(sample.tokens) - sample.response_length,
        "trainable_token_count": sample.effective_response_length,
        "rollout_logprob_count": len(sample.rollout_log_probs or []),
        "metadata": sample.metadata,
    }


def _record(sample, snapshot, reward):
    return sample_record(
        sample, snapshot, reward, schema="vime_cann_single_turn_rollout_sample_v1",
        rollout_step=sample.metadata["single_turn_rollout_step"],
        evaluation=sample.metadata["single_turn_evaluation"],
        # Do not copy a reused reference dataset's answer into online archives.
        label={"op_name": sample.metadata["op_name"], "format": "4string"},
    )


def _atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def archive_generated(sample, directory, *, metadata_prefix="single_turn", record_fn=_record, write_text=True):
    if not directory:
        return None
    metadata = sample.metadata
    op = re.sub(r"[^A-Za-z0-9_.-]", "_", metadata["op_name"])
    identity = metadata.setdefault(f"{metadata_prefix}_record_id", uuid.uuid4().hex)
    phase = "eval" if metadata[f"{metadata_prefix}_evaluation"] else "train"
    path = Path(directory).expanduser() / phase / f"rollout_{metadata[f'{metadata_prefix}_rollout_step'] + 1:06d}"
    path /= f"{op}_s{sample.index}_{identity}.jsonl"
    metadata[f"{metadata_prefix}_rollout_jsonl_path"] = str(path.resolve())
    try:
        _atomic_json(path, record_fn(sample, "sampled", None))
        if write_text:
            path.with_suffix(".txt").write_text(
                f"===== PROMPT =====\n{sample.prompt}\n\n===== RESPONSE =====\n{sample.response}\n", encoding="utf-8"
            )
            submission = metadata.get(f"{metadata_prefix}_submission")
            if submission:
                submission_path = path.with_name(path.stem + "_submission.txt")
                submission_path.write_text(submission + "\n", encoding="utf-8")
                metadata[f"{metadata_prefix}_submission_archive_path"] = str(submission_path.resolve())
    except (OSError, TypeError, ValueError):
        logger.exception("Failed to archive generated CANN sample %s", identity)
        return None
    return path


def archive_final(sample, reward, *, metadata_prefix="single_turn", record_fn=_record):
    path = sample.metadata.get(f"{metadata_prefix}_rollout_jsonl_path")
    if path:
        try:
            _atomic_json(Path(path), record_fn(sample, "final", reward))
        except (OSError, TypeError, ValueError):
            logger.exception("Failed to finalize CANN sample archive %s", path)
