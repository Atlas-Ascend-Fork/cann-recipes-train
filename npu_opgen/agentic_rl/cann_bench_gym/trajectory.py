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

"""Gym trajectory boundaries, training masks, archives and evaluation summaries."""
import asyncio
from collections import defaultdict
from copy import deepcopy
import json
import logging
import math
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from uuid import uuid4

from vime.agent.trajectory import TrajectoryManager

from npu_opgen.agentic_rl.cann_bench_gym.config import GymConfig
from npu_opgen.rl.cann_bench_single_turn.rollout_jsonl import archive_final, archive_generated, sample_record
from npu_opgen.rl.cann_bench_single_turn.thinking_budget import budget_boundary, mask_budget_end

logger = logging.getLogger(__name__)


class GymTrajectoryManager(TrajectoryManager):
    @staticmethod
    def _mask_builder_outputs(builder, indices, nodes):
        end = len(builder.loss_mask)
        for index in reversed(indices):
            node = nodes.get(index)
            if node is None:
                continue
            start = len(node.turn.prompt_ids)
            for offset in node.metadata.get("thinking_budget_masked_indices", ()):
                if start + offset < end:
                    builder.loss_mask[start + offset] = 0
            # A later REALIGN can overwrite the tail of this turn with its
            # own output. Never mask a token belonging to that later turn.
            end = min(end, start)

    def record_thinking_mask(self, sid, turn_index, turn, *, args, tokenizer, budget):
        boundary = budget_boundary(args, tokenizer, turn.prompt_ids, budget)
        sample = SimpleNamespace(tokens=turn.prompt_ids + turn.output_ids, response_length=len(turn.output_ids),
                                 loss_mask=None, metadata={}, index=turn_index)
        mask_budget_end(sample, boundary, prefix_length=len(turn.prompt_ids), response_start=0)
        self._turn_nodes[sid][turn_index].metadata.update(sample.metadata)

    def turn_nodes(self, sid):
        return dict(self._turn_nodes.get(sid, {}))

    def keep_turn_prefix(self, sid, turn_id):
        """Prune the finished session once; keep earlier turns on all context forks."""
        root = self._trees.get(sid)
        nodes = self._turn_nodes.get(sid, {})
        selected = nodes.get(turn_id)
        if root is None or selected is None or selected.turn is None:
            return False
        prefix = {index: node for index, node in nodes.items() if index <= turn_id and node.turn is not None}
        retained = {root}
        for node in prefix.values():
            while node is not None and node not in retained:
                retained.add(node)
                node = node.parent
        for node in retained:
            node.children[:] = [child for child in node.children if child in retained]
        self._turn_nodes[sid] = prefix
        self._turn_count[sid] = turn_id
        return True

    def _split_chain_into_builders(self, chain, *, sid, trace=None):
        builders, groups = super()._split_chain_into_builders(chain, sid=sid, trace=trace)
        nodes = self._turn_nodes.get(sid, {})
        for builder, indices in zip(builders, groups, strict=True):
            self._mask_builder_outputs(builder, indices, nodes)
        return builders, groups


def selected_boundary(evaluation, bindings, reward_attempt):
    """Resolve the selected submit, without guessing a turn from a final recheck."""
    if not reward_attempt:
        return {"status": "no_candidate"}
    rows = {row["key"]: row for row in evaluation.get("attempts", [])}
    final = rows[reward_attempt]
    if evaluation.get("deadline_snapshot"):
        # The snapshot's selected_attempt points to the last observation,
        # which need not be the best-scoring source.
        key = final.get("origin_submission_id") or reward_attempt
    else:
        key = evaluation.get("selected_attempt") or reward_attempt
    row = rows.get(key) or {}
    # A deadline result may have inferred a submit from the source hash in an old receipt.
    # Only the explicit final-to-original link disambiguates repeated identical submits.
    has_origin = (final.get("origin_submission_id") == key and not row.get("final")
                  and row.get("source_hash") == final.get("source_hash"))
    unlinked_recheck = evaluation.get("deadline_snapshot") and final.get("final") and not has_origin
    if row.get("final") or unlinked_recheck:
        # A retained recheck might not carry the original selected submission ID.
        source = final.get("source_hash") or row.get("source_hash")
        originals = []
        if source:
            originals = [item for item in rows.values() if not item.get("final") and item.get("source_hash") == source]
        if len(originals) != 1:
            return {"status": "unavailable", "submission_id": key}
        row = originals[0]
        key = row["key"]
    binding = bindings.get(key) or {}
    turn = binding.get("turn_id")
    source, job = row.get("source_hash"), row.get("job_id")
    same_source = source and source == binding.get("source_hash")
    same_job = job and job == binding.get("job_id")
    matched_submit = not row.get("final") and same_source and same_job
    if type(turn) is int and turn > 0 and matched_submit:
        return {"status": "resolved", "submission_id": key, "turn_id": turn}
    return {"status": "unavailable", "submission_id": key}


class SubmissionTurns:
    def __init__(self):
        self.calls = {}
        self.results = defaultdict(set)

    def record(self, turn_id, items):
        for item in items:
            if item["type"] != "function_call" or item["name"] != "bash":
                continue
            arguments = json.loads(item["arguments"])
            command = arguments.get("command") if isinstance(arguments, dict) else None
            if isinstance(command, str) and re.search(r"\bascend_eval\.py\s+submit\b", command):
                match = re.search(r"(?:^|\s)--attempt(?:\s+|=)(\d+)(?=\s|$)", command)
                if match:
                    self.calls[item["call_id"]] = ("submission-" + (match[1].lstrip("0") or "0"), turn_id)

    def observe(self, items):
        for item in items if isinstance(items, list) else ():
            if not isinstance(item, dict) or item.get("type") != "function_call_output":
                continue
            call = item.get("call_id")
            if not isinstance(call, str) or call not in self.calls:
                continue
            output = item.get("output")
            if isinstance(output, list):
                output = "\n".join(block["text"] for block in output
                                   if isinstance(block, dict) and isinstance(block.get("text"), str))
            if not isinstance(output, str):
                continue
            try:
                feedback = json.loads(output)
            except ValueError:
                continue
            key, turn_id = self.calls[call]
            if not isinstance(feedback, dict) or feedback.get("key") != key:
                continue
            source, job = feedback.get("source_hash"), feedback.get("job_id")
            valid_source = isinstance(source, str) and bool(source)
            valid_job = isinstance(job, str) and bool(job)
            if valid_source and valid_job:
                self.results[key].add((source, job, turn_id))

    def bindings(self):
        bindings = {}
        for key, matches in self.results.items():
            if len(matches) == 1:
                source_hash, job_id, turn_id = next(iter(matches))
                bindings[key] = {"source_hash": source_hash, "job_id": job_id, "turn_id": turn_id}
        return bindings


def training_record(sample, snapshot, reward):
    metadata = sample.metadata
    record = sample_record(
        sample, snapshot, reward, schema="vime_cann_gym_rollout_sample_v1",
        rollout_step=metadata["gym_rollout_step"], evaluation=metadata["gym_evaluation"],
        label={"op_name": metadata["op_name"]},
    )
    record["trajectory_scope"] = "training_segment"
    record["full_trajectory"] = metadata.get("gym_transcript", {})
    return record


def _copy_transcript(source, target):
    if target.exists():
        return
    temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def publish_transcript(sample, directory):
    """Copy one full transcript per episode, shared by all of its training rows."""
    transcript = dict(sample.metadata.get("gym_transcript") or {})
    episode = sample.metadata["gym_episode"]
    try:
        source = transcript.get("jsonl_path")
        if source and Path(source).is_file():
            target = Path(directory) / (episode + ".messages.jsonl")
            _copy_transcript(source, target)
            transcript["jsonl_path"] = str(target.resolve())
        sample.metadata["gym_transcript"] = transcript
    except OSError:
        logger.exception("Failed to publish Gym transcript %s", episode)


class TranscriptRecorder:
    """Observe existing Adapter requests/callbacks; never change model or training data."""

    def __init__(self, directory, tokenizer):
        self.directory = Path(directory) / "receipts"
        self.tokenizer = tokenizer
        self.histories = {}
        self.tools = {}
        self.counts = {}
        self.pending = {}
        self.write_failures = {}

    def middleware(self, adapter):
        from aiohttp import web

        @web.middleware
        async def observe(request, handler):
            if request.method != "POST" or request.path not in {
                "/v1/chat/completions", "/v1/responses", "/v1/messages",
            }:
                return await handler(request)
            body = await request.json()
            sid = adapter.active_session_id(request, body)
            if sid is None:
                return await handler(request)
            identity = (sid, asyncio.current_task())
            index = self.counts.get(sid, 0) + 1
            self.counts[sid] = index
            self.pending[identity] = index
            messages = body.get("messages", body.get("input", []))
            previous = self.histories.get(sid, [])
            prefix = 0
            if isinstance(messages, list):
                while prefix < min(len(previous), len(messages)) and previous[prefix] == messages[prefix]:
                    prefix += 1
                delta = messages[prefix:]
                self.histories[sid] = deepcopy(messages)
            else:
                delta = messages
                self.histories[sid] = []
            record = {"event": "request", "request_index": index, "path": request.path,
                      "prompt_prefix_messages": prefix, "messages": delta,
                      "parameters": {key: value for key, value in body.items()
                                     if key not in {"messages", "input", "tools"}}}
            if body.get("tools") != self.tools.get(sid):
                record["tools"] = body.get("tools")
                self.tools[sid] = deepcopy(body.get("tools"))
            self._append(sid, record)
            try:
                response = await handler(request)
                if response.status >= 400:
                    self._append(sid, {"event": "http_result", "request_index": index,
                                       "status": response.status, "body": getattr(response, "text", None)})
                return response
            except BaseException as error:
                self._append(sid, {"event": "error", "request_index": index,
                                   "type": type(error).__name__, "message": str(error)})
                raise
            finally:
                self.pending.pop(identity, None)
        return observe

    def record_response(self, sid, messages, tools, assistant, turn):
        self._append(sid, {
            "event": "response", "request_index": self.pending.get((sid, asyncio.current_task())),
            "assistant": assistant,
            "raw_model_output": self.tokenizer.decode(turn.output_ids, skip_special_tokens=False),
            "finish_reason": turn.finish_reason, "input_tokens": len(turn.prompt_ids),
            "output_tokens": len(turn.output_ids),
        })

    def paths(self, sid):
        result = {"capture_complete": not self.write_failures.get(sid, 0)}
        path = self.directory / (sid + ".messages.jsonl")
        if path.is_file():
            result["jsonl_path"] = str(path.resolve())
        return result

    def discard(self, sid):
        self.histories.pop(sid, None)
        self.tools.pop(sid, None)
        self.counts.pop(sid, None)
        self.write_failures.pop(sid, None)

    def _append(self, sid, record):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / (sid + ".messages.jsonl")).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except (OSError, TypeError, ValueError):
            self.write_failures[sid] = self.write_failures.get(sid, 0) + 1
            logger.exception("Failed to archive Gym model messages %s", sid)


def archive_sample(args, sample, *, rollout_id=None, evaluation=False):
    """Use the same native hook, writer and batch layout as the single-turn task."""
    if rollout_id is None:
        raise ValueError("sample hook requires the native rollout iteration id")
    metadata = sample.metadata = dict(sample.metadata or {})
    materials = metadata.get("ascendc_materials") or {}
    metadata.update(op_name=materials.get("operator", "unknown"),
                    gym_rollout_step=rollout_id, gym_evaluation=evaluation)
    directory = GymConfig(**args.cann_gym).archive_dir
    path = archive_generated(sample, directory, metadata_prefix="gym", record_fn=training_record, write_text=False)
    if path is not None:
        publish_transcript(sample, path.parent)
        archive_final(sample, sample.reward, metadata_prefix="gym", record_fn=training_record)
    return sample


def summarize(samples):
    trials = defaultdict(list)
    for sample in samples:
        key = (sample.metadata or {}).get("gym_episode")
        if key is None:
            raise ValueError("Missing Gym trial identity")
        trials[key].append(sample)
    rewards = []
    for segments in trials.values():
        if any(s.remove_sample or not s.metadata.get("gym_valid") for s in segments):
            continue
        values = [s.reward for s in segments]
        if any(v != values[0] for v in values):
            raise ValueError("Sibling segments disagree on reward")
        if values[0] is None or not math.isfinite(values[0]):
            raise ValueError("Invalid Gym eval reward")
        rewards.append(values[0])
    return {"trials": len(trials), "valid_trials": len(rewards), "invalid_trials": len(trials) - len(rewards),
            "reward": sum(rewards) / len(rewards) if rewards else None}


def log_eval(rollout_id, args, data, extra_metrics=None):
    from vime.observability import logging_utils
    from vime.observability.metric_utils import compute_rollout_step
    metrics = dict(extra_metrics or {})
    for name, dataset in data.items():
        for key, value in summarize(dataset["samples"]).items():
            if value is not None:
                metrics[f"eval/{name}/{key}"] = value
    logger.info("Gym eval %s: %s", rollout_id, metrics)
    # Use the same scalar transport as the public eval logger.
    metrics["eval/step"] = compute_rollout_step(args, rollout_id)
    logging_utils.log(args, metrics, step_key="eval/step")
    return True


def audit(receipt):
    result = ((receipt.get("reply") or {}).get("result") or {})
    settlement = receipt.get("failure_settlement") or receipt.get("deadline_settlement") or {}
    evaluation = settlement.get("snapshot") or result.get("evaluation") or {}
    bindings = receipt.get("submission_turns", {})
    checkpoints = evaluation.get("trajectory_checkpoint_bindings", {})
    rows = []
    for attempt in evaluation.get("attempts", []):
        if attempt.get("final"):
            continue
        key = attempt["key"]
        source, job = attempt.get("source_hash"), attempt.get("job_id")
        marker = bindings.get(key) or checkpoints.get(key) or {}
        legacy = key not in bindings and bool(marker.get("checkpoint"))
        turn = marker.get("turn_count" if legacy else "turn_id")
        valid = (source and job and marker.get("source_hash") == source
                 and (legacy or marker.get("job_id") == job) and type(turn) is int and turn > 0)
        rows.append({"submission_id": key, "source_hash": source, "job_id": job,
                     "turn_id": turn if valid else None,
                     "boundary": ("legacy_checkpoint" if legacy else "tool_feedback") if valid else "unverified"})
    return rows


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Audit submission boundaries in Gym episode receipts.')
    parser.add_argument("receipts", type=Path, nargs="+")
    for path in parser.parse_args().receipts:
        receipt = {"receipt": str(path), "submissions": audit(json.loads(path.read_bytes()))}
        logger.info("%s", json.dumps(receipt))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
