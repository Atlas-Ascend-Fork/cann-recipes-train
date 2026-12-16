# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for details.

"""Task-local episode reward selection and evaluation-interval credit.

No generation, re-tokenization, evaluator requests or additional training rows.
"""
from collections import defaultdict
import math
import re
import json
from statistics import mean, pstdev

from npu_opgen.rl.cann_bench_evaluator.scoring import Score, validate_score

from .config import DISCOUNTED_CREDIT_MODES
from .gym_episode import ProtocolError
from .scoring import ANTI_HACK_PENALTY, normalize_attempt, select_submission


def postprocess_rewards(args, samples):
    """Keep batch positions, but exclude sandbox startup failures from group statistics."""
    from vime.rollout.reward_normalization import normalize_rewards_by_trajectory

    raw = [sample.get_reward_value(args) for sample in samples]
    if not args.rewards_normalization or args.advantage_estimator not in (
        "grpo", "gspo", "cispo", "reinforce_plus_plus_baseline"
    ):
        return raw, raw
    valid = [i for i, sample in enumerate(samples) if (sample.metadata or {}).get("gym_valid", True)]
    normalized = normalize_rewards_by_trajectory(args, [samples[i] for i in valid], [raw[i] for i in valid])
    rewards = [0.0] * len(samples)
    for i, value in zip(valid, normalized, strict=True):
        rewards[i] = value
    return raw, rewards


def result_score(row, scorer):
    result = normalize_attempt(row, allow_missing_report=True)
    if result is None or result.infrastructure_failure or result.retryable:
        return None
    score = validate_score(scorer(result))
    return result, score


def _score_fields(row, result, score):
    penalty = ANTI_HACK_PENALTY if result.verdict == "anti_hack_fail" else 0.0
    return {"job_id": row["job_id"], "score": score.reward, "reward": score.reward + penalty,
            "components": score.components | ({"anti_hack_penalty": penalty} if penalty else {})}


def _score_attempts(rows, scorer):
    settled, authority = {}, {}
    for row in rows:
        if row.get("status") != "COMPLETED":
            continue
        scored = result_score(row, scorer)
        if scored is None:
            continue
        source = row.get("source_hash")
        if not isinstance(source, str) or not source:
            raise ProtocolError("Credit attempt has no source hash")
        key = row["key"]
        fields = {"attempt": key, "source_hash": source, **_score_fields(row, *scored)}
        settled[key] = fields
        # Intervals use the latest reward for this source, including any anti-hack
        # penalty. Keep the original scorer output in the settlement record.
        authority[source] = fields | {"score": fields.get("reward")}
    return settled, authority


def _verified_turn(row, binding, last_verified_turn):
    turn = binding.get("turn_id")
    if type(turn) is not int or turn <= 0 or turn < last_verified_turn:
        return None
    if binding.get("source_hash") != row.get("source_hash") or binding.get("job_id") != row.get("job_id"):
        return None
    return turn


def _build_intervals(rows, settled, authority, bindings, original, recheck, *, include_first=False):
    events, missing = [], []
    previous_turn, previous_score, previous_hash = (0 if include_first else None), 0.0, None
    last_verified_turn = 0
    # Same-code final rechecks can score the selected original submit even if its job failed.
    for row in rows:
        key, source = row["key"], row.get("source_hash")
        if row.get("final") or (key not in settled and
                not (key == original and recheck and source == recheck["source_hash"])):
            continue
        fields = authority[source]
        turn = _verified_turn(row, bindings.get(key) or {}, last_verified_turn)
        if turn is None:
            missing.append(key)
            previous_turn = None
        elif previous_turn is not None:
            # Same-turn submissions share one interval. Do not reward that span twice.
            if events and turn == events[-1]["end_turn"]:
                event = events[-1]
                event.update(fields | {"attempt": key, "delta": fields["score"] - event["start_score"],
                                       "duplicate_source": source == event["start_source_hash"]})
                event["same_turn_attempts"].append(key)
            elif turn > previous_turn:
                events.append(fields | {"attempt": key, "start_turn": previous_turn, "end_turn": turn,
                                        "delta": fields["score"] - previous_score,
                                        "duplicate_source": source == previous_hash,
                                        "start_score": previous_score, "start_source_hash": previous_hash,
                                        "same_turn_attempts": [key]})
            previous_turn = turn
        else:
            # The first known boundary (initial or after a gap) only anchors the next interval.
            previous_turn = turn
        if previous_turn is not None:
            last_verified_turn = previous_turn
        previous_score, previous_hash = fields["score"], source
    return events, missing, previous_turn


def _discount_intervals(events, mode, gamma):
    future, next_start = 0.0, None
    for event in reversed(events):
        if event["end_turn"] != next_start:
            future = 0.0  # A missing boundary breaks the chain.
        next_start = event["start_turn"]
        if not event["duplicate_source"]:
            immediate = event["score"] if mode == "discounted_score" else event["delta"]
            future = immediate + gamma * future
            event["discounted_return"] = future


def build_plan(evaluation, scorer, scoring_info, *, mode="best_eval_delta", submission_turns=None,
               discount_gamma=0.4, mask_unscored_tail=False):
    """Select the episode reward independently from optional local intervals."""
    provenance = {"mode": mode, "scorer": scoring_info["function_path"],
                  "source_file_sha256": scoring_info["source_file_sha256"]}
    rows = evaluation.get("attempts", [])
    final_key = evaluation.get("final_key")
    original = evaluation.get("selected_attempt")
    settled, authority = _score_attempts(rows, scorer)

    def score_for(row):
        fields = settled.get(row["key"])
        return validate_score(Score(fields["reward"], fields["components"])) if fields else None

    score, reward_attempt = select_submission(evaluation, mode, score_for)
    selected = settled.get(reward_attempt)

    events, missing, last_scored_turn = _build_intervals(
        rows, settled, authority, submission_turns or {}, original, settled.get(final_key),
        include_first=mode == "discounted_score",
    )
    if mask_unscored_tail and last_scored_turn:
        provenance["training_cutoff_turn"] = last_scored_turn
    if mode in DISCOUNTED_CREDIT_MODES:
        _discount_intervals(events, mode, discount_gamma)
        provenance["discount_gamma"] = discount_gamma
    return score, {"events": events, "selected": selected, "unverified_submissions": missing, **provenance}


def _lookup_only(node):
    calls = (node.message or {}).get("tool_calls") or []
    if not calls:
        return False
    for call in calls:
        function = call.get("function", call)
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return False
        command = arguments.get("command", "") if isinstance(arguments, dict) else ""
        if function.get("name") != "bash" or not re.fullmatch(
                r"\s*(?:(?:\S*/)?python(?:3(?:\.\d+)?)?\s+)?(?:\S*/)?ascend_eval\.py\s+"
                r"(?:submit|status|resume)\b[^\n;&|]*", command):
            return False
    return True


def _matching_output(turn, tokens, leading):
    if turn is None:
        return None
    start = len(turn.prompt_ids)
    if start < leading or start >= len(tokens):
        return None
    # Native max-context export may clip the last output.
    end = min(start + len(turn.output_ids), len(tokens))
    if tokens[:start] != turn.prompt_ids or tokens[start:end] != turn.output_ids[:end - start]:
        return None
    return start - leading, end - leading


def _credit_spans(sample, nodes, events):
    length = sample.response_length
    leading = len(sample.tokens) - length
    if length != len(sample.loss_mask) or length != len(sample.rollout_log_probs):
        raise ProtocolError("Credit requires aligned original token masks and logprobs")
    covered = [False] * length
    spans = []
    for index, node in (nodes.items() if events else ()):
        output = _matching_output(node.turn, sample.tokens, leading)
        if output is None:
            continue
        event = next((e for e in events if e["start_turn"] < index <= e["end_turn"]), None)
        a, b = output
        for token in range(a, b):
            if not sample.loss_mask[token]:
                continue
            if covered[token]:
                raise ProtocolError("Ambiguous model-token credit mapping")
            covered[token] = True
        span = {"start": a, "end": b, "turn": index,
                "delta": event["delta"] if event else 0.0, "exclude": bool(event and event["exclude"])}
        if event and "discounted_return" in event:
            span["discounted_return"] = event["discounted_return"]
        spans.append(span)
    return spans


def attach_credit(samples, nodes, plan, local_weight):
    """Map original sampled outputs to existing rows, including native context forks."""
    events = plan["events"]
    for event in events:
        active = [node for index, node in nodes.items()
                  if event["start_turn"] < index <= event["end_turn"] and node.turn is not None]
        event["exclude"] = event["duplicate_source"] and bool(active) and all(_lookup_only(n) for n in active)
    for sample in samples:
        metadata = {"version": 1, "mode": plan.get("mode", "best_eval_delta"), "local_weight": local_weight,
                    "spans": _credit_spans(sample, nodes, events), "plan": plan}
        sample.metadata["gym_credit"] = metadata


def _kevin_group_stats(samples):
    """Pool observed submission returns by prompt group, not by sample row."""
    grouped = defaultdict(list)
    seen = set()
    for sample in samples:
        credit = sample.metadata["gym_credit"]
        if credit["mode"] != "discounted_score":
            continue
        episode = (sample.group_index, sample.metadata["gym_episode"])
        if episode in seen:
            continue
        seen.add(episode)
        grouped[sample.group_index].extend(event["discounted_return"] for event in credit["plan"]["events"]
                                           if "discounted_return" in event)
    return {group: (mean(values), pstdev(values) + 1e-8) for group, values in grouped.items() if values}


def _span_advantage(span, *, base, weight, kevin, group_index, kevin_stats):
    if span["exclude"]:
        return 0.0
    if not kevin:
        return base + weight * span.get("discounted_return", span["delta"])
    if "discounted_return" not in span:
        return 0.0
    center, scale = kevin_stats[group_index]
    return (span["discounted_return"] - center) / scale


def _pack_rank_advantages(rank_data, samples, kevin_stats):
    packed = []
    for index, reward in zip(rank_data["partition"], rank_data["rewards"], strict=True):
        sample = samples[index]
        credit = sample.metadata["gym_credit"]
        weight = credit["local_weight"]
        if not math.isfinite(weight):
            raise ValueError("Non-finite local advantage weight")
        kevin = credit["mode"] == "discounted_score"
        base = 0.0 if kevin else float(reward)  # Other modes use native mean-only GRPO.
        ranges = []
        for span in credit["spans"]:
            value = _span_advantage(span, base=base, weight=weight, kevin=kevin,
                                    group_index=sample.group_index, kevin_stats=kevin_stats)
            ranges.append((span["start"], span["end"], value))
        packed.append((base, ranges))
    return {**rank_data, "gym_advantage_ranges": packed}


def postprocess_train_data(args, _rollout_id, samples, data_refs):
    """Attach precomputed interval values to the existing rank bundles."""
    import ray
    from vime.utils.misc import Box

    options = {"_tensor_transport": "nixl"} if getattr(args, "rollout_data_transport", None) == "nixl" else {}
    kevin_stats = _kevin_group_stats(samples)
    # The native split just put these objects on this rollout actor.
    return [
        Box(ray.put(_pack_rank_advantages(ray.get(ref.inner), samples, kevin_stats), **options))
        for ref in data_refs
    ]


def compute_advantages(args, rollout_data):
    """Expand the rollout's interval values on the training device."""
    import torch

    if args.normalize_advantages or args.grpo_std_normalization:
        raise ValueError("Gym interval credit owns advantage scaling; disable native std normalization and whitening")
    advantages = []
    for (base, ranges), length, mask in zip(
            rollout_data["gym_advantage_ranges"], rollout_data["response_lengths"],
            rollout_data["loss_masks"], strict=True):
        mask = torch.as_tensor(mask, dtype=torch.float32)
        advantage = torch.full((length,), base, device=mask.device, dtype=torch.float32)
        for start, end, value in ranges:
            advantage[start:end] = value
        advantage *= mask
        advantages.append(advantage)
    rollout_data["advantages"] = advantages
    rollout_data["returns"] = [value.clone() for value in advantages]
