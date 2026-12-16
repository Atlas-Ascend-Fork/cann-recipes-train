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

"""A single Gym trial with the shared CANN scorer and native training-data path."""
import asyncio
from copy import deepcopy
from functools import partial
import logging
from pathlib import Path
import time
from uuid import uuid4

from npu_opgen.rl.cann_bench_evaluator.scoring import Score

from .adapter import get_cann_runtime
from .config import INTERVAL_CREDIT_MODES, GymConfig, resolve_sampling_extras, validate_thinking_budget
from .gym_episode import EpisodeUnavailable, GymClient, ProtocolError, capture_key, run_episode
from .scoring import deadline_evaluation, score_evaluation

logger = logging.getLogger(__name__)


class _SeedFailure(EpisodeUnavailable):
    def __init__(self, request, reason):
        super().__init__(reason)
        self.request = request


async def _prepare_cann(sample, client, sample_id, *, deadline):
    materials = deepcopy((sample.metadata or {}).get("ascendc_materials"))
    if not isinstance(materials, dict):
        raise ProtocolError("Dataset metadata.ascendc_materials must contain task materials")
    return await client.prepare_task(materials, sample_id, deadline=deadline)


async def run_trial(
    sample, sampling, config, runtime, *, evaluation=False, client_factory=GymClient, cann_scoring=None,
):
    rollout_id = ("eval-" if evaluation else "train-") + uuid4().hex
    prepare_deadline = time.time() + config.episode_wait_seconds
    failure = None
    for attempt in range(10):
        if failure is not None and time.time() >= prepare_deadline:
            break
        try:
            return await _run_trial_attempt(
                sample, sampling, config, runtime,
                episode_id={"rollout_id": rollout_id, "attempt": attempt}, prepare_deadline=prepare_deadline,
                evaluation=evaluation, client_factory=client_factory, cann_scoring=cann_scoring,
            )
        except _SeedFailure as error:
            failure = error
            logger.warning("Gym sandbox startup failed: episode=%s; %s", capture_key(error.request), error)
        if attempt < 9:
            await asyncio.sleep(min(config.poll_interval, max(0, prepare_deadline - time.time())))
    key = capture_key(failure.request)
    logger.error("Gym sandbox startup exhausted: episode=%s attempts=%s invalid generated_tokens=0; %s",
                 key, failure.request["episode_id"]["attempt"] + 1, failure)
    result = runtime.seed_failure_sample(sample, failure.request, {
        "gym_episode": key, "gym_reward": None, "gym_valid": False, "gym_settlement": "seed_failure",
        "gym_receipt_path": str(Path(config.archive_dir) / "receipts" / (key + ".json")),
        "gym_failure_reason": str(failure), "gym_generated_tokens": 0,
    })
    if config.credit_mode in INTERVAL_CREDIT_MODES:
        from .credit import attach_credit
        attach_credit([result], {}, {"events": [], "selected": None, "mode": config.credit_mode},
                      config.local_advantage_weight)
    return [result]


async def _run_trial_attempt(sample, sampling, config, runtime, *, episode_id, prepare_deadline,
                             evaluation=False, client_factory=GymClient, cann_scoring=None):
    scorer, scoring_info = config.resolve_scoring(cann_scoring)
    return await run_episode(
        sample, sampling, config, runtime, episode_id=episode_id, prepare_deadline=prepare_deadline,
        evaluation=evaluation, client_factory=client_factory,
        prepare=partial(_prepare_cann, sample),
        settle=partial(_finalize_cann_episode, scorer, scoring_info, evaluation),
    )


async def _retry_failed_sandbox_start(episode, failure):
    if failure.get("stage") != "seed" or failure.get("terminal") is not False:
        return
    reason = failure.get("failure_reason", "")
    if not str(reason).startswith("sandbox_startup_failed:"):
        return
    # Resources returns this specific diagnosis only after its startup cleanup.
    closed = await episode.close_binding()
    await episode.runtime.invoke("shutdown_session", episode.key)
    if (closed.get("state") == "closed" and not episode.runtime.has_requests(episode.key)
            and episode.sample.response_length == 0):
        episode.record.update(startup_retryable=True, reward=0.0, model_generation_started=False)
        raise _SeedFailure(episode.request, reason)


async def _recover_episode_evaluation(episode, terminal_evaluation, failure, deadline_failure):
    episode.archive_unscored = True
    if not episode.deadline_expired:
        await episode.runtime.invoke("shutdown_session", episode.key)
    if not episode.config.evaluation_progress:
        return {}
    client = episode.client
    fresh = await client.refresh_progress(episode.request)
    reason = ("episode_deadline" if deadline_failure else failure.get("failure_reason")
              or (terminal_evaluation or {}).get("reason") or "Gym dependency failure")
    evidence = deadline_evaluation(client.progress, failure=reason)
    episode.record["deadline_settlement" if deadline_failure else "failure_settlement"] = {
        "at": time.time(), "snapshot": client.progress,
        "source": "fresh" if fresh else "cached" if client.progress else "unavailable",
        "confirmed_at": client.progress_confirmed_at, "no_confirmed_score": not bool(evidence.get("final_key")),
    }
    return evidence


async def _resolve_episode_result(episode, evaluation):
    reply = episode.reply
    result = (reply or {}).get("result")
    failure = (reply or {}).get("failure") or {}
    if result is None:
        await _retry_failed_sandbox_start(episode, failure)
    # Native Gym marks a retryable upstream HTTP 500 as stage=agent, terminal=False.
    # It doesn't classify that receipt as a timeout or run verification afterwards.
    native_timeout = failure.get("terminal") is False and failure.get("failure_reason") == "Episode timed out"
    deadline_failure = native_timeout or (episode.deadline_expired and (
        reply is None or failure.get("failure_kind") in {
            "cancelled", "transport_timeout", "transport_unreachable", "transport_peer_drop", "session_lost",
        }
    ))
    retryable_failure = (failure.get("terminal") is False
                         and failure.get("stage") in {"agent", "cleanup", "verification"})
    terminal_evaluation = result.get("evaluation") if isinstance(result, dict) else None
    verification_unavailable = (
        isinstance(terminal_evaluation, dict) and terminal_evaluation.get("task_outcome") == "unknown"
        and terminal_evaluation.get("execution_status") in ("incomplete", "infrastructure_error")
    )
    recover_failure = result is None and (deadline_failure or retryable_failure)
    if verification_unavailable or (recover_failure and failure.get("failure_kind") != "shutdown"):
        evidence = await _recover_episode_evaluation(episode, terminal_evaluation, failure, deadline_failure)
        if evidence.get("final_key"):
            # A retained evaluation never replaces the original Gym receipt.
            result = {**(result or {}), "evaluation": evidence, "reward": None}
            return result, "local_deadline" if deadline_failure else "local_failure", False
        if evaluation or getattr(episode.client, "progress_conflict", None):
            raise EpisodeUnavailable("Gym episode failed without a confirmed evaluation")
        zero_reason = "deadline_no_score" if deadline_failure else "failure_no_score"
        return {} if result is None else result, zero_reason, True
    if not isinstance(result, dict):
        raise EpisodeUnavailable("Gym episode failed: " + str(failure.get("failure_reason", "missing result")))
    return result, None, False


def _score_episode(config, evidence, scorer, scoring_info, submission_turns, zero_reason, *, mask_unscored_tail=False):
    credit_plan = None
    reward_attempt = None
    if zero_reason:
        # No evaluator score or submission boundary to attach to this trajectory.
        score = Score(0.0, {zero_reason: 0.0})
        if config.credit_mode in INTERVAL_CREDIT_MODES:
            credit_plan = {"events": [], "selected": None, "mode": config.credit_mode}
    elif config.credit_mode in INTERVAL_CREDIT_MODES:
        from .credit import build_plan
        score, credit_plan = build_plan(evidence, scorer, scoring_info, mode=config.credit_mode,
                                        submission_turns=submission_turns, discount_gamma=config.credit_discount_gamma,
                                        mask_unscored_tail=mask_unscored_tail)
        reward_attempt = (credit_plan["selected"] or {}).get("attempt")
    else:
        score, reward_attempt = score_evaluation(evidence, scorer, mode=config.credit_mode)
    scoring = {**scoring_info, "function_path": "npu_opgen.agentic_rl.cann_bench_gym.scoring.score_evaluation",
               "scorer": scoring_info["function_path"], "credit_mode": config.credit_mode,
               "reward_attempt": reward_attempt, "components": dict(score.components)}
    if credit_plan is not None:
        scoring["function_path"] = "npu_opgen.agentic_rl.cann_bench_gym.credit.build_plan"
    if zero_reason:
        scoring["function_path"] = "npu_opgen.agentic_rl.cann_bench_gym.generate._run_trial_attempt"
    return score.reward, scoring, credit_plan


async def _finish_episode_samples(episode, reward, metadata, zero_reason):
    samples = await episode.finish(reward, metadata)
    if zero_reason and any(
        not 0 < segment.response_length <= len(segment.tokens)
        or len(segment.loss_mask or []) != segment.response_length for segment in samples
    ):
        raise ProtocolError("Recovered trajectory tokens and loss mask do not match response_length")
    if selection := samples[0].metadata.get("gym_selected_trajectory"):
        episode.record["selected_trajectory"] = selection
        if selection["status"] == "unavailable":
            for segment in samples:
                segment.remove_sample = True
                segment.loss_mask = [0] * segment.response_length
    return samples


async def _finalize_cann_episode(scorer, scoring_info, evaluation, episode):
    """Resolve the evaluation, assign reward, and export the episode's samples."""
    config, record = episode.config, episode.record
    result, settlement, use_zero_reward = await _resolve_episode_result(episode, evaluation)
    zero_reason = settlement if use_zero_reward else None
    closed = await episode.close_binding()
    gym_reward = None if zero_reason else result["reward"]
    evidence = None if zero_reason else result["evaluation"]
    submission_turns = await episode.runtime.submission_turns(episode.key)
    record["submission_turns"] = submission_turns
    failure = (episode.reply or {}).get("failure") or {}
    agent_interrupted = failure.get("stage") == "agent" or (evidence or {}).get("agent_failure") == "tool_loop"
    mask_unscored_tail = not evaluation and (
        settlement == "local_deadline" or (settlement == "local_failure" and agent_interrupted)
    )
    reward, scoring, credit_plan = _score_episode(config, evidence, scorer, scoring_info, submission_turns, zero_reason,
                                                  mask_unscored_tail=mask_unscored_tail)
    metadata = episode.training_metadata(result, gym_reward, closed) | {"cann_scoring": scoring}
    # A disputed progress snapshot is not used for salvage. It does not invalidate a final receipt.
    if getattr(episode.client, "progress_conflict", None):
        metadata["gym_settlement"] = "progress_conflict"
    elif settlement:
        metadata["gym_settlement"] = settlement
    if credit_plan is not None:
        metadata["gym_credit_plan"] = credit_plan
        metadata["gym_local_advantage_weight"] = config.local_advantage_weight
        record["credit"] = credit_plan
    truncate_selected = config.credit_mode == "best" and config.selected_truncate_to_submission
    if not (zero_reason or evaluation) and config.harness == "pi" and truncate_selected:
        from .trajectory import selected_boundary

        metadata["gym_selected_trajectory"] = selected_boundary(evidence, submission_turns, scoring["reward_attempt"])
    samples = await _finish_episode_samples(episode, reward, metadata, zero_reason)
    record["reward"] = reward
    record["gym_reward"] = gym_reward
    record["scoring"] = scoring
    if zero_reason:
        record["gym_settlement"] = zero_reason
    return samples


async def generate(args, sample, sampling_params, evaluation=False):
    if getattr(args, "group_rm", False) or getattr(args, "use_sampling_mask_replay", False):
        raise ValueError("Gym A does not support group-rm or sampling-mask replay")
    config = GymConfig(**args.cann_gym)
    sampling = dict(sampling_params)
    extras = resolve_sampling_extras(args, sampling)
    validate_thinking_budget(args, config, extras.get("thinking_token_budget"))
    sampling.pop("thinking_token_budget", None)
    sampling["extra_sampling_params"] = extras
    limit_name = "eval_max_context_len" if evaluation else "rollout_max_context_len"
    sampling["_context_limit"] = int(getattr(args, limit_name, None) or 0)
    return await run_trial(sample, sampling, config, get_cann_runtime(args, config), evaluation=evaluation,
                           cann_scoring=getattr(args, "cann_scoring", None))
