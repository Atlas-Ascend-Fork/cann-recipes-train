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

"""Map Gym's authoritative board evidence to the existing CANN reward policy."""
import hashlib
import inspect
import math
from functools import lru_cache
from importlib import import_module
from pathlib import Path

from npu_opgen.rl.cann_bench_evaluator.protocol import ProtocolError as EvaluatorProtocolError, normalize_result
from npu_opgen.rl.cann_bench_evaluator.scoring import Score, create_scorer, validate_score

from .gym_episode import EpisodeUnavailable, ProtocolError

ANTI_HACK_PENALTY = -0.1
DEFAULT_SCORER = "npu_opgen.rl.cann_bench_evaluator.scoring.ScoreResult"
_LEGACY_SCORER = "examples.cann_bench_evaluator.scoring.score_result"
_SCORING_OPTIONS = {"full_accuracy_bonus", "performance_accuracy", "performance_cap", "speedup_reward", "speedup_cap"}


def resolve_scoring(values, *, default_function_path=DEFAULT_SCORER):
    """Reuse the single-turn evaluator policy with Gym's legacy scoring options."""
    values = dict(values or {})
    path = values.pop("function_path", default_function_path)
    if not isinstance(path, str) or not path.strip() or path != path.strip():
        raise ValueError("cann_scoring.function_path must be a nonempty import path")
    if path == _LEGACY_SCORER:
        path = DEFAULT_SCORER
    if unknown := values.keys() - _SCORING_OPTIONS:
        raise ValueError(f"Unknown cann_scoring settings: {', '.join(sorted(unknown))}")
    options = {key: value for key, value in values.items() if value is not None}
    if options and path != DEFAULT_SCORER:
        raise ValueError("cann_scoring performance options apply only to the built-in scorer")
    cap = options.pop("performance_cap", None)
    if cap is not None and not _valid_performance_cap(cap):
        raise ValueError("cann_scoring.performance_cap must be a finite nonnegative number")
    if any(type(value) not in (str, int, float) for value in options.values()):
        raise ValueError("cann_scoring options must be scalar names or numbers")
    scorer, digest, effective = _load_scorer(path, tuple(sorted(options.items())))
    if cap is not None:
        uncapped = scorer

        def scorer(result):
            score = uncapped(result)
            components = dict(score.components)
            components["performance_reward"] = min(components["performance_reward"], cap)
            return validate_score(Score(sum(components.values()), components))

    metadata = {"function_path": path, "source_file_sha256": digest, **effective}
    if cap is not None:
        metadata["performance_cap"] = cap
    return scorer, metadata


def _valid_performance_cap(cap):
    return type(cap) in (int, float) and math.isfinite(cap) and cap >= 0


@lru_cache(maxsize=16)
def _load_scorer(path, options):
    effective = dict(options)
    if path == DEFAULT_SCORER:
        policy = create_scorer(path, **effective)
        scorer = policy.score
        if policy.speedup_reward is not None:
            effective["speedup_reward"] = policy.speedup_reward
        if policy.speedup_cap is not None:
            effective["speedup_cap"] = policy.speedup_cap
    else:
        module, _, name = path.rpartition(".")
        if not module or not name:
            raise ValueError("cann_scoring.function_path must be a dotted import path")
        target = getattr(import_module(module), name)
        if not callable(target) or inspect.iscoroutinefunction(target):
            raise ValueError("cann_scoring.function_path must refer to a synchronous callable")
        try:
            inspect.signature(target).bind(None)
        except TypeError:
            scorer = create_scorer(path).score
        else:
            scorer = create_scorer(path).score if inspect.isclass(target) else target
    try:
        source = inspect.getsourcefile(scorer)
        digest = hashlib.sha256(Path(source).read_bytes()).hexdigest() if source else None
    except (OSError, TypeError):
        digest = None
    return scorer, digest, effective


def deadline_evaluation(progress, *, failure="episode_deadline"):
    """Select from confirmed observations only; an unfinished job has no score."""
    rows = progress["attempts"] if progress else []
    result = {"attempts": rows, "execution_status": "completed",
              "task_outcome": "no_valid_candidate", "agent_failure": failure, "deadline_snapshot": True}
    actions, original_sources = {}, {}
    for row in rows:
        key, source = row["key"], row["source_hash"]
        if not row["final"]:
            actions[source] = key
            original_sources[key] = source
        verdict = row.get("verdict", {})
        if row["status"] != "COMPLETED" or verdict.get("execution_status") != "completed":
            continue
        if not row.get("job_id") or not row.get("evidence"):
            raise ProtocolError("Settled historical evaluation has no matching evidence")
        origin = row.get("origin_submission_id")
        selected = origin if origin and original_sources.get(origin) == source else actions.get(source, key)
        result.update(task_outcome=verdict["task_outcome"], selected_attempt=selected, final_key=key)
    return result


def _completed_attempts(evaluation):
    if not isinstance(evaluation, dict):
        raise ProtocolError("Gym CANN reward requires evaluation evidence")
    status = evaluation.get("execution_status")
    if not isinstance(status, str) or not status:
        raise ProtocolError("Gym evaluation.execution_status must be a nonempty string")
    failure = evaluation.get("agent_failure")
    if failure is not None and not isinstance(failure, str):
        raise ProtocolError("Gym evaluation.agent_failure must be a string")
    if status != "completed":
        raise EpisodeUnavailable("CANN evaluation did not complete")
    attempts = evaluation.get("attempts")
    if not isinstance(attempts, list) or any(not isinstance(attempt, dict) for attempt in attempts):
        raise ProtocolError("Gym evaluation.attempts must be a list of objects")
    return attempts, failure


def _authoritative_attempt(evaluation, attempts):
    # Use the framework's authoritative verification, never an arbitrary last
    # attempt or a better-looking historical report. reuse_best has no final.
    key = evaluation.get("final_key") or evaluation.get("selected_attempt")
    matches = [a for a in attempts if isinstance(a, dict) and a.get("key") == key]
    if not isinstance(key, str) or len(matches) != 1:
        raise ProtocolError("Missing or ambiguous authoritative CANN attempt")
    attempt = matches[0]
    if not isinstance(attempt.get("status"), str) or not attempt["status"]:
        raise ProtocolError("Authoritative CANN attempt has no status")
    if attempt["status"] != "COMPLETED":
        raise EpisodeUnavailable("Authoritative CANN attempt did not complete")
    return attempt


def normalize_attempt(attempt, *, allow_missing_report=False):
    job_id = attempt.get("job_id")
    evidence = attempt.get("evidence")
    report = evidence.get("report") if isinstance(evidence, dict) else None
    if allow_missing_report and report is None:
        return None
    if not isinstance(job_id, str) or not job_id or not isinstance(report, dict):
        raise ProtocolError("Authoritative CANN report/job identity is missing")
    ops = report.get("ops")
    if not isinstance(ops, list) or len(ops) != 1 or not isinstance(ops[0], dict):
        raise ProtocolError("Expected exactly one CANN operator report")
    op = ops[0].get("op")
    if not isinstance(op, str) or not op:
        raise ProtocolError("CANN report has no operator identity")
    try:
        return normalize_result({"job": {"job_id": job_id}, "result": report}, job_id=job_id, op=op)
    except EvaluatorProtocolError as exc:
        raise ProtocolError(str(exc)) from exc


def _scored_history(rows, score_for):
    for row in rows:
        if row.get("status") != "COMPLETED" or (row.get("verdict") or {}).get("execution_status") != "completed":
            continue
        score = score_for(row)
        if score is not None:
            yield row, score


def select_submission(evaluation, mode, score_for):
    """Return the episode score and its ledger key, independently of local credit."""
    attempts, failure = _completed_attempts(evaluation)
    if mode in {"terminal_only", "terminal_eval_delta"}:
        submissions = (row for row in reversed(attempts) if row.get("final") is False)
        for row, score in _scored_history(submissions, score_for):
            return score, row["key"]
        return Score(0.0, {"no_scored_submission": 0.0}), None

    if mode in {"best", "best_eval_delta"} and evaluation.get("deadline_snapshot"):
        # A recovered snapshot has no Pipeline decision. A recheck replaces
        # the earlier score for the same source, even when it is lower.
        candidates = {row["source_hash"]: (score, row["key"]) for row, score in _scored_history(attempts, score_for)}
        return max(reversed(candidates.values()), key=lambda item: item[0].reward,
                   default=(Score(0.0, {"no_scored_submission": 0.0}), None))

    if evaluation.get("task_outcome") == "no_valid_candidate" and (not attempts or failure):
        return Score(0.0, {"no_candidate": 0.0}), None
    row = _authoritative_attempt(evaluation, attempts)
    score = score_for(row)
    if score is None:
        raise EpisodeUnavailable("CANN infrastructure failure is not a model reward")
    return score, row["key"]


def score_evaluation(evaluation, scorer, *, mode):
    def score_for(row):
        result = normalize_attempt(row)
        if result.infrastructure_failure or result.retryable:
            return None
        return _score_result(result, scorer)

    return select_submission(evaluation, mode, score_for)


def _score_result(result, scorer):
    score = validate_score(scorer(result))
    if result.verdict == "anti_hack_fail":
        return Score(score.reward + ANTI_HACK_PENALTY,
                     score.components | {"anti_hack_penalty": ANTI_HACK_PENALTY})
    return score
