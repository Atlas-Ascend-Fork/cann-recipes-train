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

"""Pure operator scoring; independent of evaluator requests and training runtimes."""

from __future__ import annotations

import inspect
import logging
import math
from dataclasses import dataclass
from importlib import import_module

from .protocol import EvaluationResult, normalize_speedup

logger = logging.getLogger(__name__)

BOX_COX_RHO = 0.5
BOX_COX_BETA = 0.05
FULL_ACCURACY_BONUS = 0.2
SPEEDUP_REWARD_MODES = ("piecewise_speedup", "box_cox", "bounded_ratio", "kernelvault")
DEFAULT_SPEEDUP_CAP = 4.0


def normalize_speedup_reward(mode: str) -> str:
    if isinstance(mode, str) and mode in SPEEDUP_REWARD_MODES:
        return mode
    raise ValueError(f"speedup_reward must be one of {', '.join(SPEEDUP_REWARD_MODES)}")


@dataclass(frozen=True)
class Score:
    reward: float
    components: dict[str, float]


def validate_score(score: Score) -> Score:
    """Reject broken policies without clipping their negative or unbounded rewards."""
    if not isinstance(score, Score) or not isinstance(score.components, dict):
        raise TypeError("scorer must return Score(reward, components)")
    if any(not isinstance(name, str) or not name for name in score.components):
        raise ValueError("score component names must be nonempty strings")
    for value in (score.reward, *score.components.values()):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("score reward and components must be finite numbers")
    if not math.isclose(math.fsum(score.components.values()), score.reward, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError("score components must sum to reward")
    return score


def box_cox_reward(speedup, *, op="", job_id=""):
    speedup = normalize_speedup(speedup, op=op, job_id=job_id)
    if speedup is None:
        return 0.0
    return BOX_COX_BETA * (speedup**BOX_COX_RHO - 1) / (2**BOX_COX_RHO - 1)


def _has_full_accuracy(result: EvaluationResult) -> bool:
    if result.verdict not in {"passed", "accuracy_fail"} or result.compiled is not True:
        return False
    if result.case_total <= 0 or result.case_pass != result.case_total:
        return False
    return True


def _allows_performance(result: EvaluationResult, accuracy: str) -> bool:
    if accuracy == "full":
        return _has_full_accuracy(result)
    return (
        result.verdict in {"passed", "accuracy_fail"}
        and result.compiled is True
        and 0 < result.case_pass <= result.case_total
    )


def _has_service_hap(result: EvaluationResult) -> bool:
    return any(
        detail.get("status") == "success"
        and isinstance(detail.get("perf"), dict)
        and detail["perf"].get("hap") is not None
        for detail in result.case_details
    )


def _mapped_speedup_reward(result: EvaluationResult, mode: str, speedup_cap: float | None) -> float:
    """Score measured successful cases; use the aggregate only when none have usable timings."""
    def valid(value):
        return normalize_speedup(value, op=result.op, job_id=result.job_id)

    def reward(speedup):
        if speedup_cap is not None:
            speedup = min(speedup, speedup_cap)
        if mode == "piecewise_speedup":
            if speedup < 0.001:
                return 0.0
            if speedup < 0.01:
                return 0.05 * (speedup - 0.001) / 0.009
            if speedup < 0.1:
                return 0.05 + 0.05 * (speedup - 0.01) / 0.09
            if speedup < 1.0:
                return 0.10 + 0.20 * (speedup - 0.1) / 0.9
            # Continuous at 1x; the squared-log increment is +1 at the speedup cap.
            return 0.30 + (math.log2(speedup) / math.log2(speedup_cap)) ** 2
        if mode == "box_cox":
            return box_cox_reward(speedup)
        if mode == "bounded_ratio":
            return 0.5 * speedup / (1 + speedup)
        log_speedup = max(0.0, math.log2(speedup))
        if mode == "kernelvault":
            return min(0.375 * log_speedup**2, 1.5)
        raise ValueError(f"Unknown speedup reward mode: {mode}")

    if result.case_total <= 0:
        return 0.0
    gains = []
    for detail in result.case_details:
        perf = detail.get("perf")
        if detail.get("status") != "success" or not isinstance(perf, dict):
            continue
        speedup = valid(perf.get("speedup"))
        if speedup is None:
            candidate, baseline = valid(perf.get("candidate_us")), valid(perf.get("baseline_us"))
            if candidate is not None and baseline is not None:
                speedup = valid(baseline / candidate)
        if speedup is not None:
            gains.append(reward(speedup))
    if gains:
        return math.fsum(gains) / result.case_total
    speedup = valid(result.speedup)
    passed = min(result.case_pass, result.case_total)
    if speedup is None or passed <= 0:
        return 0.0
    return reward(speedup) * passed / result.case_total


def _legacy_performance_reward(result: EvaluationResult) -> float:
    """Performance score for callers that do not select a curve."""
    successful = [d for d in result.case_details if d.get("status") == "success"]
    increments = []
    has_case_perf = False
    for detail in successful:
        perf = detail.get("perf") or {}
        if not isinstance(perf, dict):
            logger.warning(
                "invalid case perf ignored: op=%s, job_id=%s, case_id=%s, value=%r, type=%s",
                result.op,
                result.job_id,
                detail.get("case_id"),
                perf,
                type(perf).__name__,
            )
            perf = {}
        has_case_perf |= any(
            perf.get(k) is not None for k in ("candidate_us", "baseline_us", "hardware_bound_us", "speedup")
        )
        candidate, baseline, bound = (perf.get(k) for k in ("candidate_us", "baseline_us", "hardware_bound_us"))
        if all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (candidate, baseline, bound)):
            denominator = candidate + baseline - 2 * bound
            if denominator > 0:
                increments.append(0.5 * (baseline - bound) / denominator)
                continue
        increments.append(box_cox_reward(perf.get("speedup"), op=result.op, job_id=result.job_id))
    performance = sum(increments) / result.case_total
    if not has_case_perf and result.speedup is not None:
        performance = box_cox_reward(result.speedup, op=result.op, job_id=result.job_id)
        if result.case_pass < result.case_total:
            performance *= result.case_pass / result.case_total
    return performance


@dataclass
class ScoreResult:
    """CANN scoring policy and its per-run parameters."""

    full_accuracy_bonus: float | None = FULL_ACCURACY_BONUS
    performance_accuracy: str | None = "full"
    speedup_reward: str | None = None
    speedup_cap: float | None = None

    def __post_init__(self):
        if self.full_accuracy_bonus is None:
            self.full_accuracy_bonus = FULL_ACCURACY_BONUS
        if self.performance_accuracy is None:
            self.performance_accuracy = "full"
        if self.performance_accuracy not in ("full", "any_pass"):
            raise ValueError("performance_accuracy must be full or any_pass")
        bonus = self.full_accuracy_bonus
        if type(bonus) not in (int, float) or not math.isfinite(bonus) or bonus < 0:
            raise ValueError("full_accuracy_bonus must be a finite nonnegative number")
        cap = self.speedup_cap
        if cap is not None:
            if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 1:
                raise ValueError("speedup_cap must be a finite number greater than 1")
        if self.speedup_reward is not None:
            self.speedup_reward = normalize_speedup_reward(self.speedup_reward)
        if self.speedup_reward == "piecewise_speedup" and cap is None:
            self.speedup_cap = DEFAULT_SPEEDUP_CAP

    def score(self, result: EvaluationResult) -> Score:
        if result.infrastructure_failure or result.retryable:
            raise ValueError("infrastructure/retryable results must not be scored")
        base = (result.score or 0.0) / 100.0
        bonus = self.full_accuracy_bonus if _has_full_accuracy(result) else 0.0
        performance = 0.0
        # Service HAP already contributes to the base score.
        if _allows_performance(result, self.performance_accuracy) and not _has_service_hap(result):
            performance = self._performance_reward(result)
        components = {"base_reward": base, "full_accuracy_bonus": bonus, "performance_reward": performance}
        return Score(base + bonus + performance, components)

    def _performance_reward(self, result: EvaluationResult) -> float:
        if self.speedup_reward is None:
            return _legacy_performance_reward(result)
        return _mapped_speedup_reward(result, self.speedup_reward, self.speedup_cap)


def create_scorer(function_path: str, **options):
    module, _, name = function_path.rpartition(".")
    if not module or not name:
        raise ValueError("cann_scoring.function_path must be a dotted import path")
    factory = getattr(import_module(module), name)
    scorer = factory(**options)
    score = getattr(scorer, "score", None)
    if not callable(score) or inspect.iscoroutinefunction(score):
        raise TypeError("the scoring factory must return an object with a synchronous score(result) method")
    return scorer
