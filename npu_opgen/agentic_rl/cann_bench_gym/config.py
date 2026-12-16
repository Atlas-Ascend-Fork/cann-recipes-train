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

"""Driver-resolved, task-only configuration."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
import math

from .gym_episode import GymConnection

from .scoring import DEFAULT_SCORER, resolve_scoring

DISCOUNTED_CREDIT_MODES = frozenset({"discounted_delta", "discounted_score"})
INTERVAL_CREDIT_MODES = DISCOUNTED_CREDIT_MODES | {"terminal_eval_delta", "best_eval_delta"}


@dataclass(frozen=True)
class GymConfig(GymConnection):
    generation_read_timeout_seconds: float = 900.0
    credit_mode: str = "best"
    selected_truncate_to_submission: bool = True
    local_advantage_weight: float = 0.5
    credit_discount_gamma: float = 0.4
    scoring_function_path: str = DEFAULT_SCORER

    def __post_init__(self):
        super().__post_init__()
        if self.credit_mode == "selected":
            object.__setattr__(self, "credit_mode", "best")
        if self.credit_mode not in INTERVAL_CREDIT_MODES | {"best", "terminal_only"}:
            raise ValueError("Unknown Gym credit mode")
        if not isinstance(self.selected_truncate_to_submission, bool):
            raise ValueError("selected_truncate_to_submission must be a boolean")
        if (isinstance(self.local_advantage_weight, bool)
                or not math.isfinite(self.local_advantage_weight) or self.local_advantage_weight < 0):
            raise ValueError("local_advantage_weight must be finite and nonnegative")
        if isinstance(self.credit_discount_gamma, bool) or not 0 <= self.credit_discount_gamma <= 1:
            raise ValueError("credit_discount_gamma must be between 0 and 1")
        if not math.isfinite(self.generation_read_timeout_seconds) or self.generation_read_timeout_seconds <= 0:
            raise ValueError("Timeouts must be positive finite numbers")

    def resolve_scoring(self, values):
        return resolve_scoring(values, default_function_path=self.scoring_function_path)


def parse_sampling_extras(value):
    """Accept a CLI JSON object or a YAML/Python mapping."""
    if value is None:
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError("extra sampling params must be a JSON object with string keys")
    return deepcopy(value)


def resolve_sampling_extras(args, sampling=None):
    sampling = sampling or {}
    budget = getattr(args, "rollout_thinking_token_budget", None)
    if budget is None:
        budget = sampling.get("thinking_token_budget")
    return {
        "repetition_detection": {"min_pattern_size": 16, "max_pattern_size": 512, "min_count": 4},
        **({"thinking_token_budget": budget} if budget is not None else {}),
        **parse_sampling_extras(getattr(args, "rollout_extra_sampling_params", None)),
        **parse_sampling_extras(sampling.get("extra_sampling_params")),
    }


def validate_thinking_budget(args, config, budget):
    if budget is None:
        return
    if type(budget) is not int or budget < 0:
        raise ValueError("Gym thinking_token_budget must be a nonnegative integer")
    if (config.harness, config.protocol) != ("pi", "responses"):
        raise ValueError("Gym thinking-budget loss masking currently requires the Pi adapter")
    spec = getattr(args, "vllm_speculative_config", None)
    if spec and spec.get("method") != "mtp":
        raise ValueError("Gym thinking-budget loss masking only supports MTP for speculative decoding")
    reasoning = getattr(args, "vllm_reasoning_config", None)
    if isinstance(reasoning, str):
        reasoning = json.loads(reasoning)

    def field(name):
        return reasoning.get(name) if isinstance(reasoning, Mapping) else getattr(reasoning, name, None)

    if not all(field(f"reasoning_{edge}_token_ids") or field(f"reasoning_{edge}_str") for edge in ("start", "end")):
        raise ValueError("Gym thinking budget requires --vllm-reasoning-config with start/end boundaries")


def merge_sampling_extras(body, extras):
    return body | parse_sampling_extras(extras)
