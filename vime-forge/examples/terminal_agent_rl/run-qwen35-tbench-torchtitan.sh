#!/usr/bin/env bash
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


# Qwen3.5 + terminalbench: configure the experiment, then reuse the model entry.
set -euo pipefail
AGENTIC_ENTRY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$AGENTIC_ENTRY_DIR/../common/agenticrl.runtime.sh"
source "$AGENTIC_REPO_ROOT/scripts/torchtitan/common/launcher.sh"
VIME_RL_TASK="${VIME_RL_TASK:-terminalbench}"

MODEL=qwen35-4b
ENTRY_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)    need_val "$@"; MODEL="$2"; shift 2 ;;
        --)         ENTRY_ARGS+=("$@"); break ;;
        *)          ENTRY_ARGS+=("$1"); shift ;;
    esac
done
set -- "${ENTRY_ARGS[@]}"
case "$MODEL" in
    qwen35-4b) AGENTIC_RUN_PREFIX=qwen35-4B; CODEX_PROFILE=Qwen3.5-4B ;;
    qwen35-9b)
        AGENTIC_RUN_PREFIX=qwen35-9B; CODEX_PROFILE=Qwen3.5-9B
        # Entropy guard of the 9B recipe: KL-Cov on the old-actor anchor. TIS joins the
        # guard automatically (MODE=async), forming the strict IS factorization
        # exp(new-old_actor) * exp(old_actor-rollout) = exp(new-rollout).
        export VIME_RL_KL_COV="${VIME_RL_KL_COV:-on}"
        # The 9B model entry defaults to four TP=1 rollout engines; 16 concurrent trials
        # keeps four sessions per engine and covers the dynamic filter's backfill rounds.
        export VIME_RL_TRIAL_CONCURRENCY="${VIME_RL_TRIAL_CONCURRENCY:-16}"
        # TMax active-sampling equivalent: drop zero-variance groups after grading and
        # backfill until the batch carries signal. Easily-solved pilot tasks score
        # [1.0, 1.0] on every resample and would spin the backfill loop until the
        # rollout guard expires, so smoke runs can skip it (VIME_RL_DYNAMIC_FILTER=off).
        export VIME_RL_DYNAMIC_FILTER="${VIME_RL_DYNAMIC_FILTER:-on}" ;;
    *) die "unknown --model: $MODEL (qwen35-4b | qwen35-9b)" ;;
esac
configure_run "$@"

# These settings belong to this Qwen Agent experiment, not to the model interface.
export VIME_AGENT_CODEX_MODEL_PROFILE="${VIME_AGENT_CODEX_MODEL_PROFILE:-$CODEX_PROFILE}"
configure_agentic_runtime
source "$AGENTIC_COMMON_DIR/agenticrl.default.sh"
AGENTIC_ARGS+=(--vllm-tool-call-parser qwen3_coder --vllm-reasoning-parser qwen3)
if [[ "${VIME_RL_DYNAMIC_FILTER:-off}" == on ]]; then
    AGENTIC_ARGS+=(--dynamic-sampling-filter-path vime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std)
fi
source "$AGENTIC_REPO_ROOT/scripts/torchtitan/run-qwen35.sh" "$@"
