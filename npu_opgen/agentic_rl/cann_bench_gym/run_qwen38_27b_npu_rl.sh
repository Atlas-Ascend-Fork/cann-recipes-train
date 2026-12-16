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

set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TITAN_CONFIG="${TITAN_CONFIG:-vime_qwen38_27b_cp}"
export TRAIN_NPUS="${TRAIN_NPUS:-8}" CP_SIZE="${CP_SIZE:-8}"
export ROLLOUT_NPUS="${ROLLOUT_NPUS:-8}" VLLM_DP_SIZE="${VLLM_DP_SIZE:-1}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}" SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-4}"
export CONCURRENCY="${CONCURRENCY:-32}"
export GYM_ENVIRONMENT_URL="${GYM_ENVIRONMENT_URL:-http://127.0.0.1:22124}"
export GYM_RUN_PREFIX="${GYM_RUN_PREFIX:-qwen38-27b-gym}"
export GYM_TENSORBOARD_PROJECT="${GYM_TENSORBOARD_PROJECT-qwen38-27b-gym}"
exec bash "$script_dir/run.sh" "$@"
