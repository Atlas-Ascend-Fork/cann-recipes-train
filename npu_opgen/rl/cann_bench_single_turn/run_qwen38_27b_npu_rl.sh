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
export TITAN_CONFIG="${TITAN_CONFIG:-vime_qwen38_27b_cp}"
export TRAIN_NPUS="${TRAIN_NPUS:-8}" CP_SIZE="${CP_SIZE:-8}"
export ROLLOUT_NPUS="${ROLLOUT_NPUS:-8}" ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-4}"
export CONTEXT_LEN="${CONTEXT_LEN:-65536}" RESPONSE_LEN="${RESPONSE_LEN:-65536}"
export THINKING_TOKEN_BUDGET="${THINKING_TOKEN_BUDGET:-32768}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}" SAMPLES_PER_PROMPT="${SAMPLES_PER_PROMPT:-4}"
# Vime multiplies this per-engine limit by the number of engines: 64 x 2 = 128.
export CONCURRENCY="${CONCURRENCY:-64}"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$script_dir/run_single_node_npu.sh" \
    --apply-chat-template-kwargs '{"reasoning_effort":"medium"}' \
    --router-policy round_robin \
    --vllm-max-num-seqs 64 \
    --update-weight-buffer-size 134217728 \
    "$@"
