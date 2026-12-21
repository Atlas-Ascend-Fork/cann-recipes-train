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


# Launch order: configure_run -> configure_agentic_runtime -> model script -> start_run.
# configure_run loads one file: --local, or scripts/launcher/common/local.sh by default.
# Its assignments override inherited environment values; launcher defaults fill gaps.
# configure_agentic_runtime applies --agent/--bundle, then config.py fills missing
# task values from agenticrl.default.sh. The model script reuses the configured launcher.
# start_run appends arguments in order: model args, AGENTIC_ARGS, OVERRIDE_ARGS,
# then arguments after --. The last occurrence of a scalar argument takes precedence.
set -euo pipefail
AGENTIC_ENTRY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$AGENTIC_ENTRY_DIR/../common/agenticrl.runtime.sh"
source "$AGENTIC_REPO_ROOT/scripts/launcher/common/launcher.sh"
VIME_RL_TASK="${VIME_RL_TASK:-terminalbench}"
configure_run "$@"
configure_agentic_runtime

# Keep the configured launcher functions and argument arrays in this shell.
source "$AGENTIC_REPO_ROOT/scripts/launcher/$AGENTIC_MODEL_SCRIPT"
