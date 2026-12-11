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


# Configure the Terminal experiment, then reuse the selected model entry.
set -euo pipefail
AGENTIC_ENTRY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$AGENTIC_ENTRY_DIR/../common/agenticrl.runtime.sh"
source "$AGENTIC_REPO_ROOT/scripts/torchtitan/common/launcher.sh"
VIME_RL_TASK="${VIME_RL_TASK:-terminalbench}"
configure_run "$@"
configure_agentic_runtime

source "$AGENTIC_COMMON_DIR/agenticrl.default.sh"
source "$AGENTIC_REPO_ROOT/scripts/torchtitan/$AGENTIC_MODEL_SCRIPT"
