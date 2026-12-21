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

# AgenticRL launch defaults shared by SWE-Gym and Terminal/TMax.
# config.py reads these literal KEY=value assignments without executing Bash.
# Override them in the external --local file (see agenticrl.local.sh.example).

# Agent selection: codex or claude_code. The --agent option takes precedence.
VIME_RL_AGENT=codex

# Target number of concurrent trajectories. Used to derive per-engine
# --vllm-server-concurrency unless SERVER_CONCURRENCY or the CLI sets it.
VIME_RL_TRIAL_CONCURRENCY=512

# Sandbox startup fallbacks. The selected sandboxes.json can override both.
# Concurrency limits simultaneous sandbox preparations per generation process.
# Retries count all startup attempts, including the first one.
VIME_RL_BOOT_CONCURRENCY=128
VIME_RL_BOOT_RETRIES=3

# Time budgets in seconds: agent execution, task evaluation, and whole trajectory.
# The trajectory deadline is separate from the sandbox lifetime.
VIME_RL_AGENT_TIME_BUDGET_SEC=3600
VIME_RL_EVAL_TIMEOUT_SEC=3600
VIME_RL_ROLLOUT_GUARD_SEC=8400

# Checkpoint interval in rollouts (off disables automatic save arguments).
VIME_RL_SAVE_INTERVAL=6
# Trajectory dumps: rollout enables them; off disables the default dump.
VIME_RL_DUMP_MODE=rollout

# KL-Cov: on enables the penalty, ratio controls the fraction of eligible tokens
# selected, and coef weights their absolute log-probability difference.
VIME_RL_KL_COV=off
VIME_RL_KL_COV_RATIO=2e-3
VIME_RL_KL_COV_COEF=1.0
