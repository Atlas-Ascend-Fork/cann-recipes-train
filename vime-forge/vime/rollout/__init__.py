# Copyright 2026 Zhipu AI
# Copyright 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Rollout generation for Vime."""

# Lifecycle RPCs should reply quickly. Generation can include long tool calls.
WORKER_CONTROL_TIMEOUT_S = 120.0
WORKER_RESULT_TIMEOUT_S = 3600.0
