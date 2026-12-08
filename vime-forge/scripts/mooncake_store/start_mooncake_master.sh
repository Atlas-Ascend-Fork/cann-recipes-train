#!/bin/bash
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

command -v mooncake_master >/dev/null 2>&1 || {
    echo "mooncake_master is not available in PATH" >&2
    exit 127
}

LOG_DIR=/app/log
LOG_FILE="${LOG_DIR}/mooncake_master.log"
mkdir -p "${LOG_DIR}"

echo "Starting mooncake_master on port 50088"
nohup mooncake_master \
    --port 50088 \
    --eviction_high_watermark_ratio 0.9 \
    --eviction_ratio 0.1 \
    --default_kv_lease_ttl 11000 \
    --enable_offload true \
    --offload_on_evict true \
    --offload_force_evict false \
    --client_ttl 120 \
    >"${LOG_FILE}" 2>&1 &

MASTER_PID=$!
echo "mooncake_master started: pid=${MASTER_PID}, log=${LOG_FILE}"
