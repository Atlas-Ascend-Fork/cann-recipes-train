#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
set -euo pipefail

# The shared launcher calls this hook after loading --local.
configure_task_options() {
    TASK_LAUNCH_ARGS=("$@")
    DSV41_MODEL=${DSV41_MODEL:-${DSV41_MODEL_PATH:?Set DSV41_MODEL to a DeepSeek V4.1 vision checkpoint}}
    DSV41_RECIPE=${DSV41_RECIPE:-vime_dsv41_flash_vl}
    ENABLE_ENGRAM=${ENABLE_ENGRAM:-0}
    local data_root=${VIME_DATA_ROOT:-${VIME_WORKSPACE:-/tmp/vime}/data}
    DATASET=${DATASET:-${DATA_PATH:-${GEO3K_TRAIN_DATA:-${data_root}/geo3k_imgurl/train.parquet}}}
    OVERRIDE_ARGS=(
        --input-key problem --label-key answer --rm-type deepscaler
        --multimodal-keys '{"image":"images"}' --vllm-limit-mm-per-prompt '{"image":1}'
        "${OVERRIDE_ARGS[@]}"
    )
}

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)/scripts/torchtitan/run-dsv41.sh" "$@"
