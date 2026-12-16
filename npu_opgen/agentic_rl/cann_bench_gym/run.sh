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

# Common Gym launcher. Prepare the Gym service separately.
set -euo pipefail
RECIPE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_ROOT="$(cd -- "$RECIPE_DIR/../../.." && pwd)"
ROOT="$TRAIN_ROOT/vime-forge"
fail() { echo "$*" >&2; exit 2; }
DRY_RUN=0
LOCAL_NAME=''
EXTRA_ARGS=()
while (( $# )); do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --local)
            [[ $# -ge 2 && -n "${2:-}" && "$2" != --* ]] || fail '--local needs a file name'
            LOCAL_NAME="$2"; shift 2 ;;
        -h|--help)
            printf '%s\n' \
                'Usage: bash <Gym model launcher> [--dry-run] [--local FILE] [-- EXTRA_ARGS...]' \
                'Required: MODEL_DIR, a running Gym service and its control credential (see README.md).' \
                'Shared defaults: 64K context, 32K response.' \
                '10 epochs, HF save every 8 steps, logprob chunk 256, loss recomputation and optimizer swap.' \
                'Default train_async.py enables TIS; TRAIN_ENTRYPOINT=train.py selects sync without automatic TIS.' \
                'CANN_ARCHIVE_DIR defaults to OUTPUT_DIR/rollout_jsonl; raw .pt dumps are opt-in.' \
                '--dry-run only prints argv; it does not load credentials, start Ray/Gym or access NPUs.' \
                '--local follows the Titan convention: relative names are under vime-forge/scripts/torchtitan/common/.'
            exit 0 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        *) fail "Unknown option: $1; pass training overrides after --" ;;
    esac
done
OVERRIDE_ARGS=()
if [[ -n "$LOCAL_NAME" ]]; then
    case "$LOCAL_NAME" in
        /*) LOCAL_SH="$LOCAL_NAME" ;;
        *) LOCAL_SH="$ROOT/scripts/torchtitan/common/$LOCAL_NAME" ;;
    esac
    [[ -f "$LOCAL_SH" ]] || fail "--local file does not exist: $LOCAL_SH"
    source "$LOCAL_SH"
fi
cd "$ROOT"
: "${TITAN_CONFIG:?Set TITAN_CONFIG or use a Gym model launcher}"
: "${MODEL_DIR:?Set MODEL_DIR to the HF model and tokenizer directory}"
PYTHON="${PYTHON:-python3}"
DATA_PATH="${DATA_PATH:-$RECIPE_DIR/data/train.jsonl}"
GYM_CONFIG="${GYM_CONFIG:-$RECIPE_DIR/config.yaml}"
RUN_NAME="${RUN_NAME:-${GYM_RUN_PREFIX:-gym}-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/cann_gym/$RUN_NAME}"
export CANN_ARCHIVE_DIR="${CANN_ARCHIVE_DIR:-$OUTPUT_DIR/rollout_jsonl}"
CONTEXT_LEN="${CONTEXT_LEN:-65536}"
RESPONSE_LEN="${RESPONSE_LEN:-32768}"
NUM_EPOCH="${NUM_EPOCH:-10}"
SAVE_INTERVAL="${SAVE_INTERVAL:-8}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-9216}"
for name in TRAIN_NPUS ROLLOUT_NPUS CP_SIZE VLLM_DP_SIZE CONTEXT_LEN RESPONSE_LEN \
    ROLLOUT_BATCH_SIZE SAMPLES_PER_PROMPT CONCURRENCY NUM_EPOCH SAVE_INTERVAL MAX_TOKENS_PER_GPU; do
    [[ "${!name:-}" =~ ^[1-9][0-9]*$ ]] || fail "$name must be a positive integer"
done
TOTAL_NPUS="${NPUS_PER_NODE:-$((TRAIN_NPUS + ROLLOUT_NPUS))}"
(( RESPONSE_LEN < CONTEXT_LEN )) || fail 'RESPONSE_LEN must be smaller than CONTEXT_LEN'
GLOBAL_BATCH_SIZE=$((ROLLOUT_BATCH_SIZE * SAMPLES_PER_PROMPT))
# Each engine has four ranks; internal vLLM DP does not change the engine count.
ROLLOUT_GPUS_PER_ENGINE=4
(( ROLLOUT_NPUS % ROLLOUT_GPUS_PER_ENGINE == 0 )) || fail 'ROLLOUT_NPUS must be a whole number of engines'
ENGINES=$((ROLLOUT_NPUS / ROLLOUT_GPUS_PER_ENGINE))
CONCURRENCY_PER_ENGINE=$(((CONCURRENCY + ENGINES - 1) / ENGINES))

export TRAIN_ENTRYPOINT="${TRAIN_ENTRYPOINT:-train_async.py}"
ASYNC_ARGS=()
if [[ "$TRAIN_ENTRYPOINT" == train_async.py ]]; then
    ASYNC_ARGS=(--use-tis --tis-clip 2.0 --tis-clip-low 0.0)
fi
[[ "$TRAIN_ENTRYPOINT" == train.py || "$TRAIN_ENTRYPOINT" == train_async.py ]] || fail 'TRAIN_ENTRYPOINT must be train.py or train_async.py'
export PYTHONPATH="$ROOT:$TRAIN_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_AOT_COMPILE=0
export VLLM_ASCEND_NPUGRAPH_CAPTURE_LIMIT="${VLLM_ASCEND_NPUGRAPH_CAPTURE_LIMIT:-512}"

GYM_ARGS=(--gym-generation-read-timeout-seconds 1200 --custom-config-path "$GYM_CONFIG")
if [[ -n "${GYM_ENVIRONMENT_URL:-}" ]]; then
    GYM_ARGS+=(--gym-environment-url "$GYM_ENVIRONMENT_URL")
fi
TENSORBOARD_ARGS=()
if [[ -n "${GYM_TENSORBOARD_PROJECT:-}" ]]; then
    TENSORBOARD_ARGS=(--use-tensorboard --tb-project-name "$GYM_TENSORBOARD_PROJECT" --tb-experiment-name "$RUN_NAME")
fi

TRAIN_CMD=("$PYTHON" -u -m npu_opgen.agentic_rl.cann_bench_gym.run
    --train-backend torchtitan --actor-num-nodes 1 --actor-num-gpus-per-node "$TRAIN_NPUS"
    --num-gpus-per-node "$TOTAL_NPUS" --rollout-num-gpus "$ROLLOUT_NPUS"
    --module vime.backends.torchtitan_utils.models.qwen3_5 --config "$TITAN_CONFIG"
    --freeze-params-name-list vision_encoder
    --train-env-vars '{"TORCH_NPU_DEVICE_CAPABILITY":"0.0","MULTI_STREAM_MEMORY_REUSE":"2"}'
    --parallelism.data_parallel_replicate_degree 1 --parallelism.data_parallel_shard_degree 1
    --parallelism.tensor_parallel_degree 1 --parallelism.pipeline_parallel_degree 1
    --parallelism.context_parallel_degree "$CP_SIZE" --parallelism.context_parallel_load_balancer None
    --hf-checkpoint "$MODEL_DIR" --training.seq_len "$CONTEXT_LEN"
    --experiment-name "$RUN_NAME"
    # Input rows are materials, not chat prompts. Gym renders the actual messages.
    --prompt-data "$DATA_PATH" --input-key input --metadata-key metadata --rollout-shuffle
    --num-epoch "$NUM_EPOCH" --rollout-batch-size "$ROLLOUT_BATCH_SIZE"
    --n-samples-per-prompt "$SAMPLES_PER_PROMPT" --global-batch-size "$GLOBAL_BATCH_SIZE" --micro-batch-size 1
    --rollout-max-context-len "$CONTEXT_LEN" --rollout-max-response-len "$RESPONSE_LEN"
    --rollout-temperature 0.6 --rollout-top-p 1 --rollout-top-k -1
    --rollout-extra-sampling-params '{"repetition_detection":{"min_pattern_size":16,"max_pattern_size":512,"min_count":4}}'
    --rollout-num-gpus-per-engine "$ROLLOUT_GPUS_PER_ENGINE" --vllm-data-parallel-size "$VLLM_DP_SIZE"
    --vllm-max-model-len "$CONTEXT_LEN" --vllm-server-concurrency "$CONCURRENCY_PER_ENGINE"
    --vllm-max-num-seqs 32 --vllm-gpu-memory-utilization 0.7
    --rollout-seed 1234 --vllm-max-logprobs 20
    --vllm-tool-call-parser qwen3_coder --vllm-language-model-only --vllm-logprobs-mode processed_logprobs
    --vllm-reasoning-parser qwen3
    --vllm-reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
    --vllm-compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
    --vllm-additional-config '{"weight_nz_mode":0}'
    --no-vllm-async-scheduling --vllm-enable-prefix-caching
    --vllm-weight-sync-mode native --no-vllm-weight-sync-packed --update-weight-buffer-size 134217728
    --calculate-per-token-loss --balance-data --use-dynamic-batch-size --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU"
    --log-probs-chunk-size 256 --recompute-loss-function
    # Retain both CP kernels when adding optimizer swap; the recipe provides full activation recomputation.
    --override.imports torchtitan_npu.override.qwen3_5.varlen_attention.asc_cp,torchtitan_npu.override.qwen3_5.gated_delta.context_parallel,torchtitan_npu.override.common.optimizer.swap_optimizer
    --optimizer.implementation fused --advantage-estimator grpo
    --optimizer.param-groups.0.optimizer-kwargs.lr "${LR:-1e-6}" --eps-clip 0.2 --eps-clip-high 0.28
    --kl-loss-coef 0 --kl-coef 0 --entropy-coef 0
    --save "$OUTPUT_DIR/checkpoints" --save-interval "$SAVE_INTERVAL" --checkpoint.interval "$SAVE_INTERVAL"
    --checkpoint.load-only --save-hf "$OUTPUT_DIR/checkpoints/rollout_{rollout_id}"
    "${GYM_ARGS[@]}" "${TENSORBOARD_ARGS[@]}"
    "${ASYNC_ARGS[@]}" "${OVERRIDE_ARGS[@]}" "${EXTRA_ARGS[@]}")
if (( DRY_RUN )); then
    printf '%q ' "${TRAIN_CMD[@]}"
    printf '\n'
    exit 0
fi
[[ -d "$MODEL_DIR" && -f "$DATA_PATH" ]] || fail 'Check MODEL_DIR and DATA_PATH paths'
if [[ -n "${GYM_TENSORBOARD_PROJECT:-}" ]]; then
    "$PYTHON" -c 'from torch.utils.tensorboard import SummaryWriter' || fail 'Install tensorboard in the training environment before launch'
fi
[[ -f "$GYM_CONFIG" ]] || fail 'GYM_CONFIG does not exist'
[[ -n "${VIME_GYM_CONTROL_TOKEN:-}${VIME_GYM_CONTROL_TOKEN_FILE:-}" ]] || fail 'Set VIME_GYM_CONTROL_TOKEN_FILE or VIME_GYM_CONTROL_TOKEN for the prepared Gym deployment'

mkdir -p "$OUTPUT_DIR"
export RAY_ADDRESS="${VIME_EXISTING_RAY_ADDRESS:-${RAY_ADDRESS:-local}}"
if [[ "$RAY_ADDRESS" == local ]]; then
    export VIME_PREPARED_ENV=1
    TRAIN_PYTHON="$PYTHON"
    export VIME_JSON_PYTHON="$TRAIN_PYTHON"
    MODE=sync
    if [[ "$TRAIN_ENTRYPOINT" == train_async.py ]]; then MODE=async; fi
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 "$((TOTAL_NPUS - 1))")}"
    VIME_RAY_TEMP_DIR="${VIME_RAY_TEMP_DIR:-/tmp/vime-cann-ray-s${VIME_SLOT:-0}}"
    source "$ROOT/scripts/torchtitan/common/launcher.sh"
    configure_run --
    # An occupied port is not ours to reclaim. Arm cleanup only for our own head.
    trap - EXIT
    if ray_port_busy; then
        die "Ray port ${VIME_RAY_PORT} is busy; choose a free VIME_SLOT"
    fi
    TMPDIR="${TMPDIR:-$VIME_WORKSPACE/tmp}"
    export VIME_LAUNCHER_RUN_ID TMPDIR TRITON_CACHE_DIR VIME_VLLM_PYTHON VIME_VLLM_EXECUTABLE
    export HCCL_HOST_SOCKET_PORT_RANGE HCCL_NPU_SOCKET_PORT_RANGE
    export MASTER_ADDR HF_HOME ASCEND_CACHE_PATH
    mkdir -p "$TMPDIR"
    unset RAY_ADDRESS
    trap reclaim_slot EXIT
    "$TRAIN_PYTHON" -m ray.scripts.scripts start "${RAY_HEAD_ARGS[@]}"
    export RAY_ADDRESS="${MASTER_ADDR}:${VIME_RAY_PORT}"
fi

# The driver supplies the same worker environment as single-turn, without
# putting the Gym control token in a shell command or a rerun log.
"${TRAIN_CMD[@]}" 2>&1 | tee "$OUTPUT_DIR/train.log"
