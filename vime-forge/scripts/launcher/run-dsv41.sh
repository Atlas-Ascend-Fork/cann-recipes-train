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

# Full DeepSeek V4.1 Flash text RL: 8 x 8 training NPUs and 1 x 8 rollout NPUs.
# Replace each xxx with a node IP (Ray head first). Run this script on every node.
# Mount the full checkpoint under /home/models and dapo-math-17k.jsonl under /tmp/vime/data.
# Keep DSV41_MODEL, DSV41_RECIPE and ENABLE_ENGRAM consistent when switching checkpoints.
set -euo pipefail

source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)/common/launcher.sh"
VIME_TRAIN_ENV=${VIME_TRAIN_ENV:-${VIME_VENV:-/app/uv-train}}
VIME_VLLM_ENV=${VIME_VLLM_ENV:-${VIME_ROLLOUT_VENV:-/app/uv-vllm}}
VIME_MODEL_ROOT=${VIME_MODEL_ROOT:-/home/models}
NODE_IP_LIST="${NODE_IP_LIST:-xxx xxx xxx xxx xxx xxx xxx xxx xxx}"
NPUS_PER_NODE=${NPUS_PER_NODE:-8}
ROLLOUT_NODE_NUM=${ROLLOUT_NODE_NUM:-1}
configure_run "$@"

# The release image supplies the native V4.1 operators in the custom_transformer vendor.
opp_path=${ASCEND_OPP_PATH:-/usr/local/Ascend/cann-9.3.0/opp}
vendor="${opp_path}/vendors/custom_transformer"
RT_ENV+=(
   "VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-1}"
   "HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-CCU_SCHED}"
   "ASCEND_OPP_PATH=${opp_path}"
   "ASCEND_CUSTOM_OPP_PATH=${vendor}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
   "LD_LIBRARY_PATH=${vendor}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
)

# configure_run derives 8 training nodes, 8 NPUs per training node and 8 rollout NPUs.
VLLM_RANKS_PER_ENGINE=${VLLM_RANKS_PER_ENGINE:-${ROLLOUT_GPUS}}
SEQ_LEN=${SEQ_LEN:-4096}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-3072}
ROLLOUT_BATCH=${ROLLOUT_BATCH:-16}
N_SAMPLES=${N_SAMPLES:-4}
CP_DEGREE=${CP_DEGREE:-1}
ROLLOUT_PCP=${ROLLOUT_PCP:-1}

MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-$(( (SEQ_LEN + CP_DEGREE - 1) / CP_DEGREE ))}
if (( CP_DEGREE > 1 )); then
   SPMD_BACKEND=${SPMD_BACKEND:-spmd_types}
fi

ENABLE_ENGRAM=${ENABLE_ENGRAM:-1}
DSV41_MODEL=${DSV41_MODEL:-${DSV41_MODEL_PATH:-${VIME_MODEL_ROOT}/DeepSeek-V4.1-Flash-1017}}
DSV41_RECIPE=${DSV41_RECIPE:-vime_dsv41_flash_40layers_384experts_text_engram}

PLACEMENT_ARGS=(
   --actor-num-nodes "${ACTOR_NODE_NUM}"
   --actor-num-gpus-per-node "${ACTOR_GPUS}"
   --rollout-num-gpus "${ROLLOUT_GPUS}"
)

CKPT_ARGS=(
   --hf-checkpoint "${DSV41_MODEL}"
   --ref-load      "${DSV41_MODEL}"
)
add_when SAVE_ON on CKPT_ARGS -- \
   --save "${CKPT_DIR}" \
   --save-interval 20 \
   --checkpoint.keep_latest_k 2

ROLLOUT_ARGS=(
   --prompt-data "${DATASET:-${DATA_PATH:-${VIME_DATA_ROOT}/dapo-math-17k.jsonl}}"
   --input-key prompt
   --label-key label
   --apply-chat-template
   --rollout-shuffle
   --balance-data
   --rm-type math
   --num-rollout 200
   --rollout-batch-size "${ROLLOUT_BATCH}"
   --n-samples-per-prompt "${N_SAMPLES}"
   --global-batch-size "$((ROLLOUT_BATCH * N_SAMPLES))"
   --rollout-temperature 1
   --rollout-max-response-len "${MAX_RESPONSE_LEN}"
   --rollout-max-context-len "${SEQ_LEN}"
)

VLLM_ARGS=(
   --vllm-compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'
   --vllm-enable-prefix-caching
   --vllm-server-concurrency 1024
   --vllm-max-model-len "${SEQ_LEN}"
   --vllm-gpu-memory-utilization 0.8
   --vllm-block-size 128
   --vllm-kv-cache-dtype bfloat16
   --vllm-enable-expert-parallel
   --vllm-enable-ep-weight-filter
   --vllm-enable-scale-out
   --no-vllm-async-scheduling
   --vllm-quantization deepseek_v4_mxfp4
   --vllm-limit-mm-per-prompt '{"image":0}'
   --vllm-additional-config '{
      "multistream_engram_overlap":false,
      "enable_pcp_o_proj_weight_sharding":false,
      "enable_pcp_embedding_lmhead_weight_sharding":false
   }'
)
if [[ -n "${VLLM_CONFIG:-}" ]]; then
   VLLM_ARGS+=(--vllm-config "${VLLM_CONFIG}")
else
   VLLM_ARGS+=(--vllm-data-parallel-size "$((VLLM_RANKS_PER_ENGINE / ROLLOUT_PCP))"
               --rollout-num-gpus-per-engine "${VLLM_RANKS_PER_ENGINE}")
   if (( ROLLOUT_PCP > 1 )); then
      VLLM_ARGS+=(--vllm-prefill-context-parallel-size "$ROLLOUT_PCP")
   fi
fi
add_when ENABLE_ENGRAM 0 VLLM_ARGS -- \
   --vllm-hf-overrides '{"engram_layer_ids":[]}'

PERF_ARGS=(
   --fine-grained-memory-cleanup
   --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
   --parallelism.expert_parallel_degree "${EP_DEGREE:-64}"
   --parallelism.context_parallel_degree "${CP_DEGREE}"
   --per-sample-alignment "$((2 * CP_DEGREE))"
   --parallelism.spmd_backend "${SPMD_BACKEND:-partial_dtensor}"
   --use-rollout-routing-replay
)
if (( CP_DEGREE > 1 )); then
   PERF_ARGS+=(--parallelism.context_parallel_load_balancer doc_chunk)
fi
TRAINING_ARGS=(
   --training.seq_len "${SEQ_LEN}"
   --lr_scheduler.decay_type linear
   --lr_scheduler.min_lr_factor 1.0
   --lr_scheduler.warmup_steps 0
   --use-dynamic-batch-size
   --checkpoint.initial_load_in_hf_quantized
)
RECIPE_ARGS=(
   --use-block-mx-quant
   --module "${DSV41_MODULE:-vime.backends.torchtitan_utils.models.deepseek_v4_1}"
   --config "${DSV41_RECIPE}"
   --extension.quantization.recipe all_block_fp8 --extension.quantization.enable-quantized-training
   --extension.quantization.enable-mxfp4-qat --extension.quantization.li-quantization mxfp4
   --extension.quantization.enable-sparse-attention-quantization --extension.quantization.no-enable-fsdp-prequantize
)
# The two regexes differ because freeze matches training-side names, sync-exclude matches final HF names (post to_hf).
add_when ENABLE_ENGRAM 1 RECIPE_ARGS -- --enable-engram --freeze-params-name-list '(^|\.)engram\.table\.weight$' --sync-exclude-params-name-list '(^|[.])layers[.][0-9]+[.]engram[.]embed[.]weight$'
# Optional fixed EngramFetch capacity (row IDs per rank). The Engram recipe defaults to 98304.
add_when ENGRAM_MAX_TOKENS_PER_RANK nonempty RT_ENV -- "ENGRAM_MAX_TOKENS_PER_RANK=${ENGRAM_MAX_TOKENS_PER_RANK:-}"

GRPO_ARGS=(
   --advantage-estimator grpo
   --use-kl-loss
   --kl-loss-type low_var_kl
   --kl-loss-coef 0.0
   --entropy-coef 0.0
   --eps-clip 0.2
   --eps-clip-high 0.28
)
TB_ARGS=(--use-tensorboard)

TRAIN_ARGS=(
   "${PLACEMENT_ARGS[@]}" "${CKPT_ARGS[@]}"   "${ROLLOUT_ARGS[@]}" "${VLLM_ARGS[@]}"
   "${PERF_ARGS[@]}"      "${TRAINING_ARGS[@]}" "${RECIPE_ARGS[@]}"  "${GRPO_ARGS[@]}" "${TB_ARGS[@]}"
)
start_run
