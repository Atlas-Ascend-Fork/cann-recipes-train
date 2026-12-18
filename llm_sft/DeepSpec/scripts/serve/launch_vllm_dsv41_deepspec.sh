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
#
# DeepSpec DSV4.1 online-training producer entry script.
#
# On the host it prepares the image, target model and container, then starts the
# producer inside the container. Inside the container it starts vLLM directly.
# An existing local Mooncake master is reused. If it is not reachable, the
# script starts one locally. It never kills an existing master.
# To manage Mooncake separately, start it before running:
#   mooncake_master --port 50051
# Then run:
#   bash scripts/serve/launch_vllm_dsv41_deepspec.sh
#
# The four capture IDs 38,39,40 are DSV4.1 decoder states; 41 is the explicit
# final hc_collapse+norm sentinel. This script intentionally does not import or
# invoke speculators. Smoke-test one completion before starting training.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEEPSPEC_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
REPO_ROOT="$(cd "${DEEPSPEC_ROOT}/../.." && pwd)"

HOST_MODE=1
if [[ -f /.dockerenv || "${DEEPSPEC_INSIDE_CONTAINER:-0}" == "1" ]]; then
  HOST_MODE=0
fi

IMAGE_URL="https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSpec-train/deepspec_train_1123.tar"
MODEL_ID="${MODEL_ID:-Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8}"

IMAGE_TAR="${IMAGE_TAR:-}"
IMAGE_NAME="${IMAGE_NAME:-}"
CONTAINER_NAME="${CONTAINER_NAME:-}"
MODEL_PATH="${MODEL_PATH:-}"

MOONCAKE_LOCAL_HOSTNAME="${MOONCAKE_LOCAL_HOSTNAME:-$(hostname -I 2>/dev/null | awk '{print $1}')}"
MOONCAKE_MASTER_PORT="${MOONCAKE_MASTER_PORT:-50051}"
MOONCAKE_MASTER_SERVER="${MOONCAKE_MASTER_SERVER:-${MOONCAKE_LOCAL_HOSTNAME}:${MOONCAKE_MASTER_PORT}}"
MOONCAKE_GLOBAL_SEGMENT_SIZE="${MOONCAKE_GLOBAL_SEGMENT_SIZE:-8589934592}"
MOONCAKE_LOCAL_BUFFER_SIZE="${MOONCAKE_LOCAL_BUFFER_SIZE:-4294967296}"
PORT="${PORT:-8077}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv41}"
TP_SIZE="${TP_SIZE:-8}"
DP_SIZE="${DP_SIZE:-2}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-4096}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-$((MAX_PROMPT_LEN + 1))}"
DOWNLOAD_MODEL=1

log() {
  printf '[producer] %s\n' "$*"
}

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    printf 'Missing command: %s\n' "$1" >&2
    exit 1
  }
}

ensure_image() {
  require_cmd docker

  if docker image inspect "${IMAGE_NAME}" >/dev/null 2>&1; then
    log "image already loaded: ${IMAGE_NAME}"
    return
  fi

  : "${IMAGE_TAR:?Set IMAGE_TAR to the image tar path}"
  if [[ ! -f "${IMAGE_TAR}" ]]; then
    log "downloading image: ${IMAGE_TAR}"
    mkdir -p "$(dirname "${IMAGE_TAR}")"
    curl -L -C - -o "${IMAGE_TAR}" "${IMAGE_URL}"
  fi

  log "loading image: ${IMAGE_TAR}"
  docker load -i "${IMAGE_TAR}"
}

ensure_model() {
  if (( DOWNLOAD_MODEL == 0 )); then
    log "model download disabled: ${MODEL_PATH}"
    return
  fi

  require_cmd modelscope
  log "checking/downloading model: ${MODEL_ID} -> ${MODEL_PATH}"
  mkdir -p "${MODEL_PATH}"
  modelscope download --model "${MODEL_ID}" --local_dir "${MODEL_PATH}"
}

ensure_container() {
  if docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    if [[ "$(docker inspect -f '{{.State.Running}}' "${CONTAINER_NAME}")" != "true" ]]; then
      log "starting existing container: ${CONTAINER_NAME}"
      docker start "${CONTAINER_NAME}" >/dev/null
    else
      log "container already running: ${CONTAINER_NAME}"
    fi
    return
  fi

  log "creating container: ${CONTAINER_NAME}"

  docker run -itd --init \
    --name "${CONTAINER_NAME}" \
    --runtime ascend \
    --privileged \
    --ipc=host \
    --net=host \
    --shm-size=128g \
    --ulimit nproc=65535:65535 \
    --security-opt label=disable \
    --device=/dev/davinci0     --device=/dev/davinci1 \
    --device=/dev/davinci2     --device=/dev/davinci3 \
    --device=/dev/davinci4     --device=/dev/davinci5 \
    --device=/dev/davinci6     --device=/dev/davinci7 \
    --device=/dev/davinci8     --device=/dev/davinci9 \
    --device=/dev/davinci10    --device=/dev/davinci11 \
    --device=/dev/davinci12    --device=/dev/davinci13 \
    --device=/dev/davinci14    --device=/dev/davinci15 \
    --device=/dev/davinci_manager \
    --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    -v /home:/home \
    -v /data:/data \
    -v /etc/localtime:/etc/localtime \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /var/log/npu:/usr/slog \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /etc/hccn.conf:/etc/hccn.conf \
    -v /etc/hosts:/etc/hosts \
    -v /usr/bin/hostname:/usr/bin/hostname \
    -v "${REPO_ROOT}:${REPO_ROOT}" \
    -v "${MODEL_PATH}:${MODEL_PATH}:ro" \
    "${IMAGE_NAME}" /bin/bash
}

mooncake_reachable() {
  local master_host="${MOONCAKE_MASTER_SERVER%:*}"
  local master_port="${MOONCAKE_MASTER_SERVER##*:}"
  timeout 2 bash -c "</dev/tcp/${master_host}/${master_port}" 2>/dev/null
}

ensure_mooncake() {
  local master_host="${MOONCAKE_MASTER_SERVER%:*}"
  local master_port="${MOONCAKE_MASTER_SERVER##*:}"

  if mooncake_reachable; then
    log "reusing Mooncake master: ${MOONCAKE_MASTER_SERVER}"
    return
  fi

  if [[ "${master_host}" != "${MOONCAKE_LOCAL_HOSTNAME}" &&
        "${master_host}" != "127.0.0.1" &&
        "${master_host}" != "localhost" ]]; then
    printf 'Mooncake master is not reachable at %s; it is not local, so the script will not start it.\n' \
      "${MOONCAKE_MASTER_SERVER}" >&2
    exit 1
  fi

  log "starting local Mooncake master on port ${MOONCAKE_MASTER_PORT}"
  if (( HOST_MODE )); then
    docker exec -d "${CONTAINER_NAME}" bash -ic \
      "nohup mooncake_master --port ${MOONCAKE_MASTER_PORT} > /tmp/mc_master.log 2>&1 &"
  else
    nohup mooncake_master --port "${MOONCAKE_MASTER_PORT}" > /tmp/mc_master.log 2>&1 &
  fi

  local i
  for i in $(seq 1 10); do
    if mooncake_reachable; then
      log "Mooncake master ready: ${MOONCAKE_MASTER_SERVER}"
      return
    fi
    sleep 1
  done

  printf 'Mooncake master did not become ready at %s. Check /tmp/mc_master.log.\n' \
    "${MOONCAKE_MASTER_SERVER}" >&2
  exit 1
}

run_in_container() {
  local env_args=(
    -e "DEEPSPEC_INSIDE_CONTAINER=1"
    -e "MODEL_PATH=${MODEL_PATH}"
    -e "MOONCAKE_LOCAL_HOSTNAME=${MOONCAKE_LOCAL_HOSTNAME}"
    -e "MOONCAKE_MASTER_SERVER=${MOONCAKE_MASTER_SERVER}"
    -e "PORT=${PORT}"
    -e "SERVED_MODEL_NAME=${SERVED_MODEL_NAME}"
    -e "TP_SIZE=${TP_SIZE}"
    -e "DP_SIZE=${DP_SIZE}"
  )
  local name
  for name in \
    MOONCAKE_GLOBAL_SEGMENT_SIZE \
    MOONCAKE_LOCAL_BUFFER_SIZE \
    MAX_PROMPT_LEN \
    MAX_MODEL_LEN \
    MAX_NUM_BATCHED_TOKENS \
    MAX_NUM_SEQS \
    BLOCK_SIZE \
    GPU_MEMORY_UTILIZATION \
    EAGLE_AUX_HIDDEN_STATE_LAYER_IDS; do
    if [[ -n "${!name:-}" ]]; then
      env_args+=(-e "${name}=${!name}")
    fi
  done

  local quoted_args=""
  if (( $# > 0 )); then
    printf -v quoted_args ' %q' "$@"
  fi

  log "starting producer in container: ${CONTAINER_NAME}"
  docker exec -it "${env_args[@]}" "${CONTAINER_NAME}" bash -ic \
    "cd $(printf '%q' "${DEEPSPEC_ROOT}") && DEEPSPEC_INSIDE_CONTAINER=1 bash scripts/serve/launch_vllm_dsv41_deepspec.sh${quoted_args}"
}

SCRIPT_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --no-download-model)
      DOWNLOAD_MODEL=0
      shift
      ;;
    *)
      SCRIPT_ARGS+=("$1")
      shift
      ;;
  esac
done
set -- "${SCRIPT_ARGS[@]}"

if (( HOST_MODE )); then
  : "${MODEL_PATH:?Set MODEL_PATH to the existing model directory}"
  : "${CONTAINER_NAME:?Set CONTAINER_NAME to the existing container name}"
  require_cmd docker

  ensure_model
  if ! docker container inspect "${CONTAINER_NAME}" >/dev/null 2>&1; then
    : "${IMAGE_NAME:?Set IMAGE_NAME to the existing image name}"
    ensure_image
  fi
  ensure_container
  ensure_mooncake
  run_in_container "$@"
  exit 0
fi

: "${MODEL_PATH:?Set MODEL_PATH to the V4.1 model directory}"
: "${MOONCAKE_LOCAL_HOSTNAME:?Unable to auto-detect MOONCAKE_LOCAL_HOSTNAME; set it explicitly}"

ensure_mooncake

if (( MAX_MODEL_LEN < MAX_PROMPT_LEN + 1 )); then
  echo "MAX_MODEL_LEN must be at least MAX_PROMPT_LEN + 1 (${MAX_PROMPT_LEN} + 1)" >&2
  exit 2
fi

export MOONCAKE_LOCAL_HOSTNAME
export DEEPSPEC_ONLINE_VLLM_MODEL="${SERVED_MODEL_NAME}"

EAGLE_AUX_HIDDEN_STATE_LAYER_IDS="${EAGLE_AUX_HIDDEN_STATE_LAYER_IDS:-[38,39,40,41]}"

SPECULATIVE_CONFIG="$(printf '{"method":"extract_hidden_states","num_speculative_tokens":1,"draft_model_config":{"hf_config":{"eagle_aux_hidden_state_layer_ids":%s}}}' "${EAGLE_AUX_HIDDEN_STATE_LAYER_IDS}")"
KV_TRANSFER_CONFIG="$(cat <<JSON
{"kv_connector":"DeepSpecMooncakeConnector","kv_role":"kv_producer","kv_connector_module_path":"vllm_ascend.distributed.kv_transfer.deepspec_mooncake_connector","kv_connector_extra_config":{"mooncake":{"local_hostname":"${MOONCAKE_LOCAL_HOSTNAME}","metadata_server":"P2PHANDSHAKE","master_server_address":"${MOONCAKE_MASTER_SERVER}","global_segment_size":${MOONCAKE_GLOBAL_SEGMENT_SIZE},"local_buffer_size":${MOONCAKE_LOCAL_BUFFER_SIZE},"protocol":"tcp","device_name":"","num_writer_threads":1}}}
JSON
)"

exec vllm serve "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --data-parallel-size "${DP_SIZE}" \
  --enable-expert-parallel \
  --tokenizer-mode deepseek_v41 \
  --safetensors-load-strategy lazy \
  --quantization ascend \
  --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-16384}" \
  --max-num-seqs "${MAX_NUM_SEQS:-32}" \
  --block-size "${BLOCK_SIZE:-128}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.9}" \
  --enforce-eager \
  --no-enable-prefix-caching \
  --speculative-config "${SPECULATIVE_CONFIG}" \
  --kv-transfer-config "${KV_TRANSFER_CONFIG}" \
  "$@"
