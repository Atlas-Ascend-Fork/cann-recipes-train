#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

readonly NPU_COMMIT=d2eb7d2c4f9be37d12237f344b9e242fe669dc22
readonly TITAN_COMMIT=086bf6c166ec85c1298eb5596fa9bf95f6a2d840

die() { printf '%s\n' "$*" >&2; exit 2; }

check_source() {
    local directory="$1" expected="$2" package="$3" actual
    actual=$(git -C "$directory" rev-parse HEAD) || die "Set the path to the locked $package checkout."
    [[ "$actual" == "$expected" ]] || die "$package requires $expected (found $actual)."
    git -C "$directory" diff --quiet HEAD -- "$package" || die "$package source has local tracked changes."
}

npu_root=$(cd -- "${TORCHTITAN_NPU_ROOT:-/opt/torchtitan-npu}" && pwd)
tt_root=$(cd -- "${TORCHTITAN_ROOT:-/opt/torchtitan}" && pwd)
if [[ "${SKIP_SOURCE_CHECK:-0}" != "1" ]]; then
    check_source "$npu_root" "$NPU_COMMIT" torchtitan_npu
    check_source "$tt_root" "$TITAN_COMMIT" torchtitan
fi

: "${HF_ASSETS_PATH:?Set HF_ASSETS_PATH to the local Qwen3.8-27B HF directory}"
: "${TOKENIZED_JSONL:?Set TOKENIZED_JSONL to the tokenized_merged.jsonl produced by prepare_agentic_data.py}"
: "${DUMP_FOLDER:?Set DUMP_FOLDER to a dedicated training output directory}"

[[ -r "$HF_ASSETS_PATH/chat_template.jinja" ]] || die "Mount the Qwen3.8 assets with chat_template.jinja."
[[ -r "$TOKENIZED_JSONL" ]] || die "TOKENIZED_JSONL is not readable: $TOKENIZED_JSONL"
index_json="${TOKENIZED_JSONL%.jsonl}.index.json"
[[ -r "$index_json" ]] || die "Companion index JSON is missing: $index_json"

HF_ASSETS_PATH=$(cd -- "$HF_ASSETS_PATH" && pwd)
TOKENIZED_JSONL="$(cd -- "$(dirname -- "$TOKENIZED_JSONL")" && pwd)/$(basename -- "$TOKENIZED_JSONL")"
mkdir -p -- "$DUMP_FOLDER"
DUMP_FOLDER=$(cd -- "$DUMP_FOLDER" && pwd)

cp="${CP:-8}"
nodes="${NNODES:-1}"
rank="${NODE_RANK:-0}"
nproc="${NPROC_PER_NODE:-16}"
grad_accum="${GRAD_ACCUM:-1}"
for value in "$cp" "$nodes" "$nproc" "$grad_accum"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || die "CP, NNODES, NPROC_PER_NODE, and GRAD_ACCUM must be positive integers."
done
[[ "$rank" =~ ^(0|[1-9][0-9]*)$ ]] && (( rank < nodes )) || die "NODE_RANK is outside NNODES."
world=$((nodes * nproc))
(( world % cp == 0 )) || die "world_size ($world) must be divisible by CP ($cp)."
dp=$((world / cp))
gbs=$((dp * grad_accum))

if [[ -n "${RECIPE_CONFIG:-}" ]]; then
    config="$RECIPE_CONFIG"
elif (( nodes >= 2 )); then
    config=qwen38_27b_agentic_256k_dual_node
elif [[ "${SEQ_LEN:-262144}" == "65536" ]]; then
    config=qwen38_27b_agentic_64k
else
    config=qwen38_27b_agentic_256k
fi

if (( nodes >= 2 )); then
    : "${NODE_RANK:?Set NODE_RANK to the local node rank (0 or 1)}"
    : "${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node address}"
    : "${MASTER_PORT:?Set MASTER_PORT to a free rendezvous port}"
fi

# Always use an explicit static rendezvous endpoint: `--standalone` builds the
# TCPStore URL from the container hostname, which does not resolve inside these
# containers (IPv6/gai error) and leaves rank>0 retrying until timeout.
dist=(--nnodes "$nodes" --nproc-per-node "$nproc" --max-restarts 0
      --rdzv-backend static --node-rank "$rank"
      --master-addr "${MASTER_ADDR:-127.0.0.1}" --master-port "${MASTER_PORT:-29851}")

cann_env="${ASCEND_SET_ENV_PATH:-${CANN_HOME:-/usr/local/Ascend/cann}/set_env.sh}"
if [[ ! -r "$cann_env" && -z "${ASCEND_SET_ENV_PATH:-}" && -z "${CANN_HOME:-}" ]]; then
    cann_env=/usr/local/Ascend/ascend-toolkit/set_env.sh
fi
[[ -r "$cann_env" ]] || die "Set ASCEND_SET_ENV_PATH to the CANN 9.2.0 set_env.sh."
# shellcheck source=/dev/null
source "$cann_env"

export TOKENIZED_JSONL HF_ASSETS_PATH DUMP_FOLDER
export CP="$cp" NNODES="$nodes" NPROC_PER_NODE="$nproc" DP_SHARD="$dp" GRAD_ACCUM="$grad_accum"
export VIRTUAL_OPTIMIZER="${VIRTUAL_OPTIMIZER:-1}"
export EPOCHS="${EPOCHS:-3}"
export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-300}"
export CHECKPOINT_KEEP="${CHECKPOINT_KEEP:-3}"
export PYTHONPATH="$here:$npu_root:$tt_root${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
export MULTI_STREAM_MEMORY_RESERVE="${MULTI_STREAM_MEMORY_RESERVE:-1}"

if (( nodes >= 2 )); then
    # Rank-to-rank HCCL/GLOO needs this node's data-plane address, not the
    # container-internal one. Callers should pass HCCL_IF_IP /
    # HCCL_SOCKET_IFNAME; the detection below is best effort only (the runtime
    # image may not ship `ip`, and a failed probe must never abort the launch).
    if [[ -z "${HCCL_IF_IP:-}" || -z "${HCCL_SOCKET_IFNAME:-}" ]] && command -v ip >/dev/null 2>&1; then
        pairs=$(ip -4 -o addr show 2>/dev/null | awk '$2 !~ /^(lo|docker|veth|br-|virbr)/ {print $2" "$4}' || true)
        if [[ -z "${HCCL_SOCKET_IFNAME:-}" ]]; then
            nic=$(printf '%s\n' "$pairs" | awk 'NF {print $1; exit}')
            if [[ -n "${nic:-}" ]]; then
                HCCL_SOCKET_IFNAME="$nic"
            fi
        fi
        if [[ -z "${HCCL_IF_IP:-}" && -n "${HCCL_SOCKET_IFNAME:-}" ]]; then
            addr=$(printf '%s\n' "$pairs" | awk -v nic="$HCCL_SOCKET_IFNAME" '$1 == nic {split($2, a, "/"); print a[1]; exit}')
            if [[ -n "${addr:-}" ]]; then
                HCCL_IF_IP="$addr"
            fi
        fi
    fi
    if [[ -n "${HCCL_IF_IP:-}" ]]; then export HCCL_IF_IP; fi
    if [[ -n "${HCCL_SOCKET_IFNAME:-}" ]]; then
        export HCCL_SOCKET_IFNAME
        export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-$HCCL_SOCKET_IFNAME}"
    fi
    printf 'Rank %s HCCL_IF_IP=%s HCCL_SOCKET_IFNAME=%s master=%s:%s\n' \
        "$rank" "${HCCL_IF_IP:-<auto>}" "${HCCL_SOCKET_IFNAME:-<auto>}" "$MASTER_ADDR" "$MASTER_PORT"
    # Optional cross-node tuning knobs; only applied when the caller sets them.
    if [[ -n "${HCCL_INTER_HCCS_DISABLE:-}" ]]; then export HCCL_INTER_HCCS_DISABLE; fi
    if [[ -n "${HCCL_BUFFSIZE:-}" ]]; then export HCCL_BUFFSIZE; fi
fi
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

if [[ -n "${DEVICES:-}" ]]; then
    export ASCEND_RT_VISIBLE_DEVICES="$DEVICES" NPU_VISIBLE_DEVICES="$DEVICES"
fi
case "${USE_SPID:-0}" in
    0) unset HCCL_LOGIC_SUPERPOD_ID ;;
    1) export HCCL_LOGIC_SUPERPOD_ID="spod_$rank" ;;
    *) die "USE_SPID must be 0 or 1." ;;
esac

if [[ -z "${CC:-}" || -z "${CXX:-}" ]]; then
    command -v g++ >/dev/null || die "Install a C++20 host compiler or set CC and CXX."
    compiler_dir=$(mktemp -d)
    trap 'rm -f -- "$compiler_dir/cxx20"; rmdir -- "$compiler_dir"' EXIT
    cat > "$compiler_dir/cxx20" <<'COMPILER'
#!/usr/bin/env bash
# Upgrade only -std=c++17 to -std=c++20 for Triton-Ascend host launchers.
args=()
for arg in "$@"; do
    if [[ "$arg" == -std=c++17 ]]; then arg=-std=c++20; fi
    args+=("$arg")
done
exec g++ "${args[@]}"
COMPILER
    chmod 700 "$compiler_dir/cxx20"
    export CC="${CC:-$compiler_dir/cxx20}" CXX="${CXX:-$compiler_dir/cxx20}"
fi

opts=(
    --module agentic_recipe
    --config "$config"
    --dump-folder "$DUMP_FOLDER"
    --parallelism.context-parallel-degree "$cp"
    --parallelism.data-parallel-shard-degree "$dp"
    --training.global-batch-size "$gbs"
    --debug.print-config
    --debug.save-config-file resolved_config.json
)
if [[ -n "${STEPS:-}" ]]; then
    opts+=(--training.steps "$STEPS" --lr-scheduler.total-steps "$STEPS")
fi
if [[ -n "${CHECKPOINT_INTERVAL:-}" ]]; then
    opts+=(--checkpoint.interval "$CHECKPOINT_INTERVAL")
fi
if [[ -n "${RESUME_DIR:-}" ]]; then
    export RESUME_DIR
    opts+=(--checkpoint.folder "$RESUME_DIR")
fi

printf 'Config %s, %s node(s), %s ranks/node, CP%s x FSDP%s, global batch %s, FLA=force_fp32\n' \
    "$config" "$nodes" "$nproc" "$cp" "$dp" "$gbs"
cd "$npu_root"
exec torchrun "${dist[@]}" --local-ranks-filter "${LOG_RANK:-0}" --tee 3 \
    --log-dir "$DUMP_FOLDER/torchrun" \
    "$here/agentic_recipe.py" "${opts[@]}" "$@"
