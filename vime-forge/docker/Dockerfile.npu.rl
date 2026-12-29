#
# Ascend 950 RL image for Vime/TorchTitan.
# The public interpreter and uv-vllm use Torch 2.13; uv-train overrides
# Torch/Torch-NPU with 2.14 after inheriting the public environment.

ARG BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12-devel
FROM ${BASE_IMAGE}
LABEL org.opencontainers.image.licenses="Apache-2.0"

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /app

# TARGETARCH is supplied automatically by BuildKit from --platform.
ARG TARGETARCH
ARG CANN_RELEASE_BASE=https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261112000323608/
ARG CANN_OPS_FILE_PREFIX=Ascend-cann-950-ops_9.3.0~weekly.20261112.01_linux
ARG CANN_TOOLKIT_FILE_PREFIX=Ascend-cann-toolkit_9.3.0~weekly.20261112.01_linux

ARG TORCH_RELEASE_BASE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily
ARG TORCH_213_ARCHIVE_URL=${TORCH_RELEASE_BASE}/v2.13.0/20261112.1/pytorch_v2.13.0_py312.tar.gz
ARG TORCH_214_ARCHIVE_URL=${TORCH_RELEASE_BASE}/v2.14.0/20261110.1/pytorch_v2.14.0_py312.tar.gz
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG STRAW_QUEUE_VERSION=0.1.8
ARG TORCH_213_VERSION=2.13.0+cpu
ARG TORCH_214_VERSION=2.14.0+cpu

# Architecture-independent wheel prefixes; append the normalized ARCH in RUN.
ARG TORCH_213_WHEEL_PREFIX="torch-2.13*+cpu-cp312-cp312-*"
ARG TORCH_214_WHEEL_PREFIX="torch-2.14*+cpu-cp312-cp312-*"
ARG TORCH_NPU_213_WHEEL_PREFIX="torch_npu-2.13*-cp312-cp312-*"
ARG TORCH_NPU_214_WHEEL_PREFIX="torch_npu-2.14*-cp312-cp312-*"
ARG FLA_NPU_WHEEL_PREFIX=flash_linear_attention_npu_a5-26.10.0+feature-py3-none-manylinux_2_34_
ARG MEMORY_SAVER_WHEEL_PREFIX="torch_memory_saver-*-linux_"
ARG VLLM_TARGET_DEVICE=empty
ARG VLLM_VERSION_OVERRIDE=0.30.0
ARG COMPILE_CUSTOM_KERNELS=1
ARG CMAKE_BUILD_TYPE=Release
ARG FLA_NPU_RELEASE_BASE=https://mirrors.huaweicloud.com/ascend/repos/pypi/flash-linear-attention-npu-a5

ENV RUSTUP_DIST_SERVER=https://rsproxy.cn RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
ENV DEBIAN_FRONTEND=noninteractive SOC_VERSION=ascend950dt_9582 PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 VIME_VENV=/app/uv-train VIME_ROLLOUT_VENV=/app/uv-vllm

RUN case "${TARGETARCH:-$(uname -m)}" in \
      arm64|aarch64) echo aarch64 > /etc/vime_target_arch ;; \
      amd64|x86_64) echo x86_64 > /etc/vime_target_arch ;; \
      *) echo "ERROR: unsupported target architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac

# Bootstrap tools needed to fetch and validate sources before heavy installs.
RUN set -eux; \
    if command -v microdnf >/dev/null 2>&1; then PM=microdnf; else PM=yum; fi; \
    "${PM}" install -y --disablerepo=update --disablerepo=update-source \
      curl wget git gcc gcc-c++ make cmake ninja-build patch \
      openssl-devel libffi-devel pkgconfig tar gzip findutils rsync bash-completion htop; \
    "${PM}" clean all; \
    printf '%s\n' \
      'if [[ $- == *i* ]] && [ -r /usr/share/bash-completion/bash_completion ] && ! declare -p BASH_COMPLETION_VERSINFO >/dev/null 2>&1; then' \
      '  source /usr/share/bash-completion/bash_completion' \
      'fi' >> /root/.bashrc

RUN set -eux; \
    python3 -m pip install --upgrade pip setuptools wheel build uv; \
    git config --global http.version HTTP/1.1; \
    git config --global http.sslVerify false; \
    git config --global https.sslVerify false

# Cache the architecture-specific FLA-NPU wheel independently of source changes.
RUN set -eux; \
    ARCH=$(cat /etc/vime_target_arch); \
    FLA_NPU="${FLA_NPU_WHEEL_PREFIX}${ARCH}.whl"; \
    WHEEL_PATH="/opt/wheels/fla-npu/${FLA_NPU}"; \
    mkdir -p /opt/wheels/fla-npu; \
    curl -fL --connect-timeout 30 --retry 5 \
      "${FLA_NPU_RELEASE_BASE%/}/${FLA_NPU}" -o "${WHEEL_PATH}"; \
    python3 -m zipfile -t "${WHEEL_PATH}"

# Keep source downloads independent of application code and Python requirements.
COPY vime-forge/docker/release-lock.yaml /app/vime-forge/docker/release-lock.yaml
COPY vime-forge/docker/validate_release_lock.py /app/vime-forge/docker/validate_release_lock.py
COPY vime-forge/docker/npu_patch/ /app/npu_patch/

# Read patch bases from the release lock, and validate the actual patch files.
RUN python3 -m pip install PyYAML && \
    python3 /app/vime-forge/docker/validate_release_lock.py

RUN set -eux; \
    source /app/patch-commits.env; \
    rm -rf /app/vllm /app/vllm-ascend /app/vllm-router /app/torchtitan /app/torchtitan-npu; \
    fetch_source() { \
      target="$1"; repo="$2"; ref="$3"; commit="$4"; \
      git init "${target}"; git -C "${target}" remote add origin "${repo}"; \
      attempt=1; \
      until git -c http.version=HTTP/1.1 -c http.lowSpeedLimit=1000 \
          -c http.lowSpeedTime=120 -C "${target}" fetch --depth=1 origin "${ref}"; do \
        if [ "${attempt}" -ge 5 ]; then \
          echo "ERROR: failed to fetch ${repo} at ${ref} after ${attempt} attempts" >&2; \
          exit 1; \
        fi; \
        rm -rf "${target}/.git/objects/pack"; \
        sleep "$((attempt * 5))"; \
        attempt=$((attempt + 1)); \
      done; \
      git -C "${target}" checkout --detach FETCH_HEAD; \
      resolved=$(git -C "${target}" rev-parse HEAD); \
      if [ -n "${commit}" ]; then test "${resolved}" = "${commit}"; fi; \
      echo "Resolved ${repo} ${ref} -> ${resolved}"; \
    }; \
    fetch_source /app/vllm "${VLLM_REPO}" "${VLLM_REF}" "${VLLM_COMMIT}"; \
    fetch_source /app/vllm-ascend "${VLLM_ASCEND_REPO}" "${VLLM_ASCEND_REF}" "${VLLM_ASCEND_COMMIT}"; \
    fetch_source /app/vllm-router "${VLLM_ROUTER_REPO}" "${VLLM_ROUTER_REF}" "${VLLM_ROUTER_COMMIT}"; \
    fetch_source /app/torchtitan "${TORCHTITAN_REPO}" "${TORCHTITAN_REF}" "${TORCHTITAN_COMMIT}"; \
    fetch_source /app/torchtitan-npu "${TORCHTITAN_NPU_REPO}" "${TORCHTITAN_NPU_REF}" "${TORCHTITAN_NPU_COMMIT}"; \
    fetch_source /tmp/sgl-kernel-npu "${SGL_KERNEL_NPU_REPO}" "${SGL_KERNEL_NPU_REF}" "${SGL_KERNEL_NPU_COMMIT}"; \
    fetch_source /tmp/ops-transformer-pr15719 "${OPS_TRANSFORMER_REPO}" "${OPS_TRANSFORMER_REF}" "${OPS_TRANSFORMER_COMMIT}"; \
    fetch_source /tmp/ops-nn-pr21182 "${OPS_NN_REPO}" "${OPS_NN_REF}" "${OPS_NN_COMMIT}"; \
    for repo in vllm vllm-ascend vllm-router torchtitan torchtitan-npu; do \
      git -C /app/${repo} submodule update --init --recursive; \
    done

RUN set -eux; \
    git -C /app/vllm apply --whitespace=nowarn /app/npu_patch/vllm.patch; \
    git -C /app/vllm-ascend apply --whitespace=nowarn /app/npu_patch/vllm-ascend.patch; \
    git -C /app/vllm-router apply --whitespace=nowarn /app/npu_patch/vllm-router.patch; \
    git -C /app/torchtitan-npu apply --whitespace=nowarn /app/npu_patch/torchtitan-npu.patch

# Install CANN only after all source and patch preparation succeeds.
RUN set -eux; \
    rm -rf /usr/local/Ascend/cann* /usr/local/Ascend/ascend-toolkit; \
    ARCH=$(cat /etc/vime_target_arch); \
    OPS="${CANN_OPS_FILE_PREFIX}-${ARCH}.run"; \
    TOOLKIT="${CANN_TOOLKIT_FILE_PREFIX}-${ARCH}.run"; \
    mkdir -p /tmp/cann; cd /tmp/cann; \
    curl -fL --retry 5 -O "${CANN_RELEASE_BASE%/}/${OPS}"; \
    curl -fL --retry 5 -O "${CANN_RELEASE_BASE%/}/${TOOLKIT}"

RUN set -eux; \
    ARCH=$(cat /etc/vime_target_arch); \
    OPS="${CANN_OPS_FILE_PREFIX}-${ARCH}.run"; \
    TOOLKIT="${CANN_TOOLKIT_FILE_PREFIX}-${ARCH}.run"; \
    cd /tmp/cann; \
    chmod +x ./*.run; \
    ./${TOOLKIT} --install --install-for-all --quiet; \
    ./${OPS} --install --install-for-all --quiet; \
    cd /app; \
    rm -rf /tmp/cann

# Download CPU Torch wheels and Torch-NPU archives as independent cacheable layers.
RUN set -eux; \
    mkdir -p /opt/wheels/torch; \
    python3 -m pip download --timeout 120 --retries 5 --no-deps --only-binary=:all: \
      --dest /opt/wheels/torch --index-url "${TORCH_INDEX_URL}" \
      "torch==${TORCH_213_VERSION}"; \
    python3 -m pip download --timeout 120 --retries 5 --no-deps --only-binary=:all: \
      --dest /opt/wheels/torch --index-url "${TORCH_INDEX_URL}" \
      "torch==${TORCH_214_VERSION}"

RUN set -eux; \
    mkdir -p /opt/archives; \
    curl -fL --retry 5 "${TORCH_213_ARCHIVE_URL}" -o /opt/archives/pytorch-2.13.tar.gz; \
    curl -fL --retry 5 "${TORCH_214_ARCHIVE_URL}" -o /opt/archives/pytorch-2.14.tar.gz

RUN set -eux; \
    mkdir -p /opt/wheels/torch-npu/2.13 /opt/wheels/torch-npu/2.14; \
    tar -xzf /opt/archives/pytorch-2.13.tar.gz -C /opt/wheels/torch-npu/2.13; \
    tar -xzf /opt/archives/pytorch-2.14.tar.gz -C /opt/wheels/torch-npu/2.14; \
    ARCH=$(cat /etc/vime_target_arch); \
    mapfile -t TORCH < <(find /opt/wheels/torch -name "${TORCH_213_WHEEL_PREFIX}${ARCH}.whl"); \
    mapfile -t TORCH_NPU < <(find /opt/wheels/torch-npu/2.13 -name "${TORCH_NPU_213_WHEEL_PREFIX}${ARCH}.whl"); \
    test "${#TORCH[@]}" = 1; test "${#TORCH_NPU[@]}" = 1; \
    python3 -m pip install --no-deps "${TORCH[0]}"; \
    python3 -m pip install --no-deps "${TORCH_NPU[0]}"; \
    rm -rf /root/.cache/pip /opt/archives

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    cd /tmp/ops-transformer-pr15719; \
    bash build.sh --pkg --ops=indexer_quant_cache --soc=ascend950 --vendor_name=indexer_scale_alg -j4

RUN set -eux; \
    mkdir -p /opt/ascend-custom-ops; \
    source /usr/local/Ascend/cann/set_env.sh; \
    ARCH=$(cat /etc/vime_target_arch); \
    bash /tmp/ops-transformer-pr15719/build_out/cann-ops-transformer-indexer_scale_alg_linux-"${ARCH}".run --install-path=/opt/ascend-custom-ops; \
    test -d /opt/ascend-custom-ops/vendors/indexer_scale_alg_transformer/op_api/lib

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    cd /tmp/ops-transformer-pr15719; \
    bash build.sh --torch_extension --ops=indexer_quant_cache --vendor_name=indexer_scale_alg

RUN set -eux; \
    python3 -m pip install --force-reinstall --no-deps /tmp/ops-transformer-pr15719/build_out/cann_ops_transformer_indexer_scale_alg-*.whl; \
    rm -rf /tmp/ops-transformer-pr15719

ENV ASCEND_CUSTOM_OPP_PATH=/opt/ascend-custom-ops/vendors/indexer_scale_alg_transformer${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}} \
    LD_LIBRARY_PATH=/opt/ascend-custom-ops/vendors/indexer_scale_alg_transformer/op_api/lib/${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

# Build the dynamic_mx_quant_group package from the PR 21182 ops-nn fork.
# Keep compilation, wheel build and installation separate, matching indexer_quant_cache.
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    cd /tmp/ops-nn-pr21182; \
    bash build.sh --pkg --experimental --ops=dynamic_mx_quant_group --soc=ascend950 --vendor_name=mx_quant_group -j4

RUN set -eux; \
    mkdir -p /opt/ascend-custom-ops; \
    source /usr/local/Ascend/cann/set_env.sh; \
    ARCH=$(cat /etc/vime_target_arch); \
    bash /tmp/ops-nn-pr21182/build_out/cann-ops-nn-mx_quant_group_linux-"${ARCH}".run --install-path=/opt/ascend-custom-ops; \
    test -d /opt/ascend-custom-ops/vendors/mx_quant_group_nn/op_api/lib

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    cd /tmp/ops-nn-pr21182; \
    bash build.sh --torch_extension --experimental --ops=dynamic_mx_quant_group --vendor_name=mx_quant_group

RUN set -eux; \
    python3 -m pip install --force-reinstall --no-deps /tmp/ops-nn-pr21182/build_out/cann_ops_nn_mx_quant_group-*.whl; \
    rm -rf /tmp/ops-nn-pr21182

ENV ASCEND_CUSTOM_OPP_PATH=/opt/ascend-custom-ops/vendors/mx_quant_group_nn${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}} \
    LD_LIBRARY_PATH=/opt/ascend-custom-ops/vendors/mx_quant_group_nn/op_api/lib/${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

# Build the full MatMulV3 package at the pinned ops-nn commit.
# Keep fetch, compilation and installation separate, matching indexer_quant_cache.
RUN set -eux; \
    git clone --branch master --single-branch \
      https://gitcode.com/cann/ops-nn.git /tmp/ops-nn-matmul-2330e7d1; \
    git -C /tmp/ops-nn-matmul-2330e7d1 checkout --detach \
      2330e7d1573b7111d2c11e3b3ef0f75dc1848585; \
    test "$(git -C /tmp/ops-nn-matmul-2330e7d1 rev-parse HEAD)" = \
      2330e7d1573b7111d2c11e3b3ef0f75dc1848585

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    cd /tmp/ops-nn-matmul-2330e7d1; \
    bash build.sh --pkg --ops=mat_mul_v3 --soc=ascend950 --vendor_name=matmul_fix

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    mkdir -p /opt/ascend-custom-ops; \
    ARCH=$(cat /etc/vime_target_arch); \
    bash /tmp/ops-nn-matmul-2330e7d1/build_out/cann-ops-nn-matmul_fix_linux-"${ARCH}".run \
      --install-path=/opt/ascend-custom-ops; \
    test -d /opt/ascend-custom-ops/vendors/matmul_fix_nn/op_api/lib; \
    rm -rf /tmp/ops-nn-matmul-2330e7d1

ENV ASCEND_CUSTOM_OPP_PATH=/opt/ascend-custom-ops/vendors/matmul_fix_nn${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}} \
    LD_LIBRARY_PATH=/opt/ascend-custom-ops/vendors/matmul_fix_nn/op_api/lib/${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}

COPY vime-forge/requirements.txt /app/vime-forge/requirements.txt
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    sed -E '/^(torch|torch_npu|torch-npu|torchvision|torchaudio|torchcodec|torchao|triton|triton_ascend|vllm-router)==/d' \
      /app/vime-forge/requirements.txt > /tmp/shared-requirements.txt; \
    python3 -m pip install --no-deps -r /tmp/shared-requirements.txt \
      --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi

RUN set -eux; \
    python3 -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
      torchvision==0.28.0+cpu torchaudio==2.11.0+cpu torchcodec==0.14.0+cpu torchao==0.17.0+cpu

RUN set -eux; \
    python3 -m pip install --no-deps --find-links https://triton-ascend.osinfra.cn/pypi/simple triton-ascend==3.6.0

# Install into the public environment inherited by both uv environments.
RUN set -eux; \
    ARCH=$(cat /etc/vime_target_arch); \
    shopt -s nullglob; \
    FLA_NPU=(/opt/wheels/fla-npu/${FLA_NPU_WHEEL_PREFIX}${ARCH}.whl); \
    test "${#FLA_NPU[@]}" = 1; \
    python3 -m pip install --no-deps "${FLA_NPU[0]}"

# Keep package installation in a completed layer if memory-saver compilation fails.
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    cd /tmp/sgl-kernel-npu; \
    bash build.sh -a memory-saver; \
    ARCH=$(cat /etc/vime_target_arch); \
    python3 -m pip install --no-cache-dir --no-deps output/${MEMORY_SAVER_WHEEL_PREFIX}${ARCH}.whl; \
    rm -rf /tmp/sgl-kernel-npu

# Keep the installed Torch versions when installing the router wheel.
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    python3 -m pip install --no-cache-dir setuptools-rust; \
    python3 -c "from importlib.metadata import version; print('torch=='+version('torch')); print('torch-npu=='+version('torch-npu'))" > /tmp/torch-constraints.txt

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    VLLM_TARGET_DEVICE="${VLLM_TARGET_DEVICE}" VLLM_VERSION_OVERRIDE="${VLLM_VERSION_OVERRIDE}" python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -e /app/vllm

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    COMPILE_CUSTOM_KERNELS="${COMPILE_CUSTOM_KERNELS}" CMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE}" python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -e /app/vllm-ascend

# Configure Cargo to use the rsproxy sparse index instead of crates.io.
RUN mkdir -p /root/.cargo && \
    printf '%s\n' \
      '[source.crates-io]' \
      'replace-with = "rsproxy-sparse"' \
      '[source.rsproxy-sparse]' \
      'registry = "sparse+https://rsproxy.cn/index/"' \
      '[http]' \
      'timeout = 30' \
      'multiplexing = false' \
      > /root/.cargo/config.toml

# Build the Rust router wheel from the pinned source. Rust is installed only
# during image construction and its cache is removed afterwards.
RUN set -eux; \
    curl -fL --retry 5 --connect-timeout 15 --max-time 300 https://rsproxy.cn/rustup-init.sh -o /tmp/rustup-init.sh; \
    sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain stable

RUN set -eux; \
    source /root/.cargo/env; \
    cd /app/vllm-router; \
    python3 -m build; \
    python3 -m pip install --no-cache-dir -c /tmp/torch-constraints.txt dist/*.whl; \
    rm -rf /app/vllm-router/dist

# Use the Huawei Cloud mirror as the default package index for uv.
RUN mkdir -p /root/.config/uv && \
    printf '%s\n' '[[index]]' 'name = "huaweicloud"' \
      'url = "https://mirrors.huaweicloud.com/repository/pypi/simple"' 'default = true' \
      > /root/.config/uv/uv.toml

# Create the inference environment before overriding Torch for training.
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    uv venv /app/uv-vllm --python "$(command -v python3)" --system-site-packages; \
    uv pip install --python /app/uv-vllm/bin/python setuptools-rust; \
    SYSTEM_VLLM=$(command -v vllm); test -n "${SYSTEM_VLLM}"; \
    ln -sf "${SYSTEM_VLLM}" /app/uv-vllm/bin/vllm

# Training gets its own Torch 2.14 override and TorchTitan stack.
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    uv venv /app/uv-train --python "$(command -v python3)" --system-site-packages; \
    uv pip install --python /app/uv-train/bin/python setuptools-rust; \
    ARCH=$(cat /etc/vime_target_arch); \
    mapfile -t TRAIN_TORCH < <(find /opt/wheels/torch -name "${TORCH_214_WHEEL_PREFIX}${ARCH}.whl"); \
    mapfile -t TRAIN_TORCH_NPU < <(find /opt/wheels/torch-npu/2.14 -name "${TORCH_NPU_214_WHEEL_PREFIX}${ARCH}.whl"); \
    test "${#TRAIN_TORCH[@]}" = 1; test "${#TRAIN_TORCH_NPU[@]}" = 1; \
    uv pip install --python /app/uv-train/bin/python --no-deps "${TRAIN_TORCH[0]}" "${TRAIN_TORCH_NPU[0]}"; \
    uv pip install --python /app/uv-train/bin/python --no-build-isolation --no-deps -e /app/torchtitan; \
    uv pip install --python /app/uv-train/bin/python --no-build-isolation --no-deps -e /app/torchtitan-npu; \
    uv pip install --python /app/uv-train/bin/python --no-build-isolation --no-deps -e /app/torchtitan-npu/experiments/torchao-npu; \
    /app/uv-train/bin/python -c 'import torch, torch_npu, torchao_npu; print("train", torch.__version__, torch_npu.__version__)'; \
    /app/uv-vllm/bin/python -c 'import torch, torch_npu, vllm, vllm_ascend, vllm_router; print("rollout", torch.__version__, torch_npu.__version__)'; \
    rm -rf /opt/wheels /app/npu_patch /tmp/*

# Reuse the router's Rust toolchain for Straw's ARM64 source build.
RUN set -eux; \
    source /root/.cargo/env; \
    ARCH=$(cat /etc/vime_target_arch); \
    if [ "${ARCH}" = aarch64 ]; then \
      CARGO_NET_GIT_FETCH_WITH_CLI=true uv pip install --python /app/uv-train/bin/python \
        --no-binary straw-queue "straw-queue==${STRAW_QUEUE_VERSION}"; \
    else \
      uv pip install --python /app/uv-train/bin/python "straw-queue==${STRAW_QUEUE_VERSION}"; \
    fi; \
    /app/uv-train/bin/python -c 'from straw.coordinator import Coordinator'; \
    rm -rf /root/.cache

# Application sources are supplied at runtime (see the README source setup).
# Only the requirements, NPU patches, release lock, and validator are copied here.

ENTRYPOINT []
CMD ["/bin/bash"]
