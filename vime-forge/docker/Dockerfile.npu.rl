#
# Ascend 950 RL image for Vime/TorchTitan.
# The public interpreter and uv-vllm use Torch 2.12; uv-train overrides
# Torch/Torch-NPU with 2.14 after inheriting the public environment.

ARG BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12-devel
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
WORKDIR /app

# TARGETARCH is supplied automatically by BuildKit from --platform.
ARG TARGETARCH
RUN case "${TARGETARCH:-$(uname -m)}" in \
      arm64|aarch64) echo aarch64 > /etc/vime_target_arch ;; \
      amd64|x86_64) echo x86_64 > /etc/vime_target_arch ;; \
      *) echo "ERROR: unsupported target architecture: ${TARGETARCH}" >&2; exit 1 ;; \
    esac

ARG CANN_RELEASE_BASE=https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/legacy/20261014093543763
ARG CANN_OPS_FILE_ARM64=Ascend-cann-950-ops_9.3.0~weekly.20261014.01_linux-aarch64.run
ARG CANN_OPS_FILE_AMD64=Ascend-cann-950-ops_9.3.0~weekly.20261014.01_linux-x86_64.run
ARG CANN_TOOLKIT_FILE_ARM64=Ascend-cann-toolkit_9.3.0~weekly.20261014.01_linux-aarch64.run
ARG CANN_TOOLKIT_FILE_AMD64=Ascend-cann-toolkit_9.3.0~weekly.20261014.01_linux-x86_64.run

ARG TORCH_RELEASE_BASE=https://pytorch-package.obs.cn-north-4.myhuaweicloud.com/pta/Daily
ARG TORCH_212_ARCHIVE_URL=${TORCH_RELEASE_BASE}/v2.12.0/20260923.1/pytorch_v2.12.0_py312.tar.gz
ARG TORCH_214_ARCHIVE_URL=${TORCH_RELEASE_BASE}/v2.14.0/20260923.1/pytorch_v2.14.0_py312.tar.gz
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_212_VERSION=2.12.0+cpu
ARG TORCH_214_VERSION=2.14.0+cpu

ENV DEBIAN_FRONTEND=noninteractive SOC_VERSION=ascend950dt_9582 PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 VIME_VENV=/app/uv-train VIME_ROLLOUT_VENV=/app/uv-vllm

# Bootstrap tools needed to fetch and validate sources before heavy installs.
RUN set -eux; \
    if command -v microdnf >/dev/null 2>&1; then PM=microdnf; else PM=yum; fi; \
    "${PM}" install -y --disablerepo=update --disablerepo=update-source \
      curl wget git gcc gcc-c++ make cmake ninja-build patch \
      openssl-devel libffi-devel pkgconfig tar gzip findutils; \
    "${PM}" clean all

RUN set -eux; \
    python3 -m pip install --upgrade pip setuptools wheel build uv; \
    git config --global http.version HTTP/1.1; \
    git config --global http.sslVerify false; \
    git config --global https.sslVerify false

# Keep this preparation layer dependent only on lockfiles, patch files, and
# requirements. Changes to application sources do not invalidate the
# source download and package-download layers.
COPY vime-forge/docker/release-lock.yaml /app/vime-forge/docker/release-lock.yaml
COPY vime-forge/docker/validate_release_lock.py /app/vime-forge/docker/validate_release_lock.py
COPY vime-forge/requirements.txt /app/vime-forge/requirements.txt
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
    git -C /app/vllm apply --whitespace=nowarn /app/npu_patch/vllm.patch; \
    python3 -c 'from pathlib import Path; root=Path("/app/vllm-ascend/vllm_ascend"); names=("ops/fused_moe/experts_selector.py", "ops/fused_moe/moe_mlp.py", "ops/register_custom_ops.py"); [(root/n).write_bytes((root/n).read_bytes().replace(b"\r\n", b"\n")) for n in names]'; \
    git -C /app/vllm-ascend apply --whitespace=nowarn /app/npu_patch/vllm-ascend.patch; \
    git -C /app/vllm-router apply --whitespace=nowarn /app/npu_patch/vllm-router.patch; \
    git -C /app/torchtitan-npu apply --whitespace=nowarn /app/npu_patch/torchtitan-npu.patch; \
    for repo in vllm vllm-ascend vllm-router torchtitan torchtitan-npu; do \
      git -C /app/${repo} submodule update --init --recursive; \
    done

# Install CANN only after all source and patch preparation succeeds.
RUN set -eux; \
    rm -rf /usr/local/Ascend/cann* /usr/local/Ascend/ascend-toolkit; \
    ARCH=$(cat /etc/vime_target_arch); \
    if [ "${ARCH}" = aarch64 ]; then OPS="${CANN_OPS_FILE_ARM64}"; TOOLKIT="${CANN_TOOLKIT_FILE_ARM64}"; \
    else OPS="${CANN_OPS_FILE_AMD64}"; TOOLKIT="${CANN_TOOLKIT_FILE_AMD64}"; fi; \
    mkdir -p /tmp/cann; cd /tmp/cann; \
    curl -fL --retry 5 -O "${CANN_RELEASE_BASE}/${OPS}"; \
    curl -fL --retry 5 -O "${CANN_RELEASE_BASE}/${TOOLKIT}"; \
    chmod +x ./*.run; \
    ./${TOOLKIT} --install --install-for-all --quiet; \
    ./${OPS} --install --install-for-all --quiet; \
    cd /app; \
    rm -rf /tmp/cann

# CPU Torch wheels come from the official PyTorch CPU index; the daily
# archives supply torch_npu.
RUN set -eux; \
    mkdir -p /opt/wheels/torch /opt/wheels/torch-npu/2.12 /opt/wheels/torch-npu/2.14; \
    python3 -m pip download --timeout 120 --retries 5 --no-deps --only-binary=:all: \
      --dest /opt/wheels/torch --index-url "${TORCH_INDEX_URL}" \
      "torch==${TORCH_212_VERSION}"; \
    python3 -m pip download --timeout 120 --retries 5 --no-deps --only-binary=:all: \
      --dest /opt/wheels/torch --index-url "${TORCH_INDEX_URL}" \
      "torch==${TORCH_214_VERSION}"; \
    curl -fL --retry 5 "${TORCH_212_ARCHIVE_URL}" | tar -xzf - -C /opt/wheels/torch-npu/2.12; \
    curl -fL --retry 5 "${TORCH_214_ARCHIVE_URL}" | tar -xzf - -C /opt/wheels/torch-npu/2.14; \
    ARCH=$(cat /etc/vime_target_arch); \
    mapfile -t TORCH < <(find /opt/wheels/torch -name "torch-2.12*+cpu-cp312-cp312-*${ARCH}.whl"); \
    mapfile -t TORCH_NPU < <(find /opt/wheels/torch-npu/2.12 -name "torch_npu-2.12*-cp312-cp312-*${ARCH}.whl"); \
    test "${#TORCH[@]}" = 1; test "${#TORCH_NPU[@]}" = 1; \
    python3 -m pip install --no-deps "${TORCH[0]}"; \
    python3 -m pip install --no-deps "${TORCH_NPU[0]}"; \
    rm -rf /root/.cache/pip

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    sed -E '/^(torch|torch_npu|torch-npu|torchvision|torchaudio|triton|triton_ascend|vllm-router)==/d' \
      /app/npu_patch/requirements.txt > /tmp/shared-requirements.txt; \
    python3 -m pip install --no-deps -r /tmp/shared-requirements.txt \
      --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi; \
    python3 -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
      torchvision==0.27.0+cpu torchaudio==2.11.0+cpu; \
    python3 -m pip install --no-deps --find-links https://triton-ascend.osinfra.cn/pypi/simple triton-ascend==3.2.1

# Keep package installation in a completed layer if memory-saver compilation fails.
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    cd /tmp/sgl-kernel-npu; \
    bash build.sh -a memory-saver; \
    ARCH=$(cat /etc/vime_target_arch); \
    python3 -m pip install --no-cache-dir --no-deps output/torch_memory_saver-*-linux_${ARCH}.whl; \
    rm -rf /tmp/sgl-kernel-npu

# Install the shared 2.12 inference stack. The uv environments use
# --system-site-packages, matching setup-dsv4-uv-env.sh.
RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    python3 -m pip install --no-cache-dir setuptools-rust; \
    sed '/^vllm-router/d' /app/vime-forge/requirements.txt > /tmp/vime-requirements.txt; \
    python3 -c "from importlib.metadata import version; print('torch=='+version('torch')); print('torch-npu=='+version('torch-npu'))" > /tmp/torch-constraints.txt; \
    python3 -m pip install -c /tmp/torch-constraints.txt -r /tmp/vime-requirements.txt

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.23.0 python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -e /app/vllm

RUN set -eux; \
    source /usr/local/Ascend/cann/set_env.sh; \
    COMPILE_CUSTOM_KERNELS=1 CMAKE_BUILD_TYPE=Release python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -e /app/vllm-ascend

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

ENV RUSTUP_DIST_SERVER=https://rsproxy.cn RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup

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
    rm -rf /root/.cargo /root/.rustup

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
    mapfile -t TRAIN_TORCH < <(find /opt/wheels/torch -name "torch-2.14*+cpu-cp312-cp312-*${ARCH}.whl"); \
    mapfile -t TRAIN_TORCH_NPU < <(find /opt/wheels/torch-npu/2.14 -name "torch_npu-2.14*-cp312-cp312-*${ARCH}.whl"); \
    test "${#TRAIN_TORCH[@]}" = 1; test "${#TRAIN_TORCH_NPU[@]}" = 1; \
    uv pip install --python /app/uv-train/bin/python --no-deps "${TRAIN_TORCH[0]}" "${TRAIN_TORCH_NPU[0]}"; \
    uv pip install --python /app/uv-train/bin/python --no-build-isolation --no-deps -e /app/torchtitan; \
    uv pip install --python /app/uv-train/bin/python --no-build-isolation --no-deps -e /app/torchtitan-npu; \
    uv pip install --python /app/uv-train/bin/python --no-build-isolation --no-deps -e /app/torchtitan-npu/experiments/torchao-npu; \
    /app/uv-train/bin/python -c 'import torch, torch_npu, torchao_npu; print("train", torch.__version__, torch_npu.__version__)'; \
    /app/uv-vllm/bin/python -c 'import torch, torch_npu, vllm, vllm_ascend, vllm_router; print("rollout", torch.__version__, torch_npu.__version__)'; \
    rm -rf /opt/wheels /app/npu_patch /root/.cache /tmp/*

# Application sources are supplied at runtime (see the README source setup).
# Only requirements, the release lock, validator, and patches are copied here.

ENTRYPOINT []
CMD ["/bin/bash"]
