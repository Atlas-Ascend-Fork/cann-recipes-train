# SPDX-License-Identifier: Apache-2.0
FROM quay.io/ascend/cann@sha256:ea5a68973dbcad18af78b806e758da901e0839400d1282e8cb39971d2dccbd74 AS qwen-runtime

# Preserve the public CANN and Python dependency steps for Docker layer caching.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG INSTALL_RUNTIME=1
ARG TORCHTITAN_REPO=https://gitcode.com/GitHub_Trending/to/torchtitan.git
ARG TORCHTITAN_COMMIT=086bf6c166ec85c1298eb5596fa9bf95f6a2d840
ARG TORCHTITAN_NPU_REPO=https://gitcode.com/cann/torchtitan-npu.git
ARG TORCHTITAN_NPU_COMMIT=d2eb7d2c4f9be37d12237f344b9e242fe669dc22
ARG FLA_REPO=https://github.com/fla-org/flash-linear-attention.git

RUN if ! command -v git >/dev/null || ! command -v g++ >/dev/null; then \
      apt-get update && apt-get install -y --no-install-recommends ca-certificates git g++ && \
      rm -rf /var/lib/apt/lists/*; \
    fi

RUN set -eu; \
    if [[ "${INSTALL_RUNTIME}" == 1 ]]; then \
      python3 -m pip install --no-cache-dir --only-binary=:all: \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        'torch==2.14.0+cpu' 'torchvision==0.29.0+cpu'; \
      python3 -m pip install --no-cache-dir --only-binary=:all: \
        --extra-index-url https://triton-ascend.osinfra.cn/pypi/simple \
        'torch-npu @ https://cann-ai.obs.cn-north-4.myhuaweicloud.com/torchtitan-npu/pta_daily/20260918/torch_npu-2.14.0.dev20260918-cp312-cp312-manylinux_2_28_aarch64.whl#sha256=dabc2e33edfaada05e5edacc8bf8a6380d1543435af22a0d90d88ec4cb4affb6' \
        'triton==3.6.0' 'triton-ascend==3.6.0.post2' \
        'datasets==4.7.0' 'torchdata==0.11.0' 'torch-checkpointing==0.1.1' 'tyro==1.0.15' 'spmd-types==0.2.3' \
        'transformers==5.22.1' 'tokenizers==0.23.2' 'safetensors==0.8.0' \
        'attn-gym==0.0.16' 'einops==0.8.2' 'torchao==0.17.0' 'pillow==13.0.0' \
        'numpy==1.26.4' 'scipy==1.13.1' 'pyarrow==25.0.1' 'Jinja2==3.1.6' 'PyYAML==6.0.3' \
        'tensorboard==2.21.0' 'wandb==0.31.0' 'pybind11==3.0.4' 'ninja==1.13.0'; \
    elif [[ "${INSTALL_RUNTIME}" != 0 ]]; then \
      exit 2; \
    fi; \
    python3 -c 'import sys, importlib.metadata as m; assert sys.version_info[:2] == (3,12); expected = {"torch":"2.14.0+cpu","torch-npu":"2.14.0.dev20260918","triton-ascend":"3.6.0.post2","datasets":"4.7.0","torchdata":"0.11.0","tokenizers":"0.23.2","tyro":"1.0.15","spmd-types":"0.2.3"}; actual={k:m.version(k) for k in expected}; assert actual==expected, actual'

RUN python3 -m pip install --no-cache-dir --no-deps \
      'fla-core @ https://files.pythonhosted.org/packages/23/08/a1a16725117cddded90bb11afed4b31f23d97f7f554775e66af998818ef9/fla_core-0.6.0-py3-none-any.whl#sha256=b0708b70e0b119cd58a0a5146ea56cb175cef6ed969d8ac60267e3e077ce3ebd' \
      'flash-linear-attention @ https://files.pythonhosted.org/packages/3c/c1/ad271e49528b06c7032c35e6dca85592f96ef8390e6ce1b803d6b23eae0a/flash_linear_attention-0.6.0-py3-none-any.whl#sha256=6dec9735f8454523c13553622e98aff30152dde6586b4ac7d88010fbb7a06b5f'

LABEL org.opencontainers.image.source="https://gitcode.com/cann/torchtitan-npu" \
      org.opencontainers.image.revision="${TORCHTITAN_NPU_COMMIT}" \
      io.qwen.torchtitan.revision="${TORCHTITAN_COMMIT}" \
      io.qwen.fla.source="${FLA_REPO}"

ENV TORCHTITAN_NPU_ROOT=/opt/torchtitan-npu \
    TORCHTITAN_ROOT=/opt/torchtitan \
    CC=/usr/local/Ascend/cann-9.2.0/tools/ccec_compiler/bin/bisheng \
    CCC_OVERRIDE_OPTIONS="# +-std=c++20" \
    LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:${LD_LIBRARY_PATH}" \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN set -eu; \
    checkout_at() { \
      local directory="$1" repository="$2" commit="$3"; \
      git init -q "$directory"; \
      git -C "$directory" remote add origin "$repository"; \
      for attempt in 1 2 3; do \
        if git -C "$directory" -c http.version=HTTP/1.1 \
            -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=20 \
            fetch --depth 1 --no-tags origin "$commit"; then break; fi; \
        test "$attempt" != 3; \
      done; \
      git -C "$directory" -c advice.detachedHead=false checkout --detach FETCH_HEAD; \
      test "$(git -C "$directory" rev-parse HEAD)" = "$commit"; \
    }; \
    checkout_at "$TORCHTITAN_NPU_ROOT" "$TORCHTITAN_NPU_REPO" "$TORCHTITAN_NPU_COMMIT"; \
    checkout_at "$TORCHTITAN_ROOT" "$TORCHTITAN_REPO" "$TORCHTITAN_COMMIT"; \
    source /usr/local/Ascend/cann/set_env.sh; \
    python3 -m pip install --no-cache-dir --no-deps --no-build-isolation \
      -e "$TORCHTITAN_ROOT" -e "$TORCHTITAN_NPU_ROOT"

WORKDIR /recipe
COPY agentic_recipe.py run_train.sh check_config.py check_dcp_gloo.py /recipe/
RUN chmod +x /recipe/run_train.sh /recipe/check_config.py /recipe/check_dcp_gloo.py

ENTRYPOINT []
CMD ["/bin/bash"]

# Keep runtime defaults after the dependency layers so updates reuse cached layers.
ENV TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    TASK_QUEUE_ENABLE=1 \
    CPU_AFFINITY_CONF=1 \
    STREAMS_PER_DEVICE=32 \
    MULTI_STREAM_MEMORY_RESERVE=1
