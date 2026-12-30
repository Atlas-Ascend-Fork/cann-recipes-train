# DeepSeek-V4 RL 训练部署

## 概述

DeepSeek团队发布了模型DeepSeek-V4技术报告，本实践基于DeepSeek技术报告在CANN平台上进行rl后训练适配，支持在昇腾`Ascend 950`平台部署。

本文介绍在 **Ascend 950DT 系列、Linux ARM** 环境下，使用 Vime 作为rl流程控制框架后端对接torchtitan和vllm分别作为rl训练及推理侧框架。

- 本实践的相关特性可参见 [基于鲲鹏CPU、昇腾950和灵衢协同的Agentic RL训练实践](https://atomgit.com/org/cann/recipes#/blog/train/llm_rl/kunpeng_ascend_agentic_rl/zh/kunpeng_ascend_agentic_rl_infrastructure.md)



## 1. 硬件与系统要求

产品型号：**Ascend 950DT 系列**

操作系统：**Linux ARM**（`aarch64`）

| 项目 | 要求 |
|---|---|
| 计算资源 | 用户根据模型显存、吞吐目标和实际设备自行确定训练与推理节点数量、每节点 NPU 数及并行配置 |
| 驱动与固件 | 与本次 RL 镜像内的 CANN 和 Ascend 950 硬件匹配；多节点使用一致版本 |
| 多机网络 | 节点间 Ray、Gloo、HCCL 通信互通；PD 分离还需满足跨节点 KV 传输要求 |
| 存储 | 足够容纳模型、数据和 checkpoint；多机训练节点共同访问同一份 checkpoint 存储 |

在每台宿主机检查系统架构和 NPU 状态：

```bash
uname -s       # 预期为 Linux
uname -m       # 预期为 aarch64
npu-smi info   # 检查设备、驱动及固件状态
```

镜像和依赖包应使用 Linux ARM 对应的构建。驱动、固件及 CANN 的具体版本以待提供的 RL 镜像配套要求为准。显存占用取决于镜像、模型精度、序列长度及并发，本文未提供实测性能数据。

## 2. 环境搭建

### 2.1.1 获取镜像

本节使用 ARM 镜像 `ascend_rl_cann9.3.0_dsv4_aarch_950_image:master_20261230`。如果无法访问[950DT ARM 镜像地址](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSeek/ascend_rl_cann9.3.0_dsv4_aarch_950_image_master_20261230.tar)，请按第 2.1.2 节自行构建。

若已下载镜像包，将其上传到 950 服务器的每个节点，并在每个节点执行：

```bash
docker load -i ascend_rl_cann9.3.0_dsv4_aarch_950_image_master_20261230.tar
```

### 2.1.2 从 Dockerfile 构建镜像

如果不使用上一节提供的预构建 tar 镜像，也可以从仓库中的 Dockerfile 重新构建环境。该 Dockerfile 使用 CANN 基础镜像，并在构建阶段按目标架构安装 CANN、 Torch/Torch-NPU、vLLM/vLLM-Ascend/vLLM Router、TorchTitan 和 TorchTitan-NPU。

该 Dockerfile 使用 Docker 自动提供的 `TARGETARCH`（旧版 Docker 则回退到 `uname -m`）根据目标架构选择 ARM 或 x86_64 的 CANN 安装包、Torch/Torch-NPU wheel 和 `torch_memory_saver` wheel。

在一台能够访问镜像仓库、代码仓库和软件包地址的 Ascend 950 主机上执行。Dockerfile 不依赖 BuildKit 专用语法，新旧版本 Docker 都可以使用普通 `docker build` 在当前主机架构上构建：

```bash
cd ${HOME_PATH}/cann-recipes-train

docker build \
  --build-arg OPS_PR_CACHE_KEY="$(date +%s)" \
  -f vime-forge/docker/Dockerfile.npu.rl \
  -t ascend_rl_cann9.3.0_dsv4_aarch_950_image:master_$(date +%Y%m%d) \
  .
```

`indexer_quant_cache` 和 `dynamic_mx_quant_group` 按 [release-lock.yaml](../../vime-forge/docker/release-lock.yaml) 中的官方 PR 链接拉取当前 HEAD。直接构建时，上述 `OPS_PR_CACHE_KEY` 参数会刷新源码下载层。一键构建脚本会自动检查 PR 的 HEAD，未变化时可复用缓存。其他组件仍按指定的 commit 或 tag 拉取，构建时会应用 `vime-forge/docker/npu_patch` 下的补丁。构建需要外网或对应的内部镜像代理。构建失败时可增加 `--progress=plain` 查看完整日志。

#### 一键构建并压平镜像

使用 [build-flat-image.sh](../../vime-forge/docker/build-flat-image.sh) 可以自动执行普通 `docker build`，保存原镜像配置，通过临时容器的 `docker export` 导出文件系统，再使用 `docker import --change` 恢复环境变量和启动配置。脚本最后用一次仅设置元数据的普通构建恢复 `SHELL`，并核对导入前后的配置、输出镜像大小变化。压平可去掉历史层中已删除文件占用的空间，实际缩减幅度取决于镜像内容。

在目标架构的 Linux 主机上运行，需要 Bash、Python 3 和 Docker 操作权限。脚本本身包含镜像构建步骤，无需先单独执行上面的 `docker build`：

```bash
cd "${HOME_PATH}/cann-recipes-train"

ARTIFACT_DIR=/data/dsv4-flat-build \
bash vime-forge/docker/build-flat-image.sh \
  ascend_rl_cann9.3.0_dsv4_aarch_950_image:master_$(date +%Y%m%d)
```

`ARTIFACT_DIR` 用于保存镜像配置和临时导出的 `rootfs.tar`，请放在空间充足的磁盘上；Docker 数据目录也需要容纳原始镜像和导入后的镜像。不设置时，脚本会在 `${TMPDIR:-/tmp}` 下创建带时间戳的目录。重复运行建议选择新的产物目录。

镜像名后的参数传给 `docker build`，例如覆盖基础镜像：

```bash
ARTIFACT_DIR=/data/dsv4-flat-build-custom \
bash vime-forge/docker/build-flat-image.sh \
  ascend_rl_cann9.3.0_dsv4_aarch_950_image:master_$(date +%Y%m%d) \
  --build-arg BASE_IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12-devel
```

镜像标签中的日期由 `date +%Y%m%d` 获取。默认保留以下两个镜像，可用于大小比较和回退：

| 镜像标签 | 用途 |
|---|---|
| `ascend_rl_cann9.3.0_dsv4_aarch_950_image:master_$(date +%Y%m%d)-layered` | 原始分层镜像；可通过环境变量 `BUILD_IMAGE` 指定其他名称 |
| `ascend_rl_cann9.3.0_dsv4_aarch_950_image:master_$(date +%Y%m%d)` | 压平并恢复配置后的最终镜像；由脚本第一个参数指定 |

脚本保留原镜像 `Config.Env` 中的全部环境变量，包括其中配置的 `PYTHONPATH`、`LD_LIBRARY_PATH`，并恢复启动命令、工作目录、用户等配置。`.bashrc`、`/etc/profile.d/` 和自定义算子环境脚本作为文件保留，但其中动态设置的变量仍需在运行时由对应 shell 加载，不会自动转换为镜像 `ENV`。

退出时脚本会清理临时容器和 `rootfs.tar`，配置文件保留在 `ARTIFACT_DIR`，包括 `source-image.json`、`environment.json`、`import-changes.json`，以及成功完成后的 `imported-image.json`。如果原镜像声明了 `VOLUME` 或 `HEALTHCHECK`，脚本会停止压平并保留原始镜像，避免静默丢失数据或配置。重新运行时可复用已成功构建的层，不要添加 `--no-cache`。

### 2.2 启动容器

在各个节点上通过如下脚本拉起容器，默认容器名为`ascend_rl`。请将权重路径和源码路径挂载到容器中。以下命令默认使用当天构建的镜像。若使用第 2.1.1 节的预构建镜像或其他日期构建的镜像，请将 `$(date +%Y%m%d)` 替换为镜像标签中的实际日期（例如 `20261230`）。

```bash
docker run -u root -itd --ulimit nproc=65535:65535 --ipc=host \
    --device=/dev/davinci0     --device=/dev/davinci1 \
    --device=/dev/davinci2     --device=/dev/davinci3 \
    --device=/dev/davinci4     --device=/dev/davinci5 \
    --device=/dev/davinci6     --device=/dev/davinci7 \
    --device=/dev/davinci_manager --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    --device=/dev/ummu \
    --device=/dev/uburma \
    -v /usr/local/sbin/urma_perftest:/usr/local/sbin/urma_perftest -v /usr/bin/urma_admin:/usr/bin/urma_admin \
    -v /usr/lib64:/usr/lib64 -v /usr/lib:/usr/lib \
    -v /home/:/home \
    -v /data/:/data \
    -v /etc/localtime:/etc/localtime \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/ascend_install.info:/etc/ascend_install.info -v /var/log/npu/:/usr/slog \
    -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
    -v /usr/local/dcmi:/usr/local/dcmi -v /usr/local/sbin:/usr/local/sbin \
    -v /etc/hccn.conf:/etc/hccn.conf -v /root/.pip:/root/.pip -v /etc/hosts:/etc/hosts \
    -v /usr/bin/hostname:/usr/bin/hostname \
    -v /etc/hixlep:/etc/hixlep \
    -v /lib/route.conf:/lib/route.conf \
    --net=host \
    --shm-size=128g \
    --privileged \
    --name ascend_rl ascend_rl_cann9.3.0_dsv4_aarch_950_image:master_$(date +%Y%m%d) /bin/bash
```

容器示例保留 Ascend 950 的 `/dev/ummu`、`/dev/uburma`、URMA 工具及通信配置挂载；按实际宿主机安装路径调整。多机场景的存储与 PD 通信资源要求见第 4.2、4.5 节。

进入容器：

```bash
docker exec -it ascend_rl bash
```

### 2.3 源码下载
HOME_PATH 由用户指定，下面以 /data 为例：

```bash
export HOME_PATH=/data
cd ${HOME_PATH}
git clone https://gitcode.com/cann/cann-recipes-train.git
cd ${HOME_PATH}/cann-recipes-train/vime-forge
```

### 2.4 训推环境版本介绍

后续命令均在容器内执行。镜像应预装与本仓库匹配的依赖和 DSV4 算子。训练与推理环境由启动器分别调用。环境构建脚本会让两个 venv 继承基础 Python 的公共包，并在训练 venv 中覆盖训练侧 Torch；rollout 的 `vllm` 可以是指向基础环境入口的符号链接。因此应检查实际 `vllm` 可执行文件，不能仅凭 venv 名称判断使用的 Torch 版本。

训推侧使用两个独立的运行环境，版本必须来自同一套镜像和兼容的 Ascend 950 软件栈：

| 环境 | 运行时路径 | 组件与版本要求 |
|---|---|---|
| 训练环境 | `/app/uv-train` | Python、PyTorch、torch_npu、TorchTitan、TorchTitan-NPU、TorchAO-NPU、Ray、Vime；具体版本以镜像提供的版本清单为准 |
| 推理环境 | `/app/uv-vllm` | Python、vLLM、vLLM-Ascend 及推理侧 PyTorch/torch_npu；当前运行时通过 `VLLM_VERSION` 默认使用 `0.30.0` |
| CANN | `/usr/local/Ascend/cann` | 训练和推理共同使用，路径需与 `local.sh` 中的 `VIME_CANN_HOME` 一致 |
| NNAL / ATB | `/usr/local/Ascend/nnal/atb` | 推理和通信相关运行库，路径需与 `VIME_NNAL_HOME` 一致 |

训练和推理环境中的 PyTorch、torch_npu、vLLM-Ascend 与 CANN 必须相互兼容，不能分别安装未经验证的版本。镜像提供者应补充实际版本号；在版本确定前，README 不假定具体的 PyTorch、torch_npu、TorchTitan 或 vLLM-Ascend 小版本。

使用预构建镜像可直接进入后续配置。需要从源码构建环境时，使用本节的 Dockerfile 构建流程。

## 3. 准备模型与数据

可以从 Hugging Face、ModelScope 等平台下载所需的模型和数据集。启动脚本默认从 `${VIME_MODEL_ROOT}` 读取模型、从 `${VIME_DATA_ROOT}` 读取数据集

### 3.1 权重准备

  下载[DeepSeek-V4-Flash原始Hybrid FP8-MXFP4权重](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)，并上传到各节点的某个固定的路径下，比如`/data/models/deepseek_v4_hybrid_fp8_mxfp4`。


  由于训练过程中我们希望使用Hybrid MXFP8-MXFP4或整网MXFP8权重进行训练正向的计算及推理，因此我们在原始权重的基础上需要做一步权重转换。
  需要使用[convert_model.py](https://gitcode.com/cann/cann-recipes-infer/blob/master/models/deepseek_v4/utils/convert_model.py) 脚本完成 Hybrid FP8-MXFP4 到 Hybrid MXFP8-MXFP4 / MXFP8 权重转换。

    >入参介绍：`input_fp8_hf_path`：原始权重路径；`output_hf_path`：转换后输出的权重路径；`quant_type`：量化模式；

    如果权重转换的运行环境为NPU，需要先执行：

    ```shell
    cann_path=/usr/local/Ascend/cann  # cann包安装路径
    source ${cann_path}/bin/setenv.bash
    ```
    权重转换拉起示例：

    ```shell
    # 转换为Hybrid MXFP8-MXFP4权重，适用于Ascend 950系列
    python convert_model.py --input_fp8_hf_path /data/models/deepseek_v4  --output_hf_path /data/models/deepseek_v4_hybrid_mxfp8_mxfp4 --quant_type w4a8-mx

    # 转换为MXFP8权重，适用于Ascend 950系列
    python convert_model.py --input_fp8_hf_path /data/models/deepseek_v4  --output_hf_path /data/models/deepseek_v4_mxfp8 --quant_type w8a8-mx
    ```

### 3.2 数据集准备

默认使用 DAPO Math 17k 作为训练数据，AIME-2024 或 math-500 作为评测数据：

```bash
mkdir -p ${VIME_DATA_ROOT}

# 下载训练数据集 (dapo-math-17k)
hf download --repo-type dataset zhuzilin/dapo-math-17k \
  --local-dir ${VIME_DATA_ROOT}/dapo-math-17k

# 下载评估数据集 (aime-2024)
hf download --repo-type dataset zhuzilin/aime-2024 \
  --local-dir ${VIME_DATA_ROOT}/aime-2024

# 下载评估数据集 (math-500)，原始文件为 test.jsonl
hf download --repo-type dataset HuggingFaceH4/MATH-500 \
  --local-dir ${VIME_DATA_ROOT}/math-500

# 转换为 vime 评测格式，生成 ${VIME_DATA_ROOT}/math-500/math-500.jsonl
python vime-forge/tools/build_math500_eval_data.py \
  --input ${VIME_DATA_ROOT}/math-500/test.jsonl \
  --output ${VIME_DATA_ROOT}/math-500/math-500.jsonl
```

`build_math500_eval_data.py` 会把 MATH-500 的 `{"problem", "answer", "subject", "level", "unique_id"}`
逐行改写为 vime 评测所需的 `{"prompt": [...], "label": ..., "metadata": {...}}`：

- `prompt`：`[{"role": "user", "content": problem}]`，与 aime-2024 评测集的格式一致；
- `label`：原始 `answer`，供 `rm_type: math` 的 `\boxed{}` 判分使用；
- `metadata`：保留 `subject`、`level`、`unique_id`，便于按主题/难度细分。

生成的 `math-500.jsonl` 必须放在 `${VIME_DATA_ROOT}/math-500/math-500.jsonl`，该路径由
`vime-forge/scripts/configs/eval.yaml` 中的 math500 数据集项引用
（`n_samples_per_eval_prompt: 1`、`max_response_len: 8192`）。

> 如果下载节点访问 Hugging Face 受限，可先设置 `HF_ENDPOINT`（脚本通过 `hf_hub_url` 下载，会遵循该变量）；
> 也可以省略 `--input`，由脚本自行下载 `test.jsonl`。`--output` 省略时默认同样是
> `$VIME_DATA_ROOT/math-500/math-500.jsonl`。

也可以把已有数据放到该目录。启动脚本使用 `prompt` 和 `label` 字段，并启用 chat template；自定义 JSONL 每行可以采用以下形式：

```json
{"prompt":[{"role":"user","content":"What is 1 + 1? Put your final answer in \\boxed{}."}],"label":"2"}
```

`label` 是 math reward 使用的参考答案；应准备足够的题目供 rollout 采样。

## 4. 完整 DeepSeek-V4 Flash 多机部署

### 4.1 选择推理模式

本章示例使用完整 Flash 的 **43 个主干层、256 个路由专家**，默认关闭 MTP，配方为 `vime_dsv4_flash_43layers_256experts_fa_mxfp8`。如需开启 MTP，请按第 4.11 节修改配置。训练和推理节点数量由用户根据资源与吞吐需求自行决定，PD 模式不绑定固定的机器数量。

| 模式 | 配置方式 | 行为 |
|---|---|---|
| PD 混部（关闭 PD 分离） | `VLLM_CONFIG` 置空 | 常规 vLLM 实例同时执行 Prefill 和 Decode |
| PD 分离 | `VLLM_CONFIG` 指向包含 `prefill`、`decode` 组的 YAML | P、D 使用各自分配的资源，通过 KV connector 传输缓存 |

本流程保持训练与 rollout 分开分配资源，使用 `COLOCATE=off`。该变量控制训练与推理是否共卡；PD 开关由 `VLLM_CONFIG` 及其 YAML 内容决定。


### 4.2 节点、镜像与存储准备

在各节点按第 2 节启动同一镜像的容器，使用 host 网络。容器暴露的 NPU 数应与 `NPUS_PER_NODE` 一致；代码、Python 环境、模型和数据路径在各节点保持一致。建议采用以下目录：

```text
${HOME_PATH}/cann-recipes-train/vime-forge/    # 各节点使用相同代码版本
/models/DeepSeek-V4-Flash-MXFP8/               # 模型权重，各节点均可读取
${HOME_PATH}/dsv4-rl/data/                     # 训练数据
${HOME_PATH}/dsv4-rl/ckpt/                     # 训练节点共享的 checkpoint 存储
${HOME_PATH}/dsv4-rl/tb/                       # 日志与 TensorBoard 输出
```

模型可以在各节点本地复制，也可以共享挂载。**Checkpoint 目录必须让所有训练 rank 访问同一份存储**；相同路径名但各自独立的本地目录不能代替共享存储。

Ray、Gloo、HCCL 和推理通信所用网络必须互通。在各容器启动 Ray 前配置正确的 `GLOO_SOCKET_IFNAME`；平台所需的 HCCL 网卡或本机 IP 参数也应分别配置。Ray 默认端口包括 `6379`、dashboard `8265`、dashboard agent `52365` 和 worker `20000–20999`；还需允许 HCCL、vLLM、router 及 KV 传输使用的通信端口。

**节点角色由实际 IP 排序和资源分配共同决定。** 当前 placement group 按 IPv4 数值和设备 ID 排序，先分配训练所需资源，再分配 rollout 资源。PD 分离时按 YAML 的 server group 顺序分配推理资源。仅调整 `NODE_IP_LIST` 的列表顺序不能任意绑定训练/P/D 角色，应检查实际 placement 日志。

### 4.3 修改 local.sh 和启动参数

单机、多机统一使用 `scripts/launcher/run-dsv4.sh`。机器路径、资源及实验覆盖项集中配置在 `scripts/launcher/common/local.sh`。该文件不提交到仓库，需要在各节点分别准备，写法参照`local.sh.example`；首次使用时执行：

```bash
cd "${HOME_PATH}/cann-recipes-train/vime-forge"
cp scripts/launcher/common/local.sh.example scripts/launcher/common/local.sh
```

按实际安装路径、模型及数据目录修改，例如：

```bash
# scripts/launcher/common/local.sh
export VIME_CANN_HOME=/usr/local/Ascend/cann
export VIME_NNAL_HOME=/usr/local/Ascend/nnal/atb
export VIME_TRAIN_ENV=/app/uv-train
export VIME_VLLM_ENV=/app/uv-vllm
export VIME_WORKSPACE="${HOME_PATH}/dsv4-rl"
export VIME_MODEL_ROOT=/models
export VIME_DATA_ROOT="${VIME_WORKSPACE}/data"
export VIME_CKPT_ROOT="${VIME_WORKSPACE}/ckpt"
export VIME_TB_ROOT="${VIME_WORKSPACE}/tb"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RUN_NAME=dsv4-flash
export MODE=sync
export COLOCATE=off
export SAVE_ON=off
export DSV4_RECIPE=vime_dsv4_flash_43layers_256experts_fa_mxfp8
export NODE_IP_LIST="10.0.0.1 10.0.0.2 10.0.0.3 10.0.0.4 10.0.0.5"
export NPUS_PER_NODE=8
export ROLLOUT_NODE_NUM=1
export EP_DEGREE=32
export GLOO_SOCKET_IFNAME=enp34s0f1  # 替换为本机实际通信网卡
export VLLM_CONFIG=""              # PD 分离配置见第 4.5 节
```

上例默认模型路径为 `${VIME_MODEL_ROOT}/DeepSeek-V4-Flash-MXFP8/`。目录名不同时，在 `local.sh` 中覆盖脚本显式传入的路径：

```bash
OVERRIDE_ARGS+=(
    --hf-checkpoint /models/your-converted-model
    --ref-load /models/your-converted-model
)
```

启动器先读取 `local.sh`，再由 `common/default.sh` 补齐未设置项。`OVERRIDE_ARGS` 追加在模型脚本参数之后；命令行 `--` 后的参数最后追加。也可用 `--local local.<experiment>.sh` 选择其他本地配置文件。

上例按 5 个节点、每节点 8 卡配置，其中训练 4 个节点（32 卡）、推理 1 个节点（8 卡）。将示例 IP 替换为实际地址，资源参数统一写在 `local.sh` 中。各节点使用相同的任务配置；`LOCAL_NODE_IP` 和网卡名按本机实际情况填写。

| 参数 | 配置说明 |
|---|---|
| `NODE_IP_LIST` | 全部节点 IP，以空格分隔；第一个为 Ray head；单机时不设置 |
| `NPUS_PER_NODE` | 每节点提供的 NPU 数；当前入口按各节点同卡数计算 |
| `ROLLOUT_NODE_NUM` | 推理节点数量；其余节点用于训练，训推分离时需为两侧都保留资源 |
| `ACTOR_GPUS` | 每个训练节点使用的卡数，多机默认取 `NPUS_PER_NODE`，不是训练总卡数 |
| `ROLLOUT_GPUS` | 推理总卡数，多机默认取 `ROLLOUT_NODE_NUM × NPUS_PER_NODE` |
| `EP_DEGREE` | 与训练总卡数、专家数及其他并行维度兼容的 expert parallel degree |
| `VLLM_RANKS_PER_ENGINE` | PD 混部时每个 engine 的卡数，默认取 `ROLLOUT_GPUS` |
| `VIME_DISABLE_HF32` | 在 Ascend 950 上，`0`（默认）允许训练和推理使用 HF32，`1` 关闭 HF32，详见第 4.7 节 |

公共 launcher 根据节点总数减去 `ROLLOUT_NODE_NUM` 得到 `ACTOR_NODE_NUM`；训练总卡数为 `ACTOR_NODE_NUM × ACTOR_GPUS`。例如 5 个节点、每节点 8 卡、1 个推理节点，对应训练 32 卡、推理 8 卡。完整模型的显存和并行约束仍需按实际部署验证。

GRPO、采样等参数在 `run-dsv4.sh` 中声明，也可通过 `local.sh` 的 `OVERRIDE_ARGS` 覆盖；优化器、默认学习率、训练精度和梯度裁剪等配方参数位于 `vime/backends/torchtitan_utils/models/deepseek_v4/config_registry.py`，详见第 5 节。

### 4.4 关闭 PD 分离：PD 混部

在 `scripts/launcher/common/local.sh` 中将配置置空：

```bash
export VLLM_CONFIG=""
```

`VLLM_RANKS_PER_ENGINE` 设为每个常规推理 engine 使用的卡数，并保证能整除 `ROLLOUT_GPUS`。当前入口同时用该值设置 `--vllm-data-parallel-size` 和 `--rollout-num-gpus-per-engine`，由同一个 engine 执行 Prefill 和 Decode。

从 PD 分离切回混部时，重新核对该并行参数，并清除命令行中遗留的 `--vllm-config` 覆盖项。训练与推理节点数量由用户独立设置。

### 4.5 开启 PD 分离

在 `scripts/launcher/common/local.sh` 中指定 PD YAML：

```bash
export VLLM_CONFIG="${HOME_PATH}/cann-recipes-train/vime-forge/scripts/configs/pd_dsv4_a5.yaml"
```

以 [pd_dsv4_a5.yaml](../../vime-forge/scripts/configs/pd_dsv4_a5.yaml) 为模板，根据用户选定的资源修改配置；模板内的数值是示例，不是固定的节点数量要求。

| 配置项 | 调整要求 |
|---|---|
| `worker_type` | 分别定义 `prefill` 与 `decode` 组 |
| 各组 `num_gpus` | 分别设置 P、D 总卡数，所有组的卡数之和须等于 `ROLLOUT_GPUS` |
| 各组 `num_gpus_per_engine` | 按 P、D engine 规模设置，并与组内卡数及物理节点布局匹配 |
| `kv_transfer_config` | P 使用 `kv_producer`，D 使用 `kv_consumer`，配置匹配的 `MooncakeHybridConnector` 通信参数 |
| `kv_connector_extra_config` 中的 P/D `dp_size`、`tp_size` | 与实际 engine 并行布局一致；不能只改资源数而保留旧的 connector 配置 |
| `update_weights` | 保持 `true`，让 P、D 都接收训练侧的权重更新 |

`VLLM_CONFIG` 非空时，当前 `run-dsv4.sh` 仅追加 `--vllm-config`，不再通过 `VLLM_RANKS_PER_ENGINE` 推导全局 DP。各组的 `num_gpus_per_engine`、`overrides.tensor_parallel_size` 和 `overrides.data_parallel_size` 应在 YAML 中设置，并与连接器并行配置一致。模板中 P、D 各 8 卡，合计 16 卡；第 4.3 节示例仅分配 8 张推理卡，不能直接使用该模板。保持 1 个推理节点时，需将 YAML 的 P、D 资源及其 TP/DP、连接器配置调整为总计 8 卡，并满足模型的显存要求。

P/D 分离需要镜像内可用的 Mooncake/HIXL 通信栈，以及目标机器对应的 `/etc/hixlep`、URMA 设备和通信配置；挂载见第 2 节。资源文件须有效，P/D 之间的 KV 传输网络需可达。

### 4.6 量化参数配置

量化参数需要与模型权重和推理侧配置保持一致。在 `scripts/launcher/common/local.sh` 中设置下面的变量，由统一入口 `run-dsv4.sh` 读取，并将修改同步到所有相关节点。

> DSV4 的 LI 统一采用 C4 量化，推理侧 KV cache 统一使用 FP8（`--vllm-kv-cache-dtype fp8`）；`ENABLE_MXFP4` 只控制 MoE 权重是否使用 MXFP4。下面两个场景的差异仅在 MoE 权重的量化格式。模型权重请使用第 3 节转换得到，并按第 4.3 节通过 `VIME_MODEL_ROOT` 或 `OVERRIDE_ARGS` 指向该目录。

#### 场景 1：MoE MXFP8 + LI C4

该场景的 MoE 权重使用 MXFP8；LI 使用 C4 量化。使用 DSV4 拉起脚本默认配置即可，训练侧量化参数对应：

```bash
--extension.quantization.recipe all_block_fp8
--extension.quantization.enable-quantized-training
```

#### 场景 2：MoE MXFP4 + LI C4

该场景对 MoE 权重启用 MXFP4，在 `local.sh` 中设置：

```bash
export ENABLE_MXFP4=1
```

### 4.7 训练和推理的 HF32 配置

在 Ascend 950 上，VIME 默认允许训练和推理中的 `matmul`、`conv` 和 `aclnn` 使用 HF32。此开关独立于第 4.6 节的量化配置，不改变 MXFP4、FP8 或 BF16 配置。

如需让相关运算保持 FP32 精度，在各节点的 `scripts/launcher/common/local.sh` 中加入以下设置，然后重启训练和推理进程。

```bash
export VIME_DISABLE_HF32=1
```

关闭后，训练和推理的启动日志中都应出现 `allow_hf32=False`。将 `VIME_DISABLE_HF32` 设为 `0` 或取消设置，重启后两侧日志都应显示 `allow_hf32=True`。

### 4.8 训练和推理侧 CP 配置

训练侧和推理侧的 Context Parallel（CP）需要分别配置。启用前请确认 CP 度数与训练 world size、rollout 卡数及模型并行布局相容，并将配置同步到所有相关节点。

#### 训练侧 CP

在 `local.sh` 中设置训练侧 CP 度数，`run-dsv4.sh` 会生成对应的 `--parallelism.context_parallel_degree` 和 `--parallelism.spmd_backend` 参数：

```bash
export CP_DEGREE=2
export SPMD_BACKEND=spmd_types
```

`CP_DEGREE` 应能整除训练侧可用的并行资源；如果同时调整 EP、TP 或训练节点数，需要重新检查各并行维度的乘积和显存占用。

#### 推理侧 CP

在 `local.sh` 中为每个推理 engine 设置 TP/DP，例如：

```bash
export VLLM_RANKS_PER_ENGINE=8
OVERRIDE_ARGS+=(
    --vllm-additional-config '{"enable_dsa_cp":true,"enable_flashcomm1":true}'
    --vllm-tensor-parallel-size 8
    --vllm-data-parallel-size 1
)
```

上例为每个 8 卡 engine 使用 TP=8、DP=1。PD 分离时，TP/DP 以各组 YAML 的 `overrides` 为准，并同步检查连接器的并行信息。

### 4.9 启动与运行检查

完成资源和 PD 模式配置后，在每个节点的容器中执行同一条启动命令：

```bash
cd "${HOME_PATH}/cann-recipes-train/vime-forge"
bash scripts/launcher/run-dsv4.sh
```

先启动 head，再启动其余节点，或由调度器并行启动。Head 提交任务后等待资源就绪；worker 加入 Ray 后保持运行，需要终端或调度器持续托管。多网卡环境可在本节点启动前设置 `LOCAL_NODE_IP=<本节点在列表中的IP>`。

检查 Ray 的存活节点和 NPU 总数是否与 `NODE_IP_LIST`、`NPUS_PER_NODE` 一致；检查实际训练 world size、EP 和 rollout 资源是否与配置一致。混部应启动 regular rollout；分离应启动 P/D 两类实例，router 获得两侧地址，并完成 KV 传输。

首次权重同步完成后应开始生成回复，训练更新后再次同步权重。首次验证可将 `--num-rollout` 设为 `2`，采样 batch 和训练 batch 则按实际训练并行度配置。日志与恢复方法见第 6 节。

### 4.10 TorchTitan OPD

设置 `ENABLE_OPD=1` 启用 OPD，并用 `TEACHER_MODEL` 指定训练侧的教师 checkpoint。教师与学生应使用相同的模型架构和 tokenizer，且所有训练节点都能访问该路径。

`TEACHER_MODEL` 支持包含 `*.safetensors` 的 Hugging Face 模型目录和 TorchTitan DCP 的 `step-N` 目录。若 `TEACHER_MODEL` 指向多个 DCP step 的父目录，在启动命令的 `--` 后附加 `--opd-teacher-ckpt-step N`。

在 `vime-forge` 目录下启动。以下示例使用全词表蒸馏，将 `-1` 改为 `64` 即可使用学生 Top-64。

```bash
ENABLE_OPD=1 \
TEACHER_MODEL=/shared/models/DeepSeek-V4-teacher \
bash scripts/launcher/run-dsv4.sh -- --loss-type full_opd_loss --opd-log-prob-top-k -1
```

| `--opd-log-prob-top-k` | 模式 | 蒸馏方式 |
|---|---|---|
| `0`（默认） | 采样 token | 用采样 token 的反向 KL 估计修正 advantage。 |
| `-1` | 全词表 | 在有效词表上精确计算学生分布相对于教师分布的反向 KL。 |
| `K`（至少为 2） | 学生 Top-K | 取学生概率最高的 `K` 个 token，在这组 token 上分别归一化学生和教师分布，再计算反向 KL。 |

全词表和 Top-K 使用独立的 `--loss-type full_opd_loss`，默认使用 `--opd-objective direct_kl`，日志指标为 `train/opd_kl_loss`。使用 `--opd-objective pg_surrogate` 可运行锚定 PG 对照，日志指标为 `train/opd_pg_surrogate_loss`。

训练目标为按有效响应 token 平均的蒸馏损失，权重由 `--opd-kl-coef` 控制，默认 `1.0`。任务 reward 仍可用于监控。`--log-probs-chunk-size` 控制每个分块的响应 token 数，全词表和 Top-K 的默认值为 `64`。使用 CP 时，每个 rank 计算其负责的响应 token 上的蒸馏损失。

全词表和 Top-K 每轮 rollout 执行一次优化器更新。将 `--global-batch-size` 设为 `--rollout-batch-size` 与 `--n-samples-per-prompt` 的乘积，采样使用 `--rollout-temperature 1 --rollout-top-p 1 --rollout-top-k -1`。同步模式在更新权重后启动下一轮采样。异步预取的轨迹可能来自较早的学生权重。

### 4.11 开启 MTP 训练与推理

DeepSeek-V4 Flash 支持多 Token 预测（Multi-Token Prediction，MTP）。`ENABLE_MTP_TRAINING` 默认为 `0`。设为 `1` 后，训练侧会计算 MTP 辅助损失，推理侧的 vLLM 会启用 MTP 投机解码，每次预测 1 个草稿 token。

使用完整的 43 层 Flash 模型时，请确保权重包含 1 层 MTP。在各节点的 `scripts/launcher/common/local.sh` 中，将第 4.3 节的 `DSV4_RECIPE` 替换为对应的 MTP 配方，开启训练开关并保持训练与推理分卡部署。

```bash
export ENABLE_MTP_TRAINING=1
export DSV4_RECIPE=vime_dsv4_flash_43layers_256experts_mtp_fa_mxfp8
export COLOCATE=off
```

按第 4.9 节启动即可。MTP 损失权重默认为 `0.2`，可通过 `MTP_LOSS_SCALING_FACTOR` 调整。在日志或 TensorBoard 中查看 `train/mtp_loss` 和 `train/mtp_weighted_loss`，并通过 `rollout/spec_accept_rate` 和 `rollout/spec_accept_length` 观察草稿 token 的接受率和平均接受长度。

## 5. 关键训练参数

默认执行同步 GRPO 训练，共 200 个 rollout；每次采样 128 个 prompt，每个生成 8 个回复，`global-batch-size=1024`。vLLM 使用 `dummy` 加载，首次 rollout 前由训练侧推送真实权重。

`--num-rollout` 是整个任务的目标 rollout 数，恢复训练时也按该总数计算。修改 GRPO、采样及脚本显式传入的参数时编辑 `scripts/launcher/run-dsv4.sh`；修改节点、资源或 PD 模式时编辑 `scripts/launcher/common/local.sh`。精度、梯度裁剪和优化器配置由 [config_registry.py](../../vime-forge/vime/backends/torchtitan_utils/models/deepseek_v4/config_registry.py) 中的 `_vime_rl_config()` 提供。开始新实验时修改 `local.sh` 中的 `RUN_NAME` 或指定新的 `--save` 目录，避免从已有 checkpoint 自动续训。

下表列出当前 shell 启动脚本显式传入的参数。

| 参数 | 默认值 / 行为 |
|---|---|
| `--advantage-estimator` | `grpo`；当前 TorchTitan 后端只接入 GRPO |
| `--eps-clip` / `--eps-clip-high` | `0.2` / `0.28` |
| `--use-kl-loss` / `--kl-loss-coef` | 启用 KL 路径，系数为 `0.0`；仍会创建 reference 路径 |
| `--entropy-coef` | `0.0` |
| `--lr_scheduler.decay_type` / `--lr_scheduler.min_lr_factor` / `--lr_scheduler.warmup_steps` | `linear` / `1.0` / `0`；分别表示线性调度、最低学习率相对初始学习率的比例和预热步数 |
| `--rollout-temperature` | `1` |
| `--vllm-gpu-memory-utilization` | `0.7` |
| `--vllm-server-concurrency` | `1024` |
| `--vllm-kv-cache-dtype` | `fp8` |
| `--vllm-compilation-config` | `{"cudagraph_mode":"FULL_DECODE_ONLY"}` |
| `--use-dynamic-batch-size` / `--max-tokens-per-gpu` | 开启；token 上限默认等于 `SEQ_LEN` |
| `--use-rollout-routing-replay` | 开启；支持 rollout 侧 PD 共卡和 PD 分离两种部署方式 |
| `--fine-grained-memory-cleanup` | 开启，在训练阶段间释放缓存；可用 `--no-fine-grained-memory-cleanup` 关闭 |

`SEQ_LEN` 同时用于训练序列长度、rollout 上下文上限和 vLLM `max-model-len`。修改长度时优先修改本地配置，并保证 `MAX_RESPONSE_LEN < SEQ_LEN`。改变 batch 时需保持采样量与训练 batch 配套，例如当前脚本默认 `128 × 8 = 1024`。

公共 launcher 通过 `enable_batch_invariant()` 统一启用训练确定性、vLLM 确定性、rollout seed 和 RL batch invariance，运行环境固定设置 `HCCL_DETERMINISTIC=strict`、`LCCL_DETERMINISTIC=1`。

## 6. 日志、保存与恢复

以 `RUN_NAME=dsv4-flash`、同步训练为例，默认产物为：

```text
${HOME_PATH}/dsv4-rl/
  ckpt/dsv4-flash-sync/step-N/       # 训练 checkpoint，N 为从 0 开始的 rollout ID
  tb/dsv4-flash/<时间戳>/
    train.log                        # Ray job 的训练输出
    rerun.sh                         # 本次实际提交命令
    ...                              # TensorBoard 事件及其他运行输出
```

在 `local.sh` 设置 `SAVE_ON=on` 后，当前脚本以 `--save-interval 20` 定期保存，并保留最近 2 个 checkpoint；默认 `SAVE_ON=off` 不开启该保存配置。同步训练在最后一个 rollout 也会保存，实际频率可通过 `OVERRIDE_ARGS` 覆盖。

启动 TensorBoard 查看训练指标：

```bash
tensorboard --logdir ${HOME_PATH}/dsv4-rl/tb --host 0.0.0.0 --port 6006
```

相同保存目录中已有 checkpoint 时，默认从最新 step 恢复。保持所需的节点资源与 PD 模式配置，在全部节点重新运行：

```bash
# 确认 local.sh 中的资源和 PD 配置后，在各节点执行
cd ${HOME_PATH}/cann-recipes-train/vime-forge
bash scripts/launcher/run-dsv4.sh
```


## 7. 多机拉起命令

本例使用 5 个节点、每节点 8 卡，其中训练 4 个节点（32 卡）、推理 1 个节点（8 卡），采用 PD 混部（`VLLM_CONFIG=""`）。先在每个节点的容器中按第 4.3 节配置 `scripts/launcher/common/local.sh`：节点列表、卡数、训练配方和环境路径都写在该文件中，启动命令无需重复传入。

确认各节点的任务配置一致，并将示例 IP 和网卡名替换为实际值；模型、数据和共享 checkpoint 路径须在各节点可访问。多网卡环境可在各自的 `local.sh` 中设置 `LOCAL_NODE_IP`，填写本机在节点列表中的 IP。

在 **5 个节点的容器中分别执行相同命令**：

```bash
export HOME_PATH=/data
cd "${HOME_PATH}/cann-recipes-train/vime-forge"
bash scripts/launcher/run-dsv4.sh
```

`local.sh` 中的第一个 IP 对应 Ray head，负责提交任务；其余节点加入 Ray 集群并保持运行。各节点必须都执行，不能只在 head 执行。实际训练和推理角色以第 4.2 节的资源分配规则及 placement 日志为准。
