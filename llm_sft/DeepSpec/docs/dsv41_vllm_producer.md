# DeepSeek-V4.1 vLLM Producer 使用说明

## 概述

DSpark 训练需要以 DeepSeek-V4.1 target model 对训练 prompt 的推理结果作为监督信号。DeepSeek-V4.1 vLLM Producer 是 DSpark 草稿模型在线训练的 target hidden state 服务，实时执行 target model 推理并生成所需特征。

训练过程中，Producer 接收 prompt，执行 DeepSeek-V4.1 target 前向，采集指定层的 hidden states，并通过 Mooncake 发布给训练端。训练端读取这些 hidden states，用于构造 batch 和更新 draft model。

Producer 负责：

1. 加载并运行冻结的 DeepSeek-V4.1 target model
2. 接收训练端提交的 prompt，执行推理
3. 按配置采集指定层的 hidden states 和最终 hidden state
4. 通过 Mooncake 发布这些 hidden states，并返回对应的 Mooncake handle

Producer 将提取的 hidden states、对应的 token IDs 及 tensor 元信息发布到 Mooncake，并向训练端返回数据句柄。训练端根据该句柄从 Mooncake 读取特征，完成 token 对齐、数据校验和格式整理后，将其用于 DSpark 训练。

## 产品型号与资源规格

| 项目 | 规格 |
| --- | --- |
| 产品型号 | Atlas A3 系列 |
| 操作系统 | Linux ARM |
| CANN 版本 | 9.2.0 |
| Python | 3.12.13 |

## 快速开始

### 前置条件

需要准备：

1. 已安装 Docker 的 Linux ARM 主机
2. 已安装 `modelscope` 命令行工具
3. 16 卡 NPU（以默认配置 `TP_SIZE=8`, `DP_SIZE=2` 为例）

### 一键启动

在仓库根目录执行：

```bash
bash llm_sft/DeepSpec/scripts/serve/launch_vllm_dsv41_deepspec.sh
```

启动前需要设置以下关键环境变量，此处仅作示例：

```bash
export MODEL_PATH=/data/models/DeepSeek-V4.1-Flash-1017-w8a8
export IMAGE_NAME=deepspec_train:1123
export CONTAINER_NAME=deepspec_online_train
export IMAGE_TAR=/data/images/deepspec_train_1123.tar
```

首次运行时使用上面的示例路径和名称；复用已有资源时，替换为实际的模型目录、镜像名和容器名。默认每次启动都会通过 `modelscope download` 检查并续传模型；已有完整模型时，可执行 `--no-download-model`。

脚本按存在性跳过重复步骤：

```text
容器已存在              -> 直接复用/启动，不检查镜像
镜像已加载              -> 不再 docker load
ModelScope 检查完整     -> 不重复下载模型
Mooncake master 已运行  -> 复用已有 Mooncake master
```

在宿主机上运行时，脚本会自动完成模型、镜像、容器准备，再进入容器启动 producer；在容器内运行时，脚本直接启动 producer。

### 脚本执行内容

启动脚本在宿主机上依次执行：

1. 默认通过 `modelscope download` 检查并续传 target model；指定 `--no-download-model` 时跳过模型下载
2. 检查 `CONTAINER_NAME` 对应的容器是否存在
3. 容器不存在时检查 `IMAGE_NAME` 并准备镜像：镜像存在则直接使用；镜像不存在时检查 `IMAGE_TAR` 路径，文件存在则加载，文件不存在则先下载到该路径再加载
4. 创建或启动容器
5. 检查 Mooncake master；已运行则复用，未运行则启动本机实例
6. 在容器内再次执行本脚本，启动 vLLM producer

镜像内部已经包含 vLLM-Ascend、Mooncake 和 CANN 运行环境，脚本不会额外安装 CANN 或驱动。

## 环境变量

启动脚本通过环境变量提供部署参数，常用变量如下：

### 文件、镜像与容器

| 环境变量 | 是否必需 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `IMAGE_TAR` | 镜像不存在时必填 | 无 | 镜像 tar 路径；文件不存在时从内置地址下载 |
| `IMAGE_NAME` | 容器不存在时必填 | 无 | Docker 镜像名 |
| `CONTAINER_NAME` | 是 | 无 | 容器名 |
| `MODEL_PATH` | 是 | 无 | target model 目录 |
| `MODEL_ID` | 否 | `Eco-Tech/DeepSeek-V4.1-Flash-1017-w8a8` | ModelScope 模型 ID |

镜像安装包默认从以下地址下载：

```text
https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/DeepSpec-train/deepspec_train_1123.tar
```

已有容器时，脚本直接复用容器，不再检查镜像和安装包。只有容器不存在时，才检查 `IMAGE_NAME`；只有镜像也不存在时，才要求设置 `IMAGE_TAR`。如果 `IMAGE_TAR` 文件也不存在，脚本会从内置镜像地址下载后加载。

### 网络与 producer

| 环境变量 | 是否必需 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `MOONCAKE_LOCAL_HOSTNAME` | 建议显式设置 | 自动取本机第一个 IP | producer 侧可达 IP |
| `MOONCAKE_MASTER_SERVER` | 否 | `${MOONCAKE_LOCAL_HOSTNAME}:${MOONCAKE_MASTER_PORT}` | Mooncake master 地址 |
| `MOONCAKE_MASTER_PORT` | 否 | `50051` | 本机 Mooncake master 端口 |
| `PORT` | 否 | `8077` | producer HTTP 服务端口 |
| `SERVED_MODEL_NAME` | 否 | `dsv41` | vLLM 服务模型名，训练侧需要保持一致 |
| `TP_SIZE` | 否 | `8` | Tensor parallel size |
| `DP_SIZE` | 否 | `2` | Data parallel size |

`MOONCAKE_LOCAL_HOSTNAME` 必须是 producer 节点实际可达的 IP，不能是 docker0、管理网或不可路由地址。

### 采集与运行参数

| 环境变量 | 是否必需 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `MOONCAKE_GLOBAL_SEGMENT_SIZE` | 否 | `8589934592` | Mooncake 全局 segment 大小，单位 byte |
| `MOONCAKE_LOCAL_BUFFER_SIZE` | 否 | `4294967296` | Mooncake 本地 buffer 大小，单位 byte |
| `MAX_PROMPT_LEN` | 否 | `4096` | 最大 prompt 长度 |
| `MAX_MODEL_LEN` | 否 | `MAX_PROMPT_LEN + 1` | 最大模型长度 |
| `MAX_NUM_BATCHED_TOKENS` | 否 | `16384` | vLLM 最大 batched tokens |
| `MAX_NUM_SEQS` | 否 | `32` | vLLM 最大并发序列数 |
| `BLOCK_SIZE` | 否 | `128` | vLLM KV cache block size |
| `GPU_MEMORY_UTILIZATION` | 否 | `0.9` | NPU 显存利用率 |
| `EAGLE_AUX_HIDDEN_STATE_LAYER_IDS` | 否 | `[38,39,40,41]` | producer 导出的 hidden state 层号 |

`EAGLE_AUX_HIDDEN_STATE_LAYER_IDS` 默认采集：

```text
38、39、40：三层 decoder hidden states
41：hc_collapse + norm 后的最终 hidden state
```

producer 的 capture ID 从 1 开始编号。DeepSeek-V4.1-Flash-1017 的 `text_config.num_hidden_layers` 为 40，因此 38、39、40 分别对应训练侧 `target_layer_ids=[37,38,39]` 的 0-based 层号；41 的值为 `num_hidden_layers + 1`，表示最终 hidden state sentinel。

## 验证

### Mooncake master

如果本次启动由脚本拉起了本机 Mooncake master，而非复用已有 Mooncake master，可在容器内查看日志：

```bash
docker exec -it <container-name> tail -f /tmp/mc_master.log
```

master 健康时，日志中可见 `Master Admin Metrics: role=leader, state=serving, service_ready=true, ...` 的重复信息。Producer 成功连接 master 后，应能看到 `Client > 0`，例如 `Client = 2`。

### HTTP 服务

检查 producer HTTP 服务：

```bash
curl -s http://<producer-ip>:8077/v1/models
```

确认返回中包含：

```text
dsv41
```

发送一条最小 completion 请求：

```bash
curl -s http://<producer-ip>:8077/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dsv41",
    "prompt": "Hello",
    "max_tokens": 1
  }'
```

请求成功后，producer 日志中会出现类似以下访问日志：`"POST /v1/completions HTTP/1.1" 200 OK`。
