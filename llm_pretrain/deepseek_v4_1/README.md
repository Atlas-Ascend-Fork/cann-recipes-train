# 基于TorchTitan-NPU的 DeepSeek-V4.1-Flash 训练部署指导

## 概述

本文面向 `torchtitan-npu` 仓中的 `DeepSeek-V4.1-Flash` 模型训练场景，介绍源码获取、数据准备、模型权重准备与 BF16 转换、镜像准备、Docker 容器拉起、训练配置说明以及多机训练启动方式。

围绕超大规模、超长序列、多模态、高可用训练及训练开发者效率提升等复杂场景方案可参见技术报告[基于昇腾950超节点的万亿MoE模型预训练系统参考实践](https://gitcode.com/cann/cann-recipes-docs/blob/master/train/llm_pretrain/ascend950/zh/ascend950_superpod_moe_pretrain_system_reference.md)。

## 硬件与软件要求

### DeepSeek-V4.1-Flash 模型基于[0.3.0 分支](https://gitcode.com/cann/torchtitan-npu/tree/0.3.0)的硬件与软件要求
| 项目 | 要求 |
| --- | --- |
| 产品型号 | Ascend 950 系列 |
| 最小卡数要求 | 16 机 128 卡 A5 |
| 操作系统 | Linux ARM |
| 驱动版本 | Ascend HDK 25.1.RC2 |
| CANN版本 | 9.3.0 |
| 镜像版本 | [dsv4_1_flash_torchtitan_a5_cann_master_newest_1116](https://cann-ai.obs.cn-north-4.myhuaweicloud.com/cann-quantization/deepseek_train/dsv4_1_flash_torchtitan_a5_cann_master_newest_1116.tar.xz) |

> [!NOTE]
> **安装校验与版本选择建议：**
>
> 1. 请使用 `npu-smi info` 检查 Ascend NPU **固件**与**驱动**是否正确安装且版本匹配。
> 2. 请将 NPU 固件/驱动更新至 `25.1.RC2`，并下载安装对应的[固件与驱动包（25.1.RC2）](https://support.huawei.com/enterprise/zh/atlas-computing/ascend-hdk-pid-252764743/software/269507568?idAbsPath=fixnode01|23710424|251366513|254884019|261408772|252764743)。
> 3. 安装步骤请参考：[社区安装指导](https://hiascend.com/document/redirect/CannCommunityInstSoftware)。



## 源码准备

执行如下命令拉取源码，拉取到对应的 commit 点：

```shell
mkdir -p /home/code && cd /home/code/
git clone -b 0.3.0 https://gitcode.com/cann/torchtitan-npu.git
cd torchtitan-npu
git checkout c787b59ed6e3bb33f8c85a4d28cac0c659606e39
```

 cann-recipes 仓不归档对应的训练拉起脚本, 直接使用 torchtitan-npu 仓 examples/deepseek_v4_1 目录下拉起脚本



## 获取Docker镜像

```shell
docker load -i dsv4_1_flash_torchtitan_a5_cann_master_newest_1116.tar.xz
```

加载后镜像版本如下：

```shell
dsv4_1_flash_train_a5:cann_master_newest_1116
```

## 启动Docker容器

 dsv4_1_flash_train_a5:cann_master_newest_1116 镜像支持 DeepSeek-V4.1-Flash 模型，以该镜像的 docker 启动举例，执行如下命令启动容器：

```shell
docker run -u root -itd --ulimit nproc=65535:65535 --ipc=host \
        --device=/dev/davinci0 \
        --device=/dev/davinci1 \
        --device=/dev/davinci2 \
        --device=/dev/davinci3 \
        --device=/dev/davinci4 \
        --device=/dev/davinci5 \
        --device=/dev/davinci6 \
        --device=/dev/davinci7 \
        --device=/dev/davinci_manager \
        --device=/dev/devmm_svm \
        --device=/dev/hisi_hdc \
        -v /usr/local/dcmi/:/usr/local/dcmi/ \
        -v /usr/local/sbin/npu-smi/:/usr/local/sbin/npu-smi/ \
        -v /var/log/:/var/log/ \
        -v /data/:/data/ \
        -v /home/:/home/ \
        -v /mnt/:/mnt/ \
        -v /etc/:/etc/ \
        -v /tmp/:/tmp/ \
        -v /npu/:/npu/ \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /usr/local/sbin/:/usr/local/sbin/ \
        -v /dev/shm/:/dev/shm/ \
        -v /root/.pip:/root/.pip \
        -v /usr/bin/:/usr/bin/ \
        -v /usr/lib64/:/usr/lib64/ \
        -w / \
        --net=host \
        --entrypoint /bin/bash \
        --name dsv4.1_train_torchtitan_a5 \
        --privileged dsv4_1_flash_train_a5:cann_master_newest_1116 \
        #-c "sleep infinity"
```

进入容器：

```shell
docker exec -it dsv4.1_train_torchtitan_a5 /bin/bash
```

在容器内执行环境变量初始化：

```shell
source /usr/local/Ascend/cann/set_env.sh
```

## 数据集准备

该配置默认使用仓内样例数据集：

```shell
dataset = "cc12m-test"
```

若直接按默认配置拉起训练，默认的 `cc12m-test` 数据集；若使用自定义数据集，请提前准备好数据目录，并在后续训练配置中修改 `dataset` 和 `dataset_path`。

### 独立复用图像预处理工具（可选）

本仓的 `utils/image_processor.py` 沿用 [cann-recipes-infer 的 DeepSeek-V4.1 图像处理接口](https://gitcode.com/cann/cann-recipes-infer/tree/master/models/deepseek_v4_1/utils)。
独立复用时，从推理仓获取 `executor/core/mm_processor.py` 和 `models/deepseek_v4_1/utils/encoding_dsv4.py`。
前者提供 `BaseMMProcessor`，后者与 `image_processor.py` 放在同一 Python 包中。
在已安装 PyTorch、NumPy 和 Pillow 的环境中，从 `cann-recipes-train` 仓根目录执行：

```shell
image_tools_dir=$(mktemp -d)
git clone https://gitcode.com/cann/cann-recipes-infer.git "$image_tools_dir/infer"
git -C "$image_tools_dir/infer" checkout --detach 691bef9ee4063a02d42e21452f2ab23fdada8300
mkdir -p "$image_tools_dir/executor/core" "$image_tools_dir/utils"
cp "$image_tools_dir/infer/executor/core/mm_processor.py" "$image_tools_dir/executor/core/"
cp "$image_tools_dir/infer/models/deepseek_v4_1/utils/encoding_dsv4.py" "$image_tools_dir/utils/"
cp llm_pretrain/deepseek_v4_1/utils/image_processor.py "$image_tools_dir/utils/"
(
  cd "$image_tools_dir"
  python -c 'from utils.image_processor import DeepseekV41ImageProcessor'
)
```

## 模型权重准备

### DeepSeek-V4.1-Flash 模型权重准备

若使用 `DeepSeek-V4.1-Flash` 权重进行CPT训练，建议先从 [huggingface](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) 下载原始权重和配置文件到统一目录，例如：

```shell
mkdir -p /data/models/DeepSeek-V4.1-Flash
```

将原始权重转换为 BF16 权重，输出目录与训练配置文件保持一致，例如：

```shell
mkdir -p /data/models/DeepSeek-V4.1-Flash-bf16
```

权重转换使用 `cann-recipes-train` 仓中的 `convert_bf16.py` 脚本。示例如下：

```shell
cd /home/code/
git clone https://gitcode.com/cann/cann-recipes-train.git
cd cann-recipes-train/llm_pretrain/deepseek_v4_1/utils
python3 convert_bf16.py \
  --input_hf_path /data/models/DeepSeek-V4.1-Flash \
  --output_hf_path /data/models/DeepSeek-V4.1-Flash-bf16
```



## 训练配置

### DeepSeek-V4.1-Flash 训练配置

- A5 多机训练默认使用 `CONFIG=deepseek_v4_1_flash_deepep`。设置 `USE_GOLDEN=1` 时，默认使用 `CONFIG=deepseek_v4_1_flash`。
- 拉起训练前请重点确认数据集、模型词表以及权重路径配置与实际环境一致。

## 启动 CPT 训练

* 根据实际网卡和节点 IP 配置多机训练。 [TorchTitan-NPU 0.3.0 快速上手](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/docs/user-guides/quickstart.md) · [Flash 完整主干多机训练](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/examples/deepseek_v4_1/readme.md#flash-完整主干多机训练)


* 进入各节点上的 `torchtitan-npu` 源码目录后，在所有参与训练的节点上同时执行如下命令，即可启动 `DeepSeek-V4.1-Flash` 多机CPT训练任务，默认使能 MXFP8 低精度, 默认使能 compile AutoFuse：

```shell
HF_ASSETS_PATH=/data/models/DeepSeek-V4.1-Flash/deepseek_v41_tokenizer \
bash examples/deepseek_v4_1/deepseek_v4_1_flash_cpt_4k_a5.sh --training.steps 500
```
DeepSeek-V4.1-Flash 加载完整权重进行 200 step 训练曲线如下：
![deepseek_v4_1_cpt](../../llm_pretrain/deepseek_v4_1/images/deepseek_v4_1_cpt.png)

## 启动图文混合 SFT 训练

SFT 的数据适配与官方 encoding 解耦：Encoder 动态调用模型目录内 `encoding/encoding.py` 的 `encode_messages` 接口，保持原始编码规则，训练侧生成 assistant loss mask。

典型数据集可从 Hugging Face 获取：[LLaVA-Instruct-150K 开源数据集下载链接](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/9d451dc7629cfe0469f6ae4432b765cd603d5fcb/conversation_58k.json)。

训练前在共享目录完成数据准备，以下命令执行一次即可。已有完整的 `train2017/` 可复用。

```shell
(
  set -e
  llava_dir=/data/sft/llava
  mkdir -p "$llava_dir"
  curl -fL --retry 3 -o "$llava_dir/conversation_58k.json.part" \
    https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/9d451dc7629cfe0469f6ae4432b765cd603d5fcb/conversation_58k.json
  mv "$llava_dir/conversation_58k.json.part" "$llava_dir/conversation_58k.json"
  curl -fL --retry 3 -o "$llava_dir/train2017.zip" \
    https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip
  unzip -oq "$llava_dir/train2017.zip" -d "$llava_dir"
)
```

按 TorchTitan-NPU 0.3.0 的[多机训练说明](https://gitcode.com/cann/torchtitan-npu/blob/0.3.0/examples/deepseek_v4_1/readme.md#flash-完整主干多机训练)配置实际网卡、节点 IP 和权重路径，再在各节点容器内依次执行：

1. 进入源码目录。

   ```shell
   cd /home/code/torchtitan-npu
   ```

2. 设置模型资源与数据集路径。

   `HF_ASSETS_PATH` 指向包含 tokenizer 和 `encoding/encoding.py` 的模型资源目录。

   16 机示例的 IP 范围为 `192.0.2.1` 至 `192.0.2.16`。各节点用同一范围生成 `NODE_IPS`，并设定本机训练网卡。地址不连续时，按 rank 填写逗号分隔的列表。从 BF16 权重起跑时，使用各节点可写的空共享输出目录。

   ```shell
   export Network_Interface=eth0
   NODE_IPS=$(seq -f '192.0.2.%g' 1 16 | paste -sd, -)
   export NODE_IPS
   export HF_ASSETS_PATH=/data/models/DeepSeek-V4.1-Flash
   export CKPT_INIT_LOAD_PATH=/data/models/DeepSeek-V4.1-Flash-bf16
   export CKPT_SAVE_LOAD_PATH=/data/checkpoints/deepseek-v4.1-flash-llava-sft
   export DATASET_PATH=/data/sft/llava/conversation_58k.json
   ```

3. 在所有参与训练的节点上同时启动 SFT。

   ```shell
   EXTRA_CLI_OVERRIDE='torchtitan_npu.override.deepseek_v4_1.vision_language_dataloader.sft={"image_root": "/data/sft/llava/train2017"}' \
   bash examples/deepseek_v4_1/deepseek_v4_1_flash_sft_4k_a5.sh \
     --training.steps 128 --lr-scheduler.total-steps 128 \
     --checkpoint.no-load-only --checkpoint.interval 128
   ```

配置参数可在命令末尾覆盖。

使用 LLaVA 子集训练 128 步后，重新加载权重得到的训练后评测结果如下，评测对象为电脑桌图文对话：

| 指标 | LLaVA 子集 SFT 前 | LLaVA 子集 SFT 后（128 步） |
| --- | ---: | ---: |
| 交叉熵（CE） | 3.894351 | 5.180367e-6 |
| 监督 token 准确率 | 27.12% | 100% |
| 监督序列完全匹配 | 否 | 是 |

拟合实验中的两个数据样例：

| 图片 | 问题 | 训练答案 |
| --- | --- | --- |
| ![船](../../llm_pretrain/deepseek_v4_1/images/llava_129141.jpg) | What color is the boat in the image? | The boat in the image is blue and white. |
| ![电脑桌](../../llm_pretrain/deepseek_v4_1/images/llava_390311.jpg) | What color is the table where the computer is? | The table where the computer is placed is white. |

对于上表第 2 行的问题 "What color is the table where the computer is?"，模型生成回答 "The table where the computer is placed is white."，可见图文混合 SFT 训练之后的结果符合预期。
