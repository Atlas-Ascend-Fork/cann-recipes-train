# SFT 训练方案

本模块对 Qwen3.6-27B 进行 Ascend C 算子生成监督微调，使模型学习 AscendC 交付格式和基本的算子实现模式。提供全参数 SFT 和 LoRA-SFT 两种方案，两者使用相同的训练数据，可分别复现。

| 方案 | 训练后端 | 硬件 | 峰值单卡显存 | Level 1 PASS@5 / AVG@5 | 入口 |
| --- | --- | --- | --- | ---: | --- |
| [全参数 SFT](#全参数-sft) | TorchTitan-NPU、MindSpeed-MM | 8 卡 Atlas A3（16 die） | 约 46 GiB | 67.3 / 45.5 | [torchtitan](torchtitan/README.md)、[mindspeed-mm](mindspeed-mm/README.md) |
| [LoRA-SFT](#lora-sft) | MindSpeed-MM | 4 卡 Atlas A3（8 die） | 约 27 GiB | 54.6 / 34.0 | [mindspeed-mm](mindspeed-mm/README.md) |

表中分数为使用完整训练数据、thinking 推理模式下的 cann-bench 结果；显存数据来自 MindSpeed-MM unpacking 配置。

## 输入与输出

| 项目 | 内容 |
| --- | --- |
| 输入 | [data](../data/README.md) 生成的 JSONL 训练集；Qwen3.6-27B Hugging Face 权重 |
| 输出 | Hugging Face 格式的权重（LoRA-SFT 为合并后的权重），用于评测，并作为后续训练模块的初始权重 |

## 全参数 SFT

| 后端 | 序列处理 | 环境准备 | 配置 | 入口 |
| --- | --- | --- | --- | --- |
| TorchTitan-NPU | greedy packing，CP8 × FSDP2 | Dockerfile 固定依赖版本 | `cannbot_recipe.py` | [torchtitan](torchtitan/README.md) |
| MindSpeed-MM | packing 64K 或 unpacking | 手动安装并应用补丁 | `qwen3_6_27B_config_packing64k_gbs2.yaml`、`qwen3_6_27B_config_gbs16.yaml` | [mindspeed-mm](mindspeed-mm/README.md) |

首次复现建议选择 TorchTitan-NPU，环境由 Dockerfile 构建，步骤最少。

预期结果（cann-bench，thinking 推理模式，PASS@5 / AVG@5）：

| 后端 | 训练数据 | Level 1 | Level 2 |
| --- | --- | ---: | ---: |
| TorchTitan-NPU | 完整训练数据 | 67.3 / 45.5 | 28.2 / 10.2 |
| MindSpeed-MM（unpacking） | 完整训练数据 | 62.0 / 39.9 | 28.1 / 7.4 |
| TorchTitan-NPU | 仅开放数据 | 55.2 / 30.7 | 7.2 / 3.3 |
| MindSpeed-MM | 仅开放数据 | 51.4 / 24.8 | 8.0 / 2.2 |

详见 [SFT 实践报告](https://gitcode.com/cann/cann-recipes-docs/blob/master/train/llm_sft/qwen36_ascendc/zh/qwen36_ascendc_sft_report.md)第 4 章、5.6 节和 8.1 节。

## LoRA-SFT

| 后端 | 序列处理 | 环境准备 | 配置 | 入口 |
| --- | --- | --- | --- | --- |
| MindSpeed-MM | unpacking | 与全参数 SFT 共用同一套环境和补丁 | `qwen3_6_27B_config_LoRA_gbs8.yaml` | [mindspeed-mm](mindspeed-mm/README.md) |

按 MindSpeed-MM 样例完成环境安装、权重转换和数据准备后，执行其中的「启动 LoRA SFT」一节；训练结束后自动执行 checkpoint merge。

预期结果（cann-bench，thinking 推理模式，PASS@5 / AVG@5）：

| LoRA rank | 训练数据 | Level 1 | Level 2 |
| ---: | --- | ---: | ---: |
| 256 | 完整训练数据 | 54.6 / 34.0 | 24.1 / 6.1 |
| 256 | 仅开放数据 | 45.9 / 35.6 | 9.1 / 3.1 |
| 128 | 仅开放数据 | 50.0 / 24.7 | 4.9 / 2.2 |
| 64 | 仅开放数据 | 38.8 / 30.8 | 7.7 / 2.8 |

详见 [SFT 实践报告](https://gitcode.com/cann/cann-recipes-docs/blob/master/train/llm_sft/qwen36_ascendc/zh/qwen36_ascendc_sft_report.md)第 5 章和 8.2 节。

## 评测

基础模型的 Level 1 结果为 12.7 / 4.1。每个算子仅采样 5 次，分数存在抽样波动，较小的分差不代表稳定差异。

训练完成后，可使用得到的权重生成算子代码并提交到 [cannbench.com](https://cannbench.com) 评测。
