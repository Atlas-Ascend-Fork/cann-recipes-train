# 昇腾 NPU 运行环境

本页用于准备运行 TorchTitan-NPU 和 vLLM-Ascend 的服务器。卡数和并行度按具体模型与实验配置。

## 准备容器

使用 **Ascend 950、Linux ARM** 时，按 [DeepSeek-V4 环境搭建指南](https://gitcode.com/cann/cann-recipes-train/blob/master/llm_rl/deepseek_v4/README.md#2-环境搭建)获取配套镜像，或使用仓库的 Dockerfile 从源码构建。启动容器时挂载 NPU 设备和驱动，并挂载模型、数据及输出目录。用 `npu-smi info` 确认容器能看到本次使用的设备。

## 核对训推依赖

训练和推理的依赖组合以 [release-lock.yaml](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/docker/release-lock.yaml) 为准。填写运行配置时，使用容器内可访问的 CANN、NNAL/ATB 及训练、推理 Python 路径。训练与推理 Python 环境的调用位置、设备分配和多机启动配置见 [TorchTitan 启动器](../advanced/torchtitan-launcher.md)。
