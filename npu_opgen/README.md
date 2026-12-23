# NPU 算子生成 Agent 全流程训练

本样例面向 **NPU 算子生成 Agent 全流程增训**，提供从数据生成、Agent 环境搭建到覆盖 SFT / RL / Agentic RL 完整流程的训练 recipe。当前覆盖 Ascend C 算子生成任务。

在这里您将获取到：

- **模型与训练方案**：基于中小开源模型的完整训练方案，训练后模型的算子生成效果可以比肩顶尖大模型。
- **可复现的全流程细节**：提供数据生成、Agent 环境、训练脚本等细节。可以全流程复现，也可以选择感兴趣的训练阶段单独复现和对比。

## 项目地图

项目由数据、环境、训练三类共九个模块组成，各模块可单独使用：

| 类别 | 模块 | 提供的内容 | 状态 | 预计时间 | 入口 |
| --- | --- | --- | --- | --- | --- |
| 数据 | 数据生成 | 1、从开源算子仓转换算子训练数据；2、搭建管线使用 LLM 生成训练数据 | 🚧 开发中 | 2026/10 | [data](data/README.md) |
| 数据 | 数据集 | 持续开放数据集，便于复现和迁移，已开放部分 SFT 数据 | ✅ 已发布 | 2026/09 | [数据链接](https://gitcode.com/cann/cann-recipes-train/discussions/2) |
| 环境 | Agent 环境 | Agent 运行所需的工具与沙箱环境，提供编译、NPU 运行、精度比对等工具调用接口，用于轨迹采集和 Agentic RL 采样 | 🚧 开发中 | 2026/10 | `agent_env/` |
| 环境 | 评测服务 | 可自行部署的评测服务脚本，对生成的算子执行编译、NPU 运行和精度比对，同时为 RL 提供 reward | 🚧 开发中 | 2026/10 | `eval/` |
| 训练 | SFT | Qwen3.6-27B 全参数 SFT，支持 TorchTitan-NPU、MindSpeed-MM 两种训练后端，附实践报告 | ✅ 已发布 | 2026/09 | [sft](sft/README.md#全参数-sft) |
| 训练 | LoRA-SFT | Qwen3.6-27B LoRA-SFT，基于 MindSpeed-MM，可在 4 卡 8 die Atlas A3 上完成训练，附实践报告 | ✅ 已发布 | 2026/09 | [sft](sft/README.md#lora-sft) |
| 训练 | Agentic SFT | Qwen3.8-27B 256K 全参 Agentic SFT，基于多轮工具调用轨迹与三层细粒度 Loss Mask，支持 TorchTitan-NPU + FLA 0.6.0 单/双机训练，附实践报告 | ✅ 已发布 | 2026/12 | [agentic_sft](agentic_sft/README.md) |
| 训练 | RL | 以编译、NPU 运行、精度比对结果为 reward 的单轮 RL | 🚧 开发中 | 2026/12 | `rl/` |
| 训练 | Agentic RL | 在 Agent 环境中进行的多轮 Agentic RL 训练 | 🚧 开发中 | 2027/1 | `agentic_rl/` |

## 评测结果

### 单轮 SFT（Qwen3.6-27B）

以下结果引自 [SFT 实践报告 1.2 节](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen36_ascendc/zh/qwen36_ascendc_sft_report.md#12-输入输出评测)：在 cann-bench 上单轮生成 AscendC 算子，每个算子生成 5 次，统计 PASS@5 和 AVG@5。

| 对比模型 | Level 1 PASS@5 | Level 1 AVG@5 | Level 2 PASS@5 | Level 2 AVG@5 |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek-V4-Flash-0731(max) | 37.8 | 23.2 | 11.6 | 5.6 |
| DeepSeek-V4-Pro-0813(max) | 46.0 | 19.3 | 11.8 | 4.8 |
| GLM-5.2(max) | 39.3 | 28.3 | 6.4 | 1.3 |
| GLM-5.3(high) | 48.4 | 27.7 | - | - |
| gpt-5.6-sol | 80.2 | 56.5 | 37.3 | 21.2 |
| Qwen3.6-27B | 12.7 | 4.1 | - | - |
| **Qwen3.6-27B-SFT** | **67.3** | **45.5** | **28.2** | **10.2** |

Qwen3.6-27B-SFT 为全参数 SFT 后的模型。LoRA-SFT 以及仅使用开放数据训练的结果见 [sft/README.md](sft/README.md)，完整实验见 [SFT 实践报告](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen36_ascendc/zh/qwen36_ascendc_sft_report.md)。

### 多轮 Agentic SFT（Qwen3.8-27B）

以下结果引自 [Agentic SFT 实践报告（PR #130）](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen38_ascendc/zh/qwen38_ascendc_agentic_sft_report.md)：在 cann-bench Season 1 Micro16（KernelRelay，pass@2）与 Season 2 Official A3 58 题（Timebox-only）上的多轮真机评测结果：

| 对比模型 | 评测集 / Harness | 全用例通过率（20/20） | 均分 | 平均加速比 |
| --- | --- | ---: | ---: | ---: |
| DeepSeek-V4.1 | MicroSeason1 / Relay | 100%（16/16） | 77.67 | 1.44× |
| Qwen3.8-27B（Base） | MicroSeason1 / 基础多轮工程 | 25.00%（4/16） | 33.90 | - |
| Qwen3.8-27B（Base） | MicroSeason1 / Relay | 37.50%（6/16） | 44.38 | - |
| **Qwen3.8-27B（Agentic SFT）** | **MicroSeason1 / Relay** | **100%（16/16）** | **76.55** | **1.31×** |
| **Qwen3.8-27B（Agentic SFT）** | **Official A3 58 题 / Timebox-only** | **89.7%（52/58）** | **57.77** | **0.573×** |

训练配方、256K 离线预分词与双机复现步骤见 [agentic_sft/README.md](agentic_sft/README.md)。

## 快速开始

1. **获取开放数据**：从[数据讨论帖](https://gitcode.com/cann/cann-recipes-train/discussions/2)下载算子规格与代码。
2. **生成训练数据**：按 [data/README.md](data/README.md) 的第 2 步将算子样本转换为 JSONL 训练集。
3. **启动 SFT**：按 [sft/README.md](sft/README.md) 选择训练后端并启动训练。
4. **评测**：使用训练得到的权重生成算子代码，可提交到 [cannbench.com](https://cannbench.com) 评测。

当前全参样例的硬件要求为 8 卡 16 die Atlas A3，LoRA 样例为 4 卡 8 die Atlas A3，Qwen3.5-9B 等占用资源更少的模型正在开发中。

## 实践报告与数据

- [面向 cann-bench 的 AscendC 算子生成 SFT 训练实践](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen36_ascendc/zh/qwen36_ascendc_sft_report.md)
- [面向 cann-bench 的 Ascend C 算子生成 Agentic SFT 训练实践（PR #130）](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen38_ascendc/zh/qwen38_ascendc_agentic_sft_report.md)
- [开放 SFT 数据集](https://gitcode.com/cann/cann-recipes-train/discussions/2)：550 条样本。

## 目录结构

```text
npu_opgen/
├── README.md              # 本文档
├── data/                  # 数据生成
│   ├── synthesis/         # 第 1 步：算子仓源码 → 算子样本
│   └── formatting/        # 第 2 步：算子样本 → JSONL 训练集
│       ├── prompt_generator/
│       └── data_generator/
├── agent_env/             # Agent 环境
├── eval/                  # 评测服务
├── sft/                   # SFT 与 LoRA-SFT
│   ├── torchtitan/        # TorchTitan-NPU 全参数 SFT
│   └── mindspeed-mm/      # MindSpeed-MM 全参数 SFT 与 LoRA-SFT
├── agentic_sft/           # Agentic SFT（Qwen3.8-27B 256K）
│   ├── data_process/      # 多轮轨迹离线预分词、三层 Loss Mask 与字节偏移索引
│   └── torchtitan/        # TorchTitan-NPU + FLA 0.6.0 单/双机训练配方与预检脚本
├── rl/                    # RL
└── agentic_rl/            # Agentic RL
```

训练模块的目录层级固定为「模块 → 训练后端」，模型规格体现在配置文件名中。实践报告统一维护在 [cann-recipes-docs/train](https://gitcode.com/cann/cann-recipes-docs/tree/master/train)。

## 交流与贡献

- **复现问题与缺陷**：提交到 [Issues](https://gitcode.com/cann/cann-recipes-train/issues)。
- **实验结果、数据与方法讨论**：发布到 [Discussions](https://gitcode.com/cann/cann-recipes-train/discussions)。
- **代码与文档贡献**：流程见仓库 [CONTRIBUTION.md](../CONTRIBUTION.md)。欢迎贡献新的训练后端适配、模型规格适配、算子任务数据和实验结论。
