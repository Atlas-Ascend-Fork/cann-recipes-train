# 单轮 RL 快速开始

用 Qwen3.5-4B 对数学题做一次 GRPO 训练更新。模型每次读取一道题并生成回答，评分器根据标准答案计算奖励。

## 选择模型

表中 ✅ 表示当前 Vime Forge 的 Ascend TorchTitan 入口或配套配置提供此能力，❌ 表示这些示例未提供。训练并行与推理部署分别列出。每一行对应独立能力，组合使用时需核对模型 recipe 和设备数。

| 并行或特性 | Qwen3（4B／30B-A3B） | Qwen3.5（4B／9B） | DSV4（DeepSeek-V4 Flash） |
| --- | --- | --- | --- |
| 数据并行／FSDP | ✅ | ✅ | ✅ |
| 训练张量并行（TP） | ✅ | ✅ | ❌ |
| 训练上下文并行（CP） | ❌ | ✅ | ✅ |
| 训练专家并行（EP） | ✅ 30B-A3B | ❌ | ✅ |
| 训练流水线并行（PP） | ❌ | ❌ | ❌ |
| 训推分卡／共卡 | ✅ | ✅ | ✅ |
| Prefill／Decode 分离 | ✅ 30B-A3B 配置 | ✅ 需配置 P/D 拓扑 | ✅ 有专用 YAML |
| 同步／单步异步／全异步 | ✅ | ✅ | ✅ |
| MoE 路由重放（R3） | ✅ 30B-A3B | ❌ | ✅ |
| MXFP8／MXFP4 低精度 RL | ❌ | ❌ | ✅ |
| OPD（在线策略蒸馏） | ✅ | ✅ | ✅ |
| SWE-Gym／Terminal／TMax Agentic RL 入口 | ❌ | ✅ | ✅ |

Qwen3 的 4B 为稠密模型，EP 和 R3 只适用于这一列的 30B-A3B。Qwen3.5 启用 CP 时要求训练 TP=1。

| 模型 | 启动命令（从 `vime-forge` 运行） |
| --- | --- |
| Qwen3-4B | `bash scripts/launcher/run-qwen3-4B.sh` |
| Qwen3-30B-A3B | `bash scripts/launcher/run-qwen3-30B-A3B.sh` |
| Qwen3.5-4B／9B | `bash scripts/launcher/run-qwen35.sh --model qwen35-4b`，或改用 `--model qwen35-9b` |
| DeepSeek-V4 Flash | `bash scripts/launcher/run-dsv4.sh` |

## 准备环境、模型和数据

1. 按[昇腾 NPU 环境](../platform_support/npu.md)加载镜像、挂载模型和数据目录。本例使用 8 张空闲 NPU，训练与推理各用 4 张。
2. 准备 Qwen3.5-4B 权重和数学题 JSONL。见下方的数据格式与默认路径。

## 训练数据

训练入口默认从 `$VIME_MODEL_ROOT/Qwen3.5-4B` 加载模型，从 `$VIME_DATA_ROOT/dapo-math-17k.jsonl` 读取 DAPO-Math-17K 数据集。可在外部 `local.sh` 中分别设置 `MODEL_PATH` 和 `PROMPT_DATA` 来指定其他路径。

JSONL 文件每行一道题，`prompt` 是对话消息列表，`label` 是标准答案。训练入口使用模型的聊天模板格式化 `prompt`，并使用 `deepscaler` 根据 `label` 为模型的数学答案评分。

```json
{"prompt": [{"role": "user", "content": "计算 1+1，并将最终答案写在 \\boxed{} 中。"}], "label": "2"}
```

## 配置并启动

从 `vime-forge` 目录复制本地配置：

```bash
cp -n scripts/launcher/common/local.sh.example scripts/launcher/common/local.sh
```

在 `local.sh` 中填好训练、推理环境和 CANN/ATB 路径，并按实际环境填写以下配置：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MODE=sync COLOCATE=off
export TRAIN_TP=1 TRAIN_DP=4 TRAIN_CP=1
export ROLLOUT_GPUS=4 VLLM_RANKS_PER_ENGINE=4
export MODEL_PATH=/data/models/Qwen3.5-4B
export PROMPT_DATA=/data/dapo-math-17k.jsonl
```

先跑一轮小批次，确认数据能生成、训练能完成以及权重能更新：

```bash
bash scripts/launcher/run-qwen35.sh --model qwen35-4b -- \
  --num-rollout 1 --rollout-batch-size 4 --n-samples-per-prompt 4
```

启动日志会打印 TensorBoard 和日志目录。核对日志中的训练步、奖励与耗时，再按需要增加 rollout 数和批大小。调度模式见[同步、单步异步与全异步](../rollout/scheduling.md)，参数覆盖顺序见 [TorchTitan 启动器](../advanced/torchtitan-launcher.md)。
