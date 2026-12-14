# 数据生成

数据生成分为两步，两步之间以**算子样本目录**为接口：

```text
开源算子仓源码
    │  第 1 步：合成算子样本        synthesis/
    ▼
算子样本：<算子名>/desc/ + <算子名>/src/
    │  第 2 步：格式化为训练数据    formatting/
    ▼
JSONL 训练集
```

| 步骤 | 目录 | 输入 | 输出 | 依赖 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 1. 合成算子样本 | `synthesis/` | 开源算子仓源码与文档 | 算子规格 `desc/` 与 kernel 直调代码 `src/` | LLM Agent、NPU 上板测试 | 🚧 规划中 |
| 2. 格式化为训练数据 | [formatting](formatting/data_generator/README.md) | 算子样本 | 单轮 JSONL 训练集 | Python 3.10+ 标准库 | ✅ 已发布 |

[开放数据集](https://gitcode.com/cann/cann-recipes-train/discussions/2)提供的是第 1 步的产物。首次复现时下载开放数据，直接从第 2 步开始。

## 算子样本格式

```text
<算子名>/
├── desc/                  # 算子规格（题集）
│   ├── proto.yaml
│   ├── desc.md
│   ├── cases.yaml
│   └── golden.py
└── src/                   # kernel 直调交付件（答案）；多实现时使用 src_1、src_2
    ├── CMakeLists.txt
    ├── op_kernel/<算子名>_kernel.cpp
    ├── op_kernel/<算子名>_launch.h
    └── op_plugin/<算子名>_plugin.cpp
```

## 第 1 步：合成算子样本

将开源算子仓中 `aclnn` 交付形式的算子转换为 cann-bench 题集格式的规格和 kernel 直调形式的代码，并经过 anti-hack 检查和上板精度测试。流程与质量要求见 [SFT 实践报告第 3 章](https://gitcode.com/cann/cann-recipes-docs/blob/master/train/llm_sft/qwen36_ascendc/zh/qwen36_ascendc_sft_report.md#3-任务型数据构造)，代码转换基于 [cannbot-skills 的转换 skill](https://gitcode.com/cann/cannbot-skills/tree/master/ops/ascendc-registry-invoke-to-direct-invoke)。

## 第 2 步：格式化为训练数据

| 工具 | 职责 | 入口 |
| --- | --- | --- |
| `data_generator` | 将算子样本组装为 prompt / output / JSONL 数据集 | [data_generator](formatting/data_generator/README.md) |
| `prompt_generator` | 根据算子规格生成固定格式（Markdown 代码块 + one-shot 示例）的 prompt，由 `data_generator` 调用，也可单独用于评测或推理 | [prompt_generator](formatting/prompt_generator/README.md) |

两个工具 README 中的命令均在 `npu_opgen/data/formatting/` 目录下执行：

```bash
cd npu_opgen/data/formatting
python data_generator/generate_data.py \
  --source-root path-to-data \
  --output-dir generated-data \
  --clean
```

生成的 prompt 示例见 [generated_prompt_example.md](formatting/prompt_generator/generated_prompt_example.md)。生成的 JSONL 用于 [SFT 阶段](../sft/README.md)。
