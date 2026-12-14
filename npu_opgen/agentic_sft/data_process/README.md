# Agentic SFT 轨迹数据组织与离线预处理

本目录提供将开源采集管线 [`cannbot-corpus`](https://gitcode.com/cann/cannbot-corpus) 采集并清洗导出的 Ascend C 多轮轨迹 JSONL 直接转换为 **TorchTitan-NPU 可读取的预分词数据与字节偏移索引** 的脚本 [`prepare_agentic_data.py`](prepare_agentic_data.py)。

训练侧不按 32 份切分数据文件，而是采用**“离线预分词单文件 + 字节偏移索引 + 运行时确定性 FFD 装箱”**链路：

```text
cannbot-corpus 采集并清洗的多轮轨迹 JSONL
  └─ prepare_agentic_data.py（按 Qwen3.8 冻结模板渲染 + 精细 loss mask + 校验）
       ├─ tokenized_merged.jsonl       # 每行包含 input_ids 与未移位 labels（-100 掩码）
       └─ tokenized_merged.index.json  # 每条记录的 byte offset / bytes / tokens / SHA-256
            └─ TorchTitan 运行时 PackedTrajectoryDataLoader
                 ├─ 所有 rank 本地执行相同 FFD 装箱计划（零通信、校验 plan_hash）
                 ├─ 每步按 dp_world_size（单机 2 / 双机 4）各取 1 个 pack，文档内 shift 一次
                 └─ 同组 8 个 CP rank 读同一 pack，框架按序列维连续切 8 段（CP 组不跨机）
```

---

## 1. 数据来源与组织方式

训练输入为由开源采集工程 [`cannbot-corpus`](https://gitcode.com/cann/cannbot-corpus) 在真实 Ascend NPU 评测闭环中采集、经四阶段清洗导出的消息级多轮轨迹 JSONL 文件（支持单文件或多批次 JSONL 合并输入，并可附带同目录下的模板与资产校验清单 `qwen3.8-27b.index.json`）。

> **多文件合并提示**：
>
> - `--inputs` 支持按顺序传入多个采集批次的 JSONL 文件，脚本会自动合并输出单个预分词文件与伴生 `.index.json`。
> - 混合多个批次文件时，建议添加 `--dedupe-by-id` 按样本 `id` 做去重防护，避免重复采样。

---

## 2. 数据字段契约与三层 Loss Mask

输入轨迹 JSONL 每行包含 `messages`、`tools`、`target_message_indices`、`message_loss_mask`、`target_char_spans`、`excluded_tool_call_spans`、`num_tokens`、`num_supervised_tokens` 与 `canonical_sha256`。

`prepare_agentic_data.py` 严格沿用采集与训练对齐的冻结编码口径（`enable_thinking=True`、`preserve_thinking=True`、`reasoning_effort=xhigh`）：

1. **消息级目标选择**：仅监督 `target_message_indices` 指定的 assistant 消息，并校验与 `message_loss_mask` 完全一致；compact 摘要与切分补入的上下文仅作输入，不参与 loss。
2. **字符区间 → Token 级细粒度掩码**：按 `target_char_spans` 映射目标 assistant 段（含 `<think>` 思考过程、自然语言回复、有效工具调用及 `<|im_end|>\n`），再依据 `excluded_tool_call_spans` 将失败的工具调用片段单独置为 `-100`，并逐条硬校验 `canonical_sha256`、`num_tokens` 与 `num_supervised_tokens`。
3. **单次文档内因果移位**：离线落盘的 `labels` 保持**未移位**（`labels_pre_shifted: false`）；训练侧 `PackedTrajectoryDataLoader` 在装箱时对每条文档内部做唯一一次 `labels[1:] + [-100]` 移位，确保绝不跨文档预测下一个 token。

---

## 3. 使用方法

以下命令建议在 [TorchTitan 训练容器](../torchtitan/README.md) 中执行（已内置匹配的 `transformers==5.22.1` 与 `tokenizers==0.23.2`）。

### 3.1 只读校验（推荐先跑 10 条确认模板与分词器哈希一致）

```bash
python3 prepare_agentic_data.py \
  --inputs /data/corpus/trajectories_sample.jsonl \
  --manifest /data/corpus/qwen3.8-27b.index.json \
  --tokenizer /model \
  --verify-only \
  --limit 10
```

### 3.2 生成 256K 完整训练集（默认丢弃超过 262,144 tokens 的极少数超长样本）

例如合并多份采集导出的 JSONL 文件：

```bash
python3 prepare_agentic_data.py \
  --inputs \
    /data/corpus/trajectories_part1.jsonl \
    /data/corpus/trajectories_part2.jsonl \
  --manifest /data/corpus/qwen3.8-27b.index.json \
  --tokenizer /model \
  --output /data/tokenized/tokenized_merged.jsonl \
  --max-tokens 262144 \
  --overlength-policy drop \
  --workers 16 \
  --dedupe-by-id
```

执行后会输出两个文件，并在终端打印完整统计与 FFD 装箱预览（含 `num_packs`、`fill_ratio`、`steps_per_epoch_dp2`、`steps_per_epoch_dp4` 与 `plan_hash`）：

- `/data/tokenized/tokenized_merged.jsonl`
- `/data/tokenized/tokenized_merged.index.json`

### 3.3 生成 64K 快速验证集（用于单机冒烟与数值对齐）

若需复现单机 64K 验证（将少量采集样本截断至 65,536 tokens）：

```bash
python3 prepare_agentic_data.py \
  --inputs /data/corpus/trajectories_smoke.jsonl \
  --manifest /data/corpus/qwen3.8-27b.index.json \
  --tokenizer /model \
  --output /data/tokenized_64k/tokenized_merged.jsonl \
  --max-tokens 65536 \
  --overlength-policy truncate \
  --workers 8
```

### 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--inputs` | 必填 | 一个或多个采集导出的消息级轨迹 JSONL 路径，按传入顺序处理 |
| `--tokenizer` | 必填 | 本地 Qwen3.8-27B HF 目录（含 `tokenizer.json`、`chat_template.jinja` 等） |
| `--manifest` | 自动查找 | 可选清单 `qwen3.8-27b.index.json`，用于读取冻结模板参数、资产哈希与 tokenizer 后端配置 |
| `--output` | 非只读必填 | 输出的预分词合并 JSONL 路径，同目录自动生成 `.index.json` |
| `--max-tokens` | `262144` | 单条样本最大长度上限 |
| `--overlength-policy` | `drop` | 超长样本处理策略：`drop`（跳过并记录 ID）、`error`（直接报错）、`truncate`（截断至上限） |
| `--workers` | `1` | CPU 多进程并行分词数（输出顺序保持确定性） |
| `--dedupe-by-id` | 关闭 | 合并多个文件时按样本 `id` 去重（保留首次出现） |
| `--verify-only` | 关闭 | 仅校验渲染文本哈希、token 数、监督数与 FFD 装箱统计，不写磁盘 |
