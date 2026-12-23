# Qwen3.8-27B Ascend C Agentic SFT 实践样例

本目录属于 [NPU 算子生成 Agent 全流程训练（`npu_opgen`）](../README.md) 的 **Agentic SFT** 阶段，是 [Qwen3.6-27B 单轮 Ascend C 算子生成 SFT](../sft/torchtitan/README.md) 的演进版本：从“算子规格 → 单轮直出完整代码”升级为**多轮工具交互与真机反馈驱动的 Agentic SFT**，让模型能够基于真实 Ascend NPU 的编译日志、逐用例精度回执和性能分析数据，持续完成算子首版实现、编译/精度修复与性能优化。

- 上一版单轮 SFT 报告：[qwen36_ascendc_sft_report.md](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen36_ascendc/zh/qwen36_ascendc_sft_report.md)
- 本版 Agentic SFT 实践报告：[qwen38_ascendc_agentic_sft_report.md](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen38_ascendc/zh/qwen38_ascendc_agentic_sft_report.md)

---

## 端到端链路概览

```mermaid
flowchart LR
    A["训练题库<br/>CANN 开源算子仓扩展（256 题）"] --> B["多轮采集 Harness<br/>cannbot-corpus (KernelRelay)"]
    B <--> C["真机评测服务<br/>cann-bench + PR #428"]
    B --> D["四阶段清洗与格式化<br/>多轮轨迹 JSONL"]
    D --> E["离线预分词与掩码<br/>data_process/prepare_agentic_data.py"]
    E --> F["256K 多机/单机训练<br/>torchtitan/ (CP8 × FSDP2/4 + FLA)"]
    F --> G["BF16 HF 导出 & 推理评测<br/>cannbot-corpus + cann-bench 评测服务"]
```

---

## 目录说明

| 路径                                       | 职责                                                                                                                                 |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| [`data_process/`](data_process/README.md) | 基于 `cannbot-corpus` 采集的多轮轨迹 JSONL 的字段契约、冻结模板预分词、细粒度 loss mask 重建与字节偏移索引生成脚本 |
| [`torchtitan/`](torchtitan/README.md)     | 基于 TorchTitan-NPU + FLA 0.6.0 的 256K/64K 全参 Agentic SFT 镜像、确定性 FFD 装箱 DataLoader、单机/双机启动脚本、预检门禁与验证结果 |

---

## 配套开源组件索引

本目录聚焦于**训练数据接入与 256K 长上下文训练复现**，多轮采集、真机评测服务与训练题集维护在各自独立仓库或 PR 中：

| 模块 | 仓库 / 入口 | 说明 |
| --- | --- | --- |
| **轨迹采集管线与 KernelRelay** | [https://gitcode.com/cann/cannbot-corpus](https://gitcode.com/cann/cannbot-corpus) | Gym + Pi Agent 沙箱调度，包含 Timebox 首版 + Teacher–Student 轮间交接的 `tasks/trajectory_kernel_relay`（开源流程中），用于采集并导出多轮轨迹 JSONL |
| **真机评测服务** | [https://gitcode.com/cann/cann-recipes-train/pull/428](https://gitcode.com/cann/cann-recipes-train/pull/428) | Ascend NPU 编译、执行、逐用例精度校验、Anti-Hack 与 `torch_npu.profiler` 性能证据接口 |
| **基准测试集与评分框架** | [https://gitcode.com/cann/cann-bench](https://gitcode.com/cann/cann-bench) | Ascend C 算子题面契约、用例、基线耗时及官方评分规则 |
| **A3 训练题集（防污染选题）** | 待开源（不公开仓库链接） | 依据 cann-bench Season 2 分布构造并排除重叠/近重复的 256 道 A3 训练候选题（L1 9 / L2 57 / L3 115 / L4 75） |

---

## 最短可验证复现路径

建议按以下四个可检查步骤完成从数据到训练与评测的闭环验证：

1. **采集并校验轨迹数据**：使用开源采集管线 [`cannbot-corpus`](https://gitcode.com/cann/cannbot-corpus) 采集并导出符合 [`data_process/README.md`](data_process/README.md) 字段契约的多轮轨迹 JSONL，运行 `--verify-only --limit 10` 确认本地 Qwen3.8-27B 分词器文件哈希、模板渲染哈希（`canonical_sha256`）与监督 token 数完全一致。
2. **离线预分词与索引生成**：使用 [`data_process/prepare_agentic_data.py`](data_process/prepare_agentic_data.py) 生成合并后的 `tokenized_merged.jsonl` 与 `.index.json`，并核对终端打印的 FFD 装箱数与填充率。
3. **单机 64K 冒烟与 256K 训练**：按 [`torchtitan/README.md`](torchtitan/README.md) 构建容器镜像；先以 `SEQ_LEN=65536 STEPS=40 CKPT_LOAD_ONLY=1` 验证 NPU、FLA 前反向与 loss/grad_norm 收敛，再切换单机或双机 256K 正式训练并自动导出 BF16 Hugging Face 权重。
4. **真机多轮评测**：将导出的 BF16 模型部署为 OpenAI 兼容推理服务（如 vLLM-Ascend），依据 [`cann-bench`](https://gitcode.com/cann/cann-bench) 与 [真机评测服务 PR #428](https://gitcode.com/cann/cann-recipes-train/pull/428) 部署真机评测环境，依据 [`cannbot-corpus`](https://gitcode.com/cann/cannbot-corpus) 部署多轮采集与 KernelRelay 管线，对公开算子题运行真机编译、精度与加速比评测。

---

## 训练与评测结果概览

- **单机 64K 训练链路验证**：16 die 40 步验证通过（0 Traceback，loss `0.66239 → 0.59293`，`16.87 s/step`，显存 `49.48 / 61.6 GiB`，MFU `31.1%`，FLA 与内置 GDN 数值差 `2.2e-4`），详见 [`torchtitan/README.md`](torchtitan/README.md)。
- **双机 256K 完整训练**：2 × 16 die（CP8 × FSDP4）、GBS 4、256K、3 epoch = **4,221 步**；25,891 条多轮轨迹（1.474 B tokens / 监督 45.08% / 5,628 packs）→ 末步 **loss 0.48717 / grad_norm 0.3819**，单步均值 **76.1 s**（≈13.8k tokens/s，MFU 54–69%），显存 54.82 / 61.6 GiB，总耗时约 4.4 天。训练结束后导出 **31 文件 / 18 shards / 51.77 GiB BF16 / 1,199 张量（含 15 个 `mtp.*`）**，可直接 `from_pretrained`。
- **真机多轮评测结果**：终版 27B 模型在 MicroSeason1 16 题（Relay 口径）取得 **16/16（100%）全用例通过、均分 76.55、平均加速比 1.31×（11 题 > 1.0×）**；在 `cann-bench` 2.1.1 Official A3 58 题（Timebox-only 口径）取得 **52/58（89.7%）全用例通过、均分 57.77、平均加速比 0.573×（11 题 > 1.0×）**。完整曲线与逐题分析见 [实践报告](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen38_ascendc/zh/qwen38_ascendc_agentic_sft_report.md)。
