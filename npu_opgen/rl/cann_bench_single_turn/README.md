# AscendC 算子生成：单轮强化学习

模型读取一道算子题，一次生成包含 kernel、启动头文件、PyTorch 插件和 CMake 配置的答案。
Vime 把同一道题的多个答案组成一组，按各自的 CANN-Bench 评测结果计算奖励，再用 GRPO 更新模型。
如果希望模型看到编译或精度反馈后继续修改代码，请使用[多轮强化学习](../../agentic_rl/cann_bench_gym/README.md)。

## 训练流程

```mermaid
sequenceDiagram
    participant V as Vime
    participant M as vLLM
    participant C as 评测客户端
    participant E as CANN-Bench
    participant T as TorchTitan
    V->>M: 同一道题采样 N 个答案
    M-->>V: 答案、token 和 logprob
    loop 每个可提交的答案
        V->>C: 解析四个代码块，传入算子名和源码
        C->>E: 提交源码
        E-->>C: job_id
        C->>E: 按 job_id 查询评测结果
        E-->>C: 编译、用例精度、性能和服务分
        C-->>V: 标准化的评测报告
    end
    V->>T: 计算每个答案的奖励，按题分组训练
    T->>M: 同步更新后的权重，供后续采样使用
```

## 环境与资源

从 `cann-recipes-train` 仓库根目录执行下文命令。按 [Vime 环境说明](../../../vime-forge/README_zh.md) 准备
TorchTitan-NPU、Ray 和 TensorBoard，推理使用配套的 vLLM 0.30 与 vLLM-Ascend。
使用容器时，挂载整个 `cann-recipes-train` 仓库。确保训练进程和 Ray worker 访问仓库、模型和题集时使用相同的绝对路径。
另行部署支持 `/api/v1` 和 `1.x` 结果格式的 CANN-Bench 服务。

下表按单机、训练与推理分卡列出默认配置。DP、CP、TP 分别表示数据并行、上下文并行和张量并行。

| 模型及启动脚本 | 训练 | 推理 | 合计 | 每轮题数 × 每题答案数 |
| --- | --- | --- | ---: | ---: |
| [Qwen3.5-4B](run_qwen35_4b_single_node_npu_rl.sh) | 4 卡，DP2 × CP2 | 4 卡，TP4 | 8 卡 | 4 × 4 |
| [Qwen3.5-9B](run_qwen35_9b_single_node_npu_rl.sh) | 4 卡，DP1 × CP4 | 4 卡，TP4 | 8 卡 | 4 × 4 |
| [Qwen3.6-27B](run_qwen36_27b_single_node_npu_rl.sh) | 12 卡，DP3 × CP4 | 4 卡，TP4 | 16 卡 | 8 × 6 |
| [Qwen3.8-27B](run_qwen38_27b_npu_rl.sh) | 8 卡，DP1 × CP8 | 8 卡，两个 TP4 实例 | 16 卡 | 32 × 4 |

训练和推理使用不同 Python 环境时，分别指定解释器。下面的路径对应仓库[镜像配方](../../../vime-forge/docker/Dockerfile.npu.rl)：

```bash
export PYTHON=/app/uv-train/bin/python
export VIME_VLLM_PYTHON=/app/uv-vllm/bin/python
```

## 准备题集

训练集和周期评测集均使用 UTF-8 编码的 JSONL 文件，每行一道题。下面是一条示例，`input` 中的题目正文已省略：

```json
{"input":"请实现 AscendC 算子 div_v2。\n……","label":{"op_name":"div_v2","format":"4string"}}
```

| 字段 | 内容 |
| --- | --- |
| `input` | 完整提示词，包含算子描述、CPU 参考实现、接口定义、测试用例和回答格式 |
| `label.op_name` | 评测服务注册的算子名，须与插件注册名一致 |
| `label.format` | `4string`，要求模型依次输出 `kernel_src`、`launch_h_src`、`plugin_src` 和 `cmake_src` |
| `metadata` | 可选的题目来源、版本和目标平台。若提供 `op_name` 或 `submission_format`，须与 `label` 一致 |

用 `DATA_PATH` 指定训练集的绝对路径，例如 `$PWD/train.jsonl`。
如需周期评测，用 `EVAL_DATA_PATH` 指定独立评测集的绝对路径，例如 `$PWD/eval.jsonl`。训练集与评测集的题目应分开选取。

## 快速启动

以 Qwen3.5-9B 为例。`MODEL_DIR` 指向含 Hugging Face 权重、tokenizer 和配置的目录，
`CANN_EVAL_URL` 填评测服务的根地址。启动脚本会切换工作目录，请使用绝对路径。

```bash
export MODEL_DIR=/models/Qwen3.5-9B
export DATA_PATH="$PWD/train.jsonl"
export CANN_EVAL_URL=http://eval-host:8763
export OUTPUT_DIR="$PWD/vime-forge/outputs/qwen35-9b-rl"

bash npu_opgen/rl/cann_bench_single_turn/run_qwen35_9b_single_node_npu_rl.sh --dry-run
bash npu_opgen/rl/cann_bench_single_turn/run_qwen35_9b_single_node_npu_rl.sh
```

`--dry-run` 只打印启动参数。切换模型时，同时更换 `MODEL_DIR`、上表中的启动脚本和输出目录。
仅做生成与评测时，在对应模型的启动命令前加 `RUN_MODE=rollout`，只分配推理卡：

```bash
RUN_MODE=rollout NUM_ROLLOUT=1 MODEL_DIR=/models/Qwen3.8-27B \
  OUTPUT_DIR="$PWD/vime-forge/outputs/qwen38-27b-rollout" \
  bash npu_opgen/rl/cann_bench_single_turn/run_qwen38_27b_npu_rl.sh
```

## 训练配置

各模型脚本设置自己的默认值，再调用 [run_single_node_npu.sh](run_single_node_npu.sh)。
用环境变量调整资源和采样规模，用 [config.yaml](config.yaml) 配置评测、评分和推理调度。
本机配置可用 `--local /绝对路径/local.sh` 加载，额外的 Vime 参数放在 `--` 后。

### 采样与并行

| 参数 | Qwen3.5-4B / 9B、Qwen3.6-27B | Qwen3.8-27B |
| --- | ---: | ---: |
| 总上下文 `CONTEXT_LEN` | 36,864 | 65,536 |
| 单次输出 `RESPONSE_LEN` | 36,864 | 65,536 |
| 推理上下文 `VLLM_MODEL_LEN` | 65,536 | 65,536 |
| 思考预算 `THINKING_TOKEN_BUDGET` | 12,288 | 32,768 |
| 每个推理实例的并发 `CONCURRENCY` | 32 | 64 |

单次输出最多为 `min(RESPONSE_LEN, CONTEXT_LEN - 输入 token 数)`。思考和最终答案共用输出额度。
设 `THINKING_TOKEN_BUDGET=none` 关闭预算。模型自然生成的 `</think>` 参与训练，预算强制补出的结束标记只保留为上下文。
投机解码可与思考预算同时使用，方法设为 MTP（`method: mtp`）。

- 每轮题数和每题答案数由 `ROLLOUT_BATCH_SIZE`、`SAMPLES_PER_PROMPT` 控制。默认 `GLOBAL_BATCH_SIZE` 为两者的乘积，须能被训练 DP 数整除。
- 训练侧 `TP_SIZE=1`，`CP_SIZE>1`。脚本根据 `TRAIN_NPUS / CP_SIZE` 计算默认 `DP_SIZE`。例如 8 张训练卡设 `CP_SIZE=4`，得到 DP2 × CP4。
- 默认温度 `TEMPERATURE=0.6`，图模式为 `FULL_DECODE_ONLY`。3.8-27B 默认使用 `medium` 思考强度、128 MiB 权重同步缓冲区，两个 TP4 实例合计并发上限为 128。
- [配置文件](config.yaml) 中的 `vllm_additional_config` 关闭 NZ，并开启短请求优先。支持该调度策略的推理环境按 12,000 个输入 token 区分长短请求，长请求等待 3,000 ms 后提高优先级。可将 `scheduler_config.short_request_first_config.enabled` 设为 `false` 关闭。

### 训练与评测调度

| 配置 | 默认行为 |
| --- | --- |
| `NUM_EPOCH`、`NUM_ROLLOUT` | 训练 10 个 epoch；设置 `NUM_ROLLOUT` 后按指定轮数运行 |
| `LR` | 学习率 `1e-6` |
| `TRAIN_ENTRYPOINT` | `train_async.py` 单步异步，自动启用 TIS，截断范围 [0, 2]；设为 `train.py` 切换同步 |
| `EVAL_DATA_PATH` | 指定独立评测集后，每 `EVAL_INTERVAL=16` 个 rollout 评测一次，每题采样 5 条 |
| `SAVE_INTERVAL` | 每 16 个 rollout 导出一次 HF 权重，导出内容不含优化器状态 |
| `CANN_EVAL_ALIAS` | 评测实验名，默认 `vime-cann-single-turn-<时间戳>` |
| `OUTPUT_DIR` | 默认 `vime-forge/outputs/cann_single_turn/<时间戳>/` |

`cann_evaluator.queue_timeout` 默认 1800 秒，`cann_evaluator.execution_timeout` 默认 4800 秒，
分别约束编译/等待设备排队与编译、运行及终态结果获取；可在 [config.yaml](config.yaml) 中显式覆盖。

训练样本的评测默认在本轮完成。设 `CANN_ASYNC_EVALUATION=1`，可将本轮评测与下一轮生成重叠；
训练更新仍等待本轮奖励。此模式要求单步异步、训推分卡、每轮更新权重，且不启用 partial rollout 或额外超采。
独立评测集仍按同步方式评测。

## Reward 与失败样本

单轮先按[公共评分规则](../cann_bench_evaluator/README.md#独立评分)计算算子分数，再叠加回答格式和思考结束奖励。
默认精度全对加 `0.2`；至少一个用例通过就可以计性能分（`any_pass`）。

| 条件 | 单轮处理 |
| --- | --- |
| 编译成功，模型主动生成 `</think>`，该 token 的 logprob 有限且非零 | 加 `cann_single_turn.thinking_close_reward`，默认 `0.05`，设为 `0` 关闭 |
| 回答格式可修复并提交 | 从奖励中扣 `0.05` |
| 格式无法解析 / 检测到明显重复输出 | 分别记 `-0.1` / `-1.0`，跳过评测；重复输出优先 |
| 评测返回基础设施故障或要求重试，且客户端重试已耗尽 | 默认过滤该题组并补采；启用异步评测时跳过该题组的学习，不补采 |

### 配置性能分

复制完整的任务配置，在副本中修改 `cann_scoring`。例如将 `performance_accuracy` 设为 `full`，
只给精度全对的答案计算性能分。曲线、加速比上限和自定义评分器见[评测客户端](../cann_bench_evaluator/README.md#独立评分)。

```bash
cp npu_opgen/rl/cann_bench_single_turn/config.yaml "$PWD/single-rl.yaml"
# 编辑 single-rl.yaml 后启动
bash npu_opgen/rl/cann_bench_single_turn/run_qwen35_9b_single_node_npu_rl.sh -- \
  --custom-config-path "$PWD/single-rl.yaml"
```
