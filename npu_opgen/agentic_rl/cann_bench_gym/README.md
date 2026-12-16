# AscendC 算子生成：多轮强化学习

Pi 在沙箱里读题、编写算子、提交评测，再根据工具返回的编译、精度和性能信息继续修改代码。
从接到一道题到本次任务结束，称为一条 **episode**。同一道题采样 4 次，就是 4 条独立的 episode。
如果模型只需一次生成完整答案，使用[单轮强化学习](../../rl/cann_bench_single_turn/README.md)。

## 训练流程

先部署 CANN-Bench 和 Gym，再启动 Vime。Pipeline 为每条 episode 准备工作区，Gym 调度 Pi。
Vime 为每条 episode 建立一个 Adapter 会话，记录模型实际采样的 token 和 logprob。
Gym 的 Model Proxy 根据 episode 标识把 Pi 的请求转到对应会话。

```mermaid
sequenceDiagram
    participant V as Vime
    participant G as Gym Environment
    participant P as Pi
    participant X as Model Proxy
    participant A as Vime Adapter
    participant M as vLLM
    participant E as CANN-Bench
    V->>G: 发送题目材料，准备任务
    V->>A: 创建本条 episode 的会话
    V->>G: 登记 Adapter 地址和会话 ID
    G->>X: 绑定 episode 与会话
    V->>G: 启动 episode
    G->>P: 提供任务和沙箱
    loop 多轮生成与工具调用
        P->>X: 发送对话历史及上轮工具回执
        X->>A: 按 episode 转发请求
        A->>M: 发送输入 token 和采样参数
        M-->>A: 返回输出 token 和 logprob
        A-->>X: 模型回复或工具调用
        X-->>P: 返回本轮回复
        alt 读写文件
            P->>P: 在沙箱中执行命令，记录输出
        else 提交评测
            P->>E: 通过 Pipeline 评测工具提交源码
            E-->>P: 通过工具返回评测反馈
        end
    end
    G-->>V: 返回任务结论和评测记录
    A-->>V: 导出轨迹及训练掩码
    V->>V: 同题分组，计算奖励与优势，更新模型
    V->>M: 同步训练后的权重
```

## 环境与资源

按 [Vime 环境说明](../../../vime-forge/README_zh.md) 准备 TorchTitan-NPU、Ray 和配套的 vLLM 0.30 / vLLM-Ascend。
选择与模型匹配的 Pipeline 部署和 Vime 入口。下表为单机、训推分卡的默认配置。

| 配置 | [Qwen3.5-9B](run_qwen35_9b_npu_rl.sh) | [Qwen3.8-27B](run_qwen38_27b_npu_rl.sh) |
| --- | --- | --- |
| 训练 / 推理 / 合计 | 4 / 4 / 8 卡 | 8 / 8 / 16 卡 |
| 训练上下文并行 | CP4 | CP8 |
| 推理布局 | 一个实例，DP2 × TP2 | 两个独立实例，各 TP4 |
| Vime 总并发 / 每实例并发 | 32 / 32 | 32 / 16 |
| Pipeline 任务配置中的 `concurrency` | 8 | 32 |
| Gym 环境服务端口 | 22114 | 22124 |
| TensorBoard | 默认关闭 | 默认开启，训练环境需安装 `tensorboard` |

### 部署 Gym

以下命令在 `npu-data-pipeline` 仓库根目录执行。先按该仓的 `docs/vime_adapter.md` 安装 Gym 和沙箱依赖。
将 `CANN_EVAL_URL` 指向评测服务；由 Pipeline 负责提交算子和获取反馈。

```bash
export NPU_GYM_ROOT=/path/to/Gym
export CANN_SDK_PATH=/path/to/cann
export CANN_EVAL_URL=http://eval-host:8763
```

选择一套与模型对应的命令。`prepare` 生成部署文件，`serve` 在前台运行，训练时保持该终端开启。

**Qwen3.5-9B**

```bash
export NPU_TASK_RUNTIME_DIR="$PWD/runs/runtimes/vime-gym-qwen35-9b"
bash tasks/trajectory_910c/run_vime_qwen35_9b.sh prepare
bash tasks/trajectory_910c/run_vime_qwen35_9b.sh serve
```

**Qwen3.8-27B**

```bash
export NPU_TASK_RUNTIME_DIR="$PWD/runs/runtimes/vime-gym-qwen38-27b"
TASK=tasks/trajectory_910c/config/task.vime_qwen38_27b.yaml
bash deploy/run_task.sh "$TASK" prepare --port-base 22121
bash deploy/run_task.sh "$TASK" serve
```

跨容器部署时，driver 和 rollout worker 需要按相同路径访问 `runtime.token`，driver 还要读取同目录下的 `runtime.json`。
Vime 需要访问 Gym，Gym 也要能访问 rollout worker 上的 Adapter。多网卡环境可用 `VIME_HOST_IP` 指定回连地址。

## 准备题集

另开终端，以下命令均从 `cann-recipes-train` 仓库根目录执行。
用 [prepare_data.py](prepare_data.py) 从[单轮题集](../../rl/cann_bench_single_turn/README.md#准备题集)中提取材料，只需 Python 标准库：

```bash
python3 -m npu_opgen.agentic_rl.cann_bench_gym.prepare_data \
  --input "$PWD/train.jsonl" \
  --output "$PWD/npu_opgen/agentic_rl/cann_bench_gym/data/train.jsonl"
```

每行 `input` 要包含以下四个三级标题，每个标题后紧跟一个非空、闭合的 Markdown 代码块。
算子名取自 `label.op_name` 或 `metadata.op_name`，两者同时存在时须一致。

| 原始提示词中的标题 | 交给 Pipeline 的文件 |
| --- | --- |
| `### 算子 desc` | `desc.md` |
| `### 标准 golden 代码` | `golden.py` |
| `### 算子 proto` | `proto.yaml` |
| `### 算子 cases` | `cases.yaml` |

转换后每题仍占一行。`input` 只标识算子，`metadata.ascendc_materials` 保存材料全文。
Pipeline 用这些材料组装 Pi 的提示词和工作区。若题目带有 `target`，须与评测平台一致。
训练集和评测集分别转换，每次指定新的输出文件。

## 快速启动

按实际路径设置训练和推理环境。`MODEL_DIR` 需要包含 HF 权重、tokenizer 和模型配置。
使用容器时，挂载整个 `cann-recipes-train` 仓库。确保 driver 和 Ray worker 访问仓库、模型和题集时使用相同的绝对路径。

```bash
export PYTHON=/path/to/train-env/bin/python
export VIME_VLLM_PYTHON=/path/to/infer-env/bin/python
export VIME_VLLM_EXECUTABLE=/path/to/infer-env/bin/vllm
export DATA_PATH="$PWD/npu_opgen/agentic_rl/cann_bench_gym/data/train.jsonl"
export PIPELINE_ROOT=/path/to/npu-data-pipeline
```

按模型选择下面一组命令。`--dry-run` 只打印参数；正式启动前确认 `VIME_GYM_CONTROL_TOKEN_FILE`
指向刚才部署生成的文件。若指定了其他部署目录，相应调整路径。

**Qwen3.5-9B**

```bash
export MODEL_DIR=/models/Qwen3.5-9B
export VIME_GYM_CONTROL_TOKEN_FILE="$PIPELINE_ROOT/runs/runtimes/vime-gym-qwen35-9b/runtime.token"
bash npu_opgen/agentic_rl/cann_bench_gym/run_qwen35_9b_npu_rl.sh --dry-run
bash npu_opgen/agentic_rl/cann_bench_gym/run_qwen35_9b_npu_rl.sh
```

**Qwen3.8-27B**

```bash
export MODEL_DIR=/models/Qwen3.8-27B
export VIME_GYM_CONTROL_TOKEN_FILE="$PIPELINE_ROOT/runs/runtimes/vime-gym-qwen38-27b/runtime.token"
bash npu_opgen/agentic_rl/cann_bench_gym/run_qwen38_27b_npu_rl.sh --dry-run
bash npu_opgen/agentic_rl/cann_bench_gym/run_qwen38_27b_npu_rl.sh
```

同机默认连接 `127.0.0.1`。若只改地址，在启动前设置 `GYM_ENVIRONMENT_URL`，例如
`export GYM_ENVIRONMENT_URL=http://gym-host:22114`。地址只填协议、主机和端口。

## 训练配置

两个模型共用 [run.sh](run.sh) 和 [config.yaml](config.yaml)。修改奖励或超时时，复制**完整配置**并编辑副本：

```bash
cp npu_opgen/agentic_rl/cann_bench_gym/config.yaml "$PWD/gym-rl.yaml"
export GYM_CONFIG="$PWD/gym-rl.yaml"
```

`GYM_CONFIG` 指向的文件会替换默认 YAML。若只填写 `cann_gym.environment_url`，省略的
`credit_mode` 会回到代码默认值 `best`，而脚本配套的 YAML 使用 `terminal_eval_delta`。

| 配置 | 两套脚本的默认值及用法 |
| --- | --- |
| 每轮样本 | `ROLLOUT_BATCH_SIZE=8` 道题，`SAMPLES_PER_PROMPT=4` 条独立轨迹，global batch 为两者的乘积 |
| 本地 Ray 用卡 | `NPUS_PER_NODE` 默认是训练卡数与推理卡数之和。默认从 0 号卡开始分配可见设备，可用 `ASCEND_RT_VISIBLE_DEVICES` 指定卡号 |
| 并发 | `CONCURRENCY=32`，脚本按推理实例数均分并向上取整。修改它只影响 Vime，Pipeline 任务并发由各自的 `task.vime_*.yaml` 设置 |
| 上下文 | `CONTEXT_LEN=65536`，包含历史消息、工具输出和本轮回复。`RESPONSE_LEN=32768` 限制单次回复，须小于总上下文 |
| 采样 | 温度 0.6，top-p 1，top-k -1。训练端只记录实际采样 token 的 logprob，保留这组设置以便重算 |
| 训练 | `NUM_EPOCH=10`，`LR=1e-6`，按有效 token 求均值，PPO clip 为 0.2 / 0.28 |
| 异步与 TIS | `TRAIN_ENTRYPOINT=train_async.py` 默认启用单步异步和 TIS，截断范围 [0, 2]；设为 `train.py` 切换同步 |
| 推理与权重 | `FULL_DECODE_ONLY`，开启前缀缓存，`weight_nz_mode=0`，原生权重同步缓冲区 128 MiB |
| 保存 | `SAVE_INTERVAL=8`，导出 HF 权重。`OUTPUT_DIR` 默认是 `vime-forge/outputs/cann_gym/<RUN_NAME>/` |
| 评测实验名 | 默认沿用 `RUN_NAME`（由 `GYM_RUN_PREFIX` 和时间戳生成），可用 `cann_gym.eval_alias` 指定 |
| TensorBoard | `GYM_TENSORBOARD_PROJECT` 指定项目名，设为空字符串可关闭 |

修改上下文或输出上限时，同步调整 Pipeline 模型配置里的 `context_window` 和 `max_output_tokens`，重新执行 `prepare`。
脚本默认启动本地 Ray。共享机器上选择空闲的 `VIME_SLOT`；接入现有集群可设置 `VIME_EXISTING_RAY_ADDRESS`。
本机参数可从 `--local /绝对路径/local.sh` 加载，额外 Vime 参数放在 `--` 后。

### 超时与思考预算

- **一次模型请求**：Gym 代理和 Vime Adapter 的读取超时分别为 1,200 秒。前者由 Pipeline 的
  `upstream_request_timeout_seconds` 控制，后者由 `cann_gym.generation_read_timeout_seconds` 控制。
- **整条 episode**：Vime 从发出 `/run` 开始等待。默认读取 `runtime.json` 的执行与清理预算，
  再加一次 HTTP 请求时间（默认 30 秒）。显式设置 `cann_gym.episode_timeout` 时，以这个秒数为准，到期发起取消。
  两种来源至少要有一种。工具执行和评测等待占用 episode 时间。
- **每轮思考**：Pi 默认关闭 thinking budget。按需在 YAML 顶层增加以下字段。脚本已配置
  `<think>` 和 `</think>` 边界；预填的思考 token 计入预算，强制补出的结束标记不计 loss。
  可同时使用 MTP（`method: mtp`）。

```yaml
rollout_extra_sampling_params:
  thinking_token_budget: 12288
  repetition_detection:
    min_pattern_size: 16
    max_pattern_size: 512
    min_count: 4
```

重复检测默认使用上述三个值，设 `repetition_detection: null` 可关闭。额外参数中的 `max_tokens` 只能调低当前请求的输出上限。

### Qwen3.8-27B 的 P/D 分离

默认两个推理实例各自完成 prefill 和 decode。推理环境安装匹配 vLLM 0.30 的 Mooncake V2 后，
可用 [P/D 配置](vllm_pd_qwen38_27b.yaml) 将 8 张推理卡分为 P TP4 和 D TP4，两组都同步权重：

```bash
bash npu_opgen/agentic_rl/cann_bench_gym/run_qwen38_27b_npu_rl.sh -- \
  --vllm-config "$PWD/npu_opgen/agentic_rl/cann_bench_gym/vllm_pd_qwen38_27b.yaml"
```

同机多套部署要分别设置 `kv_port`。短请求优先只配置在 P 组；覆盖 `additional_config` 时保留
`weight_nz_mode: 0`。细粒度前缀匹配可追加 `--vllm-prefix-match-unit 32`，P、D 两端的值须一致且能整除缓存块大小。
切换混合图可追加 `--vllm-compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'`。

## 轨迹与奖励

### 哪些 token 参与训练

Adapter 按实际采样的 token 拼接各轮回复。模型生成的代码和工具调用参与 loss，题目、历史输入和工具回执只提供上下文。
如果后续请求的历史发生变化，无法沿用原来的 token 前缀，一条 episode 可能导出多个训练片段。

同一条 episode 的片段共用终局 reward。GRPO 按同一道题的独立 episode 计算组内统计，再把优势分配给各自的片段。
因此，一条轨迹拆成多个片段不会增加它在组均值中的计数。一次提交只是轨迹上的一个位置，评测次数也不会增加样本数。

### 如何选择奖励模式

`cann_gym.credit_mode` 决定用哪次评测计算终局分，以及是否按提交区间调整 token 的优势。
配套的 [config.yaml](config.yaml) 默认使用 `terminal_eval_delta`。下表列出正常结束时的行为。

| 模式 | 终局分来源 | 区间优势 | 训练范围 |
| --- | --- | --- | --- |
| `terminal_eval_delta`（默认） | 最后一次可评分的正式提交 | 相邻评测分差 | 完整轨迹 |
| `terminal_only` | 最后一次可评分的正式提交 | 无 | 完整轨迹 |
| `best` | Pipeline 选定结果 | 无 | Pi 默认裁到选中提交 |
| `best_eval_delta` | Pipeline 选定结果 | 相邻评测分差 | 完整轨迹 |
| `discounted_delta` | Pipeline 选定结果 | 当前和后续分差的折扣和 | 完整轨迹 |
| `discounted_score`（Kevin Sum） | Pipeline 选定分仅用于记录 | 当前和后续评测分的折扣和，按组标准化 | 仅有有效区间回报的 token 获得优势 |

正式提交指模型通过工具提交的源码。已结算的编译或精度失败也算一次，框架追加的复评不算。
Pipeline 选定结果取复评报告 `final_key`，没有复评时取 `selected_attempt`。
`best` 用原始提交轮次裁剪训练轨迹，设 `cann_gym.selected_truncate_to_submission: false` 可保留完整轨迹。
如果开启裁剪却无法核实选中提交的位置，该轨迹保留分数，loss 全部屏蔽。

Vime 用[公共评分器](../../rl/cann_bench_evaluator/README.md#独立评分)计算训练 reward，Gym 的 0/1 验收值单独记为 `gym_reward`。
多轮默认 `performance_accuracy: full`，即精度全对才计性能分。终局分只在选中结果为 `anti_hack_fail` 时额外扣 `0.1`。

### 区间优势如何分配

Pi 用提交 ID、源码哈希和评测任务 ID 核对提交轮次。一个区间从上次提交之后开始，到本次提交的模型输出结束。
同一份源码复评后，区间评分使用最新可评分结果，提交位置保持不变。这个规则也适用于 `terminal_eval_delta`，
其终局分仍取正式提交。缺少可核验的边界时跳过相应区间；只重复查询或提交相同源码的区间屏蔽梯度。

区间计分时，每次有效提交若判为 `anti_hack_fail`，先扣 `0.1`，再计算分差或折扣回报。
例如三次提交依次为编译失败、违规、修复后得 `0.8` 分，区间使用的分数为 `0、-0.1、0.8`，
相邻分差为 `-0.1、+0.9`。若最终选中修复版，终局分仍为 `0.8`。

- **直接分差**：`Global = 终局分 − 同题组均值`，不除标准差。从第二次有效提交起，
  `Local = 本次分数 − 上次分数`，区间内的优势为 `Global + local_advantage_weight × Local`。
  权重默认 `0.5`。首次提交及之前的输出、正常结束时最后一次提交之后的输出都只用 Global。
- **折扣分差**：把 Local 换为本次分差加上后续分差的折扣和。`credit_discount_gamma` 默认 `0.4`，
  相同源码的重复提交不多算一步，折扣不跨过缺失的边界。
- **折扣累计分**：从首次有效提交起累计折扣后的评测分。在同题组汇总全部有效区间回报，
  按 `(回报 − 组均值) / (总体标准差 + 1e-8)` 标准化。该模式直接使用标准化后的回报，不叠加 Global 或局部权重。

仅用终局分的 `best` 和 `terminal_only` 沿用 Vime 的 GRPO 归一化配置。
如需只减组均值，可在启动命令的 `--` 后追加 `--disable-grpo-std-normalization`。

### 中断时的训练范围

未拿到有效终局回执时，Vime 对可恢复的中断使用已结算的评测快照。
`best` 和 `best_eval_delta` 比较各版源码的奖励，同源码以最新可评分结果为准；
两种 `terminal` 模式仍取最后一次可评分的正式提交，折扣模式以最后一笔已结算结果作为交付分。
已有正式终局回执时，即使复评为 0 分，也按对应模式正常取分。

沙箱启动重试耗尽且模型未生成任何 token 时，该次采样记为无效，不计入评测均分和训练组内统计。
若已采集到可训练的轨迹但没有可用分数，训练时以 0 分保留。
区间模式下，若从超时或 Agent 中断中恢复，并能定位最后一次有效提交，之后尚未评测的输出只保留为上下文。
完整消息仍按 episode 归档。

## 附录：接入其他 Gym 任务

已有 Vime 配方可在自定义生成函数中复用 [run_episode](gym_episode.py) 和 [get_runtime](adapter.py)。
用 `GymConnection` 配置服务地址、协议和等待时间，`prepare` 回调负责把本任务的材料交给 Gym。
默认使用 Gym 返回的标量 reward；需要自定义评分或裁剪时，通过 `settle` 回调在导出训练样本前处理。
AscendC 的实现见 [generate.py](generate.py)。
