# Agentic RL 快速开始

本例使用 **Qwen3.5-4B 和 Harbor** 完成一次 Agentic RL 训练更新。NPU 服务器负责模型推理和训练，CPU 服务器运行任务沙箱。

## Step 1：准备并检查环境

### 1.1 准备 NPU 运行环境

按[昇腾 NPU 环境](../platform_support/npu.md)准备容器和训推依赖。本例使用 8 张空闲 NPU，训练和推理各用 4 张。

### 1.2 服务化沙盒准备

在两台 CPU 服务器上，按[沙箱部署指南](../advanced/agentic_rl/sandboxes.md#22-harbor)准备 Harbor、Docker、SSH 登录和 Codex 所需的容器运行配置。再按 [Agent 安装指南](../advanced/agentic_rl/harness.md)准备 Node/Codex 离线包及安装包服务。安装包架构要匹配 CPU 结构。

在 NPU 服务器上保存一份外部 `~/.config/vime/sandboxes.json`，细节配置可以参照[双主机配置示例](../advanced/agentic_rl/sandboxes.md#1-选择后端并保存配置)。

使用[双主机容量设置](../advanced/agentic_rl/sandboxes.md#双主机冒烟配置)，替换 SSH 地址、密钥和 CPU 端路径。

开始训练前，要分别确认三条连接：**NPU 到 CPU 的 SSH 控制连接、沙箱到 NPU 的模型回调、沙箱到安装包服务的下载连接**。检查方法见[网络与回调说明](../advanced/agentic_rl/sandboxes.md#5-沙盒环境agent-harness和-vime-引擎之间的网络互联)。

下文沿用本次测试的回调方式：每台 CPU 服务器的 Docker 网桥地址 `172.17.0.1:18080`，通过预先建立的 SSH 反向隧道转发到 NPU 的 `127.0.0.1:18001`；同一网桥上的 `18123` 提供安装包下载。`172.17.0.1` 为本次部署的网桥地址，其他部署按实际网桥地址填写。若使用沙箱直连 NPU 的方式，按上述指南调整 `ADAPTER_*`。训练入口不会自动建立隧道或启动安装包服务。

## Step 2：下载模型和准备数据

### 2.1 下载 Qwen3.5-4B

使用 [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) 原始权重。以下下载命令使用 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)：

```bash
mkdir -p /data/models /data/agenticrl/raw /data/agenticrl/prepared
hf download Qwen/Qwen3.5-4B --local-dir /data/models/Qwen3.5-4B
```

### 2.2  TMax 任务准备

**TMax** 使用 [allenai/TMax-15K](https://huggingface.co/datasets/allenai/TMax-15K)：

```bash
hf download allenai/TMax-15K --repo-type dataset \
  --revision e3ded940596cc611c9815684ba51a7e8ee0cffc9 \
  --local-dir /data/agenticrl/raw/tmax
```

下载后按 [Terminal／TMax 数据准备指南](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/terminal_agent_rl/README.md#准备数据)转换、筛选任务，准备对应镜像，再用 Harbor 检查并导出 bundle。

已有 bundle 时，直接通过 `--bundle` 指定以下目录：

```text
<bundle>/
  rollout/train.no_gold.jsonl          # 训练输入，不含参考答案
  environment/agentenv_templates.jsonl # 任务与模板／固定摘要镜像的对应关系
  verifier/verifier_specs.jsonl        # 评测规格
  preparation_manifest.json           # 准备记录
```

在两台 CPU 服务器上准备 bundle 引用的任务镜像，核对镜像摘要。

## Step 3：启动一次训练

CP 默认为 1。本页沿用该默认值；CP=4 的配置方式见[训练设备分配](../advanced/agentic_rl/configuration.md#32-npu-分配)。

### 3.1 编写外部 local 配置

将下面内容保存为 NPU 服务器上的 `~/.config/vime/tmax.local.sh` (基于 [agenticrl.local.sh](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/common/agenticrl.local.sh.example) 作为样例进行配置)。它以验证通过的 local 文件为基础，保留训推环境、设备分配和 Harbor 设置；把路径、地址和端口换成实际使用的路径。

```bash
# 训推环境与模型：填写容器内可访问的路径。
export VIME_TRAIN_ENV=/opt/vime/train        # 训练 Python 环境，包含 Ray 和 TorchTitan
export VIME_VLLM_ENV=/opt/vime/rollout       # 推理 Python 环境，包含 vLLM-Ascend
export VIME_CANN_HOME=/opt/ascend/cann       # CANN 的安装路径
export VIME_NNAL_HOME=/opt/ascend/atb        # 配套 ATB 路径
export MODEL_PATH=/data/models/Qwen3.5-4B   # 基线模型文件路径
export MASTER_ADDR=192.0.2.10               # 替换为 NPU 服务器上 Ray 可用的本机 IP

# 使用 8 个设备：训练 TP=4、DP=1、CP=1，推理为四个 TP=1 引擎。
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 # 可见的NPU ID
export TRAIN_TP=4                          # 训练张量并行度
export TRAIN_DP=1                          # 训练数据并行度
export TRAIN_CP=1                          # 训练上下文并行度，默认值为 1
export ROLLOUT_GPUS=4                      # 推理设备数量，NPU 上也沿用此变量名
export VLLM_RANKS_PER_ENGINE=1              # 每个推理引擎使用的设备数量
export VIME_AGENT_MAX_CONTEXT_TOKENS=32768  # Agent 上下文预算
export MAX_TOKENS_PER_GPU=32768             # 训练动态微批次的 token 预算
export OUTPUT_DIR="/data/agenticrl/outputs/$RUN_NAME"    # 日志、轨迹等产物目录

# RAY 和 HCCL 相关配置 (可复用)
export VIME_WORKSPACE="/data/agenticrl/runtime/$RUN_NAME" # 缓存及运行文件根目录
export VIME_SLOT=51                        # Ray 端口分组编号，同机并行任务需分开
export VIME_RAY_TEMP_DIR=/tmp/vime-tmax-s51  # 本次 Ray 临时目录，保持路径较短
export RAY_MIN_WORKER_PORT=62000            # Ray worker 端口范围起点
export RAY_MAX_WORKER_PORT=62999            # Ray worker 端口范围终点
export HCCL_HOST_SOCKET_PORT_RANGE=64000-64050 # HCCL 主机通信端口范围
export HCCL_NPU_SOCKET_PORT_RANGE=65000-65050  # HCCL NPU 通信端口范围

# 沙箱控制连接与模型回调。
export VIME_AGENT_SANDBOX_BACKEND=harbor    # 选择 Harbor 后端
export VIME_AGENT_SANDBOX_CONFIG="$HOME/.config/vime/sandboxes.json" # 沙盒的配置文件路径
export ADAPTER_BIND_HOST=127.0.0.1          # vime agent adapter 的监听地址
export ADAPTER_PORT=18001                  # vime agent adapter 的监听端口
export ADAPTER_PUBLIC_HOST=172.17.0.1       # 沙箱内agent访问policy model服务的地址
export ADAPTER_PUBLIC_PORT=18080            # Agent 和 model 的通信端口

# 沙盒内 Agent 服务的相关配置
export VIME_AGENT_ARTIFACT_BASE_URL=http://172.17.0.1:18123 # CPU 服务器内加载 agent 安装包的本地服务
export VIME_AGENT_CODEX_NATIVE_TARBALL=/data/agenticrl/artifacts/codex-0.162.1-linux-arm64.tgz # Codex 官方平台包，版本与上游 vime 一致
export VIME_AGENT_CODEX_VERSION=0.162.1      # CODEX CLI 版本
# 使用 AgentENV 时可改用预装 harness 的卷，见 docs/zh/advanced/agentic_rl/harness.md 的“使用预装 harness 的卷”一节
export VIME_AGENT_WORKSPACE_PREP_TIMEOUT_SEC=300 # 工作区准备超时，秒
export VIME_AGENT_MARKER_TIMEOUT_SEC=15     # 单次完成状态查询超时，秒
export VIME_AGENT_MARKER_TIMEOUT_RETRIES=3  # 状态查询超时后的重试配置
export VIME_AGENT_MAX_TURNS_PER_SESSION=72  # 每个 Agent 会话的轮数上限
export VIME_AGENT_TASK_CONDA_PREFIX=''      # TMax 沿用任务镜像的 PATH
export VIME_AGENT_TASK_CONDA_SH=''          # TMax 不额外激活 Conda

# 冒烟测试可设置不保存模型checkpoint
export VIME_RL_SAVE_INTERVAL=off            # 本次只验证一次更新，不保存 checkpoint
```

### 3.2 启动 TMax 任务的 AgenticRL 训练

在NPU 机器上执行以下命令:

```bash
cd /path/to/cann-recipes-train/vime-forge

RUN_NAME=qwen35-tmax-harbor-4x8-$(date +%Y%m%d-%H%M%S) \
bash examples/terminal_agent_rl/run-tbench.sh --model qwen35-4b \
  --local "$HOME/.config/vime/tmax.local.sh" \
  --bundle /data/agenticrl/prepared/tmax-2048 \
  --agent codex \
  -- \
  --rollout-batch-size 4 \
  --n-samples-per-prompt 8 \
  --num-rollout 1 \
  --vllm-server-concurrency 8 \
  --router-policy consistent_hash \
  --optimizer.param-groups.0.optimizer-kwargs.lr 2e-6 \
  --multimodal-keys '{}'
```

本例收集 4 个题组、每题 8 条轨迹，完成一次训练和换权后退出。完整训练参数见 [Terminal／TMax 训练指南](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/terminal_agent_rl/README.md#启动训练)。

SSH 控制连接与模型回调的方向见 [沙箱网络互联](../advanced/agentic_rl/sandboxes.md#5-沙盒环境agent-harness和-vime-引擎之间的网络互联)。本例用 `consistent_hash` 按会话选择引擎，便于复用缓存。

## Step 4：查看输出日志和结果

本例的输出根目录为 `/data/agenticrl/outputs/<RUN_NAME>/`。按[查看运行产物](../operations/agentic-observability.md#查看运行产物)对照第一轮的采样、训练和权重更新日志。
