# torchtitan 启动器

Ascend NPU 上以 torchtitan 后端 + vLLM rollout 跑 RL 训练的启动脚本。

```
scripts/torchtitan/
  run-qwen3-4B.sh              入口，训练参数
  common/launcher.sh       上游公共机制：组装、Ray 启停、提交与归档
  common/default.sh        开关与环境的默认值
  common/local.sh          本机路径与实验覆盖（不上库）
  common/local.sh.example  模板
```

## 启动

```bash
bash scripts/torchtitan/run-qwen3-4B.sh
```

首次使用需先建本机配置：复制 `common/local.sh.example` 为 `common/local.sh`，填入路径、CANN 位置、venv 与可见卡。不建也能跑，但路径多半不对。要多份配置时按 `local.<experiment>.sh` 各存一份，用 `--local` 切换。

所有使用公共 launcher 的模型入口接受以下选项：

```
--local <name|path>   配置文件：名称相对 common/，也支持仓库外的绝对路径
--dump-dir <path>     落 rollout 数据
--replay-dir <path>   回放已落的数据（与 --dump-dir 互斥）
```

`--` 之后的内容原样追加到训练命令行末尾，因此覆盖同名参数：

```bash
bash scripts/torchtitan/run-qwen3-4B.sh --local local.<experiment>.sh -- --num-rollout 5 --training.max_norm 0.5
```


### 模型脚本接入 AgenticRL 的约定

模型脚本直接运行即为单轮 RL；AgenticRL 由 [examples/](../examples/) 下的任务入口启动，它先完成任务配置，再 source 同一个模型脚本，因此一份模型参数同时服务两种训练。公共 launcher 在拼接命令行时插入 `AGENTIC_ARGS`（单轮为空），顺序为：

```
TRAIN_ARGS(模型) → AGENTIC_ARGS(任务) → OVERRIDE_ARGS(local.sh) → -- 之后的参数
```

希望被 AgenticRL 复用的模型脚本需满足两条：

1. **共享变量写成可覆盖形式**，如 `SEQ_LEN=${SEQ_LEN:-10240}`。任务入口在 source 模型脚本之前预设 `SEQ_LEN`、`MAX_RESPONSE_LEN`、`MAX_PROMPT_LEN`、`PROMPT_DATA`，由这些变量派生的参数会自动跟随。写死赋值会覆盖预设值，导致 Agent 上下文与训练长度不一致。
2. **单轮专有的参数用 `VIME_RL_TASK` 开关添加**。该变量在单轮路径上由公共 launcher 置为 `singleturn`，AgenticRL 路径上则是任务名：

```bash
add_when VIME_RL_TASK singleturn ROLLOUT_ARGS -- --apply-chat-template --rm-type deepscaler
```

数据集 chat 模板和规则奖励属于单轮数据路径：AgenticRL 的提示词、工具与奖励由 Agent 适配器提供，其提示词直接保留会话结构，跳过单轮数据的模板渲染。`--apply-chat-template` 是开关型参数，后续参数无法撤销，只能从源头不添加。轨迹 dump 同理，AgenticRL 按 `VIME_RL_DUMP_MODE` 自行选择。

资源分配、batch、采样数、训练长度、温度均为共享参数，保留在模型脚本中，由 `local.sh` 的变量或 `--` 之后的参数覆盖；上下文长度是 AgenticRL 专有的，只能通过 `VIME_AGENT_MAX_CONTEXT_TOKENS` 调整。任务数据包与智能体用 `--bundle`、`--agent` 选择，详见 [AgenticRL 配置](../examples/README.md)。`common/launcher.sh` 和 `common/default.sh` 保持上游版本。

## 1. 参数分类与优先级

为了方便本地根据不同环境和实验目的进行参数修改，需要将参数进行分类，在不同切换环境或者模型模型时可以更方便快捷。

| 类别 | 内容 | 位置 | 何时改动 |
|---|---|---|---|
| **训练参数** | `train.py` 入参 | `run-[model].sh` | 修改默认训练参数 |
| **开关** | 控制哪些训练参数被加入 | `common/default.sh` | 新增参数 |
| **环境** | 路径、卡、端口、ray worker 环境变量 | `common/default.sh` | 新增参数 |

local.sh 中可以对上述配置进行临时覆盖，可以有多个 local.sh 脚本，运行时按 --local 指定进行切换，`common/local.sh` 在 `common/default.sh` **之前** source，后者只填补尚未设置的项并派生其余。因此在 `local.sh` 里设 `VIME_WORKSPACE`，由它派生的七个路径会一起改变。开关与环境在 `common/default.sh` 里一律写作 `${VAR:-默认值}`，已设过的值优先；训练参数通过追加覆盖。
优先级：

```
命令行  >  环境变量 / local.sh  >  common/default.sh / run-qwen3-4B.sh
```

训练参数没有环境变量这一档（bash 数组无法 `export`），其余相同。


---

## 2. 脚本说明

### 2.1 run-qwen3-4B.sh

入口脚本，配置训练参数。其中参数设置放在两个 launcher 调用之间：

```bash
source .../common/launcher.sh
configure_run "$@"     # local.sh、default.sh 参数加载等

  ... 参数声明 ...

start_run              # 校验、组装、启动
```

参数按用途分成具名数组，最后拼进 `TRAIN_ARGS`，拼接顺序即命令行顺序：

```bash
GRPO_ARGS=(
   --advantage-estimator grpo
   --eps-clip      0.2
   --eps-clip-high 0.28
)
add_when TIS_ON 1 GRPO_ARGS -- --use-tis --tis-clip 2.0 --tis-clip-low 0.0

TRAIN_ARGS=(
   "${PLACEMENT_ARGS[@]}" "${CKPT_ARGS[@]}" "${ROLLOUT_ARGS[@]}"
   "${VLLM_ARGS[@]}"      "${EVAL_ARGS[@]}"  "${PERF_ARGS[@]}" "${GRPO_ARGS[@]}"
   "${RECIPE_ARGS[@]}"    "${TB_ARGS[@]}"    "${MISC_ARGS[@]}"
)
```

`add_when <变量> <取值|nonempty> <数组> -- <参数...>` 在开关匹配时追加，`gate_when <变量> <取值> <数组>` 在不匹配时清空整组。

加新参数时，用到不止一处、或 launcher 要读它做校验的，才提取成变量，其余就地写在使用处。现有的提取项：`SEQ_LEN` 供 rollout 上下文与 vLLM 的 max-model-len 使用（torchtitan 的 `training.seq_len` 由后端从 `--rollout-max-context-len` 推出，脚本里不写）；`GLOBAL_BATCH` 是另外两个的乘积；`MAX_RESPONSE_LEN` 与 `VLLM_RANKS_PER_ENGINE` 参与校验。

`RECIPE_ARGS` 里的 `--module` / `--config` 指向 torchtitan 预置配置函数（`vime/backends/torchtitan_utils/models/<族>/config_registry.py`）。tyro 表达不了的配置放在预置配置里：模型 flavor 与 attention 后端、优化器超参（上游把 lr/betas/weight_decay 挪进了 `ParamGroupConfig.optimizer_kwargs`）、精度三件套、激活重计算策略。要改这些就改预置配置函数，其余仍在本脚本用 `--section.key` 覆盖。

`⚠` 标记改动后会出问题的值：精度设置、与 megatron 对齐的取值。

训练与 rollout 的卡分配写在 `PLACEMENT_ARGS` 里。当前是两者各占一半、互不相交；改成共卡则把两者都设为可见卡数并加 `--colocate`。

开新实验的方式是复制这个文件：`RUN_NAME` 默认取自文件名，决定 ckpt、TensorBoard 与归档目录的名字。

### 2.2 default.sh

开关与环境的默认值，分两段。它同时就是 `local.sh` 可配置项的清单——每一行都是 `${VAR:-默认值}`，在 `local.sh` 里 `export` 同名变量即可覆盖任意一项。

三个根决定其余：

| 根 | 派生出 |
|---|---|
| `VIME_WORKSPACE` | `VIME_DATA_ROOT`、`VIME_CKPT_ROOT`、`VIME_TB_ROOT`、`TRITON_CACHE_DIR`、`HF_HOME`、`ASCEND_CACHE_PATH`；公共 Ray 临时目录也以此为根 |
| `VIME_SLOT` | Ray、vLLM engine、HCCL 的派生端口与 `VIME_RAY_TEMP_DIR` |
| `VIME_TRAIN_ENV` / `VIME_VLLM_ENV` | 公共 launcher 使用的训练与推理环境 |

文件末尾的 `RT_ENV` 是交给 ray worker 的环境变量：NPU 与 vLLM 的各项规避设置，每项都注明了存在的原因。launcher 另外追加解析后的四项（`TENSORBOARD_DIR`、`PYTHONPATH`、`VIME_VLLM_EXECUTABLE`、`VIME_VLLM_PYTHON`）与确定性相关项，其中 vLLM 入口保留用户的显式覆盖。

### 2.3 local.sh

本机取值，不上库。复制 `local.sh.example` 后填写。可保留多份，运行时用 `--local` 指定；不带路径的名字相对 `common/` 解析，指定了不存在的文件会报错退出。

可设置的全部参数：

| 变量 | 默认值 | 说明 |
|---|---|---|
| **根** | | |
| `VIME_WORKSPACE` | `/tmp/vime` | data / ckpt / tb / Ray 临时目录 / 各类缓存的共同根；不设置 `TMPDIR` |
| `VIME_MODEL_ROOT` | `/tmp/models` | 模型库，通常与 workspace 不同盘 |
| `VIME_SLOT` | `0` | 同机第几个并发实例，决定整套端口 |
| **运行时** | | |
| `VIME_CANN_HOME` | `/usr/local/Ascend/ascend-toolkit` | 需含 `set_env.sh` |
| `VIME_NNAL_HOME` | `/usr/local/Ascend/nnal/atb` | 需含 `set_env.sh`；空值使用公共默认目录 |
| `VIME_TRAIN_ENV` | 空 | 训练侧与 vime 侧 python 环境；留空则用当前解释器 |
| `VIME_VLLM_ENV` | 同训练环境 | vLLM 侧 python 环境；设成不同环境即双环境 |
| `TRAIN_PYTHON` | 训练环境的 `bin/python`，或 `PATH` 中的 `python3` | 非空时显式覆盖训练 Python，不改变环境激活或 Ray 的选择 |
| `VIME_VLLM_EXECUTABLE` | 推理环境的 `bin/vllm`，或 `PATH` 中的 `vllm` | 非空时显式覆盖 vLLM 入口，不改变推理 Python 的选择 |
| `MOONCAKE_ENV` | 空 | 可选的 Mooncake 环境文件路径；由 launcher 透传到 Ray runtime env |
| `PYTHONHASHSEED` | `0` | 固定哈希种子，默认关闭 Python 内置 hash 随机化 |
| `VIME_NOFILE_LIMIT` | `65535` | `ulimit -n`；过低会让 raylet 因 EMFILE 中止 |
| `ASCEND_RT_VISIBLE_DEVICES` | `0,…,7` | 本机可用的卡；如何分给训练与 rollout 在 `run-qwen3-4B.sh` |
| **开关** | | |
| `MODE` | `sync` | `sync` \| `async` \| `fully-async` |
| `EVAL_ON` | 跟随 `MODE` | 设 `off` 可在测吞吐或冒烟时跳过 eval |
| **派生路径** | | 布局不同时可单独覆盖 |
| `VIME_DATA_ROOT` | `$VIME_WORKSPACE/data` | |
| `VIME_CKPT_ROOT` | `$VIME_WORKSPACE/ckpt` | |
| `VIME_TB_ROOT` | `$VIME_WORKSPACE/tb` | |
| `TMPDIR` | 沿用外部环境 | 启动器不设置；未设置时由相应程序选择系统临时目录 |
| `TRITON_CACHE_DIR` | `$VIME_WORKSPACE/.triton` | |
| `HF_HOME` | `$VIME_WORKSPACE/.cache/huggingface` | |
| `ASCEND_CACHE_PATH` | `$VIME_WORKSPACE/.ascend_cache` | |
| **派生端口** | | 需要对上既有配置时可单独覆盖 |
| `VIME_RAY_PORT` | `6379 + VIME_SLOT` | |
| `VIME_RAY_DASHBOARD_PORT` | `8265 + VIME_SLOT` | |
| `VIME_RAY_DASHBOARD_AGENT_PORT` | `52365 + VIME_SLOT` | ray 的默认值在同机多集群时必撞 |
| `RAY_MIN_WORKER_PORT` / `RAY_MAX_WORKER_PORT` | `30000 + 1000 * VIME_SLOT` 到 `30999 + 1000 * VIME_SLOT` | Ray head 和 worker 使用同一范围，派生范围无效时需手工指定 |
| `VIME_VLLM_ENGINE_PORT_BASE` | `15000 + 500 * VIME_SLOT` | 每组实验从该端口起为 vLLM engine 保留 500 个端口 |
| `HCCL_HOST_SOCKET_PORT_RANGE` | `60000+100·SLOT` 起 50 个 | |
| `HCCL_NPU_SOCKET_PORT_RANGE` | `61000+100·SLOT` 起 50 个 | |
| `VIME_RAY_TEMP_DIR` | `$VIME_WORKSPACE/ray-s$VIME_SLOT` | 刻意取短：AF_UNIX 路径上限 107 字节 |
| `MASTER_ADDR` | `127.0.0.1` | |
| **训练参数** | | |
| `OVERRIDE_ARGS` | 空 | 数组，追加在所有参数组之后，因而覆盖同名项 |

训练和推理使用独立的 Python 环境时，在本机配置文件中分别设置两个环境的路径。

```bash
export VIME_TRAIN_ENV=/path/to/train/env
export VIME_VLLM_ENV=/path/to/vllm/env
```

按机器覆盖某个训练参数：

```bash
OVERRIDE_ARGS=(--num-rollout 3000 --max-tokens-per-gpu 4096)
```

`--vllm-additional-config` 按整份 JSON 覆盖，不会按 key 合并；需要同时设置多个键时请写在同一份 JSON 中。launcher 会在合并 `OVERRIDE_ARGS`/`EXTRA_ARGS` 之后注入 `weight_nz_mode=0`，避免新增 JSON 覆盖该设置。

---

## 3. launcher 派生的内容

### 模式

`MODE` 决定训练入口、采样方式和评测配置。

| | `sync` | `async` | `fully-async` |
|---|---|---|---|
| 入口脚本 | `train.py` | `train_async.py` | `train.py` |
| 轮次权重推送 | 每轮 | 每轮，先收完已预取的下一批 | 每轮，暂停采样准入后推送 |
| TIS 参数 | — | 有 | 有 |
| `--rollout-function-path` | — | — | 全异步 rollout |
| `--partial-rollout` | — | — | 默认开启，`PARTIAL_ROLLOUT=0` 关闭 |
| `--flush-cache-interval` | — | — | 默认 0（keep 策略，权重推送只暂停准入、不刷 KV），`FLUSH_CACHE_INTERVAL` 覆盖 |
| rollout 数据传输 | `object-store` | `object-store` | 自动使用 `straw`（见下） |
| eval | 由 `EVAL_ON` 控制 | 由 `EVAL_ON` 控制 | 由 `EVAL_ON` 控制 |

`fully-async` 通过独立的 `--eval-function-path` 调用常规 vLLM rollout 进行评测。

### 全异步 worker 和健康检查

分布式采样 worker 各占一个 Ray CPU，通过 HTTP 请求 Router。vLLM 和 NPU 由独立的 serving actor 管理。采样 worker 数量最多等于并发能承载的 prompt 组数。多节点启动会探测 Ray CPU 可用性和 Router 连通性，从通过探测的节点中分配 worker。straw 模式还会验证共享存储。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--rollout-cleanup-timeout` | 60 秒 | 退出清理预算，覆盖收集线程停止和 worker 关闭 |
| `--rollout-health-check-first-wait` | 600 秒 | 给 DeepGEMM 和其他首次编译留出时间。等待结束时若引擎仍暂停，恢复后重新等待；首次等待在引擎启用状态下结束后，后续暂停和恢复不会重置这段等待 |
| `--rollout-health-check-interval` | 30 秒 | 运行期间的探测间隔 |
| `--rollout-health-check-timeout` | 30 秒 | 单次探测的超时 |

多节点探测、worker 启动和控制 RPC 各有 120 秒等待上限，等待采样结果的内部上限为 3600 秒。分布式 worker 超时后会退出采样并释放对应执行槽。使用 straw 时会从队列恢复尚未交付的已持久化结果。其余 worker 继续采样，全部不可用时当前训练尝试报错。引擎健康探测与采样 worker 的超时独立。vLLM 启动会单独等待 `/health_generate`，探测期间服务进程提前退出会报错。轮次结束仍会执行一次强制探测。

### 全异步的并发与预取

后台 rollout 池的在飞量由两个参数共同决定（`vime/rollout/fully_async_rollout.py`）：

```text
生成信号量       = --vllm-server-concurrency × 推理引擎数
在飞 prompt 组数 = 生成信号量 ÷ n_samples_per_prompt × --fully-async-group-prefetch-factor
```

| | `--vllm-server-concurrency` | `--fully-async-group-prefetch-factor` |
|---|---|---|
| 作用对象 | 信号量：同时运行的样本生成数 | 只放大在飞组池，不改变信号量 |
| 并发负载 | 增加：更多样本同时生成（Agent 任务即更多沙箱和在飞模型请求） | 不变：多出的组在 `rollout_admission_wait` 处等待槽位，尚未创建沙箱 |
| 解决的问题 | 吞吐上限，前提是 vLLM 与沙箱服务有余量 | 尾部空闲：组内慢样本拖尾时，释放的槽位立即被下一组样本接走 |
| 默认值 | 由任务脚本决定（AgenticRL 由 `VIME_RL_TRIAL_CONCURRENCY` 按引擎数折算） | 1 |

信号量包裹整条样本生成；对 Agent 任务就是一个完整会话（创建沙箱、安装 CLI、全部模型轮次、评测），因此 `--vllm-server-concurrency × 引擎数` 同时是 Agent 会话（沙箱）并发上限，AgenticRL 下应与 `VIME_RL_BOOT_CONCURRENCY` 保持一致。在飞组数为 1 时，下一组必须等当前组全部结束才会被 admit，拖尾期间槽位空转；要让全异步做到"训练不等最慢样本"，在飞组数至少为 2，再用 prefetch 因子抹平尾部。

### Rollout 数据传输

`sync`/`async` 经 Ray 对象存储传递 rollout 负载。`fully-async` 自动改用 `straw`：负载持久化在队列目录里、Ray 只传引用，在飞任务记录在 journal 中。launcher 为其追加 `--rollout-data-transport straw --rollout-data-dir <目录>`。用户显式传参仍可覆盖传输方式；但全异步若被改回 `object-store` 且开启了轨迹 dump（训练恢复的每步快照会等待所有在飞轨迹），launcher 直接报错。

队列目录默认 `${VIME_WORKSPACE}/rollout_data/<RUN_NAME>/<RUN_STAMP>`（与 tensorboard 根目录同级），每次尝试新建一个子目录，无需手动清理；显式设置 `ROLLOUT_DATA_DIR` 时直接使用该目录。要求多节点挂载为相同的绝对路径；一个目录同时只允许一个作业（`vime.lock`）。从 checkpoint 续跑时 vime 要求 `--rollout-data-dir` 与 checkpoint 记录的原目录一致，因此续跑需把 `ROLLOUT_DATA_DIR` 指向上次尝试的目录。

### 确定性

公共 launcher 为训练和推理启用确定性计算及 `--rl-batch-invariant`。Ray 工作进程使用 `HCCL_DETERMINISTIC=strict` 和 `LCCL_DETERMINISTIC=1`，确保训练与推理在传输权重时使用一致的通信设置。

### 目录

```
ckpt   $VIME_CKPT_ROOT/<run name>-<mode>
归档   $VIME_TB_ROOT/<run name>/<时间戳>
```

ckpt 路径跨次运行稳定，`--load` 才能续上；归档路径带时间戳，多次运行的 TensorBoard 事件不会互相覆盖。`--tb-experiment-name` 取 `<run name>-<时间戳>`。

每次运行在归档目录下写两个文件：

| 文件 | 内容 |
|---|---|
| `rerun.sh` | 可执行：`ray start` 与 `ray job submit`，参数与本次运行完全相同 |
| `train.log` | 训练输出 |

`rerun.sh` 存的是字面命令而非重新调用模型脚本，因此之后修改参数或 `local.sh` 都不会改变它重放的内容。

不过，`rerun.sh` 不保存完整机器环境；独立重放时仍需准备相同的 Python、CANN、ATB 和编译器环境。日常启动建议继续使用模型入口与 `--local`。

### ray worker 环境变量

在 `RT_ENV` 中声明一次，两处消费：export 进本进程，以及序列化进 `--runtime-env-json`。JSON 由 `json.dumps` 生成，如果用字符串拼接的方式，`LD_PRELOAD` 与 `PYTHONPATH` 可能含需转义的字符。

### 校验

提交前检查：

| 检查项 | 原因 |
|---|---|
| `--dump-dir` 与 `--replay-dir` 互斥 | 一个写一个读 |
| `MODE=fully-async` 时不得 `EVAL_ON=on` | 该 rollout 在 eval 模式 raise |
| `MAX_RESPONSE_LEN < SEQ_LEN` | 后者是 prompt 与 response 的总上界 |
| `VLLM_RANKS_PER_ENGINE` 整除 `ROLLOUT_GPUS` | vime 按整除计算引擎数，除不尽的卡会闲置 |
| `VIME_RAY_TEMP_DIR` 长度 | ray 的 AF_UNIX socket 路径上限 107 字节 |
| CANN、nnal、venv 路径存在 | 否则故障现场离真实原因很远 |
