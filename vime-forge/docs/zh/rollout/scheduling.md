# 采样模式、并发与数据传输

在运行的 `local.sh` 中用 `MODE` 选择调度方式。训练模型和设备的配置入口见 [TorchTitan 启动器](../advanced/torchtitan-launcher.md)。

## 模式

`MODE` 决定训练入口、采样方式和评测配置。

| | `sync` | `async` | `fully-async` |
|---|---|---|---|
| 入口脚本 | `train.py` | `train_async.py` | `train.py` |
| 轮次权重推送 | 每轮 | 每轮，先收完已预取的下一批 | 每轮，暂停采样准入后推送 |
| TIS 参数 | — | 有 | 有 |
| `--rollout-function-path` | — | — | 全异步 rollout |
| `--partial-rollout` | — | — | 默认开启，`PARTIAL_ROLLOUT=0` 关闭 |
| `--flush-cache-interval` | — | — | 默认 0（keep 策略，保留在途请求的 KV），可用 `FLUSH_CACHE_INTERVAL` 调整清理周期 |
| rollout 数据传输 | `object-store` | `object-store` | 自动使用 `straw`（见下） |
| eval | 由 `EVAL_ON` 控制 | 由 `EVAL_ON` 控制 | 由 `EVAL_ON` 控制 |

`fully-async` 通过独立的 `--eval-function-path` 调用常规 vLLM rollout 进行评测。Agent 适配器收到中止终态时，`--partial-rollout` 允许在同一次沙箱会话内沿用已生成的 token 继续当前模型轮次。会话因取消或请求异常退出时，仍按对应的异常路径处理。

## 全异步 worker 和健康检查

分布式采样 worker 各占一个 Ray CPU，通过 HTTP 请求 Router。vLLM 和 NPU 由独立的 serving actor 管理。采样 worker 数量最多等于并发能承载的 prompt 组数。多节点启动会探测 Ray CPU 可用性和 Router 连通性，从通过探测的节点中分配 worker。straw 模式还会验证共享存储。

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--rollout-cleanup-timeout` | 60 秒 | 退出清理预算，覆盖收集线程停止和 worker 关闭 |
| `--rollout-health-check-first-wait` | 600 秒 | 给 DeepGEMM 和其他首次编译留出时间。等待结束时若引擎仍暂停，恢复后重新等待；首次等待在引擎启用状态下结束后，后续暂停和恢复不会重置这段等待 |
| `--rollout-health-check-interval` | 30 秒 | 运行期间的探测间隔 |
| `--rollout-health-check-timeout` | 30 秒 | 单次探测的超时 |

多节点探测、worker 启动和控制 RPC 各有 120 秒等待上限，等待采样结果的内部上限为 3600 秒。分布式 worker 超时后会退出采样并释放对应执行槽。使用 straw 时会从队列恢复尚未交付的已持久化结果。其余 worker 继续采样，全部不可用时当前训练尝试报错。引擎健康探测与采样 worker 的超时独立。vLLM 启动会单独等待 `/health_generate`，探测期间服务进程提前退出会报错。轮次结束仍会执行一次强制探测。

## 全异步的并发与预取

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

信号量覆盖完整的 Agent 会话，包括创建沙箱、安装 CLI、模型轮次和评分。沙箱启动、环境准备和主机容量还有各自的限制，见[沙箱容量与排队](../advanced/agentic_rl/sandboxes.md#4-理解容量并发和排队)。同一题组有慢样本时，预取后续题组可以利用已经空出的会话槽。

## Rollout 数据传输

`sync`/`async` 经 Ray 对象存储传递 rollout 负载。`fully-async` 自动改用 `straw`：负载持久化在队列目录里、Ray 只传引用，在飞任务记录在 journal 中。launcher 为其追加 `--rollout-data-transport straw --rollout-data-dir <目录>`。用户显式传参仍可覆盖传输方式；但全异步若被改回 `object-store` 且开启了轨迹 dump（训练恢复的每步快照会等待所有在飞轨迹），启动器会拒绝该组合。使用 `straw` 保存轨迹，或设置 `VIME_RL_DUMP_MODE=off` 关闭入口默认的轨迹 dump。

队列目录默认 `${VIME_WORKSPACE}/rollout_data/<RUN_NAME>/<RUN_STAMP>`（与 tensorboard 根目录同级），每次尝试新建一个子目录，无需手动清理；显式设置 `ROLLOUT_DATA_DIR` 时直接使用该目录。要求多节点挂载为相同的绝对路径；一个目录同时只允许一个作业（`vime.lock`）。从 checkpoint 续跑时 vime 要求 `--rollout-data-dir` 与 checkpoint 记录的原目录一致，因此续跑需把 `ROLLOUT_DATA_DIR` 指向上次尝试的目录。
