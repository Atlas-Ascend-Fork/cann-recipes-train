# CANN-Bench 评测与评分

[单轮 RL](../cann_bench_single_turn/README.md) 用本客户端把四文件答案提交给 CANN-Bench，再按评测报告计算奖励。
[多轮 RL](../../agentic_rl/cann_bench_gym/README.md) 由 Pipeline 提交评测，Vime 复用这里的评分器。
客户端和评分器可以独立使用，给已有报告换一套评分参数无需重新上板。

## 在训练样例中使用

单轮启动前，将 `CANN_EVAL_URL` 设为服务根地址。服务需支持 `/api/v1` 接口及 `1.x` 结果格式。
[任务配置](../cann_bench_single_turn/config.yaml) 中，`cann_evaluator` 管理请求和重试，`cann_scoring` 管理评分。

服务从插件注册信息识别算子，客户端用 `job_id` 和题集中的算子名核对回执。
实验名 `alias` 只用于区分不同运行。算子名须精确匹配，包括 `exp_` 等前缀。

## 阅读评测结果

| 字段 | 如何理解 |
| --- | --- |
| `job_id` | 服务受理的任务标识，便于查找报告和日志 |
| `verdict` | 评测结论，例如 `passed`、`compile_fail`、`accuracy_fail` |
| `compiled` | 是否编译成功；`None` 表示没有得到该信息 |
| `case_pass / case_total` | 精度通过的 case 数与总数 |
| `score` | 服务原始分数（0–120），不等于训练 reward；`None` 表示未获得分数 |
| `speedup`、`case_details` | 汇总加速比及逐 case 结果；缺测不能当作加速比 0 |
| `infrastructure_failure`、`retryable` | 是否存在基础设施故障或需由调用方处理的重试状态 |
| `timing` | 排队、执行和查询等阶段的耗时记录 |

先检查 `infrastructure_failure` 和 `retryable`。任一标记为真时，评分器不计算模型奖励。
精度与性能分别记录，逐例的测量数据见 `case_details`。

单轮样例将评测结果保存在输出目录的 `rollout_jsonl/` 中，对应记录的 `metadata.evaluation` 包含标准结果、逐 case 数据及额外诊断信息。

`EvaluationResult.envelope` 保留原始响应；`to_dict()` 将标准字段保存一份，其余原始信息放在 `diagnostics`，避免重复保存逐 case 数据。评分只读取稳定字段，不从 `raw` 猜测缺失值。

## 独立评分

[内置评分器 ScoreResult](scoring.py) 将一份可评分的评测报告转换为奖励及其分项：

```text
算子分数 = 服务分数 / 100 + 全精度奖励 + 性能分
```

服务分数来自 `score`。全精度奖励只要求编译成功且全部用例通过，不依赖性能测量。
若成功用例中已有服务端 HAP 性能分，评分器不再叠加性能分。
单轮的格式和思考结束奖惩、多轮的提交选择和区间优势分别由各自的训练任务处理。

### 评分参数

两套启动脚本都从各自的 YAML 读取 `cann_scoring`。下表列的是
[单轮配置](../cann_bench_single_turn/config.yaml)和[多轮配置](../../agentic_rl/cann_bench_gym/config.yaml)的默认值。

| 参数 | 单轮 | 多轮 | 作用 |
| --- | --- | --- | --- |
| `full_accuracy_bonus` | `0.2` | `0.2` | 精度全对的额外奖励，设为 `0` 关闭 |
| `performance_accuracy` | `any_pass` | `full` | `any_pass` 至少通过一个用例，`full` 要求全部通过 |
| `speedup_reward` | `piecewise_speedup` | `piecewise_speedup` | 把加速比映射为性能分的函数 |
| `speedup_cap` | `4.0` | `4.0` | 计算前截断加速比，取值须大于 1 |

性能分要求编译成功、`verdict` 为 `passed` 或 `accuracy_fail`，且满足精度门槛。
优先使用每个成功用例的加速比；缺少该字段时用基线耗时除以候选耗时。
对测量有效且精度通过的用例逐一计分，求和后除以**全部用例数**。
只有在没有可用的逐例测量时，才用整题加速比换算分数，再乘以用例通过比例。

### 性能曲线

设 `s` 为按 `speedup_cap` 截断后的正加速比，`c` 为上限。

| `speedup_reward` | 单个用例的性能分 |
| --- | --- |
| `piecewise_speedup` | 低于 0.001× 为 0；在 (0.001, 0)、(0.01, 0.05)、(0.1, 0.10)、(1, 0.30) 之间线性插值。1× 以上为 `0.30 + (log₂(s) / log₂(c))²` |
| `box_cox` | `0.05 × (√s − 1) / (√2 − 1)`，慢于基线时为负 |
| `bounded_ratio` | `0.5 × s / (1 + s)` |
| `kernelvault` | `min(0.375 × max(log₂(s), 0)², 1.5)`，见 [AMDKernelVault 附录 E.2](https://arxiv.org/html/2609.12471v1#A5.SS2) |

默认分段曲线在 1×、2×、4× 时分别得到 0.30、0.55、1.30。修改上限会改变 1× 以上的曲线斜率，
达到新上限时仍得 1.30。

### 自定义评分器

通过 `cann_scoring.function_path` 指定所有 worker 均可导入的评分器类，默认是
`npu_opgen.rl.cann_bench_evaluator.scoring.ScoreResult`。类需提供同步方法 `score(EvaluationResult) -> Score`。
`Score.reward` 和 `Score.components` 中各分项都须为有限数值，且分项之和等于总分。

单轮将 `cann_scoring` 中除 `function_path` 以外的配置传给评分器构造函数。
多轮改用自定义类时，只保留 `function_path`，用类本身的默认参数初始化。

## 协议边界

- 算子名与题集不一致时，客户端记 `parse_fail`、服务分 0，并在诊断信息中保留 `reported_op` 和 `reported_result`。`unsupported_task` 也按模型失败处理。
- `job_id` 不匹配、评分字段无效、结果协议无法解析，以及环境故障或未知状态，均按基础设施故障处理。地址或认证配置错误会直接报错。
- 加速比接受数值字符串。非有限值、非正值或无法转换的值不参与性能计分，原值保存在 `speedup_raw`；缺测允许为 `null`。
- 编译失败时下载 `/download/{id}/logs/compile.log`，编译后失败时下载 `/download/{id}/logs/evaluate.log`。
  失败阶段不明确时尝试获取两份日志。完整文本分别记入 `compile_log` 和 `evaluate_log`；日志获取失败记入 `log_fetch_errors`，不改变评测结论。

## 调整等待时间与重试

以下为[单轮客户端配置](../cann_bench_single_turn/config.yaml)中 `cann_evaluator` 的默认值。时间单位为秒，阶段耗时按轮询时观察到的状态估算。
多轮评测由 Pipeline 的评测器配置控制。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `poll_interval` | 5 | 状态轮询间隔 |
| `queue_timeout` | 1800 | 编译排队及等待设备的预算 |
| `execution_timeout` | 4800 | 编译、运行及终态结果获取的预算 |
| `request_timeout` | 30 | 单次 HTTP 请求超时 |
| `request_retries` | 2 | 请求失败后的重试次数，最多请求 3 次 |
| `delete_retries` | 5 | 取消请求的重试次数，最多请求 6 次 |
| `queue_retries` | 1 | 排队超时且确认取消成功后，允许重提交同一答案的次数 |

- **提交**：POST 遇到网络错误、HTTP 408、429 或 5xx 时重试，每次重建完整上传内容。响应丢失时服务可能已经接单，重发可能创建多个任务。
  客户端只使用成功取得 `job_id` 的那次结果；尝试耗尽记为 `submit_failed`，没有 ID 的任务无法定向取消。
- **查询**：取得 `job_id` 后，GET 遇到上述临时错误时继续查询原任务。确认终态后只重试获取结果。
  重试时间计入当前阶段预算，`timing.query_failure_count` 记录外层查询失败次数。
  若预算耗尽仍无法取得状态或结果，客户端记录 `poll_failed` 或 `result_failed`，并尝试取消已知任务。
- **取消**：排队超时先发 DELETE，只有确认任务取消后才按 `queue_retries` 重交同一答案。
  DELETE 返回 404 时再查状态以确认任务不存在。取消结果写入 `cleanup`，既有结论保留。编译或运行超时不自动重提。

提交或查询失败的样本如何参与训练，见[单轮任务的奖励与失败样本](../cann_bench_single_turn/README.md#reward-与失败样本)。
