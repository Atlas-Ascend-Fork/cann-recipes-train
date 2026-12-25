# AscendC 评测服务

服务驱动官方 cann-bench 构建四段式文本算子，进行单卡精度与性能评测。网页与程序接口支持提交、
轮询、结果、日志和取消。任务历史、逐例报告、实验对比及使用说明见 `/jobs` 和 `/help`。

## 启动

部署环境需要支持 pidfd 的 Linux、Python 3.10+、Git、SQLite 3.38+、CANN 9.2.0、
匹配的驱动库、编译器、PyTorch、torch_npu 及 cann-bench 运行依赖。服务和各阶段在同一
部署环境运行，启动前按实际安装路径加载 CANN 的 `set_env.sh`，并确认库路径能找到
`libascend_hal.so`。cann-bench 运行依赖按其固定检出根目录的 `requirements.txt` 准备
（镜像可预装匹配的 CANN、torch 与 torch_npu）；评测服务自身的依赖由下方
`python -m pip install ./npu_opgen/eval` 安装。

准备官方 `cann/cann-bench` 的干净独立 Git 检出，固定提交
`420ac33c07cf3fc3a6c280df797ba2a97acc9579`：

```bash
git clone https://gitcode.com/cann/cann-bench.git /opt/cann-bench
git -C /opt/cann-bench checkout --detach 420ac33c07cf3fc3a6c280df797ba2a97acc9579
```

检出保留 `.git` 和上游 LF 文件。服务校验 HEAD、工作树、未跟踪及忽略文件，因此
`EVALSVC_BENCH_REPO` 内不得生成构建或缓存产物。`cann_bench_utils` 的编译脚本属于同一
`cann/cann-bench` 仓库，相对路径为 `scripts/ensure_cann_bench_utils.sh`，它编译安装
同检出相对目录 `src/cann_bench_utils/`。请在独立副本中执行，保持评测检出干净：

```bash
utils_build="$(mktemp -d)/cann-bench"
git clone https://gitcode.com/cann/cann-bench.git "$utils_build"
git -C "$utils_build" checkout --detach 420ac33c07cf3fc3a6c280df797ba2a97acc9579
PROJECT_ROOT="$utils_build" bash -c 'source "$PROJECT_ROOT/scripts/ensure_cann_bench_utils.sh"; ensure_cann_bench_utils'
rm -rf "$(dirname "$utils_build")"
```

脚本使用当前 Python 环境，可用 `PYTHON` 指定解释器；已安装时只做导入检查。若工具包
安装在受信的独立 Python 包目录，设置 `EVALSVC_UTILS_DIR` 指向该目录。部署方保护检出
目录，确保服务可读且内容稳定。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python -m pip install ./npu_opgen/eval

export EVALSVC_BENCH_REPO=/opt/cann-bench
export EVALSVC_DATA_DIR=/data/evalsvc
export EVALSVC_DEVICE_POOL=0,1

evalsvc --host 127.0.0.1 --port 8000
```

### 验收预检

服务启动后，用已有的合规四段式 `.txt` 文件（例如 `/path/to/operator.txt`）调用预检：

```bash
curl -sS -F 'files=@/path/to/operator.txt' http://127.0.0.1:8000/api/v1/precheck
```

合规输入返回 HTTP 200，字段为
`{"results":[{"ok":true,"op":"<注册算子名>","verdict":null,"violations":[]}],"submittable":1,"total":1}`。
格式或引用错误、不支持的算子或静态反作弊命中时返回 `ok:false`、`submittable:0`、`total:1`，
`verdict` 为 `parse_fail`、`unsupported_task` 或 `anti_hack_fail`，原因见 `summary` 或 `violations`。

卡池使用部署环境中的设备编号。评测进程设置 `ASCEND_RT_VISIBLE_DEVICES` 选择一个设备，
官方命令用该进程内的逻辑号 0。构建、安装和导入检查不分配卡。
单卡性能沿用官方跨用例批采集，每例预热 5 次、测量 20 次，由官方报告归属逐例耗时。
批采集采用官方兼容输入管理。提交写回输入时，轮间状态与计时可能和逐次恢复输入的路径不同。
按原规则执行精度和反作弊检查，必要时由官方评测器逐例回退。

`EVALSVC_SOC_VERSION` 可选，取值为 `ascend910b`、`ascend910_93`、`ascend950`：
未设置或留空时按部署环境与卡池可见设备自动识别一次并缓存，显式设置则跳过设备探测。
可选 `EVALSVC_COMPILE_WORKERS`（2）、`EVALSVC_COMPILE_TIMEOUT`（900 秒）和
`EVALSVC_EVALUATE_TIMEOUT`（3600 秒）。官方 `--timeout-per-operator` 预留最多 30 秒
给外层收尾。客户端 `cann_evaluator.execution_timeout` 默认 4800 秒（可显式覆盖为更高值），
`queue_timeout` 单独配置。服务默认同时提供网页与 API 提交：首页 `/` 和 `/upload` 为网页提交，
`POST /api/v1/submit` 为程序接口，共用提交、校验与调度逻辑。

## 执行信任与数据

仅接收部署方信任的提交。子进程使用服务账号，任务目录与设备可见性变量用于运行组织。
部署方负责用户、文件、设备、网络及算力隔离，并使用独立的 0700 数据目录和受信基准输入。
编译、安装、导入和评测在独立子进程执行，安装前缀和临时目录按任务划分。

取消和超时按进程归属回收，包括已脱离原进程组的后代。回收未确认时停止向对应卡或构建槽
派发。重启先确认遗留进程回收，保留已完成结果并将未完成任务标记为中断。
`DELETE /api/v1/jobs/{job_id}` 取消任务并保留历史。磁盘清理由部署方在服务停止后处理。
升级时保留旧数据目录供离线审计，并使用新的 `EVALSVC_DATA_DIR`。
启动拒绝无版本标记或不兼容的数据库。

v1.1 结果保留训练客户端所需的字段和 0–120 分值。精简后的预检与结果字段见
`/api/v1/help`。旧批量、归档、清理及实验聚合接口已移除。

评测沿用固定 420ac33 的信任前提。测量进程会加载提交的原生扩展，部署方负责隔离。
控制端先确认作业子进程及其后代退出，再检查报告的任务、阶段、题集和算子，使用唯一
`<job_id>.json` 计分。官方命令非零退出时，仍保留匹配的失败报告及首错。
旧版顶层辅助文件 `kernel-details-schedule.json` 会触发报告冲突。
运行时反作弊和 ACLNN 检查参与判定。路径与格式校验仅用于核对本次作业，
原始报告、CANN plog 和 profiler 的内容受同进程信任边界约束，无独立认证。
