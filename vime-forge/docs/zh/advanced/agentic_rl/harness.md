# Agent 安装与制品分发

SWE-Gym 和 Terminal／TMax 默认使用 Codex。通过 `--agent claude_code` 或在 `.local.sh` 中设置 `VIME_RL_AGENT=claude_code` 切换到 Claude Code，命令行参数优先。两种 Agent 均可在 AgentENV 和 Harbor 沙箱中运行。Harness 默认使用模型标签 `vime-actor`，实际模型权重由训练入口的 `MODEL_PATH` 指定。

## 选择安装方式

**推荐原生包安装。** Codex 和 Claude Code 都支持原生包安装和 npm 安装本地 CLI 包。Claude Code 检查预装版本并在匹配时复用。Codex 已指定或可推导预期版本时，也会检查并复用匹配的预装 CLI。需要安装时，优先使用已配置的原生包；未配置原生包时走 npm 路径。

| 方式 | 所需制品 | 沙箱内的操作 |
| --- | --- | --- |
| [共享卷（仅 AgentENV）](#使用预装-harness-的卷) | 一个预先制作的只读卷 | 挂载卷并创建 CLI 链接，不传输安装包 |
| 原生包（推荐） | 一个与沙箱 CPU 架构匹配的官方平台包 | 解压并创建 CLI 链接，无需 Node.js |
| npm 安装 | 匹配沙箱 CPU 架构的 Node.js 包和本地 CLI `.tgz` | 从本地 `.tgz` 安装 CLI，按需从沙箱配置的 npm registry 获取依赖 |

| Agent | 原生包变量 | npm 安装的 CLI 包变量 | 版本 |
| --- | --- | --- | --- |
| Codex | `VIME_AGENT_CODEX_NATIVE_TARBALL` | `VIME_AGENT_CODEX_TARBALL` | 本页示例使用 `0.162.1`。通过 `VIME_AGENT_CODEX_VERSION` 明确预装和安装后要校验的版本。未设置时，Harness 尝试从 `VIME_AGENT_CODEX_TARBALL` 的 `-<版本>.tgz` 后缀推导；无法推导时只检查安装后的 CLI 能否运行 |
| Claude Code | `VIME_AGENT_CC_NATIVE_TARBALL` | `VIME_AGENT_CC_TARBALL` | 固定为 `2.1.296`。预装检查和安装后校验均要求 `/usr/local/bin/claude --version` 返回 `2.1.296 (Claude Code)` |

## 准备制品并配置

从包仓库下载与**沙箱** CPU 架构匹配的制品。下面分别以 ARM64 Codex 和 x64 Claude Code 为例，按任务下载所需的包。两种原生包虽然由 npm registry 分发，Harness 会直接解压其中的二进制及随包资源。

```bash
mkdir -p /path/to/agent-artifacts
cd /path/to/agent-artifacts
curl -fL --retry 3 -O \
  https://registry.npmmirror.com/@openai/codex/-/codex-0.162.1-linux-arm64.tgz
curl -fL --retry 3 \
  https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-2.1.296.tgz \
  -o claude-code-2.1.296-linux-x64.tgz
```

将校验后的包放在 NPU 服务器上，确保每个采样 worker 都能读取。按所选 Agent，在外部 `.local.sh` 中使用下列一组配置：

```bash
# Codex 原生包
export VIME_RL_AGENT=codex
export VIME_AGENT_CODEX_VERSION=0.162.1
export VIME_AGENT_CODEX_NATIVE_TARBALL=/path/on/npu/agent-artifacts/codex-0.162.1-linux-arm64.tgz
```

```bash
# Claude Code 原生包
export VIME_RL_AGENT=claude_code
export VIME_AGENT_CC_NATIVE_TARBALL=/path/on/npu/agent-artifacts/claude-code-2.1.296-linux-x64.tgz
```

使用 npm 安装时，去掉所选 Agent 的原生包配置，设置 `VIME_AGENT_NODE_TARBALL` 和表中对应的 CLI 包变量。与上游 Vime 一样，CLI 从本地 `.tgz` 安装，npm 默认允许从 registry 获取缺失的依赖。Node.js 可使用 [v22.20.0 官方归档](https://nodejs.org/dist/v22.20.0/)中的对应架构包，按 [SHASUMS256.txt](https://nodejs.org/dist/v22.20.0/SHASUMS256.txt) 校验并保留原始 `.tar.xz`。预装正确版本的镜像可以省略安装包路径。完整参数见[安装包与准备过程](configuration.md#52-安装包与准备过程)。

## 使用预装 harness 的卷

AgentENV 支持为沙箱挂载 volume，可把 Codex（或 Claude Code）预先放进只读卷，运行时沙箱直接使用，不再逐个传输安装包；仅支持 AgentENV 后端（其他后端下设置该变量会在启动时告警并被忽略）。任务镜像需能以 root 执行命令、未预装 `codex` 或 `claude`、挂载路径未被占用，并能创建普通用户、提供 `python3`。制作卷用[准备制品并配置](#准备制品并配置)一节中的平台包，在能访问 AgentENV 的机器执行（先按[沙箱部署与配置](sandboxes.md#21-agentenv)完成 `aenv auth`）：

```bash
export VIME_AGENT_CODEX_NATIVE_TARBALL=/path/on/cpu/agent-artifacts/codex-0.162.1-linux-x64.tgz
export TASKS=/path/to/bundle/environment/agentenv_templates.jsonl
./scripts/agentenv/harness_volume.sh all
```

训练侧在 `.local.sh` 设 `VIME_AGENT_HARNESS_VOLUME=/opt/harness=codex-base`（`挂载路径=卷名`）和 `VIME_AGENT_CODEX_VERSION=0.162.1`，与原生包二选一，未设版本时接受卷内任意可用版本；卷内 CLI 缺失或与设定版本不符时直接报错，不回退到安装包安装；如需 Claude Code，再设 `VIME_AGENT_CC_NATIVE_TARBALL`。

## 分发到沙箱

默认通过 AgentENV 文件接口或 Harbor 的 SSH worker 上传制品。高并发启动时，可以通过 `VIME_AGENT_ARTIFACT_BASE_URL` 让沙箱先从 HTTP 制品服务下载。Codex 原生包和两种 Agent 的 npm 路径支持 HTTP 下载，沙箱内的下载命令明确返回失败时回退到上传。Claude Code 原生包直接通过文件接口上传。

将包放在 HTTP 服务目录，保持文件名与 NPU 侧配置路径的文件名一致。沙箱使用 `<BASE_URL>/<文件名>` 下载。以下以 Harbor 沙箱能访问的 Docker 网桥地址为例：

```bash
# CPU 沙箱服务器。绑定地址按实际网络填写。
python3 -m http.server 18123 --bind 172.17.0.1 --directory /path/on/cpu/agent-artifacts
```

```bash
# NPU 服务器的外部 .local.sh。
export VIME_AGENT_ARTIFACT_BASE_URL=http://172.17.0.1:18123
```

从实际任务沙箱确认地址可达。多台 CPU 主机可分别提供相同地址的本地入口，也可共用一个可达地址。AgentENV 应使用其沙箱网络可达的地址。HTTP 下载需要 curl、wget 或 Python 3，解压 Node.js 的 `.tar.xz` 还需要 xz 或带 `lzma` 的 Python 3。
