# 沙箱部署与配置

SWE-Gym 与 Terminal／TMax 每次训练选择一种沙箱后端。NPU 服务器运行采样进程并读取配置，CPU 沙箱服务器运行任务环境。训练环境变量见[配置说明](configuration.md)，沙箱内 Agent CLI 的安装和制品分发见 [Agent Harness](harness.md)。

| | AgentENV | Harbor |
| --- | --- | --- |
| 运行方式 | AgentENV 服务将 OCI 镜像转换为 KVM 沙箱模板 | Harbor worker 通过本机 Docker 启动任务容器 |
| 控制连接 | NPU 侧 E2B SDK 访问服务 API，使用 API 密钥 | NPU 侧通过 SSH 启动 CPU 主机上的 worker |
| 任务环境来源 | bundle 中的 `template_id` | bundle 中带 digest 的 `source_image` |
| 部署步骤 | [AgentENV](sandboxes.md#21-agentenv) | [Harbor](sandboxes.md#22-harbor) |

## 1. 选择后端并保存配置

在 **NPU 服务器**上、仓库外的 `.local.sh` 中填写：

```bash
# 配置位置：NPU 服务器上的外部 .local.sh。
export VIME_AGENT_SANDBOX_BACKEND=harbor
export VIME_AGENT_SANDBOX_CONFIG="$HOME/.config/vime/sandboxes.json"
```

`VIME_AGENT_SANDBOX_BACKEND` 接受 `harbor` 或 `agentenv`，默认值为 `agentenv`。`VIME_AGENT_SANDBOX_CONFIG` 指向 NPU 服务器读取的 JSON 文件。

JSON 分为 `common`、`agentenv` 和 `harbor` 三个区域。可以同时保存两种后端，也可以只保留所选后端。启动器只解析公共区域和所选后端，选择 Harbor 时不会加载 AgentENV SDK 或读取其密钥。显式指定的 JSON 不可读、格式错误或缺少所选后端时会报错。

配置在启动时解析并传给工作进程；运行中编辑 JSON 不会改变已启动任务的配置。字段对应的沙箱环境变量若已显式设置，其值优先于 JSON；日常使用建议集中在 JSON 中填写，避免重复配置。`.local.sh` 的加载方式与覆盖顺序见[配置职责](configuration.md#1-配置放在哪里)。

下面是保存在 **NPU 服务器 `sandboxes.json`** 中的配置示例，描述两台 Harbor CPU 沙箱服务器，同时保留 AgentENV 配置供切换使用：

```json
{
  "common": {
    "lifetime_sec": 9000,
    "boot_concurrency": 8,
    "boot_retries": 3
  },
  "agentenv": {
    "api_url": "http://agentenv.example:18000",
    "sandbox_url": "http://agentenv.example:18000",
    "api_key_file": "/path/on/npu/agentenv-api-key",
    "sdk_path": "",
    "selector_mode": "template",
    "size": "md",
    "rpc_retries": 6
  },
  "harbor": {
    "environment": "remote_docker",
    "hosts": [
      {
        "ssh": "sandbox@cpu-a.example",
        "ssh_args": ["-p", "22", "-i", "/path/on/npu/sandbox-key", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes"],
        "python": "/opt/vime-harbor/venv/bin/python",
        "worker": "/opt/vime-harbor/harbor_worker.py",
        "root": "/mnt/harbor-data/vime",
        "slots": 16,
        "docker_compose": []
      },
      {
        "ssh": "sandbox@cpu-b.example",
        "ssh_args": ["-p", "22", "-i", "/path/on/npu/sandbox-key", "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes"],
        "python": "/opt/vime-harbor/venv/bin/python",
        "worker": "/opt/vime-harbor/harbor_worker.py",
        "root": "/mnt/harbor-data/vime",
        "slots": 16,
        "docker_compose": []
      }
    ],
    "cpus": 16,
    "memory_mb": 65536,
    "registry": "",
    "startup_timeout": 600,
    "acquire_timeout": 600,
    "marker_cancel_grace": 30,
    "prepare_concurrency": 4,
    "prepare_acquire_timeout": 1800,
    "prepare_queue_limit": 32
  }
}
```

本例每台主机设置 16 个沙箱名额、4 个准备名额。仓库中的 [sandboxes.json.example](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/common/sandboxes.json.example) 使用每台 64 个沙箱名额、8 个准备名额；两者都是部署示例，并非程序默认值或固定的资源要求。SSH 端口由实际服务决定，使用其他端口时修改 `ssh_args` 中 `-p` 后的值。

## 2. 部署前提与自动执行范围

### 2.1 AgentENV

采样进程在 NPU 服务器通过 E2B 兼容 SDK 连接 AgentENV。任务入口从 bundle 读取模板 ID，`selector_mode` 使用 `template`。JSON 只保存密钥文件的路径，启动器读取文件并交给 Ray 主进程继承，配置查看和快照不会输出密钥。

下面的部署示例固定使用 AgentENV 提交 `2d766447261a7252447fe8bccef2e87d48ece5a6` 和 E2B SDK `2.46.4`。已有可用服务时可直接做[连接验证](sandboxes.md#212-验证本机沙箱与远程-sdk)。服务安装及本机沙箱检查在 CPU 主机执行，控制隧道和 SDK 检查在 NPU 主机执行。

#### 2.1.1 检查主机并部署服务

以下命令在**CPU 沙箱服务器**执行，主机应具备可用的 KVM、TUN、ublk 和 cgroup v2，本文以 Linux 6.8+ 为部署基线。OCI 容器镜像由 AgentENV 转换为轻量虚拟机环境，无需额外安装 Docker 守护进程。详细的宿主机要求见 [AgentENV 要求和解读](https://github.com/kvcache-ai/AgentENV/issues/117)。

先检查主机并验证 KVM 确实可以创建虚拟机：

```bash
# 执行位置：CPU 沙箱服务器宿主环境。
uname -m
uname -r
free -h
df -hT
stat -fc %T /sys/fs/cgroup

sudo modprobe kvm
sudo modprobe tun
sudo modprobe ublk_drv
ls -l /dev/kvm /dev/net/tun /dev/ublk-control

sudo python3 - <<'PY'
import fcntl
import os

fd = os.open('/dev/kvm', os.O_RDWR)
try:
    assert fcntl.ioctl(fd, 0xAE00, 0) == 12
    vm = fcntl.ioctl(fd, 0xAE01, 0)
    os.close(vm)
    print('KVM API and VM creation: OK')
finally:
    os.close(fd)
PY
```

若云实例未开放 KVM，需要更换实例规格或启用平台支持的嵌套虚拟化。磁盘需同时容纳镜像、模板和沙箱写层；本文为每个任务实例配置 16 vCPU、64 GiB 内存（65536 MiB），准备并发需按主机余量设置。

安装系统依赖，获取已验证的 AgentENV 源码版本：

```bash
# 执行位置：CPU 沙箱服务器宿主环境。
sudo apt-get update
sudo apt-get install -y \
  build-essential clang libclang-dev libprotobuf-dev protobuf-compiler \
  pkg-config libssl-dev cmake ca-certificates curl git e2fsprogs \
  iproute2 iptables jq sudo umoci zstd python3 python3-venv

git clone https://github.com/kvcache-ai/AgentENV.git
cd AgentENV
git checkout --detach 2d766447261a7252447fe8bccef2e87d48ece5a6
```

先按该版本的工具链要求安装 Rust/Cargo，再构建。记录 `rustc --version` 和 `cargo --version`，保留源码中的 lockfile：

```bash
# 执行位置：CPU 沙箱服务器宿主环境。
cargo build --release --locked \
  -p agentenv --bin server \
  -p uvm-ublk-daemon --bin uvm-ublk-daemon
cargo build --release --locked -p aenv
```

创建服务账号并安装文件。已有部署应先核对现有账号和配置，不要覆盖：

```bash
# 执行位置：CPU 沙箱服务器宿主环境。
sudo groupadd --system aenv
sudo useradd --system --gid aenv --home-dir /var/lib/aenv \
  --shell /usr/sbin/nologin aenv
sudo usermod -aG kvm aenv

sudo install -d -o aenv -g aenv -m 0750 \
  /var/lib/aenv /var/lib/aenv/config /var/lib/aenv/ublk
sudo install -m 0755 target/release/server /usr/local/bin/server
sudo install -m 0755 target/release/aenv /usr/local/bin/aenv
sudo install -m 0755 target/release/uvm-ublk-daemon /var/lib/aenv/ublk/uvm-ublk-daemon
sudo install -o root -g aenv -m 0640 config/default.toml /var/lib/aenv/config/config.toml

sudo env AENV_CONFIG_PATH=/var/lib/aenv/config/config.toml \
  AENV_HOME_PATH=/var/lib/aenv AENV_VIRTUALIZATION_MODE=kvm \
  /usr/local/bin/server --setup-only

sudo env AENV_CONFIG_PATH=/var/lib/aenv/config/config.toml \
  AENV_HOME_PATH=/var/lib/aenv AENV_VIRTUALIZATION_MODE=kvm \
  /usr/local/bin/server --setup-host --runtime-user aenv --runtime-group aenv

sudo chown -R aenv:aenv /var/lib/aenv
sudo chown root:aenv /var/lib/aenv/config /var/lib/aenv/config/config.toml
sudo chmod 0750 /var/lib/aenv/config
sudo chmod 0640 /var/lib/aenv/config/config.toml
```

`--setup-only` 准备 Firecracker、guest kernel、镜像工具等运行环境；`--setup-host` 配置宿主机设备权限与网络。离线部署需按该 commit 的依赖清单准备并校验制品，再执行完整性检查。

在 **CPU 沙箱服务器**创建 `/etc/default/aenv`：

```ini
API_ADDR="127.0.0.1:8000"
AENV_CONFIG_PATH="/var/lib/aenv/config/config.toml"
AENV_HOME_PATH="/var/lib/aenv"
AENV_RUNTIME_PATH="/run/aenv"
AENV_VIRTUALIZATION_MODE="kvm"
```

在 **CPU 沙箱服务器**创建 `/etc/systemd/system/aenv.service`：

```ini
[Unit]
Description=AgentENV Server
After=network.target

[Service]
User=aenv
Group=aenv
SupplementaryGroups=kvm
EnvironmentFile=/etc/default/aenv
ExecStart=/usr/local/bin/server
RuntimeDirectory=aenv
RuntimeDirectoryMode=0750
AmbientCapabilities=CAP_NET_ADMIN CAP_SYS_ADMIN
CapabilityBoundingSet=CAP_NET_ADMIN CAP_SYS_ADMIN
NoNewPrivileges=true
UMask=0027
LimitNOFILE=1048576
LimitMEMLOCK=infinity
Restart=on-failure
RestartSec=5
KillMode=process
TimeoutStopSec=30

[Install]
WantedBy=multi-user.target
```

启动并检查服务：

```bash
# 执行位置：CPU 沙箱服务器宿主环境。
sudo systemctl daemon-reload
sudo systemctl enable --now aenv
sudo systemctl status aenv --no-pager
sudo journalctl -u aenv -n 100 --no-pager
curl -i --max-time 10 http://127.0.0.1:8000/health
```

预期健康检查返回 HTTP 204。首次启动生成的 API 密钥位于 CPU 沙箱服务器的 `/var/lib/aenv/secrets/api-key`。仍在该服务器运行 `aenv auth`，填写其本机服务地址和实际 API 密钥；随后验证 `aenv template list`、`aenv ls` 可以正常返回。API 密钥不应提交到仓库或写入数据集。

#### 2.1.2 验证本机沙箱与远程 SDK

在**CPU 沙箱服务器**创建最小模板，等待状态为 `ready`：

```bash
# 执行位置：CPU 沙箱服务器宿主环境。
aenv pull docker.1ms.run/library/ubuntu:22.04 \
  --name ubuntu-smoke --cpu 16 --memory 65536
aenv template list
aenv start ubuntu-smoke --detach

# 使用上一步返回的 sandbox ID；不要填 template ID。
SB_ID='<sandbox ID>'
aenv exec "$SB_ID" sh -lc \
  'uname -m; printf "smoke-ok\n" > /tmp/smoke.txt; cat /tmp/smoke.txt'
aenv delete "$SB_ID"
aenv ls
```

模板保留供后续复用，删除沙箱不等于删除模板。示例镜像代理需在部署网络中可访问；也可以使用具有相同镜像的 registry。

在**NPU 服务器**使用已配置密钥认证、允许 TCP forwarding 的 SSH 账号建立控制隧道，并保持该进程运行：

```bash
# 执行位置：NPU 服务器。
ssh -N -T \
  -i '<SSH 私钥绝对路径>' \
  -o IdentitiesOnly=yes -o BatchMode=yes \
  -o StrictHostKeyChecking=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18000:127.0.0.1:8000 \
  '<SSH 用户>@<AgentENV 服务器地址>'
```

首次使用前核对并保存 SSH 主机指纹。控制 API 保持 loopback 监听，无需向公网开放 8000 端口。隧道可在独立 tmux 会话中运行；SSH 保活不会自动重连。

将 CPU 沙箱服务器生成的 API 密钥安全复制到 NPU 服务器的 `~/.config/agentenv/api-key`，文件权限设为 `0600`。在 **NPU 服务器的另一终端**创建独立客户端环境并检查控制链路；示例中的 `127.0.0.1:18000` 指向前一步在 NPU 服务器建立的隧道：

```bash
# 执行位置：NPU 服务器。
python3 -m venv "$HOME/.venvs/agentenv-client"
"$HOME/.venvs/agentenv-client/bin/python" -m pip install 'e2b==2.46.4'

export E2B_API_URL=http://127.0.0.1:18000
export E2B_SANDBOX_URL="$E2B_API_URL"
export VIME_AGENTENV_API_KEY_FILE="$HOME/.config/agentenv/api-key"
export SMOKE_TEMPLATE_ID='<ubuntu-smoke 的 template ID>'
curl -i --max-time 10 "$E2B_API_URL/health"

"$HOME/.venvs/agentenv-client/bin/python" - <<'PY'
import os
from pathlib import Path
from e2b import Sandbox

key = Path(os.environ['VIME_AGENTENV_API_KEY_FILE']).read_text().strip()
sandbox = Sandbox.create(
    template=os.environ['SMOKE_TEMPLATE_ID'],
    api_key=key, api_url=os.environ['E2B_API_URL'],
    sandbox_url=os.environ['E2B_SANDBOX_URL'],
)
try:
    result = sandbox.commands.run("printf 'remote-sdk-ok'")
    assert result.exit_code == 0 and result.stdout == 'remote-sdk-ok'
    sandbox.files.write('/tmp/sdk-smoke.txt', 'file-roundtrip-ok')
    assert sandbox.files.read('/tmp/sdk-smoke.txt') == 'file-roundtrip-ok'
    print('远程命令与文件读写验证通过')
finally:
    sandbox.kill()
PY
```

使用隧道示例时，将 NPU 服务器上的 `agentenv.api_url` 和 `agentenv.sandbox_url` 都设为 `http://127.0.0.1:18000`，并把 `api_key_file` 指向 NPU 服务器上的密钥文件。SDK 冒烟检查覆盖创建沙箱、执行命令和读写文件。训练前还要按[镜像与 bundle](sandboxes.md#23-镜像与-bundle)核对任务模板，并从沙箱内检查模型回调。

### 2.2 Harbor

本仓库的 Harbor 适配器使用 `remote_docker`：NPU 服务器通过 SSH 启动 CPU 沙箱服务器上的 [harbor_worker.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/vime/agent/harbor_worker.py)，由该进程调用 Harbor 管理本机 Docker 容器。部署范围包括 CPU 主机上的 Docker、Harbor Python 环境和 worker，控制连接复用 SSH。

每台 CPU 沙箱服务器需要准备：

- Docker Engine、Docker Compose v2，以及与任务镜像匹配的 CPU 架构。
- 独立的 Harbor Python 环境。当前工作进程明确检查 `harbor==0.24.0`，不能任意替换版本。
- 与训练端代码配套的 `harbor_worker.py`，以及 SSH 账号可写、支持文件锁的本机状态目录。
- 可供该账号使用的 Docker 权限，以及 NPU 服务器到该主机的非交互式 SSH 登录。
- bundle 指定的任务镜像，以及所选 Agent 所需的容器运行配置。

例如，在已经创建的 CPU 沙箱服务器 Python 环境中安装固定版本：

```bash
# 执行位置：CPU 沙箱服务器宿主环境。
/opt/vime-harbor/venv/bin/python -m pip install 'harbor==0.24.0'
```

`hosts[].python` 指向 CPU 沙箱服务器上的 Harbor Python 环境。NPU 服务器通过 SSH 客户端和本仓库的适配器连接。

容器运行参数可通过 `docker_compose` 引用主机上的覆盖文件，例如配置所选 CLI 需要的运行环境。启动器不会安装这些文件或修改主机的容器安全策略。验证时应运行实际使用的 Agent 命令；仅能启动容器、执行普通 Shell 命令，不足以证明 Agent 的运行模式可用。

从 NPU 服务器用 `hosts[].ssh` 和 `hosts[].ssh_args` 验证非交互式登录，再以同一个账号在远端执行 `docker info`、`docker compose version`，并确认 worker 脚本可读、状态目录可写。部署完成后，用实际任务镜像检查 Agent 命令和[模型回调](sandboxes.md#5-沙盒环境agent-harness和-vime-引擎之间的网络互联)。

### 2.3 镜像与 bundle

两个后端继续使用数据 bundle 中的 `environment/agentenv_templates.jsonl`。该映射同时包含template ID 和源镜像信息。

- AgentENV 选择映射中的 `template_id`。
- Harbor 选择 `source_image`，要求使用 `镜像仓库/镜像名@sha256:摘要`，摘要为 64 位小写十六进制字符串；仅有镜像 tag 不满足要求。

切换后端前，需要确认映射中具备相应信息，并且目标服务中确实存在模板或镜像。Harbor CPU 沙箱服务器应提前准备各自可能执行的任务镜像；当前主机选择逻辑不按镜像是否缓存分配任务。

`registry` 只改变镜像仓库地址，保留镜像路径和 digest，不生成新 bundle，也不建立镜像加速或复制服务。目标仓库必须能够提供同一摘要对应的镜像。CPU 沙箱服务器之间已有的私网镜像复制可以继续使用，与沙箱控制连接分别配置。

启动器会按需创建任务沙箱、调用 Harness 准备 CLI 和工作区，并在使用结束后释放沙箱。Docker、SSH、镜像分发、网络转发和安装包服务需要预先准备，不由训练入口部署。

## 3. sandbox 配置文件的字段说明

### 3.1 公共配置 `common`

| JSON 字段 | 默认值 | 含义 | 环境变量覆盖 |
| --- | --- | --- | --- |
| `lifetime_sec` | SWE-Gym：`4500`；Terminal／TMax：轨迹总预算加 `600`，默认 `9000` | 单个沙箱会话的生命周期，与 Agent 执行和轨迹总预算分别配置。Harbor 从远端工作进程开始运行时计时，可能包含排队时间；不是从 Agent 开始执行时才计时 | `VIME_AGENT_SANDBOX_LIFETIME_SEC` |
| `boot_concurrency` | Agentic RL 启动兜底 `128`，双主机示例显式设为 `8` | 每个轨迹生成进程同时进入沙箱启动准备流程的上限，包括等待 Harbor 准备队列、创建沙箱、安装 CLI 和设置工作区；它不是各 CPU 沙箱服务器共享的总上限 | `VIME_SANDBOX_BOOT_CONCURRENCY` |
| `boot_retries` | `3` | 沙箱启动准备失败后的最多尝试次数，包含首次尝试。重试使用新沙箱，不重放旧沙箱中执行状态未知的命令；准备排队超时直接上报，不重新入队刷新等待预算 | `VIME_SANDBOX_BOOT_RETRIES` |

表中的环境变量可覆盖对应 JSON 字段，建议日常集中配置 JSON。用环境变量覆写 `harbor.hosts` 时，需提供 JSON 数组字符串；`hosts[]` 的各字段随整组生效。双主机示例将生命周期显式设为 `9000` 秒，该值不会随其他预算调整。

### 3.2 AgentENV 的配置字段

| JSON 字段 | 默认值 | 含义 | 环境变量覆盖 |
| --- | --- | --- | --- |
| `api_url` | `http://127.0.0.1:18000` | 管理 API 地址，用于创建等沙箱管理操作；应从 NPU 服务器可达 | `E2B_API_URL` |
| `sandbox_url` | `http://127.0.0.1:18000` | SDK 访问沙箱命令和文件接口的地址；可与 `api_url` 相同，以服务实际部署为准 | `E2B_SANDBOX_URL` |
| `api_key_file` | `/home/developer/.config/agentenv/api-key` | NPU 服务器上的 API 密钥文件路径；文件中保存密钥，JSON 中只填写路径 | `VIME_AGENTENV_API_KEY_FILE` |
| `sdk_path` | `/home/developer/.venvs/agentenv-harness/lib/python3.11/site-packages` | SDK 的额外 Python 包搜索目录，不是 Python 可执行文件。SDK 已安装在训练环境时设为 `""`；填写目录时应保证依赖与当前 Python 兼容 | `VIME_AGENT_E2B_SDK_PATH` |
| `selector_mode` | `template` | `template` 将环境标识作为模板 ID；`metadata` 将环境标识放进请求元数据。当前两个 bundle 训练入口要求使用 `template` | `VIME_AGENT_E2B_SELECTOR_MODE` |
| `image_metadata_key` | 无 | `metadata` 模式使用的环境选择字段名，必须与服务端约定一致；`template` 模式不使用 | `VIME_AGENT_SANDBOX_IMAGE_METADATA_KEY` |
| `size` | `md` | `metadata` 模式传给服务端的规格名称，具体 CPU、内存由服务端定义；`template` 模式不传此字段，资源由模板决定 | `VIME_AGENT_E2B_SANDBOX_SIZE` |
| `rpc_retries` | `6` | 可重试远程调用的最多尝试次数，包含首次尝试；仅适用于允许重试的操作和可恢复的通信错误，不会让所有失败命令自动重跑 | `VIME_AGENT_SANDBOX_RPC_RETRIES` |

表中的本机地址和绝对路径是当前入口默认值，不是部署要求，应按实际服务填写。AgentENV 按服务和模板配置分配资源，Harbor 按本节后续的主机容量和准备队列配置分配资源。切换到 AgentENV 时须单独核对服务容量。本节的 RPC 重试配置仅用于 AgentENV。

### 3.3 Harbor 的配置字段

| JSON 字段 | 默认值 | 含义 | 环境变量覆盖 |
| --- | --- | --- | --- |
| `environment` | `remote_docker` | 当前适配器唯一支持的运行方式，通过 SSH 控制远端 Docker | `VIME_HARBOR_ENVIRONMENT` |
| `hosts` | 无，必填 | CPU 沙箱服务器数组，至少一项；每项字段见下一节 | `VIME_HARBOR_HOSTS` |
| `cpus` | `16` | 每个沙箱容器的 CPU 资源配置，适用于列表中的所有主机 | `VIME_HARBOR_CPUS` |
| `memory_mb` | `65536` | 每个沙箱容器的内存限制，单位为 MB，适用于列表中的所有主机 | `VIME_HARBOR_MEMORY_MB` |
| `registry` | `""` | 可选镜像仓库，格式为主机名或 `主机名:端口`，不含协议或路径。为空时使用 bundle 中的原始地址；非空时替换仓库地址并保留镜像路径、摘要 | `VIME_HARBOR_IMAGE_REGISTRY` |
| `startup_timeout` | `600` | 等待远端处理一次沙箱创建及 Docker 启动请求的时间；不包括后续 CLI 安装和工作区准备 | `VIME_HARBOR_STARTUP_TIMEOUT` |
| `acquire_timeout` | `600` | 未使用准备队列时，反复尝试获取空闲沙箱名额的等待预算。单次启动请求另受 `startup_timeout` 限制，所以不能将其视为整个创建过程的严格总时限 | `VIME_HARBOR_ACQUIRE_TIMEOUT` |
| `marker_cancel_grace` | `30` | 上层取消命令完成状态查询时，额外等待该只读查询返回的时间，用于收完已有响应，避免下一次请求读到上一条响应。它不延长 Agent 执行预算，也不重新执行原命令 | `VIME_HARBOR_MARKER_CANCEL_GRACE_SEC` |
| `prepare_concurrency` | `0` | 每台主机同时处于准备阶段的沙箱数；准备包括创建容器、安装 CLI 和设置工作区。`0` 表示关闭额外的准备队列限制，不表示禁止创建沙箱 | `VIME_HARBOR_PREPARE_CONCURRENCY` |
| `prepare_acquire_timeout` | `600` | 启用准备队列后，从选择主机到获准开始准备的等待预算，包含加入队列和排队；不包括获准后的创建、安装和工作区准备时间 | `VIME_HARBOR_PREPARE_ACQUIRE_TIMEOUT_SEC` |
| `prepare_queue_limit` | `64` | 每台主机准备队列允许的等待请求数，不包含已开始准备的沙箱。队列满时尝试其他主机或继续等待，仍受 `prepare_acquire_timeout` 限制 | `VIME_HARBOR_PREPARE_QUEUE_LIMIT` |

Harbor 的 CPU、内存和各超时字段应填写正整数；`prepare_concurrency` 可以为 `0`，`prepare_queue_limit` 必须为正整数。资源和容量需结合 CPU 沙箱服务器的实际负载设置，增加 `slots` 不会增加物理 CPU、内存或磁盘带宽。

`marker_cancel_grace` 只适用于特定的只读完成状态查询。SSH 断开或命令执行状态未知时，适配器不会自动重放命令；调大该字段也不能修复 SSH 连接。

### 3.4 Harbor CPU 沙箱服务器配置 `hosts[]`

| 字段 | 必填／默认值 | 含义 |
| --- | --- | --- |
| `ssh` | 必填 | 从 NPU 服务器使用的 SSH 目标，例如 `sandbox@cpu-a.example`，也可使用已配置的 SSH 主机别名 |
| `ssh_args` | 可选，`[]` | SSH 参数数组，每个参数和参数值分开填写。私钥、SSH 配置和主机指纹文件位于 NPU 服务器；端口应与 CPU 沙箱服务器的 SSH 服务一致 |
| `python` | 必填 | CPU 沙箱服务器上运行 Harbor 工作进程的 Python 绝对路径，所在环境须安装配套 Harbor 版本 |
| `worker` | 必填 | CPU 沙箱服务器上 `harbor_worker.py` 的绝对路径；需与训练端适配器配套 |
| `root` | 必填 | CPU 沙箱服务器上的状态目录绝对路径，保存会话、上传临时文件、容量记录及准备队列。它不是 Docker 镜像存储目录 |
| `slots` | 必填，正整数 | 该主机、该 `root` 下允许同时占用的沙箱名额数，包含正在准备和已经运行的沙箱 |
| `docker_compose` | 可选，`[]` | Docker Compose 覆盖文件的绝对路径数组；文件必须存在于对应 CPU 沙箱服务器，按列表顺序传给 Harbor |

适配器以非交互方式建立 SSH 连接，固定设置 `BatchMode=yes`、`ConnectTimeout=10`、`ServerAliveInterval=15`、`ServerAliveCountMax=3`。应预先配置免交互认证并核对主机指纹，不要依赖启动时手工输入密码。准备队列的超时参数不会改变这些 SSH 设置。

同一主机、同一 `root` 下的工作进程共享容量记录和准备队列，应使用一致的 `slots`、准备并发和队列配置。不同 `root` 对应独立的计数范围，不能用各自的上限代替整台机器的资源规划。

## 4. 理解容量、并发和排队

这些限制作用于不同阶段：

| 配置 | 控制什么 |
| --- | --- |
| 轨迹并发 | 同时处理多少条轨迹，其中可能有轨迹正在等待沙箱 |
| `common.boot_concurrency` | 单个生成进程同时进行多少个启动准备流程 |
| `harbor.hosts[].slots` | 每台 CPU 沙箱服务器允许占用多少个沙箱名额 |
| `harbor.prepare_concurrency` | 每台 CPU 沙箱服务器允许多少个沙箱同时创建容器、安装 CLI 和准备工作区 |

以本页 JSON 为例，两台主机各有 16 个沙箱名额，合计最多占用 32 个；每台最多有 4 个沙箱同时准备。准备完成后，沙箱继续占用沙箱名额，但立即让出准备名额，后续请求便可开始准备。生成进程的 `boot_concurrency=8` 还会限制进入这一流程的请求数量。

启用准备队列后，每台主机按照请求进入队列的先后顺序处理：先到的先开始，后到的继续等待。轮到某个请求时，还必须同时有空闲的沙箱名额和准备名额，才会开始创建容器。等待期间不提前占住其中一种名额。

轨迹并发由RL rollout 的采样力度决定。当前入口根据推理引擎数和 `--vllm-server-concurrency` 计算它；例如 4 个引擎、每个并发 8，对应总并发 32。`--rollout-batch-size 32 --n-samples-per-prompt 8` 则表示一批共 256 条轨迹，可在并发 32 下分批完成，不要求同时创建 256 个沙箱。

排队超时与执行超时分开处理：`prepare_acquire_timeout` 限制获准准备之前的等待，`startup_timeout` 限制容器启动；CLI 安装和工作区准备另有 [Agent 准备参数](configuration.md#52-安装包与准备过程)。延长排队预算不会加快安装，也不会延长一次 SSH 连接或命令执行的超时。

### 双主机冒烟配置

SWE-Gym 与 Terminal／TMax 的 Harbor 示例共用下表。将两台 CPU 主机的 SSH 地址、Python、worker 和状态目录分别填入 `harbor.hosts`，容器 CPU 和内存按主机容量设置。SWE-Gym 的独立验证沙箱也会占用名额。

| JSON 字段 | 示例值 |
| --- | --- |
| `common.lifetime_sec` | `9000` |
| `common.boot_concurrency` / `common.boot_retries` | `8` / `3` |
| 每台主机的 `slots` | `16` |
| `harbor.prepare_concurrency` | `4` |
| `harbor.prepare_acquire_timeout` / `harbor.prepare_queue_limit` | `1800` 秒 / `32` |

## 5. 沙盒环境，Agent Harness，和 vime 引擎之间的网络互联

![Vime 与 Harbor 的连接关系：NPU 负责训练与推理，两台 CPU 通过 SSH 控制连接和 HTTP 模型回调运行任务沙箱](../../../_static/images/vime-harbor-connection.svg)

| 路径 | 方向与用途 | 配置位置 |
| --- | --- | --- |
| 沙箱控制 | NPU 服务器 → AgentENV 服务，或 NPU 服务器 → Harbor CPU 沙箱服务器；负责创建沙箱、执行命令和读写文件 | `agentenv.api_url`、`agentenv.sandbox_url` 或 `harbor.hosts` |
| Agent 调用模型请求 | CPU 沙箱服务器上的沙箱内 Agent → NPU 服务器上的模型适配器，再由适配器经路由器请求 vLLM 引擎 | `ADAPTER_*`，放在 `.local.sh` |
| 安装包下载 | 沙箱 → HTTP 制品服务；未配置服务时，由轨迹生成工作进程通过沙箱文件接口上传 | `VIME_AGENT_ARTIFACT_BASE_URL` 与安装包路径，放在 `.local.sh` |

三条路径要分别可用。SSH 登录成功只证明控制连接可用；必须从实际沙箱容器内确认模型回调及安装包下载，不能用 CPU 沙箱服务器宿主环境上的连通性代替。

例如，沙箱可以直接访问 NPU 服务器的适配器时，在 `.local.sh` 中设置：

```bash
# 配置位置：NPU 服务器上的外部 .local.sh。
export ADAPTER_BIND_HOST=0.0.0.0
export ADAPTER_PORT=18001
export ADAPTER_PUBLIC_HOST=model-callback.example
export ADAPTER_PUBLIC_PORT=18001
```

`ADAPTER_BIND_HOST`、`ADAPTER_PORT` 表示 adapter 的监听位置；`ADAPTER_PUBLIC_HOST`、`ADAPTER_PUBLIC_PORT` 表示沙箱环境调用 NPU 上rollout 引擎的地址和端口，实际调用关系如下:

```text
沙箱内 Codex / Claude Code
    → http://ADAPTER_PUBLIC_HOST:ADAPTER_PUBLIC_PORT
    → NPU 上的 Adapter
    → vLLM Router
    → 推理引擎
```

## 6. 相关代码路径和功能

| 内容 | 代码 |
| --- | --- |
| JSON 解析、默认值与配置快照 | [config.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/vime/agent/config.py) |
| 沙盒选择 | 各任务的 [swe_agent_rl/sandbox.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/swe_agent_rl/sandbox.py)、[terminal_agent_rl/sandbox.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/terminal_agent_rl/sandbox.py)；后端名称与校验在 [config.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/vime/agent/config.py) |
| AgentENV 适配器 | [sandbox.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/vime/agent/sandbox.py) |
| Harbor 连接、排队与取消处理 | [harbor_sandbox.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/vime/agent/harbor_sandbox.py) |
| CPU 沙箱服务器上的队列、容量和 Docker 操作 | [harbor_worker.py](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/vime/agent/harbor_worker.py) |

任务数据准备分别见 [SWE-Gym 数据准备](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/swe_agent_rl/README.md#准备数据)和 [Terminal／TMax 数据准备](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/terminal_agent_rl/README.md#准备数据)。启动步骤分别见 [SWE-Gym 训练指南](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/swe_agent_rl/README.md#启动训练)与 [Terminal／TMax 训练指南](https://gitcode.com/cann/cann-recipes-train/blob/master/vime-forge/examples/terminal_agent_rl/README.md#启动训练)。
