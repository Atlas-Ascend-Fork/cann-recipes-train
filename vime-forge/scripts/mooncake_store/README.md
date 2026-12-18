# Mooncake KV Pool 配置与启动

本文说明如何在 vLLM-Ascend 的 KV Cache Pool 场景中启用并配置 Mooncake 后端。内容包括 Mooncake Master 的启动、Mooncake client 配置，以及通过 vime-forge 将配置传递给 Ray/vLLM rollout worker 的流程。

本文不限定具体模型或训练任务。只要 vLLM 配置使用了 vLLM-Ascend 的 Mooncake KV Pool 能力，都可以参考这套流程。

## 运行关系

Mooncake Store 主要包含以下组件：

- **Master Service（`mooncake_master`）**：独立运行的集群协调进程，负责成员管理、存储空间分配以及对象放置和淘汰策略，不参与 KV 数据传输。
- **Client Node**：通过 Mooncake client 访问分布式缓存池，并可贡献本地 DRAM 等存储资源。客户端通过 RPC 与 Master 完成控制操作，实际 KV 数据通过 Transfer Engine 在客户端之间直接传输。
- **Metadata Service**：为 Transfer Engine 提供对端发现和连接所需的元数据，可使用独立的 etcd、Redis 或 HTTP 服务，也可以使用 `P2PHANDSHAKE` 进行节点间握手和本地元数据交换。

当前集成采用 embedded 模式：Mooncake client 嵌入 vLLM 进程，由 vLLM-Ascend 在初始化 `AscendStoreConnector` 时创建和使用；Mooncake Master 仍作为独立进程运行，需要单独启动。当前 `mooncake.json` 使用 `P2PHANDSHAKE`，因此不需要额外启动 etcd、Redis 或 HTTP Metadata Service。在满足 offload 条件时，Mooncake 会将 KV 对象写入 Client Node 的本地 SSD。

![Mooncake KV Pool embedded 模式示意图](../../imgs/mooncake-store-preview.svg)

图片来源：[Mooncake Store 部署指南](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/deployment/mooncake-store-deployment-guide.md)。

## 文件说明

```text
scripts/mooncake_store/
├── mooncake.json
├── mooncake_p.json
├── mooncake_d.json
├── mooncake.env
└── start_mooncake_master.sh
```

- `mooncake.json`：Mooncake client 的 JSON 配置，由 vLLM 进程通过 `MOONCAKE_CONFIG_PATH` 环境变量读取。
- PD 分离时，下文的 `mooncake.json` 分别对应 Prefill 的 `mooncake_p.json` 和 Decode 的 `mooncake_d.json`。两者共用 Master 和租户，同机部署时需配置不同的 `ssd_offload_path`。
- `mooncake.env`：由 vime-forge launcher 解析并传给 Ray/vLLM worker 的环境变量文件。
- `start_mooncake_master.sh`：启动 `mooncake_master` 的脚本。

`mooncake.json` 面向 embedded Mooncake client，包含 Master 地址、KV Pool 内存和 SSD offload 等客户端配置；`mooncake.env` 面向 vime-forge launcher，保存需要传递给 Ray/vLLM worker 的环境变量。

## 重点配置

启动前只需确认以下配置：

- `VLLM_CONFIG` 指向启用了 Mooncake connector 的 vLLM YAML 配置。配置中应包含 `AscendStoreConnector`，或包含它的 `MultiConnector`；其中 `AscendStoreConnector` 的 `kv_connector_extra_config.backend` 应设置为 `mooncake`。
- `MOONCAKE_ENV` 指向需要传给 Ray/vLLM worker 的环境文件。未设置时，launcher 不读取 Mooncake 环境文件。
- VIME 根据 `worker_type` 将 `MOONCAKE_CONFIG_PATH_PREFILL` 或 `MOONCAKE_CONFIG_PATH_DECODE` 的值写入子进程的 `MOONCAKE_CONFIG_PATH`。
- `mooncake.json` 中的 `master_server_address` 必须是 worker 可访问的 Mooncake Master 地址。
- 多机部署时，可以使用 `MOONCAKE_MASTER` 覆盖 JSON 中的 Master 地址；如果设置，所有 worker 都应使用同一个可访问地址。单机且 Master 与 worker 共享网络命名空间时，可以使用 `127.0.0.1:50088`。

## 运行前提

- vLLM worker 使用的 Python 环境已安装 Mooncake client 依赖，作为 Master 的机器已安装 Mooncake Master 可执行文件 `mooncake_master`。
- `MOONCAKE_ENV` 指向的文件在执行 `run_xx.sh` 的 launcher 节点上可读；多机启动时各节点的文件内容应保持一致。
- 每个 vLLM worker 都能读取 `MOONCAKE_CONFIG_PATH` 指向的 `mooncake.json`，并能访问其配置的本地 SSD 路径。
- Master 所在机器的 `50088` 端口可以被所有 vLLM worker 访问。
- `VLLM_CONFIG` 指向的 YAML 必须在 `kv_transfer_config` 中启用 vLLM-Ascend 的 Mooncake connector，例如 `AscendStoreConnector` 或包含它的 `MultiConnector`，并与当前 vLLM/vLLM-Ascend 版本匹配。`AscendStoreConnector` 的 `kv_connector_extra_config.backend` 需要设置为 `mooncake`。

## 启动流程

### 1. 准备配置

以下命令以 vime-forge 仓库根目录为当前工作目录。

在执行 vime-forge 启动命令的节点上准备。多机启动时，每个执行 `run_xx.sh` 的节点都需要准备同一份环境文件：

- `mooncake.env`，其中的 Prefill 和 Decode 配置路径需按实际部署位置填写。
- 与实际 vLLM/vLLM-Ascend 版本匹配、并启用 Mooncake connector 的 YAML 配置。

同时确保每台运行 vLLM worker 的机器都能读取该 JSON 文件，并能访问 JSON 中配置的本地 SSD offload 路径。

### 2. 确定并启动 Mooncake Master

选择一台机器作为 Master，只在该机器上执行：

```bash
bash scripts/mooncake_store/start_mooncake_master.sh
```

脚本当前固定使用 `50088` 端口，日志写入：

```text
/app/log/mooncake_master.log
```

`start_mooncake_master.sh` 当前固定以 `--enable_offload true` 启动 Master；如果关闭 SSD offload，需要同步调整脚本参数和 `mooncake.json`。如果需要使用其他端口，必须同步修改 `start_mooncake_master.sh`、`mooncake.json` 中的 `master_server_address` 或 `MOONCAKE_MASTER`，并确保所有 worker 使用同一个地址。

多机部署中，其他机器不需要重复启动 Master，而是连接这台机器的地址。脚本通过 `nohup` 在后台启动 Master，命令返回后仍需通过日志或端口检查确认服务已开始监听；Master 的进程生命周期仍受所在容器生命周期影响。

### 3. 确认网络连通性

在每台 vLLM worker 机器上确认可以访问 Master 的 IP 和 `50088` 端口。环境中安装了 netcat 时，可以使用以下命令进行 TCP 端口探测：

```bash
nc -vz 10.10.1.100 50088
```

将示例 IP 替换为实际的 Master 地址。该命令只检查网络端口是否可达，不验证 Mooncake 协议或客户端初始化。确认 Master 已经正常监听后，再启动 vime-forge/RL 流程。

### 4. 配置 vime-forge 启动脚本

以 `run-dsv4.sh` 为例，在启动脚本前设置：

```bash
export MOONCAKE_ENV=/app/cann-recipes-train/vime-forge/scripts/mooncake_store/mooncake.env
export VLLM_CONFIG=/app/cann-recipes-train/vime-forge/scripts/configs/pd_dsv4_a5_kvpool.yaml
```

其中：

- `MOONCAKE_ENV` 指向环境变量文件；
- `VLLM_CONFIG` 必须指向启用了 Mooncake KV Pool 的 vLLM YAML 配置；
- launcher 会解析 `MOONCAKE_ENV`，将其中的变量加入 Ray runtime environment，并传给 rollout vLLM actor 及其 server 子进程。

然后启动对应的 vime-forge 脚本，例如：

```bash
bash scripts/torchtitan/run-dsv4.sh
```

## 配置边界

- vime-forge 不自动启动或清理 `mooncake_master`。
- vime-forge 只负责读取 `MOONCAKE_ENV` 并透传环境变量。
- vLLM-Ascend 负责创建 embedded Mooncake client、初始化 connector 和执行 KV Pool 操作。
- 未设置 `MOONCAKE_ENV` 时，launcher 不读取 Mooncake 环境文件，原有 vime-forge 流程不受影响。

## 附录：Master 与 SSD Offload 参数说明

本节说明当前 JSON、脚本和环境文件中的主要参数。Master 参数用于管理集群内存池的驱逐水位、对象租约、客户端存活检测和卸载开关；`MOONCAKE_OFFLOAD_*` 参数用于管理每个 client/rank 的本地 SSD 配额、Bucket 淘汰策略和 I/O 缓冲区。

### Mooncake client JSON 参数

以下参数来自 `mooncake.json`：

| 参数 | 当前值 | 说明 |
| --- | --- | --- |
| `metadata_server` | `P2PHANDSHAKE` | 使用节点间握手交换元数据，不需要额外启动 etcd、Redis 或 HTTP Metadata Service。 |
| `protocol` | `ascend` | 使用 Ascend 通信协议。 |
| `device_name` | 空 | 由运行时选择本地设备。 |
| `master_server_address` | `127.0.0.1:50088` | Mooncake Master 地址。多机部署时应改为 worker 可访问的 Master 地址，或使用 `MOONCAKE_MASTER` 覆盖。 |
| `global_segment_size` | `32GB` | 每个 client/rank 向 KV Pool 注册的主机内存容量，不是整机总容量。 |
| `preferred_segment` | `false` | 是否优先使用指定的内存段。 |
| `prefer_alloc_in_same_node` | `true` | 是否优先在同一节点分配存储空间。 |
| `enable_ssd_offload` | `true` | 是否启用客户端 SSD offload。启用时，`ssd_offload_path` 必须是 worker 本机可访问且父目录可写的绝对路径。 |
| `ssd_offload_path` | `/home/mooncake/offload` | 本机 SSD offload 目录。vLLM-Ascend 会在该路径下创建 rank 目录。 |
| `tenant_id` | `default` | Mooncake Store 租户标识。 |

要启用 SSD offload，`mooncake.json` 中的 `enable_ssd_offload` 和 Master 启动参数中的 `--enable_offload` 都必须为 `true`。

### Mooncake Master 参数

以下参数由 `start_mooncake_master.sh` 固定传入 `mooncake_master`：

| 参数 | 当前值 | 说明 |
| --- | --- | --- |
| `--port` | `50088` | Master 的监听端口。所有 vLLM worker 都必须能够访问该端口。 |
| `--eviction_high_watermark_ratio` | `0.9` | 内存池使用率达到 90% 时触发 KV 对象驱逐。 |
| `--eviction_ratio` | `0.1` | 每次触发驱逐时，按当前配置回收约 10% 的容量。 |
| `--default_kv_lease_ttl` | `11000` ms | KV 对象默认租约时长，用于在租约有效期内保护对象。 |
| `--client_ttl` | `120` s | 客户端心跳超时时间。超过该时间未收到客户端更新时，Master 会认为客户端失效。 |
| `--enable_offload` | `true` | 允许集群启用 SSD offload。 |
| `--offload_on_evict` | `true` | 控制 KV 从 DRAM 卸载到 SSD 的时机：`true` 表示只有在 DRAM 触发 eviction 时才写入 SSD；`false` 表示 KV 写入 DRAM 时就写入或发起写入 SSD 副本，不等待 DRAM eviction。 |
| `--offload_force_evict` | `false` | 是否允许 offload 流程强制触发 eviction。当前配置不启用。 |

Master 参数主要决定“什么时候驱逐内存中的对象”和“是否允许卸载”；每个 client/rank 的 SSD 容量配额和本地淘汰策略由下面的环境变量控制。`--offload_on_evict` 只决定 DRAM 到 SSD 的卸载时机，不决定是否启用 SSD offload。

### Client 运行环境变量

以下变量写在 `mooncake.env` 中，由 vime-forge launcher 传递给 Ray/vLLM worker：

| 环境变量 | 当前值 | 说明 |
| --- | --- | --- |
| `MOONCAKE_CONFIG_PATH_PREFILL` | `/app/cann-recipes-train/vime-forge/scripts/mooncake_store/mooncake_p.json` | Prefill 服务的客户端配置路径。 |
| `MOONCAKE_CONFIG_PATH_DECODE` | `/app/cann-recipes-train/vime-forge/scripts/mooncake_store/mooncake_d.json` | Decode 服务的客户端配置路径。 |
| `MOONCAKE_MASTER` | 未设置 | 多机部署时可用于覆盖 `mooncake.json` 中的 `master_server_address`。设置后所有 worker 都应使用同一个可访问地址。 |

### SSD Offload 环境变量

这些变量用于管理每个 client/rank 的本地 SSD 配额、Bucket 淘汰策略和 I/O 缓冲区。容量类变量均以字节为单位。

| 环境变量 | 当前值 | 说明 |
| --- | --- | --- |
| `MOONCAKE_OFFLOAD_TOTAL_SIZE_LIMIT_BYTES` | `107374182400`（100 GiB） | 向 Mooncake Master 上报的单个 rank 最大 SSD offload 配额。 |
| `MOONCAKE_OFFLOAD_BUCKET_MAX_TOTAL_SIZE` | `107374182400`（100 GiB） | 单个 rank 视角下所有 offload Bucket 的总容量上限。 |
| `MOONCAKE_OFFLOAD_BUCKET_EVICTION_POLICY` | `lru` | SSD 空间达到上限时的 Bucket 淘汰策略。`lru` 表示优先淘汰最久未使用的 Bucket。 |
| `MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES` | `1073741824`（1 GiB） | 每个 rank 进行 SSD 读写时使用的本地暂存缓冲区大小。 |

SSD offload 使用 Bucket 作为存储单元。Bucket 中保存 KV 对应的 key/value 字节，并维护 key 与 SSD 数据位置之间的元数据映射。这样，DRAM 中被驱逐的 KV 仍可以在 SSD 配额和淘汰策略允许时保留，以延长可复用窗口。

### 可选的 Bucket 约束

以下变量用于进一步限制单个 Bucket 的大小、键数量或实际物理占用。当前模板没有设置它们；只有在所使用的 Mooncake 版本支持这些变量，并且需要更细粒度控制 SSD 布局时才配置。

| 环境变量 | 说明 |
| --- | --- |
| `MOONCAKE_OFFLOAD_BUCKET_SIZE_LIMIT_BYTES` | 单个 Bucket 的容量上限，单位为字节。 |
| `MOONCAKE_OFFLOAD_BUCKET_KEYS_LIMIT` | 单个 Bucket 允许保存的最大 key 数量。 |
| `MOONCAKE_OFFLOAD_BUCKET_MAX_PHYSICAL_BYTES` | 单个 rank 的 SSD offload 目录中所有 Bucket 的物理磁盘占用上限，类似 `du -sh` 统计的总量。 |
