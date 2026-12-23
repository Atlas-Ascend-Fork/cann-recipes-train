# TorchTitan Qwen3.8-27B Ascend C Agentic SFT 样例

本样例基于 **TorchTitan-NPU** 与 **FLA 0.6.0**，对 **Qwen3.8-27B** 进行 256K 长上下文多轮工具调用（Agentic）全参数监督微调。训练支持单机 16 die（CP8 × FSDP2）与双机 32 die（CP8 × FSDP4），支持断点续训与训练结束后的 BF16 Hugging Face 权重导出。

完整数据管线、采集 Harness 与配套仓入口见 [上层 README](../README.md)；完整技术实践报告见 [实践报告](https://atomgit.com/org/cann/recipes#/blog/train/npu_opgen/qwen38_ascendc/zh/qwen38_ascendc_agentic_sft_report.md)。

---

## 文件说明

| 文件 | 职责 |
| --- | --- |
| [`Dockerfile`](Dockerfile) | 锁定 CANN 9.2.0、PyTorch/torch_npu、Triton-Ascend、FLA 0.6.0 及框架 commit |
| [`agentic_recipe.py`](agentic_recipe.py) | `PackedTrajectoryDataLoader`（确定性 FFD 装箱 + 文档内单次 shift）、64K/256K 单双机配置与显式 NPU 启动入口 |
| [`run_train.sh`](run_train.sh) | 校验源码版本、配置 CANN/HCCL 与 C++20 宿主编译器封装，拉起单机或双机 `torchrun` |
| [`check_config.py`](check_config.py) | 启动前自检：CPU 上构建配置并断言 FLA GDN / CANN TND / virtual optimizer / 步数 / ckpt 策略 / 续训状态兼容 |
| [`check_dcp_gloo.py`](check_dcp_gloo.py) | DCP 元数据集合通信走 gloo 的 2 rank 回归（CPU，无需 NPU） |

> **为什么入口直接运行 `agentic_recipe.py` 而非 `-m torchtitan_npu.train`**：当 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 时，直接运行 `-m torchtitan_npu.train` 会先导入 `torchtitan.tools.utils` 并在导入期将 `device_type` 固定为 `cuda`（触发 `_cuda_setDevice` 报错）。`agentic_recipe.py` 在导入 TorchTitan 前显式完成 `import torch_npu` 与 `import torchtitan_npu`，避免该问题。

---

## 环境版本

| 组件 | 锁定版本 / commit |
| --- | --- |
| 硬件 | Ascend A3（每节点 16 die，单机 16 die / 双机 32 die） |
| CANN | 9.2.0（公开镜像 digest 已锁定在 `Dockerfile`） |
| PyTorch / torch_npu | `2.14.0+cpu` / `2.14.0.dev20260918` |
| Triton / Triton-Ascend | `3.6.0` / `3.6.0.post2` |
| FLA / fla-core | `0.6.0` / `0.6.0`（默认 `force_fp32=True`） |
| Transformers / Tokenizers | `5.22.1` / `0.23.2` |
| TorchTitan | `086bf6c166ec85c1298eb5596fa9bf95f6a2d840` |
| TorchTitan-NPU | `d2eb7d2c4f9be37d12237f344b9e242fe669dc22` |

---

## 快速开始

### 1. 构建镜像

```bash
cd npu_opgen/agentic_sft/torchtitan
docker build --network=host -t torchtitan-qwen38-agentic:cann9.2.0 .
```

### 2. 准备预分词数据与偏移索引

请先参考 [data_process/README.md](../data_process/README.md) 准备由 `cannbot-corpus` 采集并清洗的多轮轨迹 JSONL，并在容器内运行 `prepare_agentic_data.py` 生成单文件 `tokenized_merged.jsonl` 与伴生 `tokenized_merged.index.json`：

```bash
docker run --rm --network=host \
  -v /path/to/Qwen3.8-27B:/model:ro \
  -v /path/to/raw_datasets:/raw:ro \
  -v /path/to/tokenized:/data \
  -v "$(pwd)/../data_process:/data_process:ro" \
  torchtitan-qwen38-agentic:cann9.2.0 \
  python3 /data_process/prepare_agentic_data.py \
    --inputs /raw/corpus/trajectories_part1.jsonl \
             /raw/corpus/trajectories_part2.jsonl \
    --manifest /raw/corpus/qwen3.8-27b.index.json \
    --tokenizer /model \
    --output /data/tokenized_merged.jsonl \
    --max-tokens 262144 \
    --overlength-policy drop \
    --workers 16
```

### 3. 启动容器并挂载 NPU 设备

> **设备挂载提示**：部分宿主机仅传 `--runtime=ascend` 会出现容器内 `npu count: 0`，建议显式挂载 `/dev/davinci0..15`、管理设备及驱动目录（如下命令）。

```bash
export MODEL_DIR=/path/to/Qwen3.8-27B
export DATA_DIR=/path/to/tokenized
export OUTPUT_DIR=/path/to/runs/qwen38-agentic-sft
mkdir -p "$OUTPUT_DIR"

docker run -d --name qwen38-agentic-sft \
  --runtime=ascend --privileged --network=host --ipc=host --shm-size=100g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  $(for i in $(seq 0 15); do echo --device /dev/davinci$i:/dev/davinci$i; done) \
  -v "$MODEL_DIR:/model:ro" \
  -v "$DATA_DIR:/data:ro" \
  -v "$OUTPUT_DIR:/output" \
  torchtitan-qwen38-agentic:cann9.2.0 sleep infinity
```

### 3.1 启动前自检（推荐，CPU 上约 1 分钟）

[`check_config.py`](check_config.py) 在 **CPU** 上按真实 `override.imports` 路径构建配置树并断言关键选择，用来挡住"改一行 recipe 就静默换实现"的问题（TorchTitan-NPU 保留了仓内 Triton GDN 作为兼容实现，选错不会报错、loss 也照常下降）：

```bash
docker exec -e HF_ASSETS_PATH=/model \
  -e TOKENIZED_JSONL=/data/tokenized_merged.jsonl \
  -e NNODES=2 -e EPOCHS=3 \
  qwen38-agentic-sft \
  python3 /recipe/check_config.py
```

断言内容：48 个 GDN 层解析为 `FLAConvContextParallelGatedDeltaNet` + `FLAGatedDeltaKernel`（`backend=fla_chunked`、`force_fp32=True`）且**不允许存在任何**仓内 Triton GDN 节点；16 个全注意力层解析为 `AscVarlenAttention`（CANN TND）；optimizer 为 swap-backed `VirtualOptimizersContainer`；`checkpoint.keep_latest_k` 为 0 或 ≥2；`training.steps` 与 `EPOCHS × ceil(packs / dp)`、`lr_scheduler.total_steps` 一致，并打印 FFD `plan_hash` 便于和运行日志对账。退出码非 0 即表示"不要启动训练"。

### 4. 单机 64K 冒烟与数值验证（已实板验证）

建议先用 64K 预分词数据（如 503 条精简多轮样本截断至 65,536 tokens）验证 NPU 环境与 FLA 前反向：

```bash
docker exec \
  -e HF_ASSETS_PATH=/model \
  -e TOKENIZED_JSONL=/data/tokenized_merged.jsonl \
  -e DUMP_FOLDER=/output/smoke_64k \
  -e SEQ_LEN=65536 -e STEPS=40 -e WARMUP_STEPS=20 -e CKPT_LOAD_ONLY=1 \
  qwen38-agentic-sft bash /recipe/run_train.sh
```

> **单机 64K 实测参考**（16 die，503 条样本打成 454 个 64K packs，`CP8 × FSDP2`，`FLA force_fp32=1`）：
>
> - 40 步 0 Traceback，首步含编译 129.4 s，稳定单步 **16.87 s**，显存 **49.48 GiB / 61.6 GiB（80.8%）**，MFU **~31.1%**；
> - `loss`：`0.66239 → 0.59293`，`grad_norm`：`1.75 ~ 5.20`；
> - 与内置 Triton GDN 同数据同 seed 对照：step 1 loss 差异仅 **2.2e-4（0.03%）**，FLA 前向 9 个与反向 6 个 kernel 全部实际派发到 `triton_ascend`（正式配方已固定开启 FLA `force_fp32`，避免 256K 场景下内置 GDN 显存溢出）。

### 5. 单机 / 双机 256K 正式训练

- **单机 16 die（CP8 × FSDP2，GBS=2）**：

```bash
docker exec \
  -e HF_ASSETS_PATH=/model \
  -e TOKENIZED_JSONL=/data/tokenized_merged.jsonl \
  -e DUMP_FOLDER=/output/run_256k_1n \
  -e NNODES=1 -e EPOCHS=3 -e PEAK_LR=1e-5 -e WARMUP_STEPS=20 \
  qwen38-agentic-sft bash /recipe/run_train.sh
```

- **双机 32 die（CP8 × FSDP4，GBS=4，CP 组不跨机）**：

在两台节点分别创建容器，挂载相同的 `/model`、`/data`（或各自本地完全一致的副本），并在两节点分别执行（将 `MASTER_ADDR` 替换为 node0 可达地址，node1 设置 `NODE_RANK=1`）：

```bash
docker exec \
  -e HF_ASSETS_PATH=/model \
  -e TOKENIZED_JSONL=/data/tokenized_merged.jsonl \
  -e DUMP_FOLDER=/output/run_256k_2n \
  -e NNODES=2 -e NODE_RANK=0 \
  -e MASTER_ADDR=192.0.2.10 -e MASTER_PORT=29501 \
  -e HCCL_IF_IP=192.0.2.10 -e HCCL_SOCKET_IFNAME=eth0 \
  -e EPOCHS=3 -e PEAK_LR=1e-5 -e WARMUP_STEPS=20 \
  qwen38-agentic-sft bash /recipe/run_train.sh
```

> 多网卡环境建议显式传 `HCCL_IF_IP`（本节点数据面地址）与 `HCCL_SOCKET_IFNAME`；两者缺失时 `run_train.sh` 会尽力自动探测（容器内没有 `ip` 命令时跳过，不会中断启动）。
> `MASTER_ADDR`/`MASTER_PORT` 走静态 rendezvous：不要依赖 `--standalone`，它用容器主机名建 TCPStore，在这些容器里主机名不可解析，rank>0 会一直重试到超时。
> 如需启用逻辑超节点 ID，可设置 `USE_SPID=1`。

### 5.1 检查点策略

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `CHECKPOINT_INTERVAL` | `300` | 每多少个 optimizer step 存一次同步 DCP |
| `CHECKPOINT_KEEP` | `3` | 只保留最新 3 份 DCP，更旧的由 TorchTitan 自动清理（`0` = 全留） |

- 256K 双机 32 rank 下**单份 DCP 实测 301 GB**（32 个 `__N_0.distcp`，每个 ~9.4 GB），不是纯模型体积：`VIRTUAL_OPTIMIZER=1` 只在训练期把 AdamW moments 放到 host swap，**存盘时仍会把两份 moments materialize 进 DCP**（约 参数 108 GB + moments 216 GB）。共享盘按 **301 GB × N + 最终 HF 导出 ~52 GB** 预算，`CHECKPOINT_KEEP=3` 需要 903 GB。
- 单次同步存盘实测 **1039 s（约 17 min）**（301 GB 走 NFS），按 300 步间隔跑 4221 步约 14 次存盘，需按 ~4 h 计入总时长；从 DCP 续训的载入同样受 NFS 带宽限制（301 GB 载入约 15–30 min）。
- 清理逻辑在**保存 DCP 后**执行，而最终 HF 导出发生在之后，所以导出目录不会挤占这 N 个名额；但若在已有导出目录的 `DUMP_FOLDER` 上续训，导出目录会被视为一个 `step-N`，需要相应调大 `CHECKPOINT_KEEP` 或先挪走导出目录。

### 5.2 同步存盘的 DCP 元数据集合通信必须走 gloo（否则可能被 HCCL 看门狗杀进程）

TorchTitan 只在 `async_mode` 为 `async` / `async_with_pinned_mem` 时创建 gloo 进程组（`Checkpointer.__init__` 里的 `self.pg`）并把它传给 `dcp.save`/`dcp.load`。本样例必须用 `async_mode="disabled"`（swap-backed optimizer moments 的 DCP writer 特化只覆盖同步路径），因此 **同步存盘/载入调用 `dcp.save`/`dcp.load` 时不传 process group**，DCP 会退回默认的 **HCCL** 组做元数据交换；而 DCP 的计划交换是 pickled object 集合通信（`_DistWrapper.gather_object/broadcast_object/all_gather_object`），HCCL 只能用 CPU tensor all-gather 模拟。

实板现象（32 rank，step 900 的第 3 次存盘）：

```text
[Rank 2] Watchdog caught collective operation timeout:
  WorkHCCL(SeqNum=123027, OpType=ALLGATHER, NumelIn=64, NumelOut=2048,
           Timeout(ms)=900000) ran for 900272 ms before timing out.
[Rank 2] ... we are taking the entire process down.
terminate called after throwing an instance of 'std::runtime_error'
```

进程被 HCCL 看门狗 SIGABRT，`step-900` 只写出了 32 个 `*.distcp` 而**没有 `.metadata`**（DCP 最后才写元数据），因此该 checkpoint 不可用于恢复。前两次存盘（step 300/600）侥幸成功，说明这是 32 rank 下 HCCL pickled-object 集合通信的间歇性卡死问题。

`agentic_recipe.py` 因此在启动时（`DCP_OBJECT_GLOO=1`，默认开）安装一个最小 shim：把 `torch.distributed.checkpoint.save/load` 的 `process_group` 默认指向一个缓存的 gloo 组，与上游 async 路径的选择一致。可用 [`check_dcp_gloo.py`](check_dcp_gloo.py) 在 CPU 上做 2 rank 回归：

```bash
torchrun --nproc_per_node=2 --master-addr 127.0.0.1 --master-port 29921 \
  --rdzv-backend static --node-rank 0 --nnodes 1 check_dcp_gloo.py
# DCP_GLOO_SHIM_OK: 2 ranks, save/load over injected gloo group
```

### 6. 断点续训与 Hugging Face 权重导出

- **断点续训**：传入 `RESUME_DIR` 指向已有 checkpoint 目录（如 `$DUMP_FOLDER/checkpoint`）。`PackedTrajectoryDataLoader` 会严格校验 `sha256`、`plan_hash`、`dp_world_size`、`capacity`、`seed` 等元数据，不一致时直接报错防止静默错位。
- **权重导出**：默认配置开启 `last_save_in_hf=True` 与 `export_dtype="bfloat16"`，训练到达最后一步时自动在 `$DUMP_FOLDER/checkpoint/step-<N>` 导出 BF16 Hugging Face 权重（集合通信 watchdog 已放宽至 900 s，避免 rank0 导出 27B 权重时其他 rank 误超时）。

训练结束（`Training completed`）后，`agentic_recipe.py` 还会执行 `_finalize_hf_export()`，把"只有权重"的导出目录补成**可直接 `from_pretrained` / 直接起服务**的完整 HF 目录：

1. 用各分片 safetensors header 核算张量数据字节，与 `index.json` 的 `total_size` 对齐（注意该值不含 header，不能直接和文件大小比），确认 18 个 shard 齐全；
2. 从 `HF_ASSETS_PATH` 按需补齐基础目录中存在的推理/分词资产（候选共 13 项：`config.json`、`generation_config.json`、`tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`、`chat_template.jinja`、`special_tokens_map.json`、`preprocessor_config.json`、`video_preprocessor_config.json`、`crc32.txt`、`README.md`、`LICENSE`；Qwen3.8-27B 基座实有 12 项，连同 18 shards + 1 index 共 31 文件）；
3. **按实际文件重算 `crc32.txt`**（基座自带的那份有 3 条过期，不能原样拷）；
4. 删除分布式 HF writer 的 `sharded/` 中间产物（32 rank × 18 shard ≈ 52 GB，合并后冗余）；
5. 打印汇总并对"无 `mtp.*`"告警：

```text
[hf-export] finalized .../checkpoint/step-4221 : 31 files, 18 shards, 51.77 GiB,
            1199 tensors (15 mtp.*), assets_copied=[...], crc32_entries=8, staging_removed=True
```

开关：`HF_EXPORT_FINALIZE=0` 跳过补齐；`HF_EXPORT_CLEAN_SHARDED=0` 保留 `sharded/`。

校验（三件套 + 中间产物）：

```bash
ls $DUMP_FOLDER/checkpoint/step-<N> | wc -l                 # 31
ls $DUMP_FOLDER/checkpoint/step-<N>/*.safetensors | wc -l   # 18
ls -a $DUMP_FOLDER/checkpoint/step-<N> | grep -c '\.tmp'    # 0
test -d $DUMP_FOLDER/checkpoint/step-<N>/sharded && echo LEFTOVER || echo ok
```

> 导出目录与同 step 的 DCP 目录**同名**（`step-<N>`），所以外部 janitor 不能用 `grep -v -- '-hf-'` 之类的名字规则区分，必须按内容判据（含 `__N_0.distcp`/`.metadata` = DCP，含 `model.safetensors.index.json` = HF）。
>
> 实测（2026-11-26 起 3 epoch / 4,221 步那一轮）：`mtp.*` 15 个张量与基座**逐比特相同** —— 该轮只训练主干 + `lm_head`，MTP 头未参与训练。要用于投机解码且希望适配 SFT 分布，需把 `mtp` 纳入 loss/优化器。

---

## 训练配置与并行拓扑

| 参数 | 单机 256K | 双机 256K | 单机 64K 验证 |
| --- | --- | --- | --- |
| 配置名 | `qwen38_27b_agentic_256k` | `qwen38_27b_agentic_256k_dual_node` | `qwen38_27b_agentic_64k` |
| world size / CP / FSDP / TP | 16 / 8 / 2 / 1 | 32 / 8 / 4 / 1 | 16 / 8 / 2 / 1 |
| local batch / DP / grad_accum | 1 / 2 / 1 | 1 / 4 / 1 | 1 / 2 / 1 |
| global batch size | 2 | 4 | 2 |
| 序列长度 (`SEQ_LEN`) | 262,144 | 262,144 | 65,536 |
| `loss.num_chunks` | 32 | 32 | 8 |
| 装箱方式 | 确定性 FFD（按 `SEQ_LEN` 装箱，变长对齐 `pad_multiple=512`） | 确定性 FFD（按 `SEQ_LEN` 装箱，变长对齐 `pad_multiple=512`） | 确定性 FFD（按 `SEQ_LEN` 装箱，默认 `PAD_TO_CAPACITY=1` 补齐至 `SEQ_LEN` 便于稳态耗时对比） |
| GDN 内核 | FLA 0.6.0（`context_parallel=True, force_fp32=True`） | FLA 0.6.0（`context_parallel=True, force_fp32=True`） | FLA 0.6.0（`force_fp32=True`） |
| 全注意力 | `varlen_attention.asc_cp`（文档级隔离） | `varlen_attention.asc_cp`（文档级隔离） | `varlen_attention.asc_cp` |
| 优化器与学习率 | fused AdamW，`(0.9, 0.95)`，`eps=1e-8`，`wd=0.0`，`lr=1e-5`，`max_norm=1.0` | 同左 | 同左 |
| LR 调度 | 20 步 warmup + cosine 衰减至 `0.1×` | 同左 | 同左 |
| 显存优化 | `FullAC` + `VIRTUAL_OPTIMIZER=1` + `fsdp_reshard_after_forward=always` | 同左 | 同左 |
| 完整训练吞吐与收敛曲线 | 推荐使用双机 256K（单机支持 128K / 64K） | 实测（3 epoch / 4,221 步完结）：均值 76.1 s/step，54.82 GiB，MFU 54–69%，末步 loss 0.48717 / grad_norm 0.3819 | 16.87 s/step，49.48 GiB，MFU 31.1% |

### 32 Rank 数据分派说明（双机 CP8 × FSDP4）

- `rank = batch_idx * 8 + cp_idx`：node0 承载 `batch 0 (rank 0..7)` 与 `batch 1 (rank 8..15)`，node1 承载 `batch 2 (rank 16..23)` 与 `batch 3 (rank 24..31)`，**CP 通信不跨机**。
- `PackedTrajectoryDataLoader` 只看到 `dp_world_size=4`，每步产出 4 个不同的 256K pack；同 DP 组内 8 个 CP rank 读取同一 pack，随后由 TorchTitan 按序列维连续切成 8 段（每段最长 32,768 tokens），`inputs`/`labels`/`positions` 同步切分，并在 `loss_mesh = batch × cp` 上按 `global_valid_tokens` 加权聚合交叉熵损失。
