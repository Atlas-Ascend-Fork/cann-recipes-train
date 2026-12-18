# openPangu-training-system 低精度监督微调实践样例


## 概述

本样例针对moe_505B_A18B模型，基于[openPangu训练系统](https://gitcode.com/openpangu/openPangu-training-system)，在 512 卡 Ascend 950 上完成4K序列低精监督微调。

## 硬件要求
产品型号：Ascend 950DT 系列

最少卡数：512 张 A5

## 构建环境

1. 手动安装相关依赖。
安装[TorchNPU](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download?versionId=189&ids=bcc87fc38cd74df28cf5c415cf2aea75%2C202%2C216%2C3%2C108%2C1%2C&currentTab=0)，[torchvision](https://download.pytorch.org/whl/torchvision/)，[MindCluster](https://www.hiascend.com/document/detail/zh/mindcluster/72rc1/clustersched/dlug/mindiotft011.html)，omni-ops，hyper-multicore
```bash
# 下载并安装PyTorch框架
pip3 install torch-2.12.0+cpu-cp311-cp311-manylinux_2_28_aarch64.whl

# 下载并安装torch_npu插件
pip3 install torch_npu-2.12.0.post3-cp311-cp311-manylinux_2_28_aarch64.whl

# 下载并安装torchvision插件
pip3 install torchvision-0.27.0+cpu-cp311-cp311-manylinux_2_28_aarch64.whl

# 下载并安装mindio_ttp插件
pip3 install mindio_ttp-7.2rc1-py3-none-linux_aarch64.whl

# 下载并安装omni-ops插件
git clone -b v1.7.0 https://gitee.com/omniai/omni-ops.git
cd omni-ops/training/ascendc
bash build.sh --disable-check-compatible -c {chip_type} -p /usr/local/Ascend/cann-9.2.0
./output/CANN-omni_training_custom_ops--linux.<arch>.run --install-path=/usr/local/Ascend/ascend-toolkit/
source /usr/local/Ascend/ascend-toolkit/vendors/omni_training_custom_transformer/bin/set_env.bash
cd torch_ops_extension/
bash build_and_install.sh
pip install dist/omni_training_custom_ops-1.0-<python_version>-<python_version>-<arch>.whl
cd ../../../inference/ascendc/
bash build.sh --disable-check-compatible -c {chip_type} -p /usr/local/Ascend/cann-9.2.0
./output/CANN-omni_custom_ops--linux.<arch>.run --install-path=/usr/local/Ascend/ascend-toolkit/
source /usr/local/Ascend/ascend-toolkit/vendors/omni_custom_transformer/bin/set_env.bash
cd torch_ops_extension/
bash build_and_install.sh
pip install dist/omni_custom_ops-1.0-<python_version>-<python_version>-<arch>.whl
```

2. 源码准备
```bash
# 创建代码目录工程
cd /home
mkdir train_code
cd train_code

# 下载 openPangu-training-system
git clone https://gitcode.com/openpangu/openPangu-training-system.git openPangu-training-system
cd openPangu-training-system
git checkout openPangu_2.1_A5
pip install -r PanGu/requirements.txt
```

3. 下载并安装hyper-multicore插件
> 注意：hyper-multicore 需在 openPangu-training-system 克隆完成之后安装，因为它会被克隆到主仓库的 `hyper-multicore` 子目录下。
```bash
export PANGU_ROOT="/home/train_code/openPangu-training-system"
export HMC_ROOT="${PANGU_ROOT}/hyper-multicore"
git clone https://github.com/mindspore-ai/hyper-multicore.git "${HMC_ROOT}"
cd "${HMC_ROOT}"
git checkout --detach a80d1287547fe29190837329c12cbd6eebe854cd
python -m pip install -r requirements.txt -r requirements-build.txt
bash hyper_multicore/build.sh --soc-list {chip_type} --jobs 8
source "${HMC_ROOT}/build/native/payload/hyper_multicore/lib/set_env.bash"
export PYTHONPATH="${HMC_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PANGU_ROOT}"
```

## 模型权重准备
本样例使用的 openPangu-2.0-Flash 模型权重准备方法如下：

首先创建权重路径
```bash
mkdir -p ./tokenizer
```
下载[openPangu-2.0-Flash](https://ai.gitcode.com/ascend-tribe/openPangu-2.0-Flash/tree/main)中的special_tokens_map.json，tokenizer.json，tokenizer_config.json，tokenization_openpangu_v2.py文件到`./tokenizer`路径下

## 数据集准备
首先创建数据集路径
```bash
DATASET_NAME=sft
mkdir -p ./dataset
mkdir -p ./dataset/${DATASET_NAME}_sep
mkdir -p ./dataset/${DATASET_NAME}_packed
```

下载[Llama-Nemotron-Post-Training-Dataset](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset)到`./dataset`路径下
使用以下代码对数据集进行转换
```python
import os
import json
import argparse

DEFAULT_SYSTEM_PROMPT = "Provide helpful, accurate and safe answers."
THINK_PROMPTS = {"detailed thinking on", "detailed thinking off"}

def convert_file(input_file, output_file):
    total = valid = 0
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(input_file, encoding="utf-8") as source, open(output_file, "w", encoding="utf-8") as target:
        for line in source:
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                sample = json.loads(line)
                prompt = (sample.get("system_prompt") or "").strip()
                answer = sample.get("output")
                messages = sample.get("input")
                if not messages or not isinstance(answer, str) or not answer.strip():
                    raise ValueError("missing input messages or output")
                mode = "slow" if prompt.lower() == "detailed thinking on" else "fast"
                system = prompt if prompt.lower() not in THINK_PROMPTS else ""
                record = {
                    "meta_prompt": [system or DEFAULT_SYSTEM_PROMPT],
                    "data": [*messages, {"role": "assistant", "content": answer}],
                    "extra_info": {"think_mode": mode},
                }
            except (json.JSONDecodeError, ValueError, AttributeError, KeyError) as e:
                print(f"=====error:{total}====== Reason: {e}", line[:200])
                continue
            valid += 1
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"================ total: {total}, valid: {valid}, skipped: {total - valid} ================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert nvidia chat.jsonl to pangu meta_prompt format")
    parser.add_argument("--input", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                            "./dataset/Llama-Nemotron-Post-Training-Dataset/SFT/chat/chat.jsonl"),
                        help="Input chat.jsonl path")
    parser.add_argument("--output", type=str,
                        default=os.path.join(os.path.dirname(__file__),
                            "./dataset/Llama-Nemotron-Post-Training-Dataset/sample_json/chat_sample.jsonl"),
                        help="Output jsonl path")
    args = parser.parse_args()
    convert_file(args.input, args.output)
```
使用以下命令处理数据集
```shell
find "./dataset/Llama-Nemotron-Post-Training-Dataset/sample_json" -type f \( -name "*.jsonl" -o -name "*.json" \) -exec cat {} + > "./dataset/merged_data.jsonl"

python ./tools/process_data/filter_sft_jsonl.py --input ./dataset/merged_data.jsonl \
--output ./dataset/clean_merged_data.jsonl --shuffle true

mkdir -p ./dataset/${DATASET_NAME}_sep

python ./tools/process_data/preprocess_data_sft.py \
  --input ./dataset/clean_merged_data.jsonl \
  --tokenizer-name-or-path ./tokenizer \
  --output-prefix ./dataset/${DATASET_NAME}_sep/${DATASET_NAME} \
  --workers 5 \
  --log-interval 10000 \
  --tokenizer-type PretrainedFromHF \
  --handler-name PanguInstructionHandler \
  --seq-length 4096\
  --pack  \
  --process_num 40

mkdir -p ./dataset/${DATASET_NAME}_packed

python ./tools/process_data/merge_datasets.py \
    --input ./dataset/${DATASET_NAME}_sep/ \
    --output-prefix  ./dataset/${DATASET_NAME}_packed/${DATASET_NAME}_packed
```

## sft执行
```shell
cd /home/train_code/openPangu-training-system
# 请根据实际路径进行替换，当前支持A5的商发cann包暂时未发布，发布后安装即可
# 将 `CANN_ROOT` 和 `NNAL_ROOT` 设为实际安装目录，
source "${CANN_ROOT}/set_env.sh"
source "${NNAL_ROOT}/atb/set_env.sh"
source "${CANN_ROOT}/opp/vendors/omni_training_custom_transformer/bin/set_env.bash"
source "${CANN_ROOT}/opp/vendors/omni_custom_transformer/bin/set_env.bash"
export TORCH_NPU_DEVICE_CAPABILITY=8.0 

# 示例执 moe_505B_A18B 监督微调
python ./launch.py --device=C --model=moe_505B_A18B --sequence-lens=4K --data-url=/home/train_code/openPangu-training-system/dataset/sft_packed  --tokenizer-model=/home/train_code/openPangu-training-system/tokenizer --moe-use-megamoe
```
