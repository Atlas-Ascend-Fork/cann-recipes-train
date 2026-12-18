# openPangu-training-system Low-Precision Supervised Fine-Tuning Practice Sample


## Overview

This sample targets the moe_505B_A18B model and completes 4K-sequence low-precision supervised fine-tuning on 512 Ascend 950 cards, based on the [openPangu training system](https://gitcode.com/openpangu/openPangu-training-system).

## Hardware Requirements
Product model: Ascend 950DT series

Minimum number of cards: 512 A5 cards

## Building the Environment

1. Manually install the required dependencies.
Install [TorchNPU](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download?versionId=189&ids=bcc87fc38cd74df28cf5c415cf2aea75%2C202%2C216%2C3%2C108%2C1%2C&currentTab=0), [torchvision](https://download.pytorch.org/whl/torchvision/), [MindCluster](https://www.hiascend.com/document/detail/zh/mindcluster/72rc1/clustersched/dlug/mindiotft011.html), omni-ops, and hyper-multicore
```bash
# Download and install the PyTorch framework
pip3 install torch-2.12.0+cpu-cp311-cp311-manylinux_2_28_aarch64.whl

# Download and install the torch_npu plugin
pip3 install torch_npu-2.12.0.post3-cp311-cp311-manylinux_2_28_aarch64.whl

# Download and install the torchvision plugin
pip3 install torchvision-0.27.0+cpu-cp311-cp311-manylinux_2_28_aarch64.whl

# Download and install the mindio_ttp plugin
pip3 install mindio_ttp-7.2rc1-py3-none-linux_aarch64.whl

# Download and install the omni-ops plugin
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

2. Prepare the source code
```bash
# Create the code directory structure
cd /home
mkdir train_code
cd train_code

# Download openPangu-training-system
git clone https://gitcode.com/openpangu/openPangu-training-system.git openPangu-training-system
cd openPangu-training-system
git checkout openPangu_2.1_A5
pip install -r PanGu/requirements.txt
```

3. Download and install the hyper-multicore plugin
> Note: hyper-multicore must be installed after openPangu-training-system has been cloned, because it is cloned into the `hyper-multicore` subdirectory of the main repository.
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

## Preparing Model Weights
The openPangu-2.0-Flash model weights used in this sample are prepared as follows:

First, create the weights directory
```bash
mkdir -p ./tokenizer
```
Download special_tokens_map.json, tokenizer.json, tokenizer_config.json, and tokenization_openpangu_v2.py from [openPangu-2.0-Flash](https://ai.gitcode.com/ascend-tribe/openPangu-2.0-Flash) into the `./tokenizer` directory, with the commit pinned to avoid tokenizer behavior changes caused by upstream updates (replace `{commit}` with the actual commit hash used):
```bash
git clone https://ai.gitcode.com/ascend-tribe/openPangu-2.0-Flash.git
cd openPangu-2.0-Flash
git checkout {commit}
mkdir -p ../tokenizer
cp special_tokens_map.json tokenizer.json tokenizer_config.json tokenization_openpangu_v2.py ../tokenizer/
cd ..
```

## Preparing the Dataset
First, create the dataset directories
```bash
DATASET_NAME=sft
mkdir -p ./dataset
mkdir -p ./dataset/${DATASET_NAME}_sep
mkdir -p ./dataset/${DATASET_NAME}_packed
```

Download the [Llama-Nemotron-Post-Training-Dataset](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset) into the `./dataset` directory.
Use the following code to convert the dataset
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
Process the dataset with the following commands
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

## Running SFT
```shell
cd /home/train_code/openPangu-training-system
# Replace with your actual paths. The commercial CANN package supporting A5 has not been released yet; install it once it is released.
# Set `CANN_ROOT` and `NNAL_ROOT` to the actual installation directories.
source "${CANN_ROOT}/set_env.sh"
source "${NNAL_ROOT}/atb/set_env.sh"
source "${CANN_ROOT}/opp/vendors/omni_training_custom_transformer/bin/set_env.bash"
source "${CANN_ROOT}/opp/vendors/omni_custom_transformer/bin/set_env.bash"
export TORCH_NPU_DEVICE_CAPABILITY=8.0 

# Example: run moe_505B_A18B supervised fine-tuning
python ./launch.py --device=C --model=moe_505B_A18B --sequence-lens=4K --data-url=/home/train_code/openPangu-training-system/dataset/sft_packed  --tokenizer-model=/home/train_code/openPangu-training-system/tokenizer --moe-use-megamoe
```
