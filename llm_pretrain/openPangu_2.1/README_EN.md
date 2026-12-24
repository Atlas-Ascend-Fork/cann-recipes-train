# openPangu-training-system Low-Precision Training Practice Sample

[中文](README.md) | English

The following samples demonstrate low-precision training with openPangu-training-system on Ascend 950 (A5), with 8 dies per node.
Please check out the `openPangu_2.1_A5` branch of openPangu-training-system and select the configuration according to your cluster size.

| Model  | Nodes | Total Scale | Training Configuration |
|-------|-------|------------|------|
| 15B   | 8     | 64 dies    | [config.yaml][15B_yaml] |
| 505B  | 64    | 512 dies   | [config.yaml][505B_yaml] |

[Installation Guide][installation] describes how to quickly set up the openPangu-training-system training environment.
[Quick Start][quickstart] describes how to obtain the tokenizer and convert dataset formats.

[15B_yaml]: https://gitcode.com/openpangu/openPangu-training-system/tree/openPangu_2.1_A5/config/llm/moe_15B_A2B
[505B_yaml]: https://gitcode.com/openpangu/openPangu-training-system/tree/openPangu_2.1_A5/config/llm/moe_505B_A18B
[quickstart]: https://gitcode.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/en/user_guide/quickstart.md
[installation]: https://gitcode.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/en/installation/install_guide.md
