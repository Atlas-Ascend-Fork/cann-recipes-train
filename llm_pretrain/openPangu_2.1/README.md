# openPangu-training-system 低精度训练实践样例

中文 | [English](README_EN.md)

以下样例可实现 openPangu-training-system 在昇腾 950（A5）上进行低精度训练，每节点 8 die。
请检出 openPangu-training-system 的 `openPangu_2.1_A5` 分支，按集群规模选择配置。

| 模型   | 节点数 | 总规模     | 训练配置 |
|------|----|---------|------|
| 15B  | 8  | 64 die  | [config.yaml][15B_yaml] |
| 505B | 64 | 512 die | [config.yaml][505B_yaml] |

[安装指南][安装指南]介绍如何快速搭建openPangu-training-system训练环境。
[快速入门][快速入门]介绍tokenizer获取方法和数据集格式的转换。

[15B_yaml]: https://gitcode.com/openpangu/openPangu-training-system/tree/openPangu_2.1_A5/config/llm/moe_15B_A2B
[505B_yaml]: https://gitcode.com/openpangu/openPangu-training-system/tree/openPangu_2.1_A5/config/llm/moe_505B_A18B
[快速入门]: https://gitcode.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/zh/user_guide/quickstart.md
[安装指南]: https://gitcode.com/openpangu/openPangu-training-system/blob/openPangu_2.1_A5/docs/zh/installation/install_guide.md
