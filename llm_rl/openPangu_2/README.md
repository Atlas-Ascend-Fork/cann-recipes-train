# openPangu 92B / 505B 多机强化学习样例

中文 | [English](README_EN.md)

以下样例使用 GSPO 算法在昇腾 910C（A3）上训练，每节点 16 die。
请检出 openPangu-RL-system 的 `release_1.8.0` 分支，按集群规模选择配置。

| 模型 | 训练样例 | 节点数 | 总规模 | 训练配置 |
| --- | --- | --- | --- | --- |
| 92B | [General 训推一致][92b] | 6 | 96 die | [config.yaml][96die] |
| 92B | [General 训推一致][92b] | 12 | 192 die | [config_192die.yaml][192die] |
| 505B | [General][505b] | 32 | 512 die | [config.yaml][512die] |

[数据集准备][data]介绍样本格式和评分路由。
[多机训练部署][deploy]说明环境依赖、启动步骤、结果检查和已知限制。

[92b]: https://gitcode.com/openpangu/openPangu-RL-system/tree/release_1.8.0/tests/system_tests/e2e/pangu92b/merge_training/general_timely_strong_consistency
[505b]: https://gitcode.com/openpangu/openPangu-RL-system/tree/release_1.8.0/tests/system_tests/e2e/pangu_505b/merge_training/general_timely
[96die]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/tests/system_tests/e2e/pangu92b/merge_training/general_timely_strong_consistency/config.yaml
[192die]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/tests/system_tests/e2e/pangu92b/merge_training/general_timely_strong_consistency/config_192die.yaml
[512die]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/tests/system_tests/e2e/pangu_505b/merge_training/general_timely/config.yaml
[data]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/docs/zh-CN/dataset.md
[deploy]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/docs/zh-CN/deploy.md
