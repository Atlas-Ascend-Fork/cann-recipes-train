# Multi-node reinforcement learning examples for openPangu 92B and 505B

[中文](README.md) | English

These examples use GSPO on Ascend 910C (A3) clusters with 16 dies per node.
Check out the `release_1.8.0` branch of openPangu-RL-system and select the
configuration that matches your cluster size.

| Model | Training example | Nodes | Total dies | Configuration |
| --- | --- | --- | --- | --- |
| 92B | [General (training-inference consistency)][92b] | 6 | 96 | [config.yaml][96die] |
| 92B | [General (training-inference consistency)][92b] | 12 | 192 | [config_192die.yaml][192die] |
| 505B | [General][505b] | 32 | 512 | [config.yaml][512die] |

See [Dataset preparation][data] for the sample format and reward routing.
The [multi-node deployment guide][deploy] covers prerequisites, launch steps,
verification and known limitations.

[92b]: https://gitcode.com/openpangu/openPangu-RL-system/tree/release_1.8.0/tests/system_tests/e2e/pangu92b/merge_training/general_timely_strong_consistency
[505b]: https://gitcode.com/openpangu/openPangu-RL-system/tree/release_1.8.0/tests/system_tests/e2e/pangu_505b/merge_training/general_timely
[96die]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/tests/system_tests/e2e/pangu92b/merge_training/general_timely_strong_consistency/config.yaml
[192die]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/tests/system_tests/e2e/pangu92b/merge_training/general_timely_strong_consistency/config_192die.yaml
[512die]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/tests/system_tests/e2e/pangu_505b/merge_training/general_timely/config.yaml
[data]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/docs/en/dataset.md
[deploy]: https://gitcode.com/openpangu/openPangu-RL-system/blob/release_1.8.0/docs/en/deploy.md
