# 版本发布与分支状态

本文档维护 `cann-recipes-train` 各版本线的 release 分支状态、支持范围和生命周期。具体版本的变更内容请参阅对应的 [release note](./v0.1.0.md)。

## 当前分支状态


| 版本线 | Release 分支 | 状态 | 支持范围 | EOL 日期 | Release note |
|---|---|---|---|---|---|
| v0.1.x | `release/v0.1.0` | Maintained | 首个 CANN/NPU 训练基线 | `<待定>` | [v0.1.0](./v0.1.0.md) |

## 状态定义

| 状态 | 含义 | 修复范围 | CI 与发布 |
|---|---|---|---|
| **Planned** | 版本方案已定义但尚未正式发布 | 不适用 | 不承诺 release CI |
| **Maintained** | 项目方正式维护的版本线 | 回归、阻断性、安全、构建和文档修复；必要时 backport | 有 release CI 和 patch/post 版本发布承诺 |
| **EOL** | 版本生命周期结束 | 不再接受常规修改；严重安全问题是否处理需单独评估 | 不再运行常规 CI，不再发布新版本 |

## 维护规则

- 维护最新的一个稳定版本，共 1 条 `release/vX.Y.Z` 版本线；
- 新功能、架构调整和不兼容依赖升级只进入 `master`，通过新的 release 分支发布；
- release 分支只修复该版本已声明支持场景中的问题；修复通常先合入 `master`，再 backport 到适用的 release 分支；
- 进入 EOL 状态时，应更新本表、对应 release note 和 README 中的版本支持说明；
- EOL 版本保留 tag、release-lock.yaml、镜像 digest 和历史 release note，保证历史版本可复现；
- 状态变更应记录日期、变更原因和替代版本。

## 状态变更记录

| 日期 | 版本线 | 原状态 | 新状态 | 原因 | 替代版本 |
|---|---|---|---|---|---|
| 2026/11/16 | v0.1.0 | Planned | `<Maintained>` | 首次正式发布 | |
