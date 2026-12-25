# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Single Markdown source for both API help representations."""

from markdown_it import MarkdownIt

HELP = """# 评测服务接口文档

## 提交与预检

使用 UTF-8 的单个 `.txt` 文件。四个顶层字符串变量为
`kernel_src`、`launch_h_src`、`plugin_src`、`cmake_src`。
算子名取自 `cann_bench` 的注册语句。文件名仅作为提交记录的标签。

| 接口 | 请求 | 返回 |
| --- | --- | --- |
| `POST /api/v1/precheck` | multipart 的 `files` | 静态校验结论及违规证据。 |
| `POST /api/v1/submit` | multipart 的 `files`，可选 `alias` | HTTP 202 和单元素 `jobs`，元素含 `job_id`。 |
| `GET /api/v1/jobs/{job_id}` | 路径参数 `job_id` | 状态、阶段及布尔字段 `terminal`。 |
| `GET /api/v1/jobs/{job_id}/result` | 等待 `terminal=true` 后请求 | `{job, result}`，单算子在 `result.ops[0]`。 |
| `DELETE /api/v1/jobs/{job_id}` | 路径参数 `job_id` | 停止未完成的任务，返回 `{"deleted": "<job_id>"}`。 |

```bash
curl -F 'files=@operator.txt' -F 'alias=experiment-a' http://127.0.0.1:8000/api/v1/submit
```

语法错误、不支持的算子、反作弊命中、构建失败和中断都进入任务历史。
完成的任务和取消记录按部署方的磁盘保留策略保存。

## 任务阶段与结果

`queued`、`precheck`、`compiling`、`waiting_device`、`evaluating` 为活动阶段。
完成、取消和重启中断都会使 `terminal` 变为 `true`。
未终结时查询结果返回 HTTP 409。找不到任务返回 HTTP 404。

| 字段 | 含义 |
| --- | --- |
| `verdict` | 算子评测结论。 |
| `compiled` | 编译成功为 true，失败为 false，无编译判定为 null。 |
| `score` | 正式总分范围 0–120，无分值时为 null。 |
| `performance_score` | 正式性能分，无有效性能分时为 null。 |
| `speedup` | 平均加速比，缺测为 null。 |
| `cases` | 通过数、有效用例数、跳过数和连坐数。 |
| `case_details` | 逐例精度、耗时、性能分及加速比。 |
| `violations` | 静态或运行时反作弊命中的规则和证据。 |
| `raw` | 正式评测器原始报告，位于 `result` 顶层。 |
| `kernel_details` | 分算子的原始 profiler CSV 路径、下载链接与字节数。 |

## 日志与报告

- `GET /download/{job_id}/logs/compile.log` 下载构建及安装日志。
- `GET /download/{job_id}/logs/evaluate.log` 下载正式评测日志。
- `GET /api/v1/jobs/{job_id}/artifacts` 列出控制端确认发布的产物。
- `GET /api/v1/jobs/{job_id}/harness-report` 获取与本任务匹配的正式报告。
- `GET /download/{job_id}/{path}` 下载产物列表中的原始报告或 profiler 文件。
- `GET /api/v1/experiments/compare?left=experiment-a&right=experiment-b` 按算子比较最近一次终结结果。

固定评测器在测量进程内加载提交扩展。部署方负责隔离，报告与 profiler 依赖该进程的信任边界。

网页入口为 [任务历史](/jobs)、[实验对比](/experiments/compare)、[网页提交](/upload) 和 [HTML 帮助](/help)。
首页 `/` 与 [网页提交](/upload) 使用与 `POST /api/v1/submit` 相同的文件和实验标识，共用提交、校验与调度逻辑。
"""

_MARKDOWN = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")


def _table_open(tokens, index, options, env):
    return '<div class="table-scroll">' + _MARKDOWN.renderer.renderToken(tokens, index, options, env)


def _table_close(tokens, index, options, env):
    return _MARKDOWN.renderer.renderToken(tokens, index, options, env) + "</div>"


_MARKDOWN.renderer.rules["table_open"] = _table_open
_MARKDOWN.renderer.rules["table_close"] = _table_close


def render_help(markdown: str = HELP) -> dict:
    tokens = _MARKDOWN.parse(markdown)
    title = "接口文档"
    if tokens and tokens[0].type == "heading_open" and tokens[0].tag == "h1":
        title = tokens[1].content
        tokens = tokens[3:]
    toc = []
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            anchor = f"sec-{index}"
            token.attrSet("id", anchor)
            if token.tag == "h2":
                toc.append({"anchor": anchor, "title": tokens[index + 1].content})
    return {"html": _MARKDOWN.renderer.render(tokens, _MARKDOWN.options, {}), "title": title, "toc": toc}
