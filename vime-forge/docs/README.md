# Building the Documentation

Source files live in [`docs/en/`](en/index.md) and [`docs/zh/`](zh/index.md). The English overview links to the detailed Chinese guides. Add new pages to the matching category's `index.md`.

Task guides live alongside their scripts in [`examples/`](../examples/README.md). Edit those files directly. Put shared documentation images in `docs/_static/images/`.

## Install Dependencies

Run from the `vime-forge` directory:

```bash
sudo apt-get update
sudo apt-get install -y pandoc
python3 -m venv .venv-docs
.venv-docs/bin/python -m pip install -r docs/requirements.txt
```

The build script uses `sphinx-build` from your current environment. If it is unavailable, the script uses `.venv-docs/bin/sphinx-build`.

## Build and Preview

Build both languages and preview them from a common landing page:

```bash
bash docs/build_all.sh
bash docs/serve.sh all
```

Open `http://localhost:8000`. The build writes to `docs/build/en/` and `docs/build/zh/`. Set `PORT` to change the preview port. Use the dual-language preview to follow links between English and Chinese pages.

To build and preview one language:

```bash
bash docs/build.sh en
bash docs/serve.sh en
# Use zh for Chinese.
```

For strict validation, pass Sphinx options through the build script:

```bash
bash docs/build.sh en -W --keep-going
bash docs/build.sh zh -W --keep-going
```

---

中文指南位于 [`docs/zh/`](zh/index.md)，英文导览位于 [`docs/en/`](en/index.md)。新增页面时请更新对应分类的 `index.md`。示例教程和启动脚本一起维护在 [`examples/`](../examples/README.md)。

从 `vime-forge` 目录按上面的命令安装依赖，运行 `bash docs/build_all.sh` 和 `bash docs/serve.sh all`，即可预览双语文档。单独构建中文用 `bash docs/build.sh zh`，严格检查可追加 `-W --keep-going`。
