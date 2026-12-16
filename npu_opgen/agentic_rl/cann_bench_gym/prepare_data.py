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

"""Restore AscendC materials from packed single-turn JSONL; no Gym dependency."""
import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
import sys


SECTIONS = {"算子 desc": "desc.md", "标准 golden 代码": "golden.py",
            "算子 proto": "proto.yaml", "算子 cases": "cases.yaml"}
FENCE = re.compile(r"^(`{3,}|~{3,})[^\n]*$")
logger = logging.getLogger(__name__)


def description_from_prompt(prompt):
    """Read the four top-level blocks, preserving nested Markdown in desc.md."""
    files, pending, fence, body = {}, None, None, []
    for line in prompt.replace("\r\n", "\n").splitlines(keepends=True):
        text = line.rstrip("\n")
        if fence:
            closes = re.fullmatch(re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*", text)
            if not closes and pending:
                body.append(line)
            if not closes:
                continue
            if pending:
                files[SECTIONS[pending]] = "".join(body)
            pending, fence, body = None, None, []
            continue
        if pending:
            if not text.strip():
                continue
            match = FENCE.fullmatch(text)
            if not match:
                raise ValueError(f"Section {pending!r} needs a fenced block")
            fence = match[1]
            continue
        heading = re.fullmatch(r"### ([^\n]+?)[ \t]*", text)
        if heading and heading[1] in SECTIONS:
            pending = heading[1]
            if SECTIONS[pending] in files:
                raise ValueError(f"Duplicate question section: {pending}")
        elif match := FENCE.fullmatch(text):
            fence = match[1]  # Ignore instructions and one-shot implementations.
    if pending or set(files) != set(SECTIONS.values()) or not all(value.strip() for value in files.values()):
        raise ValueError("Missing, empty or unclosed task material sections")
    return files


def material_row(row):
    if not isinstance(row, dict) or not isinstance(row.get("input"), str):
        raise ValueError("Expected a single-turn row with string input")
    metadata, label = row.get("metadata", {}), row.get("label", {})
    if isinstance(label, str):
        label = json.loads(label)
    if not isinstance(metadata, dict) or not isinstance(label, dict):
        raise ValueError("label and metadata must be objects")
    names = {value for value in (metadata.get("op_name"), label.get("op_name"), label.get("op")) if value}
    if (
        len(names) != 1 or not isinstance(operator := next(iter(names)), str)
        or not re.fullmatch(r"[A-Za-z0-9_-]+", operator)
    ):
        raise ValueError("Missing, unsafe or conflicting operator identity")
    if any(value and value != "4string" for value in (label.get("format"), metadata.get("submission_format"))):
        raise ValueError("Expected a four-string single-turn question")
    materials = {"operator": operator, "description": description_from_prompt(row["input"])}
    for name in ("target", "task_id", "license"):
        values = {value for value in (row.get(name), metadata.get(name)) if value}
        if len(values) > 1 or any(not isinstance(value, str) for value in values):
            raise ValueError(f"Invalid or conflicting {name}")
        if values:
            materials[name] = values.pop()
    # A message-shaped identifier also works with Vime's multimodal processor
    # loader. It is not the Agent prompt and is never sent to the model.
    return {"input": [{"role": "user", "content": operator}], "metadata": {
        "ascendc_materials": materials, "source_metadata": metadata,
        "source_prompt_sha256": hashlib.sha256(row["input"].encode("utf-8")).hexdigest(),
    }}


def convert(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = material_row(json.loads(line))
        except (ValueError, TypeError) as error:
            raise ValueError(f"{Path(path).name}:{number}: {error}") from error
        row["metadata"]["source_line"] = number
        rows.append(row)
    if not rows:
        raise ValueError("Single-turn dataset is empty")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Packed single-turn JSONL")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("data") / "train.jsonl")
    args = parser.parse_args()
    try:
        rows = convert(args.input)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (ValueError, OSError) as error:
        parser.error(str(error))
    summary = {"rows": len(rows), "output": str(args.output)}
    logger.info("%s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    main()
