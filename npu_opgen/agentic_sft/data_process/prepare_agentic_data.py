#!/usr/bin/env python3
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
"""Offline tokenizer and loss-mask builder for Ascend C Agentic SFT JSONL datasets.

Converts message-level trajectory JSONL files collected by cannbot-corpus
using the frozen Qwen3.8-27B chat template and character-level supervision spans into:
  1. A single merged tokenized JSONL file with unshifted `input_ids` and `labels`
     (`-100` for masked tokens, including excluded failed tool calls).
  2. A companion `.index.json` byte-offset index with SHA-256 checksums and FFD
     packing previews for deterministic, low-RAM loading in TorchTitan-NPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO

LOGGER = logging.getLogger(__name__)
IGNORE_INDEX = -100
DEFAULT_MODEL = "Qwen/Qwen3.8-27B"
DEFAULT_TEMPLATE_KWARGS: dict[str, Any] = {
    "enable_thinking": True,
    "preserve_thinking": True,
    "reasoning_effort": "xhigh",
}


@dataclass(frozen=True, slots=True)
class _WorkerConfig:
    tokenizer_path: str
    model: str
    template_kwargs: dict[str, Any]
    model_files_sha256: dict[str, str] | None
    effective_tokenizer_backend: dict[str, Any] | None
    verify_model_files: bool
    max_tokens: int
    overlength_policy: str
    skip_sha_check: bool


@dataclass(slots=True)
class PrepareConfig:
    inputs: list[Path]
    tokenizer_path: Path
    output_jsonl: Path | None
    manifest_path: Path | None = None
    max_tokens: int = 262144
    overlength_policy: str = "drop"
    workers: int = 1
    dedupe_by_id: bool = False
    verify_model_files: bool = True
    skip_sha_check: bool = False
    verify_only: bool = False
    limit: int | None = None


@dataclass(slots=True)
class _CollectionStats:
    dropped_overlength: list[dict[str, Any]] = field(default_factory=list)
    dropped_no_supervision: list[str] = field(default_factory=list)
    truncated_records: int = 0
    total_tokens_in: int = 0
    total_supervised_in: int = 0
    total_tokens_out: int = 0
    total_supervised_out: int = 0
    index_entries: list[dict[str, Any]] = field(default_factory=list)
    offset: int = 0


_WORKER_ENCODER: MessageEncoder | None = None
_WORKER_CONFIG: _WorkerConfig | None = None


def _normalize_assistant_message(message: dict[str, Any]) -> None:
    reason = message.pop("reasoning", None)
    if isinstance(message.get("reasoning_content"), str):
        return
    content = message.get("content")
    if isinstance(content, str) and "</think>" in content:
        reason, content = content.split("</think>", 1)
        reason = reason.split("<think>")[-1].strip("\n")
        message["content"] = content.lstrip("\n")
    message["reasoning_content"] = reason or ""


def _normalize_tool_calls(message: dict[str, Any]) -> None:
    for call in message.get("tool_calls") or []:
        call.pop("_supervise", None)
        func = call.get("function") or {}
        if isinstance(func.get("arguments"), str):
            func["arguments"] = json.loads(func["arguments"])


def _normalize_messages(raw_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages = copy.deepcopy(raw_messages)
    for message in messages:
        if message.get("role") == "assistant":
            _normalize_assistant_message(message)
        _normalize_tool_calls(message)
    return messages


def _validate_target_spans(row: dict[str, Any], text: str) -> list[dict[str, Any]]:
    spans = row["target_char_spans"]
    target_indices = row.get("target_message_indices")
    if target_indices is not None and [s["message_index"] for s in spans] != target_indices:
        raise ValueError(f"Record {row.get('id')}: target_char_spans != target_message_indices")

    msg_mask = row.get("message_loss_mask")
    if msg_mask is not None and target_indices is not None:
        masked_indices = [idx for idx, flag in enumerate(msg_mask) if flag]
        if masked_indices != target_indices:
            raise ValueError(
                f"Record {row.get('id')}: message_loss_mask disagrees with target_message_indices"
            )

    header, end = "<|im_start|>assistant\n", "<|im_end|>\n"
    for span in spans:
        header_start = span["start"] - len(header)
        end_start = span["end"] - len(end)
        if text[header_start:span["start"]] != header:
            raise ValueError(f"Record {row.get('id')}: assistant header mismatch at span {span}")
        if text[end_start:span["end"]] != end:
            raise ValueError(f"Record {row.get('id')}: assistant end mismatch at span {span}")
    return spans


def _verify_encoded_counts(row: dict[str, Any], total_tokens: int, supervised_tokens: int) -> None:
    expected_tokens = row.get("num_tokens")
    expected_supervised = row.get("num_supervised_tokens")
    if expected_tokens is not None and total_tokens != expected_tokens:
        raise ValueError(
            f"Record {row.get('id')}: token count mismatch ({total_tokens} != {expected_tokens})"
        )
    if expected_supervised is not None and supervised_tokens != expected_supervised:
        raise ValueError(
            f"Record {row.get('id')}: supervised token count mismatch "
            f"({supervised_tokens} != {expected_supervised})"
        )


def _verify_model_assets(path: Path, model_files_sha256: dict[str, str]) -> None:
    for name, expected in model_files_sha256.items():
        file_path = path / name
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing required tokenizer asset: {file_path}")
        actual = hashlib.sha256(file_path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(
                f"Tokenizer/model asset SHA-256 mismatch for {name}: "
                f"expected {expected}, got {actual}"
            )


class MessageEncoder:
    """Reconstruct frozen token IDs and unshifted assistant-only labels from message JSONL."""

    def __init__(
        self,
        tokenizer_path: str | Path,
        *,
        model: str = DEFAULT_MODEL,
        template_kwargs: dict[str, Any] | None = None,
        model_files_sha256: dict[str, str] | None = None,
        effective_tokenizer_backend: dict[str, Any] | None = None,
        verify_model_files: bool = True,
    ) -> None:
        import numpy as np
        from transformers import PreTrainedTokenizerFast

        if not tokenizer_path:
            raise ValueError("tokenizer_path must point to a local Qwen3.8-27B directory")
        self.np = np
        path = Path(tokenizer_path)
        if not path.is_dir():
            raise FileNotFoundError(f"Tokenizer directory does not exist: {path}")

        if verify_model_files and model_files_sha256:
            _verify_model_assets(path, model_files_sha256)

        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
        if effective_tokenizer_backend:
            self._apply_tokenizer_backend(effective_tokenizer_backend)

        self.tokenizer.model_max_length = 10**9
        self.options = dict(template_kwargs or DEFAULT_TEMPLATE_KWARGS)
        self.model = model

    def __call__(
        self,
        row: dict[str, Any],
        *,
        verify_canonical_sha256: bool = True,
    ) -> dict[str, Any]:
        np = self.np
        text = self._render_and_verify_text(row, verify_canonical_sha256)
        spans = _validate_target_spans(row, text)
        encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_attention_mask=False,
        )
        ids = np.asarray(encoded["input_ids"], dtype=np.int64)
        offsets = np.asarray(encoded["offset_mapping"], dtype=np.int64)
        valid = self._compute_supervision_mask(row, spans, offsets)
        supervised_count = int(valid.sum())
        _verify_encoded_counts(row, len(ids), supervised_count)

        labels = np.where(valid, ids, IGNORE_INDEX)
        return {
            "id": row["id"],
            "model": self.model,
            "input_ids": ids.tolist(),
            "labels": labels.tolist(),
            "num_tokens": int(len(ids)),
            "num_supervised_tokens": supervised_count,
        }

    def _render_and_verify_text(self, row: dict[str, Any], verify_canonical_sha256: bool) -> str:
        row_model = row.get("model")
        if row_model and row_model != self.model:
            raise ValueError(
                f"Record {row.get('id')} model {row_model!r} differs from manifest {self.model!r}"
            )
        messages = _normalize_messages(row["messages"])
        text = self.tokenizer.apply_chat_template(
            messages,
            tools=row.get("tools"),
            tokenize=False,
            add_generation_prompt=False,
            **self.options,
        )
        if verify_canonical_sha256 and row.get("canonical_sha256"):
            actual_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if actual_sha != row["canonical_sha256"]:
                raise ValueError(
                    f"Record {row.get('id')}: canonical_sha256 mismatch "
                    f"(expected {row['canonical_sha256']}, got {actual_sha})"
                )
        return text

    def _apply_tokenizer_backend(self, effective_tokenizer_backend: dict[str, Any]) -> None:
        from tokenizers import Tokenizer

        allowed = {"pre_tokenizer", "post_processor", "normalizer", "decoder"}
        if not set(effective_tokenizer_backend) <= allowed:
            raise ValueError("Unsupported keys in effective_tokenizer_backend")
        backend = json.loads(self.tokenizer.backend_tokenizer.to_str())
        backend.update(effective_tokenizer_backend)
        setattr(self.tokenizer, "_tokenizer", Tokenizer.from_str(json.dumps(backend)))

    def _compute_supervision_mask(
        self,
        row: dict[str, Any],
        spans: list[dict[str, Any]],
        offsets: Any,
    ) -> Any:
        np = self.np
        starts = np.asarray([s["start"] for s in spans], dtype=np.int64)
        ends = np.asarray([s["end"] for s in spans], dtype=np.int64)
        owner = np.searchsorted(starts, offsets[:, 0], side="right") - 1
        valid = (
            (owner >= 0)
            & (offsets[:, 1] > offsets[:, 0])
            & (offsets[:, 1] <= ends[np.maximum(owner, 0)])
        )

        excluded = row.get("excluded_tool_call_spans") or []
        if excluded:
            by_message = {s["message_index"]: s for s in spans}
            previous_end = 0
            for span in excluded:
                parent = by_message[span["message_index"]]
                if (
                    not parent["start"] <= span["start"] < span["end"] <= parent["end"]
                    or span["start"] < previous_end
                ):
                    raise ValueError(
                        f"Record {row.get('id')}: invalid excluded_tool_call_span {span}"
                    )
                previous_end = span["end"]
            excluded_starts = np.asarray([s["start"] for s in excluded], dtype=np.int64)
            excluded_ends = np.asarray([s["end"] for s in excluded], dtype=np.int64)
            blocked = np.searchsorted(excluded_ends, offsets[:, 0], side="right")
            valid &= (blocked >= len(excluded)) | (
                offsets[:, 1] <= excluded_starts[np.minimum(blocked, len(excluded) - 1)]
            )

        counts = np.bincount(owner[valid], minlength=len(spans))
        if not np.all(counts > 0):
            raise ValueError(f"Record {row.get('id')}: one or more target spans have 0 tokens")
        return valid


def make_ffd_plan(lengths: list[int], capacity: int) -> list[list[int]]:
    """Deterministic First-Fit-Decreasing bin packing matching runtime loader order."""

    packs: list[list[int]] = []
    used: list[int] = []
    for idx in sorted(range(len(lengths)), key=lambda pos: (-lengths[pos], pos)):
        item_len = lengths[idx]
        if item_len > capacity:
            raise ValueError(f"Record index {idx} has {item_len} tokens > capacity {capacity}")
        target_bin = next(
            (pos for pos, occupied in enumerate(used) if occupied + item_len <= capacity),
            None,
        )
        if target_bin is None:
            packs.append([idx])
            used.append(item_len)
        else:
            packs[target_bin].append(idx)
            used[target_bin] += item_len
    return packs


def load_manifest(manifest_path: Path | None, inputs: list[Path]) -> dict[str, Any]:
    """Load dataset manifest explicitly or auto-discover adjacent `qwen3.8-27b.index.json`."""

    candidate = manifest_path
    if candidate is None:
        for src in inputs:
            sibling = src.with_suffix(".index.json")
            if sibling.is_file():
                candidate = sibling
                break
            shared = src.parent / "qwen3.8-27b.index.json"
            if shared.is_file():
                candidate = shared
                break
    if candidate is None:
        return {}
    return json.loads(candidate.read_text(encoding="utf-8"))


def _init_worker(worker_cfg: _WorkerConfig) -> None:
    global _WORKER_ENCODER, _WORKER_CONFIG
    _WORKER_ENCODER = MessageEncoder(
        worker_cfg.tokenizer_path,
        model=worker_cfg.model,
        template_kwargs=worker_cfg.template_kwargs,
        model_files_sha256=worker_cfg.model_files_sha256,
        effective_tokenizer_backend=worker_cfg.effective_tokenizer_backend,
        verify_model_files=worker_cfg.verify_model_files,
    )
    _WORKER_CONFIG = worker_cfg


def _encode_raw_line(raw_line: str) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
    if _WORKER_ENCODER is None or _WORKER_CONFIG is None:
        raise RuntimeError("Worker encoder has not been initialized")

    row = json.loads(raw_line)
    record_id = row["id"]
    if "input_ids" in row and "labels" in row:
        encoded = {
            "id": record_id,
            "model": row.get("model", _WORKER_ENCODER.model),
            "input_ids": row["input_ids"],
            "labels": row["labels"],
            "num_tokens": len(row["input_ids"]),
            "num_supervised_tokens": sum(1 for x in row["labels"] if x != IGNORE_INDEX),
        }
    else:
        encoded = _WORKER_ENCODER(row, verify_canonical_sha256=not _WORKER_CONFIG.skip_sha_check)

    orig_tokens = encoded["num_tokens"]
    orig_supervised = encoded["num_supervised_tokens"]
    meta = {
        "id": record_id,
        "orig_tokens": orig_tokens,
        "orig_supervised": orig_supervised,
        "truncated": False,
    }

    max_tokens = _WORKER_CONFIG.max_tokens
    policy = _WORKER_CONFIG.overlength_policy
    if orig_tokens > max_tokens:
        if policy == "error":
            raise ValueError(
                f"Record {record_id} has {orig_tokens} tokens > max_tokens={max_tokens}"
            )
        if policy == "drop":
            return "dropped_overlength", None, meta
        if policy == "truncate":
            encoded["input_ids"] = encoded["input_ids"][:max_tokens]
            encoded["labels"] = encoded["labels"][:max_tokens]
            encoded["num_tokens"] = len(encoded["input_ids"])
            encoded["num_supervised_tokens"] = sum(
                1 for x in encoded["labels"] if x != IGNORE_INDEX
            )
            meta["truncated"] = True
            if encoded["num_supervised_tokens"] == 0:
                return "dropped_no_supervision", None, meta

    return "ok", encoded, meta


def _is_duplicate_record(stripped: str, seen_ids: set[str], deduped: list[str]) -> bool:
    rec_id = json.loads(stripped)["id"]
    if rec_id in seen_ids:
        deduped.append(rec_id)
        return True
    seen_ids.add(rec_id)
    return False


def _read_file_lines(
    path: Path,
    seen_ids: set[str],
    dedupe_by_id: bool,
    remaining: int | None,
) -> tuple[list[str], list[str]]:
    file_lines: list[str] = []
    deduped: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            stripped = raw.strip()
            if not stripped:
                continue
            if dedupe_by_id and _is_duplicate_record(stripped, seen_ids, deduped):
                continue
            file_lines.append(stripped)
            if remaining is not None and len(file_lines) >= remaining:
                break
    return file_lines, deduped


def _iter_input_lines(
    inputs: list[Path],
    *,
    dedupe_by_id: bool,
    limit: int | None,
) -> tuple[list[str], list[str], dict[str, int]]:
    lines: list[str] = []
    seen_ids: set[str] = set()
    deduped_ids: list[str] = []
    source_counts: dict[str, int] = {}

    for path in inputs:
        remaining = None if limit is None else max(limit - len(lines), 0)
        if remaining == 0:
            break
        file_lines, file_deduped = _read_file_lines(path, seen_ids, dedupe_by_id, remaining)
        lines.extend(file_lines)
        deduped_ids.extend(file_deduped)
        source_counts[str(path)] = len(file_lines)
    return lines, deduped_ids, source_counts


def _consume_encoded_records(
    results_iter: Any,
    out_stream: BinaryIO | None,
    hasher: Any,
) -> _CollectionStats:
    stats = _CollectionStats()
    for status, encoded, meta in results_iter:
        stats.total_tokens_in += meta["orig_tokens"]
        stats.total_supervised_in += meta["orig_supervised"]
        if status == "dropped_overlength":
            stats.dropped_overlength.append(
                {
                    "id": meta["id"],
                    "tokens": meta["orig_tokens"],
                    "supervised_tokens": meta["orig_supervised"],
                }
            )
            continue
        if status == "dropped_no_supervision":
            stats.dropped_no_supervision.append(meta["id"])
            continue
        if encoded is None:
            raise RuntimeError(f"Missing encoded payload for record {meta['id']}")

        if meta["truncated"]:
            stats.truncated_records += 1
        stats.total_tokens_out += encoded["num_tokens"]
        stats.total_supervised_out += encoded["num_supervised_tokens"]

        entry = {
            "id": encoded["id"],
            "tokens": encoded["num_tokens"],
            "supervised_tokens": encoded["num_supervised_tokens"],
        }
        if out_stream is not None:
            payload = (
                json.dumps(encoded, ensure_ascii=False, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            out_stream.write(payload)
            hasher.update(payload)
            nbytes = len(payload)
            entry["offset"] = stats.offset
            entry["bytes"] = nbytes
            stats.offset += nbytes
        stats.index_entries.append(entry)
    return stats


def _run_encoding(
    raw_lines: list[str],
    worker_cfg: _WorkerConfig,
    workers: int,
    out_stream: BinaryIO | None,
    hasher: Any,
) -> _CollectionStats:
    if workers <= 1:
        _init_worker(worker_cfg)
        results_iter = (_encode_raw_line(line) for line in raw_lines)
        return _consume_encoded_records(results_iter, out_stream, hasher)

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(worker_cfg,),
    ) as executor:
        results_iter = executor.map(_encode_raw_line, raw_lines, chunksize=8)
        return _consume_encoded_records(results_iter, out_stream, hasher)


def _build_ffd_preview(lengths: list[int], capacity: int) -> dict[str, Any]:
    packs = make_ffd_plan(lengths, capacity=capacity) if lengths else []
    plan_hash = hashlib.sha256(
        json.dumps(packs, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    avg_docs_per_pack = round(len(lengths) / len(packs), 3) if packs else 0.0
    fill_ratio = round(sum(lengths) / (len(packs) * capacity), 4) if packs else 0.0
    return {
        "capacity": capacity,
        "num_packs": len(packs),
        "avg_docs_per_pack": avg_docs_per_pack,
        "fill_ratio": fill_ratio,
        "steps_per_epoch_dp2": (len(packs) + 1) // 2,
        "steps_per_epoch_dp4": (len(packs) + 3) // 4,
        "plan_hash": plan_hash,
    }


def _build_summary(
    cfg: PrepareConfig,
    manifest: dict[str, Any],
    stats: _CollectionStats,
    input_meta: tuple[int, list[str], dict[str, int]],
) -> dict[str, Any]:
    input_records, deduped_ids, source_counts = input_meta
    lengths = [entry["tokens"] for entry in stats.index_entries]
    ratio = round(stats.total_supervised_out / stats.total_tokens_out, 4) if stats.total_tokens_out else 0.0
    summary: dict[str, Any] = {
        "schema": "opsft-tokenized-sft-jsonl-v1",
        "model": manifest.get("model", DEFAULT_MODEL),
        "records": len(stats.index_entries),
        "input_records": input_records,
        "deduped_records": len(deduped_ids),
        "dropped_overlength_records": len(stats.dropped_overlength),
        "dropped_no_supervision_records": len(stats.dropped_no_supervision),
        "truncated_records": stats.truncated_records,
        "total_tokens_in": stats.total_tokens_in,
        "supervised_tokens_in": stats.total_supervised_in,
        "total_tokens": stats.total_tokens_out,
        "supervised_tokens": stats.total_supervised_out,
        "supervision_ratio": ratio,
        "labels_pre_shifted": False,
        "arrays_stored": not cfg.verify_only,
        "ignore_index": IGNORE_INDEX,
        "attention": "isolated_per_record",
        "max_tokens": cfg.max_tokens,
        "overlength_policy": cfg.overlength_policy,
        "template_kwargs": manifest.get("template_kwargs", DEFAULT_TEMPLATE_KWARGS),
        "sources": [{"path": k, "records": v} for k, v in source_counts.items()],
        "ffd_preview": _build_ffd_preview(lengths, cfg.max_tokens),
        "dropped_overlength": stats.dropped_overlength,
    }
    if manifest.get("model_files_sha256"):
        summary["model_files_sha256"] = manifest["model_files_sha256"]
    return summary


def _write_tokenized_outputs(
    cfg: PrepareConfig,
    manifest: dict[str, Any],
    raw_lines: list[str],
    worker_cfg: _WorkerConfig,
    input_meta: tuple[int, list[str], dict[str, int]],
) -> dict[str, Any]:
    output_jsonl = cfg.output_jsonl
    if output_jsonl is None:
        raise ValueError("--output is required unless --verify-only is set")
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    index_path = output_jsonl.with_suffix(".index.json")
    hasher = hashlib.sha256()

    with TemporaryDirectory(dir=output_jsonl.parent) as staging_dir:
        staged_jsonl = Path(staging_dir) / output_jsonl.name
        with staged_jsonl.open("wb") as out_stream:
            stats = _run_encoding(raw_lines, worker_cfg, cfg.workers, out_stream, hasher)
            out_stream.flush()
            os.fsync(out_stream.fileno())

        summary = _build_summary(cfg, manifest, stats, input_meta)
        index_payload = dict(summary)
        index_payload["file"] = output_jsonl.name
        index_payload["bytes"] = stats.offset
        index_payload["sha256"] = hasher.hexdigest()
        index_payload["index"] = stats.index_entries

        staged_index = Path(staging_dir) / index_path.name
        staged_index.write_text(
            json.dumps(index_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(staged_jsonl, output_jsonl)
        os.replace(staged_index, index_path)

    summary["output_jsonl"] = str(output_jsonl)
    summary["output_index"] = str(index_path)
    summary["bytes"] = stats.offset
    summary["sha256"] = hasher.hexdigest()
    return summary


def prepare_dataset(cfg: PrepareConfig) -> dict[str, Any]:
    if not cfg.verify_only and cfg.output_jsonl is None:
        raise ValueError("--output is required unless --verify-only is set")

    manifest = load_manifest(cfg.manifest_path, cfg.inputs)
    raw_lines, deduped_ids, source_counts = _iter_input_lines(
        cfg.inputs, dedupe_by_id=cfg.dedupe_by_id, limit=cfg.limit
    )
    if not raw_lines:
        raise ValueError("No records found in input JSONL files")

    worker_cfg = _WorkerConfig(
        tokenizer_path=str(cfg.tokenizer_path),
        model=manifest.get("model", DEFAULT_MODEL),
        template_kwargs=manifest.get("template_kwargs", DEFAULT_TEMPLATE_KWARGS),
        model_files_sha256=manifest.get("model_files_sha256"),
        effective_tokenizer_backend=manifest.get("effective_tokenizer_backend"),
        verify_model_files=cfg.verify_model_files,
        max_tokens=cfg.max_tokens,
        overlength_policy=cfg.overlength_policy,
        skip_sha_check=cfg.skip_sha_check,
    )
    input_meta = (len(raw_lines), deduped_ids, source_counts)

    if cfg.verify_only:
        stats = _run_encoding(raw_lines, worker_cfg, cfg.workers, None, hashlib.sha256())
        return _build_summary(cfg, manifest, stats, input_meta)
    return _write_tokenized_outputs(cfg, manifest, raw_lines, worker_cfg, input_meta)


def _add_io_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more message-level trajectory JSONL files (order is preserved).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to the local Qwen3.8-27B Hugging Face directory containing tokenizer assets.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional qwen3.8-27b.index.json providing template_kwargs, asset hashes, and backend config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output tokenized JSONL path (companion .index.json is written beside it).",
    )


def _add_processing_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-tokens", type=int, default=262144,
        help="Maximum sequence length per record (default: 262144; use 65536 for 64K validation).",
    )
    parser.add_argument(
        "--overlength-policy", choices=("drop", "error", "truncate"), default="drop",
        help="How to handle records exceeding --max-tokens (default: drop).",
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Number of CPU worker processes for parallel tokenization (default: 1).",
    )
    parser.add_argument(
        "--dedupe-by-id", action="store_true",
        help="Drop duplicate record IDs (keeping the first occurrence) when merging multiple files.",
    )
    parser.add_argument(
        "--skip-model-file-check", action="store_true",
        help="Skip SHA-256 verification of tokenizer files against the manifest.",
    )
    parser.add_argument(
        "--skip-canonical-sha256", action="store_true",
        help="Skip per-record canonical_sha256 check on rendered chat template text.",
    )
    parser.add_argument(
        "--verify-only", action="store_true",
        help="Validate tokenization, masks, and FFD packing stats without writing output files.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N records (useful for quick smoke tests).",
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tokenize Ascend C Agentic SFT trajectory JSONL datasets with frozen loss masks."
    )
    _add_io_arguments(parser)
    _add_processing_arguments(parser)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args(argv)
    cfg = PrepareConfig(
        inputs=args.inputs,
        tokenizer_path=args.tokenizer,
        output_jsonl=args.output,
        manifest_path=args.manifest,
        max_tokens=args.max_tokens,
        overlength_policy=args.overlength_policy,
        workers=args.workers,
        dedupe_by_id=args.dedupe_by_id,
        verify_model_files=not args.skip_model_file_check,
        skip_sha_check=args.skip_canonical_sha256,
        verify_only=args.verify_only,
        limit=args.limit,
    )
    summary = prepare_dataset(cfg)
    LOGGER.info("%s", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
