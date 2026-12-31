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

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Mapping

import torch

from .parser import preprocess_record


FEATURE_KEYS = (
    "target_hidden_states",
    "target_last_hidden_states",
)
SAMPLE_KEYS = (
    "input_ids",
    "loss_mask",
    "target_hidden_states",
    "target_last_hidden_states",
)
logger = logging.getLogger(__name__)


class MetadataTimeoutError(RuntimeError):
    """The producer has not committed a sample manifest before the deadline."""


class InvalidOnlineSample(ValueError):
    """A non-retryable online sample failure (invalid shape, tokens, or skip)."""


def _nonfinite_feature_message(sample):
    """Return diagnostics for invalid feature values without raising."""
    for key in FEATURE_KEYS:
        tensor = sample[key].detach()
        if not torch.isfinite(tensor).all():
            return (
                f"Non-finite online features: field={key} "
                f"shape={tuple(tensor.shape)} dtype={tensor.dtype} "
                f"nan_count={int(torch.isnan(tensor).sum().item())} "
                f"inf_count={int(torch.isinf(tensor).sum().item())}"
            )
    return None


def _token_mismatch_message(*, sample_id, handle, received, expected):
    received_shape = tuple(received.shape)
    expected_shape = tuple(expected.shape)
    received = received.detach().cpu().reshape(-1)
    expected = expected.detach().cpu().reshape(-1)
    common_length = min(received.numel(), expected.numel())
    differing = (received[:common_length] != expected[:common_length]).nonzero().flatten()
    first_diff = int(differing[0].item()) if differing.numel() else None
    if first_diff is None and received.numel() != expected.numel():
        first_diff = common_length
    window_start = max(0, (first_diff or 0) - 4)
    window_end = min(common_length, (first_diff or 0) + 5)
    return (
        "vLLM returned token_ids that differ from local preprocessing: "
        f"sample_id={sample_id!r} handle={handle!r} "
        f"expected_shape={expected_shape} received_shape={received_shape} "
        f"expected_len={expected.numel()} received_len={received.numel()} "
        f"first_diff={first_diff} window=[{window_start}:{window_end}] "
        f"expected_window={expected[window_start:window_end].tolist()} "
        f"received_window={received[window_start:window_end].tolist()} "
        f"expected_tail={expected[-4:].tolist()} "
        f"received_tail={received[-4:].tolist()}"
    )


def _tensor_checksum(tensor):
    byte_view = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy()
    return f"{zlib.crc32(memoryview(byte_view)) & 0xFFFFFFFF:08x}"


class PromptDataset(torch.utils.data.Dataset):
    """Prompt source accepting one JSON object, a JSON list, or JSONL."""

    def __init__(self, path):
        self.records = []
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        try:
            parsed = json.loads(text)
            records = parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:
            records = []
            # JSONL records are separated by physical newlines.  str.splitlines()
            # also treats Unicode separators inside content as record boundaries.
            for line_number, line in enumerate(text.split("\n"), 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid JSONL record: {exc.msg} "
                        f"(column {exc.colno})"
                    ) from exc
        for line_number, record in enumerate(records, 1):
            if not isinstance(record, dict) or not record.get("conversations"):
                raise ValueError(
                    f"{path}:{line_number} requires non-empty conversations"
                )
            record = dict(record)
            record.setdefault("sample_id", f"sample-{len(self.records)}")
            record.setdefault("epoch", 0)
            self.records.append(record)
        if not self.records:
            raise ValueError(f"Prompt dataset is empty: {path}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.records[int(index)]


class MooncakeTransfer:
    """POST prompts to DSpark producer, then read the returned Mooncake object."""

    def __init__(
        self,
        producer_url,
        mooncake_config=None,
        timeout=60.0,
        mooncake_timeout=10.0,
        tokenizer=None,
        chat_template="deepseek",
        max_length=4096,
        model_name="dsv4",
        temperature=0.0,
        expected_layer_ids=None,
        expected_hidden_size=None,
    ):
        self.producer_url = str(producer_url).rstrip("/")
        self.config = dict(mooncake_config or {})
        self.timeout = float(timeout)
        self.mooncake_timeout = float(mooncake_timeout)
        self.temperature = float(temperature)
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.max_length = int(max_length)
        self.model_name = str(model_name)
        self.expected_layer_ids = (
            None
            if expected_layer_ids is None
            else tuple(int(layer_id) for layer_id in expected_layer_ids)
        )
        self.expected_hidden_size = (
            None if expected_hidden_size is None else int(expected_hidden_size)
        )
        self._store = None
        self._resolved_local_hostname = None
        self._resolved_master_server = self.config.get(
            "master_server_address", "127.0.0.1:50051"
        )

    @staticmethod
    def _raise_if_producer_skipped(result, sample_id):
        if result.get("status") == "skip" or result.get("skip") is True:
            raise InvalidOnlineSample(
                f"Producer skipped sample "
                f"{result.get('sample_id', sample_id)}: "
                f"{result.get('error_code', 'UNKNOWN')}: "
                f"{result.get('error', 'no reason provided')}"
            )

    def setup(self):
        if self._store is not None:
            return self
        try:
            from mooncake.store import MooncakeDistributedStore
        except ImportError as exc:
            raise ImportError(
                "MooncakeTransfer requires `mooncake-transfer-engine` (or the "
                "platform-specific Mooncake wheel)"
            ) from exc
        local_hostname = self.config.get("local_hostname") or socket.gethostbyname(
            socket.gethostname()
        )
        self._resolved_local_hostname = local_hostname
        store = MooncakeDistributedStore()
        result = store.setup(
            local_hostname,
            self.config.get("metadata_server", "P2PHANDSHAKE"),
            int(self.config.get("global_segment_size", 0)),
            int(self.config.get("local_buffer_size", 2 * 1024**3)),
            self.config.get("protocol", "tcp"),
            self.config.get("device_name", ""),
            self._resolved_master_server,
        )
        if isinstance(result, int) and result != 0:
            raise RuntimeError(f"Mooncake setup failed: status={result}")
        self._store = store
        return self

    def close(self):
        if self._store is not None:
            close = getattr(self._store, "close", None)
            try:
                if close is not None:
                    close()
            except Exception:
                logger.exception("mooncake close failed")
            finally:
                self._store = None

    def reconnect(self):
        """Tear down a dead/stale store so setup() establishes a fresh channel."""
        if self._store is not None:
            close = getattr(self._store, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    logger.exception("mooncake close during reconnect failed")
            self._store = None

    def delete_sample(self, handle):
        """Remove a consumed vLLM sample from Mooncake."""
        self.setup()
        key = str(handle)
        meta_key = f"{key}:meta"
        raw = self._store.get(meta_key)
        if not raw:
            return
        try:
            manifest = json.loads(raw)
            names = list(manifest.get("tensors", {}))
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, AttributeError):
            names = ["hidden_states", "token_ids"]
        keys = [f"{key}:{name}" for name in names] + [meta_key]
        results = self._store.batch_remove(keys, force=True)
        if results is None:
            return
        if isinstance(results, int):
            if results != 0:
                raise RuntimeError(
                    f"Mooncake sample cleanup failed: status={results}"
                )
            return
        failures = [
            (item_key, status)
            for item_key, status in zip(keys, results, strict=False)
            if isinstance(status, int) and status != 0
        ]
        if failures or len(results) != len(keys):
            raise RuntimeError(f"Mooncake sample cleanup failed: {failures or results}")

    def get(self, record, *, seq_len=None):  # noqa: ARG002
        if not isinstance(record, Mapping):
            record = {"sample_id": str(record)}
        payload = {
            key: record.get(key)
            for key in ("sample_id", "source_sample_id", "epoch", "conversations")
            if key in record
        }
        if "conversations" not in payload:
            raise InvalidOnlineSample("MooncakeTransfer requires conversations")
        sample_id = payload.get("sample_id")
        encoded = None
        if self.tokenizer is not None:
            try:
                encoded = preprocess_record(
                    record, self.tokenizer, self.chat_template, self.max_length
                )
            except ValueError as exc:
                raise InvalidOnlineSample(
                    f"sample_id={sample_id}: preprocess failed: {exc}"
                ) from exc
            from deepspec.modeling.dspark.common import build_anchor_candidate_mask

            mask = encoded["loss_mask"].reshape(1, -1)
            valid = build_anchor_candidate_mask(seq_len=mask.size(1), loss_mask=mask)
            if not valid.any().item():
                raise InvalidOnlineSample(
                    f"sample_id={sample_id}: no usable assistant tokens "
                    f"after truncation, length={mask.size(1)}"
                )
        handle = None
        try:
            handle, producer_response = self.request_handle(
                payload, encoded, sample_id=sample_id
            )
            sample = self.get_sample(handle, sample_id=sample_id)
            return self.decode_response(
                sample,
                encoded,
                handle,
                sample_id,
                producer_response=producer_response,
            )
        except Exception:
            self._cleanup_failed_handle(handle, sample_id)
            raise

    def ack(self, response):
        """Release a successfully received Mooncake sample on the producer."""
        batch_id = response.get("batch_id") or response.get("sample_id")
        if not batch_id:
            # Older producers did not return an ACK addressable ID.
            return
        path = "/v1/target-cache-batches/" + urllib.parse.quote(
            str(batch_id), safe=""
        ) + "/ack"
        request = urllib.request.Request(
            f"{self.producer_url}{path}",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Producer ACK failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Producer ACK failed: {exc}") from exc

    def get_sample(self, handle, *, sample_id=None, manifest_validator=None):
        key = str(handle)
        stage = ["metadata"]
        deadline = time.monotonic() + self.mooncake_timeout
        try:
            self.setup()
            return self._read_sample_once(key, deadline, stage, manifest_validator)
        except OSError:
            self.reconnect()
            raise

    def request_handle(self, payload, encoded=None, *, sample_id=None):
        """Send one producer request and return ``(handle, response)``."""
        if encoded is None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            result = self._post_json(
                "/v1/target-cache",
                body,
                error_prefix="Producer request failed",
            )
            self._raise_if_producer_skipped(result, sample_id)
            handle = result.get("mooncake_handle") or result.get("handle")
            if not handle:
                raise InvalidOnlineSample(
                    f"Producer response has no Mooncake handle: {result}"
                )
            return handle, result
        prompt_ids = (
            encoded["input_ids"]
            if isinstance(encoded, Mapping)
            else encoded.input_ids
        )
        if hasattr(prompt_ids, "tolist"):
            prompt_ids = prompt_ids.tolist()
        body_payload = {
            "model": self.model_name,
            "prompt": prompt_ids,
            "max_tokens": 1,
            "temperature": self.temperature,
            "stream": False,
            "kv_transfer_params": {"include_output_tokens": False},
        }
        body = json.dumps(body_payload).encode("utf-8")
        result = self._post_json(
            "/completions",
            body,
            error_prefix="Producer request failed",
        )
        self._raise_if_producer_skipped(result, sample_id)
        response_params = result.get("kv_transfer_params") or {}
        handle = (
            response_params.get("handle")
            or result.get("mooncake_handle")
            or result.get("handle")
        )
        if not handle:
            raise InvalidOnlineSample(
                f"Producer response has no Mooncake handle: {result}"
            )
        return handle, result

    def decode_response(
        self,
        sample,
        encoded,
        handle,
        sample_id,
        *,
        producer_response=None,
    ):
        """Normalize one decoded sample for legacy and completions protocols."""
        if encoded is None:
            if producer_response is not None:
                self.ack(producer_response)
            return sample
        return self._decode_completion_sample(sample, encoded, handle, sample_id)

    def _cleanup_failed_handle(self, handle, sample_id=None):
        """Best-effort cleanup for samples that failed before normal consume."""
        if not handle:
            return
        try:
            self.delete_sample(handle)
        except Exception:
            logger.exception(
                "Failed to clean up failed Mooncake sample: "
                "sample_id=%r handle=%r",
                sample_id,
                handle,
            )

    def _post_json(self, path, body, *, error_prefix):
        request = urllib.request.Request(
            f"{self.producer_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
            try:
                return json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"{error_prefix}: invalid JSON response: {exc}"
                ) from exc
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{error_prefix} ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"{error_prefix}: {exc}") from exc

    def _decode_completion_sample(self, sample, encoded, handle, sample_id):
        sample["input_ids"] = encoded["input_ids"]
        sample["loss_mask"] = encoded["loss_mask"]
        if "hidden_states" not in sample:
            self.delete_sample(handle)
            return sample
        received_ids = sample.pop("token_ids")
        expected_ids = encoded["input_ids"].to(dtype=received_ids.dtype, device="cpu")
        self._validate_received_tokens(received_ids, expected_ids, handle, sample_id)
        states = sample.pop("hidden_states")
        actual = tuple(states.shape)
        tokens = expected_ids.numel()
        if self.expected_layer_ids is not None and self.expected_hidden_size is not None:
            expected = (
                tokens,
                len(self.expected_layer_ids) + 1,
                self.expected_hidden_size,
            )
            if actual != expected:
                raise InvalidOnlineSample(
                    f"sample_id={sample_id} handle={handle}: hidden_states "
                    f"expected={expected}, got={actual}, layers={self.expected_layer_ids}"
                )
        elif states.ndim != 3 or states.shape[0] != tokens or states.shape[1] < 2:
            raise InvalidOnlineSample(
                f"sample_id={sample_id}: expected [tokens,layers,hidden], got={actual}"
            )
        sample["target_hidden_states"] = states[:, :-1].reshape(states.shape[0], -1)
        sample["target_last_hidden_states"] = states[:, -1]
        self.delete_sample(handle)
        return sample

    def _validate_received_tokens(self, received_ids, expected_ids, handle, sample_id):
        if torch.equal(received_ids.cpu(), expected_ids):
            return
        message = _token_mismatch_message(
            sample_id=sample_id,
            handle=handle,
            received=received_ids,
            expected=expected_ids,
        )
        logger.error(message)
        try:
            self.delete_sample(handle)
        except Exception:
            logger.exception(
                "Failed to clean up mismatched Mooncake sample: "
                "sample_id=%r handle=%r",
                sample_id,
                handle,
            )
        raise InvalidOnlineSample(message)

    def _wait_for_metadata(self, key, deadline, stage):
        stage[0] = "metadata"
        while True:
            store = self._store
            if store is None:
                raise ConnectionError("Mooncake store is not initialized")
            raw = store.get(f"{key}:meta")
            if raw:
                return raw
            if time.monotonic() >= deadline:
                raise MetadataTimeoutError(
                    "Timed out waiting for Mooncake sample: "
                    f"{key} after {self.mooncake_timeout:.1f}s "
                    f"(master={self._resolved_master_server}, "
                    f"local_hostname={self._resolved_local_hostname}, "
                    f"protocol={self.config.get('protocol', 'tcp')}). "
                    "HTTP succeeded, but the Mooncake metadata/data plane is "
                    "not reachable or the producer used a different master."
                )
            time.sleep(0.05)

    def _read_manifest_tensors(self, key, manifest, stage):
        result = {}
        for name, spec in manifest.get("tensors", {}).items():
            tensor_key = f"{key}:{name}"
            stage[0] = f"tensor:{name}"
            tensor = self._store.get_tensor(tensor_key)
            if tensor is None:
                raise RuntimeError(f"Mooncake tensor unavailable: {tensor_key}")
            stage[0] = f"shape:{name}"
            if tuple(tensor.shape) != tuple(spec["shape"]):
                raise InvalidOnlineSample(f"Mooncake shape mismatch: {key}:{name}")
            stage[0] = f"dtype:{name}"
            if str(tensor.dtype) != spec["dtype"]:
                raise InvalidOnlineSample(f"Mooncake dtype mismatch: {key}:{name}")
            stage[0] = f"checksum:{name}"
            if spec.get("checksum") and _tensor_checksum(tensor) != spec["checksum"]:
                raise InvalidOnlineSample(f"Mooncake checksum mismatch: {key}:{name}")
            result[name] = tensor
        return result

    def _read_sample_once(self, key, deadline, stage, manifest_validator=None):
        raw = self._wait_for_metadata(key, deadline, stage)
        stage[0] = "manifest"
        try:
            manifest = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise InvalidOnlineSample(
                f"Invalid Mooncake manifest JSON for {key}: {exc}"
            ) from exc
        if manifest.get("status") == "error":
            raise RuntimeError(manifest.get("error", "Producer failed"))
        if manifest_validator is not None:
            manifest_validator(manifest)
        result = self._read_manifest_tensors(key, manifest, stage)
        stage[0] = "fields"
        is_vllm_payload = "hidden_states" in result and "token_ids" in result
        missing = [] if is_vllm_payload else [name for name in SAMPLE_KEYS if name not in result]
        if missing:
            raise InvalidOnlineSample(f"Mooncake sample missing fields: {missing}")
        return result


class OnlineFeatureDataset(torch.utils.data.Dataset):
    """Merge local training inputs with target features from a transfer backend."""

    _RECOVERABLE_ERRORS = (OSError, TimeoutError, RuntimeError)

    def __init__(self, input_dataset, transfer, retries=3, retry_delay=0.5):
        self.input_dataset = input_dataset
        self.transfer = transfer
        self.retries = max(1, int(retries))
        self.retry_delay = max(0.0, float(retry_delay))

    def __len__(self):
        return len(self.input_dataset)

    def __getitem__(self, index: int):
        index = int(index)
        base = self.input_dataset[index]
        return self._get_with_retries(base, index)

    def _get_with_retries(self, base, index):
        for attempt in range(1, self.retries + 1):
            finished, sample = self._attempt_sample(base, index, attempt)
            if finished:
                return sample
        return None

    def _attempt_sample(self, base, index, attempt):
        try:
            sample = self._build_sample(base)
            return True, self._discard_nonfinite(sample, index, base)
        except InvalidOnlineSample as exc:
            logger.warning("Skipping invalid sample index=%d: %s", index, exc)
            return True, None
        except self._RECOVERABLE_ERRORS as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                raise
            return self._handle_sample_error(exc, index, base, attempt)

    def _discard_nonfinite(self, sample, index, base):
        error = _nonfinite_feature_message(sample)
        if error is not None:
            logger.warning(
                "Discarding online sample with non-finite features: "
                "dataset_index=%d sample_id=%r source_sample_id=%r error=%s",
                index,
                base.get("sample_id"),
                base.get("source_sample_id"),
                error,
            )
            return None
        return sample

    def _handle_sample_error(self, exc, index, base, attempt):
        if attempt < self.retries:
            delay = self.retry_delay * (2 ** (attempt - 1))
            logger.warning(
                "Retrying online sample after feature transfer failure: "
                "dataset_index=%d sample_id=%r source_sample_id=%r "
                "attempt=%d/%d retry_delay=%.2fs error=%s",
                index,
                base.get("sample_id"),
                base.get("source_sample_id"),
                attempt,
                self.retries,
                delay,
                exc,
            )
            if delay:
                time.sleep(delay)
            return False, None
        else:
            logger.exception(
                "Skipping online sample after retries were exhausted: "
                "dataset_index=%d sample_id=%r source_sample_id=%r "
                "attempts=%d error=%s",
                index,
                base.get("sample_id"),
                base.get("source_sample_id"),
                self.retries,
                exc,
            )
            return True, None

    def _build_sample(self, base):
        input_ids = base.get("input_ids")
        seq_len = None if input_ids is None else input_ids.shape[0]
        features = self.transfer.get(base, seq_len=seq_len)
        input_ids = features.get("input_ids", input_ids)
        loss_mask = features.get("loss_mask", base.get("loss_mask"))
        if input_ids is None or loss_mask is None:
            raise InvalidOnlineSample(
                "Online sample must contain input_ids and loss_mask"
            )
        missing = [key for key in FEATURE_KEYS if key not in features]
        if missing:
            raise InvalidOnlineSample(f"Feature transfer missing fields: {missing}")
        for key in FEATURE_KEYS:
            if features[key].shape[0] != input_ids.shape[0]:
                raise InvalidOnlineSample(
                    f"{key} sequence length does not match input_ids: "
                    f"{features[key].shape[0]} != {input_ids.shape[0]}"
                )
        return {
            "input_ids": input_ids,
            "loss_mask": loss_mask,
            "target_hidden_states": features["target_hidden_states"],
            "target_last_hidden_states": features["target_last_hidden_states"],
        }


class DataSourceAdapter:
    """Data-layer interface consumed by BaseTrainer."""

    def __init__(
        self,
        *,
        train_dataset,
        validation_dataset,
        collator_cls,
        num_workers,
        online_transfer=None,
    ):
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.collator_cls = collator_cls
        self.num_workers = int(num_workers)
        self.online_transfer = online_transfer
        self.is_online = online_transfer is not None
        self._skip_counters = {}

    def reset_skip_phase(self, phase):
        self._skip_counters[phase] = {"consecutive": 0, "total": 0}

    def should_skip_batch(
        self,
        batch,
        *,
        phase,
        device,
        world_size,
        global_rank,
        max_consecutive,
        max_total,
    ):
        if not self.is_online:
            return batch is None
        if world_size > 1:
            import torch.distributed as dist

            skipped = torch.tensor(
                int(batch is None), device=device, dtype=torch.int32
            )
            dist.all_reduce(skipped, op=dist.ReduceOp.MAX)
            skipped_bool = bool(skipped.item())
        else:
            skipped_bool = batch is None
        counter = self._skip_counters.setdefault(
            phase, {"consecutive": 0, "total": 0}
        )
        if not skipped_bool:
            counter["consecutive"] = 0
            return False
        counter["consecutive"] += 1
        counter["total"] += 1
        if global_rank == 0:
            logger.warning(
                "Skipping distributed %s batch after an online sample "
                "failure: consecutive=%d/%d, total=%d/%d.",
                phase,
                counter["consecutive"],
                max_consecutive,
                counter["total"],
                max_total,
            )
        if phase != "validation":
            limit_reached = (
                max_consecutive > 0
                and counter["consecutive"] >= max_consecutive
            ) or (max_total > 0 and counter["total"] >= max_total)
            if limit_reached:
                raise RuntimeError(
                    f"Online {phase} skip limit reached on all ranks: "
                    f"consecutive={counter['consecutive']} "
                    f"(limit={max_consecutive}), "
                    f"total={counter['total']} (limit={max_total}). "
                    "The feature producer or Mooncake data plane is unhealthy."
                )
        return True

    def close(self):
        if self.online_transfer is not None:
            self.online_transfer.close()


def _build_static_dataset(args, draft_model):
    from .target_cache_dataset import CacheDataset, validate_train_cache

    dataset = CacheDataset(cache_dir=args.data.target_cache_path)
    validate_train_cache(
        train_dataset=dataset,
        draft_model=draft_model,
        target_model_name_or_path=args.model.target_model_name_or_path,
    )
    return dataset


def _build_online_dataset(args, draft_model, tokenizer):
    data = args.data
    prompt_dataset = PromptDataset(data.online_prompt_path)
    cfg = draft_model.config
    transfer = MooncakeTransfer(
        data.online_producer_url,
        mooncake_config=data.mooncake,
        timeout=float(data.online_timeout),
        mooncake_timeout=float(data.online_mooncake_timeout),
        temperature=float(data.online_temperature),
        tokenizer=tokenizer,
        chat_template=data.chat_template,
        max_length=int(data.max_length),
        model_name=data.online_vllm_model,
        expected_layer_ids=tuple(cfg.target_layer_ids),
        expected_hidden_size=int(cfg.hidden_size),
    )
    dataset = OnlineFeatureDataset(
        prompt_dataset,
        transfer,
        retries=int(data.online_retries),
        retry_delay=float(data.online_retry_delay),
    )
    return dataset, transfer


def _split_dataset(dataset, validation_fraction, seed):
    validation_fraction = float(validation_fraction)
    split = int(len(dataset) * (1.0 - validation_fraction))
    split = max(1, min(split, len(dataset)))
    generator = torch.Generator().manual_seed(int(seed))
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    train_dataset = torch.utils.data.Subset(dataset, indices[:split])
    validation_dataset = (
        torch.utils.data.Subset(dataset, indices[split:])
        if split < len(dataset)
        else None
    )
    return train_dataset, validation_dataset


def build_data_source(args, draft_model, tokenizer, *, collator_cls):
    """Build the configured dataset and expose it through DataSourceAdapter."""
    data = args.data
    source = str(data.source)
    online_transfer = None
    if source == "static":
        dataset = _build_static_dataset(args, draft_model)
    elif source == "online_mooncake":
        dataset, online_transfer = _build_online_dataset(
            args, draft_model, tokenizer
        )
    else:
        raise ValueError(f"Unsupported data.source={source!r}")
    train_dataset, validation_dataset = _split_dataset(
        dataset,
        data.validation_fraction,
        getattr(args, "seed", 42),
    )
    num_workers = 0 if source == "online_mooncake" else int(data.num_workers)
    return DataSourceAdapter(
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        collator_cls=collator_cls,
        num_workers=num_workers,
        online_transfer=online_transfer,
    )
