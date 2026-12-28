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

"""Per-request vLLM latency metrics -> ``vllm/*`` scalar keys.

vLLM is started by vime with ``enable_per_request_metrics`` (see
``vime/backends/vllm_utils/vllm_engine.py``), so every ``/inference/v1/generate``
response carries a ``request_metrics`` dict with queue / TTFT / generation time.
Those are the *server-side* numbers (no client/network overhead).

The service-side ``tokens_per_second`` value is the canonical overall
throughput.  A pure decode rate is reported separately when possible:
``decode_tokens_s = (completion_tokens - 1) / generation_time``.
TPOT is its reciprocal.

Two entry points:
- :func:`extract` — one response -> ``{name: value}`` (seconds / tokens per s);
- :func:`summarize` — many values -> ``vllm/<name>/p50|p90|p99|mean|max|count``.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

# Percentiles reported for every per-request metric. p99 is one sample in 100,
# so it needs >=100 requests per cycle to mean anything — treat it as advisory.
_PERCENTILES = ((50, "p50"), (90, "p90"), (99, "p99"))

_DERIVED_COMPONENTS = (
    "ttft_s", "queue_s", "prefill_s", "generation_s", "e2e_s", "tpot_s", "decode_tokens_s"
)


def normalize_request_metrics(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Find the raw ``request_metrics`` dict inside a generate response."""
    if not isinstance(payload, dict):
        return None
    for key in ("request_metrics", "metrics"):
        metrics = payload.get(key)
        if isinstance(metrics, dict):
            return metrics
    # Already the flat request-metrics payload (streaming chunks do this).
    if any(key in payload for key in ("time_to_first_token_ms", "generation_time_ms", "queue_time_ms")):
        return payload
    return None


def extract(output: dict[str, Any] | None, *, usage: dict[str, Any] | None = None) -> dict[str, float]:
    """Normalize one response into ``{name: value}``; ``{}`` when vLLM sent none."""
    metrics = normalize_request_metrics(output)
    if not metrics:
        return {}

    if usage is None and isinstance(output, dict):
        usage = output.get("usage")
    usage = usage if isinstance(usage, dict) else {}

    ttft_ms = metrics.get("time_to_first_token_ms")
    queue_ms = metrics.get("queue_time_ms")
    generation_ms = metrics.get("generation_time_ms")
    server_tokens_per_second = metrics.get("tokens_per_second")

    out: dict[str, float] = {}

    def is_valid_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)

    def put(name: str, value: float) -> None:
        if is_valid_number(value):
            out[name] = float(value)

    def milliseconds_to_seconds(value: Any) -> float | None:
        """Convert an optional millisecond field only when it is usable."""
        if not is_valid_number(value):
            return None
        return float(value) / 1000.0

    has_ttft = is_valid_number(ttft_ms)
    has_queue = is_valid_number(queue_ms)
    has_generation = is_valid_number(generation_ms)

    if has_ttft:
        put("ttft_s", ttft_ms / 1000.0)
    if has_queue:
        put("queue_s", queue_ms / 1000.0)
    if has_generation:
        put("generation_s", generation_ms / 1000.0)
    if has_ttft and has_queue:
        # ``time_to_first_token_ms`` is scheduled -> first token, i.e. the prefill
        # phase on the engine that answers; queue time is queued -> scheduled and
        # is not part of it.  In PD disaggregation this value is only the decode
        # engine's first step (the remote prefill is already in ``queue_s``).
        put("prefill_s", ttft_ms / 1000.0)
        # Engine-arrival -> first token: the TTFT a client would observe from this
        # engine (PD: includes the remote-KV wait inside ``queue_s``).
        put("first_token_s", (queue_ms + ttft_ms) / 1000.0)
    if has_ttft and has_queue and has_generation:
        put("e2e_s", (queue_ms + ttft_ms + generation_ms) / 1000.0)

    completion_tokens = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    if has_generation and isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool):
        if completion_tokens >= 2 and generation_ms > 0:
            decode_seconds = generation_ms / 1000.0
            put("decode_tokens_s", (completion_tokens - 1) / decode_seconds)
            put("tpot_s", decode_seconds / (completion_tokens - 1))
    # vLLM defines this value using the scheduled-to-last-token interval. Keep
    # it separate from the decode-only rate above and omit it when the server
    # did not provide a valid value.
    put("tokens_s", server_tokens_per_second)
    if isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool):
        put("prompt_tokens", float(prompt_tokens))

    # PD (prefill/decode disaggregation) sub-stages: pass through every *_ms field.
    for key, value in metrics.items():
        if key.endswith("_ms") and key not in ("time_to_first_token_ms", "generation_time_ms", "queue_time_ms"):
            seconds = milliseconds_to_seconds(value)
            if seconds is not None:
                put(f"{key[:-3]}_s", seconds)

    return out


def collect(values_by_metric: dict[str, list[float]], sample_metrics: dict[str, float] | None) -> None:
    """Merge one sample's metrics into the per-metric bucket (in place)."""
    if not isinstance(sample_metrics, dict):
        return
    for name, value in sample_metrics.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value):
            values_by_metric.setdefault(name, []).append(float(value))


def summarize(values_by_metric: dict[str, Iterable[float]]) -> dict[str, float]:
    """Aggregate per-request values into ``vllm/*`` scalars."""
    out: dict[str, float] = {}
    for name, values in values_by_metric.items():
        values = [float(v) for v in values]
        if not values:
            continue
        out[f"vllm/{name}/mean"] = float(np.mean(values))
        out[f"vllm/{name}/max"] = float(np.max(values))
        for percentile, label in _PERCENTILES:
            out[f"vllm/{name}/{label}"] = float(np.percentile(values, percentile))
        out[f"vllm/{name}/count"] = float(len(values))
    return out
