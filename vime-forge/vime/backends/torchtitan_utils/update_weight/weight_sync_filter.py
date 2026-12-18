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

"""Filter for sync-exclude: which post-adapter HF names still travel to rollout sync."""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable

logger = logging.getLogger(__name__)


def _is_main_rank() -> bool:
    """True on rank 0 or a single process: the long name dump happens once, not per rank."""
    try:
        import torch.distributed as dist
    except Exception:  # noqa: BLE001 - a broken torch install must not change the message
        return True
    return not dist.is_initialized() or dist.get_rank() == 0


class WeightSyncFilter:
    """Which final HF weights are excluded from rollout sync.

    Stateless: ``re.search`` on post-adapter names; per-round hits live in WeightSyncLog.
    """

    def __init__(self, exclude_patterns: Iterable[str] | None, *, strict: bool = True):
        # Compile once: every exported name is matched against every pattern.
        self.exclude_patterns: list[re.Pattern] = [re.compile(p) for p in (exclude_patterns or [])]
        self.strict = strict

    def is_excluded(self, hf_name: str) -> bool:
        """True when any pattern matches; identical names on every rank keep EP aligned."""
        return any(p.search(hf_name) for p in self.exclude_patterns)

    def begin_round(self) -> "WeightSyncLog":
        """Start a fresh hit record for one export pass."""
        return WeightSyncLog(self)

    def validate_names(self, names: Iterable[str]) -> None:
        """Fail on a pattern that matches no name, before any weight session opens.

        A typo must not surface after the tables it meant to skip were already sent.
        """
        if not self.strict:
            return
        checked = set(names)
        matched = {p.pattern for p in self.exclude_patterns
                   if any(p.search(name) for name in checked)}
        unmatched = [p.pattern for p in self.exclude_patterns if p.pattern not in matched]
        if not unmatched:
            return
        if _is_main_rank():
            # Full list on one rank only: the exception itself must stay small on all ranks.
            logger.error("[sync-exclude] checked names (%d): %s", len(checked), sorted(checked))
        raise RuntimeError(
            f"sync-exclude pattern(s) matched no HF weight name: {unmatched}. "
            f"Checked {len(checked)} names; rank 0 logged the full list. "
            "Patterns match with re.search on post-adapter HF names."
        )


class WeightSyncLog:
    """What one export round actually saw; discarded with the round."""

    def __init__(self, sync_filter: WeightSyncFilter):
        self.filter = sync_filter
        self.seen_names: set[str] = set()
        self.excluded_names: set[str] = set()

    def should_export(self, hf_name: str) -> bool:
        """Return True if the weight should be sent; False if excluded."""
        self.seen_names.add(hf_name)
        if not self.filter.is_excluded(hf_name):
            return True
        self.excluded_names.add(hf_name)
        return False

    def summary(self) -> str:
        kept = len(self.seen_names) - len(self.excluded_names)
        return (
            f"WeightSyncLog: excluded={len(self.excluded_names)} "
            f"kept={kept} total_seen={len(self.seen_names)}"
        )
