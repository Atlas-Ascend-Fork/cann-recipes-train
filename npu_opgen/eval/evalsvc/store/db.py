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
"""Persist job metadata and the final v1 envelope in one transaction."""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from ..schema import Outcome

_DB_VERSION = 1
_JOB_FIELDS = frozenset({
    "job_id", "filename", "alias", "created_at", "finished_at", "op", "phase", "status", "device_id", "result",
})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    alias TEXT NOT NULL,
    created_at REAL NOT NULL,
    finished_at REAL,
    op TEXT NOT NULL,
    phase TEXT NOT NULL,
    status TEXT NOT NULL,
    device_id INTEGER,
    result TEXT
);
CREATE INDEX IF NOT EXISTS jobs_created ON jobs(created_at DESC);
CREATE INDEX IF NOT EXISTS jobs_experiment ON jobs(alias, op, finished_at DESC);
"""
_COLUMNS = "job_id, filename, alias, created_at, finished_at, op, phase, status, device_id"
_METRICS = """
    json_extract(result, '$.ops[0].verdict') AS verdict,
    json_extract(result, '$.ops[0].score') AS score,
    json_extract(result, '$.ops[0].speedup') AS speedup,
    json_extract(result, '$.ops[0].cases.passed') AS passed,
    json_extract(result, '$.ops[0].cases.total') AS total
"""


def _job(row: sqlite3.Row) -> dict:
    job = dict(row)
    job["terminal"] = job["finished_at"] is not None
    return job


class Store:
    def __init__(self, path: Path):
        self.path = path

    @staticmethod
    def _check_schema(conn: sqlite3.Connection) -> bool:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if version == 0 and not tables:
            return True
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
        if version != _DB_VERSION or tables != {"jobs"} or columns != _JOB_FIELDS:
            raise RuntimeError("旧评测数据库或未知模式，请保留原库并使用新的 EVALSVC_DATA_DIR")
        return False

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def start(self) -> None:
        with self.connection() as conn:
            fresh = self._check_schema(conn)
            conn.execute("PRAGMA journal_mode=WAL")
            if fresh:
                conn.executescript(f"BEGIN IMMEDIATE;{_SCHEMA}PRAGMA user_version={_DB_VERSION};COMMIT;")

    def insert(self, job_id: str, filename: str, alias: str, op: str = "unknown") -> None:
        with self.connection() as conn:
            conn.execute(
                """INSERT INTO jobs(job_id, filename, alias, created_at, op, phase, status)
                VALUES (?, ?, ?, ?, ?, 'queued', 'queued')""",
                (job_id, filename, alias, time.time(), op),
            )

    def phase(self, job_id: str, phase: str, op: str, card: int | None = None) -> None:
        with self.connection() as conn:
            conn.execute(
                """UPDATE jobs SET phase=?, op=?, device_id=?, status='running'
                WHERE job_id=? AND finished_at IS NULL""",
                (phase, op, card, job_id),
            )

    def finish(self, job_id: str, status: str, outcome: Outcome) -> None:
        result = json.dumps(outcome.envelope(job_id, status), ensure_ascii=False, allow_nan=False)
        with self.connection() as conn:
            conn.execute(
                """UPDATE jobs SET status=?, phase=?, op=?, finished_at=?, result=?
                WHERE job_id=? AND finished_at IS NULL""",
                (status, status, outcome.op, time.time(), result, job_id),
            )

    def get(self, job_id: str, *, include_result: bool = False) -> dict | None:
        columns = f"{_COLUMNS}, result" if include_result else _COLUMNS
        with self.connection() as conn:
            row = conn.execute(f"SELECT {columns} FROM jobs WHERE job_id=?", (job_id,)).fetchone()
        return _job(row) if row else None

    def recoverable(self) -> list[dict]:
        with self.connection() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM jobs WHERE finished_at IS NULL OR status='cleanup_failed'"
            ).fetchall()
        return [_job(row) for row in rows]

    def history(self, offset: int, limit: int) -> list[dict]:
        with self.connection() as conn:
            rows = conn.execute(
                f"""SELECT {_COLUMNS}, {_METRICS} FROM jobs
                ORDER BY created_at DESC, job_id DESC LIMIT ? OFFSET ?""",
                (limit, offset),
            ).fetchall()
        return [_job(row) for row in rows]

    def compare(self, left: str, right: str) -> list[dict]:
        with self.connection() as conn:
            rows = conn.execute(
                f"""WITH ranked AS (
                    SELECT {_COLUMNS}, {_METRICS}, ROW_NUMBER() OVER (
                        PARTITION BY alias, op ORDER BY finished_at DESC, job_id DESC
                    ) AS position
                    FROM jobs WHERE finished_at IS NOT NULL AND alias IN (?, ?)
                )
                SELECT * FROM ranked WHERE position = 1 ORDER BY op""",
                (left, right),
            ).fetchall()
        by_operator = {}
        for row in rows:
            pair = by_operator.setdefault(row["op"], {"op": row["op"], "left": None, "right": None})
            if row["alias"] == left:
                pair["left"] = _job(row)
            if row["alias"] == right:
                pair["right"] = _job(row)
        return list(by_operator.values())
