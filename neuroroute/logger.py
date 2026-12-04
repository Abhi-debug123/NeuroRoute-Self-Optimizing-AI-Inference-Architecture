"""Stores every request in SQLite so the dashboard can show history."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    mode TEXT NOT NULL,
    query TEXT NOT NULL,
    path TEXT,
    final_level TEXT,
    confidence REAL,
    escalations INTEGER,
    llm_calls INTEGER,
    cost REAL,
    latency_ms REAL,
    answer TEXT,
    steps TEXT
)
"""


class RequestLog:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        with self._connect() as con:
            con.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def add(self, mode: str, result: dict) -> None:
        with self._connect() as con:
            con.execute(
                "INSERT INTO requests (ts, mode, query, path, final_level, confidence, escalations, llm_calls,"
                " cost, latency_ms, answer, steps) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"), mode, result["query"],
                    " → ".join(result["path"]), result["final_level"], result.get("confidence"),
                    result["escalations"], result["llm_calls"], result["cost"], result["latency_ms"],
                    result["answer"], json.dumps(result["steps"]),
                ),
            )

    def recent(self, limit: int = 200) -> list[dict]:
        with self._connect() as con:
            con.row_factory = sqlite3.Row
            rows = con.execute("SELECT * FROM requests ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
