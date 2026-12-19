"""Riwayat prediksi di SQLite (Bab 3.5.3)."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    input_text TEXT NOT NULL,
    predicted_intent TEXT NOT NULL,
    model_version TEXT NOT NULL,
    pipeline_latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
)
"""
COLUMNS = ("id", "input_text", "predicted_intent", "model_version", "pipeline_latency_ms", "created_at")


class History:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path)

    def add(self, text, intent, version, latency_ms):
        created = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                "INSERT INTO predictions (input_text, predicted_intent, model_version, pipeline_latency_ms, created_at)"
                " VALUES (?, ?, ?, ?, ?)", (text, intent, version, latency_ms, created))
            return cursor.lastrowid, created

    def page(self, limit, offset):
        with closing(self._connect()) as db:
            total = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            rows = db.execute(f"SELECT {', '.join(COLUMNS)} FROM predictions ORDER BY id DESC LIMIT ? OFFSET ?",
                              (limit, offset)).fetchall()
        return total, [dict(zip(COLUMNS, row)) for row in rows]
