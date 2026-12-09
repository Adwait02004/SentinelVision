"""Thread-safe SQLite store for spatial alerts and benchmark history."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from sentinel_vision.schemas import AlertEvent, BenchmarkEntry


class SQLiteEventStore:
    """Persists alert events and ONNX/PyTorch benchmark runs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    rule_id TEXT NOT NULL,
                    rule_name TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL,
                    message TEXT NOT NULL,
                    dwell_sec REAL,
                    speed_kmh REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_alerts(self, events: list[AlertEvent]) -> None:
        if not events:
            return
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO alerts
                (id, timestamp, event_type, severity, rule_id, rule_name, track_id,
                 class_name, message, dwell_sec, speed_kmh)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e.id,
                        e.timestamp.isoformat(),
                        e.event_type,
                        e.severity.value,
                        e.rule_id,
                        e.rule_name,
                        e.track_id,
                        e.class_name,
                        e.message,
                        e.dwell_sec,
                        e.speed_kmh,
                    )
                    for e in events
                ],
            )
            conn.commit()

    def list_alerts(self, limit: int = 50, severity: str | None = None) -> list[AlertEvent]:
        with self._lock, self._connect() as conn:
            if severity:
                rows = conn.execute(
                    "SELECT * FROM alerts WHERE severity = ? ORDER BY timestamp DESC LIMIT ?",
                    (severity, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [
            AlertEvent(
                id=r["id"],
                timestamp=r["timestamp"],
                event_type=r["event_type"],
                severity=r["severity"],
                rule_id=r["rule_id"],
                rule_name=r["rule_name"],
                track_id=r["track_id"],
                class_name=r["class_name"],
                message=r["message"],
                dwell_sec=r["dwell_sec"],
                speed_kmh=r["speed_kmh"],
            )
            for r in rows
        ]

    def save_benchmarks(self, entries: list[BenchmarkEntry]) -> None:
        payload = json.dumps([e.model_dump(mode="json") for e in entries])
        with self._lock, self._connect() as conn:
            conn.execute("INSERT INTO benchmarks (payload_json) VALUES (?)", (payload,))
            conn.commit()

    def get_latest_benchmarks(self) -> list[BenchmarkEntry]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM benchmarks ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return []
        data = json.loads(row["payload_json"])
        return [BenchmarkEntry.model_validate(item) for item in data]
