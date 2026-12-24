"""
database.py - SQLite accident record store.

Auto-creates database/accidents.db and its tables on first use.

Usage:
    from src.database import Database
    db = Database()
    accident_id = db.insert_accident({...})
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from config import CONFIG
from src.logger import get_logger

log = get_logger("database")

SCHEMA = """
CREATE TABLE IF NOT EXISTS accidents (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    camera_name     TEXT,
    source          TEXT,
    latitude        REAL,
    longitude       REAL,
    address         TEXT,
    confidence      REAL,
    score           INTEGER,
    reasons         TEXT,
    vehicles        TEXT,
    image_path      TEXT,
    video_path      TEXT,
    alert_email     INTEGER DEFAULT 0,
    alert_sms       INTEGER DEFAULT 0,
    alert_mode      TEXT,
    created_at      TEXT    DEFAULT (datetime('now', 'localtime'))
);
CREATE INDEX IF NOT EXISTS idx_accidents_time ON accidents (timestamp);
"""


class DatabaseError(RuntimeError):
    pass


class Database:
    def __init__(self, path: Optional[str] = None) -> None:
        db_path = CONFIG.resolve(path or CONFIG.database.path)
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        try:
            self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self.conn.row_factory = sqlite3.Row
            self.conn.executescript(SCHEMA)
            self.conn.commit()
        except sqlite3.Error as exc:
            raise DatabaseError(
                f"Cannot open/create database at {db_path}: {exc}") from exc
        log.info("Database ready: %s", db_path)

    # ------------------------------------------------------------------
    def insert_accident(self, record: dict[str, Any]) -> int:
        cols = ("timestamp", "camera_name", "source", "latitude", "longitude",
                "address", "confidence", "score", "reasons", "vehicles",
                "image_path", "video_path", "alert_email", "alert_sms",
                "alert_mode")
        values = [record.get(c) for c in cols]
        try:
            cur = self.conn.execute(
                f"INSERT INTO accidents ({', '.join(cols)}) "
                f"VALUES ({', '.join('?' * len(cols))})", values)
            self.conn.commit()
            log.info("Accident #%d stored in database", cur.lastrowid)
            return int(cur.lastrowid)
        except sqlite3.Error as exc:
            raise DatabaseError(f"Insert failed: {exc}") from exc

    def update_alert_status(self, accident_id: int,
                            email: bool, sms: bool, mode: str) -> None:
        self.conn.execute(
            "UPDATE accidents SET alert_email=?, alert_sms=?, alert_mode=? "
            "WHERE id=?", (int(email), int(sms), mode, accident_id))
        self.conn.commit()

    # ------------------------------------------------------------------
    def all_accidents(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM accidents ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM accidents").fetchone()[0]

    def close(self) -> None:
        self.conn.close()


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
