"""SQLite storage: tables `patients` and `checkins` (docs/SPEC.md step 8).

Data lives in SUNO_DATA_DIR (default ./data, gitignored): suno.db plus uploads/.
"""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    language    TEXT NOT NULL,
    anchor_text TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS checkins (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id        INTEGER NOT NULL REFERENCES patients(id),
    created_at        TEXT NOT NULL,
    transcript        TEXT NOT NULL,
    symptoms          TEXT NOT NULL,   -- JSON
    features          TEXT NOT NULL,   -- JSON, valid anchor-phrase features
    baseline_status   TEXT NOT NULL,   -- building | ready
    baseline_progress INTEGER NOT NULL,
    z_scores          TEXT NOT NULL,   -- JSON, {} while building
    drift             INTEGER NOT NULL,
    drift_features    TEXT NOT NULL,   -- JSON
    risk              TEXT NOT NULL,
    reasons           TEXT NOT NULL,   -- JSON list
    reply_text_en     TEXT NOT NULL,
    reply_text_native TEXT NOT NULL,
    chat_audio        TEXT NOT NULL,   -- path of the original upload
    anchor_audio      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_checkins_patient ON checkins(patient_id, id);
"""

JSON_COLUMNS = ("symptoms", "features", "z_scores", "drift_features", "reasons")


def data_dir() -> Path:
    d = Path(os.getenv("SUNO_DATA_DIR", "data"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    conn = sqlite3.connect(data_dir() / "suno.db")
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def create_patient(name: str, language: str, anchor_text: str) -> dict:
    with connect() as c:
        cur = c.execute(
            "INSERT INTO patients (name, language, anchor_text, created_at) VALUES (?, ?, ?, ?)",
            (name, language, anchor_text, now()),
        )
        return dict(c.execute("SELECT * FROM patients WHERE id = ?", (cur.lastrowid,)).fetchone())


def get_patient(patient_id: int) -> dict | None:
    with connect() as c:
        row = c.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        return dict(row) if row else None


def list_patients() -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM patients ORDER BY id")]


def _checkin_row(row: sqlite3.Row) -> dict:
    d = dict(row)
    for col in JSON_COLUMNS:
        d[col] = json.loads(d[col])
    d["drift"] = bool(d["drift"])
    return d


def add_checkin(patient_id: int, created_at: str | None = None, **fields) -> dict:
    """created_at defaults to now; the seed script passes past timestamps."""
    values = {k: json.dumps(v, ensure_ascii=False) if k in JSON_COLUMNS else v
              for k, v in fields.items()}
    values["drift"] = int(bool(values["drift"]))
    values.update(patient_id=patient_id, created_at=created_at or now())
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    with connect() as c:
        cur = c.execute(f"INSERT INTO checkins ({cols}) VALUES ({marks})", tuple(values.values()))
        return _checkin_row(
            c.execute("SELECT * FROM checkins WHERE id = ?", (cur.lastrowid,)).fetchone())


def checkin_history(patient_id: int) -> list[dict]:
    """Newest first."""
    with connect() as c:
        rows = c.execute("SELECT * FROM checkins WHERE patient_id = ? ORDER BY id DESC",
                         (patient_id,))
        return [_checkin_row(r) for r in rows]


def anchor_features(patient_id: int) -> list[dict]:
    """Voice features of all stored check-ins, oldest first (baseline = first 5)."""
    with connect() as c:
        rows = c.execute("SELECT features FROM checkins WHERE patient_id = ? ORDER BY id",
                         (patient_id,))
        return [json.loads(r["features"]) for r in rows]
