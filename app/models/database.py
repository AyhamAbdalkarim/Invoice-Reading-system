"""
SQLite database for vendor templates and human corrections.
Provides a lightweight persistence layer for the learning system.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from app.config import settings


class Database:
    """Thread-safe SQLite wrapper for vendor templates and corrections."""

    _local = threading.local()

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = str(db_path or settings.DATABASE_PATH)
        self._init_schema()

    # ── Connection management ───────────────────────────────────────────
    def _get_conn(self) -> sqlite3.Connection:
        """Return a per-thread connection."""
        if not hasattr(self._local, "conn") or self._local.conn is None:
            self._local.conn = sqlite3.connect(self.db_path)
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    def _init_schema(self) -> None:
        conn = self._get_conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS vendor_templates (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                vendor_name TEXT NOT NULL,
                patterns    TEXT NOT NULL,  -- JSON blob
                field_hints TEXT NOT NULL DEFAULT '{}',
                sample_count INTEGER DEFAULT 1,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS corrections (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                filename     TEXT NOT NULL,
                original     TEXT NOT NULL,  -- JSON
                corrected    TEXT NOT NULL,  -- JSON
                notes        TEXT DEFAULT '',
                applied      INTEGER DEFAULT 0,
                created_at   TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_vendor_name
                ON vendor_templates(vendor_name);
        """)
        conn.commit()

    # ── Vendor templates ────────────────────────────────────────────────
    def save_vendor_template(
        self, vendor_name: str, patterns: dict[str, Any], field_hints: dict[str, Any]
    ) -> int:
        conn = self._get_conn()
        now = datetime.utcnow().isoformat()

        existing = conn.execute(
            "SELECT id, sample_count FROM vendor_templates WHERE vendor_name = ?",
            (vendor_name,),
        ).fetchone()

        if existing:
            conn.execute(
                """UPDATE vendor_templates
                   SET patterns = ?, field_hints = ?,
                       sample_count = sample_count + 1, updated_at = ?
                   WHERE id = ?""",
                (json.dumps(patterns), json.dumps(field_hints), now, existing["id"]),
            )
            conn.commit()
            return existing["id"]
        else:
            cur = conn.execute(
                """INSERT INTO vendor_templates
                   (vendor_name, patterns, field_hints, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (vendor_name, json.dumps(patterns), json.dumps(field_hints), now, now),
            )
            conn.commit()
            return cur.lastrowid  # type: ignore[return-value]

    def get_vendor_template(self, vendor_name: str) -> Optional[dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM vendor_templates WHERE vendor_name = ?", (vendor_name,)
        ).fetchone()
        if row:
            return {
                "id": row["id"],
                "vendor_name": row["vendor_name"],
                "patterns": json.loads(row["patterns"]),
                "field_hints": json.loads(row["field_hints"]),
                "sample_count": row["sample_count"],
            }
        return None

    def get_all_vendor_names(self) -> list[str]:
        conn = self._get_conn()
        rows = conn.execute("SELECT DISTINCT vendor_name FROM vendor_templates").fetchall()
        return [r["vendor_name"] for r in rows]

    # ── Corrections ─────────────────────────────────────────────────────
    def save_correction(
        self, filename: str, original: dict, corrected: dict, notes: str = ""
    ) -> int:
        conn = self._get_conn()
        now = datetime.utcnow().isoformat()
        cur = conn.execute(
            """INSERT INTO corrections (filename, original, corrected, notes, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (filename, json.dumps(original), json.dumps(corrected), notes, now),
        )
        conn.commit()
        return cur.lastrowid  # type: ignore[return-value]

    def get_unapplied_corrections(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT * FROM corrections WHERE applied = 0 ORDER BY created_at"
        ).fetchall()
        return [
            {
                "id": r["id"],
                "filename": r["filename"],
                "original": json.loads(r["original"]),
                "corrected": json.loads(r["corrected"]),
                "notes": r["notes"],
            }
            for r in rows
        ]

    def mark_correction_applied(self, correction_id: int) -> None:
        conn = self._get_conn()
        conn.execute("UPDATE corrections SET applied = 1 WHERE id = ?", (correction_id,))
        conn.commit()


# Module-level singleton
db = Database()




