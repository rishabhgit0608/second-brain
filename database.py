"""
database.py — SQLite setup and CRUD operations.

All entries and weekly reviews are persisted here. We use the standard
sqlite3 module (no ORM) to keep the dependency footprint small.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

DB_PATH = Path("second_brain.db")


# ---------------------------------------------------------------------------
# Connection helpers
# ---------------------------------------------------------------------------

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row          # access columns by name
    conn.execute("PRAGMA journal_mode=WAL")  # better concurrent read perf
    return conn


def init_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    conn = get_connection()
    cur = conn.cursor()

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS entries (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            content     TEXT    NOT NULL,
            source_type TEXT    NOT NULL DEFAULT 'note',
            tags        TEXT    NOT NULL DEFAULT '[]',   -- JSON array
            summary     TEXT,
            created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S', 'now'))
        );

        CREATE TABLE IF NOT EXISTS reviews (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            week_start  TEXT NOT NULL,
            week_end    TEXT NOT NULL,
            content     TEXT NOT NULL,
            created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S', 'now'))
        );

        CREATE INDEX IF NOT EXISTS idx_entries_created ON entries(created_at);
        CREATE INDEX IF NOT EXISTS idx_entries_source  ON entries(source_type);
    """)

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Row → dict helper
# ---------------------------------------------------------------------------

def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    if "tags" in d and isinstance(d["tags"], str):
        try:
            d["tags"] = json.loads(d["tags"])
        except (json.JSONDecodeError, TypeError):
            d["tags"] = []
    return d


# ---------------------------------------------------------------------------
# Entries CRUD
# ---------------------------------------------------------------------------

def create_entry(
    content: str,
    source_type: str,
    tags: list,
    summary: Optional[str] = None,
    created_at: Optional[str] = None,   # explicit timestamp for seeding
) -> dict:
    conn = get_connection()
    cur = conn.cursor()

    if created_at:
        cur.execute(
            "INSERT INTO entries (content, source_type, tags, summary, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (content, source_type, json.dumps(tags), summary, created_at),
        )
    else:
        cur.execute(
            "INSERT INTO entries (content, source_type, tags, summary) "
            "VALUES (?, ?, ?, ?)",
            (content, source_type, json.dumps(tags), summary),
        )

    entry_id = cur.lastrowid
    conn.commit()

    cur.execute("SELECT * FROM entries WHERE id = ?", (entry_id,))
    entry = _row_to_dict(cur.fetchone())
    conn.close()
    return entry


def get_entry(entry_id: int) -> Optional[dict]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM entries WHERE id = ?", (entry_id,))
    row = cur.fetchone()
    conn.close()
    return _row_to_dict(row) if row else None


def get_entries(
    tags: Optional[list] = None,
    source_type: Optional[str] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: int = 100,
) -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()

    query = "SELECT * FROM entries WHERE 1=1"
    params: list = []

    if source_type:
        query += " AND source_type = ?"
        params.append(source_type)
    if start_date:
        query += " AND created_at >= ?"
        params.append(start_date)
    if end_date:
        query += " AND created_at <= ?"
        params.append(end_date)

    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)

    cur.execute(query, params)
    entries = [_row_to_dict(row) for row in cur.fetchall()]
    conn.close()

    # Tag filtering happens in Python because tags are stored as JSON
    if tags:
        entries = [
            e for e in entries
            if any(t in e["tags"] for t in tags)
        ]

    return entries


def get_entries_for_week(days: int = 7) -> list[dict]:
    """Return all entries from the last `days` days, oldest first."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM entries "
        "WHERE created_at >= datetime('now', ? || ' days') "
        "ORDER BY created_at ASC",
        (f"-{days}",),
    )
    entries = [_row_to_dict(row) for row in cur.fetchall()]
    conn.close()
    return entries


def count_entries() -> int:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM entries")
    count = cur.fetchone()[0]
    conn.close()
    return count


# ---------------------------------------------------------------------------
# Reviews CRUD
# ---------------------------------------------------------------------------

def save_review(week_start: str, week_end: str, content: str) -> dict:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO reviews (week_start, week_end, content) VALUES (?, ?, ?)",
        (week_start, week_end, content),
    )
    review_id = cur.lastrowid
    conn.commit()
    cur.execute("SELECT * FROM reviews WHERE id = ?", (review_id,))
    review = dict(cur.fetchone())
    conn.close()
    return review


def get_reviews() -> list[dict]:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT * FROM reviews ORDER BY created_at DESC")
    reviews = [dict(row) for row in cur.fetchall()]
    conn.close()
    return reviews
