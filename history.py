import os
import json
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_FILE = os.path.join(BASE_DIR, "history.db")


def _connect():
    """Open the history database and make sure the table exists."""
    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            asked_at TEXT,
            scope TEXT,
            question TEXT,
            answer TEXT,
            sources TEXT
        )
        """
    )
    return conn


def save_qa(question, answer, source_labels, scope):
    """Save one question and its answer."""
    conn = _connect()
    conn.execute(
        "INSERT INTO history (asked_at, scope, question, answer, sources) "
        "VALUES (?, ?, ?, ?, ?)",
        (
            datetime.now().strftime("%d %b %Y, %I:%M %p"),
            scope,
            question,
            answer,
            json.dumps(source_labels)
        )
    )
    conn.commit()
    conn.close()


def get_history(limit=50):
    """Return the most recent entries, newest first."""
    conn = _connect()
    rows = conn.execute(
        "SELECT asked_at, scope, question, answer, sources "
        "FROM history ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()

    return [
        {
            "asked_at": r[0],
            "scope": r[1],
            "question": r[2],
            "answer": r[3],
            "sources": json.loads(r[4])
        }
        for r in rows
    ]


def clear_history():
    """Delete all saved history."""
    conn = _connect()
    conn.execute("DELETE FROM history")
    conn.commit()
    conn.close()