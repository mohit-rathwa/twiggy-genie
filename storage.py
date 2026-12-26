"""SQLite WAL persistence layer with separate read and write transactions."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;
PRAGMA busy_timeout=10000;
CREATE TABLE IF NOT EXISTS users(
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE,
    salt BLOB,
    password BLOB,
    token TEXT UNIQUE,
    state TEXT
);
CREATE TABLE IF NOT EXISTS orders(
    id TEXT PRIMARY KEY,
    owner INTEGER REFERENCES users(id),
    created REAL,
    cancelled INTEGER,
    snapshot TEXT
);
CREATE TABLE IF NOT EXISTS group_carts(
    code TEXT PRIMARY KEY,
    owner INTEGER REFERENCES users(id),
    city TEXT NOT NULL,
    budget INTEGER NOT NULL,
    members TEXT NOT NULL,
    items TEXT NOT NULL,
    pending TEXT,
    created REAL NOT NULL,
    updated REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_orders_owner_created ON orders(owner, created DESC);
"""

_initialized_paths: set[str] = set()
_schema_lock = threading.Lock()


def get_db_path() -> str:
    """Resolve current SQLite database path from DB environment variable."""
    return os.getenv("DB", "twig.db")


def ensure_schema(db_path: str) -> None:
    """Initialize SQLite schema and WAL pragmas once per database path."""
    resolved = str(Path(db_path).resolve()) if db_path != ":memory:" else db_path
    with _schema_lock:
        if resolved in _initialized_paths and (
            db_path == ":memory:" or os.path.exists(db_path)
        ):
            return
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(db_path, timeout=10, check_same_thread=False)
        try:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()
        finally:
            conn.close()
        _initialized_paths.add(resolved)


@contextmanager
def db(write: bool = True):
    """Open a SQLite connection; write=True serializes via BEGIN IMMEDIATE."""
    db_path = get_db_path()
    ensure_schema(db_path)
    conn = sqlite3.connect(db_path, timeout=10, check_same_thread=False)
    try:
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA foreign_keys=ON")
        if write:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
        else:
            yield conn
    finally:
        conn.close()


@contextmanager
def session(uid_var: ContextVar[int], write: bool = True):
    """Load and optionally persist a user's JSON state inside a transaction."""
    user_id = uid_var.get()
    with db(write=write) as conn:
        row = conn.execute("SELECT state FROM users WHERE id=?", (user_id,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown user {user_id}")
        state = json.loads(row[0])
        yield state, conn
        if write:
            conn.execute(
                "UPDATE users SET state=? WHERE id=?",
                (json.dumps(state, ensure_ascii=False), user_id),
            )
