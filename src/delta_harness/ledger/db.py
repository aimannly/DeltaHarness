"""SQLite connection helpers and schema initialisation.

This module only covers the database skeleton required by v0.1 task 1:
creating the per-project ledger database and the global usage database
using the exact schemas from PRD sections 6.1 and 6.2.

Callers must always pass an explicit database path; there is no implicit
default to ``D:\\.delta_harness`` so tests and development runs stay inside
temporary directories.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

_SCHEMA_DIR = Path(__file__).resolve().parent
LEDGER_SCHEMA_PATH = _SCHEMA_DIR / "ledger_schema.sql"
GLOBAL_USAGE_SCHEMA_PATH = _SCHEMA_DIR / "global_usage_schema.sql"


def _configure_connection(conn: sqlite3.Connection) -> None:
    """Apply the PRAGMAs that SQLite requires to be reset per connection."""
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with the per-connection PRAGMAs applied."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    _configure_connection(conn)
    return conn


def _init_db(db_path: str | Path, schema_path: Path) -> Path:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(path)
    try:
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        # Re-apply after executescript so the connection's PRAGMAs are
        # guaranteed to be active even if the script contained its own.
        _configure_connection(conn)
        conn.commit()
    finally:
        conn.close()
    return path


def init_ledger_db(db_path: str | Path) -> Path:
    """Create or verify the per-project ledger schema at ``db_path``.

    Safe to call repeatedly: the schema is written with IF NOT EXISTS.
    """
    return _init_db(db_path, LEDGER_SCHEMA_PATH)


def init_global_usage_db(db_path: str | Path) -> Path:
    """Create or verify the global usage telemetry schema at ``db_path``.

    Safe to call repeatedly: the schema is written with IF NOT EXISTS.
    """
    return _init_db(db_path, GLOBAL_USAGE_SCHEMA_PATH)
