"""Tests for the v0.1 SQLite skeleton (task 1 only).

Every test uses pytest's ``tmp_path``; nothing touches D:\\.delta_harness
or the real project ledger.
"""

from __future__ import annotations

import sqlite3

import pytest

from delta_harness.ledger.db import (
    GLOBAL_USAGE_SCHEMA_PATH,
    LEDGER_SCHEMA_PATH,
    connect,
    init_global_usage_db,
    init_ledger_db,
)

EXPECTED_LEDGER_TABLES = {
    "sessions",
    "epoch_snapshots",
    "execution_transcript",
    "plan_artifacts",
    "agent_learnings",
    "tasks",
    "file_registry",
    "file_blobs",
    "file_ledger",
    "action_receipts",
    "agent_tasks",
    "file_mutex_locks",
    "blackboard_entries",
    "workflow_steps",
    "lane_bindings",
}

EXPECTED_GLOBAL_TABLES = {
    "llm_usage_events",
    "exchange_rates",
    "model_pricing_history",
}

# (name, type, notnull, pk) in PRD order, from PRD section 6.2.
EXPECTED_LLM_USAGE_EVENTS_COLUMNS = [
    ("request_id", "TEXT", 1, 2),
    ("project_hash", "TEXT", 1, 0),
    ("session_id", "TEXT", 1, 0),
    ("execution_mode", "TEXT", 1, 0),
    ("agent_tier", "TEXT", 1, 0),
    ("source", "TEXT", 1, 1),
    ("provider", "TEXT", 1, 0),
    ("model_id", "TEXT", 1, 0),
    ("raw_input_tokens", "INTEGER", 0, 0),
    ("gateway_buffer_applied", "INTEGER", 1, 0),
    ("gateway_version", "TEXT", 0, 0),
    ("input_tokens", "INTEGER", 0, 0),
    ("cached_tokens", "INTEGER", 0, 0),
    ("output_tokens", "INTEGER", 0, 0),
    ("tier0_saved_tokens_est", "INTEGER", 1, 0),
    ("esgl_saved_tokens_est", "INTEGER", 1, 0),
    ("cost_usd_est", "REAL", 0, 0),
    ("usage_status", "TEXT", 1, 0),
    ("latency_ms", "INTEGER", 0, 0),
    ("recorded_date", "TEXT", 1, 0),
    ("created_at", "TEXT", 1, 0),
    ("task_id", "TEXT", 0, 0),
    ("run_id", "TEXT", 0, 0),
    ("scenario", "TEXT", 0, 0),
    ("variant", "TEXT", 0, 0),
    ("lane", "TEXT", 0, 0),
    ("epoch_number", "INTEGER", 0, 0),
    ("flush_reason", "TEXT", 0, 0),
    ("reasoning_tokens", "INTEGER", 0, 0),
    ("cache_write_tokens", "INTEGER", 0, 0),
    ("rehydration_count", "INTEGER", 1, 0),
    ("attempts", "INTEGER", 1, 0),
    ("failed_attempts_json", "TEXT", 1, 0),
]

EXPECTED_MODEL_PRICING_HISTORY_COLUMNS = [
    ("pricing_id", "INTEGER", 0, 1),
    ("model_id", "TEXT", 1, 0),
    ("provider", "TEXT", 1, 0),
    ("currency", "TEXT", 1, 0),
    ("price_miss_per_1m", "REAL", 1, 0),
    ("price_hit_per_1m", "REAL", 1, 0),
    ("price_write_per_1m", "REAL", 1, 0),
    ("price_out_per_1m", "REAL", 1, 0),
    ("effective_from", "TEXT", 1, 0),
]


def _table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row["name"] for row in rows}


def _columns(conn: sqlite3.Connection, table: str) -> list[tuple[str, str, int, int]]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return [(row["name"], row["type"], row["notnull"], row["pk"]) for row in rows]


def test_schema_files_exist_next_to_db_module() -> None:
    assert LEDGER_SCHEMA_PATH.is_file()
    assert GLOBAL_USAGE_SCHEMA_PATH.is_file()


def test_ledger_schema_can_be_created_twice(tmp_path) -> None:
    db_path = tmp_path / "ledger.db"

    init_ledger_db(db_path)
    init_ledger_db(db_path)

    conn = connect(db_path)
    try:
        assert _table_names(conn) == EXPECTED_LEDGER_TABLES
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert {
            "idx_transcript_session_lane_window",
            "idx_plans_session_status",
            "idx_learnings_status_hits",
            "idx_file_ledger_session",
            "idx_receipts_session",
            "idx_agent_tasks_status",
            "idx_lane_bindings_session",
            "idx_blackboard_session",
        } <= indexes
    finally:
        conn.close()


def test_global_usage_schema_can_be_created_twice(tmp_path) -> None:
    db_path = tmp_path / "global_usage.db"

    init_global_usage_db(db_path)
    init_global_usage_db(db_path)

    conn = connect(db_path)
    try:
        assert _table_names(conn) == EXPECTED_GLOBAL_TABLES
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        indexes = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert {"idx_usage_date_source", "idx_usage_session"} <= indexes
    finally:
        conn.close()


def test_global_usage_migration_adds_rehydration_count_to_legacy_db(
    tmp_path,
) -> None:
    db_path = tmp_path / "legacy_usage.db"
    legacy_sql = GLOBAL_USAGE_SCHEMA_PATH.read_text(encoding="utf-8").replace(
        "    rehydration_count INTEGER NOT NULL DEFAULT 0,\n", ""
    )
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(legacy_sql)
        conn.execute(
            "INSERT INTO llm_usage_events "
            "(request_id, project_hash, session_id, execution_mode, agent_tier, "
            "source, provider, model_id, recorded_date) "
            "VALUES ('legacy-1', 'proj', 'S-old', 'coding', 'executor', "
            "'delta_harness', 'kenari', 'kenari/test-executor', '2026-01-01')"
        )
        conn.commit()
        before = [row[1] for row in conn.execute("PRAGMA table_info(llm_usage_events)")]
        assert "rehydration_count" not in before
    finally:
        conn.close()

    init_global_usage_db(db_path)
    init_global_usage_db(db_path)
    conn = connect(db_path)
    try:
        columns = {
            row["name"]: row for row in conn.execute("PRAGMA table_info(llm_usage_events)")
        }
        assert columns["rehydration_count"]["type"] == "INTEGER"
        assert columns["rehydration_count"]["notnull"] == 1
        assert columns["rehydration_count"]["dflt_value"] == "0"
        row = conn.execute(
            "SELECT rehydration_count FROM llm_usage_events WHERE request_id = 'legacy-1'"
        ).fetchone()
        assert row["rehydration_count"] == 0
    finally:
        conn.close()


def test_global_usage_migration_adds_attempt_columns_to_legacy_db(
    tmp_path,
) -> None:
    db_path = tmp_path / "legacy_usage_attempts.db"
    legacy_sql = GLOBAL_USAGE_SCHEMA_PATH.read_text(encoding="utf-8")
    for line in (
        "    rehydration_count INTEGER NOT NULL DEFAULT 0,\n",
        "    attempts INTEGER NOT NULL DEFAULT 1,\n",
        "    failed_attempts_json TEXT NOT NULL DEFAULT '[]',\n",
    ):
        legacy_sql = legacy_sql.replace(line, "")
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(legacy_sql)
        conn.execute(
            "INSERT INTO llm_usage_events "
            "(request_id, project_hash, session_id, execution_mode, agent_tier, "
            "source, provider, model_id, recorded_date) "
            "VALUES ('legacy-2', 'proj', 'S-old', 'coding', 'executor', "
            "'delta_harness', 'kenari', 'kenari/test-executor', '2026-01-01')"
        )
        conn.commit()
        before = [row[1] for row in conn.execute("PRAGMA table_info(llm_usage_events)")]
        assert "attempts" not in before
        assert "failed_attempts_json" not in before
    finally:
        conn.close()

    init_global_usage_db(db_path)
    init_global_usage_db(db_path)
    conn = connect(db_path)
    try:
        columns = {
            row["name"]: row for row in conn.execute("PRAGMA table_info(llm_usage_events)")
        }
        assert columns["attempts"]["type"] == "INTEGER"
        assert columns["attempts"]["notnull"] == 1
        assert columns["attempts"]["dflt_value"] == "1"
        assert columns["failed_attempts_json"]["type"] == "TEXT"
        assert columns["failed_attempts_json"]["notnull"] == 1
        assert columns["failed_attempts_json"]["dflt_value"] == "'[]'"
        row = conn.execute(
            "SELECT attempts, failed_attempts_json FROM llm_usage_events "
            "WHERE request_id = 'legacy-2'"
        ).fetchone()
        assert row["attempts"] == 1
        assert row["failed_attempts_json"] == "[]"
    finally:
        conn.close()


def test_ledger_migration_adds_file_ledger_promotion_columns(tmp_path) -> None:
    db_path = tmp_path / "legacy_ledger.db"
    legacy_sql = LEDGER_SCHEMA_PATH.read_text(encoding="utf-8").replace(
        "    promote_pending INTEGER NOT NULL DEFAULT 0,\n"
        "    promote_ranges TEXT NOT NULL DEFAULT '',\n",
        "",
    )
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(legacy_sql)
        before = [row[1] for row in conn.execute("PRAGMA table_info(file_ledger)")]
        assert "promote_pending" not in before
        assert "promote_ranges" not in before
    finally:
        conn.close()

    init_ledger_db(db_path)
    init_ledger_db(db_path)
    conn = connect(db_path)
    try:
        columns = {
            row["name"]: row for row in conn.execute("PRAGMA table_info(file_ledger)")
        }
        assert columns["promote_pending"]["notnull"] == 1
        assert columns["promote_pending"]["dflt_value"] == "0"
        assert columns["promote_ranges"]["type"] == "TEXT"
        assert columns["promote_ranges"]["notnull"] == 1
        assert columns["promote_ranges"]["dflt_value"] == "''"
    finally:
        conn.close()


def test_lane_bindings_table_is_created_and_cascades(tmp_path) -> None:
    db_path = tmp_path / "ledger.db"
    init_ledger_db(db_path)
    conn = connect(db_path)
    try:
        conn.execute(
            "INSERT INTO sessions (session_id, active_mode, pinned_prefix_hash) "
            "VALUES ('S-lane', 'coding', 'hash')"
        )
        conn.execute(
            "INSERT INTO lane_bindings "
            "(session_id, lane, role, model_id, pinned_prefix_hash) "
            "VALUES ('S-lane', 'planner', 'planner', 'p/m', 'h')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO lane_bindings "
                "(session_id, lane, role, model_id, pinned_prefix_hash) "
                "VALUES ('missing', 'executor', 'executor', 'p/m', 'h')"
            )
        conn.execute("DELETE FROM sessions WHERE session_id = 'S-lane'")
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM lane_bindings WHERE session_id = 'S-lane'"
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_foreign_keys_are_enabled_on_every_connection(tmp_path) -> None:
    db_path = tmp_path / "ledger.db"
    init_ledger_db(db_path)

    first = connect(db_path)
    second = connect(db_path)
    try:
        assert first.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert second.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert first.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert second.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
        assert first.execute("PRAGMA synchronous").fetchone()[0] == 1  # NORMAL
    finally:
        first.close()
        second.close()


def test_foreign_keys_are_enforced_and_cascade(tmp_path) -> None:
    db_path = tmp_path / "ledger.db"
    init_ledger_db(db_path)

    conn = connect(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO epoch_snapshots "
                "(session_id, epoch_number, mode_at_epoch, pinned_prefix_hash) "
                "VALUES ('missing-session', 1, 'coding', 'hash')"
            )

        conn.execute(
            "INSERT INTO sessions (session_id, active_mode, pinned_prefix_hash) "
            "VALUES ('S-1', 'coding', 'hash')"
        )
        conn.execute(
            "INSERT INTO epoch_snapshots "
            "(session_id, epoch_number, mode_at_epoch, pinned_prefix_hash) "
            "VALUES ('S-1', 1, 'coding', 'hash')"
        )
        conn.execute("DELETE FROM sessions WHERE session_id = 'S-1'")
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM epoch_snapshots WHERE session_id = 'S-1'"
            ).fetchone()[0]
            == 0
        )
    finally:
        conn.close()


def test_llm_usage_events_columns_match_prd(tmp_path) -> None:
    db_path = tmp_path / "global_usage.db"
    init_global_usage_db(db_path)

    conn = connect(db_path)
    try:
        assert _columns(conn, "llm_usage_events") == EXPECTED_LLM_USAGE_EVENTS_COLUMNS
    finally:
        conn.close()


def test_model_pricing_history_columns_match_prd(tmp_path) -> None:
    db_path = tmp_path / "global_usage.db"
    init_global_usage_db(db_path)

    conn = connect(db_path)
    try:
        assert (
            _columns(conn, "model_pricing_history")
            == EXPECTED_MODEL_PRICING_HISTORY_COLUMNS
        )
    finally:
        conn.close()


def test_tasks_table_precedes_foreign_key_referencing_tables(tmp_path) -> None:
    db_path = tmp_path / "ledger.db"
    init_ledger_db(db_path)

    conn = connect(db_path)
    try:
        table_order = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
            )
        ]
        assert table_order.index("tasks") < table_order.index("execution_transcript")
        assert table_order.index("tasks") < table_order.index("plan_artifacts")
        assert table_order.index("file_blobs") < table_order.index("file_ledger")
    finally:
        conn.close()


@pytest.mark.parametrize("table", ["execution_transcript", "plan_artifacts"])
def test_task_id_foreign_key_targets_tasks(tmp_path, table: str) -> None:
    db_path = tmp_path / "ledger.db"
    init_ledger_db(db_path)

    conn = connect(db_path)
    try:
        foreign_keys = conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
        task_fk = [row for row in foreign_keys if row["from"] == "task_id"]
        assert len(task_fk) == 1
        assert task_fk[0]["table"] == "tasks"
        assert task_fk[0]["to"] == "task_id"
        assert task_fk[0]["on_delete"].upper() == "SET NULL"
    finally:
        conn.close()


def test_ledger_migration_adds_plan_approval_binding_columns(tmp_path) -> None:
    db_path = tmp_path / "legacy_plan.db"
    legacy_sql = LEDGER_SCHEMA_PATH.read_text(encoding="utf-8").replace(
        "    plan_sha256 TEXT NOT NULL DEFAULT '',\n"
        "    approved_by TEXT,\n"
        "    approved_at TEXT,\n"
        "    approval_hash TEXT,\n",
        "",
    )
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(legacy_sql)
        before = {
            row[1] for row in conn.execute("PRAGMA table_info(plan_artifacts)")
        }
        assert "plan_sha256" not in before
        assert "approved_by" not in before
        assert "approved_at" not in before
        assert "approval_hash" not in before
    finally:
        conn.close()

    init_ledger_db(db_path)
    init_ledger_db(db_path)
    conn = connect(db_path)
    try:
        columns = {
            row["name"]: row
            for row in conn.execute("PRAGMA table_info(plan_artifacts)")
        }
        assert columns["plan_sha256"]["type"] == "TEXT"
        assert columns["plan_sha256"]["notnull"] == 1
        assert columns["plan_sha256"]["dflt_value"] == "''"
        assert columns["approved_by"]["type"] == "TEXT"
        assert columns["approved_at"]["type"] == "TEXT"
        assert columns["approval_hash"]["type"] == "TEXT"
    finally:
        conn.close()

def test_sessions_title_column_and_legacy_migration(tmp_path) -> None:
    db_path = tmp_path / "ledger.db"
    init_ledger_db(db_path)
    conn = connect(db_path)
    try:
        columns = [row[0] for row in _columns(conn, "sessions")]
        assert "title" in columns
        conn.execute(
            "INSERT INTO sessions (session_id, active_mode, pinned_prefix_hash) "
            "VALUES ('S-title', 'coding', 'hash')"
        )
        title = conn.execute(
            "SELECT title FROM sessions WHERE session_id = 'S-title'"
        ).fetchone()[0]
        assert title == ""
    finally:
        conn.close()

    legacy_path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(legacy_path)
    try:
        legacy.execute(
            "CREATE TABLE sessions ("
            "session_id TEXT PRIMARY KEY, "
            "active_mode TEXT NOT NULL CHECK (active_mode IN ('coding', 'workflow', 'multi-agent')), "
            "status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'paused', 'completed', 'aborted')), "
            "pinned_prefix_hash TEXT NOT NULL, "
            "total_turns INTEGER NOT NULL DEFAULT 0, "
            "total_tokens_used INTEGER NOT NULL DEFAULT 0, "
            "created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')), "
            "updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))"
        )
        legacy.execute(
            "INSERT INTO sessions (session_id, active_mode, pinned_prefix_hash) "
            "VALUES ('S-legacy', 'coding', 'hash')"
        )
        legacy.commit()
    finally:
        legacy.close()
    init_ledger_db(legacy_path)
    migrated = connect(legacy_path)
    try:
        columns = [row[0] for row in _columns(migrated, "sessions")]
        assert "title" in columns
        assert migrated.execute(
            "SELECT title FROM sessions WHERE session_id = 'S-legacy'"
        ).fetchone()[0] == ""
    finally:
        migrated.close()
