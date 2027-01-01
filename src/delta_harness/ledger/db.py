"""SQLite connection helpers, schema initialisation and v0.1 insert helpers.

All connections opened through :func:`connect` receive the PRAGMAs required by
the PRD (``synchronous=NORMAL``, ``foreign_keys=ON``, ``busy_timeout=5000``).
Lock-style operations must run inside :func:`immediate_transaction`
(``BEGIN IMMEDIATE``).

Insert helpers only accept :class:`~delta_harness.compiler.vault.ScrubbedText`
for free-text columns so secrets cannot reach SQLite by accident.  Callers
remain responsible for committing/transaction boundaries.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import sqlite3
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import ScrubbedText, sanitize_surrogates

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
    """Create or migrate the per-project ledger schema at ``db_path``.

    Safe to call repeatedly: the schema is written with IF NOT EXISTS and
    legacy databases get additive ``ALTER TABLE`` migrations without losing
    existing rows.
    """
    path = _init_db(db_path, LEDGER_SCHEMA_PATH)
    conn = connect(path)
    try:
        columns = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(file_ledger)").fetchall()
        }
        changed = False
        session_columns = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
        }
        if "title" not in session_columns:
            conn.execute(
                "ALTER TABLE sessions ADD COLUMN title TEXT NOT NULL DEFAULT ''"
            )
            changed = True
        if "promote_pending" not in columns:
            conn.execute(
                "ALTER TABLE file_ledger "
                "ADD COLUMN promote_pending INTEGER NOT NULL DEFAULT 0"
            )
            changed = True
        if "promote_ranges" not in columns:
            conn.execute(
                "ALTER TABLE file_ledger "
                "ADD COLUMN promote_ranges TEXT NOT NULL DEFAULT ''"
            )
            changed = True
        binding_columns = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(lane_bindings)").fetchall()
        }
        if "provider" not in binding_columns:
            conn.execute("ALTER TABLE lane_bindings ADD COLUMN provider TEXT")
            changed = True
        plan_columns = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(plan_artifacts)").fetchall()
        }
        if "plan_sha256" not in plan_columns:
            conn.execute(
                "ALTER TABLE plan_artifacts "
                "ADD COLUMN plan_sha256 TEXT NOT NULL DEFAULT ''"
            )
            changed = True
        if "approved_by" not in plan_columns:
            conn.execute("ALTER TABLE plan_artifacts ADD COLUMN approved_by TEXT")
            changed = True
        if "approved_at" not in plan_columns:
            conn.execute("ALTER TABLE plan_artifacts ADD COLUMN approved_at TEXT")
            changed = True
        if "approval_hash" not in plan_columns:
            conn.execute("ALTER TABLE plan_artifacts ADD COLUMN approval_hash TEXT")
            changed = True
        if changed:
            conn.commit()
    finally:
        conn.close()
    return path


def init_global_usage_db(db_path: str | Path) -> Path:
    """Create or migrate the global usage telemetry schema at ``db_path``.

    Safe to call repeatedly: tables use IF NOT EXISTS and legacy databases get
    additive ``ALTER TABLE`` migrations without losing existing rows.
    """
    path = _init_db(db_path, GLOBAL_USAGE_SCHEMA_PATH)
    conn = connect(path)
    try:
        columns = {
            str(row[1])
            for row in conn.execute("PRAGMA table_info(llm_usage_events)").fetchall()
        }
        changed = False
        if "rehydration_count" not in columns:
            conn.execute(
                "ALTER TABLE llm_usage_events "
                "ADD COLUMN rehydration_count INTEGER NOT NULL DEFAULT 0"
            )
            changed = True
        if "attempts" not in columns:
            conn.execute(
                "ALTER TABLE llm_usage_events "
                "ADD COLUMN attempts INTEGER NOT NULL DEFAULT 1"
            )
            changed = True
        if "failed_attempts_json" not in columns:
            conn.execute(
                "ALTER TABLE llm_usage_events "
                "ADD COLUMN failed_attempts_json TEXT NOT NULL DEFAULT '[]'"
            )
            changed = True
        if changed:
            conn.commit()
    finally:
        conn.close()
    return path


@contextmanager
def immediate_transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Run a block inside ``BEGIN IMMEDIATE`` (used for lock operations).

    Commits on success and rolls back on error.  Any implicit transaction
    already open on ``conn`` is committed first so ``BEGIN IMMEDIATE`` is valid.
    """
    if conn.in_transaction:
        conn.commit()
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.rollback()
        raise
    else:
        conn.commit()


# --- Scrub enforcement ------------------------------------------------------


def _scrubbed(value: ScrubbedText, field_name: str) -> str:
    if not isinstance(value, ScrubbedText):
        raise TypeError(
            f"{field_name} must be ScrubbedText, got {type(value).__name__}"
        )
    return value.text


def _scrubbed_optional(value: ScrubbedText | None, field_name: str) -> str | None:
    if value is None:
        return None
    return _scrubbed(value, field_name)


def _from_scrubbed(value: str) -> ScrubbedText:
    """Rewrap a scrubbed SQLite column for in-process callers.

    Values in the ledger are written only through :func:`_scrubbed`; resume
    queries therefore re-wrap them so callers never handle raw strings.
    """
    if not isinstance(value, str):
        raise TypeError(f"expected scrubbed text column, got {type(value).__name__}")
    return ScrubbedText._trusted(value)


def _from_scrubbed_optional(value: str | None) -> ScrubbedText | None:
    if value is None:
        return None
    return _from_scrubbed(value)


def wrap_scrubbed_row(
    row: sqlite3.Row, fields: Sequence[str]
) -> dict[str, Any]:
    """Convert selected text columns of a row into :class:`ScrubbedText`."""
    data: dict[str, Any] = dict(row)
    for field_name in fields:
        if field_name in data and isinstance(data[field_name], str):
            data[field_name] = _from_scrubbed(data[field_name])
    return data


# --- Per-project ledger inserts --------------------------------------------


def insert_session(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    pinned_prefix_hash: str,
    active_mode: str = "coding",
    status: str = "active",
    title: str = "",
) -> None:
    conn.execute(
        "INSERT INTO sessions "
        "(session_id, active_mode, status, pinned_prefix_hash, title) "
        "VALUES (?, ?, ?, ?, ?)",
        (session_id, active_mode, status, pinned_prefix_hash, str(title or "")),
    )


def rename_session(
    conn: sqlite3.Connection,
    session_id: str,
    title: str,
) -> bool:
    """Persist a display title for an existing session."""
    cursor = conn.execute(
        "UPDATE sessions SET title = ?, "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        "WHERE session_id = ?",
        (str(title or "").strip()[:120], str(session_id)),
    )
    return cursor.rowcount > 0


def delete_session(conn: sqlite3.Connection, session_id: str) -> bool:
    """Delete a session row (related rows cascade via foreign keys)."""
    cursor = conn.execute(
        "DELETE FROM sessions WHERE session_id = ?", (str(session_id),)
    )
    return cursor.rowcount > 0


def upsert_lane_binding(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    lane: str,
    role: str,
    model_id: str,
    pinned_prefix_hash: str,
    context_limit: int = 120_000,
    output_limit: int = 16_000,
    provider: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO lane_bindings "
        "(session_id, lane, role, model_id, pinned_prefix_hash, "
        "context_limit, output_limit, provider) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(session_id, lane) DO UPDATE SET "
        "role = excluded.role, "
        "model_id = excluded.model_id, "
        "pinned_prefix_hash = excluded.pinned_prefix_hash, "
        "context_limit = excluded.context_limit, "
        "output_limit = excluded.output_limit, "
        "provider = COALESCE(excluded.provider, lane_bindings.provider), "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        (
            session_id,
            lane,
            role,
            model_id,
            pinned_prefix_hash,
            int(context_limit),
            int(output_limit),
            provider,
        ),
    )


def get_lane_bindings(
    conn: sqlite3.Connection, session_id: str
) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM lane_bindings WHERE session_id = ? ORDER BY lane ASC",
        (session_id,),
    ).fetchall()
    return {str(row["lane"]): dict(row) for row in rows}


def update_task(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    status: str | None = None,
    budget_used: int | None = None,
    escalation_count: int | None = None,
) -> None:
    parts: list[str] = []
    params: list[Any] = []
    if status is not None:
        parts.append("status = ?")
        params.append(status)
    if budget_used is not None:
        parts.append("budget_used = ?")
        params.append(int(budget_used))
    if escalation_count is not None:
        parts.append("escalation_count = ?")
        params.append(int(escalation_count))
    if not parts:
        return
    params.append(task_id)
    conn.execute(f"UPDATE tasks SET {', '.join(parts)} WHERE task_id = ?", params)


def plan_artifact_hash(
    plan_markdown: str,
    target_files_json: str,
    *,
    plan_id: str = "",
    version: int = 0,
) -> str:
    """Stable internal hash binding approval to plan content + identity."""
    payload = json.dumps(
        {
            "plan_id": str(plan_id),
            "version": int(version),
            "plan_markdown": str(plan_markdown),
            "target_files": str(target_files_json),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def plan_approval_hash(
    *,
    session_id: str,
    plan_id: str,
    version: int,
    plan_sha256: str,
    approved_by: str,
    approved_at: str,
    secret: str | None = None,
) -> str:
    payload = json.dumps(
        {
            "session_id": str(session_id),
            "plan_id": str(plan_id),
            "version": int(version),
            "plan_sha256": str(plan_sha256),
            "approved_by": str(approved_by),
            "approved_at": str(approved_at),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    if secret is not None:
        return hmac.new(
            str(secret).encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def update_plan_artifact_status(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    plan_id: str,
    version: int,
    status: str,
) -> None:
    conn.execute(
        "UPDATE plan_artifacts SET status = ?, "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        "WHERE session_id = ? AND plan_id = ? AND version = ?",
        (status, session_id, plan_id, int(version)),
    )


def approve_plan_artifact(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    plan_id: str,
    version: int,
    plan_sha256: str,
    approved_by: str,
    approved_at: str,
    approval_secret: str | None = None,
) -> str:
    """Record explicit approval provenance + content-hash binding.

    When ``approval_secret`` is supplied (the live session secret), the hash
    is an HMAC binding that cannot be recomputed from SQLite contents alone.
    Without it the legacy deterministic audit hash is retained for direct DB
    helper callers.
    """
    approval_hash = plan_approval_hash(
        session_id=session_id,
        plan_id=plan_id,
        version=version,
        plan_sha256=plan_sha256,
        approved_by=approved_by,
        approved_at=approved_at,
        secret=approval_secret,
    )
    conn.execute(
        "UPDATE plan_artifacts SET status = 'approved', plan_sha256 = ?, "
        "approved_by = ?, approved_at = ?, approval_hash = ?, "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        "WHERE session_id = ? AND plan_id = ? AND version = ?",
        (
            plan_sha256,
            approved_by,
            approved_at,
            approval_hash,
            session_id,
            plan_id,
            int(version),
        ),
    )
    return approval_hash


def update_plan_artifact_feedback(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    plan_id: str,
    version: int,
    user_feedback_scrubbed: ScrubbedText,
) -> None:
    conn.execute(
        "UPDATE plan_artifacts SET user_feedback_scrubbed = ?, "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        "WHERE session_id = ? AND plan_id = ? AND version = ?",
        (
            _scrubbed(user_feedback_scrubbed, "user_feedback_scrubbed"),
            session_id,
            plan_id,
            int(version),
        ),
    )


def latest_plan_artifact(
    conn: sqlite3.Connection, session_id: str
) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM plan_artifacts WHERE session_id = ? "
        "ORDER BY updated_at DESC, created_at DESC, version DESC LIMIT 1",
        (session_id,),
    ).fetchone()
    if row is None:
        return None
    return wrap_scrubbed_row(row, _PLAN_SCRUBBED_FIELDS)


def update_agent_task(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    status: str | None = None,
    output_payload_json: ScrubbedText | None = None,
    error_message: ScrubbedText | None = None,
    completed: bool = False,
) -> None:
    parts: list[str] = []
    params: list[Any] = []
    if status is not None:
        parts.append("status = ?")
        params.append(status)
    if output_payload_json is not None:
        parts.append("output_payload_json = ?")
        params.append(_scrubbed(output_payload_json, "output_payload_json"))
    if error_message is not None:
        parts.append("error_message = ?")
        params.append(_scrubbed(error_message, "error_message"))
    if completed:
        parts.append("completed_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')")
    if not parts:
        return
    params.append(task_id)
    conn.execute(
        f"UPDATE agent_tasks SET {', '.join(parts)} WHERE task_id = ?", params
    )


def update_agent_learning(
    conn: sqlite3.Connection,
    learning_id: str,
    *,
    hits: int | None = None,
    tier_status: str | None = None,
    rule_line_scrubbed: ScrubbedText | None = None,
    scope_tags: ScrubbedText | None = None,
    dep_constraint: str | None = None,
    last_hit_at: str | None = None,
) -> None:
    parts: list[str] = []
    params: list[Any] = []
    if hits is not None:
        parts.append("hits = ?")
        params.append(int(hits))
    if tier_status is not None:
        parts.append("tier_status = ?")
        params.append(tier_status)
    if rule_line_scrubbed is not None:
        parts.append("rule_line_scrubbed = ?")
        params.append(
            _scrubbed(rule_line_scrubbed, "rule_line_scrubbed")
        )
    if scope_tags is not None:
        parts.append("scope_tags = ?")
        params.append(_scrubbed(scope_tags, "scope_tags"))
    if dep_constraint is not None:
        parts.append("dep_constraint = ?")
        params.append(dep_constraint)
    if last_hit_at is not None:
        parts.append("last_hit_at = ?")
        params.append(last_hit_at)
    if not parts:
        return
    params.append(learning_id)
    conn.execute(
        f"UPDATE agent_learnings SET {', '.join(parts)} WHERE learning_id = ?",
        params,
    )


def next_plan_id(conn: sqlite3.Connection, session_id: str) -> str:
    rows = conn.execute(
        "SELECT DISTINCT plan_id FROM plan_artifacts WHERE session_id = ?",
        (session_id,),
    ).fetchall()
    highest = 0
    for row in rows:
        match = re.match(r"^PLAN-(\d+)$", str(row[0]), re.IGNORECASE)
        if match:
            highest = max(highest, int(match.group(1)))
    return f"PLAN-{highest + 1:02d}"


def insert_task(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    session_id: str,
    status: str = "active",
    budget_used: int = 0,
    escalation_count: int = 0,
) -> None:
    conn.execute(
        "INSERT INTO tasks "
        "(task_id, session_id, status, budget_used, escalation_count) "
        "VALUES (?, ?, ?, ?, ?)",
        (task_id, session_id, status, budget_used, escalation_count),
    )


def insert_epoch_snapshot(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    epoch_number: int,
    mode_at_epoch: str,
    pinned_prefix_hash: str,
    lane: str = "executor",
    repo_map_l0: ScrubbedText | None = None,
    handoff_summary: ScrubbedText | None = None,
    capsule_token_estimate: int = 0,
    flush_reason: str | None = "init",
) -> None:
    conn.execute(
        "INSERT INTO epoch_snapshots "
        "(session_id, lane, epoch_number, mode_at_epoch, pinned_prefix_hash, "
        "repo_map_l0, handoff_summary, capsule_token_estimate, flush_reason) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            session_id,
            lane,
            epoch_number,
            mode_at_epoch,
            pinned_prefix_hash,
            _scrubbed_optional(repo_map_l0, "repo_map_l0"),
            _scrubbed_optional(handoff_summary, "handoff_summary"),
            capsule_token_estimate,
            flush_reason,
        ),
    )


_WORKFLOW_STEP_STATUSES = frozenset(
    {"pending", "running", "passed", "schema_failed", "aborted"}
)


def insert_workflow_step(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    workflow_name: str,
    step_id: str,
    status: str = "pending",
    attempt: int = 1,
    output_json: ScrubbedText | None = None,
    validation_errors: ScrubbedText | None = None,
) -> int:
    """Insert one workflow step attempt and return its ``step_run_id``."""
    if status not in _WORKFLOW_STEP_STATUSES:
        raise ValueError(f"invalid workflow step status: {status!r}")
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
        raise ValueError("workflow step attempt must be an integer >= 1")
    cursor = conn.execute(
        "INSERT INTO workflow_steps "
        "(session_id, workflow_name, step_id, attempt, status, "
        "output_json, validation_errors) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            session_id,
            workflow_name,
            step_id,
            attempt,
            status,
            _scrubbed_optional(output_json, "output_json"),
            _scrubbed_optional(validation_errors, "validation_errors"),
        ),
    )
    return int(cursor.lastrowid or 0)


def update_workflow_step(
    conn: sqlite3.Connection,
    step_run_id: int,
    *,
    status: str | None = None,
    output_json: ScrubbedText | None = None,
    validation_errors: ScrubbedText | None = None,
) -> int:
    """Update a workflow step row; free-text fields require ScrubbedText."""
    parts: list[str] = []
    params: list[Any] = []
    if status is not None:
        if status not in _WORKFLOW_STEP_STATUSES:
            raise ValueError(f"invalid workflow step status: {status!r}")
        parts.append("status = ?")
        params.append(status)
    if output_json is not None:
        parts.append("output_json = ?")
        params.append(_scrubbed(output_json, "output_json"))
    if validation_errors is not None:
        parts.append("validation_errors = ?")
        params.append(_scrubbed(validation_errors, "validation_errors"))
    if not parts:
        return 0
    params.append(int(step_run_id))
    cursor = conn.execute(
        f"UPDATE workflow_steps SET {', '.join(parts)} WHERE step_run_id = ?",
        params,
    )
    return int(cursor.rowcount or 0)


def insert_execution_transcript(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    epoch_number: int,
    turn_index: int,
    role: str,
    content_scrubbed: ScrubbedText,
    lane: str = "executor",
    agent_role: str = "executor",
    included_in_window: int = 1,
    token_estimate: int = 0,
    tool_calls_json_scrubbed: ScrubbedText | None = None,
    tool_call_id: str | None = None,
    task_id: str | None = None,
) -> None:
    conn.execute(
        "INSERT INTO execution_transcript "
        "(session_id, lane, epoch_number, turn_index, agent_role, role, "
        "content_scrubbed, included_in_window, token_estimate, "
        "tool_calls_json_scrubbed, tool_call_id, task_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            session_id,
            lane,
            epoch_number,
            turn_index,
            agent_role,
            role,
            _scrubbed(content_scrubbed, "content_scrubbed"),
            included_in_window,
            token_estimate,
            _scrubbed_optional(tool_calls_json_scrubbed, "tool_calls_json_scrubbed"),
            tool_call_id,
            task_id,
        ),
    )


def insert_plan_artifact(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    plan_id: str,
    planner_model: str,
    target_files_json: ScrubbedText,
    plan_markdown_scrubbed: ScrubbedText,
    version: int = 1,
    status: str = "draft",
    user_feedback_scrubbed: ScrubbedText | None = None,
    token_estimate: int = 0,
    task_id: str | None = None,
    plan_sha256: str | None = None,
) -> None:
    target_text = _scrubbed(target_files_json, "target_files_json")
    plan_text = _scrubbed(plan_markdown_scrubbed, "plan_markdown_scrubbed")
    feedback_text = _scrubbed_optional(
        user_feedback_scrubbed, "user_feedback_scrubbed"
    )
    content_hash = plan_sha256 or plan_artifact_hash(
        plan_text,
        target_text,
        plan_id=plan_id,
        version=version,
    )
    conn.execute(
        "INSERT INTO plan_artifacts "
        "(plan_id, session_id, version, planner_model, status, "
        "target_files_json, plan_markdown_scrubbed, user_feedback_scrubbed, "
        "token_estimate, task_id, plan_sha256) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            plan_id,
            session_id,
            version,
            planner_model,
            status,
            target_text,
            plan_text,
            feedback_text,
            token_estimate,
            task_id,
            content_hash,
        ),
    )


def insert_agent_learning(
    conn: sqlite3.Connection,
    *,
    learning_id: str,
    signature_hash: str,
    category: str,
    scope_tags: ScrubbedText,
    rule_line_scrubbed: ScrubbedText | None = None,
    dep_constraint: str | None = None,
    hits: int = 1,
    tier_status: str = "cold",
) -> None:
    conn.execute(
        "INSERT INTO agent_learnings "
        "(learning_id, signature_hash, category, scope_tags, dep_constraint, "
        "rule_line_scrubbed, hits, tier_status) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            learning_id,
            signature_hash,
            category,
            _scrubbed(scope_tags, "scope_tags"),
            dep_constraint,
            _scrubbed_optional(rule_line_scrubbed, "rule_line_scrubbed"),
            hits,
            tier_status,
        ),
    )


def insert_file_registry(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    file_id: str,
    canonical_path: ScrubbedText,
) -> None:
    conn.execute(
        "INSERT INTO file_registry (session_id, file_id, canonical_path) "
        "VALUES (?, ?, ?)",
        (session_id, file_id, _scrubbed(canonical_path, "canonical_path")),
    )


def insert_file_blob(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    content_sha256: str,
    content_scrubbed: ScrubbedText,
) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO file_blobs (session_id, content_sha256, content_scrubbed) "
        "VALUES (?, ?, ?)",
        (session_id, content_sha256, _scrubbed(content_scrubbed, "content_scrubbed")),
    )


def insert_file_ledger(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    file_id: str,
    content_sha256: str,
    zoom_level: str,
    visible_line_ranges: str,
    lane: str = "executor",
    in_active_context: int = 1,
    rehydrate_count: int = 0,
    last_seen_epoch: int = 1,
) -> None:
    conn.execute(
        "INSERT INTO file_ledger "
        "(session_id, file_id, lane, content_sha256, zoom_level, "
        "visible_line_ranges, in_active_context, rehydrate_count, "
        "last_seen_epoch) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            session_id,
            file_id,
            lane,
            content_sha256,
            zoom_level,
            visible_line_ranges,
            in_active_context,
            rehydrate_count,
            last_seen_epoch,
        ),
    )


def upsert_file_ledger(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    file_id: str,
    content_sha256: str,
    zoom_level: str,
    visible_line_ranges: str,
    lane: str = "executor",
    in_active_context: int = 1,
    rehydrate_count: int = 0,
    last_seen_epoch: int = 1,
) -> None:
    """Insert or replace the per-(session, lane, file) ledger snapshot."""
    conn.execute(
        "INSERT INTO file_ledger "
        "(session_id, file_id, lane, content_sha256, zoom_level, "
        "visible_line_ranges, in_active_context, rehydrate_count, "
        "last_seen_epoch) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(session_id, lane, file_id) DO UPDATE SET "
        "content_sha256 = excluded.content_sha256, "
        "zoom_level = excluded.zoom_level, "
        "visible_line_ranges = excluded.visible_line_ranges, "
        "in_active_context = excluded.in_active_context, "
        "rehydrate_count = excluded.rehydrate_count, "
        "last_seen_epoch = excluded.last_seen_epoch, "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        (
            session_id,
            file_id,
            lane,
            content_sha256,
            zoom_level,
            visible_line_ranges,
            in_active_context,
            rehydrate_count,
            last_seen_epoch,
        ),
    )


def insert_action_receipt(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    receipt_id: str,
    epoch_number: int,
    tool_name: str,
    command_or_target: ScrubbedText,
    summary_pointer: ScrubbedText,
    raw_bytes: int,
    compiled_bytes: int,
    artifact_scrubbed: ScrubbedText,
    exit_code: int | None = None,
    top_error: ScrubbedText | None = None,
    lane: str = "executor",
    turn_id: int | None = None,
) -> None:
    conn.execute(
        "INSERT INTO action_receipts "
        "(receipt_id, session_id, epoch_number, tool_name, command_or_target, "
        "exit_code, summary_pointer, top_error, raw_bytes, compiled_bytes, "
        "artifact_scrubbed, lane, turn_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            receipt_id,
            session_id,
            epoch_number,
            tool_name,
            _scrubbed(command_or_target, "command_or_target"),
            exit_code,
            _scrubbed(summary_pointer, "summary_pointer"),
            _scrubbed_optional(top_error, "top_error"),
            raw_bytes,
            compiled_bytes,
            _scrubbed(artifact_scrubbed, "artifact_scrubbed"),
            lane,
            turn_id,
        ),
    )


def insert_agent_task(
    conn: sqlite3.Connection,
    *,
    task_id: str,
    session_id: str,
    assigned_agent: str,
    mode: str,
    input_spec_json: ScrubbedText,
    parent_task_id: str | None = None,
    status: str = "pending",
    output_payload_json: ScrubbedText | None = None,
    error_message: ScrubbedText | None = None,
) -> None:
    conn.execute(
        "INSERT INTO agent_tasks "
        "(task_id, session_id, parent_task_id, assigned_agent, mode, status, "
        "input_spec_json, output_payload_json, error_message) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            task_id,
            session_id,
            parent_task_id,
            assigned_agent,
            mode,
            status,
            _scrubbed(input_spec_json, "input_spec_json"),
            _scrubbed_optional(output_payload_json, "output_payload_json"),
            _scrubbed_optional(error_message, "error_message"),
        ),
    )


def upsert_blackboard_entry(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    key: str,
    value_scrubbed: ScrubbedText,
    written_by_task_id: str | None = None,
    expected_version: int | None = None,
) -> int:
    """Write one scrubbed blackboard value and return its new version."""
    clean_key = str(key or "").strip()
    if not clean_key:
        raise ValueError("blackboard key must not be empty")
    if len(clean_key) > 128 or any(ch.isspace() or ord(ch) < 32 for ch in clean_key):
        raise ValueError("blackboard key must be a compact identifier (<=128 chars)")
    value_text = _scrubbed(value_scrubbed, "value_scrubbed")
    with immediate_transaction(conn):
        row = conn.execute(
            "SELECT version FROM blackboard_entries WHERE session_id = ? AND key = ?",
            (session_id, clean_key),
        ).fetchone()
        if row is None:
            if expected_version is not None and int(expected_version) > 0:
                raise ValueError("blackboard version conflict")
            version = 1
            conn.execute(
                "INSERT INTO blackboard_entries "
                "(session_id, key, value_scrubbed, written_by_task_id, version) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, clean_key, value_text, written_by_task_id, version),
            )
        else:
            current_version = int(row["version"] or 1)
            if expected_version is not None and current_version != int(expected_version):
                raise ValueError(
                    f"blackboard version conflict: expected {expected_version}, "
                    f"current {current_version}"
                )
            version = current_version + 1
            conn.execute(
                "UPDATE blackboard_entries SET value_scrubbed = ?, "
                "written_by_task_id = ?, version = ?, "
                "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                "WHERE session_id = ? AND key = ?",
                (
                    value_text,
                    written_by_task_id,
                    version,
                    session_id,
                    clean_key,
                ),
            )
    return version


def read_blackboard_entry(
    conn: sqlite3.Connection, *, session_id: str, key: str
) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM blackboard_entries WHERE session_id = ? AND key = ?",
        (session_id, str(key or "").strip()),
    ).fetchone()
    if row is None:
        return None
    return wrap_scrubbed_row(row, _BLACKBOARD_SCRUBBED_FIELDS)


def list_blackboard_entries(
    conn: sqlite3.Connection, *, session_id: str
) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM blackboard_entries WHERE session_id = ? ORDER BY key ASC",
        (session_id,),
    ).fetchall()
    return [wrap_scrubbed_row(row, _BLACKBOARD_SCRUBBED_FIELDS) for row in rows]


def _utc_timestamp(value: datetime | None = None) -> str:
    current = value or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def acquire_file_lock(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    canonical_path: ScrubbedText,
    locked_by_task_id: str,
    base_sha256: str,
    ttl_seconds: int = 300,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Acquire the SHA-256 file mutex lock inside ``BEGIN IMMEDIATE``.

    Raises :class:`sqlite3.OperationalError`-compatible ``ValueError`` conflict
    via :class:`FileLockConflict` when another live task holds the lock.
    Expired locks are reclaimed atomically in the same transaction.
    """
    path_text = _scrubbed(canonical_path, "canonical_path")
    task_id = str(locked_by_task_id or "").strip()
    if not task_id:
        raise ValueError("locked_by_task_id is required")
    base = str(base_sha256 or "")
    ttl = max(1, int(ttl_seconds))
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    expires = _utc_timestamp(current + timedelta_seconds(ttl))
    now_text = _utc_timestamp(current)
    with immediate_transaction(conn):
        conn.execute(
            "DELETE FROM file_mutex_locks WHERE expires_at <= ?", (now_text,)
        )
        row = conn.execute(
            "SELECT * FROM file_mutex_locks WHERE canonical_path = ?",
            (path_text,),
        ).fetchone()
        if row is not None and str(row["locked_by_task_id"]) != task_id:
            raise FileLockConflict(
                f"file {path_text} is locked by task {row['locked_by_task_id']}",
                canonical_path=path_text,
                locked_by_task_id=str(row["locked_by_task_id"]),
                expires_at=str(row["expires_at"]),
            )
        if row is None:
            conn.execute(
                "INSERT INTO file_mutex_locks "
                "(canonical_path, session_id, locked_by_task_id, base_sha256, "
                "acquired_at, expires_at) VALUES (?, ?, ?, ?, ?, ?)",
                (path_text, session_id, task_id, base, now_text, expires),
            )
        else:
            conn.execute(
                "UPDATE file_mutex_locks SET base_sha256 = ?, expires_at = ? "
                "WHERE canonical_path = ? AND locked_by_task_id = ?",
                (base, expires, path_text, task_id),
            )
        locked = conn.execute(
            "SELECT * FROM file_mutex_locks WHERE canonical_path = ?",
            (path_text,),
        ).fetchone()
    return dict(locked) if locked is not None else {}


def release_file_lock(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    canonical_path: ScrubbedText | str,
    locked_by_task_id: str,
) -> bool:
    path_text = (
        canonical_path.text
        if isinstance(canonical_path, ScrubbedText)
        else str(canonical_path)
    )
    with immediate_transaction(conn):
        cursor = conn.execute(
            "DELETE FROM file_mutex_locks WHERE canonical_path = ? "
            "AND session_id = ? AND locked_by_task_id = ?",
            (path_text, session_id, str(locked_by_task_id)),
        )
    return bool(cursor.rowcount)


def release_locks_for_task(
    conn: sqlite3.Connection, *, session_id: str, locked_by_task_id: str
) -> int:
    with immediate_transaction(conn):
        cursor = conn.execute(
            "DELETE FROM file_mutex_locks WHERE session_id = ? "
            "AND locked_by_task_id = ?",
            (session_id, str(locked_by_task_id)),
        )
    return int(cursor.rowcount or 0)


def list_file_locks(
    conn: sqlite3.Connection, *, session_id: str | None = None
) -> list[dict[str, Any]]:
    if session_id is None:
        rows = conn.execute(
            "SELECT * FROM file_mutex_locks ORDER BY canonical_path ASC"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM file_mutex_locks WHERE session_id = ? "
            "ORDER BY canonical_path ASC",
            (session_id,),
        ).fetchall()
    return [wrap_scrubbed_row(row, _MUTEX_SCRUBBED_FIELDS) for row in rows]


def cleanup_expired_file_locks(
    conn: sqlite3.Connection, *, now: datetime | None = None
) -> int:
    now_text = _utc_timestamp(now)
    with immediate_transaction(conn):
        cursor = conn.execute(
            "DELETE FROM file_mutex_locks WHERE expires_at <= ?", (now_text,)
        )
    return int(cursor.rowcount or 0)


def timedelta_seconds(seconds: int):
    from datetime import timedelta as _timedelta

    return _timedelta(seconds=int(seconds))


class FileLockConflict(RuntimeError):
    """Raised when a file mutex lock is held by another live task."""

    def __init__(
        self,
        message: str,
        *,
        canonical_path: str = "",
        locked_by_task_id: str = "",
        expires_at: str = "",
    ) -> None:
        super().__init__(message)
        self.canonical_path = canonical_path
        self.locked_by_task_id = locked_by_task_id
        self.expires_at = expires_at


# --- Window queries and complete session resume -----------------------------

_EPOCH_SCRUBBED_FIELDS = ("repo_map_l0", "handoff_summary")
_TRANSCRIPT_SCRUBBED_FIELDS = ("content_scrubbed", "tool_calls_json_scrubbed")
_PLAN_SCRUBBED_FIELDS = (
    "target_files_json",
    "plan_markdown_scrubbed",
    "user_feedback_scrubbed",
)
_LEARNING_SCRUBBED_FIELDS = ("scope_tags", "rule_line_scrubbed")
_REGISTRY_SCRUBBED_FIELDS = ("canonical_path",)
_BLOB_SCRUBBED_FIELDS = ("content_scrubbed",)
_RECEIPT_SCRUBBED_FIELDS = (
    "command_or_target",
    "summary_pointer",
    "top_error",
    "artifact_scrubbed",
)
_AGENT_TASK_SCRUBBED_FIELDS = (
    "input_spec_json",
    "output_payload_json",
    "error_message",
)
_WORKFLOW_SCRUBBED_FIELDS = ("output_json", "validation_errors")
_MUTEX_SCRUBBED_FIELDS = ("canonical_path",)
_BLACKBOARD_SCRUBBED_FIELDS = ("value_scrubbed",)


def query_included_in_window(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    lane: str = "executor",
    epoch_number: int | None = None,
) -> list[dict[str, Any]]:
    """Return transcript turns still inside the append-only lane window."""
    sql = (
        "SELECT * FROM execution_transcript "
        "WHERE session_id = ? AND lane = ? AND included_in_window = 1"
    )
    params: list[Any] = [session_id, lane]
    if epoch_number is not None:
        sql += " AND epoch_number = ?"
        params.append(epoch_number)
    sql += " ORDER BY turn_id ASC"
    rows = conn.execute(sql, params).fetchall()
    return [wrap_scrubbed_row(row, _TRANSCRIPT_SCRUBBED_FIELDS) for row in rows]


def set_included_in_window(
    conn: sqlite3.Connection,
    *,
    session_id: str,
    included_in_window: int,
    lane: str = "executor",
    turn_ids: Sequence[int] | None = None,
    epoch_number: int | None = None,
    before_epoch: int | None = None,
) -> int:
    """Mark transcript turns in/out of the lane window; returns row count."""
    flag = 1 if int(included_in_window) else 0
    sql = (
        "UPDATE execution_transcript SET included_in_window = ? "
        "WHERE session_id = ? AND lane = ? AND included_in_window <> ?"
    )
    params: list[Any] = [flag, session_id, lane, flag]
    if turn_ids is not None:
        ids = [int(turn_id) for turn_id in turn_ids]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        sql += f" AND turn_id IN ({placeholders})"
        params.extend(ids)
    if epoch_number is not None:
        sql += " AND epoch_number = ?"
        params.append(int(epoch_number))
    if before_epoch is not None:
        sql += " AND epoch_number < ?"
        params.append(int(before_epoch))
    cursor = conn.execute(sql, params)
    return int(cursor.rowcount or 0)


_SECRET_PLACEHOLDER_RE = re.compile(r"\[SEC_(\d+)\]")

_SECRET_SCAN_TABLES: tuple[
    tuple[str, str | None, tuple[str, ...]], ...
] = (
    ("action_receipts", "session_id", _RECEIPT_SCRUBBED_FIELDS),
    ("agent_learnings", None, _LEARNING_SCRUBBED_FIELDS),
    ("agent_tasks", "session_id", _AGENT_TASK_SCRUBBED_FIELDS),
    ("blackboard_entries", "session_id", _BLACKBOARD_SCRUBBED_FIELDS),
    ("epoch_snapshots", "session_id", _EPOCH_SCRUBBED_FIELDS),
    ("execution_transcript", "session_id", _TRANSCRIPT_SCRUBBED_FIELDS),
    ("file_blobs", "session_id", _BLOB_SCRUBBED_FIELDS),
    ("file_mutex_locks", "session_id", _MUTEX_SCRUBBED_FIELDS),
    ("file_registry", "session_id", _REGISTRY_SCRUBBED_FIELDS),
    ("plan_artifacts", "session_id", _PLAN_SCRUBBED_FIELDS),
    ("workflow_steps", "session_id", _WORKFLOW_SCRUBBED_FIELDS),
)


def max_secret_placeholder_id(
    conn: sqlite3.Connection,
    *,
    session_id: str | None = None,
) -> int:
    """Return the highest ``[SEC_NN]`` id stored in scrubbed SQLite columns.

    When *session_id* is omitted every session (and session-less table such as
    ``agent_learnings``) is scanned so a fresh :class:`LocalTokenVault` can
    never allocate a placeholder that already exists in the database.
    Missing tables/columns are ignored, which keeps the helper usable across
    schema versions and against the global usage DB.
    """
    tables = {
        str(row[0])
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    }
    highest = 0
    for table, session_column, columns in _SECRET_SCAN_TABLES:
        if table not in tables:
            continue
        for column in columns:
            try:
                if session_id is not None and session_column is not None:
                    rows = conn.execute(
                        f"SELECT {column} FROM {table} "
                        f"WHERE {session_column} = ? AND {column} IS NOT NULL",
                        (session_id,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        f"SELECT {column} FROM {table} WHERE {column} IS NOT NULL"
                    ).fetchall()
            except sqlite3.Error:
                continue
            for row in rows:
                value = row[0]
                if value is None:
                    continue
                for match in _SECRET_PLACEHOLDER_RE.finditer(str(value)):
                    candidate = int(match.group(1))
                    if candidate > highest:
                        highest = candidate
    return highest


@dataclass(frozen=True)
class ResumedSession:
    """Complete session state reloaded from SQLite for ``--session`` resume."""

    session: dict[str, Any]
    tasks: list[dict[str, Any]]
    epoch_snapshots: list[dict[str, Any]]
    transcript: list[dict[str, Any]]
    plan_artifacts: list[dict[str, Any]]
    agent_learnings: list[dict[str, Any]]
    file_registry: list[dict[str, Any]]
    file_blobs: list[dict[str, Any]]
    file_ledger: list[dict[str, Any]]
    action_receipts: list[dict[str, Any]]
    agent_tasks: list[dict[str, Any]]
    file_mutex_locks: list[dict[str, Any]]
    workflow_steps: list[dict[str, Any]]
    lane_bindings: list[dict[str, Any]] = field(default_factory=list)
    blackboard_entries: list[dict[str, Any]] = field(default_factory=list)


def resume_session(
    conn: sqlite3.Connection, session_id: str
) -> ResumedSession | None:
    """Load every row belonging to a session, wrapping scrubbed fields."""
    session_row = conn.execute(
        "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    if session_row is None:
        return None

    def rows(sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        return conn.execute(sql, params).fetchall()

    epoch_snapshots = [
        wrap_scrubbed_row(row, _EPOCH_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT * FROM epoch_snapshots WHERE session_id = ? "
            "ORDER BY lane ASC, epoch_number ASC",
            (session_id,),
        )
    ]
    transcript = [
        wrap_scrubbed_row(row, _TRANSCRIPT_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT * FROM execution_transcript WHERE session_id = ? "
            "ORDER BY turn_id ASC",
            (session_id,),
        )
    ]
    plan_artifacts = [
        wrap_scrubbed_row(row, _PLAN_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT * FROM plan_artifacts WHERE session_id = ? "
            "ORDER BY created_at ASC, version ASC",
            (session_id,),
        )
    ]
    agent_learnings = [
        wrap_scrubbed_row(row, _LEARNING_SCRUBBED_FIELDS)
        for row in rows("SELECT * FROM agent_learnings ORDER BY created_at ASC")
    ]
    file_registry = [
        wrap_scrubbed_row(row, _REGISTRY_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT * FROM file_registry WHERE session_id = ? ORDER BY file_id ASC",
            (session_id,),
        )
    ]
    file_blobs = [
        wrap_scrubbed_row(row, _BLOB_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT fb.* FROM file_blobs fb WHERE fb.session_id = ? "
            "ORDER BY fb.session_id ASC, fb.content_sha256 ASC",
            (session_id,),
        )
    ]
    action_receipts = [
        wrap_scrubbed_row(row, _RECEIPT_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT * FROM action_receipts WHERE session_id = ? "
            "ORDER BY created_at ASC, receipt_id ASC",
            (session_id,),
        )
    ]
    agent_tasks = [
        wrap_scrubbed_row(row, _AGENT_TASK_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT * FROM agent_tasks WHERE session_id = ? "
            "ORDER BY created_at ASC, task_id ASC",
            (session_id,),
        )
    ]
    workflow_steps = [
        wrap_scrubbed_row(row, _WORKFLOW_SCRUBBED_FIELDS)
        for row in rows(
            "SELECT * FROM workflow_steps WHERE session_id = ? "
            "ORDER BY step_run_id ASC",
            (session_id,),
        )
    ]
    return ResumedSession(
        session=dict(session_row),
        tasks=[dict(row) for row in rows(
            "SELECT * FROM tasks WHERE session_id = ? ORDER BY task_id ASC",
            (session_id,),
        )],
        epoch_snapshots=epoch_snapshots,
        transcript=transcript,
        plan_artifacts=plan_artifacts,
        agent_learnings=agent_learnings,
        file_registry=file_registry,
        file_blobs=file_blobs,
        file_ledger=[dict(row) for row in rows(
            "SELECT * FROM file_ledger WHERE session_id = ? "
            "ORDER BY lane ASC, file_id ASC",
            (session_id,),
        )],
        action_receipts=action_receipts,
        agent_tasks=agent_tasks,
        file_mutex_locks=[
            wrap_scrubbed_row(row, _MUTEX_SCRUBBED_FIELDS)
            for row in rows(
                "SELECT * FROM file_mutex_locks WHERE session_id = ? "
                "ORDER BY canonical_path ASC",
                (session_id,),
            )
        ],
        workflow_steps=workflow_steps,
        lane_bindings=[
            dict(row)
            for row in rows(
                "SELECT * FROM lane_bindings WHERE session_id = ? "
                "ORDER BY lane ASC",
                (session_id,),
            )
        ],
        blackboard_entries=[
            wrap_scrubbed_row(row, _BLACKBOARD_SCRUBBED_FIELDS)
            for row in rows(
                "SELECT * FROM blackboard_entries WHERE session_id = ? "
                "ORDER BY key ASC",
                (session_id,),
            )
        ],
    )


def export_audit(
    conn: sqlite3.Connection,
    *,
    session_id: str | None = None,
    lane: str | None = None,
    vault: Any | None = None,
) -> dict[str, Any]:
    """Export persisted turns per lane, file hashes and scrubbed outputs.

    Only already-scrubbed columns are read from SQLite; secrets are never
    reconstructed.  Rows are ordered deterministically so exports can be
    diffed for audit purposes.
    """
    if lane is not None and lane not in ("planner", "executor", "worker"):
        raise ValueError(f"invalid lane: {lane!r}")

    def where_clause(
        column: str, *, include_lane: bool = True
    ) -> tuple[str, list[Any]]:
        parts: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            parts.append(f"{column} = ?")
            params.append(session_id)
        if include_lane and lane is not None:
            parts.append(f"{column} = ?" if column != "session_id" else "lane = ?")
            params.append(lane)
        return (f" WHERE {' AND '.join(parts)}" if parts else "", params)

    session_where, session_params = where_clause(
        "session_id", include_lane=False
    )
    session_rows = conn.execute(
        "SELECT session_id, active_mode, status, pinned_prefix_hash, "
        "total_turns, total_tokens_used, created_at, updated_at "
        f"FROM sessions{session_where} ORDER BY session_id ASC",
        session_params,
    ).fetchall()

    turn_where, turn_params = where_clause("session_id")
    turn_rows = conn.execute(
        "SELECT turn_id, session_id, lane, epoch_number, turn_index, "
        "agent_role, role, content_scrubbed, tool_calls_json_scrubbed, "
        "tool_call_id, task_id, included_in_window, token_estimate, created_at "
        f"FROM execution_transcript{turn_where} "
        "ORDER BY session_id ASC, lane ASC, epoch_number ASC, "
        "turn_index ASC, turn_id ASC",
        turn_params,
    ).fetchall()
    turns = [dict(row) for row in turn_rows]
    turns_by_lane: dict[str, list[dict[str, Any]]] = {}
    for turn in turns:
        turns_by_lane.setdefault(str(turn["lane"]), []).append(turn)

    file_where_parts: list[str] = []
    file_params: list[Any] = []
    if session_id is not None:
        file_where_parts.append("fl.session_id = ?")
        file_params.append(session_id)
    if lane is not None:
        file_where_parts.append("fl.lane = ?")
        file_params.append(lane)
    file_where = (
        f" WHERE {' AND '.join(file_where_parts)}" if file_where_parts else ""
    )
    file_rows = conn.execute(
        "SELECT fl.session_id, fl.lane, fl.file_id, fr.canonical_path, "
        "fl.content_sha256, fl.zoom_level, fl.visible_line_ranges, "
        "fl.in_active_context, fl.rehydrate_count, fl.last_seen_epoch, "
        "fl.updated_at "
        "FROM file_ledger fl JOIN file_registry fr "
        "ON fr.session_id = fl.session_id AND fr.file_id = fl.file_id"
        f"{file_where} "
        "ORDER BY fl.session_id ASC, fl.lane ASC, fl.file_id ASC",
        file_params,
    ).fetchall()

    receipt_where, receipt_params = where_clause("session_id")
    receipt_rows = conn.execute(
        "SELECT receipt_id, session_id, epoch_number, lane, tool_name, "
        "command_or_target, exit_code, summary_pointer, top_error, "
        "raw_bytes, compiled_bytes, artifact_scrubbed, created_at "
        f"FROM action_receipts{receipt_where} "
        "ORDER BY session_id ASC, lane ASC, epoch_number ASC, receipt_id ASC",
        receipt_params,
    ).fetchall()

    payload = {
        "schema_version": 1,
        "exported_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "session_id": session_id,
        "lane": lane,
        "sessions": [dict(row) for row in session_rows],
        "turns": turns,
        "turns_by_lane": turns_by_lane,
        "files": [dict(row) for row in file_rows],
        "receipts": [dict(row) for row in receipt_rows],
        "blackboard": (
            [
                dict(row)
                for row in conn.execute(
                    "SELECT key, value_scrubbed, written_by_task_id, version, "
                    "updated_at FROM blackboard_entries "
                    "WHERE session_id = ? ORDER BY key ASC",
                    (session_id,),
                ).fetchall()
            ]
            if session_id is not None
            else []
        ),
        "file_locks": [
            dict(row)
            for row in conn.execute(
                "SELECT canonical_path, session_id, locked_by_task_id, "
                "base_sha256, acquired_at, expires_at FROM file_mutex_locks "
                + ("WHERE session_id = ? " if session_id is not None else "")
                + "ORDER BY canonical_path ASC",
                (session_id,) if session_id is not None else (),
            ).fetchall()
        ],
    }
    if vault is not None:
        return _rescrub_export_value(payload, vault)
    return payload


def _rescrub_export_value(value: Any, vault: Any) -> Any:
    """Re-scrub every exported string while preserving integrity hashes."""
    if isinstance(value, str):
        if hasattr(vault, "is_allowlisted") and vault.is_allowlisted(value):
            return value
        return vault.scrub(value).text
    if isinstance(value, Mapping):
        result: dict[Any, Any] = {}
        for key, item in value.items():
            key_text = str(key).lower()
            if isinstance(item, str) and (
                "sha256" in key_text
                or key_text.endswith("_hash")
                or key_text == "pinned_prefix_hash"
            ):
                try:
                    vault.allow_hash(item)
                except Exception:
                    pass
            result[key] = _rescrub_export_value(item, vault)
        return result
    if isinstance(value, list):
        return [_rescrub_export_value(item, vault) for item in value]
    return value


# --- Global usage telemetry inserts ----------------------------------------


def insert_usage_event(
    conn: sqlite3.Connection,
    *,
    request_id: str,
    project_hash: str,
    session_id: str,
    execution_mode: str,
    agent_tier: str,
    provider: str,
    model_id: str,
    source: str = "delta_harness",
    raw_input_tokens: int | None = None,
    gateway_buffer_applied: int = 0,
    gateway_version: str | None = None,
    input_tokens: int | None = None,
    cached_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    output_tokens: int | None = None,
    tier0_saved_tokens_est: int = 0,
    esgl_saved_tokens_est: int = 0,
    rehydration_count: int = 0,
    attempts: int = 1,
    failed_attempts_json: ScrubbedText | None = None,
    cost_usd_est: float | None = None,
    usage_status: str = "exact",
    latency_ms: int | None = None,
    recorded_date: str | None = None,
    task_id: ScrubbedText | None = None,
    run_id: ScrubbedText | None = None,
    scenario: ScrubbedText | None = None,
    variant: ScrubbedText | None = None,
    lane: str | None = None,
    epoch_number: int | None = None,
    flush_reason: str | None = None,
    vault: Any | None = None,
) -> None:
    def _text(value: Any) -> Any:
        if value is None:
            return None
        text = sanitize_surrogates(str(value))
        if vault is not None:
            return vault.scrub(text).text
        return text

    conn.execute(
        "INSERT INTO llm_usage_events "
        "(request_id, project_hash, session_id, execution_mode, agent_tier, "
        "source, provider, model_id, raw_input_tokens, gateway_buffer_applied, "
        "gateway_version, input_tokens, cached_tokens, output_tokens, "
        "tier0_saved_tokens_est, esgl_saved_tokens_est, cost_usd_est, "
        "usage_status, latency_ms, recorded_date, task_id, run_id, scenario, "
        "variant, lane, epoch_number, flush_reason, reasoning_tokens, "
        "cache_write_tokens, rehydration_count, attempts, failed_attempts_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
        "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            _text(request_id),
            _text(project_hash),
            _text(session_id),
            _text(execution_mode),
            _text(agent_tier),
            _text(source),
            _text(provider),
            _text(model_id),
            raw_input_tokens,
            gateway_buffer_applied,
            _text(gateway_version),
            input_tokens,
            cached_tokens,
            output_tokens,
            tier0_saved_tokens_est,
            esgl_saved_tokens_est,
            cost_usd_est,
            _text(usage_status),
            latency_ms,
            recorded_date or date.today().isoformat(),
            _scrubbed_optional(task_id, "task_id"),
            _scrubbed_optional(run_id, "run_id"),
            _scrubbed_optional(scenario, "scenario"),
            _scrubbed_optional(variant, "variant"),
            _text(lane),
            epoch_number,
            _text(flush_reason),
            reasoning_tokens,
            cache_write_tokens,
            int(rehydration_count or 0),
            max(1, int(attempts or 1)),
            (
                _scrubbed(failed_attempts_json, "failed_attempts_json")
                if failed_attempts_json is not None
                else "[]"
            ),
        ),
    )


def query_usage_events(
    conn: sqlite3.Connection,
    *,
    start_date: str,
    end_date: str,
    source: str = "delta_harness",
) -> list[dict[str, Any]]:
    """Return raw telemetry rows for one source and inclusive date range."""
    rows = conn.execute(
        "SELECT * FROM llm_usage_events "
        "WHERE source = ? AND recorded_date BETWEEN ? AND ? "
        "ORDER BY recorded_date ASC, provider ASC, model_id ASC, "
        "agent_tier ASC, usage_status ASC, request_id ASC",
        (source, start_date, end_date),
    ).fetchall()
    return [dict(row) for row in rows]


def upsert_exchange_rate(
    conn: sqlite3.Connection,
    *,
    rate_date: str,
    usd_to_idr: float,
    source_name: str = "manual",
) -> None:
    """Store one offline USD->IDR rate per date, replacing an existing row."""
    conn.execute(
        "INSERT INTO exchange_rates (rate_date, usd_to_idr, source_name) "
        "VALUES (?, ?, ?) "
        "ON CONFLICT(rate_date) DO UPDATE SET "
        "usd_to_idr = excluded.usd_to_idr, "
        "source_name = excluded.source_name, "
        "fetched_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        (rate_date, float(usd_to_idr), source_name),
    )


def get_exchange_rate(
    conn: sqlite3.Connection, rate_date: str
) -> dict[str, Any] | None:
    """Return the latest stored rate on or before ``rate_date``."""
    row = conn.execute(
        "SELECT rate_date, usd_to_idr, source_name, fetched_at "
        "FROM exchange_rates WHERE rate_date <= ? "
        "ORDER BY rate_date DESC LIMIT 1",
        (rate_date,),
    ).fetchone()
    return dict(row) if row is not None else None


def insert_model_pricing(
    conn: sqlite3.Connection,
    *,
    model_id: str,
    provider: str,
    price_miss_per_1m: float,
    price_hit_per_1m: float,
    price_out_per_1m: float,
    effective_from: str,
    currency: str = "IDR",
    price_write_per_1m: float = 0.0,
) -> None:
    conn.execute(
        "INSERT INTO model_pricing_history "
        "(model_id, provider, currency, price_miss_per_1m, price_hit_per_1m, "
        "price_write_per_1m, price_out_per_1m, effective_from) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            model_id,
            provider,
            currency,
            price_miss_per_1m,
            price_hit_per_1m,
            price_write_per_1m,
            price_out_per_1m,
            effective_from,
        ),
    )
