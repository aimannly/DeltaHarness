"""Tests for DB insert helpers, ScrubbedText enforcement and BEGIN IMMEDIATE."""

from __future__ import annotations

import sqlite3

import pytest

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.ledger import db


@pytest.fixture
def vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    db.insert_session(conn, session_id="S-1", pinned_prefix_hash="prefix-hash")
    db.insert_task(conn, task_id="T-1", session_id="S-1")
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def usage_conn(tmp_path):
    path = tmp_path / "global_usage.db"
    db.init_global_usage_db(path)
    conn = db.connect(path)
    try:
        yield conn
    finally:
        conn.close()


def test_scrubbed_text_cannot_be_constructed_directly() -> None:
    with pytest.raises(TypeError, match="LocalTokenVault"):
        ScrubbedText("raw text")


def test_vault_returns_scrubbed_text(vault: LocalTokenVault) -> None:
    result = vault.scrub("hello")
    assert isinstance(result, ScrubbedText)
    assert str(result) == "hello"


@pytest.mark.parametrize(
    "field_name", ["command_or_target", "summary_pointer", "top_error", "artifact_scrubbed"]
)
def test_action_receipt_free_text_requires_scrubbed_text(
    ledger, vault: LocalTokenVault, field_name: str
) -> None:
    kwargs = {
        "session_id": "S-1",
        "receipt_id": "RCPT-01",
        "epoch_number": 1,
        "tool_name": "shell",
        "command_or_target": vault.scrub("pytest -q"),
        "summary_pointer": vault.scrub("1 failed, 2 passed"),
        "top_error": vault.scrub("AssertionError"),
        "raw_bytes": 100,
        "compiled_bytes": 40,
        "artifact_scrubbed": vault.scrub("full output"),
    }
    kwargs[field_name] = "raw text"
    with pytest.raises(TypeError, match=field_name):
        db.insert_action_receipt(ledger, **kwargs)


def test_action_receipt_stores_scrubbed_text(ledger, vault: LocalTokenVault) -> None:
    dummy_secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
    scrubbed = vault.scrub(f"token={dummy_secret}", origin_path="a.txt")
    db.insert_action_receipt(
        ledger,
        session_id="S-1",
        receipt_id="RCPT-01",
        epoch_number=1,
        tool_name="shell",
        command_or_target=scrubbed,
        summary_pointer=scrubbed,
        top_error=None,
        raw_bytes=100,
        compiled_bytes=40,
        artifact_scrubbed=scrubbed,
    )
    row = ledger.execute(
        "SELECT * FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()
    assert row is not None
    assert "[SEC_01]" in row["command_or_target"]
    assert dummy_secret not in row["command_or_target"]
    assert row["top_error"] is None


@pytest.mark.parametrize("field_name", ["repo_map_l0", "handoff_summary"])
def test_epoch_snapshot_free_text_requires_scrubbed_text(
    ledger, vault: LocalTokenVault, field_name: str
) -> None:
    kwargs = {
        "session_id": "S-1",
        "epoch_number": 1,
        "mode_at_epoch": "coding",
        "pinned_prefix_hash": "hash",
        "repo_map_l0": vault.scrub("map"),
        "handoff_summary": vault.scrub("summary"),
    }
    kwargs[field_name] = "raw"
    with pytest.raises(TypeError, match=field_name):
        db.insert_epoch_snapshot(ledger, **kwargs)

    db.insert_epoch_snapshot(
        ledger,
        session_id="S-1",
        epoch_number=2,
        mode_at_epoch="coding",
        pinned_prefix_hash="hash",
    )
    row = ledger.execute(
        "SELECT * FROM epoch_snapshots WHERE epoch_number = 2"
    ).fetchone()
    assert row["repo_map_l0"] is None
    assert row["handoff_summary"] is None


@pytest.mark.parametrize(
    "field_name", ["content_scrubbed", "tool_calls_json_scrubbed"]
)
def test_execution_transcript_free_text_requires_scrubbed_text(
    ledger, vault: LocalTokenVault, field_name: str
) -> None:
    kwargs = {
        "session_id": "S-1",
        "epoch_number": 1,
        "turn_index": 1,
        "role": "assistant",
        "content_scrubbed": vault.scrub("hello"),
        "tool_calls_json_scrubbed": vault.scrub("[]"),
        "task_id": "T-1",
    }
    kwargs[field_name] = "raw"
    with pytest.raises(TypeError, match=field_name):
        db.insert_execution_transcript(ledger, **kwargs)


def test_task_fk_sets_null_on_task_delete(ledger, vault: LocalTokenVault) -> None:
    db.insert_execution_transcript(
        ledger,
        session_id="S-1",
        epoch_number=1,
        turn_index=1,
        role="user",
        content_scrubbed=vault.scrub("hi"),
        task_id="T-1",
    )
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_execution_transcript(
            ledger,
            session_id="S-1",
            epoch_number=1,
            turn_index=2,
            role="user",
            content_scrubbed=vault.scrub("bad task"),
            task_id="missing-task",
        )
    ledger.execute("DELETE FROM tasks WHERE task_id = 'T-1'")
    row = ledger.execute(
        "SELECT task_id FROM execution_transcript WHERE turn_index = 1"
    ).fetchone()
    assert row["task_id"] is None


@pytest.mark.parametrize(
    "field_name",
    ["target_files_json", "plan_markdown_scrubbed", "user_feedback_scrubbed"],
)
def test_plan_artifact_free_text_requires_scrubbed_text(
    ledger, vault: LocalTokenVault, field_name: str
) -> None:
    kwargs = {
        "session_id": "S-1",
        "plan_id": "PLAN-01",
        "planner_model": "kenari/deepseek-v4-1-flash-1214",
        "target_files_json": vault.scrub("[]"),
        "plan_markdown_scrubbed": vault.scrub("plan"),
        "user_feedback_scrubbed": vault.scrub("feedback"),
        "task_id": "T-1",
    }
    kwargs[field_name] = "raw"
    with pytest.raises(TypeError, match=field_name):
        db.insert_plan_artifact(ledger, **kwargs)


def test_file_blob_and_registry_require_scrubbed_text(
    ledger, vault: LocalTokenVault
) -> None:
    with pytest.raises(TypeError, match="session_id"):
        db.insert_file_blob(ledger, content_sha256="abc", content_scrubbed="raw")
    db.insert_file_blob(
        ledger,
        session_id="S-1",
        content_sha256="abc",
        content_scrubbed=vault.scrub("file body"),
    )
    assert (
        ledger.execute(
            "SELECT content_scrubbed FROM file_blobs WHERE content_sha256 = 'abc'"
        ).fetchone()[0]
        == "file body"
    )

    with pytest.raises(TypeError, match="canonical_path"):
        db.insert_file_registry(
            ledger, session_id="S-1", file_id="f01", canonical_path="raw/path.py"
        )
    db.insert_file_registry(
        ledger,
        session_id="S-1",
        file_id="f01",
        canonical_path=vault.scrub("raw/path.py"),
    )

    with pytest.raises(sqlite3.IntegrityError):
        ledger.execute(
            "INSERT INTO file_ledger "
            "(file_id, lane, session_id, content_sha256, zoom_level, "
            "visible_line_ranges, last_seen_epoch) "
            "VALUES ('f01', 'executor', 'S-1', 'missing-blob', 'L3', '1-1', 1)"
        )


@pytest.mark.parametrize("field_name", ["scope_tags", "rule_line_scrubbed"])
def test_agent_learning_free_text_requires_scrubbed_text(
    ledger, vault: LocalTokenVault, field_name: str
) -> None:
    kwargs = {
        "learning_id": "L-1",
        "signature_hash": "sig",
        "category": "code_error",
        "scope_tags": vault.scrub("py"),
        "rule_line_scrubbed": vault.scrub("rule"),
    }
    kwargs[field_name] = "raw"
    with pytest.raises(TypeError, match=field_name):
        db.insert_agent_learning(ledger, **kwargs)


@pytest.mark.parametrize(
    "field_name", ["input_spec_json", "output_payload_json", "error_message"]
)
def test_agent_task_free_text_requires_scrubbed_text(
    ledger, vault: LocalTokenVault, field_name: str
) -> None:
    kwargs = {
        "task_id": "AT-1",
        "session_id": "S-1",
        "assigned_agent": "worker",
        "mode": "multi-agent",
        "input_spec_json": vault.scrub("{}"),
        "output_payload_json": vault.scrub("{}"),
        "error_message": vault.scrub("none"),
    }
    kwargs[field_name] = "raw"
    with pytest.raises(TypeError, match=field_name):
        db.insert_agent_task(ledger, **kwargs)


@pytest.mark.parametrize(
    "field_name",
    ["task_id", "run_id", "scenario", "variant", "failed_attempts_json"],
)
def test_usage_event_free_text_requires_scrubbed_text(
    usage_conn, vault: LocalTokenVault, field_name: str
) -> None:
    kwargs = {
        "request_id": "req-1",
        "project_hash": "proj",
        "session_id": "S-1",
        "execution_mode": "coding",
        "agent_tier": "executor",
        "provider": "kenari",
        "model_id": "kenari/test-executor",
        "task_id": vault.scrub("T-1"),
        "run_id": vault.scrub("run-1"),
        "scenario": vault.scrub("C"),
        "variant": vault.scrub("baseline"),
    }
    kwargs[field_name] = "raw"
    with pytest.raises(TypeError, match=field_name):
        db.insert_usage_event(usage_conn, **kwargs)


def test_usage_event_records_raw_and_corrected_tokens(
    usage_conn, vault: LocalTokenVault
) -> None:
    db.insert_usage_event(
        usage_conn,
        request_id="req-1",
        project_hash="proj",
        session_id="S-1",
        execution_mode="coding",
        agent_tier="executor",
        provider="kenari",
        model_id="kenari/test-executor",
        raw_input_tokens=12000,
        gateway_buffer_applied=2000,
        gateway_version="0.6.3",
        input_tokens=10000,
        cached_tokens=4000,
        cache_write_tokens=None,
        reasoning_tokens=123,
        output_tokens=500,
        tier0_saved_tokens_est=77,
        esgl_saved_tokens_est=33,
        rehydration_count=2,
        usage_status="exact",
        recorded_date="2026-12-22",
        scenario=vault.scrub("C"),
        variant=vault.scrub("delta"),
    )
    row = usage_conn.execute(
        "SELECT * FROM llm_usage_events WHERE request_id = 'req-1'"
    ).fetchone()
    assert row["raw_input_tokens"] == 12000
    assert row["gateway_buffer_applied"] == 2000
    assert row["gateway_version"] == "0.6.3"
    assert row["input_tokens"] == 10000
    assert row["cached_tokens"] == 4000
    assert row["cache_write_tokens"] is None
    assert row["reasoning_tokens"] == 123
    assert row["output_tokens"] == 500
    assert row["cost_usd_est"] is None
    assert row["tier0_saved_tokens_est"] == 77
    assert row["esgl_saved_tokens_est"] == 33
    assert row["rehydration_count"] == 2
    assert row["scenario"] == "C"
    assert row["attempts"] == 1
    assert row["failed_attempts_json"] == "[]"


def test_usage_event_records_attempts_and_failed_attempt_reasons(
    usage_conn, vault: LocalTokenVault
) -> None:
    failures = vault.scrub(
        '[{"attempt": 1, "model": "kenari/test-executor", '
        '"reason": "9Router HTTP 503: busy"}]'
    )
    db.insert_usage_event(
        usage_conn,
        request_id="req-attempts",
        project_hash="proj",
        session_id="S-1",
        execution_mode="coding",
        agent_tier="executor",
        provider="kenari",
        model_id="kenari/test-executor",
        attempts=3,
        failed_attempts_json=failures,
        recorded_date="2026-12-22",
    )
    row = usage_conn.execute(
        "SELECT attempts, failed_attempts_json FROM llm_usage_events "
        "WHERE request_id = 'req-attempts'"
    ).fetchone()
    assert row["attempts"] == 3
    assert row["failed_attempts_json"] == failures.text


def test_lane_binding_and_plan_task_update_helpers(
    ledger, vault: LocalTokenVault
) -> None:
    db.upsert_lane_binding(
        ledger,
        session_id="S-1",
        lane="planner",
        role="planner",
        model_id="kenari/deepseek-v4-1-flash-1214",
        pinned_prefix_hash="h1",
        context_limit=120_000,
        output_limit=16_000,
    )
    db.upsert_lane_binding(
        ledger,
        session_id="S-1",
        lane="planner",
        role="planner",
        model_id="custom/planner",
        pinned_prefix_hash="h2",
    )
    bindings = db.get_lane_bindings(ledger, "S-1")
    assert bindings["planner"]["model_id"] == "custom/planner"
    assert bindings["planner"]["pinned_prefix_hash"] == "h2"
    resumed = db.resume_session(ledger, "S-1")
    assert resumed is not None
    assert resumed.lane_bindings[0]["lane"] == "planner"

    db.update_task(ledger, "T-1", escalation_count=2, budget_used=123)
    row = ledger.execute(
        "SELECT escalation_count, budget_used FROM tasks WHERE task_id = 'T-1'"
    ).fetchone()
    assert row["escalation_count"] == 2
    assert row["budget_used"] == 123

    db.insert_plan_artifact(
        ledger,
        session_id="S-1",
        plan_id="PLAN-01",
        planner_model="p",
        target_files_json=vault.scrub("[]"),
        plan_markdown_scrubbed=vault.scrub("plan"),
    )
    db.update_plan_artifact_status(
        ledger, session_id="S-1", plan_id="PLAN-01", version=1, status="approved"
    )
    plan_row = ledger.execute(
        "SELECT plan_sha256 FROM plan_artifacts WHERE plan_id = 'PLAN-01'"
    ).fetchone()
    assert plan_row["plan_sha256"] == db.plan_artifact_hash(
        "plan", "[]", plan_id="PLAN-01", version=1
    )
    approval_hash = db.approve_plan_artifact(
        ledger,
        session_id="S-1",
        plan_id="PLAN-01",
        version=1,
        plan_sha256=plan_row["plan_sha256"],
        approved_by="test-user",
        approved_at="2026-01-01T00:00:00.000Z",
    )
    plan_row = ledger.execute(
        "SELECT approved_by, approved_at, approval_hash FROM plan_artifacts "
        "WHERE plan_id = 'PLAN-01'"
    ).fetchone()
    assert plan_row["approved_by"] == "test-user"
    assert plan_row["approved_at"] == "2026-01-01T00:00:00.000Z"
    assert plan_row["approval_hash"] == approval_hash
    with pytest.raises(TypeError, match="user_feedback_scrubbed"):
        db.update_plan_artifact_feedback(
            ledger,
            session_id="S-1",
            plan_id="PLAN-01",
            version=1,
            user_feedback_scrubbed="raw",
        )
    db.update_plan_artifact_feedback(
        ledger,
        session_id="S-1",
        plan_id="PLAN-01",
        version=1,
        user_feedback_scrubbed=vault.scrub("feedback"),
    )
    latest = db.latest_plan_artifact(ledger, "S-1")
    assert latest is not None
    assert latest["status"] == "approved"
    assert str(latest["user_feedback_scrubbed"]) == "feedback"
    assert db.next_plan_id(ledger, "S-1") == "PLAN-02"


def test_immediate_transaction_commits_and_rolls_back(tmp_path) -> None:
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    try:
        with db.immediate_transaction(conn):
            db.insert_session(
                conn, session_id="S-TX", pinned_prefix_hash="hash"
            )
            assert conn.in_transaction
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE session_id = 'S-TX'"
            ).fetchone()[0]
            == 1
        )

        with pytest.raises(RuntimeError):
            with db.immediate_transaction(conn):
                db.insert_session(
                    conn, session_id="S-RB", pinned_prefix_hash="hash"
                )
                raise RuntimeError("boom")
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE session_id = 'S-RB'"
            ).fetchone()[0]
            == 0
        )
        assert not conn.in_transaction
    finally:
        conn.close()


def test_immediate_transaction_blocks_second_writer(tmp_path) -> None:
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    first = db.connect(path)
    second = db.connect(path)
    try:
        with db.immediate_transaction(first):
            first.execute(
                "INSERT INTO sessions (session_id, active_mode, pinned_prefix_hash) "
                "VALUES ('S-1', 'coding', 'hash')"
            )
            second.execute("PRAGMA busy_timeout = 50")
            with pytest.raises(sqlite3.OperationalError):
                second.execute("BEGIN IMMEDIATE")
    finally:
        first.close()
        second.close()

def test_session_title_rename_and_delete_helpers(tmp_path) -> None:
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    try:
        db.insert_session(
            conn,
            session_id="S-ren",
            pinned_prefix_hash="hash",
            title="Initial title",
        )
        row = conn.execute(
            "SELECT title FROM sessions WHERE session_id = 'S-ren'"
        ).fetchone()
        assert row[0] == "Initial title"
        assert db.rename_session(conn, "S-ren", "  New title  ") is True
        assert conn.execute(
            "SELECT title FROM sessions WHERE session_id = 'S-ren'"
        ).fetchone()[0] == "New title"
        assert db.rename_session(conn, "S-missing", "x") is False
        assert db.delete_session(conn, "S-ren") is True
        assert db.delete_session(conn, "S-ren") is False
        assert conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE session_id = 'S-ren'"
        ).fetchone()[0] == 0
    finally:
        conn.close()
