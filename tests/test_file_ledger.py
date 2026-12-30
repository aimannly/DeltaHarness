"""Tests for the Content-Addressed File Ledger (FR-31) and v0.2 DB helpers."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.ledger import db, file_ledger
from delta_harness.ledger.file_ledger import (
    FileRefNotFound,
    estimate_tokens,
    hash_text,
    record_rehydrate,
    register_or_check,
    sync_after_write,
)
from delta_harness.tools import read_file, rehydrate_ref, replace_text, write_file
from delta_harness.tools.path_guard import PathGuard

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def make_config() -> dict[str, Any]:
    return load_config(CONFIG_PATH)


@pytest.fixture
def vault() -> LocalTokenVault:
    return make_vault()


@pytest.fixture
def ledger(tmp_path: Path):
    path = tmp_path / "ledger.db"
    db.init_ledger_db(path)
    conn = db.connect(path)
    db.insert_session(conn, session_id="S-1", pinned_prefix_hash="prefix-hash")
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def usage_conn(tmp_path: Path):
    path = tmp_path / "global_usage.db"
    db.init_global_usage_db(path)
    conn = db.connect(path)
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    return root


def _register(
    conn: sqlite3.Connection,
    vault: LocalTokenVault,
    path: Path,
    raw_text: str,
    *,
    start_line: int = 1,
    end_line: int | None = None,
    lane: str = "executor",
    epoch_number: int = 1,
    zoom_level: str = "L3",
    config: dict[str, Any] | None = None,
):
    total_lines = len(raw_text.splitlines())
    if end_line is None:
        end_line = total_lines
    return register_or_check(
        conn,
        "S-1",
        path,
        start_line,
        end_line,
        vault.scrub(raw_text, origin_path=path),
        hash_text(raw_text),
        lane=lane,
        epoch_number=epoch_number,
        zoom_level=zoom_level,
        vault=vault,
        config=config,
    )


def _lines(count: int, prefix: str = "line") -> str:
    return "\n".join(f"{prefix} {i:03d} payload-" + "x" * 24 for i in range(1, count + 1)) + "\n"


# --- Pointer / resend behaviour --------------------------------------------


def test_unchanged_in_context_returns_ref_pointer(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(20)

    first = _register(ledger, vault, path, content)
    assert first.decision == "full"
    assert first.first_seen is True
    assert first.changed is False
    assert first.external_change is False
    assert isinstance(first.output, ScrubbedText)
    assert first.output.text == content
    assert first.file_id == "f01"

    second = _register(ledger, vault, path, content)
    assert second.decision == "ref"
    assert second.changed is False
    assert second.external_change is False
    assert isinstance(second.output, ScrubbedText)
    assert second.output.text == "[REF:f01#L1-20 | unchanged]"
    assert second.file_id == "f01"
    # No duplicate registry row for the same canonical path.
    count = ledger.execute(
        "SELECT COUNT(*) FROM file_registry WHERE session_id = 'S-1'"
    ).fetchone()[0]
    assert count == 1


def test_unchanged_after_flush_resends_content(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(12)
    assert _register(ledger, vault, path, content).decision == "full"

    # Simulate an epoch flush dropping the file from the active window.
    ledger.execute(
        "UPDATE file_ledger SET in_active_context = 0 WHERE session_id = 'S-1'"
    )
    ledger.commit()

    after_flush = _register(ledger, vault, path, content)
    assert after_flush.decision == "full"
    assert after_flush.changed is False
    assert after_flush.external_change is False
    assert after_flush.output.text == content
    row = ledger.execute(
        "SELECT in_active_context, visible_line_ranges FROM file_ledger "
        "WHERE session_id = 'S-1' AND file_id = 'f01'"
    ).fetchone()
    assert row["in_active_context"] == 1
    assert row["visible_line_ranges"] == "L1-12"

    # Once resent, it is visible again and the next read is a pointer.
    assert _register(ledger, vault, path, content).decision == "ref"


def test_partial_range_not_visible_resends_full_range(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(30)
    first = _register(ledger, vault, path, content, start_line=1, end_line=10)
    assert first.decision == "full"
    assert first.visible_line_ranges == "L1-10"

    covered = _register(ledger, vault, path, content, start_line=2, end_line=8)
    assert covered.decision == "ref"
    assert covered.output.text == "[REF:f01#L2-8 | unchanged]"

    uncovered = _register(ledger, vault, path, content, start_line=20, end_line=25)
    assert uncovered.decision == "full"
    assert "line 020" in uncovered.output.text
    assert "line 025" in uncovered.output.text
    assert "line 001" not in uncovered.output.text


def test_file_ledger_is_isolated_per_lane(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(10)
    executor_first = _register(ledger, vault, path, content, lane="executor")
    assert executor_first.decision == "full"

    planner_first = _register(ledger, vault, path, content, lane="planner")
    assert planner_first.decision == "full"
    assert planner_first.first_seen is True

    # Planner has not seen it yet; executor now gets a pointer.
    assert _register(ledger, vault, path, content, lane="executor").decision == "ref"


def test_file_blobs_are_content_addressed_and_cached(ledger, vault, tmp_path: Path) -> None:
    path_a = tmp_path / "src" / "a.py"
    path_b = tmp_path / "src" / "b.py"
    content = _lines(8)
    _register(ledger, vault, path_a, content)
    _register(ledger, vault, path_b, content)
    count = ledger.execute("SELECT COUNT(*) FROM file_blobs").fetchone()[0]
    assert count == 1


def test_file_blobs_are_scoped_per_session_with_distinct_placeholders(
    ledger, tmp_path: Path
) -> None:
    path = tmp_path / "src" / "secret.py"
    lines = [f"line {i:03d} payload-" + "x" * 24 for i in range(1, 7)]
    lines[2] = f"token = '{GHP}'"
    content = "\n".join(lines) + "\n"

    vault1 = make_vault()
    first = register_or_check(
        ledger,
        "S-1",
        path,
        1,
        6,
        vault1.scrub(content, origin_path=path),
        hash_text(content),
        lane="executor",
        epoch_number=1,
        vault=vault1,
    )
    assert first.decision == "full"
    assert "[SEC_01]" in first.output.text

    db.insert_session(ledger, session_id="S-2", pinned_prefix_hash="other")
    ledger.commit()
    vault2 = make_vault()
    vault2.seed_from_ledger(ledger)
    second = register_or_check(
        ledger,
        "S-2",
        path,
        1,
        6,
        vault2.scrub(content, origin_path=path),
        hash_text(content),
        lane="executor",
        epoch_number=1,
        vault=vault2,
    )
    assert second.decision == "full"
    assert second.first_seen is True
    assert second.file_id == "f01"
    assert "[SEC_02]" in second.output.text
    assert "[SEC_01]" not in second.output.text

    blobs = ledger.execute(
        "SELECT session_id, content_sha256, content_scrubbed FROM file_blobs "
        "ORDER BY session_id ASC"
    ).fetchall()
    assert len(blobs) == 2
    assert [row["session_id"] for row in blobs] == ["S-1", "S-2"]
    assert blobs[0]["content_sha256"] == blobs[1]["content_sha256"]
    assert "[SEC_01]" in blobs[0]["content_scrubbed"]
    assert "[SEC_02]" in blobs[1]["content_scrubbed"]

    out1 = rehydrate_ref(
        ledger,
        "f01",
        "L1-6",
        session_id="S-1",
        lane="executor",
        vault=vault1,
    )
    out2 = rehydrate_ref(
        ledger,
        "f01",
        "L1-6",
        session_id="S-2",
        lane="executor",
        vault=vault2,
    )
    assert "[SEC_01]" in out1.text and "[SEC_02]" not in out1.text
    assert "[SEC_02]" in out2.text and "[SEC_01]" not in out2.text
    with pytest.raises(FileRefNotFound):
        rehydrate_ref(
            ledger,
            "f01",
            "L1-6",
            session_id="S-1",
            lane="planner",
            vault=vault1,
        )


# --- External edits and diff threshold -------------------------------------


def test_external_edit_detected_by_sha256(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    old_content = _lines(80)
    _register(ledger, vault, path, old_content)

    # Edit made outside the harness: one line changed on disk.
    lines = old_content.splitlines()
    lines[40] = "line 041 payload-CHANGED-outside-the-harness"
    new_content = "\n".join(lines) + "\n"
    assert hash_text(new_content) != hash_text(old_content)

    result = _register(ledger, vault, path, new_content)
    assert result.changed is True
    assert result.external_change is True
    assert result.content_sha256 == hash_text(new_content)
    row = ledger.execute(
        "SELECT content_sha256 FROM file_ledger WHERE session_id = 'S-1'"
    ).fetchone()
    assert row["content_sha256"] == hash_text(new_content)


def test_small_diff_below_50_percent_returns_unified_diff(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    old_content = _lines(80)
    _register(ledger, vault, path, old_content)

    lines = old_content.splitlines()
    lines[40] = "line 041 payload-edited-by-tool"
    new_content = "\n".join(lines) + "\n"

    result = _register(ledger, vault, path, new_content)
    assert result.decision == "diff"
    assert result.changed is True
    assert result.external_change is True
    assert isinstance(result.output, ScrubbedText)
    text = result.output.text
    assert "--- " in text and "+++ " in text
    assert "-line 041 payload-" in text
    assert "+line 041 payload-edited-by-tool" in text
    assert "line 001 payload-" not in text
    diff_tokens = estimate_tokens(text)
    full_tokens = estimate_tokens(new_content)
    assert diff_tokens * 2 < full_tokens

    # Next read of the same new content is a pointer, not another diff.
    assert _register(ledger, vault, path, new_content).decision == "ref"


def test_diff_visible_ranges_match_new_side_hunks_only(
    ledger, vault, tmp_path: Path
) -> None:
    path = tmp_path / "src" / "app.py"
    old_content = _lines(200)
    _register(ledger, vault, path, old_content)

    lines = old_content.splitlines()
    lines[14] = "line 015 payload-edited-one"
    lines[149] = "line 150 payload-edited-two"
    new_content = "\n".join(lines) + "\n"

    diff = _register(
        ledger, vault, path, new_content, start_line=30, end_line=42
    )
    assert diff.decision == "diff"
    assert diff.visible_line_ranges == "L12-18,L147-153"
    row = ledger.execute(
        "SELECT visible_line_ranges FROM file_ledger WHERE session_id = 'S-1'"
    ).fetchone()
    assert row["visible_line_ranges"] == "L12-18,L147-153"

    first_hunk = _register(
        ledger, vault, path, new_content, start_line=12, end_line=18
    )
    assert first_hunk.decision == "ref"
    second_hunk = _register(
        ledger, vault, path, new_content, start_line=147, end_line=153
    )
    assert second_hunk.decision == "ref"

    outside = _register(
        ledger, vault, path, new_content, start_line=30, end_line=42
    )
    assert outside.decision == "full"
    assert "line 030" in outside.output.text
    assert "line 042" in outside.output.text


def test_large_diff_at_or_above_50_percent_resends_full(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    old_content = _lines(20, prefix="old")
    _register(ledger, vault, path, old_content)

    new_content = _lines(20, prefix="new")
    result = _register(ledger, vault, path, new_content)
    assert result.decision == "full"
    assert result.changed is True
    assert result.external_change is True
    assert result.output.text == new_content
    assert "--- " not in result.output.text


def test_diff_threshold_equality_resends_and_below_half_uses_diff(
    ledger, vault, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old_content = _lines(20)
    new_lines = old_content.splitlines()
    new_lines[10] = "changed line payload-" + "q" * 24
    new_content = "\n".join(new_lines) + "\n"

    def fake_equal(text: str) -> int:
        return 50 if text.startswith("--- ") else 100

    def fake_below(text: str) -> int:
        return 49 if text.startswith("--- ") else 100

    # Exactly 50% must resend full (condition is strictly < 50%).
    path_a = tmp_path / "src" / "a.py"
    _register(ledger, vault, path_a, old_content)
    monkeypatch.setattr(file_ledger, "estimate_tokens", fake_equal)
    assert _register(ledger, vault, path_a, new_content).decision == "full"

    # Just below 50% uses the unified diff.
    path_b = tmp_path / "src" / "b.py"
    _register(ledger, vault, path_b, old_content)
    monkeypatch.setattr(file_ledger, "estimate_tokens", fake_below)
    assert _register(ledger, vault, path_b, new_content).decision == "diff"


# --- Secret placeholder stability ------------------------------------------


def test_secret_placeholder_stable_in_diff_and_blob(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "secret.py"
    old_lines = [f"line {i:03d} payload-" + "x" * 24 for i in range(1, 41)]
    old_lines[19] = f"token = '{GHP}'"
    old_content = "\n".join(old_lines) + "\n"
    first = _register(ledger, vault, path, old_content)
    assert first.decision == "full"
    assert GHP not in first.output.text
    assert "[SEC_01]" in first.output.text

    new_lines = list(old_lines)
    # Edit a line adjacent to the secret so the unified diff hunk includes it.
    new_lines[18] = "line 019 payload-" + "z" * 24
    new_content = "\n".join(new_lines) + "\n"
    diff = _register(ledger, vault, path, new_content)
    assert diff.decision == "diff"
    assert GHP not in diff.output.text
    assert "[SEC_01]" in diff.output.text
    assert "token = '[SEC_01]'" in diff.output.text

    # No raw secret ever reaches file_blobs.
    blobs = ledger.execute("SELECT content_scrubbed FROM file_blobs").fetchall()
    assert blobs
    for row in blobs:
        assert GHP not in row["content_scrubbed"]
        assert "[SEC_01]" in row["content_scrubbed"]


def test_scrubbed_text_enforcement(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(5)
    digest = hash_text(content)

    with pytest.raises(TypeError, match="ScrubbedText"):
        register_or_check(ledger, "S-1", path, 1, 5, content, digest)  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="ScrubbedText"):
        sync_after_write(ledger, "S-1", path, content, digest)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        register_or_check(
            ledger,
            "S-1",
            path,
            1,
            5,
            vault.scrub(content),
            "not-a-sha256",
        )


# --- Rehydration counter and auto-promotion --------------------------------


def test_rehydrate_counter_and_auto_promote(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(30)
    result = _register(ledger, vault, path, content, start_line=1, end_line=10)

    first = record_rehydrate(
        ledger, "S-1", result.file_id, "L15-20", config=make_config()
    )
    assert first.rehydrate_count == 1
    assert first.threshold == 2
    assert first.auto_promoted is False
    assert first.line_range == (15, 20)
    assert "L1-10" in first.visible_line_ranges
    assert "L15-20" in first.visible_line_ranges

    second = record_rehydrate(
        ledger, "S-1", result.file_id, "L15-20", config=make_config()
    )
    assert second.rehydrate_count == 2
    assert second.auto_promoted is True
    row = ledger.execute(
        "SELECT rehydrate_count FROM file_ledger WHERE file_id = ?", (result.file_id,)
    ).fetchone()
    assert row["rehydrate_count"] == 2


def test_rehydrate_threshold_from_config(ledger, vault, tmp_path: Path) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(20)
    result = _register(ledger, vault, path, content)
    cfg = {"ledger": {"auto_promote_after_rehydrates": 3}}
    assert record_rehydrate(ledger, "S-1", result.file_id, (1, 5), config=cfg).auto_promoted is False
    assert record_rehydrate(ledger, "S-1", result.file_id, (1, 5), config=cfg).auto_promoted is False
    assert record_rehydrate(ledger, "S-1", result.file_id, (1, 5), config=cfg).auto_promoted is True


def test_rehydrate_unknown_file_raises(ledger) -> None:
    with pytest.raises(FileRefNotFound):
        record_rehydrate(ledger, "S-1", "f99")


# --- Synchronisation after write_file / replace_text -----------------------


def test_sync_after_write_file_keeps_pointer(workspace: Path, vault, ledger) -> None:
    guard = PathGuard(workspace, config=make_config())
    target = workspace / "src" / "app.py"
    target.write_text(_lines(10), encoding="utf-8")

    first = read_file(
        target,
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-1",
        config=make_config(),
        workspace=workspace,
    )
    assert "line 001" in first

    new_content = _lines(12, prefix="written")
    write_file(
        target,
        new_content,
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
        conn=ledger,
        session_id="S-1",
    )
    # The full file was written by the model, so it is in active context.
    after_write = _register(
        ledger, vault, target, target.read_bytes().decode("utf-8")
    )
    assert after_write.decision == "ref"
    assert after_write.output.text == "[REF:f01#L1-12 | unchanged]"


def test_sync_after_replace_text_invalidates_visible_range(
    workspace: Path, vault, ledger
) -> None:
    guard = PathGuard(workspace, config=make_config())
    target = workspace / "src" / "app.py"
    original = _lines(10)
    target.write_text(original, encoding="utf-8")

    read_file(
        target,
        guard=guard,
        vault=vault,
        conn=ledger,
        session_id="S-1",
        config=make_config(),
        workspace=workspace,
    )
    replace_text(
        target,
        "line 003 payload-" + "x" * 24,
        "line 003 payload-REPLACED",
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
        conn=ledger,
        session_id="S-1",
    )
    # open_verified reads with newline="" so raw CRLF is preserved on Windows.
    updated = target.read_bytes().decode("utf-8")
    row = ledger.execute(
        "SELECT in_active_context, content_sha256 FROM file_ledger WHERE file_id = 'f01'"
    ).fetchone()
    assert row["in_active_context"] == 0
    assert row["content_sha256"] == hash_text(updated)

    # A localized replace does not show the whole file, so next read resends.
    after_replace = _register(ledger, vault, target, updated)
    assert after_replace.decision == "full"
    assert "line 003 payload-REPLACED" in after_replace.output.text


# --- v0.2 DB helper integration --------------------------------------------


def test_db_window_helpers_and_resume_session_wrap_scrubbed_text(
    ledger, vault, usage_conn
) -> None:
    db.insert_epoch_snapshot(
        ledger,
        session_id="S-1",
        epoch_number=1,
        mode_at_epoch="coding",
        pinned_prefix_hash="prefix-hash",
        repo_map_l0=vault.scrub("map"),
        handoff_summary=vault.scrub("summary"),
        flush_reason="init",
    )
    db.insert_execution_transcript(
        ledger,
        session_id="S-1",
        epoch_number=1,
        turn_index=1,
        role="user",
        content_scrubbed=vault.scrub("hello"),
    )
    db.insert_execution_transcript(
        ledger,
        session_id="S-1",
        epoch_number=1,
        turn_index=2,
        role="assistant",
        content_scrubbed=vault.scrub("world"),
        tool_calls_json_scrubbed=vault.scrub("[]"),
    )
    ledger.commit()

    included = db.query_included_in_window(ledger, session_id="S-1")
    assert len(included) == 2
    assert all(isinstance(row["content_scrubbed"], ScrubbedText) for row in included)

    changed = db.set_included_in_window(
        ledger, session_id="S-1", included_in_window=0, turn_ids=[included[0]["turn_id"]]
    )
    assert changed == 1
    ledger.commit()
    remaining = db.query_included_in_window(ledger, session_id="S-1")
    assert [row["turn_index"] for row in remaining] == [2]

    resumed = db.resume_session(ledger, "S-1")
    assert resumed is not None
    assert isinstance(resumed.epoch_snapshots[0]["repo_map_l0"], ScrubbedText)
    assert isinstance(resumed.epoch_snapshots[0]["handoff_summary"], ScrubbedText)
    assert isinstance(resumed.transcript[0]["content_scrubbed"], ScrubbedText)
    assert isinstance(resumed.transcript[1]["tool_calls_json_scrubbed"], ScrubbedText)
    assert db.resume_session(ledger, "missing") is None

    db.insert_usage_event(
        usage_conn,
        request_id="req-1",
        project_hash="proj",
        session_id="S-1",
        execution_mode="coding",
        agent_tier="executor",
        provider="kenari",
        model_id="kenari/test-executor",
        epoch_number=2,
        flush_reason="context_limit",
        esgl_saved_tokens_est=321,
    )
    row = usage_conn.execute(
        "SELECT epoch_number, flush_reason, esgl_saved_tokens_est "
        "FROM llm_usage_events WHERE request_id = 'req-1'"
    ).fetchone()
    assert row["epoch_number"] == 2
    assert row["flush_reason"] == "context_limit"
    assert row["esgl_saved_tokens_est"] == 321


def test_sync_after_write_rejects_non_scrubbed_and_invalid_lane(
    ledger, vault, tmp_path: Path
) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(4)
    with pytest.raises(ValueError, match="lane"):
        sync_after_write(
            ledger,
            "S-1",
            path,
            vault.scrub(content),
            hash_text(content),
            lane="bogus",
        )
    with pytest.raises(ValueError, match="raw_sha256"):
        sync_after_write(ledger, "S-1", path, vault.scrub(content), "bad")
    assert file_ledger.DEFAULT_AUTO_PROMOTE_AFTER_REHYDRATES == 2
    assert hashlib.sha256(b"abc").hexdigest() == hash_text("abc")


@pytest.mark.parametrize("start,end", [(6, 6), (1, 6), (6, 10)])
def test_range_validation_rejects_start_or_end_beyond_file(
    ledger, vault, tmp_path: Path, start: int, end: int
) -> None:
    path = tmp_path / "src" / "app.py"
    content = _lines(5)
    with pytest.raises(ValueError):
        _register(
            ledger, vault, path, content, start_line=start, end_line=end
        )


@pytest.mark.parametrize("start,end", [(1, 1), (2, 1), (1, 3)])
def test_range_validation_rejects_invalid_ranges_on_empty_file(
    ledger, vault, tmp_path: Path, start: int, end: int
) -> None:
    path = tmp_path / "src" / "empty.py"
    with pytest.raises(ValueError):
        _register(ledger, vault, path, "", start_line=start, end_line=end)


def test_range_validation_keeps_whole_empty_file_read(
    ledger, vault, tmp_path: Path
) -> None:
    path = tmp_path / "src" / "empty.py"
    result = _register(ledger, vault, path, "", start_line=1, end_line=0)
    assert result.decision == "full"
    assert result.output.text == ""
    assert result.visible_line_ranges == ""
