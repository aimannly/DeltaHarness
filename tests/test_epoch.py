"""Tests for the context-threshold Epoch Flusher and over-cap guard (FR-06)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.ledger import db, epoch
from delta_harness.ledger.capsule import Capsule
from delta_harness.ledger.epoch import (
    SAFETY_MARGIN_TOKENS,
    FlushResult,
    assemble_capsule,
    flush_epoch,
    get_current_epoch,
    maybe_flush_epoch,
    record_esgl_metadata,
)
from delta_harness.ledger.file_ledger import (
    hash_text,
    record_rehydrate,
    register_or_check,
)

VERSION = "0.4.0"
MODEL = "kenari/muse-ember-1-1"
PROMPT = "You are DeltaHarness in single-lane executor mode."
TOOLSET = "toolset-digest-abc"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


@pytest.fixture
def vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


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


def add_turn(
    conn: sqlite3.Connection,
    vault: LocalTokenVault,
    *,
    index: int,
    role: str,
    content: str = "",
    epoch_number: int = 1,
    tool_calls: list[dict] | None = None,
    tool_call_id: str | None = None,
) -> None:
    db.insert_execution_transcript(
        conn,
        session_id="S-1",
        epoch_number=epoch_number,
        turn_index=index,
        role=role,
        content_scrubbed=vault.scrub(content),
        tool_calls_json_scrubbed=(
            vault.scrub(json.dumps(tool_calls, ensure_ascii=False))
            if tool_calls is not None
            else None
        ),
        tool_call_id=tool_call_id,
    )


def call_maybe(
    conn: sqlite3.Connection,
    vault: LocalTokenVault,
    *,
    current_epoch: int | None = None,
    context_limit: int = 120_000,
    output_limit: int = 16_000,
    safety_margin: int = 4_000,
) -> FlushResult:
    epoch_number = (
        get_current_epoch(conn, "S-1", "executor")
        if current_epoch is None
        else current_epoch
    )
    return maybe_flush_epoch(
        conn,
        "S-1",
        "executor",
        epoch_number,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        context_limit,
        output_limit,
        safety_margin=safety_margin,
        version=VERSION,
    )


def test_safety_margin_default_yields_100k_threshold() -> None:
    assert SAFETY_MARGIN_TOKENS == 4_000
    assert 120_000 - 16_000 - SAFETY_MARGIN_TOKENS == 100_000


def test_no_flush_below_threshold(ledger, vault) -> None:
    add_turn(ledger, vault, index=1, role="user", content="x" * 3000)
    ledger.commit()

    result = call_maybe(
        ledger,
        vault,
        context_limit=2_000,
        output_limit=500,
        safety_margin=100,
    )
    assert result.status == "no_flush_needed"
    assert result.success is True
    assert result.epoch_number == 1
    assert result.esgl_saved_tokens_est == 0
    assert ledger.execute("SELECT COUNT(*) FROM epoch_snapshots").fetchone()[0] == 0
    assert get_current_epoch(ledger, "S-1", "executor") == 1
    assert result.capsule is not None
    # Nothing dropped from the active window.
    assert ledger.execute(
        "SELECT COUNT(*) FROM execution_transcript WHERE included_in_window = 1"
    ).fetchone()[0] == 1


def test_flush_triggers_exactly_at_threshold(ledger, vault) -> None:
    from delta_harness.ledger.capsule import (
        build_frozen_layer,
        build_pinned_prefix_layer,
    )

    pinned = build_pinned_prefix_layer(VERSION, MODEL, PROMPT, TOOLSET, vault)
    frozen = build_frozen_layer(ledger, "S-1", "executor", vault)
    threshold = 6_000 - 800 - 200
    needed = threshold - pinned.token_estimate - frozen.token_estimate
    assert needed > 1
    # estimate_message_tokens uses ceil((chars + 3) / 4).
    content = "a" * (4 * needed - 3)
    add_turn(ledger, vault, index=1, role="user", content=content)
    ledger.commit()

    result = epoch.maybe_flush_epoch(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        6_000,
        800,
        safety_margin_tokens=200,
        version=VERSION,
    )
    assert result.status == "ok"
    assert result.epoch_number == 2
    assert result.capsule is not None
    assert result.capsule.total_tokens <= threshold
    assert ledger.execute("SELECT COUNT(*) FROM epoch_snapshots").fetchone()[0] == 1


def test_flush_at_threshold_rebuilds_capsule_under_limit(ledger, vault) -> None:
    add_turn(ledger, vault, index=1, role="user", content="a" * 3000)
    add_turn(ledger, vault, index=2, role="assistant", content="ok")
    ledger.commit()
    threshold = 2_000 - 500 - 100

    before = call_maybe(
        ledger,
        vault,
        context_limit=2_000,
        output_limit=500,
        safety_margin=100,
    )
    assert before.status == "no_flush_needed"
    first_user_message = "a" * 3000

    add_turn(ledger, vault, index=3, role="user", content="b" * 3000)
    ledger.commit()

    result = call_maybe(
        ledger,
        vault,
        context_limit=2_000,
        output_limit=500,
        safety_margin=100,
    )
    assert result.status == "ok"
    assert result.success is True
    assert result.epoch_number == 2
    assert result.error is None
    assert result.esgl_saved_tokens_est > 0
    assert result.capsule is not None
    assert result.capsule.total_tokens <= threshold
    assert result.capsule.pinned_prefix_hash == Capsule.compute_pinned_prefix_hash(
        VERSION, MODEL, PROMPT, TOOLSET
    )
    assert get_current_epoch(ledger, "S-1", "executor") == 2

    snapshot = ledger.execute(
        "SELECT * FROM epoch_snapshots WHERE session_id = 'S-1' "
        "AND lane = 'executor' AND epoch_number = 2"
    ).fetchone()
    assert snapshot is not None
    assert snapshot["flush_reason"] == "context_limit"
    assert snapshot["mode_at_epoch"] == "coding"
    assert snapshot["pinned_prefix_hash"] == result.capsule.pinned_prefix_hash
    assert snapshot["capsule_token_estimate"] == result.capsule.total_tokens

    window_messages = result.capsule.window.messages
    assert window_messages[-1]["role"] == "user"
    assert window_messages[-1]["content"] == "b" * 3000
    assert all(
        message.get("content") != first_user_message
        for message in result.capsule.to_messages()
    )
    included = ledger.execute(
        "SELECT role, content_scrubbed, included_in_window FROM execution_transcript "
        "ORDER BY turn_index ASC"
    ).fetchall()
    assert [row["included_in_window"] for row in included] == [0, 0, 1]
    assert included[-1]["content_scrubbed"] == "b" * 3000


def test_flush_preserves_newest_tool_call_and_result_pair(ledger, vault) -> None:
    add_turn(ledger, vault, index=1, role="user", content="old " + "q" * 3000)
    add_turn(ledger, vault, index=2, role="assistant", content="old answer")
    calls = [
        {
            "id": "call-7",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
        }
    ]
    add_turn(
        ledger,
        vault,
        index=3,
        role="assistant",
        content="",
        tool_calls=calls,
    )
    add_turn(
        ledger,
        vault,
        index=4,
        role="tool",
        content="r" * 3000,
        tool_call_id="call-7",
    )
    ledger.commit()

    result = call_maybe(
        ledger,
        vault,
        context_limit=2_000,
        output_limit=500,
        safety_margin=100,
    )
    assert result.status == "ok"
    assert result.epoch_number == 2
    assert result.capsule is not None
    roles = [m["role"] for m in result.capsule.window.messages]
    assert roles == ["assistant", "tool"]
    assert result.capsule.window.messages[0]["tool_calls"][0]["id"] == "call-7"
    assert result.capsule.window.messages[1]["tool_call_id"] == "call-7"
    rows = ledger.execute(
        "SELECT turn_index, included_in_window FROM execution_transcript "
        "ORDER BY turn_index ASC"
    ).fetchall()
    assert [row["included_in_window"] for row in rows] == [0, 0, 1, 1]


def test_over_cap_does_not_flush_repeatedly(ledger, vault) -> None:
    add_turn(ledger, vault, index=1, role="user", content="x" * 1000)
    ledger.commit()

    first = call_maybe(
        ledger,
        vault,
        context_limit=300,
        output_limit=100,
        safety_margin=50,
    )
    assert first.status == "over_cap"
    assert first.success is False
    assert first.error == "over_cap_after_flush"
    assert first.epoch_number == 2
    assert first.capsule is not None
    assert first.capsule.total_tokens > 150
    assert get_current_epoch(ledger, "S-1", "executor") == 2
    snapshots = ledger.execute(
        "SELECT epoch_number, capsule_token_estimate FROM epoch_snapshots "
        "ORDER BY epoch_number ASC"
    ).fetchall()
    assert len(snapshots) == 1
    assert snapshots[0]["epoch_number"] == 2
    assert snapshots[0]["capsule_token_estimate"] > 150

    # A second decision at the new epoch reports over_cap without flushing again.
    second = call_maybe(
        ledger,
        vault,
        context_limit=300,
        output_limit=100,
        safety_margin=50,
    )
    assert second.status == "over_cap"
    assert second.error == "over_cap_after_flush"
    assert second.epoch_number == 2
    assert second.esgl_saved_tokens_est == 0
    assert ledger.execute("SELECT COUNT(*) FROM epoch_snapshots").fetchone()[0] == 1

    direct = flush_epoch(
        ledger,
        "S-1",
        "executor",
        2,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        300,
        100,
        safety_margin=50,
        version=VERSION,
    )
    assert direct.status == "over_cap"
    assert direct.success is False
    assert direct.epoch_number == 2
    assert ledger.execute("SELECT COUNT(*) FROM epoch_snapshots").fetchone()[0] == 1


def test_flush_invalidates_active_file_ledger_refs(ledger, vault) -> None:
    content = "line 1\nline 2\nline 3\n"
    first = register_or_check(
        ledger,
        "S-1",
        "src/app.py",
        1,
        3,
        vault.scrub(content),
        "a" * 64,
        lane="executor",
        epoch_number=1,
        vault=vault,
    )
    assert first.decision == "full"
    assert first.file_id == "f01"
    assert register_or_check(
        ledger,
        "S-1",
        "src/app.py",
        1,
        3,
        vault.scrub(content),
        "a" * 64,
        lane="executor",
        epoch_number=1,
        vault=vault,
    ).decision == "ref"
    add_turn(ledger, vault, index=1, role="user", content="hi")
    ledger.commit()

    result = flush_epoch(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    )
    assert result.status == "ok"
    row = ledger.execute(
        "SELECT in_active_context, visible_line_ranges FROM file_ledger "
        "WHERE session_id = 'S-1' AND lane = 'executor' AND file_id = 'f01'"
    ).fetchone()
    assert row["in_active_context"] == 0
    assert row["visible_line_ranges"] == ""

    # Flushed file content must be resent, never a [REF:] to discarded context.
    resend = register_or_check(
        ledger,
        "S-1",
        "src/app.py",
        1,
        3,
        vault.scrub(content),
        "a" * 64,
        lane="executor",
        epoch_number=2,
        vault=vault,
    )
    assert resend.decision == "full"
    assert "line 1" in resend.output.text
    assert result.capsule is not None
    assert assemble_capsule(
        ledger,
        "S-1",
        "executor",
        2,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    ).serialize() == result.capsule.serialize()


def test_auto_promoted_file_embeds_slice_in_next_snapshot_only(
    ledger, vault
) -> None:
    content_lines = [f"line {i:03d} payload" for i in range(1, 31)]
    content_lines[14] = f"line 015 token={GHP}"
    content = "\n".join(content_lines) + "\n"
    registered = register_or_check(
        ledger,
        "S-1",
        "src/app.py",
        1,
        30,
        vault.scrub(content),
        hash_text(content),
        lane="executor",
        epoch_number=1,
        vault=vault,
    )
    assert registered.file_id == "f01"

    before = assemble_capsule(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    ).serialize()
    cfg = {"ledger": {"auto_promote_after_rehydrates": 2}}
    first = record_rehydrate(
        ledger, "S-1", "f01", "L15-20", config=cfg
    )
    assert first.auto_promoted is False
    second = record_rehydrate(
        ledger, "S-1", "f01", "L15-20", config=cfg
    )
    assert second.auto_promoted is True

    before_flush = assemble_capsule(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    ).serialize()
    assert before_flush == before
    assert "line 015" not in before_flush

    add_turn(ledger, vault, index=1, role="user", content="continue")
    ledger.commit()
    result = flush_epoch(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    )
    assert result.status == "ok"
    row = ledger.execute(
        "SELECT handoff_summary FROM epoch_snapshots "
        "WHERE session_id = 'S-1' AND lane = 'executor' AND epoch_number = 2"
    ).fetchone()
    handoff = str(row["handoff_summary"])
    assert "Promoted: f01" in handoff
    assert "line 015" in handoff
    assert "line 020" in handoff
    assert "line 001" not in handoff
    assert GHP not in handoff
    assert "[SEC_" in handoff
    assert result.capsule is not None
    assert "line 015" in result.capsule.serialize()
    pending = ledger.execute(
        "SELECT promote_pending, promote_ranges FROM file_ledger "
        "WHERE session_id = 'S-1' AND file_id = 'f01'"
    ).fetchone()
    assert pending["promote_pending"] == 0
    assert pending["promote_ranges"] == ""


def test_auto_promote_threshold_honored_across_flushes(ledger, vault) -> None:
    content = "\n".join(f"line {i:03d} payload" for i in range(1, 21)) + "\n"
    register_or_check(
        ledger,
        "S-1",
        "src/app.py",
        1,
        20,
        vault.scrub(content),
        hash_text(content),
        lane="executor",
        epoch_number=1,
        vault=vault,
    )
    cfg = {"ledger": {"auto_promote_after_rehydrates": 3}}
    assert (
        record_rehydrate(ledger, "S-1", "f01", "L5-7", config=cfg).auto_promoted
        is False
    )
    assert (
        record_rehydrate(ledger, "S-1", "f01", "L5-7", config=cfg).auto_promoted
        is False
    )
    first_flush = flush_epoch(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    )
    assert first_flush.status == "ok"
    first_handoff = ledger.execute(
        "SELECT handoff_summary FROM epoch_snapshots WHERE epoch_number = 2"
    ).fetchone()["handoff_summary"]
    assert "Promoted:" not in str(first_handoff)

    assert (
        record_rehydrate(ledger, "S-1", "f01", "L5-7", config=cfg).auto_promoted
        is True
    )
    second_flush = flush_epoch(
        ledger,
        "S-1",
        "executor",
        2,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    )
    assert second_flush.status == "ok"
    second_handoff = ledger.execute(
        "SELECT handoff_summary FROM epoch_snapshots WHERE epoch_number = 3"
    ).fetchone()["handoff_summary"]
    assert "Promoted: f01" in str(second_handoff)
    assert "line 005" in str(second_handoff)
    assert "line 007" in str(second_handoff)


def test_flush_rolls_back_atomically_on_error(ledger, vault, monkeypatch) -> None:
    add_turn(ledger, vault, index=1, role="user", content="hello")
    ledger.commit()
    register_or_check(
        ledger,
        "S-1",
        "src/app.py",
        1,
        1,
        vault.scrub("hello\n"),
        "b" * 64,
        lane="executor",
        epoch_number=1,
        vault=vault,
    )

    def boom(*args, **kwargs):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(epoch, "_invalidate_active_context", boom)
    result = flush_epoch(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    )
    assert result.status == "error"
    assert result.success is False
    assert "simulated failure" in (result.error or "")
    assert ledger.execute("SELECT COUNT(*) FROM epoch_snapshots").fetchone()[0] == 0
    assert ledger.execute(
        "SELECT included_in_window FROM execution_transcript"
    ).fetchone()[0] == 1
    assert ledger.execute(
        "SELECT in_active_context FROM file_ledger WHERE file_id = 'f01'"
    ).fetchone()[0] == 1
    assert get_current_epoch(ledger, "S-1", "executor") == 1


def test_record_esgl_metadata_is_telemetry_noop(ledger, vault) -> None:
    result = flush_epoch(
        ledger,
        "S-1",
        "executor",
        1,
        vault,
        PROMPT,
        MODEL,
        TOOLSET,
        120_000,
        16_000,
        safety_margin=4_000,
        version=VERSION,
    )
    assert result.status == "ok"
    before = ledger.execute(
        "SELECT capsule_token_estimate FROM epoch_snapshots WHERE epoch_number = 2"
    ).fetchone()[0]
    record_esgl_metadata(ledger, "S-1", "executor", 2, 12345)
    after = ledger.execute(
        "SELECT capsule_token_estimate FROM epoch_snapshots WHERE epoch_number = 2"
    ).fetchone()[0]
    assert before == after
