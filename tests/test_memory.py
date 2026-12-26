"""Tests for FR-26 checkpoint writer and FR-27 auto-learnings memory."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from delta_harness.compiler.memory import (
    CHECKPOINT_HEADINGS,
    LearningsViewDenied,
    MemoryRoiGuard,
    MemoryStore,
    bound_checkpoint_text,
    classify_learning,
    render_checkpoint_blocks,
    write_checkpoint_file,
)
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db

CONFIG_PATH = Path(__file__).resolve().parents[1] / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False)


def make_store(tmp_path: Path, config=None) -> MemoryStore:
    cfg = config if config is not None else load_config(CONFIG_PATH)
    ledger_path = tmp_path / "ledger.db"
    db.init_ledger_db(ledger_path)
    conn = db.connect(ledger_path)
    db.insert_session(conn, session_id="S-mem", pinned_prefix_hash="h")
    conn.commit()
    return MemoryStore(tmp_path / "ws", cfg, make_vault(), conn)


def test_checkpoint_blocks_have_five_bounded_sections() -> None:
    text = render_checkpoint_blocks(
        goal="Selesaikan FR-26",
        done=["satu", "dua", "tiga", "empat", "lima", "enam"],
        blockers=["RCPT-01: test gagal"],
        files=["src/app.py L1-20"],
        next_step="Jalankan pytest",
    )
    for heading in CHECKPOINT_HEADINGS:
        assert f"## {heading}" in text
    assert text.count("- ") == 5 + 1 + 1 + 1 + 0 or "enam" not in text
    assert "enam" not in text  # max 5 done points
    assert len(text.splitlines()) <= 60


def test_bound_checkpoint_text_enforces_line_and_token_caps() -> None:
    raw = "\n".join(f"line {i:03d} payload" for i in range(1, 200))
    bounded = bound_checkpoint_text(raw, max_tokens=25, max_lines=60)
    assert len(bounded.splitlines()) <= 60
    assert len(bounded.rstrip("\n")) <= 25 * 4
    assert bound_checkpoint_text("", max_tokens=25, max_lines=60) == ""


def test_write_checkpoint_file_overwrites_and_scrubs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    path = ws / "AGENTS_CHECKPOINT.md"
    path.write_text("old content that must disappear\n", encoding="utf-8")
    vault = make_vault()
    content = render_checkpoint_blocks(
        goal=f"goal with secret {GHP}",
        done=["verified"],
        blockers=[],
        files=["src/app.py L1-10"],
        next_step="continue",
    )
    written = write_checkpoint_file(
        ws, content, config=load_config(CONFIG_PATH), vault=vault
    )
    assert written == path
    stored = path.read_text(encoding="utf-8")
    assert "old content that must disappear" not in stored
    assert GHP not in stored
    assert "[SEC_01]" in stored
    assert "## Goal Aktif" in stored


def test_classify_learning_categories() -> None:
    assert classify_learning("DeprecationWarning: old api") == "deprecated_api"
    assert classify_learning("Permission denied: access denied") == "security"
    assert classify_learning("Windows PowerShell failed") == "runtime_env"
    assert classify_learning("shell:invalid_arguments: missing", tool="shell") == "tool_usage"
    assert classify_learning("AssertionError: nope") == "code_error"


def test_memory_store_promotion_gate_approval_and_hot_view(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    first = store.record_hit("AssertionError: expected 1 got 2")
    assert first["hits"] == 1
    assert first["tier_status"] == "cold"
    second = store.record_hit("AssertionError: expected 1 got 2")
    assert second["hits"] == 2
    assert second["tier_status"] == "proposed"
    assert store.pending()
    assert store.active_hot() == []
    hot_path = tmp_path / "ws" / "AGENT_LEARNINGS.md"
    assert not hot_path.exists() or "expected 1 got 2" not in hot_path.read_text(
        encoding="utf-8"
    )

    approved = store.approve(str(second["learning_id"]))
    assert approved["tier_status"] == "hot_md"
    hot_text = (tmp_path / "ws" / "AGENT_LEARNINGS.md").read_text(encoding="utf-8")
    assert "expected 1 got 2" in hot_text

    rejected = store.reject(str(second["learning_id"]))
    assert rejected["tier_status"] == "rejected"
    assert "expected 1 got 2" not in (
        tmp_path / "ws" / "AGENT_LEARNINGS.md"
    ).read_text(encoding="utf-8")


def test_memory_store_fatal_category_promoted_after_one_hit(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    row = store.record_hit("Permission denied: secret file")
    assert row["category"] == "security"
    assert row["tier_status"] == "proposed"
    assert row["hits"] == 1


def test_memory_store_hard_cap_evicts_oldest_hot_rule(tmp_path: Path) -> None:
    config = load_config(CONFIG_PATH)
    config["memory"]["learnings_max_active_rules"] = 2
    store = make_store(tmp_path, config)
    ids = []
    for index in range(3):
        row = store.record_hit(f"AssertionError: unique failure {index}")
        ids.append(str(row["learning_id"]))
        store.approve(str(row["learning_id"]))
    assert len(store.active_hot()) == 2
    statuses = {
        row["learning_id"]: row["tier_status"]
        for row in store.conn.execute("SELECT learning_id, tier_status FROM agent_learnings")
    }
    assert statuses[ids[0]] == "archived"
    assert statuses[ids[1]] == "hot_md"
    assert statuses[ids[2]] == "hot_md"


def test_memory_store_graduation_and_stale_eviction(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    row = store.record_hit("AssertionError: repeats forever")
    for _ in range(2):
        row = store.record_hit("AssertionError: repeats forever")
    assert row["hits"] == 3
    assert row["tier_status"] == "graduated_tier0"
    assert "repeats forever" not in (
        tmp_path / "ws" / "AGENT_LEARNINGS.md"
    ).read_text(encoding="utf-8") if (tmp_path / "ws" / "AGENT_LEARNINGS.md").exists() else True
    warnings = store.tier0_warnings("error: assertionerror: repeats forever happened")
    assert warnings and "repeats forever" in warnings[0]

    store.conn.execute("DELETE FROM agent_learnings")
    store.conn.commit()
    stale = store.record_hit("AssertionError: old failure")
    store.approve(str(stale["learning_id"]))
    future = datetime.now(timezone.utc) + timedelta(days=61)
    archived = store.evict_stale(now=future)
    assert str(stale["learning_id"]) in archived
    assert store.active_hot() == []


def test_learnings_view_requires_explicit_approval(tmp_path: Path) -> None:
    store = make_store(tmp_path)
    row = store.record_hit("Permission denied: view test")
    store.approve(str(row["learning_id"]))
    with pytest.raises(LearningsViewDenied):
        store.read_hot_view()
    with pytest.raises(LearningsViewDenied):
        store.read_hot_view(approve_view=lambda prompt: False)
    prompts: list[str] = []
    content = store.read_hot_view(
        approve_view=lambda prompt: prompts.append(prompt) or True
    )
    assert prompts and "AGENT_LEARNINGS.md" in prompts[0]
    assert "view test" in content.text


def test_memory_roi_guard_downgrades_top_k_above_three_percent() -> None:
    guard = MemoryRoiGuard(max_pct=3.0)
    guard.record_session_budget(10_000)
    guard.record_injection(100)
    assert guard.effective_top_k(5) == 5
    guard.record_injection(300)
    assert guard.injection_pct() > 3.0
    assert guard.effective_top_k(5) == 2
    guard.record_retry_reduction()
    assert guard.effective_top_k(5) == 5
    guard2 = MemoryRoiGuard.from_config({"memory": {"net_memory_roi_max_pct": 1.0}})
    guard2.record_session_budget(1000)
    guard2.record_injection(20)
    assert guard2.effective_top_k(4) == 2
