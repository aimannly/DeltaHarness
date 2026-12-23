"""Tests for the read-only ``ripgrep`` tool (PRD 3.8)."""

from __future__ import annotations

import importlib
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.tools import ToolDenied, ToolError, inspect_receipt, ripgrep
from delta_harness.tools.base import ephemeral_ledger

ripgrep_module = importlib.import_module("delta_harness.tools.ripgrep")
from delta_harness.tools.path_guard import PathGuard

CONFIG_PATH = Path(__file__).resolve().parents[1] / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


def make_vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def make_config() -> dict[str, Any]:
    return load_config(CONFIG_PATH)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text(
        "def needle_handler():\n"
        f"    token = '{GHP}'  # NEEDLE secret\n"
        "    return 1\n",
        encoding="utf-8",
    )
    (root / "src" / "other.js").write_text(
        "const value = 'NEEDLE in js';\n", encoding="utf-8"
    )
    (root / "notes.log").write_text("NEEDLE in ignored log\n", encoding="utf-8")
    (root / "cache.bak").write_text("NEEDLE in ignored backup\n", encoding="utf-8")
    (root / ".env").write_text("NEEDLE=super-secret-env\n", encoding="utf-8")
    (root / "server.pem").write_text("NEEDLE cert material\n", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "dep.js").write_text(
        "NEEDLE in node_modules\n", encoding="utf-8"
    )
    return root


@pytest.fixture
def guard(workspace: Path) -> PathGuard:
    return PathGuard(workspace, config=make_config())


@pytest.fixture
def vault() -> LocalTokenVault:
    return make_vault()


@pytest.fixture
def ledger_conn() -> sqlite3.Connection:
    conn = ephemeral_ledger("session-rg")
    try:
        yield conn
    finally:
        conn.close()


def test_ripgrep_is_read_only_scrubs_and_respects_ignore_and_deny(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    before = {
        path.relative_to(workspace).as_posix(): path.read_bytes()
        for path in workspace.rglob("*")
        if path.is_file()
    }
    result = ripgrep(
        "NEEDLE",
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
    )
    assert "src/app.py:2:" in result
    assert "src/other.js:1:" in result
    assert "notes.log" not in result
    assert "cache.bak" not in result
    assert "node_modules" not in result
    assert ".env" not in result
    assert "server.pem" not in result
    assert "NEEDLE in ignored" not in result
    assert "super-secret-env" not in result
    assert GHP not in result
    assert "[SEC_" in result
    assert "needle_handler" not in result  # default search is case-sensitive
    after = {
        path.relative_to(workspace).as_posix(): path.read_bytes()
        for path in workspace.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_ripgrep_glob_and_case_insensitive_and_filters(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    result = ripgrep(
        "needle",
        "src",
        glob="*.py",
        case_sensitive=False,
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
    )
    assert "src/app.py:1:def needle_handler" in result
    assert "src/other.js" not in result
    assert "IGNORED" not in result


def test_ripgrep_denied_path_and_ignored_explicit_path(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolDenied) as excinfo:
        ripgrep(
            "NEEDLE",
            ".env",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "path_denied"
    assert (
        ripgrep(
            "NEEDLE",
            "notes.log",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
        == ""
    )
    with pytest.raises(ToolError) as missing:
        ripgrep(
            "NEEDLE",
            "does-not-exist",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert missing.value.code == "path_not_found"


def test_ripgrep_python_fallback_without_rg(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ripgrep_module.shutil, "which", lambda _name: None)
    result = ripgrep(
        "needle",
        "src",
        case_sensitive=False,
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
    )
    assert "src/app.py:1:def needle_handler" in result
    assert "src/other.js:1:const value = 'NEEDLE in js';" in result
    assert GHP not in result
    assert "[SEC_" in result


def test_ripgrep_invalid_arguments(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolError) as bad_regex:
        ripgrep(
            "(",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert bad_regex.value.code == "invalid_arguments"
    with pytest.raises(ToolError) as empty:
        ripgrep(
            "   ",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert empty.value.code == "invalid_arguments"


def test_execute_tool_call_dispatches_ripgrep_with_vault(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    from delta_harness.cli import execute_tool_call

    conn = ephemeral_ledger("session-cli-rg")
    try:
        result = execute_tool_call(
            "ripgrep",
            {"pattern": "NEEDLE", "path": "src", "max_results": 10},
            path_guard=guard,
            vault=vault,
            conn=conn,
            session_id="session-cli-rg",
            config=make_config(),
            workspace=workspace,
            confirm_fn=None,
        )
    finally:
        conn.close()
    assert "src/app.py:2:" in result
    assert GHP not in result
    assert "[SEC_01]" in result


def test_ripgrep_large_output_becomes_scrubbed_receipt(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    ledger_conn: sqlite3.Connection,
) -> None:
    lines = [f"row {index:03d}: MATCH payload" for index in range(1, 251)]
    lines[10] = f"row 011: MATCH token={GHP}"
    (workspace / "src" / "many.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    pointer = ripgrep(
        "MATCH",
        "src/many.txt",
        guard=guard,
        vault=vault,
        conn=ledger_conn,
        session_id="session-rg",
        config=make_config(),
        workspace=workspace,
    )
    assert pointer.startswith("[RCPT-01] ripgrep: MATCH in src/many.txt")
    assert GHP not in pointer
    row = ledger_conn.execute(
        "SELECT tool_name, artifact_scrubbed, summary_pointer "
        "FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()
    assert row["tool_name"] == "ripgrep"
    assert "row 011: MATCH token=[SEC_" in row["artifact_scrubbed"]
    assert GHP not in row["artifact_scrubbed"]
    assert GHP not in row["summary_pointer"]
    inspected = inspect_receipt(
        ledger_conn,
        "RCPT-01",
        vault=vault,
        grep="row 011",
        lines=5,
        session_id="session-rg",
        config=make_config(),
    )
    assert "row 011: MATCH token=[SEC_" in inspected.text
    assert GHP not in inspected.text
