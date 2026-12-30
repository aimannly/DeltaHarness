"""Tests for the v0.1 tools: file tools, shell tool, and tool schemas (FR-12, FR-24)."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.tools import (
    LOCKED_TOOL_NAMES,
    ToolConfirmationDenied,
    ToolDenied,
    ToolError,
    inspect_receipt,
    patch_symbol,
    read_file,
    read_zoom,
    rehydrate_ref_schema,
    replace_text,
    shell,
    tool_schemas,
    write_file,
)
from delta_harness.tools.base import ephemeral_ledger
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
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "workspace"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print('hello')\n", encoding="utf-8")
    (root / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
    (root / "harness.config.json").write_text("{}", encoding="utf-8")
    return root


@pytest.fixture
def guard(workspace: Path) -> PathGuard:
    return PathGuard(workspace, config=make_config())


@pytest.fixture
def vault() -> LocalTokenVault:
    return make_vault()


@pytest.fixture
def ledger_conn() -> sqlite3.Connection:
    conn = ephemeral_ledger("session-1")
    try:
        yield conn
    finally:
        conn.close()


def always_yes(_prompt: str) -> bool:
    return True


def always_no(_prompt: str) -> bool:
    return False


def _echo(text: str) -> str:
    """Return a portable command that prints *text* to stdout."""
    if os.name == "nt":
        escaped = text.replace("'", "''")
        return f"Write-Output '{escaped}'"
    escaped = text.replace("'", "'\"'\"'")
    return f"printf '%s\\n' '{escaped}'"


def _touch(name: str) -> str:
    """Return a portable command that creates *name* in the working directory."""
    if os.name == "nt":
        return f"New-Item -ItemType File -Path {name} -Force | Out-Null"
    return f"touch {name}"


# --- read_file ---------------------------------------------------------------


def test_read_file_normal_scrubs_output(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    target = workspace / "src" / "app.py"
    target.write_text(f"token = '{GHP}'\nprint('ok')\n", encoding="utf-8")
    result = read_file(
        target, guard=guard, vault=vault, config=make_config(), workspace=workspace
    )
    assert "[SEC_01]" in result
    assert GHP not in result
    assert "print('ok')" in result


def test_read_file_line_range(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    target = workspace / "lines.txt"
    target.write_text("\n".join(f"line-{i}" for i in range(1, 11)) + "\n", encoding="utf-8")
    result = read_file(
        "lines.txt",
        3,
        5,
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
    )
    assert result.splitlines() == ["line-3", "line-4", "line-5"]


def test_read_file_invalid_range_raises(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolError) as excinfo:
        read_file(
            "src/app.py",
            5,
            2,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "invalid_range"
    with pytest.raises(ToolError) as beyond:
        read_file(
            "src/app.py",
            50,
            None,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert beyond.value.code == "invalid_range"
    with pytest.raises(ToolError) as beyond_end:
        read_file(
            "src/app.py",
            1,
            999,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert beyond_end.value.code == "invalid_range"


def test_read_file_explicit_range_on_empty_file_raises(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    (workspace / "empty.txt").write_text("", encoding="utf-8")
    with pytest.raises(ToolError) as excinfo:
        read_file(
            "empty.txt",
            None,
            3,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "invalid_range"
    # Reading the empty file without a range remains valid.
    assert (
        read_file(
            "empty.txt",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
        == ""
    )


@pytest.mark.parametrize(
    "relative",
    [
        ".env",
        ".env.local",
        "src/.env.production",
        "server.pem",
        "certs/key.key",
        ".ssh/id_rsa",
        ".aws/credentials",
        "backup.pfx",
        "infra/prod.tfstate",
    ],
)
def test_read_file_denies_deny_paths(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    relative: str,
) -> None:
    target = workspace / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("secret-data\n", encoding="utf-8")
    with pytest.raises(ToolDenied) as excinfo:
        read_file(
            relative,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "path_denied"


@pytest.mark.parametrize(
    "raw",
    [
        "src/app.py:secret",
        "src/app.py::$DATA",
        "\\\\?\\D:\\project\\DeltaHarness\\.env",
        "src/app.py.",
        "PROGRA~1/app.py",
    ],
)
def test_read_file_denies_windows_bypass_syntax(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    raw: str,
) -> None:
    with pytest.raises(ToolDenied) as excinfo:
        read_file(
            raw,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "path_denied"


@pytest.mark.skipif(os.name != "nt", reason="Windows-only device path")
@pytest.mark.parametrize("raw", ["\\\\.\\NUL"])
def test_read_file_denies_windows_device_path(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    raw: str,
) -> None:
    """``\\\\.\\NUL`` is rejected on Windows; not applicable to non-Windows."""
    with pytest.raises(ToolDenied) as excinfo:
        read_file(
            raw,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "path_denied"


def test_read_file_large_output_becomes_receipt_pointer(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    ledger_conn: sqlite3.Connection,
) -> None:
    big = workspace / "big.log"
    big.write_text(
        "\n".join(f"row {i}: some log line with enough bytes" for i in range(400)),
        encoding="utf-8",
    )
    result = read_file(
        "big.log",
        guard=guard,
        vault=vault,
        conn=ledger_conn,
        session_id="session-1",
        config=make_config(),
        workspace=workspace,
    )
    assert result.startswith("[RCPT-01]")
    assert "read_file" in result
    row = ledger_conn.execute(
        "SELECT artifact_scrubbed, raw_bytes FROM action_receipts WHERE receipt_id = ?",
        ("RCPT-01",),
    ).fetchone()
    assert row is not None
    assert len(row["artifact_scrubbed"]) > 10_000

    inspected = inspect_receipt(
        ledger_conn,
        "RCPT-01",
        vault=vault,
        session_id="session-1",
        lines=5,
        config=make_config(),
    )
    assert "row 0" in inspected.text


def test_read_file_large_output_works_without_explicit_conn(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    big = workspace / "big.txt"
    big.write_text("\n".join(f"line {i}" for i in range(500)), encoding="utf-8")
    result = read_file(
        "big.txt", guard=guard, vault=vault, config=make_config(), workspace=workspace
    )
    assert result.startswith("[RCPT-01]")


def test_read_file_scrubs_before_storing_receipt(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    ledger_conn: sqlite3.Connection,
) -> None:
    big = workspace / "big_secret.log"
    big.write_text(
        "\n".join(f"line {i} key={GHP} padding" for i in range(400)),
        encoding="utf-8",
    )
    result = read_file(
        "big_secret.log",
        guard=guard,
        vault=vault,
        conn=ledger_conn,
        session_id="session-1",
        config=make_config(),
        workspace=workspace,
    )
    assert result.startswith("[RCPT-01]")
    row = ledger_conn.execute(
        "SELECT artifact_scrubbed FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()
    assert GHP not in row["artifact_scrubbed"]
    assert "[SEC_01]" in row["artifact_scrubbed"]


# --- write_file --------------------------------------------------------------


def test_write_file_creates_file(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    result = write_file(
        "src/new.py",
        "value = 1\n",
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
    )
    assert "wrote" in result
    assert (workspace / "src" / "new.py").read_text(encoding="utf-8") == "value = 1\n"


def test_write_file_blocks_harness_config(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    before = (workspace / "harness.config.json").read_text(encoding="utf-8")
    with pytest.raises(ToolDenied) as excinfo:
        write_file(
            "harness.config.json",
            "hacked",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_yes,
        )
    assert excinfo.value.code == "path_denied"
    assert (workspace / "harness.config.json").read_text(encoding="utf-8") == before


def test_write_file_blocks_delta_harness_state_dir(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolDenied):
        write_file(
            ".delta_harness/ledger.db",
            "x",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_yes,
        )
    with pytest.raises(ToolDenied):
        write_file(
            "nested/.delta_harness/state.json",
            "x",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_yes,
        )
    assert not (workspace / ".delta_harness").exists()


def test_write_file_protected_path_requires_confirmation(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    write_file(
        "AGENTS.md",
        "# updated\n",
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
        confirm_fn=confirm,
    )
    assert prompts and "AGENTS.md" in prompts[0]
    assert "write" in prompts[0]
    assert (workspace / "AGENTS.md").read_text(encoding="utf-8") == "# updated\n"


def test_write_file_protected_path_denied_without_confirmation(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolConfirmationDenied):
        write_file(
            "AGENTS.md",
            "nope\n",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_no,
        )
    assert (workspace / "AGENTS.md").read_text(encoding="utf-8") == "# rules\n"


@pytest.mark.parametrize(
    "relative",
    ["pyproject.toml", "package.json", "SECURITY.md", ".github/workflows/ci.yml"],
)
def test_write_file_other_protected_paths_require_confirmation(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    relative: str,
) -> None:
    with pytest.raises(ToolConfirmationDenied):
        write_file(
            relative,
            "x",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_no,
        )


def test_write_file_restores_secret_only_to_origin_file(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    origin = workspace / "src" / "app.py"
    scrubbed = vault.scrub(f"token = '{GHP}'\n", origin_path=origin)
    assert "[SEC_01]" in scrubbed.text

    write_file(
        origin,
        scrubbed.text,
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
    )
    assert GHP in origin.read_text(encoding="utf-8")

    other = workspace / "src" / "other.py"
    with pytest.raises(ToolError) as excinfo:
        write_file(
            other,
            scrubbed.text,
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "write_back_violation"
    assert not other.exists()


def test_write_file_rejects_unknown_placeholder(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolError) as excinfo:
        write_file(
            "src/unknown.py",
            "value = '[SEC_99]'\n",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "write_back_violation"


# --- replace_text ------------------------------------------------------------


def test_replace_text_replaces_exact_match(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    target = workspace / "src" / "app.py"
    target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    result = replace_text(
        "src/app.py",
        "beta",
        "BETA",
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
    )
    assert "replaced 1" in result
    assert target.read_text(encoding="utf-8") == "alpha\nBETA\ngamma\n"


def test_replace_text_requires_unique_match(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    target = workspace / "src" / "dup.py"
    target.write_text("x = 1\nx = 1\n", encoding="utf-8")
    with pytest.raises(ToolError) as excinfo:
        replace_text(
            "src/dup.py",
            "x = 1",
            "x = 2",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "ambiguous_match"


def test_replace_text_missing_old_text(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolError) as excinfo:
        replace_text(
            "src/app.py",
            "not-there",
            "x",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "text_not_found"


def test_replace_text_blocks_config_and_state(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolDenied):
        replace_text(
            "harness.config.json",
            "{}",
            "x",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_yes,
        )
    with pytest.raises(ToolDenied):
        replace_text(
            ".delta_harness/ledger.db",
            "a",
            "b",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_yes,
        )


def test_replace_text_protected_path_confirmation(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    with pytest.raises(ToolConfirmationDenied):
        replace_text(
            "AGENTS.md",
            "# rules",
            "# changed",
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
            confirm_fn=always_no,
        )
    assert (workspace / "AGENTS.md").read_text(encoding="utf-8") == "# rules\n"
    replace_text(
        "AGENTS.md",
        "# rules",
        "# changed",
        guard=guard,
        vault=vault,
        config=make_config(),
        workspace=workspace,
        confirm_fn=always_yes,
    )
    assert (workspace / "AGENTS.md").read_text(encoding="utf-8") == "# changed\n"


def test_replace_text_restores_placeholder_only_for_origin(
    workspace: Path, guard: PathGuard, vault: LocalTokenVault
) -> None:
    origin = workspace / "src" / "secret.py"
    origin.write_text(f"key = '{GHP}'\n", encoding="utf-8")
    scrubbed = vault.scrub(origin.read_text(encoding="utf-8"), origin_path=origin)
    assert "[SEC_01]" in scrubbed.text

    other = workspace / "src" / "other.py"
    other.write_text("key = 'placeholder'\n", encoding="utf-8")
    with pytest.raises(ToolError) as excinfo:
        replace_text(
            "src/other.py",
            "key = 'placeholder'",
            scrubbed.text.strip(),
            guard=guard,
            vault=vault,
            config=make_config(),
            workspace=workspace,
        )
    assert excinfo.value.code == "write_back_violation"
    assert GHP not in other.read_text(encoding="utf-8")


# --- shell -------------------------------------------------------------------


def test_shell_denied_when_confirmation_refused(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    command = _echo("should-not-run")
    with pytest.raises(ToolConfirmationDenied):
        shell(
            command,
            vault=vault,
            conn=ledger_conn,
            config=make_config(),
            workspace=workspace,
            confirm_fn=confirm,
        )
    assert prompts and command in prompts[0]
    count = ledger_conn.execute("SELECT COUNT(*) FROM action_receipts").fetchone()[0]
    assert count == 0


def test_shell_default_confirm_eof_denies(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_input(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", fake_input)
    with pytest.raises(ToolConfirmationDenied):
        shell(
            _echo("nope"),
            vault=make_vault(),
            config=make_config(),
            confirm_fn=None,
        )


def test_shell_rejects_vault_placeholders(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    called: list[str] = []

    def confirm(prompt: str) -> bool:
        called.append(prompt)
        return True

    placeholder_command = vault.scrub(_echo(GHP)).text
    assert "[SEC_" in placeholder_command
    with pytest.raises(ToolError) as excinfo:
        shell(
            placeholder_command,
            vault=vault,
            conn=ledger_conn,
            config=make_config(),
            workspace=workspace,
            confirm_fn=confirm,
        )
    assert excinfo.value.code == "placeholder_forbidden"
    assert called == []


def test_shell_placeholder_literal_rejected(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    called: list[str] = []

    def confirm(prompt: str) -> bool:
        called.append(prompt)
        return True

    with pytest.raises(ToolError) as excinfo:
        shell(
            "echo [SEC_01]",
            vault=vault,
            conn=ledger_conn,
            config=make_config(),
            workspace=workspace,
            confirm_fn=confirm,
        )
    assert excinfo.value.code == "placeholder_forbidden"
    assert called == []


def test_shell_single_digit_placeholder_literal_rejected(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    called: list[str] = []

    def confirm(prompt: str) -> bool:
        called.append(prompt)
        return True

    with pytest.raises(ToolError) as excinfo:
        shell(
            "echo [SEC_1]",
            vault=vault,
            conn=ledger_conn,
            config=make_config(),
            workspace=workspace,
            confirm_fn=confirm,
        )
    assert excinfo.value.code == "placeholder_forbidden"
    assert called == []


@pytest.mark.parametrize(
    "bad_char",
    [
        "\r",
        "\x00",
        "\x07",
        "\x1b",
        "\x7f",
        "\u202e",
        "\u2066",
        "\u200f",
        "\u061c",
    ],
)
def test_shell_rejects_control_and_bidi_characters_before_confirmation(
    workspace: Path,
    vault: LocalTokenVault,
    ledger_conn: sqlite3.Connection,
    bad_char: str,
) -> None:
    called: list[str] = []
    marker = workspace / "blocked_unsafe.txt"

    def confirm(prompt: str) -> bool:
        called.append(prompt)
        return True

    with pytest.raises(ToolError) as excinfo:
        shell(
            f"{_touch(marker.name)}{bad_char}",
            vault=vault,
            conn=ledger_conn,
            config=make_config(),
            workspace=workspace,
            confirm_fn=confirm,
        )
    assert excinfo.value.code == "unsafe_command"
    assert called == []
    assert not marker.exists()


def test_shell_normalizes_crlf_and_allows_newline_and_tab(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    called: list[str] = []

    def confirm(prompt: str) -> bool:
        called.append(prompt)
        return True

    command = f"{_echo('baris1')}\r\n{_echo('baris2')}\t{_echo('baris3')}"
    pointer = shell(
        command,
        vault=vault,
        conn=ledger_conn,
        config=make_config(),
        workspace=workspace,
        confirm_fn=confirm,
    )
    assert pointer.startswith("[RCPT-01]")
    assert called
    assert "\r" not in called[0]
    normalized = f"{_echo('baris1')}\n{_echo('baris2')}\t{_echo('baris3')}"
    assert normalized in called[0]
    row = ledger_conn.execute(
        "SELECT artifact_scrubbed FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()
    artifact = row["artifact_scrubbed"]
    assert "baris1" in artifact
    assert "baris2" in artifact
    assert "baris3" in artifact


def test_shell_runs_with_clean_env_and_utf8(
    workspace: Path,
    vault: LocalTokenVault,
    ledger_conn: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NINE_ROUTER_API_KEY", "sk-should-not-leak-1234567890")
    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    if os.name == "nt":
        command = 'Write-Output "$env:PYTHONUTF8|$env:NINE_ROUTER_API_KEY"'
    else:
        command = 'printf "%s|%s\\n" "$PYTHONUTF8" "$NINE_ROUTER_API_KEY"'
    pointer = shell(
        command,
        vault=vault,
        conn=ledger_conn,
        session_id="session-1",
        config=make_config(),
        workspace=workspace,
        confirm_fn=confirm,
    )
    assert prompts and "PYTHONUTF8" in prompts[0]
    assert pointer.startswith("[RCPT-01]")
    row = ledger_conn.execute(
        "SELECT artifact_scrubbed, exit_code FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()
    assert row["exit_code"] == 0
    assert "sk-should-not-leak" not in row["artifact_scrubbed"]
    assert "1|" in row["artifact_scrubbed"]


def test_shell_output_goes_through_receipt_even_when_small(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    pointer = shell(
        _echo("hello-receipt"),
        vault=vault,
        conn=ledger_conn,
        session_id="session-1",
        config=make_config(),
        workspace=workspace,
        confirm_fn=always_yes,
    )
    assert pointer.startswith("[RCPT-01]")
    artifact = ledger_conn.execute(
        "SELECT artifact_scrubbed FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()["artifact_scrubbed"]
    assert "hello-receipt" in artifact


def test_shell_failing_command_records_exit_code(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    pointer = shell(
        f"{_echo('boom')}; exit 7",
        vault=vault,
        conn=ledger_conn,
        session_id="session-1",
        config=make_config(),
        workspace=workspace,
        confirm_fn=always_yes,
    )
    assert pointer.startswith("[RCPT-01]")
    assert "exit: 7" in pointer
    row = ledger_conn.execute(
        "SELECT exit_code FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()
    assert row["exit_code"] == 7


def test_shell_scrubs_secret_in_output(
    workspace: Path, vault: LocalTokenVault, ledger_conn: sqlite3.Connection
) -> None:
    pointer = shell(
        _echo(GHP),
        vault=vault,
        conn=ledger_conn,
        session_id="session-1",
        config=make_config(),
        workspace=workspace,
        confirm_fn=always_yes,
    )
    assert pointer.startswith("[RCPT-01]")
    assert GHP not in pointer
    row = ledger_conn.execute(
        "SELECT artifact_scrubbed, summary_pointer FROM action_receipts WHERE receipt_id = 'RCPT-01'"
    ).fetchone()
    assert GHP not in row["artifact_scrubbed"]
    assert GHP not in row["summary_pointer"]
    assert "[SEC_01]" in row["artifact_scrubbed"]


def test_shell_command_argv_uses_platform_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    from types import SimpleNamespace

    shell_module = importlib.import_module("delta_harness.tools.shell")

    monkeypatch.setattr(shell_module, "os", SimpleNamespace(name="posix"))
    assert shell_module._command_argv("echo hi") == ["/bin/sh", "-c", "echo hi"]

    monkeypatch.setattr(shell_module, "os", SimpleNamespace(name="nt"))
    argv = shell_module._command_argv("Write-Output hi")
    assert argv[0] == "powershell.exe"
    assert argv[-2:] == ["-Command", "Write-Output hi"]


# --- schemas -----------------------------------------------------------------


def test_tool_schemas_cover_locked_toolset() -> None:
    schemas = tool_schemas()
    names = tuple(schema["function"]["name"] for schema in schemas)
    assert names == LOCKED_TOOL_NAMES
    assert names == (
        "read_file",
        "write_file",
        "replace_text",
        "shell",
        "inspect_receipt",
        "rehydrate_ref",
        "read_zoom",
        "patch_symbol",
        "ripgrep",
        "websearch",
        "webfetch",
        "glob",
        "list_dir",
        "delete_file",
    )
    for schema in schemas:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["description"]
        assert fn["parameters"]["type"] == "object"
        assert len(fn["parameters"]["required"]) <= 3
        assert fn["parameters"]["additionalProperties"] is False


def test_inspect_receipt_schema_is_compact() -> None:
    schema = next(
        s for s in tool_schemas() if s["function"]["name"] == "inspect_receipt"
    )["function"]
    assert schema["parameters"]["required"] == ["receipt_id"]
    assert set(schema["parameters"]["properties"]) == {"receipt_id", "grep", "lines"}
    json.dumps(schema)  # must be JSON-serialisable


def test_rehydrate_ref_schema_is_harness_bound() -> None:
    schema = rehydrate_ref_schema()
    assert schema["name"] == "rehydrate_ref"
    params = schema["parameters"]
    assert params["required"] == ["file_id", "line_range"]
    assert set(params["properties"]) == {"file_id", "line_range"}
    assert "session_id" not in params["properties"]
    assert "lane" not in params["properties"]
    assert params["additionalProperties"] is False
    json.dumps(schema)


# --- Workspace-root containment for every path-taking file tool ------------


def _run_path_tool(
    tool_name: str,
    path: str | os.PathLike[str],
    *,
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
) -> str:
    config = make_config()
    if tool_name == "read_file":
        return read_file(
            path, guard=guard, vault=vault, config=config, workspace=workspace
        )
    if tool_name == "write_file":
        return write_file(
            path,
            "OVERWRITTEN_BY_OUTSIDE_TEST\n",
            guard=guard,
            vault=vault,
            config=config,
            workspace=workspace,
            confirm_fn=always_yes,
        )
    if tool_name == "replace_text":
        return replace_text(
            path,
            "outside-only",
            "HACKED",
            guard=guard,
            vault=vault,
            config=config,
            workspace=workspace,
            confirm_fn=always_yes,
        )
    if tool_name == "read_zoom":
        return read_zoom(
            path,
            "L3",
            guard=guard,
            vault=vault,
            config=config,
            workspace=workspace,
        )
    if tool_name == "patch_symbol":
        return patch_symbol(
            path,
            "keep",
            'def keep():\n    return "hijacked"\n',
            guard=guard,
            vault=vault,
            config=config,
            workspace=workspace,
            confirm_fn=always_yes,
        )
    raise AssertionError(f"unknown test tool: {tool_name}")


PATH_TOOLS = (
    "read_file",
    "write_file",
    "replace_text",
    "read_zoom",
    "patch_symbol",
)


def _make_dir_link(target: Path, link: Path) -> bool:
    try:
        os.symlink(target, link, target_is_directory=True)
        return True
    except (OSError, NotImplementedError):
        if os.name == "nt":
            completed = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link), str(target)],
                capture_output=True,
                text=True,
                check=False,
            )
            return completed.returncode == 0
        return False


def _remove_link(link: Path) -> None:
    try:
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            os.rmdir(link)
    except OSError:
        pass


def _prepare_outside_file(tmp_path: Path) -> tuple[Path, str]:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    victim = outside_dir / "victim.py"
    original = (
        'OUTSIDE_SENTINEL = "outside-only"\n\n\n'
        "def keep():\n"
        '    return "outside-original"\n'
    )
    victim.write_text(original, encoding="utf-8")
    return victim, original


def test_all_path_tools_deny_traversal_and_absolute_outside_paths(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    tmp_path: Path,
) -> None:
    victim, original = _prepare_outside_file(tmp_path)
    outside_dir = victim.parent
    variants: list[tuple[str, str | os.PathLike[str]]] = [
        ("traversal", os.path.join("..", "outside", "victim.py")),
        ("absolute", str(victim)),
    ]
    for tool_name in PATH_TOOLS:
        for label, path in variants:
            with pytest.raises(ToolDenied) as excinfo:
                _run_path_tool(
                    tool_name,
                    path,
                    workspace=workspace,
                    guard=guard,
                    vault=vault,
                )
            assert excinfo.value.code == "path_denied", (tool_name, label)
            assert victim.read_text(encoding="utf-8") == original, (tool_name, label)
            assert sorted(p.name for p in outside_dir.iterdir()) == ["victim.py"], (
                tool_name,
                label,
            )


def test_all_path_tools_deny_symlink_and_junction_outside_targets(
    workspace: Path,
    guard: PathGuard,
    vault: LocalTokenVault,
    tmp_path: Path,
) -> None:
    victim, original = _prepare_outside_file(tmp_path)
    outside_dir = victim.parent
    variants: list[tuple[str, os.PathLike[str]]] = []
    cleanup: list[Path] = []

    file_link = workspace / "symlinked_victim.py"
    try:
        os.symlink(victim, file_link)
    except (OSError, NotImplementedError):
        pass
    else:
        variants.append(("symlink", file_link))
        cleanup.append(file_link)

    dir_link = workspace / "linked_outside"
    if _make_dir_link(outside_dir, dir_link):
        variants.append(("junction_or_dir_symlink", dir_link / "victim.py"))
        cleanup.append(dir_link)

    if not variants:
        pytest.skip("cannot create symlink or junction on this system")
    if os.name == "nt" and not any(label == "junction_or_dir_symlink" for label, _ in variants):
        pytest.skip("cannot create Windows directory junction on this system")

    try:
        for tool_name in PATH_TOOLS:
            for label, path in variants:
                with pytest.raises(ToolDenied) as excinfo:
                    _run_path_tool(
                        tool_name,
                        path,
                        workspace=workspace,
                        guard=guard,
                        vault=vault,
                    )
                assert excinfo.value.code == "path_denied", (tool_name, label)
                assert victim.read_text(encoding="utf-8") == original, (
                    tool_name,
                    label,
                )
                assert sorted(p.name for p in outside_dir.iterdir()) == ["victim.py"], (
                    tool_name,
                    label,
                )
    finally:
        for link in cleanup:
            _remove_link(link)
