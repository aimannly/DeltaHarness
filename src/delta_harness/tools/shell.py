"""Shell tool with mandatory manual confirmation and clean environment (FR-12)."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import PLACEHOLDER_RE, LocalTokenVault
from delta_harness.config import load_config
from delta_harness.procenv import clean_env
from delta_harness.providers import configured_key_env_names
from delta_harness.tools import receipts
from delta_harness.tools.base import (
    ConfirmFn,
    ToolError,
    ephemeral_ledger,
    require_confirmation,
)

# Unicode bidirectional control characters (marks, embeddings, overrides,
# isolates, and deprecated bidi format controls).
_BIDI_CONTROL_CHARS = frozenset(
    "\u061c\u200e\u200f"
    "\u202a\u202b\u202c\u202d\u202e"
    "\u2066\u2067\u2068\u2069"
    "\u206a\u206b\u206c\u206d\u206e\u206f"
)


def _normalize_and_validate_command(command: str) -> str:
    """Normalize CRLF to LF and reject dangerous control/bidi characters."""
    normalized = str(command).replace("\r\n", "\n")
    for char in normalized:
        if char in ("\n", "\t"):
            continue
        if unicodedata.category(char) == "Cc":
            raise ToolError(
                "shell command contains forbidden control character "
                f"U+{ord(char):04X}",
                code="unsafe_command",
            )
        if char in _BIDI_CONTROL_CHARS:
            raise ToolError(
                "shell command contains forbidden bidi character "
                f"U+{ord(char):04X}",
                code="unsafe_command",
            )
    return normalized


def _load_cfg(config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if config is not None:
        return config
    try:
        return load_config()
    except (FileNotFoundError, ValueError):
        return None


def _command_argv(command: str) -> list[str]:
    if os.name == "nt":
        return [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            command,
        ]
    return ["/bin/sh", "-c", command]


def shell(
    command: str,
    timeout_sec: int = 60,
    *,
    vault: LocalTokenVault | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    confirm_fn: ConfirmFn | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """Run a shell command after confirmation; output always goes through receipts."""
    vault = vault if vault is not None else LocalTokenVault()
    cfg = _load_cfg(config)
    command = _normalize_and_validate_command(command)

    if PLACEHOLDER_RE.search(command):
        raise ToolError(
            "shell arguments must never contain vault placeholders [SEC_XX]",
            code="placeholder_forbidden",
        )
    try:
        vault.restore_for_shell(command)
    except Exception as exc:  # WriteBackViolation
        raise ToolError(str(exc), code="placeholder_forbidden") from exc

    prompt = (
        "Shell command requires manual confirmation (no OS sandbox in v0.1):\n"
        f"  {command}\n"
        f"  timeout: {int(timeout_sec)}s"
    )
    require_confirmation(prompt, confirm_fn)

    cwd = str(workspace) if workspace is not None else None
    timed_out = False
    child_env = clean_env()
    for name in configured_key_env_names(cfg):
        child_env.pop(name, None)
    if vault is not None and hasattr(vault, "scrub_env"):
        child_env = vault.scrub_env(child_env)
    try:
        completed = subprocess.run(
            _command_argv(command),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=child_env,
            timeout=max(1, int(timeout_sec)),
            cwd=cwd,
            check=False,
        )
        exit_code = int(completed.returncode)
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        stdout = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (
            exc.stderr.decode("utf-8", "replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        stderr = (stderr + f"\n[timeout after {int(timeout_sec)}s]").strip()
    except OSError as exc:
        raise ToolError(f"cannot start shell: {exc}", code="shell_error") from exc

    output = stdout
    if stderr:
        if output and not output.endswith("\n"):
            output += "\n"
        output += stderr
    if not output:
        output = f"[no output; exit code {exit_code}]"

    command_scrubbed = vault.scrub(command)
    owned = False
    receipt_conn = conn
    if receipt_conn is None:
        receipt_conn = ephemeral_ledger(session_id)
        owned = True
    try:
        receipt = receipts.create_receipt(
            receipt_conn,
            vault,
            session_id=session_id,
            tool_name="shell",
            command_or_target=command_scrubbed,
            raw_output=output,
            exit_code=exit_code,
            epoch_number=epoch_number,
            lane=lane,
            turn_id=turn_id,
        )
    finally:
        if owned:
            receipt_conn.close()
    pointer = receipt.pointer
    if timed_out and "timeout" not in pointer.lower():
        pointer += f"\nnote: timed out after {int(timeout_sec)}s"
    return pointer
