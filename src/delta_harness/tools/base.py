"""Shared helpers for DeltaHarness tool implementations."""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Callable, Mapping
from typing import Any

ConfirmFn = Callable[[str], bool]


class ToolError(Exception):
    """Structured, user/model safe tool error."""

    code = "tool_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        if code:
            self.code = code


class ToolDenied(ToolError):
    code = "tool_denied"


class ToolConfirmationDenied(ToolDenied):
    code = "confirmation_denied"


def default_confirm(prompt: str) -> bool:
    """Ask on stdin; only ``y``/``yes`` approve, EOF/anything else denies."""
    try:
        print(prompt, flush=True)
        answer = input("Continue? [y/N]: ")
    except (EOFError, KeyboardInterrupt, OSError):
        return False
    return answer.strip().lower() in {"y", "yes"}


def resolve_confirm(confirm_fn: ConfirmFn | None) -> ConfirmFn:
    return confirm_fn if confirm_fn is not None else default_confirm


def require_confirmation(prompt: str, confirm_fn: ConfirmFn | None) -> None:
    confirm = resolve_confirm(confirm_fn)
    try:
        approved = bool(confirm(prompt))
    except (EOFError, KeyboardInterrupt):
        approved = False
    if not approved:
        raise ToolConfirmationDenied("user denied confirmation")


def config_section(config: Mapping[str, Any] | None, name: str) -> Mapping[str, Any]:
    if not config:
        return {}
    section = config.get(name)
    return section if isinstance(section, Mapping) else {}


def tool_limits(config: Mapping[str, Any] | None) -> tuple[int, int]:
    section = config_section(config, "tool_output")
    return (
        int(section.get("max_lines_raw", 200)),
        int(section.get("max_bytes_raw", 10_000)),
    )


def safe_print(message: str) -> None:
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        pass


def ephemeral_ledger(session_id: str = "ephemeral") -> sqlite3.Connection:
    """Create an in-memory ledger for standalone tool calls without a session."""
    from delta_harness.ledger import db

    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(db.LEDGER_SCHEMA_PATH.read_text(encoding="utf-8"))
    db.insert_session(conn, session_id=session_id, pinned_prefix_hash="ephemeral")
    conn.commit()
    return conn


def bounded_tool_output(
    raw_output: str,
    *,
    config: Mapping[str, Any] | None,
    vault: Any,
    conn: sqlite3.Connection | None,
    session_id: str,
    tool_name: str,
    command_or_target: str | Any,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
    exit_code: int = 0,
) -> str:
    """Scrub output and convert oversized text into an RCPT-XX pointer."""
    if not raw_output:
        return ""
    max_lines, max_bytes = tool_limits(config)
    line_count = len(raw_output.splitlines())
    byte_count = len(raw_output.encode("utf-8"))
    if line_count <= max_lines and byte_count <= max_bytes:
        return vault.scrub(raw_output).text
    from delta_harness.tools import receipts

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
            tool_name=tool_name,
            command_or_target=command_or_target,
            raw_output=raw_output,
            exit_code=exit_code,
            epoch_number=epoch_number,
            lane=lane,
            turn_id=turn_id,
        )
    finally:
        if owned:
            receipt_conn.close()
    return receipt.pointer
