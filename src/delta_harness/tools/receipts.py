"""Action Receipts (RCPT-XX) and lazy rehydration (FR-03).

The Artifact Store keeps the full *scrubbed* tool output (before Tier 0) in
SQLite.  Models only see a compact 1-3 line ``RCPT-XX`` pointer and can call
:func:`inspect_receipt` / :func:`rehydrate_ref` for bounded, re-scrubbed detail.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from delta_harness.compiler.precompile import (
    _clean_exception_text,
    _clean_line_content,
    _traceback_regions,
    precompile,
)
from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.ledger.file_ledger import FileRefNotFound, record_rehydrate

__all__ = [
    "DEFAULT_MAX_BYTES_RAW",
    "DEFAULT_MAX_LINES_RAW",
    "Receipt",
    "ReceiptNotFound",
    "ReceiptStore",
    "create_receipt",
    "format_receipt_pointer",
    "inspect_receipt",
    "parse_line_range",
    "rehydrate_ref",
]

DEFAULT_MAX_LINES_RAW = 200
DEFAULT_MAX_BYTES_RAW = 10_000
DEFAULT_PREVIEW_LINES = 3
_RECEIPT_ID_RE = re.compile(r"^RCPT-(\d+)$")
_ERROR_HINT_RE = re.compile(
    r"(?:Error|Exception|FAILED|Failed|Failure|AssertionError|Traceback|fatal:|panic:)"
)


class ReceiptNotFound(LookupError):
    """Raised when a receipt or file reference cannot be found."""


@dataclass(frozen=True)
class Receipt:
    receipt_id: str
    pointer: str
    summary: str
    top_error: str | None
    raw_bytes: int
    compiled_bytes: int
    exit_code: int | None
    artifact_scrubbed: ScrubbedText
    compiled_scrubbed: ScrubbedText


def _limits_from_config(
    config: Mapping[str, Any] | None = None,
) -> tuple[int, int, int]:
    data: Mapping[str, Any] | None = config
    if data is None:
        try:
            data = load_config()
        except (FileNotFoundError, ValueError):
            data = {}
    tool_output = (data or {}).get("tool_output", {}) or {}
    return (
        int(tool_output.get("max_lines_raw", DEFAULT_MAX_LINES_RAW)),
        int(tool_output.get("max_bytes_raw", DEFAULT_MAX_BYTES_RAW)),
        int(tool_output.get("receipt_preview_lines", DEFAULT_PREVIEW_LINES)),
    )


def _single_line(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _extract_top_error(compiled_text: str) -> str | None:
    """Return the last exception line of the traceback (or best fallback).

    A traceback's final non-indented line after its frames is preferred even
    for custom exception class names that do not end in ``Error``.  Chained
    tracebacks therefore yield the final/root exception line.  When no
    traceback is present, the last exception-shaped line (e.g. pytest's
    ``E   AssertionError: ...``) is used, with a final fallback to the last
    broad error-hint line.
    """
    lines = compiled_text.split("\n")
    for _start, _end, exception_index in reversed(
        _traceback_regions(lines)
    ):
        if exception_index is None:
            continue
        raw = lines[exception_index]
        candidate = _clean_exception_text(raw)
        if candidate:
            return _single_line(candidate)[:200]

    exception_candidates: list[str] = []
    error_hints: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        candidate = _clean_exception_text(raw)
        if candidate is not None:
            exception_candidates.append(candidate)
        if _ERROR_HINT_RE.search(stripped):
            cleaned = _clean_line_content(raw) or stripped
            if "Traceback (most recent call last)" in cleaned:
                continue
            error_hints.append(cleaned)
    if exception_candidates:
        return _single_line(exception_candidates[-1])[:200]
    if error_hints:
        return _single_line(error_hints[-1])[:200]
    return None


def _next_receipt_id(conn: sqlite3.Connection, session_id: str) -> str:
    rows = conn.execute(
        "SELECT receipt_id FROM action_receipts WHERE session_id = ?", (session_id,)
    ).fetchall()
    highest = 0
    for row in rows:
        match = _RECEIPT_ID_RE.match(str(row[0]))
        if match:
            highest = max(highest, int(match.group(1)))
    return f"RCPT-{highest + 1:02d}"


def format_receipt_pointer(
    receipt_id: str,
    *,
    tool_name: str,
    command_or_target: str,
    exit_code: int | None,
    summary: str,
    top_error: str | None,
    raw_bytes: int,
    compiled_bytes: int,
) -> str:
    """Format the compact 1-3 line pointer shown to the model."""
    cmd = _single_line(command_or_target)[:160]
    summary_line = _single_line(summary)[:200]
    line1 = f"[{receipt_id}] {tool_name}: {cmd} | exit: {exit_code if exit_code is not None else 'n/a'}"
    detail_parts = [f"summary: {summary_line}"] if summary_line else []
    if top_error:
        detail_parts.append(f"top_err: {_single_line(top_error)[:200]}")
    line2 = " | ".join(detail_parts)
    line3 = f"raw_bytes: {raw_bytes} | compiled_bytes: {compiled_bytes}"
    lines = [line for line in (line1, line2, line3) if line]
    return "\n".join(lines[:3])


def _scrub_optional(value: str | ScrubbedText | None, vault: LocalTokenVault) -> ScrubbedText | None:
    if value is None:
        return None
    if isinstance(value, ScrubbedText):
        return value
    return vault.scrub(str(value))


def create_receipt(
    conn: sqlite3.Connection,
    vault: LocalTokenVault,
    *,
    session_id: str,
    tool_name: str,
    command_or_target: str | ScrubbedText,
    raw_output: str,
    exit_code: int | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
    receipt_id: str | None = None,
    summary: str | ScrubbedText | None = None,
    top_error: str | ScrubbedText | None = None,
    origin_path: str | None = None,
) -> Receipt:
    """Run the post-tool pipeline and persist a compact ``RCPT-XX`` receipt.

    The full scrubbed artifact (pre-Tier-0) is stored in ``action_receipts``
    and ``file_blobs`` so later inspection can retrieve scrubbed detail.
    """
    result = precompile(raw_output, vault, conn=conn, origin_path=origin_path, session_id=session_id)
    compiled_text = result.compiled.text
    artifact_text = result.artifact.text

    scrubbed_command = _scrub_optional(command_or_target, vault)
    assert scrubbed_command is not None
    if summary is None:
        preview_lines = [line for line in compiled_text.split("\n") if line.strip()][:3]
        summary_text = " / ".join(line.strip() for line in preview_lines)
    else:
        summary_text = str(summary)
    scrubbed_summary = vault.scrub(summary_text)

    if top_error is None:
        derived = _extract_top_error(compiled_text)
        scrubbed_top_error = vault.scrub(derived) if derived else None
    else:
        scrubbed_top_error = _scrub_optional(top_error, vault)

    resolved_id = receipt_id or _next_receipt_id(conn, session_id)
    pointer = format_receipt_pointer(
        resolved_id,
        tool_name=tool_name,
        command_or_target=scrubbed_command.text,
        exit_code=exit_code,
        summary=scrubbed_summary.text,
        top_error=scrubbed_top_error.text if scrubbed_top_error else None,
        raw_bytes=result.raw_bytes,
        compiled_bytes=result.compiled_bytes,
    )
    # Scrub the composed pointer once more so no field can leak by accident.
    pointer_scrubbed = vault.scrub(pointer)

    db.insert_action_receipt(
        conn,
        session_id=session_id,
        receipt_id=resolved_id,
        epoch_number=epoch_number,
        tool_name=tool_name,
        command_or_target=scrubbed_command,
        summary_pointer=pointer_scrubbed,
        raw_bytes=result.raw_bytes,
        compiled_bytes=result.compiled_bytes,
        artifact_scrubbed=result.artifact,
        exit_code=exit_code,
        top_error=scrubbed_top_error,
        lane=lane,
        turn_id=turn_id,
    )
    conn.commit()
    return Receipt(
        receipt_id=resolved_id,
        pointer=pointer_scrubbed.text,
        summary=scrubbed_summary.text,
        top_error=scrubbed_top_error.text if scrubbed_top_error else None,
        raw_bytes=result.raw_bytes,
        compiled_bytes=result.compiled_bytes,
        exit_code=exit_code,
        artifact_scrubbed=result.artifact,
        compiled_scrubbed=result.compiled,
    )


def _line_count(text: str) -> int:
    return len(text.splitlines())


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    marker = "\n... [truncated]"
    marker_bytes = len(marker.encode("utf-8"))
    budget = max(0, max_bytes - marker_bytes)
    cut = encoded[:budget].decode("utf-8", errors="ignore")
    combined = cut + marker
    if len(combined.encode("utf-8")) > max_bytes:
        combined = combined.encode("utf-8")[:max_bytes].decode("utf-8", errors="ignore")
    return combined


def _bound_text(
    lines: list[str],
    *,
    max_lines: int,
    max_bytes: int,
    vault: LocalTokenVault,
) -> ScrubbedText:
    selected = lines[: max(0, max_lines)]
    text = "\n".join(selected)
    if len(text.encode("utf-8")) > max_bytes:
        text = _truncate_utf8(text, max_bytes)
    return vault.scrub(text)


def inspect_receipt(
    conn: sqlite3.Connection,
    receipt_id: str,
    *,
    vault: LocalTokenVault | None = None,
    grep: str | None = None,
    lines: int = 30,
    session_id: str | None = None,
    max_lines: int | None = None,
    max_bytes: int | None = None,
    config: Mapping[str, Any] | None = None,
) -> ScrubbedText:
    """Return a bounded, re-scrubbed slice of a receipt's full artifact."""
    cfg_max_lines, cfg_max_bytes, _ = _limits_from_config(config)
    configured_lines = max(1, cfg_max_lines)
    configured_bytes = max(1, cfg_max_bytes)
    requested_lines = max(1, int(lines))
    if max_lines is not None:
        requested_lines = min(requested_lines, max(1, int(max_lines)))
    limit_lines = min(requested_lines, configured_lines)
    if max_bytes is not None:
        limit_bytes = min(max(1, int(max_bytes)), configured_bytes)
    else:
        limit_bytes = configured_bytes
    vault = vault or LocalTokenVault()

    if session_id is not None:
        row = conn.execute(
            "SELECT artifact_scrubbed FROM action_receipts "
            "WHERE receipt_id = ? AND session_id = ?",
            (receipt_id, session_id),
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT artifact_scrubbed FROM action_receipts WHERE receipt_id = ? "
            "ORDER BY created_at DESC LIMIT 1",
            (receipt_id,),
        ).fetchone()
    if row is None:
        raise ReceiptNotFound(f"receipt {receipt_id!r} not found")

    artifact_text = str(row[0])
    artifact_lines = artifact_text.split("\n")
    if grep:
        artifact_lines = [line for line in artifact_lines if grep in line]
    return _bound_text(
        artifact_lines,
        max_lines=limit_lines,
        max_bytes=limit_bytes,
        vault=vault,
    )


def parse_line_range(
    line_range: str | tuple[int, int] | list[int] | None,
    total_lines: int,
) -> tuple[int, int]:
    """Parse strict 1-based bounds, rejecting invalid or out-of-file ranges.

    ``None`` selects the whole non-empty file (``(1, 0)`` for an empty file).
    Explicit ranges must satisfy ``1 <= start <= end <= total_lines``.
    """
    total = int(total_lines)
    if line_range is None:
        return (1, total) if total > 0 else (1, 0)
    if isinstance(line_range, str):
        match = re.fullmatch(r"\s*[Ll]?(\d+)\s*(?:[-–:]\s*[Ll]?(\d+)\s*)?", line_range)
        if not match:
            raise ValueError(f"invalid line range: {line_range!r}")
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
    else:
        values = list(line_range)
        if len(values) != 2:
            raise ValueError("line_range must be (start, end)")
        start, end = int(values[0]), int(values[1])
    if start < 1:
        raise ValueError(f"line range start must be >= 1, got {start}")
    if end < start:
        raise ValueError(f"line range end {end} must be >= start {start}")
    if total <= 0:
        raise ValueError(
            f"line range {start}-{end} is out of bounds for an empty file"
        )
    if start > total:
        raise ValueError(
            f"line range start {start} exceeds file length {total}"
        )
    if end > total:
        raise ValueError(f"line range end {end} exceeds file length {total}")
    return start, end


def rehydrate_ref(
    conn: sqlite3.Connection,
    file_id: str,
    line_range: str | tuple[int, int] | list[int] | None = None,
    *,
    vault: LocalTokenVault | None = None,
    session_id: str,
    lane: str = "executor",
    max_lines: int | None = None,
    max_bytes: int | None = None,
    config: Mapping[str, Any] | None = None,
) -> ScrubbedText:
    """Rehydrate a bounded, re-scrubbed slice of a stored file reference.

    Strict session/lane scoping: the file_ledger row must match the given
    *session_id* and *lane*.  Ranges are validated against the file's total
    lines.  Raises ``FileRefNotFound`` (from ``ledger.file_ledger``) when no
    matching file reference exists.
    """
    cfg_max_lines, cfg_max_bytes, _ = _limits_from_config(config)
    configured_lines = max(1, cfg_max_lines)
    configured_bytes = max(1, cfg_max_bytes)
    limit_lines = (
        min(max(1, int(max_lines)), configured_lines)
        if max_lines is not None
        else configured_lines
    )
    limit_bytes = (
        min(max(1, int(max_bytes)), configured_bytes)
        if max_bytes is not None
        else configured_bytes
    )
    vault = vault or LocalTokenVault()

    # --- strict session/lane scoping (not optional) ---
    row = conn.execute(
        "SELECT fl.content_sha256, fb.content_scrubbed "
        "FROM file_ledger fl JOIN file_blobs fb "
        "ON fb.content_sha256 = fl.content_sha256 AND fb.session_id = fl.session_id "
        "WHERE fl.session_id = ? AND fl.lane = ? AND fl.file_id = ?",
        (session_id, lane, file_id),
    ).fetchone()
    if row is None:
        raise FileRefNotFound(
            f"file reference {file_id!r} not found for session {session_id!r} lane {lane!r}"
        )

    content_sha256 = str(row[0])
    content_scrubbed = str(row[1])

    # --- strict range validation against total lines ---
    total_lines = _line_count(content_scrubbed)
    start, end = parse_line_range(line_range, total_lines)

    # --- re-scrub the selected range through the vault ---
    all_lines = content_scrubbed.splitlines()
    selected = all_lines[start - 1 : end] if end >= start else []
    # Enforce the raw cap relative to the requested range as well as output.
    selected = selected[:limit_lines]
    result = _bound_text(
        selected,
        max_lines=limit_lines,
        max_bytes=limit_bytes,
        vault=vault,
    )

    # Record the rehydrate in the ledger (auto-promotes at threshold).
    record_rehydrate(
        conn,
        session_id=session_id,
        file_id=file_id,
        line_range=line_range,
        lane=lane,
        config=config,
    )

    return result


class ReceiptStore:
    """Convenience wrapper binding a ledger connection and vault."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        vault: LocalTokenVault,
        *,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.conn = conn
        self.vault = vault
        self.config = config

    def create(self, **kwargs: Any) -> Receipt:
        kwargs.setdefault("vault", self.vault)
        vault = kwargs.pop("vault")
        return create_receipt(self.conn, vault, **kwargs)

    def inspect(
        self,
        receipt_id: str,
        grep: str | None = None,
        lines: int = 30,
        **kwargs: Any,
    ) -> ScrubbedText:
        kwargs.setdefault("config", self.config)
        return inspect_receipt(
            self.conn, receipt_id, vault=self.vault, grep=grep, lines=lines, **kwargs
        )

    def rehydrate(
        self,
        file_id: str,
        line_range: str | tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> ScrubbedText:
        kwargs.setdefault("config", self.config)
        return rehydrate_ref(
            self.conn, file_id, line_range, vault=self.vault, **kwargs
        )
