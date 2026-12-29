"""Content-addressed File Ledger: ``[REF:]`` pointers and unified diffs (FR-31).

The ledger tracks, per ``(session_id, lane, file_id)``, the last raw-file
SHA-256 snapshot that the lane has seen, the scrubbed content blob, the line
ranges still visible in the active context, and rehydration counters.

Decisions returned by :func:`register_or_check`:

* ``ref``  - unchanged and still visible: emit ``[REF:f04#L1-120 | unchanged]``.
* ``diff`` - changed while active and unified diff is < 50% of full tokens.
* ``full`` - first read, flushed file, unknown range, or diff >= 50%.

All content passed in or sent out stays wrapped in :class:`ScrubbedText`.
"""

from __future__ import annotations

import difflib
import hashlib
import os
import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.ledger import db

__all__ = [
    "DEFAULT_AUTO_PROMOTE_AFTER_REHYDRATES",
    "FileLedgerResult",
    "FileRefNotFound",
    "RehydrateResult",
    "estimate_tokens",
    "hash_text",
    "invalidate_active_context",
    "forget_path",
    "record_rehydrate",
    "register_or_check",
    "register_zoom_or_check",
    "sync_after_write",
]

DEFAULT_AUTO_PROMOTE_AFTER_REHYDRATES = 2
_VALID_LANES = {"planner", "executor", "worker"}
_VALID_ZOOM_LEVELS = {"L0", "L1", "L2", "L3"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FILE_ID_RE = re.compile(r"^f(\d+)$")
_RANGE_RE = re.compile(r"^\s*[Ll]?(\d+)\s*(?:[-–:]\s*[Ll]?(\d+)\s*)?$")


class FileRefNotFound(LookupError):
    """Raised when a File Ledger reference cannot be found."""


@dataclass(frozen=True)
class FileLedgerResult:
    decision: str  # "ref" | "diff" | "full" | "sync"
    file_id: str
    content_sha256: str
    output: ScrubbedText
    changed: bool = False
    first_seen: bool = False
    external_change: bool = False
    visible_line_ranges: str = ""

    @property
    def action(self) -> str:
        """Alias for ``decision``."""
        return self.decision

    @property
    def text(self) -> str:
        return self.output.text

    def __str__(self) -> str:
        return self.output.text


@dataclass(frozen=True)
class RehydrateResult:
    file_id: str
    rehydrate_count: int
    auto_promoted: bool
    threshold: int
    visible_line_ranges: str
    line_range: tuple[int, int]


# --- Small helpers ----------------------------------------------------------


def hash_text(text: str) -> str:
    """SHA-256 of UTF-8 text content as read from disk."""
    if not isinstance(text, str):
        raise TypeError("hash_text expects str")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Deterministic ~4 chars/token estimate used for the 50% rule."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _canonical_path(path: str | os.PathLike[str]) -> str:
    raw = os.fspath(path)
    try:
        resolved = os.path.realpath(os.path.abspath(raw))
    except OSError:
        resolved = os.path.abspath(raw)
    return os.path.normcase(resolved)


def _config_data(config: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if config is not None:
        return config
    try:
        return load_config()
    except (FileNotFoundError, ValueError):
        return {}


def _auto_promote_threshold(config: Mapping[str, Any] | None) -> int:
    section = (_config_data(config).get("ledger") or {})
    if not isinstance(section, Mapping):
        return DEFAULT_AUTO_PROMOTE_AFTER_REHYDRATES
    try:
        value = int(
            section.get(
                "auto_promote_after_rehydrates",
                DEFAULT_AUTO_PROMOTE_AFTER_REHYDRATES,
            )
        )
    except (TypeError, ValueError):
        value = DEFAULT_AUTO_PROMOTE_AFTER_REHYDRATES
    return max(1, value)


def _normalise_sha256(raw_sha256: str) -> str:
    if not isinstance(raw_sha256, str):
        raise TypeError("raw_sha256 must be a str")
    digest = raw_sha256.strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError("raw_sha256 must be a 64-character lowercase hex digest")
    return digest


def _require_scrubbed(value: ScrubbedText, field_name: str = "scrubbed_content") -> None:
    if not isinstance(value, ScrubbedText):
        raise TypeError(
            f"{field_name} must be ScrubbedText, got {type(value).__name__}"
        )


def _line_count(text: str) -> int:
    return len(text.splitlines())


def _select_range(text: str, start_line: int, end_line: int) -> str:
    if end_line < start_line:
        return ""
    lines = text.splitlines()
    if start_line == 1 and end_line >= len(lines):
        return text
    return "\n".join(lines[start_line - 1 : end_line])


def _normalise_range(
    start_line: int, end_line: int, total_lines: int
) -> tuple[int, int]:
    start = int(start_line)
    end = int(end_line)
    total = int(total_lines)
    if start < 1:
        raise ValueError("start_line must be >= 1")
    if total <= 0:
        # ``read_file`` represents a whole empty file as (1, 0).
        if start == 1 and end == 0:
            return 1, 0
        raise ValueError(
            f"line range {start}-{end} is out of bounds for an empty file"
        )
    if end < start:
        raise ValueError("end_line must be >= start_line")
    if start > total:
        raise ValueError(f"start_line {start} exceeds file length {total}")
    if end > total:
        raise ValueError(f"end_line {end} exceeds file length {total}")
    return start, end


def _parse_ranges(value: str) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    if not value:
        return ranges
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        match = _RANGE_RE.fullmatch(part)
        if not match:
            continue
        start = int(match.group(1))
        end = int(match.group(2)) if match.group(2) else start
        ranges.append((start, end))
    return _merge_ranges(ranges)


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = sorted((int(s), int(e)) for s, e in ranges if int(e) >= int(s))
    merged: list[tuple[int, int]] = []
    for start, end in valid:
        if not merged or start > merged[-1][1] + 1:
            merged.append((start, end))
        else:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))
    return merged


def _format_ranges(ranges: list[tuple[int, int]]) -> str:
    return ",".join(f"L{start}-{end}" for start, end in _merge_ranges(ranges))


def _range_covered(
    ranges: list[tuple[int, int]], start_line: int, end_line: int
) -> bool:
    if end_line < start_line:
        return bool(ranges)
    return any(r_start <= start_line and end_line <= r_end for r_start, r_end in ranges)


def _ranges_covered(
    ranges: list[tuple[int, int]], requested: Sequence[tuple[int, int]]
) -> bool:
    if not requested:
        return False
    return all(
        _range_covered(ranges, int(start), int(end))
        for start, end in requested
    )


def _parse_line_range(
    line_range: str | tuple[int, int] | list[int] | None,
    total_lines: int,
) -> tuple[int, int]:
    """Parse strict 1-based bounds for rehydration ranges."""
    total = int(total_lines)
    if line_range is None:
        return (1, total) if total > 0 else (1, 0)
    if isinstance(line_range, str):
        match = _RANGE_RE.fullmatch(line_range)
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


def _scrub_vault(vault: LocalTokenVault | None) -> LocalTokenVault:
    return vault if vault is not None else LocalTokenVault()


def _scrub_output(text: str, vault: LocalTokenVault) -> ScrubbedText:
    # Inputs are already scrubbed; re-scrubbing is a cheap safety net and keeps
    # placeholder handles stable because ``[SEC_`` is a keyword stop-prefix.
    return vault.scrub(text)


def _unified_diff(
    old_text: str,
    new_text: str,
    *,
    path_label: str,
    old_sha256: str,
    new_sha256: str,
) -> str:
    lines = difflib.unified_diff(
        old_text.splitlines(),
        new_text.splitlines(),
        fromfile=f"{path_label}@{old_sha256[:12]}",
        tofile=f"{path_label}@{new_sha256[:12]}",
        lineterm="",
    )
    return "\n".join(lines)


_HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def _diff_new_side_ranges(diff_text: str) -> list[tuple[int, int]]:
    """Return merged new-side line ranges covered by unified-diff hunks."""
    ranges: list[tuple[int, int]] = []
    for line in diff_text.splitlines():
        if not line.startswith("@@"):
            continue
        match = _HUNK_HEADER_RE.match(line)
        if match is None:
            continue
        start = int(match.group(1))
        count = int(match.group(2)) if match.group(2) is not None else 1
        if count <= 0:
            continue
        ranges.append((start, start + count - 1))
    return _merge_ranges(ranges)


def _next_file_id(conn: sqlite3.Connection, session_id: str) -> str:
    rows = conn.execute(
        "SELECT file_id FROM file_registry WHERE session_id = ?", (session_id,)
    ).fetchall()
    highest = 0
    for row in rows:
        match = _FILE_ID_RE.match(str(row[0]))
        if match:
            highest = max(highest, int(match.group(1)))
    return f"f{highest + 1:02d}"


def _get_or_create_file_id(
    conn: sqlite3.Connection,
    vault: LocalTokenVault,
    *,
    session_id: str,
    path: str | os.PathLike[str],
) -> tuple[str, str]:
    canonical = _canonical_path(path)
    canonical_scrubbed = vault.scrub(canonical)
    row = conn.execute(
        "SELECT file_id FROM file_registry "
        "WHERE session_id = ? AND canonical_path = ?",
        (session_id, canonical_scrubbed.text),
    ).fetchone()
    if row is not None:
        return str(row[0]), canonical
    file_id = _next_file_id(conn, session_id)
    db.insert_file_registry(
        conn,
        session_id=session_id,
        file_id=file_id,
        canonical_path=canonical_scrubbed,
    )
    return file_id, canonical


# --- Public API -------------------------------------------------------------


def _register_or_check(
    conn: sqlite3.Connection,
    session_id: str,
    path: str | os.PathLike[str],
    start_line: int,
    end_line: int,
    scrubbed_content: ScrubbedText,
    raw_sha256: str,
    *,
    lane: str = "executor",
    epoch_number: int = 1,
    zoom_level: str = "L3",
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
) -> FileLedgerResult:
    """No-commit implementation of :func:`register_or_check`."""
    _require_scrubbed(scrubbed_content)
    digest = _normalise_sha256(raw_sha256)
    if lane not in _VALID_LANES:
        raise ValueError(f"invalid lane: {lane!r}")
    if zoom_level not in _VALID_ZOOM_LEVELS:
        raise ValueError(f"invalid zoom_level: {zoom_level!r}")

    scrub_vault = _scrub_vault(vault)
    content_text = scrubbed_content.text
    total_lines = _line_count(content_text)
    start, end = _normalise_range(start_line, end_line, total_lines)

    file_id, canonical = _get_or_create_file_id(
        conn, scrub_vault, session_id=session_id, path=path
    )

    existing = conn.execute(
        "SELECT * FROM file_ledger "
        "WHERE session_id = ? AND lane = ? AND file_id = ?",
        (session_id, lane, file_id),
    ).fetchone()

    if existing is None:
        db.insert_file_blob(
            conn,
            session_id=session_id,
            content_sha256=digest,
            content_scrubbed=scrubbed_content,
        )
        visible = _format_ranges([(start, end)]) if end >= start else ""
        db.insert_file_ledger(
            conn,
            session_id=session_id,
            file_id=file_id,
            content_sha256=digest,
            zoom_level=zoom_level,
            visible_line_ranges=visible,
            lane=lane,
            in_active_context=1,
            rehydrate_count=0,
            last_seen_epoch=epoch_number,
        )
        selected = _select_range(content_text, start, end)
        output = (
            scrubbed_content
            if selected == content_text
            else _scrub_output(selected, scrub_vault)
        )
        return FileLedgerResult(
            decision="full",
            file_id=file_id,
            content_sha256=digest,
            output=output,
            changed=False,
            first_seen=True,
            external_change=False,
            visible_line_ranges=visible,
        )

    old_digest = str(existing["content_sha256"])
    old_active = bool(existing["in_active_context"])
    old_ranges = _parse_ranges(str(existing["visible_line_ranges"]))
    ref = f"[REF:{file_id}#L{start}-{end} | unchanged]"

    if old_digest == digest:
        if old_active and _range_covered(old_ranges, start, end):
            new_epoch = max(int(existing["last_seen_epoch"]), int(epoch_number))
            conn.execute(
                "UPDATE file_ledger SET last_seen_epoch = ?, "
                "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
                "WHERE session_id = ? AND lane = ? AND file_id = ?",
                (new_epoch, session_id, lane, file_id),
            )
            return FileLedgerResult(
                decision="ref",
                file_id=file_id,
                content_sha256=digest,
                output=_scrub_output(ref, scrub_vault),
                changed=False,
                first_seen=False,
                external_change=False,
                visible_line_ranges=str(existing["visible_line_ranges"]),
            )

        # Unchanged but flushed or not visible in this lane: resend content.
        base_ranges = old_ranges if old_active else []
        new_ranges = _format_ranges(base_ranges + [(start, end)])
        new_epoch = max(int(existing["last_seen_epoch"]), int(epoch_number))
        conn.execute(
            "UPDATE file_ledger SET in_active_context = 1, "
            "visible_line_ranges = ?, zoom_level = ?, last_seen_epoch = ?, "
            "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
            "WHERE session_id = ? AND lane = ? AND file_id = ?",
            (new_ranges, zoom_level, new_epoch, session_id, lane, file_id),
        )
        selected = _select_range(content_text, start, end)
        output = (
            scrubbed_content
            if selected == content_text
            else _scrub_output(selected, scrub_vault)
        )
        return FileLedgerResult(
            decision="full",
            file_id=file_id,
            content_sha256=digest,
            output=output,
            changed=False,
            first_seen=False,
            external_change=False,
            visible_line_ranges=new_ranges,
        )

    # Hash differs: file changed since the lane's last snapshot.
    old_blob = conn.execute(
        "SELECT content_scrubbed FROM file_blobs "
        "WHERE session_id = ? AND content_sha256 = ?",
        (session_id, old_digest),
    ).fetchone()
    full_selected = _select_range(content_text, start, end)
    full_output = (
        scrubbed_content
        if full_selected == content_text
        else _scrub_output(full_selected, scrub_vault)
    )

    decision = "full"
    diff_text = ""
    if old_active and old_blob is not None:
        old_text = str(old_blob[0])
        diff_text = _unified_diff(
            old_text,
            content_text,
            path_label=str(path),
            old_sha256=old_digest,
            new_sha256=digest,
        )
        if diff_text:
            diff_tokens = estimate_tokens(diff_text)
            full_tokens = estimate_tokens(content_text)
            if full_tokens > 0 and diff_tokens * 2 < full_tokens:
                decision = "diff"

    db.insert_file_blob(
        conn,
        session_id=session_id,
        content_sha256=digest,
        content_scrubbed=scrubbed_content,
    )
    if decision == "diff":
        if start == 1 and end == total_lines:
            # Preserve legacy full-read visibility for a full-file diff request.
            new_ranges = _format_ranges(old_ranges + [(start, end)])
        else:
            new_ranges = _format_ranges(_diff_new_side_ranges(diff_text))
        output = _scrub_output(diff_text, scrub_vault)
    else:
        new_ranges = _format_ranges([(start, end)]) if end >= start else ""
        output = full_output

    new_epoch = max(int(existing["last_seen_epoch"]), int(epoch_number))
    db.upsert_file_ledger(
        conn,
        session_id=session_id,
        file_id=file_id,
        content_sha256=digest,
        zoom_level=zoom_level,
        visible_line_ranges=new_ranges,
        lane=lane,
        in_active_context=1,
        rehydrate_count=0,
        last_seen_epoch=new_epoch,
    )
    return FileLedgerResult(
        decision=decision,
        file_id=file_id,
        content_sha256=digest,
        output=output,
        changed=True,
        first_seen=False,
        external_change=True,
        visible_line_ranges=new_ranges,
    )


def register_or_check(
    conn: sqlite3.Connection,
    session_id: str,
    path: str | os.PathLike[str],
    start_line: int,
    end_line: int,
    scrubbed_content: ScrubbedText,
    raw_sha256: str,
    *,
    lane: str = "executor",
    epoch_number: int = 1,
    zoom_level: str = "L3",
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
) -> FileLedgerResult:
    """Register a file snapshot or decide ``ref`` / ``diff`` / ``full``.

    ``scrubbed_content`` must be the full file snapshot (not a slice) wrapped in
    :class:`ScrubbedText`; ``start_line``/``end_line`` describe the requested
    visible range.  ``raw_sha256`` is compared with the last recorded snapshot
    to detect edits made outside the harness.
    """
    result = _register_or_check(
        conn,
        session_id,
        path,
        start_line,
        end_line,
        scrubbed_content,
        raw_sha256,
        lane=lane,
        epoch_number=epoch_number,
        zoom_level=zoom_level,
        vault=vault,
        config=config,
    )
    conn.commit()
    return result


def _register_zoom_or_check(
    conn: sqlite3.Connection,
    session_id: str,
    path: str | os.PathLike[str],
    scrubbed_content: ScrubbedText,
    raw_sha256: str,
    *,
    zoom_level: str = "L0",
    visible_start: int | None = None,
    visible_end: int | None = None,
    visible_ranges: Sequence[tuple[int, int]] | None = None,
    rendered_output: ScrubbedText | None = None,
    lane: str = "executor",
    epoch_number: int = 1,
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
) -> FileLedgerResult:
    """Register a partial/zoomed read while keeping visible ranges accurate.

    ``scrubbed_content`` is always the full scrubbed file snapshot.  For
    L0/L1 map views no raw body lines are exposed, so callers pass no visible
    ranges; this prevents a later raw/L2 read from being incorrectly answered
    with a ``[REF:]`` pointer.  L2 passes the exact symbol line ranges (one or
    more) and its rendered body as ``rendered_output``.
    """
    _require_scrubbed(scrubbed_content)
    digest = _normalise_sha256(raw_sha256)
    if lane not in _VALID_LANES:
        raise ValueError(f"invalid lane: {lane!r}")
    normalized_zoom = str(zoom_level).upper()
    if normalized_zoom not in _VALID_ZOOM_LEVELS:
        raise ValueError(f"invalid zoom_level: {zoom_level!r}")
    if visible_ranges is not None and (
        visible_start is not None or visible_end is not None
    ):
        raise ValueError(
            "provide either visible_ranges or visible_start/visible_end, not both"
        )
    if (visible_start is None) != (visible_end is None):
        raise ValueError("visible_start and visible_end must be provided together")
    if rendered_output is not None:
        _require_scrubbed(rendered_output, "rendered_output")

    scrub_vault = _scrub_vault(vault)
    content_text = scrubbed_content.text
    total_lines = _line_count(content_text)
    requested_ranges: list[tuple[int, int]] = []
    if visible_ranges is not None:
        for range_start, range_end in visible_ranges:
            requested_ranges.append(
                _normalise_range(int(range_start), int(range_end), total_lines)
            )
        requested_ranges = _merge_ranges(requested_ranges)
    elif visible_start is not None and visible_end is not None:
        requested_ranges = [
            _normalise_range(int(visible_start), int(visible_end), total_lines)
        ]

    file_id, _canonical = _get_or_create_file_id(
        conn, scrub_vault, session_id=session_id, path=path
    )
    existing = conn.execute(
        "SELECT * FROM file_ledger "
        "WHERE session_id = ? AND lane = ? AND file_id = ?",
        (session_id, lane, file_id),
    ).fetchone()

    def output_for_range() -> ScrubbedText:
        if rendered_output is not None:
            return rendered_output
        if requested_ranges:
            if len(requested_ranges) == 1:
                selected = _select_range(
                    content_text, requested_ranges[0][0], requested_ranges[0][1]
                )
            else:
                selected = "\n".join(
                    _select_range(content_text, range_start, range_end)
                    for range_start, range_end in requested_ranges
                )
            if selected == content_text:
                return scrubbed_content
            return _scrub_output(selected, scrub_vault)
        return scrubbed_content

    def range_text(ranges: list[tuple[int, int]]) -> str:
        return _format_ranges(ranges) if ranges else ""

    if existing is None:
        db.insert_file_blob(
            conn,
            session_id=session_id,
            content_sha256=digest,
            content_scrubbed=scrubbed_content,
        )
        visible = range_text(requested_ranges)
        db.insert_file_ledger(
            conn,
            session_id=session_id,
            file_id=file_id,
            content_sha256=digest,
            zoom_level=normalized_zoom,
            visible_line_ranges=visible,
            lane=lane,
            in_active_context=1,
            rehydrate_count=0,
            last_seen_epoch=epoch_number,
        )
        return FileLedgerResult(
            decision="full",
            file_id=file_id,
            content_sha256=digest,
            output=output_for_range(),
            changed=False,
            first_seen=True,
            external_change=False,
            visible_line_ranges=visible,
        )

    old_digest = str(existing["content_sha256"])
    old_active = bool(existing["in_active_context"])
    old_ranges = _parse_ranges(str(existing["visible_line_ranges"]))
    new_epoch = max(int(existing["last_seen_epoch"]), int(epoch_number))

    if old_digest == digest:
        if (
            requested_ranges
            and old_active
            and _ranges_covered(old_ranges, requested_ranges)
        ):
            conn.execute(
                "UPDATE file_ledger SET zoom_level = ?, last_seen_epoch = ?, "
                "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
                "WHERE session_id = ? AND lane = ? AND file_id = ?",
                (normalized_zoom, new_epoch, session_id, lane, file_id),
            )
            ref = (
                f"[REF:{file_id}#{_format_ranges(requested_ranges)}"
                " | unchanged]"
            )
            return FileLedgerResult(
                decision="ref",
                file_id=file_id,
                content_sha256=digest,
                output=_scrub_output(ref, scrub_vault),
                changed=False,
                first_seen=False,
                external_change=False,
                visible_line_ranges=str(existing["visible_line_ranges"]),
            )

        base = old_ranges if old_active else []
        merged = base + requested_ranges
        new_ranges = _format_ranges(merged)
        conn.execute(
            "UPDATE file_ledger SET in_active_context = 1, visible_line_ranges = ?, "
            "zoom_level = ?, last_seen_epoch = ?, "
            "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
            "WHERE session_id = ? AND lane = ? AND file_id = ?",
            (new_ranges, normalized_zoom, new_epoch, session_id, lane, file_id),
        )
        return FileLedgerResult(
            decision="full",
            file_id=file_id,
            content_sha256=digest,
            output=output_for_range(),
            changed=False,
            first_seen=False,
            external_change=False,
            visible_line_ranges=new_ranges,
        )

    # Hash changed since the lane's last snapshot.  Map views are re-rendered;
    # raw/L2 output is refreshed from the current file snapshot.
    db.insert_file_blob(
        conn,
        session_id=session_id,
        content_sha256=digest,
        content_scrubbed=scrubbed_content,
    )
    visible = range_text(requested_ranges)
    db.upsert_file_ledger(
        conn,
        session_id=session_id,
        file_id=file_id,
        content_sha256=digest,
        zoom_level=normalized_zoom,
        visible_line_ranges=visible,
        lane=lane,
        in_active_context=1,
        rehydrate_count=0,
        last_seen_epoch=new_epoch,
    )
    return FileLedgerResult(
        decision="full",
        file_id=file_id,
        content_sha256=digest,
        output=output_for_range(),
        changed=True,
        first_seen=False,
        external_change=True,
        visible_line_ranges=visible,
    )


def register_zoom_or_check(
    conn: sqlite3.Connection,
    session_id: str,
    path: str | os.PathLike[str],
    scrubbed_content: ScrubbedText,
    raw_sha256: str,
    *,
    zoom_level: str = "L0",
    visible_start: int | None = None,
    visible_end: int | None = None,
    visible_ranges: Sequence[tuple[int, int]] | None = None,
    rendered_output: ScrubbedText | None = None,
    lane: str = "executor",
    epoch_number: int = 1,
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
) -> FileLedgerResult:
    """Register a zoomed read and commit the decision."""
    result = _register_zoom_or_check(
        conn,
        session_id,
        path,
        scrubbed_content,
        raw_sha256,
        zoom_level=zoom_level,
        visible_start=visible_start,
        visible_end=visible_end,
        visible_ranges=visible_ranges,
        rendered_output=rendered_output,
        lane=lane,
        epoch_number=epoch_number,
        vault=vault,
        config=config,
    )
    conn.commit()
    return result


def _record_rehydrate(
    conn: sqlite3.Connection,
    session_id: str,
    file_id: str,
    line_range: str | tuple[int, int] | list[int] | None = None,
    *,
    lane: str = "executor",
    config: Mapping[str, Any] | None = None,
) -> RehydrateResult:
    """No-commit implementation of :func:`record_rehydrate`."""
    if lane not in _VALID_LANES:
        raise ValueError(f"invalid lane: {lane!r}")
    row = conn.execute(
        "SELECT fl.*, fb.content_scrubbed "
        "FROM file_ledger fl JOIN file_blobs fb "
        "ON fb.content_sha256 = fl.content_sha256 AND fb.session_id = fl.session_id "
        "WHERE fl.session_id = ? AND fl.lane = ? AND fl.file_id = ?",
        (session_id, lane, file_id),
    ).fetchone()
    if row is None:
        raise FileRefNotFound(
            f"file reference {file_id!r} not found for session {session_id!r}"
        )

    total_lines = _line_count(str(row["content_scrubbed"]))
    start, end = _parse_line_range(line_range, total_lines)
    count = int(row["rehydrate_count"]) + 1
    threshold = _auto_promote_threshold(config)
    auto_promoted = count >= threshold
    old_ranges = _parse_ranges(str(row["visible_line_ranges"]))
    if end >= start:
        new_ranges = _format_ranges(old_ranges + [(start, end)])
    else:
        new_ranges = _format_ranges(old_ranges)
    existing_promote_ranges = _parse_ranges(str(row["promote_ranges"] or ""))
    if end >= start:
        new_promote_ranges = _format_ranges(
            existing_promote_ranges + [(start, end)]
        )
    else:
        new_promote_ranges = _format_ranges(existing_promote_ranges)
    promote_pending = 1 if auto_promoted else int(row["promote_pending"] or 0)
    conn.execute(
        "UPDATE file_ledger SET rehydrate_count = ?, "
        "visible_line_ranges = ?, promote_pending = ?, promote_ranges = ?, "
        "in_active_context = 1, "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        "WHERE session_id = ? AND lane = ? AND file_id = ?",
        (
            count,
            new_ranges,
            promote_pending,
            new_promote_ranges,
            session_id,
            lane,
            file_id,
        ),
    )
    return RehydrateResult(
        file_id=file_id,
        rehydrate_count=count,
        auto_promoted=auto_promoted,
        threshold=threshold,
        visible_line_ranges=new_ranges,
        line_range=(start, end),
    )


def record_rehydrate(
    conn: sqlite3.Connection,
    session_id: str,
    file_id: str,
    line_range: str | tuple[int, int] | list[int] | None = None,
    *,
    lane: str = "executor",
    config: Mapping[str, Any] | None = None,
) -> RehydrateResult:
    """Increment a file's rehydrate counter and auto-promote at threshold."""
    result = _record_rehydrate(
        conn, session_id, file_id, line_range, lane=lane, config=config
    )
    conn.commit()
    return result


def forget_path(
    conn: sqlite3.Connection,
    session_id: str,
    path: str | os.PathLike[str],
    *,
    vault: LocalTokenVault | None = None,
    commit: bool = True,
) -> int:
    """Remove a deleted path from the session registry (cascades ledger rows)."""
    canonical = _canonical_path(path)
    stored = vault.scrub(canonical).text if vault is not None else canonical
    cursor = conn.execute(
        "DELETE FROM file_registry WHERE session_id = ? AND canonical_path = ?",
        (session_id, stored),
    )
    if commit:
        conn.commit()
    return int(cursor.rowcount or 0)


def invalidate_active_context(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    lane: str = "executor",
    up_to_epoch: int | None = None,
    commit: bool = True,
) -> int:
    """Drop active ``[REF:]`` visibility after a flushed/superseded epoch.

    Returns the number of ledger rows invalidated.  ``up_to_epoch`` limits
    invalidation to snapshots last seen at or before that epoch.
    """
    if lane not in _VALID_LANES:
        raise ValueError(f"invalid lane: {lane!r}")
    count = _invalidate_active_context(
        conn, session_id, lane=lane, up_to_epoch=up_to_epoch
    )
    if commit:
        conn.commit()
    return count


def _invalidate_active_context(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    lane: str = "executor",
    up_to_epoch: int | None = None,
) -> int:
    sql = (
        "UPDATE file_ledger SET in_active_context = 0, "
        "visible_line_ranges = '', "
        "updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        "WHERE session_id = ? AND lane = ? AND in_active_context = 1"
    )
    params: list[Any] = [session_id, lane]
    if up_to_epoch is not None:
        sql += " AND last_seen_epoch <= ?"
        params.append(int(up_to_epoch))
    cursor = conn.execute(sql, params)
    return int(cursor.rowcount or 0)


def _sync_after_write(
    conn: sqlite3.Connection,
    session_id: str,
    path: str | os.PathLike[str],
    scrubbed_content: ScrubbedText,
    raw_sha256: str,
    *,
    lane: str = "executor",
    epoch_number: int = 1,
    zoom_level: str = "L3",
    in_active_context: bool = True,
    vault: LocalTokenVault | None = None,
) -> FileLedgerResult:
    """No-commit implementation of :func:`sync_after_write`.

    Synchronise the ledger snapshot after ``write_file`` / ``replace_text``.

    Callers pass the post-write file snapshot already wrapped in
    :class:`ScrubbedText`, plus the SHA-256 of the raw bytes actually written
    to disk.  The active lane's snapshot advances to this hash so the next
    read can emit ``[REF:]`` instead of a spurious external-edit diff.  Other
    lanes keep their old snapshots and will detect the change independently.

    When ``in_active_context`` is false (e.g. a localized ``replace_text`` whose
    full result the model has not seen), the snapshot is still updated but the
    range is invalidated so the next read resends content instead of a bare
    ``[REF:]``.
    """
    _require_scrubbed(scrubbed_content)
    digest = _normalise_sha256(raw_sha256)
    if lane not in _VALID_LANES:
        raise ValueError(f"invalid lane: {lane!r}")
    if zoom_level not in _VALID_ZOOM_LEVELS:
        raise ValueError(f"invalid zoom_level: {zoom_level!r}")

    scrub_vault = _scrub_vault(vault)
    file_id, _canonical = _get_or_create_file_id(
        conn, scrub_vault, session_id=session_id, path=path
    )
    total_lines = _line_count(scrubbed_content.text)
    if in_active_context and total_lines > 0:
        visible = _format_ranges([(1, total_lines)])
    else:
        visible = ""
    db.insert_file_blob(
        conn,
        session_id=session_id,
        content_sha256=digest,
        content_scrubbed=scrubbed_content,
    )
    existing = conn.execute(
        "SELECT last_seen_epoch FROM file_ledger "
        "WHERE session_id = ? AND lane = ? AND file_id = ?",
        (session_id, lane, file_id),
    ).fetchone()
    last_seen = max(
        int(existing["last_seen_epoch"]) if existing is not None else 0,
        int(epoch_number),
    )
    db.upsert_file_ledger(
        conn,
        session_id=session_id,
        file_id=file_id,
        content_sha256=digest,
        zoom_level=zoom_level,
        visible_line_ranges=visible,
        lane=lane,
        in_active_context=1 if in_active_context else 0,
        rehydrate_count=0,
        last_seen_epoch=last_seen,
    )
    return FileLedgerResult(
        decision="sync",
        file_id=file_id,
        content_sha256=digest,
        output=scrubbed_content,
        changed=False,
        first_seen=existing is None,
        external_change=False,
        visible_line_ranges=visible,
    )


def sync_after_write(
    conn: sqlite3.Connection,
    session_id: str,
    path: str | os.PathLike[str],
    scrubbed_content: ScrubbedText,
    raw_sha256: str,
    *,
    lane: str = "executor",
    epoch_number: int = 1,
    zoom_level: str = "L3",
    in_active_context: bool = True,
    vault: LocalTokenVault | None = None,
) -> FileLedgerResult:
    """Synchronise the ledger snapshot after ``write_file`` / ``replace_text``."""
    result = _sync_after_write(
        conn,
        session_id,
        path,
        scrubbed_content,
        raw_sha256,
        lane=lane,
        epoch_number=epoch_number,
        zoom_level=zoom_level,
        in_active_context=in_active_context,
        vault=vault,
    )
    conn.commit()
    return result
