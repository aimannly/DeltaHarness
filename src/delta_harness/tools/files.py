"""Path-guarded file tools: read_file, write_file, replace_text (FR-12, FR-24)."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault, WriteBackViolation
from delta_harness.config import load_config
from delta_harness.ledger import file_ledger
from delta_harness.tools import receipts
from delta_harness.tools.base import (
    ConfirmFn,
    ToolConfirmationDenied,
    ToolDenied,
    ToolError,
    ephemeral_ledger,
    require_confirmation,
    tool_limits,
)
from delta_harness.tools.path_guard import (
    PathCheckResult,
    PathConfirmationRequired,
    PathDenied,
    PathGuard,
    canonicalize,
    open_verified,
    validate_raw_path,
)


def _resolve(
    path: str | os.PathLike[str], workspace: str | os.PathLike[str] | None
) -> Path:
    raw = os.fspath(path) if isinstance(path, os.PathLike) else path
    if isinstance(raw, str):
        invalid = validate_raw_path(raw)
        if invalid is not None:
            raise ToolDenied(
                f"access denied (invalid_path:{invalid}): {raw}",
                code="path_denied",
            )
    candidate = Path(path)
    if not candidate.is_absolute() and workspace is not None:
        candidate = Path(workspace) / candidate
    return candidate


def _guard_or_default(
    guard: PathGuard | None,
    workspace: str | os.PathLike[str] | None,
    config: Mapping[str, Any] | None,
) -> PathGuard:
    if guard is not None:
        return guard
    root = workspace if workspace is not None else Path.cwd()
    return PathGuard(root, config=config)


def _vault_or_default(vault: LocalTokenVault | None) -> LocalTokenVault:
    return vault if vault is not None else LocalTokenVault()


def _load_cfg(config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if config is not None:
        return config
    try:
        return load_config()
    except (FileNotFoundError, ValueError):
        return None


def _check_read(
    path: Path,
    guard: PathGuard,
    *,
    summary: str = "read",
    confirm_fn: ConfirmFn | None = None,
    confirmed: bool = False,
) -> bool:
    try:
        result = guard.require(path, operation="read")
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        if confirmed:
            return True
        prompt = (
            "Protected read requires manual confirmation:\n"
            f"  path: {path}\n  summary: {summary}"
        )
        require_confirmation(prompt, confirm_fn)
        return True
    return False


def _check_write(
    path: Path,
    guard: PathGuard,
    *,
    summary: str,
    confirm_fn: ConfirmFn | None,
) -> bool:
    try:
        result = guard.require(path, operation="write")
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        prompt = (
            "Protected path requires manual confirmation:\n"
            f"  path: {path}\n  summary: {summary}"
        )
        require_confirmation(prompt, confirm_fn)
        return True
    return False


def read_file(
    path: str | os.PathLike[str],
    start_line: int | None = None,
    end_line: int | None = None,
    *,
    guard: PathGuard | None = None,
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
    """Read a text file through PathGuard; large output becomes an RCPT pointer."""
    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    target = _resolve(path, workspace)
    confirmed = _check_read(
        target,
        guard,
        summary=f"read {path}",
        confirm_fn=confirm_fn,
    )
    try:
        with open_verified(
            target, "r", guard=guard, operation="read", confirmed=confirmed
        ) as handle:
            content = handle.read()
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        raise ToolConfirmationDenied(str(exc)) from exc
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"cannot decode {target} as UTF-8: {exc}", code="read_error"
        ) from exc
    except OSError as exc:
        raise ToolError(f"cannot read {target}: {exc}", code="read_error") from exc

    lines = content.splitlines()
    if start_line is not None or end_line is not None:
        start = 1 if start_line is None else int(start_line)
        end = len(lines) if end_line is None else int(end_line)
        if start < 1 or end < start:
            raise ToolError(
                f"invalid line range: start_line={start_line}, end_line={end_line}",
                code="invalid_range",
            )
        if not lines or start > len(lines) or end > len(lines):
            raise ToolError(
                f"invalid line range: start_line={start_line}, end_line={end_line} "
                f"(file has {len(lines)} lines)",
                code="invalid_range",
            )
        selected = "\n".join(lines[start - 1 : end])
    else:
        start = 1
        end = len(lines)
        selected = content

    max_lines, max_bytes = tool_limits(cfg)
    line_count = len(selected.splitlines())
    byte_count = len(selected.encode("utf-8"))
    over_limit = line_count > max_lines or byte_count > max_bytes
    origin = str(target)

    if over_limit:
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
                tool_name="read_file",
                command_or_target=str(path),
                raw_output=selected,
                exit_code=0,
                epoch_number=epoch_number,
                lane=lane,
                turn_id=turn_id,
                origin_path=origin,
            )
        finally:
            if owned:
                receipt_conn.close()
        return receipt.pointer

    if conn is not None:
        # Register the full scrubbed snapshot so future reads can return a
        # [REF:] pointer, a small unified diff, or full resend (FR-31).
        full_scrubbed = vault.scrub(content, origin_path=origin)
        result = file_ledger.register_or_check(
            conn,
            session_id,
            target,
            start,
            end,
            full_scrubbed,
            file_ledger.hash_text(content),
            lane=lane,
            epoch_number=epoch_number,
            vault=vault,
            config=cfg,
        )
        return result.output.text

    return vault.scrub(selected, origin_path=origin).text


def _ensure_parent_dirs(target: Path, guard: PathGuard) -> None:
    """Create missing parents with re-validation (no mkdir through swapped links)."""
    parent = target.parent
    missing: list[Path] = []
    current = parent
    while current != current.parent and not os.path.lexists(current):
        missing.append(current)
        current = current.parent
    if os.path.lexists(current) and (
        os.path.islink(current) or getattr(os.path, "isjunction", lambda _p: False)(current)
    ):
        raise PathDenied(
            f"refusing to create parent through link: {target}",
            PathCheckResult(
                canonical_path="",
                operation="write",
                decision="deny",
                reason="link_not_allowed",
            ),
        )
    for directory in reversed(missing):
        expected = canonicalize(directory)
        try:
            guard.require(directory, operation="write", confirmed=True)
        except PathDenied:
            raise
        created = False
        try:
            directory.mkdir()
            created = True
        except FileExistsError:
            pass
        is_link = os.path.islink(directory) or bool(
            getattr(os.path, "isjunction", lambda _p: False)(directory)
        )
        if is_link or canonicalize(directory) != expected:
            if created:
                try:
                    os.rmdir(directory)
                except OSError:
                    pass
            raise PathDenied(
                f"parent directory changed during creation: {directory}",
                PathCheckResult(
                    canonical_path="",
                    operation="write",
                    decision="deny",
                    reason="mkdir_race",
                ),
            )


def _restore_or_error(
    vault: LocalTokenVault, text: str, target: Path
) -> str:
    # Re-scrub incoming text first so a raw registered secret becomes a
    # placeholder and must satisfy origin-bound write-back rules.
    scrubbed_text = vault.scrub(text).text
    try:
        return vault.restore_for_write(scrubbed_text, target)
    except WriteBackViolation as exc:
        raise ToolError(str(exc), code="write_back_violation") from exc


def write_file(
    path: str | os.PathLike[str],
    content: str,
    *,
    guard: PathGuard | None = None,
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    confirm_fn: ConfirmFn | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    epoch_number: int = 1,
    lane: str = "executor",
) -> str:
    """Write a full file; protected paths need confirmation, secrets stay bound."""
    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    target = _resolve(path, workspace)
    summary = f"write {len(content.encode('utf-8'))} bytes"
    confirmed = _check_write(
        target, guard, summary=summary, confirm_fn=confirm_fn
    )
    restored = _restore_or_error(vault, content, target)
    try:
        _ensure_parent_dirs(target, guard)
        with open_verified(
            target, "w", guard=guard, operation="write", confirmed=confirmed
        ) as handle:
            handle.write(restored)
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        raise ToolConfirmationDenied(str(exc)) from exc
    except (OSError, UnicodeEncodeError) as exc:
        raise ToolError(f"cannot write {target}: {exc}", code="write_error") from exc
    if conn is not None:
        file_ledger.sync_after_write(
            conn,
            session_id,
            target,
            vault.scrub(restored, origin_path=target),
            file_ledger.hash_text(restored),
            lane=lane,
            epoch_number=epoch_number,
            in_active_context=True,
            vault=vault,
        )
    return vault.scrub(f"wrote {path} ({len(restored.encode('utf-8'))} bytes)").text


def replace_text(
    path: str | os.PathLike[str],
    old_text: str,
    new_text: str,
    *,
    replace_all: bool = False,
    guard: PathGuard | None = None,
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    confirm_fn: ConfirmFn | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    epoch_number: int = 1,
    lane: str = "executor",
) -> str:
    """Replace exact text inside a file with PathGuard + Write-Back Guard."""
    if not old_text:
        raise ToolError("old_text must not be empty", code="invalid_arguments")
    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    target = _resolve(path, workspace)
    summary = f"replace {len(old_text)} chars with {len(new_text)} chars"
    confirmed = _check_write(
        target, guard, summary=summary, confirm_fn=confirm_fn
    )
    _check_read(
        target,
        guard,
        summary=f"read {path}",
        confirm_fn=confirm_fn,
        confirmed=confirmed,
    )
    try:
        with open_verified(
            target, "r", guard=guard, operation="read", confirmed=confirmed
        ) as handle:
            original = handle.read()
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"cannot decode {target} as UTF-8: {exc}", code="read_error"
        ) from exc
    except OSError as exc:
        raise ToolError(f"cannot read {target}: {exc}", code="read_error") from exc

    old_real = _restore_or_error(vault, old_text, target)
    new_real = _restore_or_error(vault, new_text, target)
    count = original.count(old_real)
    if count == 0:
        raise ToolError("old_text not found in file", code="text_not_found")
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_text matches {count} locations; provide more context",
            code="ambiguous_match",
        )
    updated = original.replace(old_real, new_real) if replace_all else original.replace(
        old_real, new_real, 1
    )
    try:
        with open_verified(
            target, "w", guard=guard, operation="write", confirmed=confirmed
        ) as handle:
            handle.write(updated)
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        raise ToolConfirmationDenied(str(exc)) from exc
    except (OSError, UnicodeEncodeError) as exc:
        raise ToolError(f"cannot write {target}: {exc}", code="write_error") from exc
    if conn is not None:
        # A localized replace does not expose the whole file to the model:
        # advance the snapshot hash but invalidate the visible range so the
        # next read resends content instead of emitting a stale [REF:].
        file_ledger.sync_after_write(
            conn,
            session_id,
            target,
            vault.scrub(updated, origin_path=target),
            file_ledger.hash_text(updated),
            lane=lane,
            epoch_number=epoch_number,
            in_active_context=False,
            vault=vault,
        )
    replaced = count if replace_all else 1
    return vault.scrub(f"replaced {replaced} occurrence(s) in {path}").text
