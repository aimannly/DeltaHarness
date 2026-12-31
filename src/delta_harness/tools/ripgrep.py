"""Read-only ``ripgrep`` tool with a pure-Python fallback (PRD 3.8).

The tool searches files under the workspace, never writes to disk, enforces
``PathGuard`` deny patterns plus ``watcher_ignore`` globs, scrubs secrets via
:class:`LocalTokenVault`, and stores oversized output in an ``RCPT-XX`` receipt.
When the ``rg`` executable is unavailable (or fails to start), a line-by-line
Python regex search produces the same ``path:line:text`` output.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from delta_harness.compiler.ignore_patterns import (
    is_watched_ignored,
    watcher_ignore_patterns,
)
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.procenv import clean_env
from delta_harness.tools import receipts
from delta_harness.tools.base import (
    ConfirmFn,
    ToolDenied,
    ToolError,
    ephemeral_ledger,
    tool_limits,
)
from delta_harness.tools.files import (
    _check_read,
    _guard_or_default,
    _load_cfg,
    _resolve,
    _vault_or_default,
)
from delta_harness.tools.path_guard import (
    PathConfirmationRequired,
    PathDenied,
    PathGuard,
    open_verified,
)

__all__ = ["ripgrep"]

_RG_TIMEOUT_SEC = 60
_RG_LINE_RE = re.compile(r"^(.*?):(\d+):(.*)$")


def _relative_display(path: Path, base_root: Path) -> str:
    try:
        return path.resolve().relative_to(base_root).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _is_link_like(path: Path) -> bool:
    """Treat both symlinks and Windows directory junctions as non-traversable."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is None:
        return False
    try:
        return bool(isjunction(path))
    except OSError:
        return True


def _matches_glob(relative: str, glob_pattern: str | None) -> bool:
    if not glob_pattern:
        return True
    pattern = str(glob_pattern).replace("\\", "/")
    if is_watched_ignored(relative, [pattern]):
        return True
    lowered = relative.casefold()
    name = Path(relative).name.casefold()
    lowered_pattern = pattern.casefold()
    return fnmatch.fnmatchcase(lowered, lowered_pattern) or fnmatch.fnmatchcase(
        name, lowered_pattern
    )


def _allowed_file(
    path: Path,
    *,
    guard: PathGuard,
    base_root: Path,
    ignore_patterns: Sequence[str],
    glob_pattern: str | None,
) -> bool:
    rel = _relative_display(path, base_root)
    if is_watched_ignored(rel, ignore_patterns):
        return False
    if not _matches_glob(rel, glob_pattern):
        return False
    return guard.check(path, operation="read").allowed


def _discover_files(
    target: Path,
    *,
    guard: PathGuard,
    base_root: Path,
    ignore_patterns: Sequence[str],
    glob_pattern: str | None,
) -> tuple[list[Path], int]:
    skipped = 0
    if not target.exists():
        raise ToolError(f"search path does not exist: {target}", code="path_not_found")
    if target.is_file():
        if _is_link_like(target):
            return [], 0
        if _allowed_file(
            target,
            guard=guard,
            base_root=base_root,
            ignore_patterns=ignore_patterns,
            glob_pattern=glob_pattern,
        ):
            return [target], 0
        return [], 0
    if not target.is_dir():
        raise ToolError(
            f"search path is not a file or directory: {target}",
            code="invalid_arguments",
        )
    if _is_link_like(target):
        return [], 0
    if is_watched_ignored(
        _relative_display(target, base_root), ignore_patterns
    ):
        return [], 0

    discovered: list[Path] = []
    for current, dirs, names in os.walk(target, topdown=True, followlinks=False):
        current_path = Path(current)
        kept_dirs: list[str] = []
        for name in sorted(dirs):
            child = current_path / name
            if _is_link_like(child):
                continue
            rel = _relative_display(child, base_root)
            if is_watched_ignored(rel, ignore_patterns):
                if not guard.check(child, operation="read").allowed:
                    skipped += 1
                continue
            decision = guard.check(child, operation="read")
            if not decision.allowed:
                skipped += 1
                continue
            kept_dirs.append(name)
        dirs[:] = kept_dirs
        for name in sorted(names):
            child = current_path / name
            if _is_link_like(child) or not child.is_file():
                continue
            rel = _relative_display(child, base_root)
            if is_watched_ignored(rel, ignore_patterns):
                if not guard.check(child, operation="read").allowed:
                    skipped += 1
                continue
            if not _matches_glob(rel, glob_pattern):
                continue
            decision = guard.check(child, operation="read")
            if not decision.allowed:
                skipped += 1
                continue
            discovered.append(child)
    discovered.sort(key=lambda item: _relative_display(item, base_root).casefold())
    return discovered, skipped


def _python_search(
    files: Sequence[Path],
    *,
    regex: re.Pattern[str],
    guard: PathGuard,
    base_root: Path,
    max_results: int,
) -> list[str]:
    lines: list[str] = []
    truncated = False
    for path in files:
        try:
            with open_verified(path, "r", guard=guard, operation="read") as handle:
                content = handle.read()
        except (OSError, UnicodeDecodeError, PathDenied, PathConfirmationRequired):
            continue
        if "\x00" in content[:4096]:
            continue
        rel = _relative_display(path, base_root)
        for lineno, line in enumerate(content.splitlines(), start=1):
            if not regex.search(line):
                continue
            if len(lines) >= max_results:
                truncated = True
                break
            lines.append(f"{rel}:{lineno}:{line}")
        if truncated:
            break
    if truncated:
        lines.append(f"... truncated at {max_results} matches")
    return lines


def _normalize_rg_line(line: str, base_root: Path) -> str:
    match = _RG_LINE_RE.match(line)
    if not match:
        return line
    raw_path, lineno, text = match.groups()
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = base_root / candidate
    rel = _relative_display(candidate, base_root)
    return f"{rel}:{lineno}:{text}"


def _rg_search(
    rg_path: str,
    files: Sequence[Path],
    *,
    pattern: str,
    case_sensitive: bool,
    base_root: Path,
    guard: PathGuard,
    max_results: int,
) -> list[str] | None:
    """Run ``rg`` only on guard-approved, regular (non-reparse) files."""
    if guard is not None:
        approved: list[Path] = []
        for path in files:
            if _is_link_like(path):
                continue
            if guard.check(path, operation="read").denied:
                continue
            approved.append(path)
        files = approved
    if not files:
        return []
    args: list[str] = [
        rg_path,
        "--line-number",
        "--no-heading",
        "--color",
        "never",
        "--no-messages",
        "--with-filename",
    ]
    if not case_sensitive:
        args.append("--ignore-case")
    args.append("--")
    args.append(pattern)
    for path in files:
        try:
            args.append(path.resolve().relative_to(base_root).as_posix())
        except (OSError, ValueError):
            args.append(str(path))
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            env=clean_env(),
            cwd=str(base_root),
            timeout=_RG_TIMEOUT_SEC,
            check=False,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if completed.returncode not in (0, 1):
        stderr = (completed.stderr or "").strip()
        if completed.returncode == 2 and "regex" in stderr.lower():
            raise ToolError(
                f"invalid regex pattern: {stderr[:200]}", code="invalid_arguments"
            )
        return None
    output_lines = (completed.stdout or "").splitlines()
    normalized = [_normalize_rg_line(line, base_root) for line in output_lines if line]
    if len(normalized) > max_results:
        normalized = normalized[:max_results]
        normalized.append(f"... truncated at {max_results} matches")
    return normalized


def ripgrep(
    pattern: str,
    path: str | os.PathLike[str] = ".",
    *,
    glob: str | None = None,
    case_sensitive: bool = True,
    max_results: int = 500,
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
    """Search workspace files read-only and return bounded, scrubbed matches."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise ToolError("pattern must be a non-empty string", code="invalid_arguments")
    if "\x00" in pattern:
        raise ToolError("pattern must not contain NUL bytes", code="invalid_arguments")
    if len(pattern) > 2048:
        raise ToolError(
            "pattern is too long (max 2048 characters)", code="invalid_arguments"
        )
    try:
        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
    except re.error as exc:
        raise ToolError(f"invalid regex pattern: {exc}", code="invalid_arguments") from exc
    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
        raise ToolError(
            "max_results must be a positive integer", code="invalid_arguments"
        )

    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    base_root = (
        Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
    )
    target = _resolve(path or ".", workspace)
    _check_read(
        target,
        guard,
        summary=f"ripgrep in {path}",
        confirm_fn=confirm_fn,
    )

    ignore_patterns = watcher_ignore_patterns(dict(cfg) if cfg else {})
    files, skipped_paths = _discover_files(
        target,
        guard=guard,
        base_root=base_root,
        ignore_patterns=ignore_patterns,
        glob_pattern=glob,
    )
    if not files and skipped_paths == 0:
        return ""

    rg_path = shutil.which("rg")
    if rg_path:
        lines = _rg_search(
            rg_path,
            files,
            pattern=pattern,
            case_sensitive=case_sensitive,
            base_root=base_root,
            guard=guard,
            max_results=int(max_results),
        )
    else:
        lines = None
    if lines is None:
        lines = _python_search(
            files,
            regex=regex,
            guard=guard,
            base_root=base_root,
            max_results=int(max_results),
        )
    if skipped_paths:
        lines.append(
            f"... [path_guard] skipped {skipped_paths} denied/protected path(s)"
        )
    if not lines:
        return ""

    rendered_raw = "\n".join(lines)
    display_path = _relative_display(target, base_root)
    max_lines, max_bytes = tool_limits(cfg)
    line_count = len(rendered_raw.splitlines())
    byte_count = len(rendered_raw.encode("utf-8"))
    if line_count > max_lines or byte_count > max_bytes:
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
                tool_name="ripgrep",
                command_or_target=f"{pattern} in {display_path}",
                raw_output=rendered_raw,
                exit_code=0,
                epoch_number=epoch_number,
                lane=lane,
                turn_id=turn_id,
            )
        finally:
            if owned:
                receipt_conn.close()
        return receipt.pointer

    return vault.scrub(rendered_raw).text
