"""Workspace navigation and deletion tools: glob, list_dir, delete_file."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from delta_harness.compiler.ignore_patterns import (
    is_watched_ignored,
    watcher_ignore_patterns,
)
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.ledger import file_ledger
from delta_harness.tools.base import (
    ConfirmFn,
    ToolDenied,
    ToolError,
    bounded_tool_output,
    require_confirmation,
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
    canonicalize,
)

__all__ = ["delete_path", "glob_files", "list_dir"]


def _base_root(workspace: str | os.PathLike[str] | None) -> Path:
    return Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()


def _relative_display(path: Path, base_root: Path) -> str:
    try:
        return path.resolve().relative_to(base_root).as_posix()
    except (OSError, ValueError):
        return path.as_posix()


def _is_link_like(path: Path) -> bool:
    """Treat symlinks and Windows junctions as non-traversable."""
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is None:
        return False
    try:
        return bool(isjunction(path))
    except OSError:
        return True


def _ignore_patterns(cfg: Mapping[str, Any] | None) -> tuple[str, ...]:
    return watcher_ignore_patterns(dict(cfg) if cfg else {})


def _validate_max_results(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ToolError(
            "max_results must be a positive integer", code="invalid_arguments"
        )
    return min(int(value), 5000)


def glob_files(
    pattern: str,
    path: str | os.PathLike[str] = ".",
    *,
    max_results: int = 500,
    guard: PathGuard | None = None,
    vault: LocalTokenVault | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """Return sorted workspace-relative files matching a glob pattern."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise ToolError(
            "pattern must be a non-empty string", code="invalid_arguments"
        )
    limit = _validate_max_results(max_results)
    pattern_text = pattern.strip().replace("\\", "/")
    while pattern_text.startswith("./"):
        pattern_text = pattern_text[2:]
    if (
        pattern_text.startswith("/")
        or (len(pattern_text) >= 2 and pattern_text[1] == ":")
        or any(part == ".." for part in pattern_text.split("/"))
    ):
        raise ToolError(
            "glob pattern must be workspace-relative", code="invalid_arguments"
        )
    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    base_root = _base_root(workspace)
    target = _resolve(path or ".", workspace)
    _check_read(target, guard)
    if not target.exists():
        raise ToolError(
            f"glob path does not exist: {path}", code="path_not_found"
        )
    if _is_link_like(target):
        raise ToolDenied(
            f"refusing to traverse symlink or junction: {path}",
            code="path_denied",
        )
    if not target.is_file() and not target.is_dir():
        raise ToolError(
            f"glob path is not a file or directory: {path}",
            code="invalid_arguments",
        )

    ignore_patterns = _ignore_patterns(cfg)
    matches: list[str] = []
    truncated = False

    def consider(child: Path) -> None:
        nonlocal truncated
        if _is_link_like(child) or not child.is_file():
            return
        rel = _relative_display(child, base_root)
        if is_watched_ignored(rel, ignore_patterns):
            return
        if guard.check(child, operation="read").denied:
            return
        if not is_watched_ignored(rel, (pattern_text,)):
            return
        if len(matches) >= limit:
            truncated = True
            return
        matches.append(rel)

    if target.is_file():
        consider(target)
    elif is_watched_ignored(
        _relative_display(target, base_root)
        if target.resolve() != base_root
        else ".",
        ignore_patterns,
    ) and target.resolve() != base_root:
        return ""
    else:
        for current, dirs, names in os.walk(target, topdown=True, followlinks=False):
            current_path = Path(current)
            kept_dirs: list[str] = []
            for name in sorted(dirs):
                child = current_path / name
                if _is_link_like(child):
                    continue
                rel = _relative_display(child, base_root)
                if is_watched_ignored(rel, ignore_patterns):
                    continue
                if guard.check(child, operation="read").denied:
                    continue
                kept_dirs.append(name)
            dirs[:] = kept_dirs
            for name in sorted(names):
                consider(current_path / name)
                if truncated:
                    break
            if truncated:
                break

    if not matches:
        return ""
    matches.sort(key=str.casefold)
    lines = matches[:limit]
    if truncated:
        lines.append(f"... truncated at {limit} matches")
    rendered = "\n".join(lines)
    target_display = _relative_display(target, base_root)
    return bounded_tool_output(
        rendered,
        config=cfg,
        vault=vault,
        conn=conn,
        session_id=session_id,
        tool_name="glob",
        command_or_target=f"{pattern_text} in {target_display}",
        epoch_number=epoch_number,
        lane=lane,
        turn_id=turn_id,
    )


def list_dir(
    path: str | os.PathLike[str] = ".",
    *,
    recursive: bool = False,
    max_results: int = 500,
    guard: PathGuard | None = None,
    vault: LocalTokenVault | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """List workspace directory entries without traversing links or denied paths."""
    if not isinstance(recursive, bool):
        raise ToolError(
            "recursive must be a boolean", code="invalid_arguments"
        )
    limit = _validate_max_results(max_results)
    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    base_root = _base_root(workspace)
    target = _resolve(path or ".", workspace)
    _check_read(target, guard)
    if not target.exists():
        raise ToolError(
            f"directory does not exist: {path}", code="path_not_found"
        )
    if _is_link_like(target):
        raise ToolDenied(
            f"refusing to traverse symlink or junction: {path}",
            code="path_denied",
        )
    if not target.is_dir():
        raise ToolError(
            f"path is not a directory: {path}", code="not_a_directory"
        )

    ignore_patterns = _ignore_patterns(cfg)
    entries: list[str] = []
    truncated = False

    def walk(directory: Path) -> None:
        nonlocal truncated
        if truncated:
            return
        try:
            children = sorted(
                directory.iterdir(),
                key=lambda child: (
                    not (child.is_dir() and not _is_link_like(child)),
                    child.name.casefold(),
                ),
            )
        except OSError as exc:
            raise ToolError(
                f"cannot list directory {directory}: {exc}", code="read_error"
            ) from exc
        for child in children:
            if _is_link_like(child):
                continue
            rel = _relative_display(child, base_root)
            if is_watched_ignored(rel, ignore_patterns):
                continue
            if guard.check(child, operation="read").denied:
                continue
            if len(entries) >= limit:
                truncated = True
                return
            if child.is_dir():
                entries.append(f"{rel}/")
                if recursive:
                    walk(child)
            elif child.is_file():
                entries.append(rel)

    walk(target)
    if not entries:
        return ""
    rendered = "\n".join(entries)
    if truncated:
        rendered += f"\n... truncated at {limit} entries"
    target_display = _relative_display(target, base_root)
    return bounded_tool_output(
        rendered,
        config=cfg,
        vault=vault,
        conn=conn,
        session_id=session_id,
        tool_name="list_dir",
        command_or_target=target_display,
        epoch_number=epoch_number,
        lane=lane,
        turn_id=turn_id,
    )


def _has_link_component(path: Path, base_root: Path) -> bool:
    current = Path(os.path.abspath(path))
    root = Path(os.path.abspath(base_root))
    while True:
        if _is_link_like(current):
            return True
        if current == root or current.parent == current:
            return False
        current = current.parent


def _has_dot_git_component(path: Path, base_root: Path) -> bool:
    absolute = Path(os.path.abspath(path))
    root = Path(os.path.abspath(base_root))
    try:
        relative = absolute.relative_to(root)
    except ValueError:
        relative = absolute
    return any(part.lower() == ".git" for part in relative.parts)


def _guard_write_node(
    node: Path,
    *,
    guard: PathGuard,
    protected: list[str],
) -> None:
    try:
        guard.require(node, operation="write")
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired as exc:
        protected.append(str(node))


def delete_path(
    path: str | os.PathLike[str],
    *,
    recursive: bool = False,
    guard: PathGuard | None = None,
    vault: LocalTokenVault | None = None,
    config: Mapping[str, Any] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    confirm_fn: ConfirmFn | None = None,
    conn: sqlite3.Connection | None = None,
    session_id: str = "session-1",
    epoch_number: int = 1,
    lane: str = "executor",
    turn_id: int | None = None,
) -> str:
    """Delete a workspace file or directory without following links."""
    if not isinstance(recursive, bool):
        raise ToolError(
            "recursive must be a boolean", code="invalid_arguments"
        )
    raw_path = os.fspath(path) if isinstance(path, os.PathLike) else path
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ToolError("path must be a non-empty string", code="invalid_arguments")
    cfg = _load_cfg(config)
    guard = _guard_or_default(guard, workspace, cfg)
    vault = _vault_or_default(vault)
    base_root = _base_root(workspace)
    target = Path(os.path.abspath(_resolve(raw_path, workspace)))

    if canonicalize(target) == canonicalize(base_root):
        raise ToolError(
            "refusing to delete the workspace root", code="invalid_arguments"
        )
    if _has_link_component(target, base_root):
        raise ToolDenied(
            f"refusing to delete symlink or junction path: {raw_path}",
            code="path_denied",
        )
    if _has_dot_git_component(target, base_root):
        raise ToolDenied(
            "refusing to delete .git or anything inside .git: "
            f"{_relative_display(target, base_root)}",
            code="path_denied",
        )
    protected: list[str] = []
    try:
        guard.require(target, operation="write")
    except PathDenied as exc:
        raise ToolDenied(str(exc), code="path_denied") from exc
    except PathConfirmationRequired:
        protected.append(str(target))
    if not target.exists():
        raise ToolError(
            f"delete path does not exist: {raw_path}", code="path_not_found"
        )

    files: list[Path] = []
    directories: list[Path] = []
    kind = "file"
    if target.is_symlink() or _is_link_like(target):
        raise ToolDenied(
            f"refusing to delete symlink or junction: {raw_path}",
            code="path_denied",
        )
    if target.is_file():
        _guard_write_node(target, guard=guard, protected=protected)
        files.append(target)
    elif target.is_dir():
        kind = "directory"
        try:
            has_children = next(target.iterdir(), None) is not None
        except OSError as exc:
            raise ToolError(
                f"cannot inspect directory {raw_path}: {exc}", code="delete_error"
            ) from exc
        if has_children and not recursive:
            raise ToolError(
                "directory is not empty; pass recursive=true to delete it",
                code="directory_not_empty",
            )
        _guard_write_node(target, guard=guard, protected=protected)
        directories.append(target)
        for current, dirs, names in os.walk(target, topdown=True, followlinks=False):
            current_path = Path(current)
            for name in list(dirs):
                child = current_path / name
                if name.lower() == ".git":
                    raise ToolDenied(
                        "refusing to delete a directory tree containing .git: "
                        f"{_relative_display(child, base_root)}",
                        code="path_denied",
                    )
                if _is_link_like(child):
                    raise ToolDenied(
                        "refusing to delete directory tree containing a "
                        f"symlink or junction: {_relative_display(child, base_root)}",
                        code="path_denied",
                    )
                _guard_write_node(child, guard=guard, protected=protected)
                directories.append(child)
            for name in names:
                child = current_path / name
                if name.lower() == ".git":
                    raise ToolDenied(
                        "refusing to delete a directory tree containing .git: "
                        f"{_relative_display(child, base_root)}",
                        code="path_denied",
                    )
                if _is_link_like(child):
                    raise ToolDenied(
                        "refusing to delete directory tree containing a "
                        f"symlink or junction: {_relative_display(child, base_root)}",
                        code="path_denied",
                    )
                _guard_write_node(child, guard=guard, protected=protected)
                files.append(child)
    else:
        raise ToolError(
            f"unsupported path type: {raw_path}", code="invalid_arguments"
        )

    display = _relative_display(target, base_root)
    scrubbed_display = vault.scrub(display).text
    if kind == "directory":
        prompt = (
            "Delete directory requires manual confirmation (no OS sandbox):\n"
            f"  path: {scrubbed_display}\n"
            f"  recursive: {str(recursive).lower()}\n"
            f"  files: {len(files)}, directories: {len(directories)}\n"
            f"  protected entries: {len(protected)}"
        )
        if protected:
            prompt += "\n  protected: " + ", ".join(
                sorted({vault.scrub(item).text for item in protected})
            )
        require_confirmation(prompt, confirm_fn)
    elif protected:
        prompt = (
            "Protected path requires manual confirmation:\n"
            f"  path: {scrubbed_display}\n"
            "  summary: delete file"
        )
        require_confirmation(prompt, confirm_fn)
    else:
        prompt = (
            "Delete file requires manual confirmation (no OS sandbox):\n"
            f"  path: {scrubbed_display}\n"
            "  summary: delete file"
        )
        require_confirmation(prompt, confirm_fn)

    try:
        for file_path in files:
            os.unlink(file_path)
            if conn is not None:
                file_ledger.forget_path(
                    conn,
                    session_id,
                    file_path,
                    vault=vault,
                    commit=False,
                )
        for directory in reversed(directories):
            os.rmdir(directory)
        if conn is not None:
            conn.commit()
    except OSError as exc:
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
        raise ToolError(
            f"cannot delete {display}: {exc}", code="delete_error"
        ) from exc

    if kind == "directory":
        message = (
            f"deleted directory {scrubbed_display} "
            f"({len(files)} files, {len(directories)} directories)"
        )
    else:
        message = f"deleted file {scrubbed_display}"
    return vault.scrub(message).text
