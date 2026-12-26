"""Deterministic repository map L0 for the frozen ESGL epoch snapshot.

The map is intentionally compact and local-only: it walks the workspace in
sorted order, skips ``watcher_ignore`` patterns (plus binary or oversized
files), and renders exported/class/function signatures with line ranges for
supported languages.  No network or LLM is involved.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from delta_harness.compiler.ignore_patterns import (
    DEFAULT_WATCHER_IGNORE,
    is_watched_ignored,
    watcher_ignore_patterns,
)
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import find_config, load_config
from delta_harness.tools.ast_zoom import Symbol, detect_language, extract_symbols

__all__ = [
    "DEFAULT_WATCHER_IGNORE",
    "build_repo_map_l0",
    "is_watched_ignored",
    "repo_map_l0",
]

_MAX_FILE_BYTES_DEFAULT = 262_144
_MAX_FILES_DEFAULT = 200
_MAX_CHARS_DEFAULT = 16_000
_MAX_SYMBOLS_PER_FILE = 8


def _resolve_config(
    workspace: Path, config: Mapping[str, Any] | None
) -> Mapping[str, Any]:
    if config is not None:
        return config
    candidate = find_config(workspace)
    if candidate is not None:
        try:
            return load_config(candidate)
        except (OSError, ValueError):
            return {}
    return {}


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


def _ignore_patterns(config: Mapping[str, Any]) -> tuple[str, ...]:
    return watcher_ignore_patterns(dict(config) if config else {})


def _read_text(path: Path, max_bytes: int) -> str | None:
    try:
        if path.stat().st_size > max_bytes:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:4096]:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _short_symbol(symbol: Symbol) -> str:
    signature = " ".join(symbol.signature.split())
    if len(signature) > 96:
        signature = signature[:93].rstrip() + "..."
    return f"{signature} [L{symbol.start_line}-L{symbol.end_line}]"


def _outline_for(rel_path: str, source: str) -> tuple[str, int]:
    language = detect_language(rel_path)
    line_count = len(source.splitlines())
    if language in {"python", "javascript", "typescript"}:
        try:
            symbols = extract_symbols(source, rel_path)
        except SyntaxError:
            symbols = []
        selected = [
            symbol
            for symbol in symbols
            if symbol.exported or symbol.kind in {"function", "class", "interface", "type"}
        ]
        if not selected:
            selected = symbols
        if selected:
            rendered = "; ".join(
                _short_symbol(symbol) for symbol in selected[:_MAX_SYMBOLS_PER_FILE]
            )
            if len(selected) > _MAX_SYMBOLS_PER_FILE:
                rendered += f"; +{len(selected) - _MAX_SYMBOLS_PER_FILE} more"
            return rendered, line_count
    elif language == "markdown":
        try:
            symbols = extract_symbols(source, rel_path)
        except Exception:
            symbols = []
        headings = [
            symbol.signature.strip()
            for symbol in symbols
            if symbol.language == "markdown"
        ][:_MAX_SYMBOLS_PER_FILE]
        if headings:
            return "; ".join(headings), line_count
    elif language == "json":
        try:
            symbols = extract_symbols(source, rel_path)
        except Exception:
            symbols = []
        keys = [symbol.name for symbol in symbols][:_MAX_SYMBOLS_PER_FILE]
        if keys:
            rendered = ", ".join(keys)
            if len(symbols) > _MAX_SYMBOLS_PER_FILE:
                rendered += f", +{len(symbols) - _MAX_SYMBOLS_PER_FILE} more"
            return f"keys: {rendered}", line_count
    return f"({line_count} lines)", line_count


def build_repo_map_l0(
    workspace: str | os.PathLike[str],
    *,
    config: Mapping[str, Any] | None = None,
    vault: LocalTokenVault | None = None,
    max_files: int = _MAX_FILES_DEFAULT,
    max_chars: int = _MAX_CHARS_DEFAULT,
    max_file_bytes: int = _MAX_FILE_BYTES_DEFAULT,
) -> str:
    """Build a deterministic, compact L0 map of *workspace*.

    Returns an empty string when the workspace contains no eligible files so
    the frozen capsule does not gain an empty system message.
    """
    root = Path(workspace).resolve()
    if not root.is_dir():
        return ""
    cfg = _resolve_config(root, config)
    patterns = _ignore_patterns(cfg)

    discovered: list[tuple[str, Path]] = []
    for current, dirs, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        rel_dir = current_path.relative_to(root).as_posix()
        rel_prefix = "" if rel_dir == "." else rel_dir + "/"
        kept_dirs: list[str] = []
        for name in sorted(dirs):
            child = current_path / name
            if _is_link_like(child):
                continue
            rel_child = rel_prefix + name
            if is_watched_ignored(rel_child, patterns):
                continue
            kept_dirs.append(name)
        dirs[:] = kept_dirs
        for name in sorted(files):
            child = current_path / name
            if _is_link_like(child) or not child.is_file():
                continue
            rel_file = rel_prefix + name
            if is_watched_ignored(rel_file, patterns):
                continue
            discovered.append((rel_file, child))

    discovered.sort(key=lambda item: item[0])
    if not discovered:
        return ""

    header = "REPO_MAP_L0"
    selected_lines: list[str] = []
    omitted = 0
    used_chars = len(header)
    for rel_file, path in discovered:
        if len(selected_lines) >= int(max_files):
            omitted += 1
            continue
        source = _read_text(path, int(max_file_bytes))
        if source is None:
            omitted += 1
            continue
        outline, _lines = _outline_for(rel_file, source)
        line = f"{rel_file}: {outline}"
        projected = used_chars + 1 + len(line)
        if projected > int(max_chars) and selected_lines:
            omitted += 1
            continue
        selected_lines.append(line)
        used_chars = projected

    if not selected_lines:
        return ""
    if omitted:
        footer = f"... truncated {omitted} file(s)"
        if used_chars + 1 + len(footer) <= int(max_chars) or not selected_lines:
            selected_lines.append(footer)
    output = "\n".join([header, *selected_lines])
    if vault is not None:
        output = vault.scrub(output).text
    return output


def repo_map_l0(
    workspace: str | os.PathLike[str],
    **kwargs: Any,
) -> str:
    """Alias for :func:`build_repo_map_l0`."""
    return build_repo_map_l0(workspace, **kwargs)
