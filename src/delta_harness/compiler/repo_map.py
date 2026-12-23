"""Deterministic repository map L0 for the frozen ESGL epoch snapshot.

The map is intentionally compact and local-only: it walks the workspace in
sorted order, skips ``watcher_ignore`` patterns (plus binary or oversized
files), and renders exported/class/function signatures with line ranges for
supported languages.  No network or LLM is involved.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import find_config, load_config
from delta_harness.tools.ast_zoom import Symbol, detect_language, extract_symbols

__all__ = [
    "DEFAULT_WATCHER_IGNORE",
    "build_repo_map_l0",
    "is_watched_ignored",
    "repo_map_l0",
]

DEFAULT_WATCHER_IGNORE: tuple[str, ...] = (
    "**/__pycache__/**",
    "**/.delta_harness/**",
    "**/.git/**",
    "**/.venv/**",
    "**/node_modules/**",
    "**/*.log",
    "**/*.png",
    "**/*.jpg",
    "**/*.bak",
)

_MAX_FILE_BYTES_DEFAULT = 262_144
_MAX_FILES_DEFAULT = 200
_MAX_CHARS_DEFAULT = 16_000
_MAX_SYMBOLS_PER_FILE = 8


def _glob_regex(pattern: str) -> re.Pattern[str]:
    pat = str(pattern).replace("\\", "/")
    if pat.startswith("./"):
        pat = pat[2:]
    out: list[str] = ["^"]
    i = 0
    while i < len(pat):
        char = pat[i]
        if char == "*":
            if i + 1 < len(pat) and pat[i + 1] == "*":
                if i + 2 < len(pat) and pat[i + 2] == "/":
                    out.append("(?:.*/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif char == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(char))
            i += 1
    out.append("$")
    return re.compile("".join(out), re.IGNORECASE)


def is_watched_ignored(rel_path: str, patterns: Sequence[str]) -> bool:
    """Return True when ``rel_path`` matches any watcher ignore glob."""
    candidate = str(rel_path).replace("\\", "/")
    while candidate.startswith("./"):
        candidate = candidate[2:]
    for pattern in patterns:
        regex = _glob_regex(str(pattern))
        if regex.match(candidate):
            return True
        # Directories are tested with a trailing slash while walking so
        # patterns like ``**/__pycache__/**`` prune the whole subtree.
        if not candidate.endswith("/") and regex.match(candidate + "/"):
            return True
    return False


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


def _ignore_patterns(config: Mapping[str, Any]) -> tuple[str, ...]:
    raw = config.get("watcher_ignore") if isinstance(config, Mapping) else None
    if isinstance(raw, (list, tuple)):
        patterns = [str(item) for item in raw if str(item).strip()]
    else:
        patterns = list(DEFAULT_WATCHER_IGNORE)
    # Repo map L0 must never read denied credential/key files even though it
    # only emits a one-line outline.  Reuse the path-guard deny globs too.
    guard = config.get("guard") if isinstance(config, Mapping) else None
    if isinstance(guard, Mapping):
        deny = guard.get("deny_paths")
        if isinstance(deny, (list, tuple)):
            for item in deny:
                text = str(item)
                if text.strip() and text not in patterns:
                    patterns.append(text)
    return tuple(patterns)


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
            if child.is_symlink():
                continue
            rel_child = rel_prefix + name
            if is_watched_ignored(rel_child, patterns):
                continue
            kept_dirs.append(name)
        dirs[:] = kept_dirs
        for name in sorted(files):
            child = current_path / name
            if child.is_symlink() or not child.is_file():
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
