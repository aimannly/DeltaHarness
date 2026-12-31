"""Shared watcher-ignore glob logic for repo-map and ripgrep (breaks circular import).

No module in this package may import from ``delta_harness.tools`` so that
``ripgrep`` (which is imported by ``delta_harness.tools``) can safely depend on
this module without creating a cycle.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from delta_harness.config import find_config, load_config

__all__ = [
    "DEFAULT_WATCHER_IGNORE",
    "is_watched_ignored",
    "watcher_ignore_patterns",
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


def _glob_piece(pattern: str, start: int = 0) -> tuple[str, int]:
    """Translate one glob fragment (``*``/``?``/classes/braces)."""
    out: list[str] = []
    index = start
    while index < len(pattern):
        char = pattern[index]
        if char == "*":
            if index + 1 < len(pattern) and pattern[index + 1] == "*":
                if index + 2 < len(pattern) and pattern[index + 2] == "/":
                    out.append("(?:.*/)?")
                    index += 3
                else:
                    out.append(".*")
                    index += 2
            else:
                out.append("[^/]*")
                index += 1
        elif char == "?":
            out.append("[^/]")
            index += 1
        elif char == "[":
            close = pattern.find("]", index + 1)
            content = pattern[index + 1 : close] if close != -1 else ""
            if close == -1 or not content or content in {"!", "^"}:
                out.append(re.escape(char))
                index += 1
                continue
            negative = content[0] in {"!", "^"}
            body = content[1:] if negative else content
            escaped: list[str] = []
            for item in body:
                if item == "\\":
                    escaped.append("\\\\")
                elif item == "]":
                    escaped.append("\\]")
                elif item == "^":
                    escaped.append("\\^")
                else:
                    escaped.append(item)
            cls = "".join(escaped)
            if negative:
                out.append(f"[^/{cls}]")
            else:
                out.append(f"(?!/)[{cls}]")
            index = close + 1
        elif char == "{":
            depth = 1
            cursor = index + 1
            while cursor < len(pattern) and depth:
                if pattern[cursor] == "{":
                    depth += 1
                elif pattern[cursor] == "}":
                    depth -= 1
                cursor += 1
            if depth:
                out.append(re.escape(char))
                index += 1
                continue
            content = pattern[index + 1 : cursor - 1]
            alternatives: list[str] = []
            part_start = 0
            nested = 0
            for pos, item in enumerate(content):
                if item == "{":
                    nested += 1
                elif item == "}":
                    nested -= 1
                elif item == "," and nested == 0:
                    alternatives.append(content[part_start:pos])
                    part_start = pos + 1
            alternatives.append(content[part_start:])
            if len(alternatives) < 2:
                out.append(re.escape(char))
                index += 1
                continue
            converted = [_glob_piece(alt)[0] for alt in alternatives]
            out.append("(?:" + "|".join(converted) + ")")
            index = cursor
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out), index


def _glob_regex(pattern: str) -> re.Pattern[str]:
    pat = str(pattern).replace("\\", "/")
    while pat.startswith("./"):
        pat = pat[2:]
    try:
        return re.compile("^" + _glob_piece(pat)[0] + "$", re.IGNORECASE)
    except re.error:
        # Malformed classes/ranges fall back to a literal match (fail closed,
        # never raise an unstructured regex error from path filtering).
        return re.compile("^" + re.escape(pat) + "$", re.IGNORECASE)


def is_watched_ignored(rel_path: str, patterns: Sequence[str]) -> bool:
    """Return True when *rel_path* matches any watcher ignore glob."""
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
    workspace: Path, config: dict[str, Any] | None
) -> dict[str, Any]:
    if config is not None:
        return config
    candidate = find_config(workspace)
    if candidate is not None:
        try:
            return load_config(candidate)
        except (OSError, ValueError):
            return {}
    return {}


def watcher_ignore_patterns(
    config: dict[str, Any] | None = None,
    workspace: Path | None = None,
) -> tuple[str, ...]:
    """Return the effective watcher-ignore patterns.

    Combines ``watcher_ignore`` from *config* with path-guard ``deny_paths``
    so the repo map never reads a credential file even though it only emits
    a one-line outline.
    """
    if workspace is not None:
        cfg = _resolve_config(workspace, config)
    elif config is not None:
        cfg = config
    else:
        return DEFAULT_WATCHER_IGNORE

    raw = cfg.get("watcher_ignore") if isinstance(cfg, dict) else None
    if isinstance(raw, (list, tuple)):
        patterns = [str(item) for item in raw if str(item).strip()]
    else:
        patterns = list(DEFAULT_WATCHER_IGNORE)

    guard = cfg.get("guard") if isinstance(cfg, dict) else None
    if isinstance(guard, dict):
        deny = guard.get("deny_paths")
        if isinstance(deny, (list, tuple)):
            for item in deny:
                text = str(item)
                if text.strip() and text not in patterns:
                    patterns.append(text)

    return tuple(patterns)
