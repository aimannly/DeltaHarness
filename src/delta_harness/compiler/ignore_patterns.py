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
