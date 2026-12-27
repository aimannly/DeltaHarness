"""Shared slash-command parsing for the CLI/REPL and Cockpit TUI."""

from __future__ import annotations

import re

__all__ = ["parse_slash_command"]

_SLASH_COMMAND_RE = re.compile(r"^/[a-z-]+$")


def parse_slash_command(text: str) -> tuple[str, str] | None:
    """Return ``(name, args)`` when the first token looks like a command.

    Only the first whitespace-delimited token is considered, and it must match
    ``^/[a-z-]+$`` (case-insensitively normalized to lowercase).  Path-like
    prompts such as ``"/etc/hosts isinya apa?"`` return ``None`` so they are
    sent to the model as normal user messages.
    """
    stripped = str(text or "").strip()
    if not stripped:
        return None
    parts = stripped.split(None, 1)
    name = parts[0].lower()
    if _SLASH_COMMAND_RE.fullmatch(name) is None:
        return None
    args = parts[1].strip() if len(parts) > 1 else ""
    return name, args
