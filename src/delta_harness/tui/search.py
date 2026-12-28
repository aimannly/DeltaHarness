"""Pure-Python transcript search for Delta Cockpit (Tahap 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from delta_harness.tui.state import CockpitState

__all__ = [
    "TranscriptMatch",
    "search_transcript",
]

_MAX_LINE_CHARS = 160
_SNIPPET_RADIUS = 40


@dataclass(frozen=True)
class TranscriptMatch:
    entry_index: int
    kind: str
    title: str
    line_number: int
    line: str
    snippet: str


def _snippet(line: str, start: int, length: int) -> str:
    left = max(0, start - _SNIPPET_RADIUS)
    right = min(len(line), start + length + _SNIPPET_RADIUS)
    text = line[left:right]
    if left > 0:
        text = "..." + text
    if right < len(line):
        text = text + "..."
    return text


def search_transcript(
    state: "CockpitState",
    query: str,
    *,
    case_sensitive: bool = False,
    limit: int = 100,
) -> list[TranscriptMatch]:
    """Return line-level matches over the scrubbed transcript state only."""
    needle = str(query or "").strip()
    if not needle:
        return []
    limit_value = max(1, int(limit))
    matches: list[TranscriptMatch] = []
    haystack_query = needle if case_sensitive else needle.casefold()
    for entry_index, entry in enumerate(state.transcript):
        if len(matches) >= limit_value:
            break
        raw_text = entry.text or ""
        lines = raw_text.splitlines() or [""]
        for line_number, raw_line in enumerate(lines, start=1):
            line = raw_line[:_MAX_LINE_CHARS]
            haystack = line if case_sensitive else line.casefold()
            position = haystack.find(haystack_query)
            if position < 0:
                continue
            matches.append(
                TranscriptMatch(
                    entry_index=entry_index,
                    kind=entry.kind,
                    title=entry.title,
                    line_number=line_number,
                    line=line,
                    snippet=_snippet(line, position, len(needle)),
                )
            )
            if len(matches) >= limit_value:
                break
    return matches
