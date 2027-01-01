"""Slash-command palette catalog for Delta Cockpit.

Only commands that are actually implemented by the session/CLI are listed.
This module is deliberately pure Python (no Textual import) so it can be
tested headlessly and reused by the renderer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "COMMANDS",
    "PaletteCommand",
    "command_names",
    "filter_commands",
    "is_exact_command_text",
    "palette_query_for_text",
]


@dataclass(frozen=True)
class PaletteCommand:
    name: str
    usage: str
    description: str


COMMANDS: tuple[PaletteCommand, ...] = (
    PaletteCommand(
        "/context",
        "/context",
        "Rincian konteks kapsul (lokal, tanpa LLM)",
    ),
    PaletteCommand(
        "/usage",
        "/usage [1|7|14|30]",
        "Laporan pemakaian token dan biaya (lokal)",
    ),
    PaletteCommand(
        "/plan",
        "/plan [goal]",
        "Aktifkan lane Planner atau kirim goal ke Planner",
    ),
    PaletteCommand(
        "/build",
        "/build",
        "Jalankan rencana approved lewat Executor",
    ),
    PaletteCommand(
        "/planner",
        "/planner [model]",
        "Tampilkan atau ganti model lane Planner",
    ),
    PaletteCommand(
        "/executor",
        "/executor [model]",
        "Tampilkan atau ganti model lane Executor",
    ),
    PaletteCommand(
        "/swap",
        "/swap",
        "Tukar model Planner dan Executor",
    ),
    PaletteCommand(
        "/revise",
        "/revise <feedback>",
        "Revisi rencana draft yang menunggu approval",
    ),
    PaletteCommand(
        "/cancel",
        "/cancel",
        "Batalkan rencana atau task aktif",
    ),
    PaletteCommand(
        "/handoff",
        "/handoff",
        "Tulis checkpoint AGENTS_CHECKPOINT.md",
    ),
    PaletteCommand(
        "/new",
        "/new",
        "Mulai sesi baru dengan checkpoint Turn-1",
    ),
    PaletteCommand(
        "/sessions",
        "/sessions",
        "Kelola sesi: filter, rename, hapus",
    ),
    PaletteCommand(
        "/explore",
        "/explore <pertanyaan>",
        "Eksplorasi read-only lewat subagent",
    ),
    PaletteCommand(
        "/learnings",
        "/learnings [view|approve|reject ...]",
        "Kelola auto-learnings",
    ),
    PaletteCommand(
        "/model",
        "/model [nomor|provider:id]",
        "Tampilkan atau pilih model untuk lane aktif",
    ),
    PaletteCommand(
        "/mode",
        "/mode [coding|workflow|multi-agent]",
        "Tampilkan atau ganti mode eksekusi (mode_switch)",
    ),
    PaletteCommand(
        "/effort",
        "/effort [none|low|medium|high|xhigh|max]",
        "Tampilkan atau atur effort reasoning lane aktif",
    ),
    PaletteCommand(
        "/connect",
        "/connect [provider] [auth-name]",
        "Simpan API key tersamar ke auth.json",
    ),
    PaletteCommand(
        "/exit",
        "/exit",
        "Keluar dari Delta Cockpit",
    ),
)

_SLASH_QUERY_RE = re.compile(r"^/[a-z-]*$")


def command_names() -> tuple[str, ...]:
    return tuple(command.name for command in COMMANDS)


def palette_query_for_text(text: str) -> str | None:
    """Return the palette query when composer text is a slash token.

    A query is a single line that starts with ``/`` and contains only lower
    case letters/hyphens after it (for example ``/con``).  Paths such as
    ``/etc/hosts`` return ``None`` so they are never mistaken for a command.
    """
    value = str(text or "")
    if not value or "\n" in value or "\r" in value:
        return None
    if _SLASH_QUERY_RE.fullmatch(value) is None:
        return None
    return value[1:]


def filter_commands(query: str) -> list[PaletteCommand]:
    """Filter the real command catalog for a palette query."""
    normalized = str(query or "").strip().lower().lstrip("/")
    if not normalized:
        return list(COMMANDS)
    scored: list[tuple[int, int, PaletteCommand]] = []
    for index, command in enumerate(COMMANDS):
        name = command.name[1:]
        description = command.description.lower()
        usage = command.usage.lower()
        if name.startswith(normalized):
            rank = 0
        elif normalized in name:
            rank = 1
        elif normalized in usage or normalized in description:
            rank = 2
        else:
            continue
        scored.append((rank, index, command))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [command for _rank, _index, command in scored]


def is_exact_command_text(text: str) -> bool:
    """Return True when the first token is one of the real commands."""
    stripped = str(text or "").strip()
    if not stripped:
        return False
    first = stripped.split(None, 1)[0].lower()
    aliases = {"/session", "/quit", "/feedback", "/daftar"}
    return first in {command.name for command in COMMANDS} or first in aliases
