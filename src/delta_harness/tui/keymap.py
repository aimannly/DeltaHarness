"""Keyboard shortcut catalog for Delta Cockpit (Tahap 5 keymap).

Pure Python (no Textual import) so the catalog can be rendered in the help
overlay and tested headlessly.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "KEYMAP",
    "KeymapEntry",
    "keymap_entries",
]


@dataclass(frozen=True)
class KeymapEntry:
    keys: str
    action: str
    label: str
    group: str


KEYMAP: tuple[KeymapEntry, ...] = (
    KeymapEntry("Enter", "composer_send", "Kirim prompt / slash command", "Composer"),
    KeymapEntry(
        "Shift+Enter / Ctrl+J",
        "composer_newline",
        "Baris baru di composer",
        "Composer",
    ),
    KeymapEntry("Esc", "dismiss_or_cancel", "Tutup palet/modal atau batalkan turn", "Composer"),
    KeymapEntry("Ctrl+J", "composer_newline", "Alias baris baru", "Composer"),
    KeymapEntry("Ctrl+P", "toggle_palette", "Palet slash command", "Navigasi"),
    KeymapEntry("F1", "open_help", "Bantuan keymap", "Navigasi"),
    KeymapEntry("Ctrl+C", "quit", "Keluar dari Delta Cockpit", "Navigasi"),
    KeymapEntry("Ctrl+B", "toggle_inspector", "Tampilkan/sembunyikan Inspector", "Inspector"),
    KeymapEntry(
        "Ctrl+1..4",
        "tab_primary",
        "Tab Kapsul / Ledger / Receipts / Usage",
        "Inspector",
    ),
    KeymapEntry(
        "Ctrl+5..8",
        "tab_deep",
        "Tab Plan / Learn / Check / Agent",
        "Inspector",
    ),
    KeymapEntry("PageUp / PageDown", "inspector_page", "Scroll isi Inspector", "Inspector"),
    KeymapEntry("Ctrl+R", "refresh_inspector", "Muat ulang snapshot Inspector", "Inspector"),
    KeymapEntry("Ctrl+F", "open_search", "Cari di transcript", "Pencarian"),
    KeymapEntry("F3 / Shift+F3", "search_next_prev", "Hasil pencarian berikutnya/sebelumnya", "Pencarian"),
    KeymapEntry("Ctrl+M", "open_models", "Pemilih model lane aktif", "Sesi & model"),
    KeymapEntry("Ctrl+S", "open_sessions", "Pemilih sesi dari ledger", "Sesi & model"),
    KeymapEntry("Ctrl+T", "toggle_theme", "Ganti tema gelap/terang", "Tampilan"),
    KeymapEntry("Ctrl+,", "open_preferences", "Preferensi TUI (sumber config aktif)", "Tampilan"),
)

_GROUP_ORDER = ("Composer", "Navigasi", "Inspector", "Pencarian", "Sesi & model", "Tampilan")


def keymap_entries() -> tuple[KeymapEntry, ...]:
    return KEYMAP


def grouped_keymap() -> list[tuple[str, list[KeymapEntry]]]:
    groups: dict[str, list[KeymapEntry]] = {}
    for entry in KEYMAP:
        groups.setdefault(entry.group, []).append(entry)
    ordered = [name for name in _GROUP_ORDER if name in groups]
    ordered.extend(sorted(name for name in groups if name not in ordered))
    return [(name, groups[name]) for name in ordered]
