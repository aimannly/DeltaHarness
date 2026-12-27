"""Pure Rich rendering helpers for the Delta Cockpit TUI.

Every function in this module returns a :class:`rich.text.Text` object built
from already-scrubbed plain strings.  Rich markup is never parsed, so literal
brackets such as ``[bold red]`` or ``[SEC_1]`` stay visible as text.
"""

from __future__ import annotations

import json
import re
from typing import Iterable, Sequence

from rich.text import Text

from delta_harness.tui.palette import PaletteCommand
from delta_harness.tui.state import CockpitState, RailEntry

__all__ = [
    "BG",
    "BORDER",
    "CYAN",
    "GREEN",
    "MAGENTA",
    "MUTED",
    "PANEL",
    "RED",
    "TEAL",
    "TEXT",
    "YELLOW",
    "INSPECTOR_TABS",
    "extract_diff_lines",
    "diff_stats",
    "format_rail_entry",
    "inspector_tab_layout",
    "normalize_inspector_tab",
    "render_assistant_markdown",
    "render_diff_block",
    "render_inspector",
    "render_override_marker",
    "render_palette",
    "render_rail_strip",
    "render_receipt_block",
    "render_report_block",
    "render_router_block",
    "render_startup_error",
    "render_status_bar",
    "render_stream_live",
    "render_timeline",
    "render_tool_call_block",
    "render_tool_result_block",
    "render_top_bar",
    "render_user_block",
    "render_vault_block",
    "render_warning_block",
    "top_bar_plain",
]

UNKNOWN = "tidak diketahui"

# Dark cockpit palette.
BG = "#0b1220"
PANEL = "#0f1b2d"
BORDER = "#1e3a5f"
TEXT = "#e2e8f0"
MUTED = "#7c93ad"
CYAN = "#22d3ee"
TEAL = "#2dd4bf"
YELLOW = "#fbbf24"
AMBER = "#f59e0b"
MAGENTA = "#e879f9"
RED = "#f87171"
GREEN = "#4ade80"
BLUE = "#60a5fa"
CODE_BG = "#111827"

INSPECTOR_TABS: tuple[str, ...] = ("Kapsul", "Ledger", "Receipts", "Usage")

PATCH_TOOLS = {"patch_symbol", "write_file", "replace_text"}
PATCH_DIFF_PREFIX = "... diff truncated"

_INTERRUPTED_STREAM_MARK = " [dibatalkan]"


# ---------------------------------------------------------------------------
# Small helpers


def _unknown(value: object) -> bool:
    return not str(value or "").strip()


def _safe(value: object) -> str:
    text = str(value or "").strip()
    return text if text else UNKNOWN


def _format_tokens(value: int | None) -> str:
    if value is None:
        return UNKNOWN
    return f"{int(value):,}"


def _format_cost(state: CockpitState) -> str:
    if state.cost_unknown or state.session_cost_idr is None:
        return f"estimasi Rp {UNKNOWN}"
    currency = (state.currency or "IDR").strip()
    symbol = "Rp" if currency.upper() in {"IDR", "RP"} else currency
    return f"estimasi {symbol} {state.session_cost_idr:,.2f}"


def _format_cache(state: CockpitState) -> str:
    if state.cache_ratio is None:
        return f"cache {UNKNOWN}"
    return f"cache {state.cache_ratio * 100:.1f}%"


def _format_usage_status(state: CockpitState) -> str:
    value = str(state.usage_status or "").strip()
    if not value or value.lower() == "unknown":
        return UNKNOWN
    return value


def _format_epoch(state: CockpitState) -> str:
    return str(int(state.epoch_number)) if int(state.epoch_number) > 0 else UNKNOWN


def _format_session(state: CockpitState) -> str:
    return _safe(state.session_id)


def _format_model(state: CockpitState) -> str:
    return _safe(state.model_id)


def _progress_bar(ratio: float, width: int = 10) -> str:
    safe_ratio = max(0.0, min(1.0, float(ratio)))
    filled = int(round(safe_ratio * width))
    if safe_ratio > 0 and filled == 0:
        filled = 1
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _append_joined(out: Text, parts: Sequence[tuple[str, str]]) -> None:
    for index, (chunk, style) in enumerate(parts):
        if index:
            out.append("  ", style=MUTED)
        out.append(chunk, style=style)


def _clip_text(value: str, limit: int) -> str:
    text = str(value or "")
    if limit <= 0 or len(text) <= limit:
        return text
    if limit <= 2:
        return text[:limit]
    return text[: limit - 2].rstrip() + ".."


def _first_line(value: str, limit: int = 80) -> str:
    text = str(value or "")
    line = text.splitlines()[0] if text else ""
    return _clip_text(line.strip(), limit)


def _parse_json_object(text: str) -> dict[str, object] | None:
    try:
        value = json.loads(str(text or ""))
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def parse_tool_error(text: str) -> tuple[str, str]:
    """Return ``(error_code, message)`` for a structured tool error JSON."""
    payload = _parse_json_object(text)
    if payload is not None:
        code = str(payload.get("error") or "").strip()
        message = str(payload.get("message") or "").strip()
        if code or message:
            return code, message
    return "", str(text or "").strip()


# ---------------------------------------------------------------------------
# Top bar, status bar, rail strip


def lane_badge(state: CockpitState) -> str:
    lane = str(state.lane or "").strip().lower()
    if lane == "planner":
        return "PLAN"
    return "EXEC"


def _router_segment(state: CockpitState) -> tuple[str, str]:
    connection = str(state.connection or "").strip().lower()
    if connection == "ok":
        return "9Router: ok", f"bold {GREEN}"
    if connection == "retry":
        return "9Router: retry", f"bold {YELLOW}"
    if connection == "error":
        return "9Router: error", f"bold {RED}"
    return f"9Router: {UNKNOWN}", MUTED


def render_top_bar(state: CockpitState, *, width: int | None = None) -> Text:
    badge = lane_badge(state)
    badge_style = (
        f"bold {BG} on {YELLOW}" if badge == "PLAN" else f"bold {BG} on {CYAN}"
    )
    router_text, router_style = _router_segment(state)
    if width is not None and int(width) < 120:
        # Two explicit lines keep every field visible on narrow terminals
        # instead of clipping the wrapped overflow of a one-line bar.
        usable = max(24, int(width) - 2)
        out = Text()
        out.append(" DeltaHarness ", style=f"bold {CYAN} on {PANEL}")
        out.append("  ")
        out.append(f" {badge} ", style=badge_style)
        out.append("  ")
        head_width = len(out.plain)
        epoch_text = f"epoch {_format_epoch(state)}"
        tail1 = f" | {epoch_text}"
        session_budget = max(1, usable - head_width - len(tail1))
        session_text = _clip_text(
            f"sesi {_format_session(state)}", session_budget
        )
        out.append(session_text, style=TEXT)
        out.append(tail1, style=TEXT)
        out.append("\n")
        router_tail = f" | {router_text}"
        model_budget = max(1, usable - len(router_tail))
        model_text = _clip_text(
            f"model {_format_model(state)}", model_budget
        )
        out.append(model_text, style=TEXT)
        out.append(" | ", style=MUTED)
        out.append(router_text, style=router_style)
        return out
    out = Text()
    out.append(" DeltaHarness ", style=f"bold {CYAN} on {PANEL}")
    out.append("  ")
    out.append(f" {badge} ", style=badge_style)
    out.append("  ")
    parts: list[tuple[str, str]] = [
        (f"sesi {_format_session(state)}", TEXT),
        (f"model {_format_model(state)}", TEXT),
        (f"epoch {_format_epoch(state)}", TEXT),
    ]
    _append_joined(out, parts)
    out.append("  ", style=MUTED)
    out.append(router_text, style=router_style)
    return out


def top_bar_plain(state: CockpitState) -> str:
    return str(render_top_bar(state))


def _context_segment(state: CockpitState) -> tuple[str, str]:
    used = state.context_tokens
    limit = int(state.context_limit or 0)
    if used is None:
        return f"Konteks {UNKNOWN}", MUTED
    used_int = int(used)
    if limit <= 0:
        return f"Konteks {used_int:,}/limit {UNKNOWN}", MUTED
    ratio = max(0.0, used_int / float(limit))
    bar = _progress_bar(ratio)
    color = GREEN if ratio < 0.6 else (YELLOW if ratio < 0.85 else RED)
    return f"Konteks {bar} {used_int:,}/{limit:,} {ratio * 100:.0f}%", color


def render_status_bar(
    state: CockpitState,
    *,
    spinner: str = "|",
    elapsed_seconds: float | None = None,
    width: int | None = None,
) -> Text:
    context_text, context_style = _context_segment(state)
    cache_text = _format_cache(state)
    cache_style = CYAN if state.cache_ratio is not None else MUTED
    cost_text = _format_cost(state)
    cost_style = (
        YELLOW
        if state.session_cost_idr is not None and not state.cost_unknown
        else MUTED
    )
    turns = int(state.turns_used or 0)
    max_turns = int(state.max_turns_per_task or 0)
    turn_text = f"turn {turns}/{max_turns}" if max_turns > 0 else f"turn {turns}"
    status = _format_usage_status(state)
    status_style = GREEN if status == "exact" else (YELLOW if status in {"estimated", "partial"} else MUTED)
    usage_text = f"usage: {status}"

    out = Text()
    if width is not None and int(width) < 120:
        # Three bounded lines fit 70-column terminals without wrapping, even
        # when values are still "tidak diketahui".
        out.append(context_text, style=context_style)
        out.append("  |  ", style=MUTED)
        out.append(cache_text, style=cache_style)
        out.append("\n")
        out.append(cost_text, style=cost_style)
        out.append("  |  ", style=MUTED)
        out.append(turn_text, style=TEXT)
        out.append("  |  ", style=MUTED)
        out.append(usage_text, style=status_style)
        out.append("\n")
        if state.busy:
            elapsed = 0.0 if elapsed_seconds is None else max(0.0, float(elapsed_seconds))
            out.append(f"{spinner or '|'} bekerja {elapsed:.1f}s", style=f"bold {CYAN}")
            out.append("  |  Esc batalkan", style=YELLOW)
        else:
            out.append("siap", style=MUTED)
            out.append(
                "  |  Enter kirim, Shift+Enter/Ctrl+J baris baru", style=MUTED
            )
        return out

    out.append(context_text, style=context_style)
    out.append("  |  ", style=MUTED)
    out.append(cache_text, style=cache_style)
    out.append("  |  ", style=MUTED)
    out.append(cost_text, style=cost_style)
    out.append("\n")
    out.append(turn_text, style=TEXT)
    out.append("  |  ", style=MUTED)
    out.append(usage_text, style=status_style)
    out.append("  |  ", style=MUTED)
    if state.busy:
        elapsed = 0.0 if elapsed_seconds is None else max(0.0, float(elapsed_seconds))
        out.append(f"{spinner or '|'} bekerja {elapsed:.1f}s", style=f"bold {CYAN}")
        out.append("  |  Esc batalkan", style=YELLOW)
    else:
        out.append("siap", style=MUTED)
        out.append("  |  Enter kirim, Shift+Enter/Ctrl+J baris baru", style=MUTED)
    return out


def render_rail_strip(
    state: CockpitState,
    *,
    spinner: str = "|",
    elapsed_seconds: float | None = None,
) -> Text:
    out = Text()
    turn = int(state.turn_counter or 0)
    if turn <= 0:
        status_text = "siap"
        status_style: str = MUTED
    else:
        status = state.turn_status.get(turn)
        if status is True:
            status_text, status_style = "ok", GREEN
        elif status is False:
            status_text, status_style = "gagal", RED
        elif state.busy:
            status_text, status_style = "berjalan", YELLOW
        else:
            status_text, status_style = "menunggu", YELLOW
    out.append(f"T{turn} {status_text}", style=status_style)
    out.append("  |  ", style=MUTED)
    epoch = _format_epoch(state)
    out.append(f"epoch {epoch}", style=CYAN)
    out.append("  |  ", style=MUTED)
    if state.rail:
        last = state.rail[-1]
        text, _style = format_rail_entry(last)
        out.append(_clip_text(text, 56), style=TEXT)
    else:
        out.append("belum ada aktivitas", style=MUTED)
    if state.busy:
        elapsed = 0.0 if elapsed_seconds is None else max(0.0, float(elapsed_seconds))
        out.append("  |  ", style=MUTED)
        out.append(f"{spinner or '|'} bekerja {elapsed:.1f}s", style=f"bold {CYAN}")
    return out


# ---------------------------------------------------------------------------
# Timeline


def format_rail_entry(entry: RailEntry) -> tuple[str, str]:
    kind = str(entry.kind or "").strip().lower()
    label = str(entry.label or "").strip()
    detail = " ".join(str(entry.detail or "").split())
    detail = _clip_text(detail, 90)
    if kind == "tool":
        return f"tool {label or UNKNOWN} {detail}".strip(), CYAN
    if kind == "tool_result":
        if entry.ok is False:
            code = entry.error_code or "tool"
            return f"error {label or 'tool'} ({code}) {detail}".strip(), RED
        return f"ok {label or 'tool'} {detail}".strip(), GREEN
    if kind == "path_denied":
        return f"path denied {detail or label}".strip(), RED
    if kind == "zoom":
        return f"zoom {label or detail}".strip() if label and label != "zoom" else f"zoom {detail}".strip(), TEAL
    if kind == "patch":
        return f"patch {label if label and label != 'patch' else detail}".strip(), MAGENTA
    if kind == "ref":
        return label or "[REF:]", BLUE
    if kind == "secret":
        return label or "[SEC_]", MAGENTA
    if kind == "receipt":
        return f"receipt {label} {detail}".strip(), MAGENTA
    if kind in {"retry", "fallback"}:
        return f"{kind} {label} {detail}".strip(), YELLOW
    if kind == "jit":
        prefix = f"jit {label}" if label and label.upper() != "JIT" else "jit"
        match = re.search(r"aktif\s+(\d+)\s*/\s*tersedia\s+(\d+)", detail)
        if match is not None:
            return (
                f"{prefix} aktif {match.group(1)}/tersedia {match.group(2)}",
                CYAN,
            )
        return f"{prefix} {detail}".strip(), CYAN
    if kind == "epoch":
        return f"{label or 'epoch'} {detail}".strip(), YELLOW
    if kind in {"warning", "error"}:
        return f"{kind} [{label}] {detail}".strip(), (RED if kind == "error" else YELLOW)
    if kind == "loop_guard":
        return f"loop guard {detail or label}".strip(), RED
    if kind == "reset":
        return f"reset {label} {detail}".strip(), YELLOW
    if kind == "turn":
        return f"{label} {detail}".strip(), TEXT
    return f"{kind} {label} {detail}".strip(), TEXT


def render_timeline(state: CockpitState) -> Text:
    out = Text()
    out.append("TIMELINE", style=f"bold {CYAN}")
    out.append("\n")
    if not state.rail:
        out.append("Belum ada aktivitas.", style=MUTED)
        return out
    hidden_entries = max(0, len(state.rail) - 80)
    if hidden_entries:
        out.append(f"... {hidden_entries} entri lama tidak ditampilkan\n", style=MUTED)
    current_epoch: int | None = None
    current_turn: int | None = None
    first_block = True
    for entry in state.rail[-80:]:
        entry_epoch = int(entry.epoch or 0)
        entry_turn = int(entry.turn or 0)
        if entry.kind == "turn":
            if not first_block:
                out.append("\n")
            first_block = False
            current_turn = entry_turn
            if entry_epoch > 0 and entry_epoch != current_epoch:
                out.append(f"Epoch {entry_epoch}\n", style=f"bold {YELLOW}")
                current_epoch = entry_epoch
            status = state.turn_status.get(entry_turn, entry.ok)
            if status is True:
                status_text, status_style = "ok", GREEN
            elif status is False:
                status_text, status_style = "gagal", RED
            else:
                status_text, status_style = "berjalan", YELLOW
            out.append(f"{entry.label or f'T{entry_turn}'} ", style=f"bold {TEXT}")
            out.append(f"[{status_text}]", style=f"bold {status_style}")
            if entry.detail:
                prefix_len = len(f"{entry.label or f'T{entry_turn}'} [{status_text}]  ")
                detail_budget = max(8, 28 - prefix_len)
                out.append(
                    f"  {_clip_text(' '.join(entry.detail.split()), detail_budget)}",
                    style=MUTED,
                )
            out.append("\n")
            continue
        if entry.kind == "epoch":
            current_epoch = entry_epoch or current_epoch
            text, style = format_rail_entry(entry)
            out.append(f"  {text}\n", style=style)
            continue
        if entry_epoch > 0 and entry_epoch != current_epoch:
            current_epoch = entry_epoch
            out.append(f"Epoch {current_epoch}\n", style=f"bold {YELLOW}")
        if entry_turn > 0 and entry_turn != current_turn:
            current_turn = entry_turn
            status = state.turn_status.get(entry_turn, entry.ok)
            if status is True:
                status_text, status_style = "ok", GREEN
            elif status is False:
                status_text, status_style = "gagal", RED
            else:
                status_text, status_style = "berjalan", YELLOW
            out.append(f"T{entry_turn} [{status_text}]\n", style=f"bold {status_style}")
        text, style = format_rail_entry(entry)
        indent = "  "
        out.append(f"{indent}{text}\n", style=style)
    if out.plain.endswith("\n"):
        out.rstrip()
    return out


# ---------------------------------------------------------------------------
# Inspector


def normalize_inspector_tab(tab: object) -> str:
    value = str(tab or "").strip().lower()
    for label in INSPECTOR_TABS:
        if label.lower() == value:
            return label
    return INSPECTOR_TABS[0]


def inspector_tab_layout() -> list[tuple[str, int, int]]:
    """Return ``(label, start_col, end_col)`` for the tab bar line."""
    layout: list[tuple[str, int, int]] = []
    column = 0
    for label in INSPECTOR_TABS:
        token = f" {label} "
        layout.append((label, column, column + len(token)))
        column += len(token)
    return layout


def _jit_summary(state: CockpitState) -> str:
    if state.jit_active_count is None and state.jit_available_count is None:
        if state.jit_rules:
            return state.jit_rules[0]
        return UNKNOWN
    active = _format_tokens(state.jit_active_count)
    available = _format_tokens(state.jit_available_count)
    summary = f"aktif {active} / tersedia {available}"
    if state.jit_cards:
        summary += ": " + ", ".join(state.jit_cards[:6])
    return summary


def _render_inspector_tab_bar(active: str) -> Text:
    line = Text()
    for label, _start, _end in inspector_tab_layout():
        token = f" {label} "
        if label == active:
            line.append(token, style=f"bold {BG} on {CYAN}")
        else:
            line.append(token, style=f"{MUTED} on {PANEL}")
    return line


def _inspector_kapsul(state: CockpitState) -> list[Text]:
    lines: list[Text] = []
    lines.append(Text("Kapsul 3-layer (read-only)", style=f"bold {TEAL}"))
    epoch = _format_epoch(state)
    total = int(state.inspector_total_tokens or 0)
    limit = int(state.context_limit or 0)
    if not state.snapshot_received:
        total_text = UNKNOWN
        fence = UNKNOWN
    else:
        if limit > 0:
            total_text = f"{total:,}/{limit:,}"
        else:
            total_text = f"{total:,}/{UNKNOWN}"
        fence = str(int(state.fence_tokens or 0))
    lines.append(
        Text(
            f"Epoch: {epoch} | total: {total_text} tok | fence: {fence}",
            style=TEXT,
        )
    )
    lines.append(Text(f"  Pinned: {_safe(state.capsule_pinned)}", style=TEXT))
    lines.append(Text(f"  Frozen: {_safe(state.capsule_frozen)}", style=TEXT))
    lines.append(Text(f"  Window: {_safe(state.capsule_window)}", style=TEXT))
    lines.append(
        Text(f"  Hash: {_safe(state.pinned_hash) if state.pinned_hash else UNKNOWN}", style=MUTED)
    )
    lines.append(Text("Budget:", style=f"bold {YELLOW}"))
    if state.budget_lines:
        for entry in state.budget_lines[:10]:
            lines.append(Text(f"  {entry}", style=TEXT))
    else:
        lines.append(Text(f"  {UNKNOWN}", style=MUTED))
    ledger_count = len(state.file_ledger)
    lines.append(
        Text(
            f"File Ledger: {ledger_count} file" if ledger_count else "File Ledger: kosong",
            style=CYAN,
        )
    )
    lines.append(Text(f"JIT Rules: {_jit_summary(state)}", style=CYAN))
    if state.receipts:
        lines.append(Text(f"Receipts: {len(state.receipts)} receipt", style=MAGENTA))
    else:
        lines.append(Text("Receipts: kosong", style=MUTED))
    if state.secret_handles:
        handles = ", ".join(state.secret_handles[:8])
        lines.append(
            Text(
                f"Token Vault: {len(state.secret_handles)} handle ({handles}); "
                "nilai asli tidak dikirim ke UI",
                style=MAGENTA,
            )
        )
    else:
        lines.append(Text("Token Vault: belum ada handle rahasia", style=MUTED))
    if state.context_text:
        lines.append(Text("Konteks terakhir:", style=f"bold {BLUE}"))
        for entry in state.context_text.splitlines()[:8]:
            lines.append(Text(f"  {entry}", style=MUTED))
    return lines


def _inspector_ledger(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("File Ledger (read-only)", style=f"bold {TEAL}")]
    if not state.file_ledger:
        lines.append(Text("  (kosong)", style=MUTED))
        return lines
    for row in state.file_ledger[:20]:
        level = row.zoom_level or UNKNOWN
        ranges = row.visible_ranges or UNKNOWN
        lines.append(Text(f"  {row.path}", style=TEXT))
        lines.append(Text(f"    zoom {level} | visible {ranges}", style=MUTED))
    return lines


def _inspector_receipts(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("Receipts (read-only)", style=f"bold {TEAL}")]
    receipts = state.receipts
    if not receipts:
        derived = [f"{entry.label} {entry.detail}".strip() for entry in state.rail if entry.kind == "receipt"]
        receipts = list(reversed(derived))
    if not receipts:
        lines.append(Text("  (kosong)", style=MUTED))
        return lines
    for receipt in receipts[:30]:
        lines.append(Text(f"  {receipt}", style=MAGENTA))
    return lines


def _inspector_usage(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("Usage (read-only)", style=f"bold {TEAL}")]
    lines.append(
        Text(
            f"Konteks: {_format_tokens(state.context_tokens)} | "
            f"{_format_cache(state)} | {_format_cost(state)} | usage: {_format_usage_status(state)}",
            style=TEXT,
        )
    )
    if state.budget_lines:
        for entry in state.budget_lines[:10]:
            lines.append(Text(f"  {entry}", style=MUTED))
    if state.usage_text:
        lines.append(Text("Laporan terakhir:", style=f"bold {BLUE}"))
        for entry in state.usage_text.splitlines()[:30]:
            lines.append(Text(f"  {entry}", style=TEXT))
    else:
        lines.append(Text(f"  Usage: {UNKNOWN}", style=MUTED))
    return lines


def render_inspector(state: CockpitState, active_tab: str = "Kapsul") -> Text:
    active = normalize_inspector_tab(active_tab)
    out = _render_inspector_tab_bar(active)
    out.append("\n")
    if active == "Kapsul":
        lines = _inspector_kapsul(state)
    elif active == "Ledger":
        lines = _inspector_ledger(state)
    elif active == "Receipts":
        lines = _inspector_receipts(state)
    else:
        lines = _inspector_usage(state)
    for index, line in enumerate(lines):
        if index:
            out.append("\n")
        out.append_text(line)
    return out


# ---------------------------------------------------------------------------
# Transcript blocks


def render_user_block(text: str) -> Text:
    out = Text()
    out.append("You> ", style=f"bold {CYAN}")
    out.append(str(text or ""), style=f"bold {TEXT}")
    return out


_INLINE_RE = re.compile(
    r"(\*\*.+?\*\*|__.+?__|`[^`\n]+`|\*[^*\n]+\*|_[^_\n]+_|\[[^\]\n]+\]\([^)\n]+\))"
)


def _append_inline(out: Text, text: str, *, base_style: str = TEXT) -> None:
    position = 0
    for match in _INLINE_RE.finditer(text):
        if match.start() > position:
            out.append(text[position : match.start()], style=base_style)
        token = match.group(0)
        if (token.startswith("**") and token.endswith("**") and len(token) > 4) or (
            token.startswith("__") and token.endswith("__") and len(token) > 4
        ):
            out.append(token[2:-2], style=f"bold {TEXT}")
        elif token.startswith("`") and token.endswith("`") and len(token) > 2:
            out.append(token[1:-1], style=f"{CYAN} on {CODE_BG}")
        elif token.startswith("[") and "](" in token and token.endswith(")"):
            label, url = token[1:-1].split("](", 1)
            out.append(label, style=f"underline {BLUE}")
            if url and url != label:
                out.append(f" ({url})", style=MUTED)
        elif (token.startswith("*") and token.endswith("*") and len(token) > 2) or (
            token.startswith("_") and token.endswith("_") and len(token) > 2
        ):
            out.append(token[1:-1], style=f"italic {TEXT}")
        else:
            out.append(token, style=base_style)
        position = match.end()
    if position < len(text):
        out.append(text[position:], style=base_style)


def render_assistant_markdown(text: str) -> Text:
    """Render an assistant answer as safe Markdown-like Rich text.

    The renderer never parses Rich markup and never drops literal bracket
    sequences such as ``[bold red]not markup[/bold red]``.
    """
    out = Text()
    out.append("Assistant> ", style=f"bold {GREEN}")
    source = str(text or "")
    lines = source.splitlines() or [""]
    in_code = False
    for index, raw in enumerate(lines):
        if index > 0:
            out.append("\n")
        stripped = raw.strip()
        fence = re.match(r"^\s*```(.*)$", raw)
        if fence is not None:
            in_code = not in_code
            label = fence.group(1).strip() or "kode"
            if in_code:
                out.append(f"  --- {label} ---", style=MUTED)
            else:
                out.append("  --- selesai ---", style=MUTED)
            continue
        if in_code:
            out.append(f"  {raw}", style=f"{TEXT} on {CODE_BG}")
            continue
        heading = re.match(r"^\s*(#{1,6})\s+(.*)$", raw)
        if heading is not None:
            level = len(heading.group(1))
            style = f"bold {CYAN}" if level <= 2 else f"bold {TEAL}"
            out.append("  " if index > 0 else "", style=TEXT)
            _append_inline(out, heading.group(2), base_style=style)
            continue
        bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", raw)
        if bullet is not None:
            out.append(f"  {'  ' * (len(bullet.group(1)) // 2)}- ", style=YELLOW)
            _append_inline(out, bullet.group(2))
            continue
        numbered = re.match(r"^(\s*\d+\.)\s+(.*)$", raw)
        if numbered is not None:
            out.append(f"  {numbered.group(1)} ", style=YELLOW)
            _append_inline(out, numbered.group(2))
            continue
        quote = re.match(r"^\s*>\s?(.*)$", raw)
        if quote is not None:
            out.append("  | ", style=MUTED)
            _append_inline(out, quote.group(1), base_style=f"italic {TEXT}")
            continue
        if re.fullmatch(r"\s*(-{3,}|\*{3,}|_{3,})\s*", raw):
            out.append("  " + "-" * 20, style=MUTED)
            continue
        if not stripped:
            continue
        if index > 0:
            out.append("  ", style=TEXT)
        _append_inline(out, raw)
    return out


def render_stream_live(text: str) -> Text:
    value = str(text or "")
    if not value:
        return Text("")
    out = Text()
    out.append("Assistant> ", style=f"bold {GREEN}")
    out.append(value, style=TEXT)
    return out


def render_tool_call_block(tool_name: str, arguments: str) -> Text:
    out = Text()
    out.append(f"[tool call {tool_name or UNKNOWN}]", style=f"bold {CYAN}")
    args = str(arguments or "")
    if args:
        out.append(" ")
        out.append(args, style=TEXT)
    return out


def extract_diff_lines(text: str) -> list[str]:
    """Extract unified/patch diff lines from a tool result."""
    lines: list[str] = []
    for raw in str(text or "").splitlines():
        if raw.startswith(PATCH_DIFF_PREFIX):
            lines.append(raw)
            continue
        if raw.startswith(("+", "-", "@@")) and not raw.startswith(("+++", "---")):
            lines.append(raw)
    return lines


def diff_stats(text: str) -> tuple[int, int]:
    added = 0
    removed = 0
    for line in extract_diff_lines(text):
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


def render_diff_block(text: str, tool_name: str = "") -> Text:
    lines = extract_diff_lines(text)
    out = Text()
    header = "DIFF"
    if tool_name:
        header += f" {tool_name}"
    added, removed = diff_stats(text)
    out.append(f"{header} (+{added} -{removed})", style=f"bold {MAGENTA}")
    for line in lines:
        out.append("\n  ")
        if line.startswith("+"):
            out.append(line, style=GREEN)
        elif line.startswith("-"):
            out.append(line, style=RED)
        elif line.startswith("@@"):
            out.append(line, style=CYAN)
        else:
            out.append(line, style=MUTED)
    return out


def _preview_lines(text: str, *, limit: int = 14, chars: int = 1600) -> str:
    value = str(text or "")
    lines = value.splitlines()
    if len(lines) > limit:
        preview = "\n".join(lines[:limit])
        preview += f"\n... [{len(lines) - limit} baris lagi]"
    else:
        preview = value
    if len(preview) > chars:
        preview = preview[:chars].rstrip() + "\n... [dipotong]"
    return preview


def render_tool_result_block(
    tool_name: str,
    text: str,
    *,
    ok: bool,
    error_code: str = "",
) -> Text:
    tool = tool_name or UNKNOWN
    out = Text()
    if ok:
        out.append(f"[tool result {tool}]", style=f"bold {GREEN}")
        body = str(text or "")
        if tool in PATCH_TOOLS and extract_diff_lines(body):
            body = "\n".join(
                line
                for line in body.splitlines()
                if not line.startswith(("+", "-", "@@", PATCH_DIFF_PREFIX))
            ).strip()
        if body:
            preview = _preview_lines(body)
            first, _, rest = preview.partition("\n")
            out.append(f" {first}", style=TEXT)
            if rest:
                out.append("\n")
                out.append(rest, style=TEXT)
        return out
    code, message = parse_tool_error(text)
    code = error_code or code or "tool_error"
    out.append(f"[tool error {tool}] {code}", style=f"bold {RED}")
    if code == "path_denied":
        out.append(
            "\n  Path ditolak: path berada di luar workspace atau dilindungi "
            "oleh path guard (path_denied).",
            style=RED,
        )
    elif code == "confirmation_denied":
        out.append(
            "\n  Konfirmasi ditolak: tool tidak dijalankan (confirmation_denied).",
            style=RED,
        )
    if message:
        out.append(f"\n  Pesan: {_preview_lines(message, limit=8, chars=800)}", style=TEXT)
    elif not message and text:
        out.append(f"\n  {_preview_lines(text, limit=8, chars=800)}", style=TEXT)
    return out


def render_receipt_block(receipt_id: str, pointer: str, tool_name: str = "") -> Text:
    out = Text()
    out.append("[receipt]", style=f"bold {MAGENTA}")
    out.append(f" {receipt_id}", style=f"bold {MAGENTA}")
    if tool_name:
        out.append(f" ({tool_name})", style=MUTED)
    body = str(pointer or "").strip()
    if body:
        out.append(f" {body}", style=TEXT)
    return out


def render_vault_block(markers: Iterable[str]) -> Text:
    items = [str(marker) for marker in markers]
    out = Text()
    out.append("[Token Vault]", style=f"bold {MAGENTA}")
    out.append(
        f" {len(items)} handle disimpan lokal; nilai asli tidak pernah dikirim ke UI.",
        style=MUTED,
    )
    for marker in items:
        out.append("\n  ")
        out.append(marker, style=f"bold {YELLOW}")
    return out


def warning_label(source: str, text: str = "") -> str:
    value = str(source or "").strip().lower()
    mapping = {
        "budget": "budget",
        "cache": "cache",
        "pre_send": "pre-send",
        "pre-send": "pre-send",
        "eskalasi": "eskalasi",
        "session": "sesi",
        "guard": "guard",
        "cockpit": "cockpit",
    }
    label = mapping.get(value, value or "guard")
    lowered = str(text or "").lower()
    if "loop guard" in lowered:
        return "loop guard"
    if label == "sesi" and ("dibatalkan" in lowered or "cancelled" in lowered):
        return "dibatalkan"
    return label


def render_warning_block(source: str, text: str, *, level: str = "warning") -> Text:
    body = str(text or "")
    label = warning_label(source, body)
    color = RED if str(level).lower() == "error" or label in {"loop guard", "path_denied"} else YELLOW
    out = Text()
    out.append(f"[{label}]", style=f"bold {color}")
    if body:
        out.append(" ")
        out.append(body, style=color if level == "error" else TEXT)
    return out


def render_router_block(kind: str, line: str) -> Text:
    out = Text()
    label = "fallback" if str(kind).lower() == "fallback" else "retry"
    out.append(f"[router {label}]", style=f"bold {YELLOW}")
    body = str(line or "").strip()
    if body:
        out.append(" ")
        out.append(body, style=YELLOW)
    return out


def render_report_block(title: str, text: str, *, kind: str = "report") -> Text:
    color = BLUE if kind != "usage" else TEAL
    out = Text()
    out.append(f"[{title or 'laporan'}]", style=f"bold {color}")
    body = str(text or "")
    if body:
        for line in body.splitlines():
            out.append("\n  ")
            out.append(line, style=TEXT)
    return out


def render_startup_error(text: str) -> Text:
    return Text(str(text or ""), style=f"bold {RED}")


def render_override_marker(title: str = "Override") -> Text:
    return Text(title, style=f"bold {YELLOW}")


# ---------------------------------------------------------------------------
# Palette


def render_palette(
    items: Sequence[PaletteCommand],
    selected_index: int = 0,
    query: str = "",
    *,
    max_items: int | None = None,
) -> Text:
    out = Text()
    header = "Palet perintah"
    if query:
        header += f": /{query}"
    out.append(header, style=f"bold {CYAN}")
    out.append("  (Tab/Enter pilih, Esc tutup)", style=MUTED)
    total = len(items)
    if not total:
        out.append("\n  Tidak ada perintah yang cocok.", style=MUTED)
        return out
    bounded = max(0, min(int(selected_index), total - 1))
    start = 0
    end = total
    if max_items is not None and max_items > 0 and total > max_items:
        start = bounded - (max_items // 2)
        start = max(0, min(start, total - max_items))
        end = start + max_items
        if start > 0:
            out.append(f"\n  ... {start} perintah sebelumnya", style=MUTED)
    for index in range(start, end):
        command = items[index]
        out.append("\n")
        selected = index == bounded
        prefix = "> " if selected else "  "
        line_style = f"bold {TEXT} on {BORDER}" if selected else TEXT
        out.append(prefix, style=line_style)
        out.append(command.usage, style=f"bold {CYAN}" if selected else CYAN)
        out.append("  " + command.description, style=line_style if selected else MUTED)
    if end < total:
        out.append(f"\n  ... {total - end} perintah berikutnya", style=MUTED)
    return out
