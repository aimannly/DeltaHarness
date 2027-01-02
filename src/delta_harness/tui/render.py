"""Pure Rich rendering helpers for the Delta Cockpit TUI.

Every function in this module returns a :class:`rich.text.Text` object (or a
small Rich renderable) built from already-scrubbed plain strings.  Rich markup
is never parsed, so literal brackets such as ``[bold red]`` or ``[SEC_1]``
stay visible as text.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Iterator, Mapping, Sequence

from rich.console import Console, ConsoleOptions, RenderResult
from rich.measure import Measurement
from rich.text import Text

from delta_harness.tui.confirmation import (
    CONFIRM_KIND_GENERIC,
    CONFIRM_KIND_PROTECTED_PATH,
    CONFIRM_KIND_SHELL,
    ConfirmationRequest,
)
from delta_harness.tui.keymap import grouped_keymap
from delta_harness.tui.palette import PaletteCommand
from delta_harness.tui.search import TranscriptMatch
from delta_harness.tui.state import CockpitState, RailEntry

__all__ = [
    "ACCENT",
    "ACCENT_SOFT",
    "ACTIVE_TAB_BG",
    "AMBER",
    "BACKDROP",
    "BG",
    "BLUE",
    "BORDER",
    "BORDER_INPUT",
    "BORDER_SOFT",
    "CODE_BG",
    "COMPOSER_BG",
    "CYAN",
    "DIFF_BG",
    "DIM",
    "ELEVATED",
    "GREEN",
    "INPUT_BG",
    "INSPECTOR_ALL_TABS",
    "INSPECTOR_DEEP_TABS",
    "INSPECTOR_TABS",
    "MAGENTA",
    "MUTED",
    "PANEL",
    "PLAN_BG",
    "PURPLE",
    "RECEIPT_BG",
    "RED",
    "RULE",
    "SIDEBAR_BG",
    "SURFACE",
    "TEAL",
    "TEXT",
    "THEME_DARK",
    "THEME_FIELDS",
    "THEME_LIGHT",
    "THEME_NAMES",
    "TOOL_BG",
    "UNKNOWN",
    "USER_BG",
    "VAULT_BG",
    "YELLOW",
    "Block",
    "block_width",
    "diff_stats",
    "extract_diff_lines",
    "format_compact_tokens",
    "format_rail_entry",
    "inspector_tab_layout",
    "inspector_deep_tab_layout",
    "lane_badge",
    "normalize_inspector_tab",
    "normalize_theme_name",
    "parse_tool_error",
    "render_assistant_markdown",
    "composer_lane_badge",
    "render_command_panel",
    "render_composer_header",
    "render_composer_hint",
    "render_composer_strip",
    "render_thinking_button",
    "render_confirmation_body",
    "render_confirmation_detail",
    "render_confirmation_header",
    "render_confirmation_meta",
    "render_context_overlay",
    "render_diff_block",
    "render_diff_card",
    "render_footer_text",
    "render_hero",
    "render_inspector",
    "render_inspector_body",
    "render_keymap_help",
    "render_override_marker",
    "render_palette",
    "render_plan_action_status",
    "render_plan_block",
    "render_plan_card",
    "render_picker",
    "render_preferences_summary",
    "render_rail_strip",
    "render_receipt_block",
    "render_receipt_card",
    "render_receipt_detail",
    "render_tool_detail",
    "render_report_block",
    "render_report_card",
    "render_router_block",
    "render_search_results",
    "render_startup_error",
    "render_status_bar",
    "render_status_hint",
    "render_stream_live",
    "render_timeline",
    "render_tool_call_block",
    "render_tool_card",
    "render_tool_chip",
    "render_tool_result_block",
    "render_receipt_chip",
    "render_top_bar",
    "render_usage_overlay",
    "render_user_block",
    "render_user_card",
    "render_vault_block",
    "render_vault_card",
    "render_warning_block",
    "render_warning_card",
    "set_theme",
    "theme_colors",
    "theme_name",
    "top_bar_plain",
    "warning_label",
]

UNKNOWN = "tidak diketahui"

# Dark palette: OpenCode obsidian charcoal canvas with Claude Code terracotta
# accent; the light palette mirrors the same semantic roles for bright terminals.
_THEME_FIELDS = (
    "BG",
    "PANEL",
    "SURFACE",
    "ELEVATED",
    "SIDEBAR_BG",
    "BORDER",
    "RULE",
    "BORDER_SOFT",
    "BORDER_INPUT",
    "TEXT",
    "MUTED",
    "DIM",
    "ACCENT",
    "ACCENT_SOFT",
    "BACKDROP",
    "CYAN",
    "TEAL",
    "YELLOW",
    "AMBER",
    "MAGENTA",
    "PURPLE",
    "RED",
    "GREEN",
    "BLUE",
    "CODE_BG",
    "USER_BG",
    "TOOL_BG",
    "VAULT_BG",
    "RECEIPT_BG",
    "DIFF_BG",
    "COMPOSER_BG",
    "INPUT_BG",
    "ACTIVE_TAB_BG",
    "PLAN_BG",
)

THEME_DARK: dict[str, str] = {
    "BG": "#111216",
    "PANEL": "#17191f",
    "SURFACE": "#17191f",
    "ELEVATED": "#1d2028",
    "SIDEBAR_BG": "#14161c",
    "BORDER": "#262a35",
    "RULE": "#20232c",
    "BORDER_SOFT": "#20232c",
    "BORDER_INPUT": "#2c313f",
    "TEXT": "#eceef2",
    "MUTED": "#8c92a4",
    "DIM": "#5c6273",
    "ACCENT": "#d97757",
    "ACCENT_SOFT": "#2b201d",
    "BACKDROP": "#090a0d",
    "CYAN": "#7cb7e8",
    "TEAL": "#5fc9ae",
    "YELLOW": "#e6b86a",
    "AMBER": "#e6b86a",
    "MAGENTA": "#c58af9",
    "PURPLE": "#a78bfa",
    "RED": "#e06c75",
    "GREEN": "#6ec89b",
    "BLUE": "#7cb7e8",
    "CODE_BG": "#14161c",
    "USER_BG": "#1d2028",
    "TOOL_BG": "#17191f",
    "VAULT_BG": "#2b201d",
    "RECEIPT_BG": "#182029",
    "DIFF_BG": "#14171d",
    "COMPOSER_BG": "#17191f",
    "INPUT_BG": "#1d2028",
    "ACTIVE_TAB_BG": "#2b201d",
    "PLAN_BG": "#1c1a28",
}

THEME_LIGHT: dict[str, str] = {
    "BG": "#f7f5f2",
    "PANEL": "#ffffff",
    "SURFACE": "#ffffff",
    "ELEVATED": "#f0ece7",
    "SIDEBAR_BG": "#f3f0ec",
    "BORDER": "#d8d2c8",
    "RULE": "#e4ded5",
    "BORDER_SOFT": "#ded8cf",
    "BORDER_INPUT": "#d5cfc7",
    "TEXT": "#1b1d22",
    "MUTED": "#646a78",
    "DIM": "#8c8f99",
    "ACCENT": "#c25a3a",
    "ACCENT_SOFT": "#f6e4dc",
    "BACKDROP": "#ece8e1",
    "CYAN": "#2b6fb8",
    "TEAL": "#1a7f62",
    "YELLOW": "#9a6700",
    "AMBER": "#9a6700",
    "MAGENTA": "#a8477a",
    "PURPLE": "#6d4fd0",
    "RED": "#c93a3a",
    "GREEN": "#1f8a5b",
    "BLUE": "#2b6fb8",
    "CODE_BG": "#efece6",
    "USER_BG": "#f3e8e2",
    "TOOL_BG": "#fbfaf8",
    "VAULT_BG": "#f9eef1",
    "RECEIPT_BG": "#eaf3fb",
    "DIFF_BG": "#eef3ef",
    "COMPOSER_BG": "#ffffff",
    "INPUT_BG": "#ffffff",
    "ACTIVE_TAB_BG": "#f3e3da",
    "PLAN_BG": "#f2edfb",
}

THEME_NAMES: tuple[str, ...] = ("dark", "light")
THEME_FIELDS: tuple[str, ...] = _THEME_FIELDS
_THEMES: dict[str, dict[str, str]] = {
    "dark": THEME_DARK,
    "light": THEME_LIGHT,
}
_THEME_CURRENT = "dark"
globals().update(THEME_DARK)


def theme_name() -> str:
    return _THEME_CURRENT


def theme_colors(name: str | None = None) -> dict[str, str]:
    key = _normalize_theme_name(name if name is not None else _THEME_CURRENT)
    return dict(_THEMES[key])


def normalize_theme_name(name: object) -> str:
    return _normalize_theme_name(name)


def _normalize_theme_name(name: object) -> str:
    value = str(name or "").strip().lower()
    return value if value in _THEMES else "dark"


def set_theme(name: str) -> str:
    """Switch the active render palette (``dark`` or ``light``)."""
    global _THEME_CURRENT
    normalized = _normalize_theme_name(name)
    _THEME_CURRENT = normalized
    globals().update(_THEMES[normalized])
    return normalized

INSPECTOR_TABS: tuple[str, ...] = ("Kapsul", "Ledger", "Receipts", "Usage")
INSPECTOR_DEEP_TABS: tuple[str, ...] = ("Plan", "Learn", "Check", "Agent")
INSPECTOR_ALL_TABS: tuple[str, ...] = INSPECTOR_TABS + INSPECTOR_DEEP_TABS
_INSPECTOR_TAB_ALIASES: dict[str, str] = {
    "learnings": "Learn",
    "learning": "Learn",
    "checkpoint": "Check",
    "subagent": "Agent",
    "subagents": "Agent",
    "tasks": "Agent",
}

PATCH_TOOLS = {"patch_symbol", "write_file", "replace_text"}
PATCH_DIFF_PREFIX = "... diff truncated"

_INTERRUPTED_STREAM_MARK = " [dibatalkan]"


# ---------------------------------------------------------------------------
# Full-width transcript block renderable


class Block:
    """A full-width transcript block rendered into a ``RichLog``.

    The first ``bar`` columns are painted with the accent color (design-style
    left bar) and the rest of each wrapped line is padded with the block
    background so every card spans the transcript width.  ``Text``/``Block``
    objects keep literal markup characters visible because Rich markup is
    never parsed here.
    """

    def __init__(
        self,
        content: Text | str,
        *,
        accent: str | None = None,
        bg: str = BG,
        bar: int = 0,
        bar_text: str = "▌ ",
        gap_before: bool = True,
        gap_after: bool = False,
        pad_left: int = 0,
        pad_top: int = 0,
        pad_bottom: int = 0,
    ) -> None:
        self.content = (
            content.copy() if isinstance(content, Text) else Text(str(content))
        )
        self.accent = accent
        self.bg = bg
        self.bar = max(0, int(bar))
        self.bar_text = bar_text
        self.gap_before = bool(gap_before)
        self.gap_after = bool(gap_after)
        self.pad_left = max(0, int(pad_left))
        self.pad_top = max(0, int(pad_top))
        self.pad_bottom = max(0, int(pad_bottom))

    @property
    def text(self) -> str:
        return self.content.plain

    def __str__(self) -> str:
        return self.content.plain

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        return Measurement(1, 1)

    def _bar_text(self, inner: int) -> str:
        if self.bar <= 0:
            return ""
        if self.bar_text and self.bar_text.strip():
            value = self.bar_text
            while len(value) < self.bar:
                value += " "
            return value[: self.bar]
        return " " * self.bar

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> Iterator[Text]:
        width = max(1, int(options.max_width))
        bar_width = min(self.bar, max(0, width - 1)) if self.bar else 0
        left_pad = min(self.pad_left, max(0, width - bar_width - 1))
        inner = max(1, width - bar_width - left_pad)
        wrapped = self.content.wrap(console, inner, overflow="fold")
        rows = [line for line in wrapped]
        out = Text()
        bar_style = (
            f"bold {self.accent} on {self.bg}"
            if self.accent
            else f"on {self.bg}"
        )
        pad_style = f"on {self.bg}"
        gap_style = f"on {BG}"
        emitted_any = False

        def emit_raw(text: Text) -> None:
            nonlocal emitted_any
            if emitted_any:
                out.append("\n")
            out.append_text(text)
            emitted_any = True

        def emit_blank() -> None:
            emit_raw(Text(" " * width, style=pad_style))

        def emit_gap() -> None:
            emit_raw(Text(" " * width, style=gap_style))

        def emit_row(line: Text) -> None:
            row = Text(style=pad_style)
            if bar_width:
                row.append(self._bar_text(bar_width), style=bar_style)
            if left_pad:
                row.append(" " * left_pad, style=pad_style)
            row.append_text(line)
            padding = max(0, width - row.cell_len)
            row.append(" " * padding, style=pad_style)
            emit_raw(row)

        if self.gap_before and self.content.plain:
            emit_gap()
        for _ in range(self.pad_top):
            emit_blank()
        if not rows:
            rows = [Text("")]
        for line in rows:
            emit_row(line)
        for _ in range(self.pad_bottom):
            emit_blank()
        if self.gap_after:
            emit_gap()
        yield out


def block_width(console: Console, renderable: Block, max_width: int | None = None) -> int:
    """Return the width a :class:`Block` will render at (test helper)."""
    options = console.options.update_width(max_width or 120)
    return Measurement.get(console, renderable, options).maximum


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


def format_compact_tokens(value: int | None) -> str:
    """Format token counts compactly like the design (``42.0k``)."""
    if value is None:
        return UNKNOWN
    number = int(value)
    if abs(number) < 1000:
        return str(number)
    if abs(number) < 100_000:
        return f"{number / 1000:.1f}k"
    if abs(number) < 1_000_000:
        return f"{number / 1000:.0f}k"
    return f"{number / 1_000_000:.1f}M"


def _format_cost(state: CockpitState) -> str:
    from delta_harness import usage as usage_mod

    if state.cost_unknown or state.session_cost_idr is None:
        return f"estimasi Rp {UNKNOWN}"
    currency = (state.currency or "IDR").strip()
    symbol = "Rp" if currency.upper() in {"IDR", "RP"} else currency
    return (
        f"estimasi {symbol} "
        f"{usage_mod.format_cost_value(state.session_cost_idr, decimal_sep='.', thousands_sep=',')}"
    )


def _format_cache(state: CockpitState, *, now: float | None = None) -> str:
    from delta_harness import cache_ttl

    ttl_short = cache_ttl.format_cache_ttl_short(
        status=str(getattr(state, "cache_status", "unknown") or "unknown"),
        expires_at=getattr(state, "cache_expires_at", None),
        now=now,
    )
    if ttl_short == "off":
        return "cache off"
    if state.cache_ratio is None:
        if ttl_short == "miss":
            return "cache miss"
        return f"cache {UNKNOWN}"
    pct = f"{state.cache_ratio * 100:.1f}".rstrip("0").rstrip(".")
    suffix = f" {ttl_short}" if ttl_short else ""
    free_suffix = " gratis" if getattr(state, "cache_free", False) else ""
    return f"cache {pct}%{suffix}{free_suffix}"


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


def composer_lane_badge(state: CockpitState) -> str:
    """Return the composer-strip agent badge (``BUILD`` / ``PLAN``)."""
    lane = str(state.lane or "").strip().lower()
    if lane == "planner":
        return "PLAN"
    return "BUILD"


_HEX_PREFIX_RE = re.compile(r"^[0-9a-fA-F]{8,}$")


def _pinned_hash_prefix(state: CockpitState) -> str:
    """Return the deterministic 8-char pinned-prefix hash when available."""
    for candidate in (
        getattr(state, "pinned_hash_full", ""),
        getattr(state, "pinned_hash", ""),
    ):
        value = str(candidate or "").strip()
        if len(value) < 8 or "[SEC_" in value:
            continue
        return value[:8]
    return ""


def _session_segment(state: CockpitState) -> str:
    raw = str(state.session_id or "").strip()
    return raw if raw else f"sesi {UNKNOWN}"


def _model_segment(state: CockpitState) -> str:
    raw = str(state.model_id or "").strip()
    return raw if raw else f"model {UNKNOWN}"


def _router_segment(state: CockpitState) -> tuple[str, str]:
    connection = str(state.connection or "").strip().lower()
    provider = str(getattr(state, "provider", "") or "").strip()
    endpoint = str(getattr(state, "gateway_endpoint", "") or "").strip()
    if provider and endpoint:
        target = f"{provider}:{endpoint}"
    elif provider:
        target = provider
    elif endpoint:
        target = endpoint
    else:
        target = "belum terhubung"
    style = _router_style(state)
    if connection == "ok":
        if provider and not endpoint:
            return f"{provider}: ok", style
        if not provider and not endpoint:
            return target, style
        return target, style
    if connection == "retry":
        if provider and not endpoint:
            return f"{provider}: retry", style
        if target == "belum terhubung":
            return "belum terhubung retry", style
        return f"{target} retry", style
    if connection == "error":
        if provider and not endpoint:
            return f"{provider}: error", style
        return f"{target} error", style
    if provider or endpoint:
        return target, style
    return "belum terhubung", style


def _router_style(state: CockpitState) -> str:
    connection = str(state.connection or "").strip().lower()
    if connection == "ok":
        return f"bold {GREEN}"
    if connection == "retry":
        return f"bold {YELLOW}"
    if connection == "error":
        return f"bold {RED}"
    return MUTED


def _top_bar_segments(state: CockpitState) -> list[tuple[str, str]]:
    badge = lane_badge(state)
    badge_style = (
        f"bold {BG} on {YELLOW}" if badge == "PLAN" else f"bold {BG} on {CYAN}"
    )
    router_text, router_style = _router_segment(state)
    return [
        ("brand", " "),
        ("badge", badge),
        ("badge_style", badge_style),
        ("session", _session_segment(state)),
        ("model", _model_segment(state)),
        ("epoch", f"epoch {_format_epoch(state)}"),
        ("router_dot", "●"),
        ("router", router_text),
        ("router_style", router_style),
    ]


def _top_parts(state: CockpitState) -> dict[str, str]:
    badge = lane_badge(state)
    router_text, router_style = _router_segment(state)
    return {
        "badge": badge,
        "badge_style": f"bold {BG} on {YELLOW}" if badge == "PLAN" else f"bold {BG} on {CYAN}",
        "session": _session_segment(state),
        "model": _model_segment(state),
        "epoch": f"epoch {_format_epoch(state)}",
        "router": router_text,
        "router_style": router_style,
    }


def _draw_top_line(parts: dict[str, str], *, bg: str, divider: str = "│") -> Text:
    out = Text(style=f"on {bg}")
    out.append(" Δ DeltaHarness ", style=f"bold {TEXT} on {bg}")
    out.append(f" {divider} ", style=f"{MUTED} on {bg}")
    out.append(f" {parts['badge']} ", style=parts["badge_style"])
    out.append(f" {divider} ", style=f"{MUTED} on {bg}")
    out.append(f" {parts['session']} ", style=f"{TEXT} on {bg}")
    out.append(f" {divider} ", style=f"{MUTED} on {bg}")
    out.append(f" {parts['model']} ", style=f"{TEXT} on {bg}")
    out.append(f" {divider} ", style=f"{MUTED} on {bg}")
    out.append(f" {parts['epoch']} ", style=f"{PURPLE} on {bg}")
    out.append(f" {divider} ", style=f"{MUTED} on {bg}")
    out.append(" ● ", style=f"{parts['router_style']} on {bg}")
    out.append(f"{parts['router']} ", style=f"{parts['router_style']} on {bg}")
    return out


def render_top_bar(state: CockpitState, *, width: int | None = None) -> Text:
    """Render the single-line obsidian top bar.

    The v0.5 revamp keeps the top bar to the brand only: model/agent info
    lives in the composer strip and the provider endpoint/badge is removed
    from this bar.  The line is clipped instead of wrapped on narrow
    terminals.
    """
    del state
    out = Text()
    out.append("Δ ", style=f"bold {ACCENT}")
    out.append("DeltaHarness", style=f"bold {TEXT}")
    out.append(" v0.5", style=DIM)
    if width is not None:
        usable = max(24, int(width) - 4)
        if len(out.plain) > usable:
            out = _restyle_clipped(out, usable)
    return out


def top_bar_plain(state: CockpitState) -> str:
    return str(render_top_bar(state))


def _short_tokens(value: int) -> str:
    number = int(value)
    if abs(number) < 1000:
        return str(number)
    if abs(number) < 1_000_000:
        text = f"{number / 1000:.1f}".rstrip("0").rstrip(".")
        return f"{text}k"
    text = f"{number / 1_000_000:.1f}".rstrip("0").rstrip(".")
    return f"{text}M"


def _format_idr(value: float) -> str:
    from delta_harness import usage as usage_mod

    formatted = usage_mod.format_cost_value(
        value, decimal_sep=",", thousands_sep="."
    )
    if abs(float(value)) >= 0.01 and formatted.endswith(",00"):
        return formatted[:-3]
    return formatted


def _status_cost(state: CockpitState) -> tuple[str, str]:
    if state.cost_unknown or state.session_cost_idr is None:
        return f"est Rp {UNKNOWN}", MUTED
    currency = (state.currency or "IDR").strip()
    symbol = "Rp" if currency.upper() in {"IDR", "RP"} else currency
    return f"est {symbol} {_format_idr(state.session_cost_idr)}", YELLOW


def _context_status(state: CockpitState) -> tuple[Text, float | None]:
    used = state.context_tokens
    limit = int(state.context_limit or 0)
    out = Text()
    out.append("ctx ", style=MUTED)
    if used is None:
        out.append(UNKNOWN, style=MUTED)
        return out, None
    used_int = int(used)
    if limit <= 0:
        out.append(f"{_short_tokens(used_int)}/limit {UNKNOWN}", style=TEXT)
        return out, None
    ratio = max(0.0, used_int / float(limit))
    color = GREEN if ratio < 0.6 else (YELLOW if ratio < 0.85 else RED)
    out.append(f"{_short_tokens(used_int)}/{_short_tokens(limit)}", style=f"bold {TEXT}")
    out.append(f" ({ratio * 100:.0f}%)", style=color)
    return out, ratio


def _context_segment(state: CockpitState) -> tuple[str, str]:
    used = state.context_tokens
    limit = int(state.context_limit or 0)
    if used is None:
        return f"ctx {UNKNOWN}", MUTED
    used_int = int(used)
    if limit <= 0:
        return f"ctx {_short_tokens(used_int)}/limit {UNKNOWN}", MUTED
    ratio = max(0.0, used_int / float(limit))
    color = GREEN if ratio < 0.6 else (YELLOW if ratio < 0.85 else RED)
    return f"ctx {_short_tokens(used_int)}/{_short_tokens(limit)} ({ratio * 100:.0f}%)", color


def _append_status_bar(out: Text, ratio: float | None, *, cells: int = 10) -> None:
    if ratio is None:
        return
    safe = max(0.0, min(1.0, ratio))
    filled = int(round(safe * cells))
    if safe > 0 and filled == 0:
        filled = 1
    out.append(" ", style=MUTED)
    out.append("█" * filled, style=f"bold {CYAN}")
    out.append("░" * (cells - filled), style=PURPLE)


def _status_usage(state: CockpitState) -> tuple[str, str]:
    status = _format_usage_status(state)
    style = (
        GREEN
        if status == "exact"
        else (YELLOW if status in {"estimated", "partial"} else MUTED)
    )
    return f"usage: {status}", style


def render_command_panel(state: CockpitState) -> Text:
    """Dedicated side-panel renderer for /context, /usage, /model, /mode.

    The panel coexists with the main transcript and the inspector; it never
    replaces the cockpit layers.  When no command panel is open an empty
    renderable is returned so the widget collapses to zero rows.
    """
    if not state.command_panel_open or not state.command_panel_text:
        return Text("")
    kind = str(state.command_panel_kind or "report")
    color = {
        "context": BLUE,
        "usage": TEAL,
        "model": CYAN,
        "mode": PURPLE,
        "effort": CYAN,
    }.get(kind, BLUE)
    title = str(state.command_panel_title or kind)
    out = Text()
    out.append(f" {title} ", style=f"bold {BG} on {color}")
    out.append("  esc tutup", style=MUTED)
    out.append("\n")
    body = str(state.command_panel_text or "")
    for line in body.splitlines():
        out.append(line, style=TEXT)
        out.append("\n")
    return out


def render_notice_line(state: CockpitState) -> Text:
    """Single transient notification line (errors never flood the transcript)."""
    text = str(state.notice_text or "").strip()
    if not text:
        return Text("")
    color = RED if state.notice_level == "error" else YELLOW
    out = Text()
    out.append("! ", style=f"bold {color}")
    out.append(text, style=color)
    return out


def _status_cache_segment(
    state: CockpitState, *, now: float | None = None
) -> tuple[Text, str]:
    from delta_harness import cache_ttl

    ttl_short = cache_ttl.format_cache_ttl_short(
        status=str(getattr(state, "cache_status", "unknown") or "unknown"),
        expires_at=getattr(state, "cache_expires_at", None),
        now=now,
    )
    out = Text()
    if ttl_short == "off":
        out.append("cache off", style=MUTED)
        return out, MUTED
    if state.cache_ratio is None:
        if ttl_short == "miss":
            out.append("cache miss", style=YELLOW)
            return out, YELLOW
        out.append(f"cache {UNKNOWN}", style=MUTED)
        return out, MUTED
    pct = f"{state.cache_ratio * 100:.1f}".rstrip("0").rstrip(".")
    style = YELLOW if ttl_short == "miss" else GREEN
    out.append(f"cache {pct}%", style=style)
    extras: list[tuple[str, str]] = []
    if ttl_short:
        ttl_style = AMBER if ttl_short not in {"miss"} else style
        extras.append((ttl_short, ttl_style))
    if getattr(state, "cache_free", False):
        extras.append(("gratis", GREEN))
    if extras:
        out.append(" (", style=DIM)
        for index, (label, label_style) in enumerate(extras):
            if index:
                out.append(" · ", style=DIM)
            out.append(label, style=label_style)
        out.append(")", style=DIM)
    return out, style


def render_status_bar(
    state: CockpitState,
    *,
    spinner: str = "|",
    elapsed_seconds: float | None = None,
    width: int | None = None,
    now: float | None = None,
) -> Text:
    """Render the single-line status bar (ctx · cache · est · vault · session)."""
    out = Text()
    ctx_text, _ratio = _context_status(state)
    out.append_text(ctx_text)
    out.append("  ·  ", style=DIM)
    cache_text, _cache_style = _status_cache_segment(state, now=now)
    out.append_text(cache_text)
    out.append("  ·  ", style=DIM)
    cost_text, cost_style = _status_cost(state)
    out.append(cost_text, style=cost_style)
    out.append("  ·  ", style=DIM)
    vault_count = len(state.secret_handles or [])
    out.append(
        f"vault {vault_count}", style=ACCENT if vault_count else DIM
    )
    out.append("  ·  ", style=DIM)
    out.append(_session_segment(state), style=DIM)
    if state.busy:
        elapsed = (
            0.0 if elapsed_seconds is None else max(0.0, float(elapsed_seconds))
        )
        out.append("  ·  ", style=DIM)
        out.append(
            f"{spinner or '|'} bekerja {elapsed:.1f}s  Esc batalkan",
            style=f"bold {CYAN}",
        )
    if width is not None:
        usable = max(24, int(width) - 4)
        if len(out.plain) > usable:
            if state.busy and "Esc batalkan" not in out.plain[:usable]:
                elapsed = (
                    0.0
                    if elapsed_seconds is None
                    else max(0.0, float(elapsed_seconds))
                )
                busy_only = Text()
                busy_only.append_text(ctx_text)
                busy_only.append("  ·  ", style=DIM)
                busy_only.append(
                    f"{spinner or '|'} bekerja {elapsed:.1f}s  Esc batalkan",
                    style=f"bold {CYAN}",
                )
                out = _restyle_clipped(busy_only, usable)
            else:
                out = _restyle_clipped(out, usable)
    return out


def _restyle_clipped(text: Text, usable: int) -> Text:
    """Clip a styled line to *usable* columns while keeping base spans."""
    if len(text.plain) <= usable:
        return text
    plain = _clip_text(text.plain, usable)
    clipped = Text(plain)
    for span in text.spans:
        if span.start >= len(plain):
            break
        clipped.spans.append(
            type(span)(span.start, min(span.end, len(plain)), span.style)
        )
    return clipped


def _overlay_bar(ratio: float, width: int, *, fill_color: str) -> Text:
    safe = max(0.0, min(1.0, float(ratio)))
    filled = int(round(safe * width))
    if safe > 0 and filled == 0:
        filled = 1
    if filled > width:
        filled = width
    out = Text()
    out.append("━" * filled, style=f"bold {fill_color}")
    out.append("─" * (width - filled), style=BORDER)
    return out


def _overlay_ttl(state: CockpitState, *, now: float | None = None) -> str:
    from delta_harness import cache_ttl

    short = cache_ttl.format_cache_ttl_short(
        status=str(getattr(state, "cache_status", "unknown") or "unknown"),
        expires_at=getattr(state, "cache_expires_at", None),
        now=now,
    )
    if short in {"", "off"}:
        label = str(getattr(state, "cache_ttl_label", "") or "").strip()
        return label or UNKNOWN
    if short == "miss":
        return "miss"
    return short


def render_hero(
    state: CockpitState,
    *,
    workspace: str = "",
    mascot_state: str = "idle",
    tick: int = 0,
    wink: bool = False,
) -> Text:
    """Render the compact welcome hero card (mascot lives in the composer)."""
    del mascot_state, tick, wink
    out = Text()
    out.append("Δ ", style=f"bold {ACCENT}")
    out.append("DeltaHarness ", style=f"bold {TEXT}")
    out.append("v0.5", style=DIM)
    out.append("\n")
    out.append(_model_segment(state), style=MUTED)
    out.append("  ·  ", style=DIM)
    out.append(workspace or UNKNOWN, style=DIM)
    return out


def render_composer_hint() -> Text:
    """Legacy composer hint renderer (hints are consolidated in the footer)."""
    return Text("")


def render_context_overlay(
    state: CockpitState, *, now: float | None = None
) -> Text:
    """Render the ``/context`` CommandOverlayModal body from real state data."""
    system_tok = int(state.pinned_tokens or 0)
    schema_tok = int(state.tool_schema_tokens or 0)
    schema_count = state.tool_schema_count
    file_tok = int(state.frozen_tokens or 0)
    log_tok = 0
    history_tok = int(state.window_tokens or 0)
    total = system_tok + schema_tok + file_tok + log_tok + history_tok
    if total <= 0:
        total = int(state.context_tokens or state.inspector_total_tokens or 0)
        history_tok = total
    limit_tok = int(state.context_limit or 0)
    ratio = total / float(limit_tok) if limit_tok > 0 else 0.0

    out = Text()
    out.append("Kapasitas Kapsul   ", style=MUTED)
    out.append(f"{total:,}", style=f"bold {TEXT}")
    out.append(f" / {limit_tok:,} token  ", style=DIM)
    out.append(f"({ratio * 100:.1f}%)\n", style=GREEN)
    out.append_text(_overlay_bar(ratio, 48, fill_color=ACCENT))
    out.append("\n\n")

    count_text = str(int(schema_count)) if schema_count is not None else "0"
    rows = (
        ("Pinned · System prompt", system_tok, BLUE),
        (f"Pinned · Tool schemas ({count_text})", schema_tok, BLUE),
        ("Frozen · Repo Map & File", file_tok, PURPLE),
        ("Window · Tool logs", log_tok, GREEN),
        ("Window · Chat history", history_tok, GREEN),
    )
    for label, tok, col in rows:
        row_ratio = tok / float(max(total, 1))
        out.append(f"  {label:<28}", style=TEXT)
        out.append(f"{tok:>6,} tok  ", style=f"bold {col}")
        out.append_text(_overlay_bar(row_ratio, 16, fill_color=col))
        out.append(f"  {row_ratio * 100:>4.1f}%\n", style=DIM)

    out.append("\n")
    hash_prefix = _pinned_hash_prefix(state)
    out.append("Cache Prefix   ", style=MUTED)
    if hash_prefix:
        out.append("IMMUTABLE ✓", style=f"bold {GREEN}")
        out.append(f"  hash {hash_prefix}\n", style=DIM)
    else:
        out.append("belum terkunci", style=MUTED)
        out.append(f"  hash {UNKNOWN}\n", style=DIM)
    out.append("Cache Hit      ", style=MUTED)
    if state.cache_ratio is None:
        out.append(UNKNOWN, style=MUTED)
    else:
        out.append(f"{state.cache_ratio * 100:.1f}%", style=f"bold {GREEN}")
    out.append("  ·  TTL tersisa ", style=DIM)
    out.append(_overlay_ttl(state, now=now), style=f"bold {AMBER}")
    out.append("\n")
    out.append("Status Vault   ", style=MUTED)
    out.append("aktif", style=f"bold {GREEN}")
    out.append("  ·  layer terpisah dari chat stream", style=DIM)
    return out


def render_usage_overlay(
    state: CockpitState, *, now: float | None = None
) -> Text:
    """Render the ``/usage`` CommandOverlayModal body from real state data."""
    out = Text()
    ctx_text, _ratio = _context_status(state)
    out.append("Konteks Kapsul   ", style=MUTED)
    out.append_text(ctx_text)
    out.append("\n")
    out.append("Cache Hit        ", style=MUTED)
    if state.cache_ratio is None:
        out.append(UNKNOWN, style=MUTED)
    else:
        out.append(f"{state.cache_ratio * 100:.1f}%", style=f"bold {GREEN}")
    out.append("  ·  TTL tersisa ", style=DIM)
    out.append(_overlay_ttl(state, now=now), style=f"bold {AMBER}")
    out.append("\n")
    cost_text, cost_style = _status_cost(state)
    out.append("Biaya Sesi       ", style=MUTED)
    out.append(cost_text, style=cost_style)
    out.append("\n")
    out.append("Status Usage     ", style=MUTED)
    out.append(_format_usage_status(state), style=TEXT)
    report = str(state.usage_text or "").strip()
    if report:
        out.append("\n\n")
        out.append("Laporan Usage", style=f"bold {ACCENT}")
        out.append("\n")
        for index, line in enumerate(report.splitlines()):
            if index:
                out.append("\n")
            out.append(line, style=TEXT)
    else:
        out.append("\n\n")
        out.append("Belum ada laporan usage tersimpan.", style=MUTED)
        out.append(
            "\nJalankan /usage [1|7|14|30] untuk laporan lokal.",
            style=DIM,
        )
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
    out.append(f"epoch {epoch}", style=PURPLE)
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


def _turn_status_label(state: CockpitState, turn: int, ok: bool | None) -> tuple[str, str]:
    status = state.turn_status.get(turn, ok)
    if status is True:
        return "√", GREEN
    if status is False:
        return "×", RED
    if state.busy:
        return "...", YELLOW
    return "·", MUTED


def _rail_node_text(entry: RailEntry) -> tuple[str, str]:
    """Return the compact design-style node label and color for a rail entry.

    Returns an empty label for entries that are represented by their more
    specific sibling node (e.g. a generic ``tool`` node next to ``zoom``).
    """
    kind = str(entry.kind or "").strip().lower()
    label = str(entry.label or "").strip()
    detail = " ".join(str(entry.detail or "").split())
    if kind == "tool":
        return "", ""
    if kind == "tool_result":
        if entry.ok is False:
            code = entry.error_code or "error"
            return _clip_text(code, 11), RED
        return "", ""
    if kind == "zoom":
        return "zoom", MUTED
    if kind == "ref":
        marker = label or "[REF:]"
        match = re.match(r"^\[REF:([^\]]+)\]$", marker)
        body = match.group(1) if match else marker
        file_part = body.split("#", 1)[0]
        file_match = re.match(r"^f(\d+)$", file_part)
        if file_match:
            number = file_match.group(1)
            if len(number) < 2:
                number = number.zfill(2)
            return f"REF {number}", BLUE
        display = file_part.strip()
        if "/" in display or "\\" in display:
            display = re.split(r"[/\\]", display)[-1]
        display = display.split(":", 1)[0]
        if "." in display:
            display = display.rsplit(".", 1)[0]
        return f"REF {_clip_text(display or UNKNOWN, 8)}", BLUE
    if kind == "secret":
        marker = label or "[SEC_]"
        match = re.match(r"^\[SEC_(\d+)\]$", marker)
        if match:
            return f"SEC_{match.group(1).zfill(2) if len(match.group(1)) < 2 else match.group(1)}", MAGENTA
        return _clip_text(marker.strip("[]"), 11), MAGENTA
    if kind == "receipt":
        rid = label or UNKNOWN
        match = re.match(r"^RCPT-?0*(\d+)$", rid)
        if match:
            return f"RCPT{match.group(1).zfill(2)}", BLUE
        return _clip_text(rid.replace("-", ""), 10), BLUE
    if kind == "patch":
        return "patch", GREEN
    if kind == "jit":
        match = re.search(r"aktif\s+(\d+)\s*/\s*tersedia\s+(\d+)", detail)
        if match:
            return f"JIT #{match.group(1)}", PURPLE
        return "JIT", PURPLE
    if kind == "epoch":
        return "", ""
    text, style = format_rail_entry(entry)
    return _clip_text(text, 11), style


def _jit_has_no_active_rules(entry: RailEntry) -> bool:
    kind = str(entry.kind or "").strip().lower()
    if kind != "jit":
        return False
    detail = " ".join(str(entry.detail or "").split())
    return re.search(r"aktif\s+0\s*/\s*tersedia", detail) is not None


def render_timeline(state: CockpitState) -> Text:
    """Render the compact hierarchical Delta Rail timeline (design style)."""
    out = Text()
    out.append("TIMELINE", style=f"bold {MUTED}")
    out.append("\n")
    out.append("─" * 14, style=RULE)
    out.append("\n")
    if not state.rail:
        out.append("Belum ada aktivitas.", style=MUTED)
        return out
    raw_entries = list(state.rail[-80:])
    hidden_entries = max(0, len(state.rail) - 80)
    entries = [entry for entry in raw_entries if not _jit_has_no_active_rules(entry)]
    if not entries:
        out.append("Belum ada aktivitas.", style=MUTED)
        return out
    if hidden_entries:
        out.append(f"... {hidden_entries} entri lama tidak ditampilkan\n", style=MUTED)

    sections: list[dict[str, object]] = []
    pending_nodes: list[RailEntry] = []
    active_turn_section: dict[str, object] | None = None
    last_epoch_shown: int = 0

    def append_epoch(epoch_value: int) -> None:
        nonlocal last_epoch_shown, active_turn_section
        if epoch_value > 1 and epoch_value != last_epoch_shown:
            sections.append({"type": "epoch", "epoch": epoch_value})
            last_epoch_shown = epoch_value
            active_turn_section = None

    def new_turn_section(turn: int, *, label: str, ok: bool | None, detail: str, synthetic: bool) -> dict[str, object]:
        nonlocal active_turn_section
        section: dict[str, object] = {
            "type": "turn",
            "turn": turn,
            "label": label,
            "ok": ok,
            "nodes": [],
            "detail": detail,
            "synthetic": synthetic,
        }
        nodes = section["nodes"]
        assert isinstance(nodes, list)
        if pending_nodes:
            nodes.extend(pending_nodes)
            pending_nodes.clear()
        sections.append(section)
        active_turn_section = section
        return section

    for entry in entries:
        kind = str(entry.kind or "").strip().lower()
        entry_epoch = int(entry.epoch or 0)
        entry_turn = int(entry.turn or 0)
        if kind == "epoch":
            append_epoch(entry_epoch or last_epoch_shown)
            continue
        if kind == "turn":
            append_epoch(entry_epoch)
            section = new_turn_section(
                entry_turn,
                label=entry.label or f"T{entry_turn}",
                ok=entry.ok,
                detail=str(entry.detail or ""),
                synthetic=False,
            )
            del section
            continue
        append_epoch(entry_epoch)
        if entry_turn <= 0 and active_turn_section is None and not sections:
            pending_nodes.append(entry)
            continue
        if active_turn_section is None:
            if entry_turn <= 0:
                active_turn_section = new_turn_section(
                    0,
                    label="Sesi",
                    ok=None,
                    detail="",
                    synthetic=True,
                )
            else:
                active_turn_section = new_turn_section(
                    entry_turn,
                    label=f"T{entry_turn}",
                    ok=None,
                    detail="",
                    synthetic=True,
                )
        nodes = active_turn_section["nodes"]
        assert isinstance(nodes, list)
        nodes.append(entry)

    if pending_nodes:
        first_turn = next(
            (section for section in sections if section["type"] == "turn"), None
        )
        if first_turn is not None:
            nodes = first_turn["nodes"]
            assert isinstance(nodes, list)
            first_turn["nodes"] = [*pending_nodes, *nodes]
        else:
            sections.insert(
                0,
                {
                    "type": "turn",
                    "turn": 0,
                    "label": "Sesi",
                    "ok": None,
                    "nodes": list(pending_nodes),
                    "detail": "",
                },
            )

    if not sections:
        out.append("Belum ada aktivitas.", style=MUTED)
        return out

    prev_type: str | None = None
    for section in sections:
        section_type = str(section["type"])
        if section_type == "epoch":
            if prev_type is not None:
                out.append("\n")
            out.append(f"Epoch {section['epoch']}", style=PURPLE)
            out.append("\n")
            out.append("─" * 14, style=RULE)
            out.append("\n")
            prev_type = "epoch"
            continue
        if prev_type is not None and prev_type != "epoch":
            out.append("\n")
        prev_type = "turn"
        turn = int(section.get("turn") or 0)
        label = str(section.get("label") or f"T{turn}")
        nodes = section.get("nodes") or []
        assert isinstance(nodes, list)
        rendered_nodes: list[tuple[str, str]] = []
        for entry in nodes:
            text, style = _rail_node_text(entry)
            if not text:
                continue
            if rendered_nodes and rendered_nodes[-1] == (text, style):
                continue
            rendered_nodes.append((text, style))
        if not rendered_nodes:
            prev_type = None if prev_type == "turn" and not out.plain else prev_type
            continue
        symbol, symbol_style = _turn_status_label(state, turn, section.get("ok"))  # type: ignore[arg-type]
        out.append(f"{label} ", style=f"bold {TEXT}")
        out.append(symbol, style=symbol_style)
        out.append("\n")
        visible = rendered_nodes[:9]
        for index, (text, style) in enumerate(visible):
            connector = "└─ " if index == len(visible) - 1 else "├─ "
            out.append(connector, style=MUTED)
            out.append(text, style=style)
            out.append("\n")
        if len(rendered_nodes) > len(visible):
            out.append(f"   ... +{len(rendered_nodes) - len(visible)}\n", style=MUTED)
    if not state.busy and int(state.turn_counter or 0) > 0:
        next_turn = int(state.turn_counter) + 1
        if out.plain.endswith("\n") and prev_type != "epoch":
            out.append("\n")
        elif not out.plain.endswith("\n"):
            out.append("\n\n")
        out.append(f"T{next_turn} ·", style=MUTED)
        out.append("\n")
        out.append("  ready", style=MUTED)
        out.append("\n")
    if out.plain.endswith("\n"):
        out.rstrip()
    return out


# ---------------------------------------------------------------------------
# Inspector


def normalize_inspector_tab(tab: object) -> str:
    value = str(tab or "").strip().lower()
    for label in INSPECTOR_ALL_TABS:
        if label.lower() == value:
            return label
    if value in _INSPECTOR_TAB_ALIASES:
        return _INSPECTOR_TAB_ALIASES[value]
    return INSPECTOR_TABS[0]


_INSPECTOR_TAB_DISPLAY: dict[str, str] = {
    "Kapsul": "Kapsul",
    "Ledger": "Ledger",
    "Receipts": "Rcpt",
    "Usage": "Usage",
    "Plan": "Plan",
    "Learn": "Learn",
    "Check": "Check",
    "Agent": "Agent",
}


def _inspector_layout(labels: Sequence[str]) -> list[tuple[str, int, int]]:
    layout: list[tuple[str, int, int]] = []
    column = 0
    for index, label in enumerate(labels):
        if index:
            column += 1
        token = _INSPECTOR_TAB_DISPLAY.get(label, label)
        layout.append((label, column, column + len(token)))
        column += len(token)
    return layout


def inspector_tab_layout() -> list[tuple[str, int, int]]:
    """Return ``(label, start_col, end_col)`` for the compact primary tab row."""
    return _inspector_layout(INSPECTOR_TABS)


def inspector_deep_tab_layout() -> list[tuple[str, int, int]]:
    """Return ``(label, start_col, end_col)`` for the compact deep tab row."""
    return _inspector_layout(INSPECTOR_DEEP_TABS)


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


def _render_inspector_tab_row(
    layout: Sequence[tuple[str, int, int]], active: str, *, panel_bg: str
) -> Text:
    line = Text()
    previous_end = 0
    for label, start, end in layout:
        if start > previous_end:
            line.append(" " * (start - previous_end), style=f"on {panel_bg}")
        token = _INSPECTOR_TAB_DISPLAY.get(label, label)
        if label == active:
            line.append(token, style=f"bold {ACCENT} on {ACTIVE_TAB_BG}")
        else:
            line.append(token, style=f"{MUTED} on {panel_bg}")
        previous_end = end
    return line


def _render_inspector_tab_bar(active: str) -> Text:
    return _render_inspector_tab_row(
        inspector_tab_layout(), active, panel_bg=SIDEBAR_BG
    )


def _render_inspector_deep_tab_bar(active: str) -> Text:
    return _render_inspector_tab_row(
        inspector_deep_tab_layout(), active, panel_bg=SIDEBAR_BG
    )


def _parse_layer_tokens(value: str, prefix: str, explicit: int | None) -> int | None:
    if explicit is not None:
        return int(explicit)
    match = re.search(rf"{re.escape(prefix)}\s+([\d.,]+)", str(value or ""))
    if match is None:
        return None
    raw = match.group(1).replace(",", "").replace(".", "")
    try:
        return int(raw)
    except ValueError:
        return None


def _capsule_bar(ratio: float, width: int, style: str, bg: str) -> Text:
    safe = max(0.0, min(1.0, float(ratio)))
    filled = int(round(safe * width))
    if safe > 0 and filled == 0:
        filled = 1
    if filled > width:
        filled = width
    text = Text()
    text.append("█" * filled, style=style)
    text.append("░" * (width - filled), style=bg)
    return text


def _inspector_kapsul(state: CockpitState) -> list[Text]:
    lines: list[Text] = []
    lines.append(Text("ESGL 3-LAYER CAPSULE", style=f"bold {TEXT}"))
    lines.append(Text("─" * 24, style=RULE))
    epoch = _format_epoch(state)
    total = int(state.inspector_total_tokens or 0)
    limit = int(state.context_limit or 0)
    hash_short = _pinned_hash_prefix(state)
    hash_text = hash_short if hash_short else UNKNOWN

    if not state.snapshot_received:
        lines.append(Text("1. Pinned   " + f"hash {hash_text}", style=CYAN))
        lines.append(Text("   sys prefix + schema tool", style=MUTED))
        lines.append(Text(f"   status: {UNKNOWN}", style=MUTED))
        lines.append(Text(""))
        lines.append(Text(f"2. Frozen   epoch #{epoch}", style=PURPLE))
        lines.append(Text("   repo L0 + ledger", style=MUTED))
        lines.append(Text(f"   fence: {UNKNOWN}", style=MUTED))
        lines.append(Text(""))
        lines.append(Text("3. Window   append-only", style=GREEN))
        lines.append(Text("   turn delta + rcpt", style=MUTED))
        lines.append(Text(""))
        lines.append(Text(f"Total: {UNKNOWN} / {_format_tokens(limit) if limit else UNKNOWN}", style=TEXT))
        lines.append(Text("JIT RULES ACTIVE", style=f"bold {TEXT}"))
        lines.append(Text(f"  {UNKNOWN}", style=MUTED))
        return lines

    pinned = _parse_layer_tokens(state.capsule_pinned, "Pinned", state.pinned_tokens)
    frozen = _parse_layer_tokens(state.capsule_frozen, "Frozen", state.frozen_tokens)
    window = _parse_layer_tokens(state.capsule_window, "Window", state.window_tokens)
    pinned_text = format_compact_tokens(pinned) if pinned is not None else UNKNOWN
    frozen_text = format_compact_tokens(frozen) if frozen is not None else UNKNOWN
    window_text = format_compact_tokens(window) if window is not None else UNKNOWN
    fence = int(state.fence_tokens or 0)
    fence_text = format_compact_tokens(fence) if fence > 0 else UNKNOWN
    schema_tokens = state.tool_schema_tokens
    schema_count = state.tool_schema_count
    lines.append(Text(f"1. Pinned   hash {hash_text}", style=CYAN))
    if pinned is not None and schema_tokens is not None:
        # The capsule pinned layer only carries the system prompt + prefix
        # metadata; the request also sends the full JSON tool schemas.  Show
        # the honest sum of what is actually sent, on separate lines so the
        # narrow inspector panel never folds the label.
        pinned_total = int(pinned) + max(0, int(schema_tokens))
        pinned_text = format_compact_tokens(pinned_total)
        lines.append(Text("   sys + tool schema dikirim", style=TEXT))
        count_text = f"{int(schema_count)} schema" if schema_count is not None else "schema"
        lines.append(Text(f"   {count_text} · {pinned_text} tok", style=MUTED))
    elif pinned is not None:
        lines.append(Text("   sys prefix (schema tidak dihitung)", style=TEXT))
        lines.append(Text(f"   {pinned_text} tok", style=MUTED))
    else:
        lines.append(Text("   sys + tool schema dikirim", style=TEXT))
    lines.append(Text("   status: ", style=MUTED))
    lines[-1].append("IMMUTABLE √", style=f"bold {GREEN}")
    lines.append(Text(""))
    lines.append(Text(f"2. Frozen   epoch #{epoch}", style=PURPLE))
    lines.append(Text(f"   repo L0 + ledger  {frozen_text} tok", style=TEXT))
    lines.append(Text(f"   fence: {fence_text} tok", style=MUTED))
    lines.append(Text(""))
    lines.append(Text("3. Window   append-only", style=GREEN))
    lines.append(Text(f"   turn delta + rcpt  {window_text} tok", style=TEXT))
    lines.append(Text(""))

    total_text = format_compact_tokens(total)
    limit_text = format_compact_tokens(limit) if limit > 0 else UNKNOWN
    ratio = (total / float(limit)) if limit > 0 else 0.0
    pct = f"{max(0.0, ratio) * 100:.0f}%" if limit > 0 else UNKNOWN
    total_line = Text("Total: ", style=MUTED)
    total_line.append(f"{total_text} / {limit_text} ({pct})", style=f"bold {TEXT}")
    lines.append(total_line)
    if limit > 0:
        lines.append(_capsule_bar(ratio, 24, f"bold {CYAN}", PURPLE))
    lines.append(Text(""))

    active_count = state.jit_active_count
    available_count = state.jit_available_count
    if active_count is not None and available_count is not None:
        header = f"JIT RULES ACTIVE ({active_count}/{available_count})"
    elif state.jit_rules:
        header = f"JIT RULES ACTIVE ({UNKNOWN})"
    else:
        header = "JIT RULES ACTIVE"
    lines.append(Text(header, style=f"bold {TEXT}"))
    lines.append(Text("─" * 24, style=RULE))
    cards = state.jit_cards or [
        rule.strip()
        for rule in state.jit_rules[1:]
        if rule.strip() and not rule.strip().startswith("(")
    ]
    if state.jit_details:
        for rule in state.jit_details[:12]:
            marker = "• " if rule.active else "· "
            style = YELLOW if rule.active else MUTED
            suffix = f" ({rule.risk_level})" if rule.risk_level else ""
            lines.append(Text(f"{marker}{rule.card_id}{suffix}", style=style))
        if not state.jit_details:
            lines.append(Text(f"  {UNKNOWN}", style=MUTED))
    elif cards:
        for index, card in enumerate(cards[:6]):
            lines.append(Text(f"• {card}", style=YELLOW if index == 0 else PURPLE))
    elif state.jit_rules and active_count == 0:
        lines.append(Text(f"  {state.jit_rules[0]}", style=MUTED))
    else:
        lines.append(Text(f"  {UNKNOWN}", style=MUTED))

    lines.append(Text(""))
    budget_header = Text("BUDGET", style=f"bold {MUTED}")
    if state.budget_lines:
        budget_header.append("  " + " · ".join(state.budget_lines[:3]), style=MUTED)
    lines.append(budget_header)
    if state.snapshot_received:
        ledger_count = len(state.file_ledger)
        ledger_line = Text("FILE LEDGER   ", style=f"bold {MUTED}")
        ledger_line.append(
            f"{ledger_count} file" if ledger_count else "kosong",
            style=CYAN if ledger_count else MUTED,
        )
        for row in state.file_ledger[:2]:
            ledger_line.append(
                f"   {row.path} {row.zoom_level or UNKNOWN}·{row.visible_ranges or UNKNOWN}",
                style=MUTED,
            )
        lines.append(ledger_line)
        receipts_line = Text("RECEIPTS      ", style=f"bold {MUTED}")
        receipts_line.append(
            f"{len(state.receipts)} receipt" if state.receipts else "kosong",
            style=MAGENTA if state.receipts else MUTED,
        )
        lines.append(receipts_line)
        vault_line = Text("TOKEN VAULT   ", style=f"bold {MUTED}")
        if state.secret_handles:
            handles = ", ".join(state.secret_handles[:6])
            vault_line.append(f"{len(state.secret_handles)} handle ({handles})", style=MAGENTA)
        else:
            vault_line.append("belum ada handle rahasia", style=MUTED)
        lines.append(vault_line)
    return lines


def _inspector_ledger(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("FILE LEDGER", style=f"bold {TEXT}")]
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("File Ledger (read-only)", style=f"bold {TEAL}"))
    if not state.file_ledger:
        lines.append(Text("  (kosong)", style=MUTED))
    for row in state.file_ledger[:20]:
        level = row.zoom_level or UNKNOWN
        ranges = row.visible_ranges or UNKNOWN
        lines.append(Text(f"  {row.path}", style=TEXT))
        lines.append(Text(f"    zoom {level} | visible {ranges}", style=MUTED))
        meta: list[str] = []
        if row.file_id:
            meta.append(f"id {row.file_id}")
        if row.hash_short:
            meta.append(f"sha {row.hash_short[:8]}")
        if row.last_seen_epoch:
            meta.append(f"epoch {row.last_seen_epoch}")
        if meta:
            lines.append(Text("    " + " | ".join(meta), style=MUTED))
        if row.rehydrate_count or not row.in_active_context:
            status = f"rehydrate {row.rehydrate_count}"
            if not row.in_active_context:
                status += " | tidak di konteks aktif"
            lines.append(Text(f"    {status}", style=MUTED))
    lines.append(Text(""))
    lines.append(Text("REHYDRATE / REF", style=f"bold {TEXT}"))
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("REF detail (read-only)", style=f"bold {TEAL}"))
    if not state.ref_details:
        lines.append(Text("  (belum ada ref)", style=MUTED))
        return lines
    for ref in state.ref_details[:20]:
        lines.append(Text(f"  [{ref.file_id}] {ref.path}", style=TEAL))
        lines.append(
            Text(
                f"    visible {ref.visible_ranges or UNKNOWN} | "
                f"rehydrate {ref.rehydrate_count}",
                style=MUTED,
            )
        )
        extra: list[str] = []
        if ref.hash_short:
            extra.append(f"sha {ref.hash_short[:8]}")
        if ref.last_seen_epoch:
            extra.append(f"epoch {ref.last_seen_epoch}")
        if ref.promote_pending:
            extra.append("promote pending")
        if extra:
            lines.append(Text("    " + " | ".join(extra), style=MUTED))
    return lines


def _inspector_receipts(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("RECEIPTS", style=f"bold {TEXT}")]
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("Receipts (read-only)", style=f"bold {TEAL}"))
    receipts = state.receipts
    if not receipts:
        derived = [f"{entry.label} {entry.detail}".strip() for entry in state.rail if entry.kind == "receipt"]
        receipts = list(reversed(derived))
    if receipts:
        for receipt in receipts[:30]:
            for index, part in enumerate(str(receipt).splitlines() or [""]):
                lines.append(Text(f"  {part}", style=MAGENTA if index == 0 else MUTED))
    elif not state.receipt_details:
        lines.append(Text("  (kosong)", style=MUTED))
    if state.receipt_details:
        lines.append(Text(""))
        lines.append(Text("RECEIPT DETAIL", style=f"bold {TEXT}"))
        lines.append(Text("─" * 24, style=RULE))
        for item in state.receipt_details[:10]:
            lines.append(Text(f"  {item.header}", style=f"bold {MAGENTA}"))
            pointer_lines = item.pointer.splitlines() or [""]
            for index, part in enumerate(pointer_lines[:6]):
                lines.append(Text(f"    {part}", style=TEXT if index == 0 else MUTED))
            if item.command:
                lines.append(Text(f"    cmd: {item.command}", style=MUTED))
            meta = " · ".join(
                part for part in (item.bytes_info, item.created_at) if part
            )
            if meta:
                lines.append(Text(f"    {meta}", style=MUTED))
            if item.top_error:
                lines.append(Text(f"    top_err: {item.top_error}", style=RED))
            if item.artifact_preview:
                lines.append(Text("    preview:", style=f"bold {BLUE}"))
                for part in item.artifact_preview.splitlines()[:10]:
                    lines.append(Text(f"      {part}", style=TEXT))
            lines.append(Text(""))
    return lines


def _inspector_usage(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("USAGE", style=f"bold {TEXT}")]
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("Usage (read-only)", style=f"bold {TEAL}"))
    lines.append(
        Text(
            f"Konteks: {_format_tokens(state.context_tokens)} | "
            f"{_format_cache(state)} | {_format_cost(state)} | usage: {_format_usage_status(state)}",
            style=TEXT,
        )
    )
    from delta_harness import cache_ttl

    ttl_detail = cache_ttl.format_cache_ttl_detail(
        status=str(getattr(state, "cache_status", "unknown") or "unknown"),
        ttl_seconds=getattr(state, "cache_ttl_seconds", None),
        expires_at=getattr(state, "cache_expires_at", None),
        label=getattr(state, "cache_ttl_label", None) or None,
        api=getattr(state, "cache_ttl_api", None) or None,
    )
    if ttl_detail and not ttl_detail.endswith("tidak diketahui"):
        lines.append(Text(ttl_detail, style=MUTED))
    if state.budget_lines:
        for entry in state.budget_lines[:10]:
            lines.append(Text(f"  {entry}", style=MUTED))
    if state.usage_text:
        lines.append(Text("Laporan terakhir:", style=f"bold {BLUE}"))
        for entry in state.usage_text.splitlines()[:60]:
            lines.append(Text(f"  {entry}", style=TEXT))
    else:
        lines.append(Text(f"  Usage: {UNKNOWN}", style=MUTED))
    return lines


def _inspector_plan(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("PLAN ARTIFACT", style=f"bold {TEXT}")]
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("Plan (read-only)", style=f"bold {TEAL}"))
    if not state.plan_id:
        lines.append(Text("  (belum ada rencana)", style=MUTED))
    else:
        lines.append(
            Text(
                f"  {state.plan_id} v{int(state.plan_version)} · "
                f"{state.plan_status or UNKNOWN}",
                style=f"bold {PURPLE}",
            )
        )
        if state.plan_awaiting_approval:
            lines.append(Text("    menunggu approval", style=YELLOW))
        if state.plan_target_files:
            lines.append(
                Text(
                    "    target: " + ", ".join(state.plan_target_files),
                    style=MUTED,
                )
            )
        if state.plan_token_estimate:
            lines.append(
                Text(
                    f"    est. {format_compact_tokens(int(state.plan_token_estimate))} tok",
                    style=MUTED,
                )
            )
        for raw in state.plan_markdown.splitlines()[:80]:
            lines.append(Text(f"    {raw}", style=TEXT))
    lines.append(Text(""))
    lines.append(Text("RIWAYAT PLAN", style=f"bold {TEXT}"))
    lines.append(Text("─" * 24, style=RULE))
    if not state.plan_history:
        lines.append(Text("  (belum ada riwayat)", style=MUTED))
    for row in state.plan_history[:20]:
        lines.append(
            Text(
                f"  {row.plan_id} v{int(row.version)} · {row.status}",
                style=PURPLE,
            )
        )
        detail = " · ".join(part for part in (row.targets, row.updated_at) if part)
        if detail:
            lines.append(Text(f"    {detail}", style=MUTED))
        if row.feedback:
            for raw in row.feedback.splitlines()[:4]:
                lines.append(Text(f"    feedback: {raw}", style=MUTED))
    return lines


def _inspector_learn(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("LEARNINGS", style=f"bold {TEXT}")]
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("AGENT_LEARNINGS (read-only)", style=f"bold {TEAL}"))
    if not state.learnings:
        lines.append(Text("  (belum ada learning)", style=MUTED))
        return lines
    for row in state.learnings[:30]:
        lines.append(
            Text(
                f"  {row.learning_id} [{row.category}] {row.status} "
                f"hits={int(row.hits)}",
                style=PURPLE,
            )
        )
        if row.rule_line:
            for raw in row.rule_line.splitlines()[:4]:
                lines.append(Text(f"    {raw}", style=TEXT))
    return lines


def _inspector_check(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("CHECKPOINT", style=f"bold {TEXT}")]
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("AGENTS_CHECKPOINT.md (read-only)", style=f"bold {TEAL}"))
    if state.checkpoint_meta:
        lines.append(Text(f"  {state.checkpoint_meta}", style=MUTED))
    if not state.checkpoint_lines:
        lines.append(Text("  (belum ada checkpoint)", style=MUTED))
        return lines
    for raw in state.checkpoint_lines[:60]:
        lines.append(Text(f"  {raw}", style=TEXT))
    return lines


def _inspector_agent(state: CockpitState) -> list[Text]:
    lines: list[Text] = [Text("SUBAGENT", style=f"bold {TEXT}")]
    lines.append(Text("─" * 24, style=RULE))
    lines.append(Text("agent_tasks / /explore (read-only)", style=f"bold {TEAL}"))
    if not state.subagents:
        lines.append(Text("  (belum ada subagent)", style=MUTED))
        return lines
    for row in state.subagents[:20]:
        lines.append(
            Text(
                f"  {row.task_id} · {row.agent}/{row.mode} · {row.status}",
                style=PURPLE,
            )
        )
        if row.summary:
            for raw in row.summary.splitlines()[:4]:
                lines.append(Text(f"    {raw}", style=TEXT))
    return lines


def render_inspector_body(state: CockpitState, active_tab: str = "Kapsul") -> Text:
    """Render only the active inspector body (no plain-text tab strip)."""
    active = normalize_inspector_tab(active_tab)
    if active == "Kapsul":
        lines = _inspector_kapsul(state)
    elif active == "Ledger":
        lines = _inspector_ledger(state)
    elif active == "Receipts":
        lines = _inspector_receipts(state)
    elif active == "Usage":
        lines = _inspector_usage(state)
    elif active == "Plan":
        lines = _inspector_plan(state)
    elif active == "Learn":
        lines = _inspector_learn(state)
    elif active == "Check":
        lines = _inspector_check(state)
    else:
        lines = _inspector_agent(state)
    # Drop long ASCII dividers from the visual body; spacing is enough in the
    # calm TUI and keeps BUDGET visible without scrolling at 30 rows.
    compact = [
        line
        for line in lines
        if str(line.plain).strip() and set(str(line.plain).strip()) != {"─"}
    ]
    out = Text()
    for index, line in enumerate(compact):
        if index:
            out.append("\n")
        out.append_text(line)
    return out


def render_inspector(state: CockpitState, active_tab: str = "Kapsul") -> Text:
    active = normalize_inspector_tab(active_tab)
    out = Text("DELTA INSPECTOR", style=f"bold {CYAN}")
    out.append("\n")
    out.append_text(_render_inspector_tab_bar(active))
    out.append("\n")
    out.append_text(_render_inspector_deep_tab_bar(active))
    out.append("\n")
    out.append("─ read-only " + "─" * 13, style=RULE)
    out.append("\n")
    if active == "Kapsul":
        lines = _inspector_kapsul(state)
    elif active == "Ledger":
        lines = _inspector_ledger(state)
    elif active == "Receipts":
        lines = _inspector_receipts(state)
    elif active == "Usage":
        lines = _inspector_usage(state)
    elif active == "Plan":
        lines = _inspector_plan(state)
    elif active == "Learn":
        lines = _inspector_learn(state)
    elif active == "Check":
        lines = _inspector_check(state)
    else:
        lines = _inspector_agent(state)
    for index, line in enumerate(lines):
        if index:
            out.append("\n")
        out.append_text(line)
    return out


# ---------------------------------------------------------------------------
# Transcript blocks


def render_user_block(text: str) -> Text:
    out = Text()
    out.append("You › ", style=f"bold {CYAN}")
    out.append(str(text or ""), style=f"bold {TEXT}")
    return out


def render_user_card(text: str) -> Block:
    """Render a user message as the design-style full-width card."""
    return Block(
        render_user_block(text),
        accent=CYAN,
        bg=USER_BG,
        bar=2,
        gap_before=True,
    )


_INLINE_RE = re.compile(
    r"(\*\*.+?\*\*|__.+?__|`[^`\n]+`|\*[^*\n]+\*|_[^_\n]+_|\[[^\]\n]+\]\([^)\n]+\))"
)

_CODE_SPAN_RE = re.compile(
    r"(`[^`\n]+`|\*\*.+?\*\*|__.+?__|\*[^*\n]+\*|_[^_\n]+_|\[[^\]\n]+\]\([^)\n]+\)|\[(?:REF|SEC_|RCPT)[^\]]*\]|\b[A-Za-z_][\w./-]*\.(?:py|js|ts|tsx|jsx|json|md|txt|toml|yml|yaml|sql|ps1)\b|\b(?:pytest|git|uv|python|npm|node|rg)\b(?:\s+[^\s`]+)*)"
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
            out.append(token[1:-1], style=f"bold {CYAN}")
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


def _append_rich_inline(out: Text, text: str, *, base_style: str = TEXT) -> None:
    """Inline Markdown plus design-style highlights (code paths, refs)."""
    position = 0
    for match in _CODE_SPAN_RE.finditer(text):
        if match.start() > position:
            _append_inline(out, text[position : match.start()], base_style=base_style)
        token = match.group(0)
        if token.startswith("`") and token.endswith("`") and len(token) > 2:
            out.append(token[1:-1], style=f"bold {CYAN}")
        elif token.startswith("[") and token.endswith("]") and "(" not in token:
            lowered = token.upper()
            if lowered.startswith("[REF"):
                out.append(token, style=f"bold {BLUE}")
            elif lowered.startswith("[SEC_"):
                out.append(token, style=f"bold {MAGENTA}")
            else:
                out.append(token, style=f"bold {MAGENTA}")
        elif token.startswith("["):
            _append_inline(out, token, base_style=base_style)
        elif token.startswith(("**", "__", "*", "_")):
            _append_inline(out, token, base_style=base_style)
        else:
            out.append(token, style=CYAN)
        position = match.end()
    if position < len(text):
        _append_inline(out, text[position:], base_style=base_style)


def _assistant_header(out: Text, *, state: CockpitState | None = None, note: str = "") -> None:
    out.append("Assistant", style=f"bold {TEXT}")
    if state is None and not note:
        return
    turn = int(state.turn_counter or 0) if state is not None else 0
    model = _format_model(state) if state is not None else ""
    meta_parts = []
    if model:
        meta_parts.append(model)
    if turn > 0:
        meta_parts.append(f"T{turn}")
    if note:
        meta_parts.append(note)
    if meta_parts:
        out.append("  " + " · ".join(meta_parts), style=MUTED)


def render_assistant_markdown(text: str, state: CockpitState | None = None) -> Text:
    """Render an assistant answer as safe Markdown-like Rich text.

    The renderer never parses Rich markup and never drops literal bracket
    sequences such as ``[bold red]not markup[/bold red]``.
    """
    out = Text()
    _assistant_header(out, state=state)
    source = str(text or "")
    lines = source.splitlines() or [""]
    in_code = False
    code_buffer: list[str] = []
    code_label = "kode"
    for raw in lines:
        stripped = raw.strip()
        fence = re.match(r"^\s*```(.*)$", raw)
        if fence is not None:
            if not in_code:
                in_code = True
                code_label = fence.group(1).strip() or "kode"
                code_buffer = []
            else:
                in_code = False
                out.append("\n")
                out.append("  " + "─" * 4, style=MUTED)
                out.append(f" {code_label} ", style=f"bold {MUTED}")
                out.append("─" * 3, style=MUTED)
                for code_line in code_buffer:
                    out.append("\n  ")
                    out.append(code_line, style=f"{TEXT}")
                out.append("\n  ")
                out.append("─" * 8, style=MUTED)
            continue
        if in_code:
            code_buffer.append(raw)
            continue
        out.append("\n")
        heading = re.match(r"^\s*(#{1,6})\s+(.*)$", raw)
        if heading is not None:
            level = len(heading.group(1))
            style = f"bold {CYAN}" if level <= 2 else f"bold {TEAL}"
            _append_rich_inline(out, heading.group(2), base_style=style)
            continue
        bullet = re.match(r"^(\s*)[-*+]\s+(.*)$", raw)
        if bullet is not None:
            out.append(f"{'  ' * (len(bullet.group(1)) // 2)}• ", style=PURPLE)
            _append_rich_inline(out, bullet.group(2))
            continue
        numbered = re.match(r"^(\s*\d+\.)\s+(.*)$", raw)
        if numbered is not None:
            out.append(f"{numbered.group(1)} ", style=YELLOW)
            _append_rich_inline(out, numbered.group(2))
            continue
        quote = re.match(r"^\s*>\s?(.*)$", raw)
        if quote is not None:
            out.append("▌ ", style=f"bold {MUTED}")
            _append_rich_inline(out, quote.group(1), base_style=f"italic {TEXT}")
            continue
        if re.fullmatch(r"\s*(-{3,}|\*{3,}|_{3,})\s*", raw):
            out.append("─" * 20, style=MUTED)
            continue
        if not stripped:
            out.append("")
            continue
        _append_rich_inline(out, raw)
    if in_code and code_buffer:
        out.append("\n  " + "─" * 4 + f" {code_label} " + "─" * 3, style=MUTED)
        for code_line in code_buffer:
            out.append("\n  ")
            out.append(code_line, style=TEXT)
    return out


def render_stream_live(text: str, state: CockpitState | None = None) -> Text:
    value = str(text or "")
    out = Text()
    _assistant_header(out, state=state)
    if value:
        out.append("\n")
        _append_rich_inline(out, value)
    return out


def _format_tool_arguments(tool_name: str, arguments: str) -> str:
    """Render arguments like the design: positional values in quotes."""
    payload = _parse_json_object(arguments)
    if payload is None:
        return str(arguments or "")
    if tool_name == "read_zoom":
        path = payload.get("path")
        level = payload.get("level")
        values = [f'{path}' if path not in (None, "") else ""]
        values = [value for value in values if value]
        if level not in (None, ""):
            values.append(f"level={level}")
        symbol = payload.get("symbol") or payload.get("symbol_name")
        if symbol not in (None, ""):
            values.append(f"symbol={symbol}")
        return ", ".join(values)
    if tool_name == "patch_symbol":
        values = [payload.get("path"), payload.get("symbol_name") or payload.get("symbol")]
        cleaned = [str(v) for v in values if v not in (None, "")]
        return ", ".join(cleaned)
    if tool_name == "shell":
        command = payload.get("command")
        return f"cmd:{command}" if command not in (None, "") else ""
    if tool_name in {"write_file", "replace_text", "read_file"}:
        path = payload.get("path")
        return str(path) if path not in (None, "") else ""
    if tool_name == "ripgrep":
        pattern = payload.get("pattern") or ""
        path = payload.get("path") or ""
        parts = []
        if pattern:
            parts.append(f"{pattern}")
        if path:
            parts.append(f"{path}")
        return ", ".join(parts)
    # Generic fallback: quoted values, truncated.
    parts = []
    for key, value in payload.items():
        if key in {"content", "new_text", "new_code_or_diff"}:
            parts.append(f'"{key}":...')
            continue
        rendered = json.dumps(value, ensure_ascii=False)
        parts.append(f'"{key}":{rendered}')
    return ", ".join(parts)


def _header_suffix(text: str, tool_name: str) -> str:
    """Extract zoom header metadata: ``L1 path (N lines)``."""
    del tool_name
    lines = str(text or "").splitlines()
    if not lines:
        return ""
    first = lines[0].strip()
    match = re.match(r"^(L[0-3])\s+(.*?)\s*\((\d+)\s+lines?\)$", first)
    if match:
        return match.group(1)
    match = re.match(r"^(L[0-3])\s+", first)
    if match:
        return match.group(1)
    return ""


def _ref_marker_from_result(result_text: str) -> str:
    """Find a ``[REF:...]`` marker returned by a read/patch tool."""
    match = re.search(r"\[REF:[^\]]+\]", str(result_text or ""))
    return match.group(0) if match else ""


def _token_meta(text: str, token_estimate: int | None) -> str:
    if token_estimate is None:
        value = max(1, len(str(text or "")) // 4)
    else:
        value = max(0, int(token_estimate))
    if value <= 0:
        return ""
    return f"{format_compact_tokens(value)} tok"


def render_tool_card(
    tool_name: str,
    arguments: str,
    result_text: str = "",
    *,
    ok: bool = True,
    error_code: str = "",
    finished: bool = True,
    token_estimate: int | None = None,
) -> Block:
    """Render one tool call/result as the compact design-style card."""
    tool = tool_name or UNKNOWN
    args_text = _format_tool_arguments(tool, arguments)
    ref_marker = _ref_marker_from_result(result_text)
    tok_text = _token_meta(result_text, token_estimate)
    line = Text()
    if not finished:
        line.append("● ", style=f"bold {CYAN}")
        line.append(tool, style=f"bold {CYAN}")
        line.append(f" ({args_text})", style=TEXT)
        return Block(line, accent=CYAN, bg=TOOL_BG, bar=2, gap_before=True)

    if tool == "read_zoom" and ok:
        line.append("● ", style=f"bold {GREEN}")
        line.append(tool, style=f"bold {GREEN}")
        line.append(f" ({args_text})", style=TEXT)
        if tok_text:
            line.append(f"  {tok_text}", style=f"bold {GREEN}")
        if ref_marker:
            line.append(f"   {ref_marker}", style=f"bold {BLUE}")
        return Block(line, accent=GREEN, bg=TOOL_BG, bar=2, gap_before=True)

    if tool == "patch_symbol" and ok:
        line.append("● ", style=f"bold {GREEN}")
        line.append(tool, style=f"bold {GREEN}")
        line.append(f" ({args_text})", style=TEXT)
        line.append("  AST ok", style=f"bold {GREEN}")
        if tok_text:
            line.append(f"  ·  {tok_text}", style=f"bold {GREEN}")
        result_lines = str(result_text or "").splitlines()
        status = result_lines[0].strip() if result_lines else ""
        if status and not status.startswith("patched "):
            line.append(f" · {_clip_text(status, 80)}", style=TEXT)
        if extract_diff_lines(result_text):
            line.append("\noutput", style=f"bold {GREEN}")
        return Block(line, accent=GREEN, bg=TOOL_BG, bar=2, gap_before=True)

    if tool in PATCH_TOOLS and ok:
        result_lines = str(result_text or "").splitlines()
        header = result_lines[0].strip() if result_lines else ""
        line.append("● ", style=f"bold {GREEN}")
        line.append(tool, style=f"bold {GREEN}")
        line.append(f" ({args_text})", style=TEXT)
        if header:
            line.append(f"  {_clip_text(header, 90)}", style=TEXT)
        if tok_text:
            line.append(f"  {tok_text}", style=f"bold {GREEN}")
        return Block(line, accent=GREEN, bg=TOOL_BG, bar=2, gap_before=True)

    if ok:
        line.append("● ", style=f"bold {GREEN}")
        line.append(tool, style=f"bold {GREEN}")
        line.append(f" ({args_text})", style=TEXT)
        body = _preview_lines(str(result_text or ""), limit=8, chars=900)
        body_lines = body.splitlines()
        if body_lines:
            first, _, rest = body.partition("\n")
            line.append(f"  {_clip_text(first, 120)}", style=MUTED)
            if rest:
                for raw in rest.splitlines():
                    line.append("\n  ")
                    line.append(_clip_text(raw.rstrip(), 160), style=MUTED)
        return Block(line, accent=GREEN, bg=TOOL_BG, bar=2, gap_before=True)

    code, message = parse_tool_error(result_text)
    code = error_code or code or "tool_error"
    line.append("● ", style=f"bold {RED}")
    line.append(tool, style=f"bold {RED}")
    line.append(f" ({args_text})", style=TEXT)
    line.append(f"  {code}", style=f"bold {RED}")
    if code == "path_denied":
        line.append(
            "\n  Path ditolak: path berada di luar workspace atau dilindungi oleh path guard (path_denied).",
            style=RED,
        )
    elif code == "confirmation_denied":
        line.append(
            "\n  Konfirmasi ditolak: tool tidak dijalankan (confirmation_denied).",
            style=RED,
        )
    if message:
        preview = _preview_lines(message, limit=6, chars=700)
        for raw in preview.splitlines():
            line.append("\n  ")
            line.append(raw, style=TEXT)
    elif result_text:
        for raw in _preview_lines(result_text, limit=6, chars=700).splitlines():
            line.append("\n  ")
            line.append(raw, style=TEXT)
    return Block(line, accent=RED, bg=TOOL_BG, bar=2, gap_before=True)


def render_tool_call_block(tool_name: str, arguments: str) -> Text:
    payload = _parse_json_object(arguments)
    out = Text()
    out.append(f"{tool_name or UNKNOWN}", style=f"bold {CYAN}")
    normalized = _format_tool_arguments(tool_name, arguments)
    out.append(f" ({normalized})", style=TEXT)
    if payload is None and arguments:
        out.append(f" {arguments}", style=TEXT)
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


def render_diff_block_text(text: str, tool_name: str = "") -> Text:
    lines = extract_diff_lines(text)
    out = Text()
    for line in lines:
        if out.plain:
            out.append("\n")
        if line.startswith("+"):
            out.append(line, style=GREEN)
        elif line.startswith("-"):
            out.append(line, style=RED)
        elif line.startswith("@@"):
            out.append(line, style=CYAN)
        else:
            out.append(line, style=MUTED)
    return out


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


def render_diff_card(text: str) -> Block | None:
    lines = extract_diff_lines(text)
    if not lines:
        return None
    body = Text()
    for index, line in enumerate(lines[:40]):
        if index:
            body.append("\n")
        if line.startswith("+"):
            body.append("+ ", style=GREEN)
            body.append(line[1:].lstrip(), style=GREEN)
        elif line.startswith("-"):
            body.append("- ", style=RED)
            body.append(line[1:].lstrip(), style=RED)
        elif line.startswith("@@"):
            body.append(line, style=CYAN)
        else:
            body.append(line, style=MUTED)
    if len(lines) > 40:
        body.append(f"\n... +{len(lines) - 40} baris diff", style=MUTED)
    return Block(body, accent=BLUE, bg=DIFF_BG, bar=1, gap_before=True)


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


def render_tool_chip(
    tool_name: str,
    arguments: str,
    result_text: str = "",
    *,
    ok: bool = True,
    error_code: str = "",
    finished: bool = True,
    token_estimate: int | None = None,
) -> Block:
    """Compact single-line, clickable tool chip for the calm transcript."""
    tool = tool_name or UNKNOWN
    args_text = _format_tool_arguments(tool, arguments)
    ref_marker = _ref_marker_from_result(result_text)
    tok_text = _token_meta(result_text, token_estimate)
    line = Text()
    line.append("▸ ", style=f"bold {ACCENT}")
    if not finished:
        line.append("● ", style=f"bold {CYAN}")
        line.append(tool, style=f"bold {CYAN}")
        line.append(f" ({args_text})", style=TEXT)
        line.append("  ›", style=DIM)
        return Block(line, accent=CYAN, bg=TOOL_BG, bar=1, gap_before=True)

    if ok:
        color = GREEN
        line.append("● ", style=f"bold {color}")
        line.append(tool, style=f"bold {color}")
        line.append(f" ({args_text})", style=TEXT)
        if tool == "patch_symbol":
            line.append("  AST ok", style=f"bold {GREEN}")
            added, removed = diff_stats(result_text)
            if added or removed:
                line.append(f"  ·  +{added} -{removed}", style=MUTED)
        elif tool in PATCH_TOOLS:
            result_lines = str(result_text or "").splitlines()
            header = result_lines[0].strip() if result_lines else ""
            if header:
                line.append(f"  {_clip_text(header, 64)}", style=MUTED)
        elif tool == "read_zoom":
            pass
        else:
            first = str(result_text or "").strip().splitlines()
            if first:
                line.append(f"  {_clip_text(first[0], 72)}", style=MUTED)
        if tok_text:
            line.append(f"  {tok_text}", style=f"bold {GREEN}")
        if ref_marker:
            line.append(f"  {ref_marker}", style=f"bold {BLUE}")
        line.append("  ›", style=DIM)
        return Block(line, accent=color, bg=TOOL_BG, bar=1, gap_before=True)

    code, message = parse_tool_error(result_text)
    code = error_code or code or "tool_error"
    line.append("● ", style=f"bold {RED}")
    line.append(tool, style=f"bold {RED}")
    line.append(f" ({args_text})", style=TEXT)
    line.append(f"  {code}", style=f"bold {RED}")
    if code == "path_denied":
        line.append("  ·  Path ditolak", style=RED)
    elif code == "confirmation_denied":
        line.append("  ·  Konfirmasi ditolak", style=RED)
    elif message:
        line.append(f"  ·  {_clip_text(message.splitlines()[0], 72)}", style=TEXT)
    line.append("  ›", style=DIM)
    return Block(line, accent=RED, bg=TOOL_BG, bar=1, gap_before=True)


def render_receipt_chip(
    receipt_id: str, pointer: str, tool_name: str = ""
) -> Block:
    """Compact single-line, clickable receipt chip for the calm transcript."""
    info = _parse_receipt_pointer(pointer)
    rid = receipt_id or info["receipt_id"] or "RCPT-??"
    tool = tool_name or info["tool"] or ""
    cmd = info["cmd"]
    if cmd and tool and cmd.startswith(tool + ":"):
        cmd = cmd[len(tool) + 1 :].strip()
    exit_code = info["exit"]
    line = Text()
    line.append("▸ ", style=f"bold {ACCENT}")
    line.append("► ", style=f"bold {BLUE}")
    line.append(f"[{rid}]", style=f"bold {BLUE}")
    if tool:
        line.append(f" {tool}", style=f"bold {BLUE}")
    if cmd:
        line.append(f" {_clip_text(cmd, 54)}", style=TEXT)
    if exit_code:
        exit_style = GREEN if exit_code.strip() in {"0", "n/a"} else RED
        line.append(f"  exit:{exit_code}", style=f"bold {exit_style}")
    summary_text = info["summary"].strip()
    if summary_text and not summary_text.startswith("("):
        summary_text = f"({summary_text})"
    if summary_text:
        line.append(f"  {_clip_text(summary_text, 48)}", style=MUTED)
    bytes_text, pct_text = _format_bytes_savings(info["raw"], info["compiled"])
    if pct_text:
        line.append(f"  {pct_text}", style=f"bold {GREEN}")
    line.append("  ›", style=DIM)
    return Block(line, accent=BLUE, bg=RECEIPT_BG, bar=1, gap_before=True)


def render_tool_detail(
    tool_name: str,
    arguments: str,
    result_text: str = "",
    *,
    ok: bool = True,
    error_code: str = "",
    token_estimate: int | None = None,
) -> Text:
    """Full click-to-expand tool detail body for the chip modal."""
    tool = tool_name or UNKNOWN
    out = Text()
    out.append("TOOL  ", style=f"bold {ACCENT}")
    out.append(tool, style=f"bold {TEXT}")
    out.append("  ·  ", style=DIM)
    out.append("ok" if ok else "error", style=f"bold {GREEN if ok else RED}")
    tok_text = _token_meta(result_text, token_estimate)
    if tok_text:
        out.append(f"  ·  {tok_text}", style=MUTED)
    out.append("\n\n")
    out.append("Argumen", style=f"bold {CYAN}")
    out.append("\n")
    out.append(str(arguments or "(kosong)"), style=TEXT)
    out.append("\n\n")
    if not ok:
        code, message = parse_tool_error(result_text)
        out.append("Error", style=f"bold {RED}")
        out.append(f"  {error_code or code or 'tool_error'}", style=f"bold {RED}")
        if code == "path_denied":
            out.append(
                "\nPath ditolak: path berada di luar workspace atau dilindungi path guard.",
                style=RED,
            )
        elif code == "confirmation_denied":
            out.append(
                "\nKonfirmasi ditolak: tool tidak dijalankan.",
                style=RED,
            )
        body = message or str(result_text or "")
        if body:
            out.append("\n\n")
            out.append(body, style=TEXT)
        return out
    body = str(result_text or "")
    diff_lines = extract_diff_lines(body)
    if diff_lines:
        added, removed = diff_stats(body)
        out.append(f"Diff (+{added} -{removed})", style=f"bold {MAGENTA}")
        out.append("\n")
        for line in diff_lines:
            if line.startswith("+"):
                out.append("+ " + line[1:].lstrip(), style=GREEN)
            elif line.startswith("-"):
                out.append("- " + line[1:].lstrip(), style=RED)
            elif line.startswith("@@"):
                out.append(line, style=CYAN)
            else:
                out.append(line, style=MUTED)
            out.append("\n")
        stripped = [
            line
            for line in body.splitlines()
            if not line.startswith(("+", "-", "@@", PATCH_DIFF_PREFIX))
        ]
        body = "\n".join(stripped).strip()
        if body:
            out.append("\n")
    out.append("Output", style=f"bold {CYAN}")
    out.append("\n")
    out.append(body if body else "(tidak ada output)", style=TEXT)
    return out


def render_receipt_detail(
    receipt_id: str,
    pointer: str,
    tool_name: str = "",
    *,
    details: Any | None = None,
) -> Text:
    """Full click-to-expand receipt detail body for the chip modal."""
    info = _parse_receipt_pointer(pointer)
    rid = receipt_id or info["receipt_id"] or "RCPT-??"
    out = Text()
    out.append("RECEIPT  ", style=f"bold {ACCENT}")
    out.append(f"[{rid}]", style=f"bold {BLUE}")
    if tool_name or info["tool"]:
        out.append(f"  {tool_name or info['tool']}", style=f"bold {BLUE}")
    out.append("\n\n")
    if details is not None:
        header = str(getattr(details, "header", "") or "").strip()
        if header:
            out.append(header, style=f"bold {MAGENTA}")
            out.append("\n")
        for attr, label in (
            ("command", "cmd"),
            ("bytes_info", "bytes"),
            ("created_at", "created"),
            ("top_error", "top_err"),
        ):
            value = str(getattr(details, attr, "") or "").strip()
            if value:
                out.append(f"{label}: ", style=MUTED)
                out.append(value + "\n", style=RED if attr == "top_error" else TEXT)
        preview = str(getattr(details, "artifact_preview", "") or "")
        if preview:
            out.append("\nPreview\n", style=f"bold {CYAN}")
            out.append(preview, style=TEXT)
            out.append("\n")
    out.append("\nPointer", style=f"bold {CYAN}")
    out.append("\n")
    out.append(str(pointer or "(kosong)"), style=TEXT)
    return out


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
        out.append(f"● {tool}", style=f"bold {GREEN}")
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
            out.append(f"  {first}", style=TEXT)
            if rest:
                out.append("\n")
                out.append(rest, style=TEXT)
        return out
    code, message = parse_tool_error(text)
    code = error_code or code or "tool_error"
    out.append(f"tool error {tool}: {code}", style=f"bold {RED}")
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


def _parse_receipt_pointer(pointer: str) -> dict[str, str]:
    info: dict[str, str] = {
        "receipt_id": "",
        "tool": "",
        "cmd": "",
        "exit": "",
        "summary": "",
        "top_err": "",
        "raw": "",
        "compiled": "",
    }
    lines = [line.strip() for line in str(pointer or "").splitlines() if line.strip()]
    if not lines:
        return info
    header = lines[0]
    match = re.match(
        r"^\[?(RCPT-\d+)\]?\s*([\w-]+)?\s*:\s*(.*?)\s*(?:\|\s*exit:\s*(.+))?$",
        header,
    )
    if match:
        info["receipt_id"] = match.group(1) or ""
        info["tool"] = match.group(2) or ""
        info["cmd"] = (match.group(3) or "").strip().rstrip("|").strip()
        info["exit"] = (match.group(4) or "").strip()
        if info["cmd"].endswith("| exit:"):
            info["cmd"] = info["cmd"][: -len("| exit:")].strip()
    else:
        header_match = re.search(r"\[(RCPT-\d+)\]", header)
        if header_match:
            info["receipt_id"] = header_match.group(1)
        info["cmd"] = header
    for line in lines[1:]:
        parts = [part.strip() for part in line.split("|") if part.strip()]
        for part in parts:
            lowered = part.lower()
            if lowered.startswith("summary:"):
                info["summary"] = part.split(":", 1)[1].strip()
            elif lowered.startswith("top_err:"):
                info["top_err"] = part.split(":", 1)[1].strip()
            elif lowered.startswith("raw_bytes:"):
                info["raw"] = part.split(":", 1)[1].strip()
            elif lowered.startswith("compiled_bytes:"):
                info["compiled"] = part.split(":", 1)[1].strip()
    return info


def _format_bytes_savings(raw: str, compiled: str) -> tuple[str, str]:
    try:
        raw_int = int(raw)
        compiled_int = int(compiled)
    except (TypeError, ValueError):
        return "", ""
    if raw_int <= 0:
        return "", ""
    savings = (1.0 - compiled_int / raw_int) * 100.0
    return (
        f"raw:{raw_int:,}B → tier0:{compiled_int:,}B",
        f"(-{savings:.1f}%)",
    )


def render_receipt_block(receipt_id: str, pointer: str, tool_name: str = "") -> Text:
    out = Text()
    out.append(f"[recv] {receipt_id}", style=f"bold {BLUE}")
    if tool_name:
        out.append(f" ({tool_name})", style=MUTED)
    body = str(pointer or "").strip()
    if body:
        out.append(f" {body}", style=TEXT)
    return out


def render_receipt_card(receipt_id: str, pointer: str, tool_name: str = "") -> Block:
    info = _parse_receipt_pointer(pointer)
    rid = receipt_id or info["receipt_id"] or "RCPT-??"
    tool = tool_name or info["tool"] or ""
    cmd = info["cmd"]
    if cmd and tool and cmd.startswith(tool + ":"):
        cmd = cmd[len(tool) + 1 :].strip()
    exit_code = info["exit"]
    line = Text()
    if tool_name in {"shell"} or (cmd and tool == "shell"):
        line.append("► ", style=f"bold {BLUE}")
        line.append(f"[{rid}]", style=f"bold {BLUE}")
        line.append(f" cmd:\"{_clip_text(cmd, 70)}\"", style=f"bold {TEXT}")
        if exit_code:
            exit_style = GREEN if exit_code.strip() in {"0"} else RED
            line.append(f"  exit:{exit_code}", style=f"bold {exit_style}")
    else:
        line.append("► ", style=f"bold {BLUE}")
        line.append(f"[{rid}]", style=f"bold {BLUE}")
        if tool:
            line.append(f" {tool}", style=f"bold {BLUE}")
        if cmd:
            line.append(f" {_clip_text(cmd, 70)}", style=TEXT)
        if exit_code:
            exit_style = GREEN if exit_code.strip() in {"0", "n/a"} else RED
            line.append(f"  exit:{exit_code}", style=f"bold {exit_style}")
    summary_text = info["summary"].strip()
    if summary_text and not summary_text.startswith("("):
        summary_text = f"({summary_text})"
    if summary_text:
        line.append(f"  {_clip_text(summary_text, 60)}", style=TEXT)
    detail = Text()
    if info["top_err"]:
        detail.append("top_err:  ", style=MUTED)
        detail.append(_clip_text(info["top_err"], 70), style=f"bold {YELLOW}")
    bytes_text, pct_text = _format_bytes_savings(info["raw"], info["compiled"])
    if bytes_text:
        if detail.plain:
            detail.append("   ", style=MUTED)
        detail.append(bytes_text + "  ", style=MUTED)
        detail.append(pct_text, style=f"bold {GREEN}")
    if detail.plain:
        line.append("\n")
        line.append_text(detail)
    return Block(line, accent=BLUE, bg=RECEIPT_BG, bar=1, gap_before=True)


_VAULT_SOURCE_PHRASES: dict[str, str] = {
    "user": "dari input pengguna sebelum dikirim ke LLM & SQLite",
    "assistant": "dari jawaban model sebelum masuk SQLite & UI",
    "tool": "dari output tool sebelum masuk SQLite & 9Router",
    "tool_call": "dari argumen tool sebelum masuk SQLite & 9Router",
    "receipt": "dari pointer receipt sebelum masuk SQLite & UI",
    "warning": "dari pesan peringatan sebelum masuk SQLite & UI",
    "report": "dari laporan sebelum masuk SQLite & UI",
    "plan": "dari rencana sebelum masuk SQLite & UI",
    "router": "dari log router sebelum masuk SQLite & UI",
    "log": "dari output log sebelum masuk SQLite & 9Router",
}


def render_vault_block(markers: Iterable[str], *, source: str = "generic") -> Text:
    items = [str(marker) for marker in markers]
    out = Text()
    out.append("● ", style=f"bold {MAGENTA}")
    out.append("Token Vault", style=f"bold {MAGENTA}")
    phrase = _VAULT_SOURCE_PHRASES.get(
        str(source or "").strip().lower(),
        "sebelum masuk SQLite & 9Router",
    )
    out.append(
        f"  {len(items)} nilai sensitif disensor {phrase}",
        style=TEXT,
    )
    if items:
        out.append("\n→ ", style=MAGENTA)
        out.append(" ".join(items), style=f"bold {MAGENTA}")
    return out


def render_vault_card(
    markers: Iterable[str], *, source: str = "generic"
) -> Block:
    return Block(
        render_vault_block(markers, source=source),
        accent=MAGENTA,
        bg=VAULT_BG,
        bar=1,
        gap_before=True,
    )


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
    out.append(label, style=f"bold {color}")
    if body:
        out.append(" ")
        out.append(body, style=color if level == "error" else TEXT)
    return out


def render_warning_card(source: str, text: str, *, level: str = "warning") -> Block:
    body = str(text or "")
    label = warning_label(source, body)
    is_error = str(level).lower() == "error" or label in {"loop guard", "path_denied"}
    color = RED if is_error else YELLOW
    out = Text()
    out.append(f"! {label}", style=f"bold {color}")
    if body:
        out.append("  " + body, style=color if is_error else TEXT)
    return Block(out, accent=color, bg=PANEL, bar=1, gap_before=True)


def render_router_block(kind: str, line: str) -> Text:
    out = Text()
    label = "fallback" if str(kind).lower() == "fallback" else "retry"
    out.append(f"router {label}", style=f"bold {YELLOW}")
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


def render_report_card(title: str, text: str, *, kind: str = "report") -> Block:
    color = BLUE if kind != "usage" else TEAL
    out = Text()
    out.append(title or "laporan", style=f"bold {color}")
    body = str(text or "")
    if body:
        for line in body.splitlines():
            out.append("\n")
            out.append(line, style=TEXT)
    return Block(out, accent=color, bg=CODE_BG, bar=1, gap_before=True, pad_left=0)


def render_startup_error(text: str) -> Text:
    return Text(str(text or ""), style=f"bold {RED}")


def render_override_marker(title: str = "Override") -> Text:
    return Text(title, style=f"bold {YELLOW}")


# ---------------------------------------------------------------------------
# Confirmation modals and plan card


def render_confirmation_header(request: ConfirmationRequest) -> Text:
    out = Text()
    if request.kind == CONFIRM_KIND_SHELL:
        title = "Konfirmasi Perintah Shell"
        reason = (
            "Alasan: Sandbox OS belum aktif (tanpa sandbox OS). "
            "Periksa perintah penuh di bawah."
        )
    elif request.kind == CONFIRM_KIND_PROTECTED_PATH:
        title = "Konfirmasi Penulisan Path Terproteksi"
        reason = (
            "Alasan: Path terlindungi membutuhkan konfirmasi manual sebelum "
            "ditulis."
        )
    else:
        title = "Konfirmasi Tool"
        reason = "Alasan: Tool membutuhkan konfirmasi manual."
    out.append(title, style=f"bold {RED}")
    out.append("  ·  default: TOLAK", style=f"bold {YELLOW}")
    out.append("\n")
    out.append(reason, style=TEXT)
    if request.vault_markers:
        handles = " ".join(request.vault_markers)
        out.append(
            "\nVault: Token sensitif sudah diganti handle "
            f"{handles} sebelum dikirim ke UI / LLM.",
            style=MAGENTA,
        )
    return out


def render_confirmation_detail(request: ConfirmationRequest) -> Text:
    """Render the full scrollable detail (never truncated)."""
    if request.kind == CONFIRM_KIND_SHELL:
        body = request.command
    elif request.kind == CONFIRM_KIND_PROTECTED_PATH:
        if request.path or request.summary:
            body = (
                f"path: {request.path or UNKNOWN}\n"
                f"summary: {request.summary or UNKNOWN}"
            )
        else:
            body = request.prompt
    else:
        body = request.command or request.prompt
    return Text(str(body or ""), style=TEXT)


def render_confirmation_meta(request: ConfirmationRequest) -> Text:
    out = Text()
    if request.kind == CONFIRM_KIND_SHELL:
        timeout_text = (
            f"{int(request.timeout_sec)}s"
            if request.timeout_sec is not None
            else UNKNOWN
        )
        cwd_text = request.cwd or UNKNOWN
        out.append(
            f"cwd={cwd_text}  ·  timeout: {timeout_text}  ·  "
            "tanpa sandbox OS  ·  env bersih · PYTHONUTF8=1",
            style=MUTED,
        )
        out.append(
            "\nrunner: powershell.exe -NoProfile -NonInteractive -Command",
            style=MUTED,
        )
    elif request.kind == CONFIRM_KIND_PROTECTED_PATH:
        out.append(f"cwd={request.cwd or UNKNOWN}", style=MUTED)
    else:
        if request.cwd:
            out.append(f"cwd={request.cwd}", style=MUTED)
    return out


def render_confirmation_body(request: ConfirmationRequest) -> Text:
    """Return the complete modal text (useful for headless tests)."""
    out = Text()
    out.append_text(render_confirmation_header(request))
    out.append("\n\n")
    out.append_text(render_confirmation_detail(request))
    meta = render_confirmation_meta(request)
    if meta.plain:
        out.append("\n")
        out.append_text(meta)
    return out


_PLAN_STATUS_LABELS: dict[str, str] = {
    "draft": "DRAFT",
    "approved": "APPROVED",
    "executing": "EXECUTING",
    "superseded": "SUPERSEDED",
    "completed": "COMPLETED",
    "cancelled": "CANCELLED",
}


def _plan_status_suffix(
    status: str, *, awaiting_approval: bool, require_plan_approval: bool
) -> str:
    value = str(status or "").strip().lower()
    if value == "draft":
        if require_plan_approval:
            return "MENUNGGU APPROVAL (require_plan_approval: true)"
        return "AUTO-BUILD (require_plan_approval: false)"
    if value == "approved":
        return "disetujui"
    if value == "executing":
        return "berjalan"
    if value == "superseded":
        return "digantikan versi baru"
    if value == "completed":
        return "selesai"
    if value == "cancelled":
        return "dibatalkan"
    return "menunggu approval" if awaiting_approval else ""


def render_plan_block(
    plan_id: str,
    version: int,
    status: str,
    plan_markdown: str = "",
    target_files: Iterable[str] = (),
    *,
    require_plan_approval: bool = True,
    token_estimate: int = 0,
    awaiting_approval: bool | None = None,
) -> Text:
    plan = str(plan_id or "PLAN-00")
    raw_status = str(status or "draft").strip().lower()
    waiting = (
        raw_status == "draft" and bool(require_plan_approval)
        if awaiting_approval is None
        else bool(awaiting_approval)
    )
    out = Text()
    out.append(f"{plan}  ·  v{int(version)}  ·  ", style=f"bold {TEXT}")
    out.append(
        _PLAN_STATUS_LABELS.get(raw_status, raw_status.upper() or UNKNOWN),
        style=f"bold {PURPLE}",
    )
    suffix = _plan_status_suffix(
        raw_status,
        awaiting_approval=waiting,
        require_plan_approval=bool(require_plan_approval),
    )
    if suffix:
        out.append(f"  ·  {suffix}", style=f"bold {YELLOW}")
    if token_estimate:
        out.append(
            f"  ·  est. {format_compact_tokens(int(token_estimate))} tok",
            style=MUTED,
        )
    markdown = str(plan_markdown or "").strip()
    targets = [str(item) for item in target_files if str(item).strip()]
    if markdown:
        for raw in markdown.splitlines():
            out.append("\n")
            heading = re.match(r"^\s*([A-Za-z][A-Za-z /_-]{1,32}):\s*(.*)$", raw)
            if heading is not None and not raw.lstrip().startswith(("-", "*")):
                out.append(heading.group(1) + ":", style=f"bold {CYAN}")
                if heading.group(2):
                    out.append(" ")
                    _append_rich_inline(out, heading.group(2))
            else:
                _append_rich_inline(out, raw)
    if targets and "target" not in markdown.lower():
        out.append("\nTarget:", style=f"bold {CYAN}")
        out.append(" " + ", ".join(targets), style=TEAL)
    return out


def render_plan_card(
    plan_id: str,
    version: int,
    status: str,
    plan_markdown: str = "",
    target_files: Iterable[str] = (),
    *,
    require_plan_approval: bool = True,
    token_estimate: int = 0,
    awaiting_approval: bool | None = None,
) -> Block:
    return Block(
        render_plan_block(
            plan_id,
            version,
            status,
            plan_markdown,
            target_files,
            require_plan_approval=require_plan_approval,
            token_estimate=token_estimate,
            awaiting_approval=awaiting_approval,
        ),
        accent=PURPLE,
        bg=PLAN_BG,
        bar=2,
        gap_before=True,
    )


def render_plan_action_status(
    plan_id: str,
    version: int,
    status: str,
    *,
    enabled: bool,
) -> Text:
    out = Text()
    out.append(f"{plan_id or 'PLAN-00'} v{int(version)}", style=f"bold {PURPLE}")
    out.append("  ·  status: ", style=MUTED)
    raw_status = str(status or "").strip().lower() or UNKNOWN
    color = YELLOW if enabled else MUTED
    out.append(raw_status, style=f"bold {color}")
    if enabled:
        out.append("  ·  pilih aksi di bawah", style=MUTED)
    else:
        out.append("  ·  tombol nonaktif", style=MUTED)
    return out


def render_composer_header(state: CockpitState) -> Text:
    """Render the ``You › [EXEC] ...`` composer header line."""
    badge = lane_badge(state)
    badge_style = f"bold {YELLOW}" if badge == "PLAN" else f"bold {CYAN}"
    out = Text()
    out.append("You › ", style=f"bold {CYAN}")
    out.append(f"[{badge}]", style=badge_style)
    out.append(
        "  Shift+Enter / Ctrl+J baris baru · Enter kirim · ketik / untuk command",
        style=MUTED,
    )
    return out


def render_composer_strip(
    state: CockpitState, *, provider: str = ""
) -> Text:
    """Render the composer bottom strip: ``[BUILD] model ▾ · provider``."""
    badge = composer_lane_badge(state)
    badge_style = (
        f"bold {BG} on {YELLOW}" if badge == "PLAN" else f"bold {BG} on {ACCENT}"
    )
    out = Text()
    out.append(f" {badge} ", style=badge_style)
    out.append("  ")
    out.append(_model_segment(state), style=f"bold {TEXT}")
    out.append(" ▾", style=MUTED)
    provider_name = str(provider or getattr(state, "provider", "") or "").strip()
    if provider_name:
        out.append("  ·  ", style=DIM)
        out.append(provider_name, style=MUTED)
    return out


def render_thinking_button(
    display: str = "auto",
    *,
    enabled: bool = True,
) -> Text:
    """Render the compact thinking-level button label (``✦ high ▾``)."""
    label = str(display or "off").strip().lower()
    if not enabled or label == "off":
        return Text("✦ off", style=f"bold {DIM}")
    return Text(f"✦ {label} ▾", style=f"bold {ACCENT}")


def render_footer_text(
    state: CockpitState,
    *,
    spinner: str = "|",
    elapsed_seconds: float | None = None,
    width: int | None = None,
) -> Text:
    """Render the pinned transcript footer line (status + compact hints)."""
    out = Text()
    if state.busy:
        elapsed = 0.0 if elapsed_seconds is None else max(0.0, float(elapsed_seconds))
        out.append(f"{spinner or '|'} ", style=f"bold {CYAN}")
        out.append(f"bekerja {elapsed:.1f}s", style=CYAN)
        out.append(" · ", style=MUTED)
        out.append("Esc batalkan", style=YELLOW)
        return _restyle_clipped(out, width) if width is not None else out
    out.append("siap", style=MUTED)
    out.append(" · ", style=MUTED)
    hash_prefix = _pinned_hash_prefix(state)
    suffix = f" (hash {hash_prefix})" if hash_prefix else ""
    if width is not None and int(width) < 110:
        suffix = ""
    if hash_prefix:
        out.append("cache prefix terkunci", style=GREEN)
        out.append(suffix, style=MUTED)
    else:
        out.append("cache prefix belum terkunci", style=MUTED)
    if state.search_query:
        out.append(" · ", style=MUTED)
        total = max(0, int(state.search_match_count))
        index = max(0, int(state.search_match_index))
        if total:
            out.append(
                f'cari "{state.search_query}" {min(index + 1, total)}/{total}',
                style=YELLOW,
            )
        else:
            out.append(f'cari "{state.search_query}" 0/0', style=MUTED)
    compact = width is not None and int(width) < 78
    out.append(" · ", style=MUTED)
    out.append("/ commands", style=MUTED)
    out.append(" · ", style=MUTED)
    out.append("ctrl+b" if compact else "ctrl+b sidebar", style=MUTED)
    out.append(" · ", style=MUTED)
    out.append("esc" if compact else "esc overlay", style=MUTED)
    if width is not None and len(out.plain) > int(width):
        return _restyle_clipped(out, int(width))
    return out


def render_status_hint(state: CockpitState) -> Block:
    """Render the transcript footer hint shown under the last answer."""
    return Block(
        render_footer_text(state),
        accent=None,
        bg=BG,
        bar=0,
        gap_before=False,
    )


def render_keymap_help() -> Text:
    """Render the shortcuts, slash commands and tips guide."""
    from delta_harness.tui.palette import COMMANDS

    out = Text()
    out.append("KEYMAP", style=f"bold {CYAN}")
    out.append(" · bantuan pintasan keyboard", style=MUTED)
    for group, entries in grouped_keymap():
        out.append("\n\n")
        out.append(group.upper(), style=f"bold {PURPLE}")
        for entry in entries:
            out.append("\n  ")
            out.append(entry.keys, style=f"bold {YELLOW}")
            out.append("  " + entry.label, style=TEXT)
    out.append("\n\nSLASH COMMANDS", style=f"bold {PURPLE}")
    for command in COMMANDS:
        out.append("\n  ")
        out.append(f"{command.name:<14}", style=f"bold {ACCENT}")
        out.append(command.description, style=TEXT)
    out.append("\n\nTIPS", style=f"bold {PURPLE}")
    for tip in (
        "Shift+Enter / Ctrl+J inserts a newline; Enter sends the prompt.",
        "Esc closes the active modal, palette, or cancels the running turn.",
        "Use /learnings to review auto-learnings with Approve, Reject, and Detail.",
        "Use /sessions to filter, rename (F2), or delete (Ctrl+D) saved sessions.",
        "Open Settings from the status bar to toggle Inspector, MCP, and Plugins.",
    ):
        out.append("\n  · ")
        out.append(tip, style=TEXT)
    out.append("\n\nF1 / Esc menutup bantuan ini.", style=MUTED)
    return out


def render_search_results(
    query: str,
    matches: Sequence[TranscriptMatch],
    selected_index: int = 0,
    *,
    max_items: int = 8,
) -> Text:
    """Render live transcript search results inside the search modal."""
    out = Text()
    out.append("CARI TRANSCRIPT", style=f"bold {CYAN}")
    if query:
        out.append(f": {query}", style=f"bold {TEXT}")
    out.append("  (Enter lompat, Esc tutup)", style=MUTED)
    if not query:
        out.append("\n  Ketik kata kunci lalu Enter.", style=MUTED)
        return out
    total = len(matches)
    if not total:
        out.append("\n  Tidak ada hasil.", style=MUTED)
        return out
    bounded = max(0, min(int(selected_index), total - 1))
    out.append(f"\n  {total} hasil (case-insensitive)", style=MUTED)
    start = 0
    end = total
    if max_items > 0 and total > max_items:
        start = max(0, min(bounded - (max_items // 2), total - max_items))
        end = start + max_items
        if start > 0:
            out.append(f"\n  ... {start} hasil sebelumnya", style=MUTED)
    for index in range(start, end):
        match = matches[index]
        selected = index == bounded
        out.append("\n")
        out.append("› " if selected else "  ", style=f"bold {CYAN}" if selected else MUTED)
        tag = f"[{match.kind}]"
        if match.title:
            tag += f" {match.title}"
        out.append(tag + f" L{match.line_number}: ", style=PURPLE if selected else MUTED)
        out.append(
            match.snippet,
            style=f"bold {TEXT}" if selected else TEXT,
        )
    if end < total:
        out.append(f"\n  ... {total - end} hasil berikutnya", style=MUTED)
    return out


# ---------------------------------------------------------------------------
# Palette


def render_picker(
    title: str,
    items: Sequence[Mapping[str, Any]],
    selected_index: int = 0,
    query: str = "",
    *,
    max_items: int = 10,
) -> Text:
    """Render a filtered picker list (session/model) for a modal."""
    out = Text()
    out.append(str(title or "PILIH").upper(), style=f"bold {CYAN}")
    if query:
        out.append(f": {query}", style=f"bold {TEXT}")
    out.append("  (Up/Down pilih, Enter, Esc)", style=MUTED)
    total = len(items)
    if not total:
        out.append("\n  Tidak ada item yang cocok.", style=MUTED)
        return out
    bounded = max(0, min(int(selected_index), total - 1))
    start = 0
    end = total
    if max_items > 0 and total > max_items:
        start = max(0, min(bounded - (max_items // 2), total - max_items))
        end = start + max_items
        if start > 0:
            out.append(f"\n  ... {start} item sebelumnya", style=MUTED)
    for index in range(start, end):
        item = items[index]
        selected = index == bounded
        out.append("\n")
        out.append("› " if selected else "  ", style=f"bold {CYAN}" if selected else MUTED)
        label = str(item.get("label") or "")
        out.append(label, style=f"bold {TEXT}" if selected else TEXT)
        if item.get("active"):
            out.append(" ●", style=f"bold {GREEN}")
        detail = str(item.get("detail") or "")
        if detail:
            out.append("  " + detail, style=MUTED)
    if end < total:
        out.append(f"\n  ... {total - end} item berikutnya", style=MUTED)
    return out


def render_preferences_summary(
    *,
    theme: str,
    source_label: str,
    config_path: str,
    workspace: str = "",
) -> Text:
    """Render the read-only context shown in the preferences modal."""
    out = Text()
    out.append("PREFERENSI TUI", style=f"bold {CYAN}")
    out.append("\nTema: ", style=MUTED)
    out.append(str(theme), style=f"bold {TEXT}")
    out.append("\nSumber config: ", style=MUTED)
    out.append(str(source_label), style=TEXT)
    out.append("\nPath config: ", style=MUTED)
    out.append(str(config_path), style=TEXT)
    if workspace:
        out.append("\nWorkspace: ", style=MUTED)
        out.append(str(workspace), style=TEXT)
    out.append(
        "\nPreferensi mengikuti satu sumber config aktif (proyek/global/package), tanpa merge.",
        style=MUTED,
    )
    return out


def render_palette(
    items: Sequence[PaletteCommand],
    selected_index: int = 0,
    query: str = "",
    *,
    max_items: int | None = None,
) -> Text:
    """Render the floating OpenCode-style ``/`` slash command overlay."""
    out = Text()
    out.append("SLASH COMMANDS", style=f"bold {ACCENT}")
    out.append("  ↑↓ pilih · enter jalankan · esc tutup", style=DIM)
    total = len(items)
    if not total:
        out.append("\n  Tidak ada perintah yang cocok.", style=DIM)
        return out
    bounded = max(0, min(int(selected_index), total - 1))
    start = 0
    end = total
    if max_items is not None and max_items > 0 and total > max_items:
        start = bounded - (max_items // 2)
        start = max(0, min(start, total - max_items))
        end = start + max_items
        if start > 0:
            out.append(f"\n  ... {start} perintah sebelumnya", style=DIM)
    for index in range(start, end):
        command = items[index]
        selected = index == bounded
        out.append("\n")
        if selected:
            out.append("▸ ", style=f"bold {ACCENT} on {ACCENT_SOFT}")
            out.append(
                f"{command.name:<13}",
                style=f"bold {TEXT} on {ACCENT_SOFT}",
            )
            out.append(
                f"{command.description:<52}",
                style=f"{TEXT} on {ACCENT_SOFT}",
            )
        else:
            out.append("  ", style=MUTED)
            out.append(f"{command.name:<13}", style=MUTED)
            out.append(f"{command.description:<52}", style=DIM)
    if end < total:
        out.append(f"\n  ... {total - end} perintah berikutnya", style=DIM)
    return out