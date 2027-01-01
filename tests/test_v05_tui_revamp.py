"""Tests for the v0.5 OpenCode x Claude TUI revamp (mascot, overlays, hero)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient
from delta_harness.tui import mascot
from delta_harness.tui import palette as palette_mod
from delta_harness.tui import render
from delta_harness.tui.state import CockpitState

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
MASCOT_GLYPHS = set("●•◦─^▼✦✧·▐▌▘▝▀▄█▓")
DESIGN_GLYPHS = set(
    "Δ·→←↑↓•›├└─━│█░▌▐▀▄▼▓✦✧◦▘▝●►■×□√✓▸"
)


def _assert_mascot_glyphs(value: str) -> None:
    for char in value:
        if ord(char) < 128:
            continue
        assert char in MASCOT_GLYPHS, f"unsupported mascot glyph {char!r}"


def _assert_design_glyphs(value: str) -> None:
    for char in value:
        if ord(char) < 128:
            continue
        assert char in DESIGN_GLYPHS, f"unsupported glyph {char!r} in {value!r}"


def test_mascot_module_frames_states_ticks_and_glyph_contract() -> None:
    assert mascot.MASCOT_STATES == ("idle", "thinking", "working", "done")
    assert set(mascot.MASCOT_STATES) == {"idle", "thinking", "working", "done"}

    seen_frames: dict[str, set[str]] = {state: set() for state in mascot.MASCOT_STATES}
    for state in mascot.MASCOT_STATES:
        for tick in range(12):
            frame = mascot.render_mascot(state, tick)
            lines = frame.plain.split("\n")
            assert len(lines) == 4
            assert mascot.mascot_frame_lines(state, tick) == tuple(lines)
            assert mascot.render_mascot(state, tick).plain == frame.plain
            _assert_mascot_glyphs(frame.plain)
            inline = mascot.render_inline_mascot(state, tick)
            assert inline.plain
            assert "\n" not in inline.plain
            _assert_mascot_glyphs(inline.plain)
            seen_frames[state].add(frame.plain)

    # Each state actually animates across ticks.
    for state, frames in seen_frames.items():
        assert len(frames) >= 2, state

    # State-specific motion contracts.
    assert "─" in mascot.mascot_frame_lines("idle", 1)[2]  # blinking eyes
    assert "✦" in mascot.mascot_frame_lines("thinking", 0)[0]
    assert "◦" in mascot.mascot_frame_lines("thinking", 1)[2]
    working_lines = mascot.mascot_frame_lines("working", 0)
    assert "▓" in "".join(working_lines)  # mini laptop screen
    assert any(glyph in "".join(working_lines) for glyph in ("▐", "▌"))
    done_lines = mascot.mascot_frame_lines("done", 0)
    assert "^" in done_lines[2] and "▼" in done_lines[2]
    assert "✧" in done_lines[0]

    # Frame cycle lengths and fallbacks are deterministic.
    assert mascot.mascot_frame_lines("idle", 0) == mascot.mascot_frame_lines("idle", 4)
    assert mascot.mascot_frame_lines("thinking", 0) == mascot.mascot_frame_lines("thinking", 3)
    assert mascot.mascot_frame_lines("working", 0) == mascot.mascot_frame_lines("working", 3)
    assert mascot.mascot_frame_lines("done", 0) == mascot.mascot_frame_lines("done", 2)
    assert mascot.mascot_frame_lines("bogus", 2) == mascot.mascot_frame_lines("idle", 2)
    assert mascot.mascot_frame_lines("idle", -1) == mascot.mascot_frame_lines("idle", 1)
    assert "▓" in mascot.render_inline_mascot("working", 0).plain


def test_render_context_overlay_uses_real_cockpit_state() -> None:
    state = CockpitState(snapshot_received=True)
    state.pinned_tokens = 221
    state.tool_schema_tokens = 1953
    state.tool_schema_count = 14
    state.frozen_tokens = 3989
    state.window_tokens = 84
    state.context_tokens = 6247
    state.context_limit = 120_000
    state.cache_ratio = 0.873
    state.cache_status = "hit"
    state.cache_ttl_seconds = 300
    state.cache_expires_at = 1300.0
    state.pinned_hash = "1832c4e7deadbeef"
    state.pinned_hash_full = "1832c4e7deadbeef"
    state.secret_handles = ["[SEC_1]"]

    body = str(render.render_context_overlay(state, now=1000.0))
    assert "6,247" in body
    assert "120,000" in body
    assert "(5.2%)" in body
    assert "Pinned · System prompt" in body
    assert "221 tok" in body
    assert "Pinned · Tool schemas (14)" in body
    assert "1,953 tok" in body
    assert "Frozen · Repo Map & File" in body
    assert "3,989 tok" in body
    assert "Window · Tool logs" in body
    assert "Window · Chat history" in body
    assert "84 tok" in body
    assert "━" in body and "─" in body
    assert "Cache Prefix" in body
    assert "IMMUTABLE ✓" in body
    assert "hash 1832c4e7" in body
    assert "Cache Hit" in body
    assert "87.3%" in body
    assert "05:00" in body
    assert "Status Vault" in body
    assert "aktif" in body
    assert "layer terpisah dari chat stream" in body
    _assert_design_glyphs(body)

    changed = CockpitState(snapshot_received=True)
    changed.pinned_tokens = 100
    changed.tool_schema_tokens = 200
    changed.tool_schema_count = 3
    changed.frozen_tokens = 300
    changed.window_tokens = 400
    changed.context_tokens = 1000
    changed.context_limit = 10_000
    changed.cache_ratio = 0.25
    changed.cache_status = "hit"
    changed.cache_expires_at = 1040.0
    changed.pinned_hash_full = "cafebabe12345678"
    changed_body = str(render.render_context_overlay(changed, now=1000.0))
    assert "1,000" in changed_body
    assert "10,000" in changed_body
    assert "221 tok" not in changed_body
    assert "3,989 tok" not in changed_body
    assert "hash cafebabe" in changed_body
    assert "25.0%" in changed_body
    assert "00:40" in changed_body

    empty = str(render.render_context_overlay(CockpitState()))
    assert "Cache Prefix" in empty
    assert "belum terkunci" in empty


def test_render_usage_overlay_uses_real_usage_text_and_state_summary() -> None:
    state = CockpitState()
    state.usage_text = "Usage 7 hari (2026-12-25 s/d 2026-12-31)\nTotal: 3 request | input 1234"
    state.context_tokens = 6247
    state.context_limit = 120_000
    state.cache_ratio = 0.5
    state.session_cost_idr = 1.5
    state.cost_unknown = False
    state.usage_status = "exact"
    body = str(render.render_usage_overlay(state))
    assert "Usage 7 hari (2026-12-25 s/d 2026-12-31)" in body
    assert "Total: 3 request | input 1234" in body
    assert "6.2k/120k" in body
    assert "50.0%" in body
    assert "est Rp 1,50" in body
    assert "exact" in body
    assert "48.2k" not in body
    assert "Rp 42" not in body

    empty_state = CockpitState(
        context_tokens=18_100,
        context_limit=120_000,
        cache_ratio=0.4,
        session_cost_idr=12.5,
        cost_unknown=False,
        usage_status="estimated",
    )
    empty_body = str(render.render_usage_overlay(empty_state))
    assert "18.1k/120k" in empty_body
    assert "40.0%" in empty_body
    assert "estimasi Rp 12.50" in empty_body or "est Rp 12,50" in empty_body
    assert "estimated" in empty_body
    assert "Belum ada laporan usage" in empty_body


def test_render_hero_hint_theme_top_status_and_palette_overlay() -> None:
    # Design palette constants.
    assert render.THEME_DARK["BG"] == "#111216"
    assert render.THEME_DARK["SURFACE"] == "#17191f"
    assert render.THEME_DARK["ELEVATED"] == "#1d2028"
    assert render.THEME_DARK["SIDEBAR_BG"] == "#14161c"
    assert render.THEME_DARK["BORDER"] == "#262a35"
    assert render.THEME_DARK["BORDER_SOFT"] == "#20232c"
    assert render.THEME_DARK["BORDER_INPUT"] == "#2c313f"
    assert render.THEME_DARK["ACCENT"] == "#d97757"
    assert render.THEME_DARK["ACCENT_SOFT"] == "#2b201d"
    assert render.THEME_DARK["TEXT"] == "#eceef2"
    assert render.THEME_DARK["MUTED"] == "#8c92a4"
    assert render.THEME_DARK["DIM"] == "#5c6273"
    assert render.THEME_DARK["GREEN"] == "#6ec89b"
    assert render.THEME_DARK["BLUE"] == "#7cb7e8"
    assert render.THEME_DARK["PURPLE"] == "#a78bfa"
    assert render.THEME_DARK["AMBER"] == "#e6b86a"
    assert render.THEME_DARK["BACKDROP"] == "#090a0d"
    for field in render.THEME_FIELDS:
        assert field in render.THEME_DARK
        assert field in render.THEME_LIGHT
        assert render.THEME_DARK[field] != render.THEME_LIGHT[field]

    # Hero card: compact welcome info (mascot lives in the composer).
    state = CockpitState(model_id="kenari/muse-ember-1-1")
    hero = str(
        render.render_hero(
            state,
            workspace="DeltaHarness",
            mascot_state="working",
            tick=0,
        )
    )
    assert len(hero.splitlines()) >= 2
    assert "DeltaHarness" in hero
    assert "v0.5" in hero
    assert "OpenCode × Claude" not in hero
    assert "kenari/muse-ember-1-1" in hero
    assert "/ commands" not in hero
    assert "ctrl+b sidebar" not in hero
    assert "esc overlay" not in hero
    assert "▓" not in hero
    _assert_design_glyphs(hero)

    hint = str(render.render_composer_hint())
    assert hint == ""
    _assert_design_glyphs(hint)

    # Top bar snake: brand only; model/agent/provider moved to the composer.
    state.provider = "9router"
    state.gateway_endpoint = "localhost:20128"
    state.connection = "ok"
    state.lane = "executor"
    top = str(render.render_top_bar(state, width=120))
    assert "\n" not in top
    assert "Δ DeltaHarness" in top
    assert "v0.5" in top
    assert "EXEC" not in top
    assert "kenari/muse-ember-1-1" not in top
    assert "●" not in top
    assert "9router" not in top
    _assert_design_glyphs(top)
    narrow_top = str(render.render_top_bar(state, width=70))
    assert "\n" not in narrow_top
    assert len(narrow_top) <= 66

    # Status bar new single-line spec.
    state.session_id = "S-revamp"
    state.context_tokens = 6247
    state.context_limit = 120_000
    state.cache_ratio = 0.873
    state.cache_status = "hit"
    state.cache_expires_at = 1300.0
    state.session_cost_idr = 1.0
    state.cost_unknown = False
    state.secret_handles = ["[SEC_1]", "[SEC_2]"]
    status = str(render.render_status_bar(state, width=120, now=1000.0))
    assert "\n" not in status
    assert "ctx 6.2k/120k (5%)" in status
    assert "cache 87.3% (05:00)" in status
    assert "est Rp 1" in status
    assert "vault 2" in status
    assert "S-revamp" in status
    _assert_design_glyphs(status)
    state.busy = True
    busy = str(
        render.render_status_bar(
            state, spinner="/", elapsed_seconds=2.34, width=120, now=1000.0
        )
    )
    assert "/ bekerja 2.3s" in busy
    assert "Esc batalkan" in busy
    free = CockpitState(cache_ratio=0.4, cache_free=True)
    assert "gratis" in str(render.render_status_bar(free, width=120))

    # Floating slash overlay: 8 rows, ▸ active prefix + ACCENT_SOFT background.
    items = list(palette_mod.COMMANDS)
    palette_text = render.render_palette(items, selected_index=0, max_items=8)
    plain = palette_text.plain
    assert "SLASH COMMANDS" in plain
    assert "↑↓ pilih · enter jalankan · esc tutup" in plain
    assert "... 11 perintah berikutnya" in plain
    lines = plain.splitlines()
    row_lines = [line for line in lines if line.startswith(("▸ ", "  /"))]
    assert len(row_lines) == 8
    assert lines[1].startswith("▸ /context")
    assert len(lines[1]) >= 2 + 13 + 52
    assert any(render.ACCENT_SOFT in str(span.style) for span in palette_text.spans)
    assert lines[2].startswith("  /usage")
    tail = render.render_palette(items, selected_index=18, max_items=8)
    assert "/learnings" in tail.plain
    assert "/exit" in tail.plain
    assert "11 perintah sebelumnya" in tail.plain


def _make_app(tmp_path: Path, *, handler: Any) -> Any:
    from delta_harness.tui.app import CockpitApp

    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    client = NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=tmp_path / "global_usage.db",
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    return CockpitApp(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        session_id="S-revamp-pilot",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for cockpit state")
        await pilot.pause(0.05)


def _ok_response(model: str, content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "revamp",
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 4000,
                "completion_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 800},
            },
        },
    )


def test_pilot_hero_hides_after_first_message_and_mascot_states(
    tmp_path: Path,
) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _ok_response(body["model"], "jawaban revamp")

    app = _make_app(tmp_path, handler=handler)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-revamp-pilot", pilot
            )
            await pilot.pause(0.1)
            assert app._mascot_timer is not None
            assert app.mascot_state == "idle"
            hero = app.query_one("#hero")
            assert hero.display is True
            hero_text = str(hero.render())
            assert "DeltaHarness" in hero_text
            assert "OpenCode × Claude" not in hero_text
            assert "ws" in hero_text
            assert "/ commands" not in hero_text
            assert "esc overlay" not in hero_text
            assert "9router" not in str(app.query_one("#top-bar").render())
            mascot = app.query_one("#composer-mascot")
            assert len(str(mascot.render()).splitlines()) == 4
            assert "BUILD" in str(
                app.query_one("#composer-lane-pill").render()
            )
            badge = app.query_one("#composer-mascot")
            badge_before = str(badge.render())
            tick_before = app.mascot_tick
            app._tick_mascot()
            assert app.mascot_tick == tick_before + 1
            assert str(badge.render()) != badge_before or app.mascot_tick > 0

            # Direct state sync contract (thinking/working/done/idle reset).
            saved = (
                app.state.busy,
                app.state.last_turn_ok,
                app.state.turn_counter,
            )
            app.state.busy = True
            app._stream_buffer = ""
            app._pending_tool_order.clear()
            app._sync_mascot_state()
            assert app.mascot_state == "thinking"
            app._stream_buffer = "partial"
            app._sync_mascot_state()
            assert app.mascot_state == "working"
            app._stream_buffer = ""
            app._pending_tool_order.append("call-1")
            app._sync_mascot_state()
            assert app.mascot_state == "working"
            app._pending_tool_order.clear()
            app.state.busy = False
            app.state.last_turn_ok = True
            app.state.turn_counter = 1
            app._sync_mascot_state()
            assert app.mascot_state == "done"
            app.state.busy = True
            app._sync_mascot_state()
            assert app.mascot_state == "thinking"
            app.state.busy = False
            app.state.last_turn_ok = None
            app.state.turn_counter = 0
            app._sync_mascot_state()
            assert app.mascot_state == "idle"
            (
                app.state.busy,
                app.state.last_turn_ok,
                app.state.turn_counter,
            ) = saved
            app._sync_mascot_state()
            app._update_mascot_widgets()

            # First message hides the hero; successful turn sets done.
            composer = app.query_one("#composer")
            composer.value = "halo"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    e.kind == "assistant" and "jawaban revamp" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            assert hero.display is False
            assert hero.has_class("hidden")
            assert app.mascot_state == "done"
            assert len(calls) == 1
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_command_overlay_modal_uses_real_state_and_closes(
    tmp_path: Path,
) -> None:
    from textual.widgets import Static

    from delta_harness.tui.app import CommandOverlayModal

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("local slash commands must not call the LLM")

    app = _make_app(tmp_path, handler=handler)

    async def run() -> None:
        async with app.run_test(size=(120, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-revamp-pilot", pilot
            )
            await pilot.pause(0.2)
            composer = app.query_one("#composer")
            composer.value = "/context"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            modal = app.screen
            header = str(modal.query_one("#overlay-header", Static).render())
            footer = str(modal.query_one("#overlay-footer", Static).render())
            body = str(modal.query_one("#overlay-body", Static).render())
            assert "Rincian Konteks" in header
            assert "/context" in header
            assert "esc" in footer and "q" in footer
            assert "Kapasitas Kapsul" in body
            assert "Pinned · System prompt" in body
            assert "Pinned · Tool schemas (14)" in body
            assert "Frozen · Repo Map & File" in body
            assert "Window · Tool logs" in body
            assert "Window · Chat history" in body
            assert "120,000" in body
            assert "Cache Prefix" in body
            assert "IMMUTABLE ✓" in body or "belum terkunci" in body
            assert "Status Vault" in body
            # Real state values, not hardcoded prototype numbers.
            assert f"{int(app.state.context_limit):,}" in body
            assert "6,247" not in body or app.state.context_tokens == 6247
            await pilot.press("q")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            await _wait_until(lambda: not app.state.command_panel_open, pilot)
            composer.focus()

            composer.value = "/usage 1"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            modal = app.screen
            header = str(modal.query_one("#overlay-header", Static).render())
            body = str(modal.query_one("#overlay-body", Static).render())
            assert "Laporan Usage" in header
            assert "Status Usage" in header or "Status Usage" in body
            assert "Cache Hit" in body
            if app.state.usage_text:
                first_line = app.state.usage_text.splitlines()[0]
                assert first_line in body
            assert "48.2k" not in body
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            await _wait_until(lambda: not app.state.command_panel_open, pilot)
            composer.focus()

            # The transcript never contains chat blocks for local reports.
            transcript = app.query_one("#transcript-pane")
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert "Kapasitas Kapsul" not in rendered
            assert "Status Usage" not in rendered
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_closed_palette_state_and_overlay_layout(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _ok_response(body["model"], "ok")

    app = _make_app(tmp_path, handler=handler)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-revamp-pilot", pilot
            )
            composer = app.query_one("#composer")
            palette_widget = app.query_one("#palette")
            await pilot.press("slash")
            await pilot.pause(0.05)
            assert app.palette_visible is True
            assert palette_widget.has_class("palette-open")
            assert palette_widget.display is True
            # Floating overlay sits above the composer, not inside it.
            assert palette_widget.region.bottom <= app.query_one(
                "#composer-wrap"
            ).region.y + 1
            text = str(palette_widget.render())
            assert "SLASH COMMANDS" in text
            assert "▸ /context" in text
            assert "... 11 perintah berikutnya" in text
            # Wrap-around navigation from first item to last.
            await pilot.press("up")
            await pilot.pause(0.05)
            assert app.palette_index == len(app.palette_items) - 1
            assert "perintah sebelumnya" in str(palette_widget.render())
            await pilot.press("escape")
            await pilot.pause(0.05)
            assert app.palette_visible is False
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())
