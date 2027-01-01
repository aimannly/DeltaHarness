"""Textual Pilot tests for the fully mouse-and-keyboard interactive TUI."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from textual.widgets import RichLog, Static

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient
from delta_harness.tui import render
from delta_harness.tui.app import (
    CockpitApp,
    CommandOverlayModal,
    ConnectProviderModal,
    InspectorTab,
    ModeSwitcherModal,
    NewSessionModal,
    PickerModal,
    SessionPickerModal,
)

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def _make_app(tmp_path: Path, handler: Any | None = None) -> CockpitApp:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    if handler is None:
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "id": "interactive",
                    "model": body["model"],
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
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
        session_id="S-interactive-pilot",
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


async def _click_transcript_needle(
    app: CockpitApp, pilot: Any, needle: str
) -> None:
    transcript = app.query_one("#transcript-pane", RichLog)
    lines = [strip.text for strip in transcript.lines]
    index = next(
        (line_no for line_no, text in enumerate(lines) if needle in text),
        None,
    )
    assert index is not None, f"{needle!r} not found in transcript"
    height = int(transcript.content_region.height or 1)
    if index < transcript.scroll_y or index >= transcript.scroll_y + height:
        transcript.scroll_to(y=max(0, index - 2), animate=False)
        await pilot.pause(0.05)
    offset_y = max(0, int(index - int(transcript.scroll_y)))
    await pilot.click("#transcript-pane", offset=(2, offset_y))
    await pilot.pause(0.1)


def test_pilot_palette_click_context_modal_real_hash_and_no_command_panel(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-pilot", pilot
            )
            await pilot.pause(0.2)
            composer = app.query_one("#composer")
            composer.focus()
            await pilot.press("slash")
            await pilot.pause(0.15)
            assert app.palette_visible is True
            palette = app.query_one("#palette")
            assert palette.has_class("palette-open")
            assert "SLASH COMMANDS" in str(palette.render())
            assert "□" not in str(palette.render())
            # Hovering a row updates the selected palette index.
            await pilot.hover("#palette-row-1")
            await pilot.pause(0.1)
            assert app.palette_index == 1
            await pilot.hover("#palette-row-0")
            await pilot.pause(0.1)
            assert app.palette_index == 0
            row = app.query_one("#palette-row-0")
            assert row.command is not None and row.command.name == "/context"
            await pilot.click("#palette-row-0")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.pause(0.1)
            body = str(
                app.screen.query_one("#overlay-body", Static).render()
            )
            assert "Cache Prefix" in body
            assert "IMMUTABLE" in body
            hash_line = next(
                line for line in body.splitlines() if "Cache Prefix" in line
            )
            assert "[SEC_" not in hash_line
            match = re.search(r"hash ([0-9a-f]{8})", hash_line)
            assert match is not None, hash_line
            # Real deterministic hash, not a vault placeholder.
            assert match.group(1) in (app.state.pinned_hash or "")
            assert re.fullmatch(r"[0-9a-f]{12,64}", app.state.pinned_hash)
            # No duplicate legacy bottom panel exists behind the modal.
            assert app.state.command_panel_open is False
            assert list(app.query("#command-panel")) == []
            assert list(app.query("#command-panel-slot")) == []
            # Dismiss and cleanly exit.
            await pilot.press("q")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_command_overlay_close_button_and_backdrop_dismiss(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-pilot", pilot
            )
            await pilot.pause(0.2)
            composer = app.query_one("#composer")
            composer.value = "/context"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.pause(0.1)
            # Clicking the × / Tutup button closes the modal.
            await pilot.click("#overlay-close")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer.focus()
            composer.value = "/usage 1"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.pause(0.1)
            # Clicking inside the sheet does not dismiss it.
            await pilot.click("#overlay-body")
            await pilot.pause(0.1)
            assert isinstance(app.screen, CommandOverlayModal)
            # Clicking the dimmed backdrop outside the sheet dismisses it.
            await pilot.click(offset=(1, 1))
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer.focus()
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_clickable_top_status_and_hint_chips(tmp_path: Path) -> None:
    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-pilot", pilot
            )
            await pilot.pause(0.2)
            composer = app.query_one("#composer")

            # Composer-strip pills (by widget): [BUILD]/[PLAN], model, provider.
            top_bar = app.query_one("#top-bar")
            top_text = str(top_bar.render())
            assert "Δ DeltaHarness" in top_text
            assert "●" not in top_text
            assert "EXEC" not in top_text
            await pilot.click("#composer-lane-pill")
            await _wait_until(
                lambda: isinstance(app.screen, ModeSwitcherModal), pilot
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, ModeSwitcherModal), pilot
            )
            await pilot.click("#composer-model-pill")
            await _wait_until(lambda: isinstance(app.screen, PickerModal), pilot)
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, PickerModal), pilot
            )
            await pilot.click("#composer-provider-pill")
            await _wait_until(
                lambda: isinstance(app.screen, ConnectProviderModal), pilot
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, ConnectProviderModal), pilot
            )

            # Status-bar pills.
            status_bar = app.query_one("#status-bar")
            status_text = str(status_bar.render())
            ctx_col = status_text.find("ctx ")
            assert ctx_col >= 0
            await pilot.click("#status-bar", offset=(ctx_col + 2, 0))
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            assert "Rincian Konteks" in str(
                app.screen.query_one("#overlay-header", Static).render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.click("#status-est")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            assert "Laporan Usage" in str(
                app.screen.query_one("#overlay-header", Static).render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.click("#status-vault")
            await pilot.pause(0.2)
            assert app.inspector_tab == "Receipts"
            assert app._inspector_wide_open is True
            await pilot.click("#status-session")
            await _wait_until(
                lambda: isinstance(app.screen, SessionPickerModal), pilot
            )
            assert "PILIH SESI" in str(
                app.screen.query_one("#picker-results", Static).render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, SessionPickerModal), pilot
            )

            # Footer hint links: / commands, ctrl+b sidebar, esc overlay.
            composer.focus()
            footer = app.query_one("#transcript-footer")
            footer_text = str(footer.render())
            commands_col = footer_text.find("/ commands")
            assert commands_col >= 0
            pad_x = int(footer.content_region.x - footer.region.x)
            await pilot.click(
                "#transcript-footer", offset=(pad_x + commands_col + 1, 0)
            )
            await pilot.pause(0.15)
            assert app.palette_visible is True
            assert app.focused is composer
            await pilot.press("escape")
            await pilot.pause(0.15)
            assert app.palette_visible is False
            sidebar_col = footer_text.find("ctrl+b sidebar")
            assert sidebar_col >= 0
            inspector = app.query_one("#inspector-pane")
            before_visible = app._inspector_wide_open
            await pilot.click(
                "#transcript-footer", offset=(pad_x + sidebar_col + 1, 0)
            )
            await pilot.pause(0.15)
            assert app._inspector_wide_open is not before_visible
            assert inspector.display is app._inspector_wide_open
            composer.focus()
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_inspector_tab_widgets_are_clickable_and_single_row(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-pilot", pilot
            )
            await pilot.pause(0.2)
            await pilot.press("ctrl+b")
            await pilot.pause(0.2)
            tabs = list(app.query(InspectorTab))
            assert [tab.tab_label for tab in tabs] == list(
                render.INSPECTOR_ALL_TABS
            )
            tab_row = app.query_one("#inspector-tabs")
            assert tab_row.region.height == 2
            assert app.inspector_tab == "Kapsul"
            assert app.query_one("#inspector-tab-kapsul").has_class("active")
            assert app.query_one("#inspector-tab-kapsul").active is True
            assert app.query_one("#inspector-tab-kapsul").active is True
            await pilot.click("#inspector-tab-ledger")
            await pilot.pause(0.15)
            assert app.inspector_tab == "Ledger"
            assert app.query_one("#inspector-tab-ledger").has_class("active")
            assert not app.query_one("#inspector-tab-kapsul").has_class("active")
            assert app.query_one("#inspector-tab-kapsul").active is False
            body = str(
                app.query_one("#inspector-content", Static).render()
            )
            assert "FILE LEDGER" in body
            await pilot.click("#inspector-tab-receipts")
            await pilot.pause(0.15)
            assert app.inspector_tab == "Receipts"
            # All primary/deep tab chips (Usage, Agent, ...) are visible and clickable.
            await pilot.click("#inspector-tab-usage")
            await pilot.pause(0.15)
            assert app.inspector_tab == "Usage"
            assert app.query_one("#inspector-tab-usage").active is True
            await pilot.click("#inspector-tab-agent")
            await pilot.pause(0.15)
            assert app.inspector_tab == "Agent"
            assert app.query_one("#inspector-tab-agent").active is True
            # Keyboard parity for deep tabs still works.
            await pilot.press("ctrl+5")
            await pilot.pause(0.15)
            assert app.inspector_tab == "Plan"
            assert app.query_one("#inspector-tab-plan").has_class("active")
            # Kapsul body keeps BUDGET unclipped on a single tab row.
            await pilot.press("ctrl+1")
            await pilot.pause(0.15)
            kapsul = str(
                app.query_one("#inspector-content", Static).render()
            )
            assert "BUDGET" in kapsul
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_clicking_compact_tool_chip_opens_detail_modal(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "mod.py").write_text(
        "def add(a, b):\n    return a + b\n", encoding="utf-8"
    )
    calls: list[dict[str, Any]] = []
    tool_calls = [
        {
            "id": "call-chip-zoom",
            "type": "function",
            "function": {
                "name": "read_zoom",
                "arguments": json.dumps(
                    {"path": "mod.py", "level": "L2", "symbol": "add"}
                ),
            },
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chip",
                    "model": body["model"],
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": tool_calls,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 5},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chip-done",
                "model": body["model"],
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "selesai"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5},
            },
        )

    app = _make_app(tmp_path, handler)
    app._workspace = ws

    async def run() -> None:
        async with app.run_test(size=(130, 32)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-pilot", pilot
            )
            # Re-mount a worker bound to the workspace with mod.py.
            app.switch_session("S-interactive-chip")
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-chip", pilot
            )
            composer = app.query_one("#composer")
            composer.value = "cek mod.py"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and len(calls) >= 2
                and any(
                    e.kind == "assistant" and "selesai" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert "read_zoom (mod.py, level=L2, symbol=add)" in rendered
            assert "▸ ●" in rendered
            assert "def add" not in rendered
            await _click_transcript_needle(
                app, pilot, "read_zoom (mod.py, level=L2, symbol=add)"
            )
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            body = str(
                app.screen.query_one("#overlay-body", Static).render()
            )
            assert "Argumen" in body
            assert "Output" in body
            assert "def add(a, b)" in body
            assert "return a + b" in body
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            composer.focus()
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_model_slash_opens_clickable_picker_and_session_dialogs(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 32)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-pilot", pilot
            )
            composer = app.query_one("#composer")
            composer.value = "/model"
            await pilot.press("enter")
            await _wait_until(lambda: isinstance(app.screen, PickerModal), pilot)
            await pilot.pause(0.1)
            results = app.screen.query_one("#picker-results", Static)
            assert "PILIH MODEL" in str(results.render())
            # Click the second model row (line index 2 -> item 1).
            await pilot.click("#picker-results", offset=(3, 2))
            await pilot.pause(0.2)
            assert not isinstance(app.screen, PickerModal)
            # /session opens the session picker; /new opens the reset dialog.
            composer.value = "/session"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, SessionPickerModal), pilot
            )
            assert "PILIH SESI" in str(
                app.screen.query_one("#picker-results", Static).render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, SessionPickerModal), pilot
            )
            composer.value = "/new"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, NewSessionModal), pilot
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, NewSessionModal), pilot
            )
            composer.focus()
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_mascot_click_winks_without_stealing_focus_or_input(
    tmp_path: Path,
) -> None:
    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-interactive-pilot", pilot
            )
            await pilot.pause(0.2)
            composer = app.query_one("#composer")
            composer.value = "jangan hilang"
            composer.focus()
            await pilot.pause(0.1)
            tick_before = app.mascot_tick
            await pilot.click("#composer-mascot")
            await pilot.pause(0.15)
            assert app.mascot_click_count == 1
            assert app.mascot_tick > tick_before
            assert app._mascot_winking() is True
            assert composer.text == "jangan hilang"
            assert app.focused is composer
            # Clicking the hero mascot also stays playful and keeps input.
            await pilot.click("#hero")
            await pilot.pause(0.15)
            assert app.mascot_click_count == 2
            assert composer.text == "jangan hilang"
            await pilot.pause(1.0)
            assert app._mascot_winking() is False
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_cli_bare_launches_tui_and_repl_and_prompt_remain_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typer.testing import CliRunner

    import delta_harness.cli as cli_mod

    tui_calls: list[dict[str, Any]] = []
    session_calls: list[dict[str, Any]] = []

    class FakeTuiModule:
        TuiUnavailableError = RuntimeError

        @staticmethod
        def run_tui(**kwargs: Any) -> None:
            tui_calls.append(kwargs)

    def fake_run_session(**kwargs: Any) -> tuple[int, str]:
        session_calls.append(kwargs)
        return 0, ""

    monkeypatch.setattr(cli_mod, "tui_app_mod", FakeTuiModule)
    monkeypatch.setattr(cli_mod, "run_session", fake_run_session)
    runner = CliRunner()

    # Bare delta-harness launches the interactive TUI directly.
    result = runner.invoke(cli_mod.app, [])
    assert result.exit_code == 0, result.output
    assert len(tui_calls) == 1
    assert session_calls == []

    # --repl opts into the legacy line-by-line text REPL.
    result = runner.invoke(cli_mod.app, ["--repl"])
    assert result.exit_code == 0, result.output
    assert len(session_calls) == 1
    assert session_calls[0]["prompt"] is None
    assert session_calls[0]["non_interactive"] is False
    assert session_calls[0]["repl"] is True
    assert len(tui_calls) == 1

    # --prompt stays a headless one-shot scripting path.
    result = runner.invoke(cli_mod.app, ["-p", "hello"])
    assert result.exit_code == 0, result.output
    assert session_calls[-1]["prompt"] == "hello"
    assert len(tui_calls) == 1

    # Missing textual extra falls back to the text REPL.
    class MissingTuiModule:
        TuiUnavailableError = RuntimeError

        @staticmethod
        def run_tui(**kwargs: Any) -> None:
            raise RuntimeError("no textual")

    monkeypatch.setattr(cli_mod, "tui_app_mod", MissingTuiModule)
    result = runner.invoke(cli_mod.app, [])
    assert result.exit_code == 0, result.output
    assert len(session_calls) == 3
