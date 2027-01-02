"""Regression tests for the v0.5 branch audit fixes."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from rich.cells import cell_len

from delta_harness.compiler.vault import LocalTokenVault, ScrubbedText
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient
from delta_harness.tools import (
    PathGuard,
    ToolDenied,
    shell,
    write_file,
)
from delta_harness.tools.base import ephemeral_ledger
from delta_harness.tools.files import _resolve
from delta_harness.tui import events as ev
from delta_harness.tui import mascot, render
from delta_harness.tui.app import (
    CockpitApp,
    ConnectModelModal,
    ConnectProviderModal,
    ConnectUrlModal,
    HelpModal,
    LearningsModal,
    PickerModal,
    SessionPickerModal,
    SettingsHubModal,
    ThinkingLevelModal,
)
from delta_harness.tui.state import CockpitState, reduce_event

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
DUMMY_KEY = "unit-test-" + "audit-key-1234567890"


def _vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )


def _config() -> dict[str, Any]:
    return {
        "providers": {
            "openai": {
                "type": "openai-compatible",
                "base_url": "https://api.openai.com/v1",
                "api_key": "{env:OPENAI_API_KEY}",
            },
            "openrouter": {
                "type": "openai-compatible",
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "{env:OPENROUTER_API_KEY}",
            },
        },
        "models": {
            "planner": {
                "id": "gpt-5",
                "provider": "openai",
                "context_limit": 120000,
                "output_limit": 16000,
                "reasoning_effort": "low",
            },
            "executor": {
                "id": "gpt-5",
                "provider": "openai",
                "context_limit": 120000,
                "output_limit": 16000,
                "reasoning_effort": "low",
            },
        },
        "guard": {
            "max_turns_per_task": 30,
            "max_tokens_per_task": 500000,
            "max_same_error": 3,
        },
        "runtime": {"default_mode": "coding"},
    }


def _ok_response(model: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "audit",
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10},
        },
    )


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for cockpit state")
        await pilot.pause(0.05)


def _make_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cfg: dict[str, Any] | None = None,
    session_id: str = "S-audit",
) -> tuple[CockpitApp, Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", DUMMY_KEY)
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg or _config()), encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        return _ok_response(payload["model"])

    client = NineRouterClient(
        load_config(config_path),
        usage_db_path=tmp_path / "global_usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    app = CockpitApp(
        config_path=config_path,
        workspace=ws,
        client=client,
        session_id=session_id,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    return app, ws


# 1. StartupErrorEvent in reducer / TUI -------------------------------------


def test_startup_error_event_is_reduced_safely_and_rejects_raw_string() -> None:
    vault = _vault()
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
    text = vault.scrub(f"Session error: bad config {secret}")
    state = CockpitState()
    reduce_event(state, ev.StartupErrorEvent(text=text))
    assert state.connection == "error"
    assert state.last_failed is True
    assert secret not in text.text
    assert state.notice_text == text.text
    assert any(entry.kind == "error" and text.text in entry.text for entry in state.transcript)
    with pytest.raises(TypeError):
        reduce_event(CockpitState(), ev.StartupErrorEvent(text="raw string"))


def test_pilot_startup_error_event_renders_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config()
    del cfg["models"]["executor"]["context_limit"]
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    client = NineRouterClient(
        _config(),
        usage_db_path=tmp_path / "global_usage.db",
        vault=_vault(),
        transport=httpx.MockTransport(
            lambda request: _ok_response(
                json.loads(request.content.decode("utf-8"))["model"]
            )
        ),
        retry_backoff_sec=0.0,
        max_retries=0,
    )
    app = CockpitApp(
        config_path=config_path,
        workspace=ws,
        client=client,
        session_id="S-audit-bad",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        async with app.run_test(size=(100, 28)) as pilot:
            await _wait_until(
                lambda: any(
                    entry.kind == "error"
                    and "Session error" in entry.text
                    for entry in app.state.transcript
                ),
                pilot,
            )
            rendered = "\n".join(
                strip.text for strip in app.query_one("#transcript-pane").lines
            )
            assert "Session error" in rendered

    asyncio.run(run())


# 2. SessionPickerModal confirmation + rename key guards --------------------


def test_session_picker_delete_requires_confirmation_and_rename_ignores_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ws = _make_app(tmp_path, monkeypatch, session_id="S-audit-sessions")

    async def seed() -> None:
        worker = app.worker
        assert worker is not None

        def run_seed() -> None:
            conn = worker.session.conn
            conn.execute(
                "INSERT INTO sessions (session_id, active_mode, status, pinned_prefix_hash) "
                "VALUES ('S-old', 'coding', 'completed', 'h')"
            )
            conn.execute(
                "INSERT INTO sessions (session_id, active_mode, status, pinned_prefix_hash) "
                "VALUES ('S-other', 'coding', 'completed', 'h')"
            )
            conn.commit()

        await asyncio.to_thread(worker._call, run_seed)

    async def count(sid: str) -> int:
        return await asyncio.to_thread(
            app.worker._call,
            lambda: app.worker.session.conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE session_id=?", (sid,)
            ).fetchone()[0],
        )

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-audit-sessions", pilot
            )
            await seed()
            composer = app.query_one("#composer")
            composer.value = "/sessions"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, SessionPickerModal), pilot
            )
            picker = app.screen
            index = next(
                i
                for i, item in enumerate(picker._filtered)
                if item["label"] == "S-old"
            )
            picker._selected = index
            picker._refresh()
            await pilot.pause(0.1)

            await pilot.click("#session-picker-rename")
            await pilot.pause(0.1)
            assert picker._mode == "rename"
            before = picker._selected
            rename_input = picker.query_one("#session-rename-input")
            rename_input.value = "Renamed old"
            rename_input.cursor_position = 0
            rename_input.focus()
            await pilot.pause(0.05)
            await pilot.press("down")
            await pilot.press("up")
            await pilot.press("ctrl+d")
            await pilot.pause(0.1)
            assert picker._mode == "rename"
            assert picker._selected == before
            assert await count("S-old") == 1
            assert rename_input.value == "enamed old"
            picker.action_delete()
            await pilot.pause(0.1)
            assert picker._mode == "rename"
            assert picker._selected == before
            assert await count("S-old") == 1

            picker.action_cancel()
            await pilot.pause(0.1)
            assert picker._mode == "list"

            picker._selected = index
            picker._refresh()
            await pilot.click("#session-picker-delete")
            await pilot.pause(0.15)
            assert picker._mode == "delete"
            assert "Delete S-old?" in str(
                picker.query_one("#session-picker-notice").render()
            )
            assert await count("S-old") == 1

            await pilot.click("#session-picker-delete")
            await _wait_until(lambda: picker._mode == "list", pilot)
            assert await count("S-old") == 0
            await pilot.press("escape")

    asyncio.run(run())


# 3. Shell literal percent specifiers ----------------------------------------


def test_shell_allows_literal_percent_formats_but_blocks_windows_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    shell_mod = importlib.import_module("delta_harness.tools.shell")

    monkeypatch.setattr(
        shell_mod.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout="ok\n", stderr=""
        ),
    )
    ws = tmp_path / "ws"
    ws.mkdir()
    cfg = load_config(CONFIG_PATH)
    vault = _vault()
    for command in ("printf '%s\\n' 'ok'", "date +%Y-%m-%d"):
        pointer = shell(
            command,
            vault=vault,
            config=cfg,
            workspace=ws,
            confirm_fn=lambda _p: True,
        )
        assert pointer.startswith("[RCPT-")
    with pytest.raises(ToolDenied) as excinfo:
        shell(
            "printf '%s\\n' '%TEMP%\\evil.txt'",
            vault=vault,
            config=cfg,
            workspace=ws,
            confirm_fn=lambda _p: True,
        )
    assert excinfo.value.code == "path_denied"


# 4. ThinkingLevelModal arrows only move highlight ---------------------------


def test_thinking_modal_arrows_move_highlight_and_enter_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.app import App

    class Host(App[None]):
        CSS = CockpitApp.CSS

        def __init__(self) -> None:
            super().__init__()
            self.results: list[Any] = []

        def on_mount(self) -> None:
            self.push_screen(
                ThinkingLevelModal(
                    levels=["low", "medium", "high"],
                    current="low",
                    enabled=True,
                ),
                lambda result: self.results.append(result),
            )

    host = Host()

    async def run() -> None:
        async with host.run_test(size=(100, 28)) as pilot:
            await pilot.pause(0.15)
            modal = host.screen
            assert isinstance(modal, ThinkingLevelModal)
            await pilot.press("down")
            await pilot.pause(0.1)
            assert isinstance(host.screen, ThinkingLevelModal)
            assert modal._selected_level == "medium"
            assert "▸ medium" in str(modal.query_one("#thinking-level-medium").label)
            await pilot.press("down")
            await pilot.pause(0.1)
            assert modal._selected_level == "high"
            assert host.results == []
            await pilot.press("enter")
            await _wait_until(lambda: host.results == ["high"], pilot)
            assert not isinstance(host.screen, ThinkingLevelModal)

    asyncio.run(run())


# 5. ConnectProviderModal Enter honors filtered highlight --------------------


def test_connect_provider_enter_uses_filtered_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.app import App

    choices = [
        {"name": "openai", "kind": "official"},
        {"name": "openrouter", "kind": "official"},
        {"name": "zai", "kind": "official"},
    ]

    class Host(App[None]):
        CSS = CockpitApp.CSS

        def __init__(self) -> None:
            super().__init__()
            self.results: list[Any] = []

        def on_mount(self) -> None:
            self.push_screen(
                ConnectProviderModal(choices=choices),
                lambda result: self.results.append(result),
            )

    host = Host()

    async def push_again() -> None:
        host.push_screen(
            ConnectProviderModal(choices=choices),
            lambda result: host.results.append(result),
        )

    async def run() -> None:
        async with host.run_test(size=(100, 28)) as pilot:
            await pilot.pause(0.15)
            modal = host.screen
            assert isinstance(modal, ConnectProviderModal)
            inp = modal.query_one("#connect-provider-input")
            inp.value = "open"
            await pilot.pause(0.1)
            await pilot.press("down")
            await pilot.press("enter")
            await _wait_until(lambda: len(host.results) >= 1, pilot)
            assert host.results[0] == {"provider": "openrouter"}

            await push_again()
            await pilot.pause(0.15)
            modal = host.screen
            assert isinstance(modal, ConnectProviderModal)
            inp = modal.query_one("#connect-provider-input")
            inp.value = "ai"
            await pilot.pause(0.1)
            await pilot.press("enter")
            await _wait_until(lambda: len(host.results) >= 2, pilot)
            assert host.results[1] == {"provider": "openai"}

    asyncio.run(run())


# 6 & 7. LearningsModal backend failure, pending header, scope, /learnings args


def test_learnings_modal_failure_keeps_state_and_args_reach_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ws = _make_app(tmp_path, monkeypatch, session_id="S-audit-learn")

    async def seed() -> None:
        worker = app.worker
        assert worker is not None

        def run_seed() -> None:
            conn = worker.session.conn
            conn.execute(
                "INSERT INTO agent_learnings "
                "(learning_id, signature_hash, category, scope_tags, "
                "rule_line_scrubbed, hits, tier_status) "
                "VALUES ('L-a1', 'h1', 'code_error', 'py/shell', "
                "'pytest failed | fix it', 2, 'proposed')"
            )
            conn.commit()

        await asyncio.to_thread(worker._call, run_seed)

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-audit-learn", pilot
            )
            await seed()
            composer = app.query_one("#composer")
            composer.value = "/learnings"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, LearningsModal), pilot
            )
            modal = app.screen
            assert "1 pending approval" in str(
                modal.query_one("#learnings-header").render()
            )
            assert "py/shell" in str(
                modal.query_one(".learning-card-header").render()
            )

            original = app.worker.decide_learning

            def boom(*_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("backend down")

            monkeypatch.setattr(app.worker, "decide_learning", boom)
            await pilot.click("#learning-approve-0")
            await pilot.pause(0.2)
            assert modal.rows[0]["status"] == "proposed"
            assert "backend down" in str(
                modal.query_one("#learnings-detail").render()
            )
            assert "1 pending approval" in str(
                modal.query_one("#learnings-header").render()
            )
            assert modal.query_one("#learning-approve-0").disabled is False

            monkeypatch.setattr(app.worker, "decide_learning", original)
            await pilot.click("#learning-approve-0")
            await _wait_until(
                lambda: modal.rows[0]["status"] == "hot_md", pilot
            )
            assert "0 pending approval" in str(
                modal.query_one("#learnings-header").render()
            )
            header = str(modal.query_one(".learning-card-header").render())
            assert "hot_md" in header
            assert "py/shell" in header
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, LearningsModal), pilot
            )

            sent: list[str] = []
            monkeypatch.setattr(
                app.worker, "command", lambda text: sent.append(text)
            )
            composer.value = "/learnings view"
            await pilot.press("enter")
            await pilot.pause(0.1)
            assert sent == ["/learnings view"]
            assert not isinstance(app.screen, LearningsModal)
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# 8. Global shortcuts do not leak through open modals ------------------------


def test_global_shortcuts_ignored_while_modal_is_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ws = _make_app(tmp_path, monkeypatch, session_id="S-audit-shortcuts")

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-audit-shortcuts", pilot
            )
            before_inspector = app._inspector_wide_open
            await pilot.press("f1")
            await _wait_until(lambda: isinstance(app.screen, HelpModal), pilot)
            for key in (
                "ctrl+p",
                "ctrl+b",
                "ctrl+1",
                "ctrl+2",
                "ctrl+3",
                "ctrl+4",
                "ctrl+5",
                "ctrl+6",
                "ctrl+7",
                "ctrl+8",
                "ctrl+r",
            ):
                await pilot.press(key)
            await pilot.pause(0.1)
            assert isinstance(app.screen, HelpModal)
            assert app.palette_visible is False
            assert app._inspector_wide_open is before_inspector
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, HelpModal), pilot
            )
            await pilot.click("#status-settings")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )
            hub = app.screen
            assert hub.sidebar_on == app._inspector_wide_open
            await pilot.press("ctrl+b")
            await pilot.pause(0.1)
            assert isinstance(app.screen, SettingsHubModal)
            assert hub.sidebar_on == app._inspector_wide_open
            assert str(hub.query_one("#settings-sidebar-toggle").label) == (
                "ON" if hub.sidebar_on else "OFF"
            )
            await pilot.press("escape")
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# 9. Deferred connect model modal does not stack on confirmation --------------


def test_connect_model_modal_defers_until_confirmation_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ws = _make_app(tmp_path, monkeypatch, session_id="S-audit-connect")

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-audit-connect", pilot
            )
            app._active_modal = SimpleNamespace(is_attached=False)
            app._modal_pending_request = SimpleNamespace(request_id=42)
            app._open_connect_model_modal(
                "openai", "openai", ["gpt-5"], "gpt-5"
            )
            await pilot.pause(0.1)
            assert not isinstance(app.screen, ConnectModelModal)
            assert app._pending_connect_model is not None
            app._active_modal = None
            app._modal_pending_request = None
            await _wait_until(
                lambda: isinstance(app.screen, ConnectModelModal), pilot
            )
            assert app._pending_connect_model is None
            await pilot.press("escape")
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# 10. PalettePopover header/more clicks do not activate row 0 ----------------


def test_palette_header_click_does_not_execute_first_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, _ws = _make_app(tmp_path, monkeypatch, session_id="S-audit-palette")

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-audit-palette", pilot
            )
            composer = app.query_one("#composer")
            composer.focus()
            await pilot.press("slash")
            await _wait_until(lambda: app.palette_visible, pilot)
            await pilot.click("#palette-header")
            await pilot.pause(0.15)
            assert app.palette_visible is True
            assert composer.text == "/"
            assert app._active_modal is None
            assert app._text_modal_open() is False
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# 11. Picker click mapping does not break on wrapped rows --------------------


def test_picker_and_session_picker_click_mapping_with_long_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.app import App
    from textual.widgets import Static

    long_a = "item-a-" + ("A" * 180)
    long_b = "item-b-" + ("B" * 180)
    items = [
        {"label": long_a, "detail": "detail " * 40, "value": "a"},
        {"label": long_b, "detail": "detail " * 40, "value": "b"},
    ]

    class Host(App[None]):
        CSS = CockpitApp.CSS

        def __init__(self) -> None:
            super().__init__()
            self.results: list[Any] = []

        def on_mount(self) -> None:
            self.push_screen(
                PickerModal(title="Pilih " + ("panjang " * 30), items=items),
                lambda result: self.results.append(result),
            )

    host = Host()

    async def run() -> None:
        async with host.run_test(size=(80, 28)) as pilot:
            await pilot.pause(0.2)
            modal = host.screen
            assert isinstance(modal, PickerModal)
            results = modal.query_one("#picker-results", Static)
            rendered = str(results.render())
            lines = rendered.splitlines()
            assert len(lines) == 3  # header + 2 items, no wrapping
            assert all(
                cell_len(line) <= int(results.content_region.width)
                for line in lines
            )
            await pilot.click("#picker-results", offset=(3, 2))
            await _wait_until(lambda: host.results == ["b"], pilot)

            session_items = [
                {
                    "label": "S-item-a",
                    "title": "Title " + ("A" * 160),
                    "detail": "detail " * 30,
                    "value": "S-item-a",
                },
                {
                    "label": "S-item-b",
                    "title": "Title " + ("B" * 160),
                    "detail": "detail " * 30,
                    "value": "S-item-b",
                },
            ]
            host.push_screen(
                SessionPickerModal(items=session_items),
                lambda result: host.results.append(result),
            )
            await pilot.pause(0.2)
            session_modal = host.screen
            assert isinstance(session_modal, SessionPickerModal)
            results = session_modal.query_one("#picker-results", Static)
            lines = str(results.render()).splitlines()
            assert len(lines) == 3
            assert all(
                cell_len(line) <= int(results.content_region.width)
                for line in lines
            )
            await pilot.click("#picker-results", offset=(3, 2))
            await _wait_until(
                lambda: len(host.results) == 2, pilot
            )
            assert host.results[-1] == {
                "action": "switch",
                "session_id": "S-item-b",
            }

    asyncio.run(run())


# 12. Mascot frame widths stay constant --------------------------------------


def test_mascot_all_frames_have_constant_width() -> None:
    widths: set[int] = set()
    line_widths: set[int] = set()
    for state in list(mascot.MASCOT_STATES) + list(mascot.THINKING_LEVELS):
        for tick in range(12):
            lines = mascot.mascot_frame_lines(state, tick)
            assert len(lines) == 4
            widths.add(max(cell_len(line) for line in lines))
            line_widths.update(cell_len(line) for line in lines)
    assert len(widths) == 1
    assert len(line_widths) == 1


# 13. ConnectUrlModal warning slot keeps buttons from moving -----------------


def test_connect_url_modal_warning_does_not_shift_button(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.app import App

    class Host(App[None]):
        CSS = CockpitApp.CSS

        def on_mount(self) -> None:
            self.push_screen(
                ConnectUrlModal(
                    provider="openai",
                    auth_name="openai",
                    base_url="https://api.openai.com/v1",
                    official_url="https://api.openai.com/v1",
                )
            )

    host = Host()

    async def run() -> None:
        async with host.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.2)
            modal = host.screen
            assert isinstance(modal, ConnectUrlModal)
            button = modal.query_one("#connect-url-save")
            before_y = int(button.region.y)
            inp = modal.query_one("#connect-url-input")
            inp.value = "https://evil.example.com/v1"
            await pilot.pause(0.2)
            warning = str(modal.query_one("#connect-url-warning").render())
            assert "PERINGATAN" in warning
            assert int(button.region.y) == before_y

    asyncio.run(run())


# 14/15/16. Dead code, compact footer, and no hardcoded Windows usage path ----


def test_hero_and_hint_cleanup_and_compact_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import delta_harness.tui.app as app_mod

    assert not hasattr(app_mod, "HintBar")
    app, _ws = _make_app(tmp_path, monkeypatch, session_id="S-audit-footer")

    async def run() -> None:
        async with app.run_test(size=(60, 20)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-audit-footer", pilot
            )
            footer = app.query_one("#transcript-footer")
            footer_text = str(footer.render())
            assert len(footer_text) <= int(footer.content_region.width)
            assert "cache prefix terkunci" in footer_text
            assert "/ commands" in footer_text
            assert not footer_text.rstrip().endswith("..")
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_default_configs_have_no_hardcoded_windows_usage_path() -> None:
    paths = [
        Path(__file__).resolve().parent.parent
        / "src"
        / "delta_harness"
        / "default_config.json",
        Path(__file__).resolve().parent / "fixtures" / "harness.config.json",
        Path(__file__).resolve().parent
        / "fixtures"
        / "harness_bench_ab.config.json",
    ]
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "D:\\\\" not in text and "D:/" not in text
        data = json.loads(text)
        assert data["runtime"]["global_usage_db"] is None


def test_patch_helpers_reject_raw_windows_prefix_on_every_platform(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(ToolDenied):
        _resolve("\\\\?\\" + str(ws / "note.txt"), ws)
    with pytest.raises(ToolDenied):
        _resolve("\\\\.\\NUL", ws)
    # Shell traversal using Windows separators is denied on POSIX too.
    with pytest.raises(ToolDenied) as excinfo:
        shell(
            "Set-Content -Path '..\\outside\\new.txt' -Value 'PWNED'",
            vault=_vault(),
            config=load_config(CONFIG_PATH),
            workspace=ws,
            confirm_fn=lambda _p: pytest.fail("must not confirm denied path"),
        )
    assert excinfo.value.code == "path_denied"
    assert "outside_workspace" in str(excinfo.value)
