"""Tests for Delta Cockpit Tahap 5 polish (v0.5): theme, keymap, search."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from delta_harness.cli import HarnessSession
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient
from delta_harness.tui import render
from delta_harness.tui.search import TranscriptMatch, search_transcript
from delta_harness.tui.state import (
    CockpitState,
    TranscriptEntry,
    reduce_event,
)
from delta_harness.tui import events as ev

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
ALLOWED_GLYPHS = set(
    "Δ·→←↑↓•›├└─━│█░▌▐▀▄▼▓✦✧◦▘▝●►■×□√✓▸"
)


@pytest.fixture(autouse=True)
def _restore_dark_theme():
    render.set_theme("dark")
    yield
    render.set_theme("dark")


def _assert_supported_glyphs(value: str) -> None:
    for char in value:
        if ord(char) < 128:
            continue
        assert char in ALLOWED_GLYPHS, f"unsupported glyph {char!r} in {value!r}"


def test_theme_palettes_normalize_and_switch_roundtrip() -> None:
    assert render.theme_name() == "dark"
    assert render.BG == render.THEME_DARK["BG"]
    assert render.normalize_theme_name("LIGHT") == "light"
    assert render.normalize_theme_name("unknown") == "dark"

    assert render.set_theme("light") == "light"
    assert render.theme_name() == "light"
    assert render.BG == render.THEME_LIGHT["BG"]
    assert render.TEXT == render.THEME_LIGHT["TEXT"]
    assert render.PANEL == render.THEME_LIGHT["PANEL"]
    for field in render.THEME_FIELDS:
        assert field in render.THEME_DARK
        assert field in render.THEME_LIGHT
        assert render.THEME_DARK[field] != render.THEME_LIGHT[field]

    assert render.set_theme("bogus") == "dark"
    assert render.theme_name() == "dark"
    assert render.BG == render.THEME_DARK["BG"]


def test_keymap_catalog_and_help_render() -> None:
    from delta_harness.tui import keymap
    from delta_harness.tui.app import CockpitApp

    entries = keymap.keymap_entries()
    assert entries
    keys = {entry.action for entry in entries}
    assert {
        "open_help",
        "open_search",
        "search_next_prev",
        "open_models",
        "open_sessions",
        "toggle_theme",
        "open_preferences",
        "toggle_inspector",
        "inspector_page",
    } <= keys
    groups = keymap.grouped_keymap()
    assert [group for group, _items in groups][:2] == ["Composer", "Navigasi"]

    app_keys = {str(getattr(binding, "key", "")) for binding in CockpitApp.BINDINGS}
    assert {
        "f1",
        "ctrl+f",
        "f3",
        "shift+f3",
        "ctrl+t",
        "ctrl+m",
        "ctrl+s",
        "ctrl+comma",
        "pageup",
        "pagedown",
    } <= app_keys

    help_text = str(render.render_keymap_help())
    assert "KEYMAP" in help_text
    assert "COMPOSER" in help_text
    assert "Ctrl+F" in help_text
    assert "F1" in help_text
    _assert_supported_glyphs(help_text)


def test_search_transcript_matches_case_insensitively_and_bounds_results() -> None:
    state = CockpitState()
    state.transcript = [
        TranscriptEntry(kind="user", text="halo dunia"),
        TranscriptEntry(
            kind="assistant",
            text="baris satu\nAda NEEDLE di sini\nbaris tiga",
            title="jawab",
        ),
        TranscriptEntry(
            kind="tool_result",
            text="needle lagi",
            title="read_zoom",
        ),
    ]
    matches = search_transcript(state, "needle")
    assert [(m.entry_index, m.kind, m.line_number) for m in matches] == [
        (1, "assistant", 2),
        (2, "tool_result", 1),
    ]
    assert all(isinstance(m, TranscriptMatch) for m in matches)
    assert "NEEDLE" in matches[0].snippet
    assert "jawab" == matches[0].title
    sensitive = search_transcript(state, "needle", case_sensitive=True)
    assert [m.entry_index for m in sensitive] == [2]
    assert search_transcript(state, "needle", limit=1)[0].entry_index == 2 or len(
        search_transcript(state, "needle", limit=1)
    ) == 1
    assert len(search_transcript(state, "needle", limit=1)) == 1
    assert search_transcript(state, "") == []
    assert search_transcript(state, "tidak-ada") == []


def test_render_keymap_and_search_results_safe() -> None:
    help_text = render.render_keymap_help()
    assert "[bold" not in str(help_text)

    matches = [
        TranscriptMatch(0, "assistant", "jawab", 2, "ada [bold red]needle[/]", "ada [bold red]needle[/]"),
    ]
    rendered = str(render.render_search_results("needle", matches, 0))
    assert "CARI TRANSCRIPT: needle" in rendered
    assert "1 hasil" in rendered
    assert "› [assistant] jawab L2:" in rendered
    assert "[bold red]needle[/]" in rendered
    _assert_supported_glyphs(rendered)

    empty = str(render.render_search_results("x", []))
    assert "Tidak ada hasil" in empty
    blank = str(render.render_search_results("", []))
    assert "Ketik kata kunci" in blank


def test_reducer_plan_event_drops_duplicate_streamed_assistant_entry() -> None:
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    state = CockpitState()
    reduce_event(
        state,
        ev.UserMessageEvent(
            text=vault.scrub("/plan ubah"), lane=vault.scrub("planner")
        ),
    )
    markdown = "PLAN-01\nTujuan: ubah target\nLangkah:\n1. edit"
    reduce_event(
        state,
        ev.StreamDeltaEvent(
            text=vault.scrub(markdown), lane=vault.scrub("planner")
        ),
    )
    reduce_event(
        state,
        ev.PlanEvent(
            plan_id=vault.scrub("PLAN-01"),
            version=1,
            status=vault.scrub("draft"),
            plan_markdown=vault.scrub(markdown),
            target_files=(vault.scrub("app.py"),),
            token_estimate=20,
            awaiting_approval=True,
            require_plan_approval=True,
        ),
    )
    plan_entries = [e for e in state.transcript if e.kind == "plan"]
    assistant_entries = [e for e in state.transcript if e.kind == "assistant"]
    assert len(plan_entries) == 1
    assert assistant_entries == []
    assert plan_entries[0].text == markdown


class _MockApp:
    pass


def _make_app(
    tmp_path: Path,
    *,
    answer: str = "alpha needle beta",
    config_path: Path | None = None,
):
    from delta_harness.tui.app import CockpitApp

    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    cfg_path = Path(config_path) if config_path is not None else CONFIG_PATH
    cfg = load_config(cfg_path)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "polish",
                "model": body["model"],
                "choices": [
                    {
                        "message": {"role": "assistant", "content": answer},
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
        cfg,
        usage_db_path=tmp_path / "global_usage.db",
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    return CockpitApp(
        config_path=cfg_path,
        workspace=ws,
        client=client,
        session_id="S-polish-pilot",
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


def test_pilot_theme_toggle_help_and_transcript_search(tmp_path: Path) -> None:
    from textual.widgets import Input, RichLog, Static
    from delta_harness.tui.app import HelpModal, SearchModal

    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 32)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-polish-pilot", pilot
            )
            assert app.theme_name == "dark"
            assert "theme-light" not in app.screen.classes
            composer = app.query_one("#composer")
            composer.value = "halo"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    e.kind == "assistant" and "needle" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            transcript = app.query_one("#transcript-pane", RichLog)
            before_text = "\n".join(strip.text for strip in transcript.lines)
            assert before_text.count("alpha needle beta") == 1

            # Theme light changes palette + widget class and replays transcript once.
            await pilot.press("ctrl+t")
            await pilot.pause(0.2)
            assert app.theme_name == "light"
            assert render.BG == render.THEME_LIGHT["BG"]
            assert "theme-light" in app.screen.classes
            after_text = "\n".join(strip.text for strip in transcript.lines)
            assert after_text.count("alpha needle beta") == 1
            await pilot.press("ctrl+t")
            await pilot.pause(0.2)
            assert app.theme_name == "dark"
            assert render.BG == render.THEME_DARK["BG"]
            assert "theme-light" not in app.screen.classes

            # F1 opens the keymap help overlay and Esc closes it.
            await pilot.press("f1")
            await pilot.pause(0.1)
            assert isinstance(app.screen, HelpModal)
            help_content = str(app.screen.query_one("#help-content", Static).render())
            assert "KEYMAP" in help_content
            assert "Ctrl+T" in help_content
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert not isinstance(app.screen, HelpModal)

            # Ctrl+F searches the transcript, Enter jumps and updates footer.
            await pilot.press("ctrl+f")
            await pilot.pause(0.1)
            assert isinstance(app.screen, SearchModal)
            search_input = app.screen.query_one("#search-input", Input)
            search_input.value = "needle"
            await pilot.pause(0.1)
            results = str(app.screen.query_one("#search-results", Static).render())
            assert "CARI TRANSCRIPT: needle" in results
            assert "hasil" in results
            assert "needle" in results
            await pilot.press("enter")
            await pilot.pause(0.2)
            assert not isinstance(app.screen, SearchModal)
            assert app.state.search_query == "needle"
            assert app.state.search_match_count >= 1
            footer = str(app.query_one("#transcript-footer").render())
            assert 'cari "needle"' in footer
            assert app.state.search_match_index == 0
            # F3 cycles search matches when there are multiple.
            if app.state.search_match_count > 1:
                await pilot.press("f3")
                await pilot.pause(0.1)
                assert app.state.search_match_index == 1
                await pilot.press("shift+f3")
                await pilot.pause(0.1)
                assert app.state.search_match_index == 0

            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_search_esc_keeps_previous_query_and_finds_nothing(tmp_path: Path) -> None:
    from textual.widgets import Input
    from delta_harness.tui.app import SearchModal

    app = _make_app(tmp_path, answer="tidak ada kata kunci")

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-polish-pilot", pilot
            )
            await pilot.press("ctrl+f")
            await pilot.pause(0.1)
            assert isinstance(app.screen, SearchModal)
            app.screen.query_one("#search-input", Input).value = "zzz"
            await pilot.pause(0.05)
            await pilot.press("escape")
            await pilot.pause(0.1)
            assert not isinstance(app.screen, SearchModal)
            assert app.state.search_query == ""
            assert app.state.search_match_count == 0
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_tui_preferences_single_source_project_vs_global(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.config import (
        ConfigError,
        PACKAGE_DEFAULT_CONFIG,
        resolve_config,
        save_tui_preferences,
        tui_preferences,
    )

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    project = tmp_path / "proj"
    project.mkdir()
    base = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    global_dir = home
    global_dir.mkdir(parents=True)
    global_cfg = dict(base)
    global_cfg["tui"] = {"theme": "light"}
    (global_dir / "config.json").write_text(
        json.dumps(global_cfg), encoding="utf-8"
    )
    project_cfg = dict(base)
    project_cfg["tui"] = {"theme": "dark"}
    project_path = project / "harness.config.json"
    project_path.write_text(json.dumps(project_cfg), encoding="utf-8")

    # Project config wins as the single source; global tui is not merged.
    resolved = resolve_config(start=project)
    assert resolved.source == "project"
    assert tui_preferences(resolved.data) == {"theme": "dark"}

    saved = save_tui_preferences(
        project_path, {"theme": "light"}, source="project"
    )
    assert saved == project_path.resolve()
    assert json.loads(project_path.read_text(encoding="utf-8"))["tui"]["theme"] == "light"
    # Global config untouched.
    assert json.loads((global_dir / "config.json").read_text(encoding="utf-8"))["tui"]["theme"] == "light"

    # Without a project config the global source is used; saving updates it.
    resolved_global = resolve_config(start=tmp_path)
    assert resolved_global.source == "global"
    assert tui_preferences(resolved_global.data) == {"theme": "light"}
    saved_global = save_tui_preferences(
        resolved_global.path, {"theme": "dark"}, source="global"
    )
    assert saved_global == (global_dir / "config.json").resolve()
    assert json.loads((global_dir / "config.json").read_text(encoding="utf-8"))["tui"]["theme"] == "dark"

    # Invalid theme is rejected during validation.
    bad = project / "bad.json"
    bad_data = json.loads(project_path.read_text(encoding="utf-8"))
    bad_data["tui"] = {"theme": "neon"}
    bad.write_text(json.dumps(bad_data), encoding="utf-8")
    with pytest.raises(ConfigError):
        resolve_config(bad)
    with pytest.raises(ConfigError):
        save_tui_preferences(project_path, {"theme": "neon"}, source="project")

    # Package source creates a complete global config rather than editing the
    # packaged default in place.
    saved_package = save_tui_preferences(
        PACKAGE_DEFAULT_CONFIG, {"theme": "light"}, source="package"
    )
    assert saved_package.parent == home.resolve()
    created = json.loads(saved_package.read_text(encoding="utf-8"))
    assert created["tui"]["theme"] == "light"
    assert "models" in created
    # Package defaults have no gateway field (provider-agnostic)
    assert "gateway" not in created
    assert tui_preferences(resolve_config(start=tmp_path).data) == {
        "theme": "light"
    }


def _write_temp_config(tmp_path: Path, *, extra: dict[str, Any] | None = None) -> Path:
    base = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    base.setdefault("runtime", {})["global_usage_db"] = None
    if extra:
        base.update(extra)
    target = tmp_path / "harness.config.json"
    target.write_text(json.dumps(base, indent=2), encoding="utf-8")
    return target


def test_pilot_preferences_modal_saves_theme_to_active_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Button
    from delta_harness.tui.app import PreferencesModal

    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config_path = _write_temp_config(tmp_path)
    app = _make_app(tmp_path, config_path=config_path)

    async def run() -> None:
        async with app.run_test(size=(130, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-polish-pilot", pilot
            )
            await pilot.press("ctrl+comma")
            await pilot.pause(0.1)
            assert isinstance(app.screen, PreferencesModal)
            summary = str(app.screen.query_one("#prefs-summary").render())
            assert "PREFERENSI TUI" in summary
            assert "project" in summary
            assert "tanpa merge" in summary
            await pilot.click(app.screen.query_one("#prefs-theme-toggle", Button))
            await pilot.pause(0.05)
            info = str(app.screen.query_one("#prefs-theme-info").render())
            assert "Tema dipilih: light" in info
            await pilot.click(app.screen.query_one("#prefs-save", Button))
            await _wait_until(
                lambda: "Preferensi TUI disimpan" in app.state.notice_text
                or any(
                    "Preferensi TUI disimpan" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.1)
            assert app.theme_name == "light"
            assert render.BG == render.THEME_LIGHT["BG"]
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            assert saved["tui"]["theme"] == "light"
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())

    # A new app instance reads the saved preference from the same config source.
    app2 = _make_app(tmp_path, config_path=config_path)
    assert app2.theme_name == "light"
    assert render.BG == render.THEME_LIGHT["BG"]


def test_pilot_model_picker_lists_and_switches_model(tmp_path: Path) -> None:
    from textual.widgets import Input, Static
    from delta_harness.tui.app import PickerModal

    app = _make_app(tmp_path)

    async def run() -> None:
        async with app.run_test(size=(130, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-polish-pilot", pilot
            )
            original_model = app.state.model_id
            await pilot.press("ctrl+m")
            await pilot.pause(0.1)
            assert isinstance(app.screen, PickerModal)
            heading = str(app.screen.query_one("#picker-results", Static).render())
            assert "PILIH MODEL" in heading
            assert "9router:" in heading
            # Find a configured model that differs from the active one.
            assert app.worker is not None
            options = app.worker.list_models()
            target = next(
                option
                for option in options
                if option["id"] != original_model
            )
            picker_input = app.screen.query_one("#picker-input", Input)
            picker_input.value = target["id"]
            await pilot.pause(0.1)
            filtered = str(app.screen.query_one("#picker-results", Static).render())
            assert target["id"] in filtered
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.model_id == target["id"],
                pilot,
            )
            await pilot.pause(0.2)
            assert app.state.model_id == target["id"]
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_pilot_session_picker_lists_and_switches_sessions(tmp_path: Path) -> None:
    from textual.widgets import Input, RichLog, Static
    from delta_harness.tui.app import SessionPickerModal

    config = load_config(CONFIG_PATH)
    ws = tmp_path / "ws"
    ws.mkdir()
    ledger_path = tmp_path / "ledger.db"
    usage_db = tmp_path / "usage.db"

    # Pre-create an older session in the same ledger with the same binding.
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": "old",
                "model": body["model"],
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "jawaban sesi lama",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            },
        )

    old_client = NineRouterClient(
        config,
        usage_db_path=usage_db,
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    old = HarnessSession(
        config=config,
        config_path=CONFIG_PATH,
        workspace=ws,
        client=old_client,
        interactive=True,
        session_id="S-old-session",
        ledger_path=ledger_path,
        usage_db_path=usage_db,
        stream=False,
    )
    try:
        assert old.process_message("halo lama") == "jawaban sesi lama"
    finally:
        old.close()

    app = _make_app(tmp_path)
    app._ledger_path = ledger_path
    app._usage_db_path = usage_db

    async def run() -> None:
        async with app.run_test(size=(130, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-polish-pilot", pilot
            )
            composer = app.query_one("#composer")
            composer.value = "halo baru"
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.busy is False
                and any(
                    e.kind == "assistant" and "needle" in e.text
                    for e in app.state.transcript
                ),
                pilot,
            )
            await pilot.pause(0.2)
            await pilot.press("ctrl+s")
            await pilot.pause(0.15)
            assert isinstance(app.screen, SessionPickerModal)
            listed = str(app.screen.query_one("#picker-results", Static).render())
            assert "PILIH SESI" in listed
            assert "S-old-session" in listed
            assert "S-polish-pilot" in listed
            picker_input = app.screen.query_one("#picker-input", Input)
            picker_input.value = "S-old-session"
            await pilot.pause(0.1)
            await pilot.press("enter")
            await _wait_until(
                lambda: app.state.session_id == "S-old-session",
                pilot,
            )
            await pilot.pause(0.3)
            assert app.state.session_id == "S-old-session"
            assert app.worker is not None and app.worker.session is not None
            assert app.worker.session.session_id == "S-old-session"
            # The new session transcript is empty/cleared in the UI.
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert "halo baru" not in rendered
            top = str(app.query_one("#top-bar").render())
            status = str(app.query_one("#status-bar").render())
            assert "S-old-session" in status
            assert "Δ DeltaHarness" in top
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())

