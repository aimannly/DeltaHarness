"""End-to-end coverage for the v0.5 TUI full revamp.

Covers thinking-level auto-detection / wire mapping, penguin animations,
composer layout, settings hub subviews, interactive modals, session
rename/delete, learnings cards, the clean /new canvas and S-... vault IDs.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient
from delta_harness.tui import extras as extras_mod
from delta_harness.tui import mascot, render, thinking as thinking_mod
from delta_harness.tui.app import (
    CockpitApp,
    CommandOverlayModal,
    ConnectProviderModal,
    ConnectUrlModal,
    HelpModal,
    InspectorTab,
    LearningsModal,
    McpServersModal,
    ModeSwitcherModal,
    NewSessionModal,
    PluginsModal,
    SessionPickerModal,
    SettingsHubModal,
    SkillsModal,
    ThinkingLevelModal,
)

DUMMY_KEY = "unit-test-" + "revamp-key-1234567890"
DUMMY_OPENROUTER = "unit-test-" + "openrouter-key-123456"


def _ok_response(model: str, content: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "final",
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 10,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
        },
    )


async def _wait_until(predicate: Any, pilot: Any, timeout: float = 8.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("timed out waiting for cockpit state")
        await pilot.pause(0.05)


def _config(
    *,
    executor_model: str = "gpt-5",
    executor_effort: str = "low",
    supported: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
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
                "id": executor_model,
                "provider": "openai",
                "context_limit": 120000,
                "output_limit": 16000,
                "reasoning_effort": executor_effort,
            },
        },
        "guard": {
            "max_turns_per_task": 30,
            "max_tokens_per_task": 500000,
            "max_same_error": 3,
        },
        "runtime": {"default_mode": "coding"},
    }
    if supported is not None:
        cfg["models"]["executor"]["supported_effort"] = list(supported)
    if extra:
        cfg.update(extra)
    return cfg


def _make_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cfg: dict[str, Any] | None = None,
    handler: Any = None,
    session_id: str = "S-final",
    skills: dict[str, str] | None = None,
) -> tuple[CockpitApp, Path, Path]:
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", DUMMY_KEY)
    monkeypatch.setenv("OPENROUTER_API_KEY", DUMMY_OPENROUTER)
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    for relative, body in (skills or {}).items():
        path = ws / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg or _config()), encoding="utf-8")

    if handler is None:

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            return _ok_response(payload["model"])

    client = NineRouterClient(
        load_config(config_path),
        usage_db_path=tmp_path / "global_usage.db",
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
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
    return app, ws, config_path


# ---------------------------------------------------------------------------
# Pure thinking resolution + mascot animations + session IDs
# ---------------------------------------------------------------------------


def _thinking_session(
    config: dict[str, Any], *, model: str, effort: str
) -> Any:
    binding = SimpleNamespace(
        provider_key="openai",
        provider="openai",
        model_id=model,
        base_url="https://api.openai.com/v1",
        protocol="openai-compatible",
        reasoning_effort=effort,
        role="executor",
    )
    return SimpleNamespace(
        lane="executor", config=config, binding=binding, client=None
    )


def test_thinking_explicit_auto_unsupported_downgrade_and_wire() -> None:
    explicit = thinking_mod.resolve_thinking_state(
        _thinking_session(
            _config(executor_model="gpt-5", supported=["low", "high"]),
            model="gpt-5",
            effort="low",
        )
    )
    assert explicit.enabled is True
    assert explicit.auto is False
    assert explicit.source == "provider"
    assert explicit.supported == ("low", "high")
    assert explicit.display == "low"
    assert dict(explicit.wire_fields) == {"reasoning_effort": "low"}
    assert explicit.wire_effort == "low"
    assert explicit.wire_label == "reasoning_effort=low"

    auto = thinking_mod.resolve_thinking_state(
        _thinking_session(
            _config(executor_model="gpt-5.2", executor_effort="xhigh"),
            model="gpt-5.2",
            effort="xhigh",
        )
    )
    assert auto.enabled is True
    assert auto.auto is True
    assert auto.source in {"family", "preset"}
    assert auto.display == "xhigh"
    assert auto.wire_effort == "xhigh"
    assert auto.wire_label == "reasoning_effort=xhigh"

    unsupported = thinking_mod.resolve_thinking_state(
        _thinking_session(
            _config(executor_model="gpt-4o", executor_effort="high"),
            model="gpt-4o",
            effort="high",
        )
    )
    assert unsupported.enabled is False
    assert unsupported.display == "off"
    assert unsupported.supported == ()
    assert dict(unsupported.wire_fields) == {}
    assert unsupported.wire_effort is None
    assert unsupported.wire_label == "-"

    downgraded = thinking_mod.resolve_thinking_state(
        _thinking_session(
            _config(executor_model="gpt-5", supported=["low", "medium"]),
            model="gpt-5",
            effort="high",
        )
    )
    assert downgraded.enabled is True
    assert downgraded.requested == "high"
    assert downgraded.effective == "medium"
    assert downgraded.display == "medium"
    assert downgraded.wire_effort == "medium"
    assert "downgraded high -> medium" in downgraded.note

    assert (
        thinking_mod.nearest_supported_level("xhigh", ("low", "medium", "high"))
        == "high"
    )
    assert thinking_mod.nearest_supported_level("max", ("low", "high")) == "high"
    assert thinking_mod.nearest_supported_level("none", ("low", "medium")) == "low"


def test_thinking_mascot_six_distinct_penguin_animations() -> None:
    assert mascot.THINKING_LEVELS == (
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert mascot.MASCOT_STATES == ("idle", "thinking", "working", "done")
    frame_sets: dict[str, set[tuple[str, ...]]] = {}
    joined: dict[str, str] = {}
    for level in mascot.THINKING_LEVELS:
        frames = {
            mascot.thinking_mascot_frame_lines(level, tick)
            for tick in range(0, 24)
        }
        assert frames
        assert all(len(frame) == 4 for frame in frames)
        frame_sets[level] = frames
        joined[level] = "\n".join("\n".join(frame) for frame in sorted(frames))
        rendered = mascot.render_thinking_mascot(level, 0)
        assert len(rendered.plain.splitlines()) == 4
    assert len({repr(value) for value in frame_sets.values()}) == 6
    assert len(frame_sets["none"]) >= 2  # calm with blink
    assert "─" in joined["none"]
    assert "·" in joined["low"] and "?" not in joined["low"]
    assert "✦" not in joined["low"]
    assert "?" in joined["medium"]
    assert "✦" in joined["high"] or "✧" in joined["high"]
    assert "▐▓▓▌" not in joined["high"]
    assert "▐▓▓▌" in joined["xhigh"] and "!" not in joined["xhigh"]
    assert "▐▓▓▌" in joined["max"]
    assert "!" in joined["max"] and ("✦" in joined["max"] or "✧" in joined["max"])


@pytest.mark.parametrize(
    "session_id",
    [
        "S-a1b2c3d4e5f6a7b8",
        "S-5772bd3dea89",
        "S-pilot-geometry",
        "S-interactive-pilot",
    ],
)
def test_vault_keeps_delta_session_ids(session_id: str) -> None:
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    scrubbed = vault.scrub(f"session {session_id} started").text
    assert session_id in scrubbed


# ---------------------------------------------------------------------------
# Composer layout + 124x30 / 92x26 behavior
# ---------------------------------------------------------------------------


def test_pilot_composer_layout_footer_and_narrow_transcript(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    long_token = "L" * 260

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _ok_response(body["model"], long_token)

    app, _ws, _cfg = _make_app(
        tmp_path, monkeypatch, handler=handler, session_id="S-final-layout"
    )

    async def run() -> None:
        async with app.run_test(size=(124, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-final-layout", pilot
            )
            await pilot.pause(0.2)

            # Top bar keeps only the brand; no legacy connection dot/model.
            top = str(app.query_one("#top-bar").render())
            assert top.strip() == "Δ DeltaHarness v0.5"
            assert "●" not in top
            assert "EXEC" not in top
            assert "9router" not in top

            # Legacy command panel widgets are gone.
            assert list(app.query("#command-panel")) == []
            assert list(app.query("#command-panel-slot")) == []

            # Composer bottom strip: [BUILD]/[PLAN], model dropdown, provider.
            lane_pill = app.query_one("#composer-lane-pill")
            model_pill = app.query_one("#composer-model-pill")
            provider_pill = app.query_one("#composer-provider-pill")
            assert "BUILD" in str(lane_pill.render())
            assert "gpt-5" in str(model_pill.render())
            assert "openai" in str(provider_pill.render())
            assert "▾" in str(model_pill.render())

            # Thinking button sits immediately left of the always-visible
            # 4-line mascot; duplicate hint line is gone.
            thinking = app.query_one("#composer-thinking")
            mascot_widget = app.query_one("#composer-mascot")
            assert mascot_widget.display is True
            assert len(str(mascot_widget.render()).splitlines()) == 4
            assert "✦" in str(thinking.render())
            assert thinking.region.x < mascot_widget.region.x
            gap = mascot_widget.region.x - (
                thinking.region.x + thinking.region.width
            )
            assert 0 <= gap <= 2
            assert str(app.query_one("#composer-hint").render()) == ""
            assert list(app.query(".hint-chip")) == []

            # 124x30 footer is complete, not truncated, and fits its width.
            footer = app.query_one("#transcript-footer")
            footer_text = str(footer.render())
            for token in ("/ commands", "ctrl+b sidebar", "esc overlay"):
                assert token in footer_text
            assert len(footer_text) <= int(footer.content_region.width)
            assert "…" not in footer_text

            # Send a long unbroken answer, then shrink to 92x26.
            composer = app.query_one("#composer")
            composer.value = "halo"
            await pilot.press("enter")
            await _wait_until(lambda: len(calls) == 1 and not app.state.busy, pilot)
            await pilot.pause(0.2)
            assert calls[0]["model"] == "gpt-5"

            await pilot.resize_terminal(92, 26)
            await pilot.pause(0.4)
            transcript = app.query_one("#transcript-pane")
            assert transcript.max_scroll_x == 0
            assert not transcript.show_horizontal_scrollbar
            footer_text = str(footer.render())
            for token in ("/ commands", "ctrl+b sidebar", "esc overlay"):
                assert token in footer_text
            assert len(footer_text) <= int(footer.content_region.width)
            assert "…" not in footer_text

            # Settings button stays far-right and clickable at 92x26.
            settings_pill = app.query_one("#status-settings")
            assert "⚙ Settings" in str(settings_pill.render())
            assert settings_pill.region.x + settings_pill.region.width <= 91
            assert settings_pill.region.x >= 70
            await pilot.click("#status-settings")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, SettingsHubModal), pilot
            )
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Thinking modal + wire integration + model switch downgrade
# ---------------------------------------------------------------------------


def test_thinking_modal_explicit_level_wire_and_mascot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _ok_response(body["model"])

    cfg = _config(
        executor_model="gpt-5", executor_effort="low", supported=["low", "high"]
    )
    app, _ws, _cfg = _make_app(
        tmp_path,
        monkeypatch,
        cfg=cfg,
        handler=handler,
        session_id="S-final-think",
    )

    async def run() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-final-think", pilot
            )
            await _wait_until(
                lambda: app._thinking_state.get("enabled") is True, pilot
            )
            await pilot.pause(0.2)
            assert app._thinking_state["auto"] is False
            assert app._thinking_state["source"] == "provider"
            assert app._thinking_state["display"] == "low"
            assert "low" in str(
                app.query_one("#composer-thinking").render()
            )

            await pilot.click("#composer-thinking")
            await _wait_until(
                lambda: isinstance(app.screen, ThinkingLevelModal), pilot
            )
            modal = app.screen
            subtext = str(modal.query_one("#thinking-subtext").render())
            assert "supported levels from provider metadata" in subtext
            assert "(auto)" not in subtext
            assert [str(b.label) for b in modal.query("#thinking-levels Button")] == [
                "▸ low",
                "  high",
            ]
            assert list(modal.query("#thinking-level-off")) == []
            await pilot.click("#thinking-level-high")
            await _wait_until(
                lambda: app._thinking_state.get("effective") == "high", pilot
            )
            await pilot.pause(0.2)
            assert app._thinking_level == "high"
            assert app._active_mascot_level() == "high"
            assert "high" in str(
                app.query_one("#composer-thinking").render()
            )
            assert "reasoning_effort=high" in app.state.notice_text

            composer = app.query_one("#composer")
            composer.value = "halo"
            await pilot.press("enter")
            await _wait_until(lambda: len(calls) == 1 and not app.state.busy, pilot)
            assert calls[0]["reasoning_effort"] == "high"
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_thinking_unsupported_off_and_auto_downgrade_on_model_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Unsupported model: disabled/off and no reasoning_effort on the wire.
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _ok_response(body["model"])

    cfg = _config(executor_model="gpt-4o", executor_effort="high")
    app, _ws, _cfg = _make_app(
        tmp_path / "unsupported",
        monkeypatch,
        cfg=cfg,
        handler=handler,
        session_id="S-final-off",
    )

    async def run_unsupported() -> None:
        async with app.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-final-off", pilot
            )
            await _wait_until(
                lambda: app._thinking_state.get("source") == "unsupported", pilot
            )
            await pilot.pause(0.2)
            assert app._thinking_state["enabled"] is False
            assert app._thinking_state["display"] == "off"
            assert app._thinking_state["wire_fields"] == {}
            assert "off" in str(
                app.query_one("#composer-thinking").render()
            )
            await pilot.click("#composer-thinking")
            await _wait_until(
                lambda: isinstance(app.screen, ThinkingLevelModal), pilot
            )
            modal = app.screen
            subtext = str(modal.query_one("#thinking-subtext").render())
            assert "Reasoning is not supported" in subtext
            off_button = modal.query_one("#thinking-level-off")
            assert off_button.disabled is True
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, ThinkingLevelModal), pilot
            )
            composer = app.query_one("#composer")
            composer.value = "halo"
            await pilot.press("enter")
            await _wait_until(lambda: len(calls) == 1 and not app.state.busy, pilot)
            assert "reasoning_effort" not in calls[0]
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run_unsupported())

    # 2. Auto fallback marker + nearest downgrade after /model switch.
    calls2: list[dict[str, Any]] = []

    def handler2(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls2.append(body)
        return _ok_response(body["model"])

    cfg2 = _config(executor_model="gpt-5.2", executor_effort="xhigh")
    app2, _ws2, _cfg2 = _make_app(
        tmp_path / "auto",
        monkeypatch,
        cfg=cfg2,
        handler=handler2,
        session_id="S-final-auto",
    )

    async def run_auto() -> None:
        async with app2.run_test(size=(120, 30)) as pilot:
            await _wait_until(
                lambda: app2.state.session_id == "S-final-auto", pilot
            )
            await _wait_until(
                lambda: app2._thinking_state.get("display") == "xhigh", pilot
            )
            await pilot.pause(0.2)
            assert app2._thinking_state["auto"] is True
            assert app2._thinking_state["source"] in {"family", "preset"}

            await pilot.click("#composer-thinking")
            await _wait_until(
                lambda: isinstance(app2.screen, ThinkingLevelModal), pilot
            )
            assert "(auto)" in str(
                app2.screen.query_one("#thinking-subtext").render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app2.screen, ThinkingLevelModal), pilot
            )

            composer = app2.query_one("#composer")
            composer.value = "/model openai:gpt-5"
            await pilot.press("enter")
            await _wait_until(
                lambda: app2.state.model_id == "gpt-5"
                and app2._thinking_state.get("requested") == "high",
                pilot,
                timeout=10.0,
            )
            await pilot.pause(0.2)
            state = app2._thinking_state
            assert state["requested"] == "high"
            assert state["effective"] == "high"
            assert state["display"] == "high"
            assert state["wire_effort"] == "high"
            assert "high" in str(
                app2.query_one("#composer-thinking").render()
            )

            composer.value = "halo"
            await pilot.press("enter")
            await _wait_until(
                lambda: len(calls2) == 1 and not app2.state.busy, pilot
            )
            assert calls2[0]["model"] == "gpt-5"
            assert calls2[0]["reasoning_effort"] == "high"
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run_auto())


# ---------------------------------------------------------------------------
# Settings hub: empty states, toggles, MCP/Plugins/Skills subviews
# ---------------------------------------------------------------------------


def test_settings_hub_empty_states_and_dismiss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _ok_response(body["model"])

    app, _ws, _cfg = _make_app(
        tmp_path, monkeypatch, handler=handler, session_id="S-final-empty"
    )

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-final-empty", pilot
            )
            await pilot.pause(0.1)
            await pilot.click("#status-settings")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )
            hub = app.screen
            groups = [
                str(widget.render()).strip()
                for widget in hub.query(".settings-group")
            ]
            assert "WORKSPACE & INSPECTION" in groups
            assert "EXTENSIONS & TOOLS" in groups
            assert len(list(hub.query(".settings-group"))) == 2
            assert "No skills detected." in str(
                hub.query_one("#settings-skills-list").render()
            )
            assert "Skills detected: 0" in str(
                hub.query_one("#settings-summary").render()
            )

            # MCP empty state (honest: no invented servers).
            await pilot.click("#settings-mcp-view")
            await _wait_until(
                lambda: isinstance(app.screen, McpServersModal), pilot
            )
            assert "No MCP servers are configured." in str(
                app.screen.query_one("#mcp-empty").render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )

            # Plugins empty state (no invented plugins).
            await pilot.click("#settings-plugins-view")
            await _wait_until(
                lambda: isinstance(app.screen, PluginsModal), pilot
            )
            assert "No plugins are installed or registered." in str(
                app.screen.query_one("#plugins-empty").render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )

            # Skills empty state subview.
            await pilot.click("#settings-skills-auto")
            await _wait_until(
                lambda: isinstance(app.screen, SkillsModal), pilot
            )
            assert "No skills detected." in str(
                app.screen.query_one("#skills-list").render()
            )
            assert "AUTO" in str(
                app.screen.query_one("#subview-header").render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )

            # q closes; reopening and clicking outside also closes.
            await pilot.press("q")
            await _wait_until(
                lambda: not isinstance(app.screen, SettingsHubModal), pilot
            )
            await pilot.click("#status-settings")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )
            await pilot.click(offset=(1, 1))
            await _wait_until(
                lambda: not isinstance(app.screen, SettingsHubModal), pilot
            )
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_settings_hub_populated_toggles_and_skills_auto_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(
        extra={
            "mcp_servers": {
                "filesystem": {
                    "command": "npx -y server-fs",
                    "enabled": True,
                    "status": "connected",
                },
                "disabled-one": {"command": "x", "enabled": False},
            },
            "plugins": {"example": {"version": "1.0", "enabled": True}},
        }
    )
    skill_md = (
        "---\n"
        "name: my-skill\n"
        "description: Does useful things\n"
        "---\n"
        "# My Skill\n"
    )
    app, ws, _cfg = _make_app(
        tmp_path,
        monkeypatch,
        cfg=cfg,
        session_id="S-final-settings",
        skills={".delta_harness/skills/my-skill/SKILL.md": skill_md},
    )

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-final-settings", pilot
            )
            await pilot.pause(0.2)
            await pilot.click("#status-settings")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )
            hub = app.screen
            # Wide rounded hub with both groups.
            card = hub.query_one("#settings-card")
            assert card.region.width >= 80
            groups = [
                str(widget.render()).strip()
                for widget in hub.query(".settings-group")
            ]
            assert "WORKSPACE & INSPECTION" in groups
            assert "EXTENSIONS & TOOLS" in groups
            skills_inline = str(
                hub.query_one("#settings-skills-list").render()
            )
            assert "my-skill" in skills_inline
            assert "Does useful things" in skills_inline
            assert "AUTO" in str(
                hub.query_one("#settings-skills-auto").label
            )
            assert str(hub.query_one("#settings-mcp-toggle").label) == "OFF"
            assert str(hub.query_one("#settings-plugins-toggle").label) == "OFF"

            # Sidebar Inspector toggle flips label + inspector state.
            before = app._inspector_wide_open
            await pilot.click("#settings-sidebar-toggle")
            await pilot.pause(0.2)
            assert app._inspector_wide_open is not before
            assert str(
                hub.query_one("#settings-sidebar-toggle").label
            ) in {"ON", "OFF"}

            # MCP global toggle ON then inspect subview statuses.
            await pilot.click("#settings-mcp-toggle")
            await pilot.pause(0.2)
            assert str(hub.query_one("#settings-mcp-toggle").label) == "ON"
            await pilot.click("#settings-mcp-view")
            await _wait_until(
                lambda: isinstance(app.screen, McpServersModal), pilot
            )
            mcp = app.screen
            assert len(list(mcp.query(".subview-row"))) == 2
            statuses = [str(s.render()).strip() for s in mcp.query(".subview-status")]
            assert statuses == ["connected", "disabled"]
            assert "2 configured" in str(
                mcp.query_one("#subview-header").render()
            )
            # Enabling the disabled server reports disconnected (honest),
            # disabling the connected server reports disabled.
            await pilot.click("#mcp-toggle-1")
            await pilot.pause(0.2)
            statuses = [str(s.render()).strip() for s in mcp.query(".subview-status")]
            assert statuses == ["connected", "disconnected"]
            assert str(mcp.query_one("#mcp-toggle-1").label) == "Disable"
            await pilot.click("#mcp-toggle-0")
            await pilot.pause(0.2)
            statuses = [str(s.render()).strip() for s in mcp.query(".subview-status")]
            assert statuses == ["disabled", "disconnected"]
            assert str(mcp.query_one("#mcp-toggle-0").label) == "Enable"
            await pilot.click("#mcp-toggle-0")
            await pilot.pause(0.2)
            statuses = [str(s.render()).strip() for s in mcp.query(".subview-status")]
            assert statuses == ["connected", "disconnected"]
            await pilot.press("escape")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )

            # Plugins global ON then toggle one plugin off/on.
            await pilot.click("#settings-plugins-toggle")
            await pilot.pause(0.2)
            assert str(hub.query_one("#settings-plugins-toggle").label) == "ON"
            await pilot.click("#settings-plugins-view")
            await _wait_until(
                lambda: isinstance(app.screen, PluginsModal), pilot
            )
            plugins = app.screen
            assert len(list(plugins.query(".subview-row"))) == 1
            assert "example" in str(
                plugins.query_one(".subview-name").render()
            )
            status = plugins.query_one(".subview-status")
            assert str(status.render()).strip() == "enabled"
            await pilot.click("#plugin-toggle-0")
            await pilot.pause(0.2)
            assert str(status.render()).strip() == "disabled"
            assert str(plugins.query_one("#plugin-toggle-0").label) == "Enable"
            await pilot.click("#plugin-toggle-0")
            await pilot.pause(0.2)
            assert str(status.render()).strip() == "enabled"
            await pilot.press("escape")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )

            # Skills subview lists name + description and auto-refreshes when
            # a new project skill appears on disk.
            await pilot.click("#settings-skills-auto")
            await _wait_until(
                lambda: isinstance(app.screen, SkillsModal), pilot
            )
            skills_view = app.screen
            body = str(skills_view.query_one("#skills-list").render())
            assert "my-skill" in body and "Does useful things" in body
            assert "AUTO · 1 detected" in str(
                skills_view.query_one("#subview-header").render()
            )
            new_skill = ws / ".delta_harness" / "skills" / "second-skill" / "SKILL.md"
            new_skill.parent.mkdir(parents=True, exist_ok=True)
            new_skill.write_text(
                "---\n"
                "name: second-skill\n"
                "description: Freshly added\n"
                "---\n",
                encoding="utf-8",
            )
            await _wait_until(
                lambda: "second-skill"
                in str(skills_view.query_one("#skills-list").render()),
                pilot,
                timeout=5.0,
            )
            body = str(skills_view.query_one("#skills-list").render())
            assert "second-skill" in body and "Freshly added" in body
            assert "AUTO · 2 detected" in str(
                skills_view.query_one("#subview-header").render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )

            # Usage / Help open from hub items.
            await pilot.click("#settings-open-usage")
            await _wait_until(
                lambda: isinstance(app.screen, CommandOverlayModal), pilot
            )
            assert "Usage" in str(
                app.screen.query_one("#overlay-header").render()
            ) or "Laporan" in str(
                app.screen.query_one("#overlay-header").render()
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, CommandOverlayModal), pilot
            )
            await pilot.click("#status-settings")
            await _wait_until(
                lambda: isinstance(app.screen, SettingsHubModal), pilot
            )
            await pilot.click("#settings-open-help")
            await _wait_until(lambda: isinstance(app.screen, HelpModal), pilot)
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, HelpModal), pilot
            )
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Interactive modals: /sessions, /new, /learnings, /connect, /mode + inspector
# ---------------------------------------------------------------------------


def test_interactive_modals_sessions_new_learnings_connect_mode_and_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        return _ok_response(body["model"], "jawaban")

    app, ws, _cfg = _make_app(
        tmp_path, monkeypatch, handler=handler, session_id="S-final-main"
    )

    async def seed() -> None:
        worker = app.worker
        assert worker is not None

        def run_seed() -> None:
            session = worker.session
            assert session is not None
            conn = session.conn
            conn.execute(
                "INSERT INTO sessions (session_id, active_mode, status, pinned_prefix_hash) "
                "VALUES ('S-old', 'coding', 'completed', 'h')"
            )
            conn.execute(
                "INSERT INTO sessions (session_id, active_mode, status, pinned_prefix_hash, title) "
                "VALUES ('S-named', 'coding', 'completed', 'h', 'Named session')"
            )
            conn.execute(
                "INSERT INTO agent_learnings (learning_id, signature_hash, category, scope_tags, rule_line_scrubbed, hits, tier_status) "
                "VALUES ('L-test1', 'h1', 'code_error', 'py/shell', 'pytest failed | fix it', 2, 'proposed')"
            )
            conn.execute(
                "INSERT INTO agent_learnings (learning_id, signature_hash, category, scope_tags, rule_line_scrubbed, hits, tier_status) "
                "VALUES ('L-test2', 'h2', 'runtime_env', 'py', 'Import failed on tools.path_guard', 1, 'proposed')"
            )
            conn.commit()

        await asyncio.to_thread(worker._call, run_seed)

    async def run() -> None:
        async with app.run_test(size=(130, 34)) as pilot:
            await _wait_until(
                lambda: app.state.session_id == "S-final-main", pilot
            )
            await seed()
            composer = app.query_one("#composer")

            # --- /sessions picker: filter, rename (F2), red delete (Ctrl+D).
            composer.value = "/sessions"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, SessionPickerModal), pilot
            )
            picker = app.screen
            assert "Choose Session" in str(
                picker.query_one("#session-picker-header").render()
            )
            assert "Filter sessions..." in str(
                picker.query_one("#picker-input").placeholder
            )
            listed = str(picker.query_one("#picker-results").render())
            assert "S-named" in listed and "Named session" in listed
            assert "S-old" in listed
            buttons = {
                str(b.label): b for b in picker.query("#picker-actions Button")
            }
            assert list(buttons) == [
                "Rename (F2)",
                "Delete (Ctrl+D)",
                "Cancel (Esc)",
            ]
            delete_btn = picker.query_one("#session-picker-delete")
            assert delete_btn.styles.background is not None
            assert tuple(delete_btn.styles.background.rgb) == (192, 57, 43)
            assert tuple(delete_btn.styles.color.rgb) == (255, 255, 255)
            filter_input = picker.query_one("#picker-input")
            filter_input.value = "old"
            await pilot.pause(0.2)
            filtered = str(picker.query_one("#picker-results").render())
            assert "S-old" in filtered and "S-named" not in filtered
            await pilot.click("#session-picker-rename")
            await pilot.pause(0.2)
            rename_input = picker.query_one("#session-rename-input")
            assert rename_input.display is True
            rename_input.value = "Renamed old"
            await pilot.press("enter")
            await _wait_until(
                lambda: "Renamed old"
                in str(picker.query_one("#picker-results").render()),
                pilot,
            )
            title = await asyncio.to_thread(
                app.worker._call,
                lambda: app.worker.session.conn.execute(
                    "SELECT title FROM sessions WHERE session_id='S-old'"
                ).fetchone()[0],
            )
            assert title == "Renamed old"
            await pilot.click("#session-picker-delete")
            await pilot.pause(0.2)
            notice = str(
                picker.query_one("#session-picker-notice").render()
            )
            assert "Delete S-old?" in notice
            assert "S-old" in str(
                picker.query_one("#picker-results").render()
            )
            remaining = await asyncio.to_thread(
                app.worker._call,
                lambda: app.worker.session.conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE session_id='S-old'"
                ).fetchone()[0],
            )
            assert remaining == 1
            await pilot.click("#session-picker-delete")
            await _wait_until(
                lambda: "S-old"
                not in str(picker.query_one("#picker-results").render()),
                pilot,
            )
            remaining = await asyncio.to_thread(
                app.worker._call,
                lambda: app.worker.session.conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE session_id='S-old'"
                ).fetchone()[0],
            )
            assert remaining == 0
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, SessionPickerModal), pilot
            )

            # --- /learnings cards: Approve / Reject / Detail.
            composer.value = "/learnings"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, LearningsModal), pilot
            )
            learnings = app.screen
            assert len(list(learnings.query(".learning-card"))) == 2
            assert str(learnings.query_one("#learnings-detail").render()) == ""
            await pilot.click("#learning-detail-0")
            await pilot.pause(0.2)
            detail = str(learnings.query_one("#learnings-detail").render())
            assert "L-test1" in detail and "pytest failed | fix it" in detail
            await pilot.click("#learning-approve-0")
            await pilot.pause(0.4)
            headers = list(learnings.query(".learning-card-header"))
            assert "hot_md" in str(headers[0].render())
            await pilot.click("#learning-reject-1")
            await pilot.pause(0.4)
            headers = list(learnings.query(".learning-card-header"))
            assert "rejected" in str(headers[1].render())
            statuses = await asyncio.to_thread(
                app.worker._call,
                lambda: {
                    row[0]: row[1]
                    for row in app.worker.session.conn.execute(
                        "SELECT learning_id, tier_status FROM agent_learnings"
                    ).fetchall()
                },
            )
            assert statuses["L-test1"] == "hot_md"
            assert statuses["L-test2"] == "rejected"
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, LearningsModal), pilot
            )

            # --- /connect: clickable provider rows + live filter.
            composer.value = "/connect"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, ConnectProviderModal), pilot
            )
            connect = app.screen
            rows = list(connect.query(".provider-row"))
            assert len(rows) >= 8
            connect.query_one("#connect-provider-input").value = "open"
            await pilot.pause(0.2)
            visible = [row for row in rows if row.display]
            assert 0 < len(visible) < len(rows)
            names = {row.provider_name for row in visible}
            assert "openai" in names and "openrouter" in names
            assert "anthropic" not in names
            openrouter_row = next(
                row for row in visible if row.provider_name == "openrouter"
            )
            await pilot.click(f"#{openrouter_row.id}")
            await _wait_until(
                lambda: isinstance(app.screen, ConnectUrlModal), pilot
            )
            assert "https://openrouter.ai/api/v1" in str(
                app.screen.query_one("#connect-url-input").value
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, ConnectUrlModal), pilot
            )
            composer.focus()

            # --- /mode opens the clickable lane/mode switcher.
            composer.value = "/mode"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, ModeSwitcherModal), pilot
            )
            mode_modal = app.screen
            labels = [str(b.label) for b in mode_modal.query("Button")]
            assert any("Lane Planner" in label for label in labels)
            await pilot.click("#mode-planner")
            await _wait_until(lambda: app.state.lane == "planner", pilot)
            await _wait_until(
                lambda: "PLAN"
                in str(app.query_one("#composer-lane-pill").render()),
                pilot,
            )
            composer.value = "/mode"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, ModeSwitcherModal), pilot
            )
            await pilot.click("#mode-executor")
            await _wait_until(lambda: app.state.lane == "executor", pilot)
            await _wait_until(
                lambda: "BUILD"
                in str(app.query_one("#composer-lane-pill").render()),
                pilot,
            )

            # --- /effort opens the thinking modal.
            composer.value = "/effort"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, ThinkingLevelModal), pilot
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, ThinkingLevelModal), pilot
            )

            # --- Inspector tabs: Usage/Agent active, no OutOfBounds and no
            # HorizontalScroll clipping the Receipts tab.
            await pilot.press("ctrl+b")
            await pilot.pause(0.2)
            assert list(app.query("HorizontalScroll")) == []
            tab_row = app.query_one("#inspector-tabs")
            assert tab_row.region.height == 2
            for tab_id, expected in (
                ("#inspector-tab-usage", "Usage"),
                ("#inspector-tab-agent", "Agent"),
                ("#inspector-tab-receipts", "Receipts"),
            ):
                await pilot.click(tab_id)
                await pilot.pause(0.15)
                assert app.inspector_tab == expected
                tab = app.query_one(tab_id, InspectorTab)
                assert tab.active is True
                assert tab.has_class("active")
            pane = app.query_one("#inspector-pane")
            assert pane.max_scroll_x == 0
            await pilot.press("ctrl+b")
            await pilot.pause(0.15)

            # --- /new modal: labels, pick option, clean rotation with new ID.
            composer.value = "/new"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, NewSessionModal), pilot
            )
            new_modal = app.screen
            new_buttons = [str(b.label) for b in new_modal.query("Button")]
            assert new_buttons == [
                "Start a new session (switch to a clean canvas)",
                "Choose an existing session... (/sessions)",
                "Cancel (Esc)",
            ]
            await pilot.click("#session-new-pick")
            await _wait_until(
                lambda: isinstance(app.screen, SessionPickerModal), pilot
            )
            await pilot.press("escape")
            await _wait_until(
                lambda: not isinstance(app.screen, SessionPickerModal), pilot
            )

            composer.value = "halo"
            await pilot.press("enter")
            old_id = app.state.session_id
            await _wait_until(
                lambda: len(calls) == 1
                and not app.state.busy
                and "jawaban" in "\n".join(
                    entry.text for entry in app.state.transcript
                ),
                pilot,
            )
            old_lines = len(app.query_one("#transcript-pane").lines)
            assert old_lines > 0

            composer.value = "/new"
            await pilot.press("enter")
            await _wait_until(
                lambda: isinstance(app.screen, NewSessionModal), pilot
            )
            await pilot.click("#session-new-confirm")
            await _wait_until(
                lambda: app.state.session_id != old_id
                and app.state.session_id.startswith("S-"),
                pilot,
                timeout=12.0,
            )
            await pilot.pause(0.4)
            assert app._session_id == app.state.session_id
            assert app.state.session_id.startswith("S-")
            assert len(app.query_one("#transcript-pane").lines) == 0
            assert "jawaban" not in "\n".join(
                entry.text for entry in app.state.transcript
            )
            assert (ws / "AGENTS_CHECKPOINT.md").exists()
            composer = app.query_one("#composer")
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Pure extras discovery helpers
# ---------------------------------------------------------------------------


def test_extras_discovery_handles_config_shapes(tmp_path: Path) -> None:
    config = {
        "mcp_servers": {
            "a": {"command": "cmd-a", "enabled": True},
            "b": "legacy-cmd",
        },
        "plugins": {
            "items": {
                "p1": {"version": "0.1", "enabled": True},
                "p2": {"version": "0.2", "enabled": False},
            }
        },
    }
    servers = extras_mod.discover_mcp_servers(config, global_enabled=True)
    assert [(row["name"], row["status"]) for row in servers] == [
        ("a", "disconnected"),
        ("b", "disconnected"),
    ]
    assert extras_mod.discover_mcp_servers(config, global_enabled=False)[0][
        "status"
    ] == "disabled"
    updated = extras_mod.set_config_mcp_enabled(config, "a", False)
    assert updated["mcp_servers"]["a"]["enabled"] is False
    assert config["mcp_servers"]["a"]["enabled"] is True

    plugins = extras_mod.discover_plugins(config, global_enabled=True)
    by_name = {row["name"]: row["status"] for row in plugins}
    assert by_name.get("p1") == "enabled"
    assert by_name.get("p2") == "disabled"
    assert extras_mod.discover_plugins(config, global_enabled=False)[0][
        "status"
    ] == "disabled"
    updated_plugins = extras_mod.set_config_plugin_enabled(config, "p2", True)
    assert updated_plugins["plugins"]["items"]["p2"]["enabled"] is True

    workspace = tmp_path / "ws"
    skill_dir = workspace / ".delta_harness" / "skills" / "alpha"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Alpha skill\n---\n", encoding="utf-8"
    )
    home = tmp_path / "home"
    global_dir = home / "skills" / "beta"
    global_dir.mkdir(parents=True)
    (global_dir / "SKILL.md").write_text(
        "---\nname: beta\ndescription: Beta skill\n---\n", encoding="utf-8"
    )
    skills = extras_mod.discover_skills(workspace, home=home, config=config)
    names = [row["name"] for row in skills]
    assert "alpha" in names and "beta" in names
    assert {row["name"]: row["description"] for row in skills}["alpha"] == "Alpha skill"
    assert extras_mod.skill_roots(workspace, home)
    assert render.render_thinking_button("high").plain == "✦ high ▾"
    assert render.render_thinking_button("off", enabled=False).plain == "✦ off"
    assert render.render_thinking_button("low", enabled=True).plain.startswith("✦")
