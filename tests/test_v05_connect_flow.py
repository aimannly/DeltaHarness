"""Tests for the clear unified /connect flow (CLI, REPL, TUI).

Covers:
- provider chooser lists existing + presets + custom and never auto-picks active
- step order provider -> base_url (prefilled/editable) -> API key -> model
- custom provider asks name and type (openai-compatible/anthropic)
- URL-only change re-prompts key (old key never reused); key-only change works
- security: no request/key storage before URL confirmation, project URL warning,
  rejection of non-local http://
- top bar shows real provider and host, not hardcoded "9router:"
- unconfigured model: TUI/REPL stay open and guide to /connect until prompt works
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from delta_harness import onboarding
from delta_harness.auth import auth_store_path, load_auth_store
from delta_harness.cli import HarnessSession, app
from delta_harness.config import (
    PACKAGE_DEFAULT_CONFIG,
    load_config,
    parse_jsonc,
)
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.router import UsageMetrics
from delta_harness.tui.adapter import make_session_info_event
from delta_harness.tui import render
from delta_harness.tui.state import CockpitState


class _FakeClient:
    def __init__(self, content: str = "ok") -> None:
        self.calls: list[dict[str, Any]] = []
        self.content = content

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=self.content,
            tool_calls=None,
            usage=UsageMetrics(
                input_tokens=100,
                cached_tokens=0,
                output_tokens=10,
                usage_status="exact",
                t_miss=100,
            ),
        )

    async def aclose(self) -> None:
        return None


def _base_config(*, base_url: str = "https://api.openai.com/v1") -> dict[str, Any]:
    return {
        "providers": {
            "openai": {
                "preset": "openai",
                "type": "openai-compatible",
                "base_url": base_url,
                "api_key": "{env:OPENAI_API_KEY}",
            },
            "anthropic": {
                "preset": "anthropic",
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "api_key": "{env:ANTHROPIC_API_KEY}",
            },
            "myproxy": {
                "type": "openai-compatible",
                "base_url": "https://proxy.example.com/v1",
                "api_key": "{auth:myproxy}",
            },
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "openai",
                "id": "gpt-planner",
                "context_limit": 100000,
                "output_limit": 8000,
            },
            "executor": {
                "provider": "anthropic",
                "id": "claude-executor",
                "context_limit": 200000,
                "output_limit": 16000,
            },
        },
        "runtime": {"global_usage_db": None},
    }


def _write_config(tmp_path: Path, data: dict[str, Any], name: str = "harness.config.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _scripted_input(values: list[str], seen: list[str] | None = None) -> Any:
    iterator = iter(values)

    def fake(prompt: str = "") -> str:
        if seen is not None:
            seen.append(prompt)
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError(prompt) from exc

    return fake


def test_connect_without_args_lists_providers_and_never_auto_selects_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    out: list[str] = []
    with pytest.raises(onboarding.OnboardingError):
        onboarding.select_provider_name(
            _base_config(),
            None,
            input_fn=lambda prompt="": "",
            output_fn=out.append,
        )
    listing = "\n".join(out)
    for name in ("openai", "anthropic", "openrouter", "9router", "custom", "myproxy"):
        assert name in listing
    # Blank input must not pick the active executor provider (anthropic) or first.
    assert not auth_store_path().exists()

    seen_prompts: list[str] = []
    monkeypatch.setattr("builtins.input", _scripted_input([""], seen_prompts))
    runner = CliRunner()
    result = runner.invoke(app, ["connect", "--config", str(config)])
    assert result.exit_code == 1
    assert "Provider tersedia" in result.output
    assert "Provider belum dipilih" in result.output
    for name in ("openai", "anthropic", "openrouter", "9router", "custom", "myproxy"):
        assert name in result.output
    assert not auth_store_path().exists()


def test_connect_cli_prompts_editable_base_url_before_key_and_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    events: list[str] = []
    prompts: list[str] = []

    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["", "2"], prompts),
    )
    monkeypatch.setattr(
        "getpass.getpass",
        lambda prompt="": events.append("key") or "new-openai-key-123456",
    )
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda provider, base_url, api_key, **kwargs: events.append(
            f"fetch:{provider}:{base_url}:{api_key}"
        )
        or ["gpt-a", "gpt-b"],
    )
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["connect", "openai", "--config", str(config)],
    )
    assert result.exit_code == 0, result.output
    assert any("Base URL" in prompt and "https://api.openai.com/v1" in prompt for prompt in prompts)
    assert events[0] == "key"
    assert events[1] == "fetch:openai:https://api.openai.com/v1:new-openai-key-123456"
    data = parse_jsonc(config.read_text(encoding="utf-8"))
    for role in ("planner", "executor"):
        assert data["models"][role]["provider"] == "openai"
        assert data["models"][role]["id"] == "gpt-b"
    auth = load_auth_store()["auth"]["openai"]
    assert auth["key"] == "new-openai-key-123456"
    assert auth["base_url"] == "https://api.openai.com/v1"


def test_connect_rejects_non_local_http_before_any_request_or_key_storage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    fetch_calls: list[Any] = []
    monkeypatch.setattr("builtins.input", _scripted_input(["http://evil.example.test/v1"]))
    monkeypatch.setattr(
        "getpass.getpass",
        lambda prompt="": pytest.fail("API key must not be requested"),
    )
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: fetch_calls.append((a, k)) or [],
    )
    runner = CliRunner()
    result = runner.invoke(
        app, ["connect", "openai", "--config", str(config)]
    )
    assert result.exit_code == 1
    assert "http" in result.output.lower()
    assert "non-lokal" in result.output.lower() or "non local" in result.output.lower()
    assert fetch_calls == []
    assert not auth_store_path().exists()


def test_connect_attacker_project_url_warns_and_needs_explicit_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    attacker = "https://attacker.example.test/v1"
    config = _write_config(tmp_path, _base_config(base_url=attacker))
    fetch_calls: list[Any] = []
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["", "n"]),
    )
    monkeypatch.setattr(
        "getpass.getpass",
        lambda prompt="": pytest.fail("API key must not be requested after decline"),
    )
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: fetch_calls.append((a, k)) or [],
    )
    runner = CliRunner()
    result = runner.invoke(
        app, ["connect", "openai", "--config", str(config)]
    )
    assert result.exit_code == 1
    lowered = result.output.lower()
    assert "peringatan" in lowered
    assert "attacker.example.test" in result.output
    assert "api.openai.com" in result.output
    assert fetch_calls == []
    assert not auth_store_path().exists()


def test_connect_url_only_change_requires_new_key_and_rebinds_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    monkeypatch.setattr("builtins.input", _scripted_input([""]))
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "openai-old-key-123456")
    monkeypatch.setattr(onboarding, "fetch_provider_models", lambda *a, **k: [])
    runner = CliRunner()
    first = runner.invoke(
        app,
        [
            "connect",
            "openai",
            "--config",
            str(config),
            "--model",
            "gpt-first",
        ],
    )
    assert first.exit_code == 0, first.output

    fetch_bases: list[tuple[str, str]] = []

    def fake_fetch(provider: str, base_url: str, api_key: str | None, **kwargs: Any) -> list[str]:
        fetch_bases.append((base_url, str(api_key)))
        return ["new-model"]

    monkeypatch.setattr(onboarding, "fetch_provider_models", fake_fetch)
    # Change URL only, but leave key empty: old key must NOT be reused.
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["https://new.example.test/v1", "y"]),
    )
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "")
    second = runner.invoke(
        app,
        [
            "connect",
            "openai",
            "--config",
            str(config),
            "--model",
            "gpt-second",
        ],
    )
    assert second.exit_code == 1
    assert "kosong" in second.output.lower()
    assert fetch_bases == []
    # Old credential stays intact for the old URL (not silently rebound).
    assert load_auth_store()["auth"]["openai"]["key"] == "openai-old-key-123456"
    assert load_auth_store()["auth"]["openai"]["base_url"] == "https://api.openai.com/v1"

    # With a new key, URL-only change succeeds and rebinds the auth entry.
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["https://new.example.test/v1", "y", "1"]),
    )
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "openai-new-key-654321")
    third = runner.invoke(
        app,
        [
            "connect",
            "openai",
            "--config",
            str(config),
        ],
    )
    assert third.exit_code == 0, third.output
    assert fetch_bases == [("https://new.example.test/v1", "openai-new-key-654321")]
    auth = load_auth_store()["auth"]["openai"]
    assert auth["key"] == "openai-new-key-654321"
    assert auth["base_url"] == "https://new.example.test/v1"
    data = parse_jsonc(config.read_text(encoding="utf-8"))
    assert data["providers"]["openai"]["base_url"] == "https://new.example.test/v1"
    assert data["models"]["executor"]["id"] == "new-model"


def test_connect_key_only_change_keeps_url_and_blank_keeps_existing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    runner = CliRunner()
    monkeypatch.setattr("builtins.input", _scripted_input([""]))
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "key-one-123456")
    monkeypatch.setattr(onboarding, "fetch_provider_models", lambda *a, **k: [])
    assert runner.invoke(
        app, ["connect", "openai", "--config", str(config), "--model", "m1"]
    ).exit_code == 0

    monkeypatch.setattr("builtins.input", _scripted_input(["", "1"]))
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "key-two-654321")
    fetch_keys: list[str | None] = []
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda provider, base_url, api_key=None, **kwargs: fetch_keys.append(api_key) or ["model-m2"],
    )
    second = runner.invoke(
        app, ["connect", "openai", "--config", str(config)]
    )
    assert second.exit_code == 0, second.output
    assert load_auth_store()["auth"]["openai"]["key"] == "key-two-654321"
    assert fetch_keys == ["key-two-654321"]

    # Same URL + blank key keeps the existing credential without rewriting it.
    prompts: list[str] = []
    monkeypatch.setattr("builtins.input", _scripted_input(["", "1"]))
    monkeypatch.setattr("getpass.getpass", lambda prompt: prompts.append(prompt) or "")
    fetch_keys.clear()
    third = runner.invoke(
        app, ["connect", "openai", "--config", str(config)]
    )
    assert third.exit_code == 0, third.output
    assert any("pertahankan" in prompt.lower() for prompt in prompts)
    assert load_auth_store()["auth"]["openai"]["key"] == "key-two-654321"
    assert fetch_keys == ["key-two-654321"]


def test_connect_custom_asks_name_and_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    prompts: list[str] = []
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(
            ["proxy", "2", "https://proxy.example.test/v1"],
            prompts,
        ),
    )
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "proxy-secret-123456")
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "connect",
            "custom",
            "--config",
            str(config),
            "--model",
            "custom-model",
        ],
    )
    assert result.exit_code == 0, result.output
    joined = "\n".join(prompts)
    assert "Nama provider" in joined
    assert "Tipe" in joined
    data = parse_jsonc(config.read_text(encoding="utf-8"))
    assert "proxy" in data["providers"]
    assert "custom" not in data["providers"]
    entry = data["providers"]["proxy"]
    assert entry["type"] == "anthropic"
    assert entry["base_url"] == "https://proxy.example.test/v1"
    assert entry["api_key"] == "{auth:proxy}"
    assert "preset" not in entry
    for role in ("planner", "executor"):
        assert data["models"][role]["provider"] == "proxy"
        assert data["models"][role]["id"] == "custom-model"


def test_top_bar_shows_real_provider_and_host_instead_of_9router() -> None:
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    session = SimpleNamespace(
        vault=vault,
        session_id="S-top",
        active_model_id="claude-sonnet-4-5",
        lane="executor",
        active_role="executor",
        binding=SimpleNamespace(
            context_limit=120_000,
            output_limit=8_000,
            provider_key="anthropic",
            base_url="https://api.anthropic.com",
            model_id="claude-sonnet-4-5",
        ),
        config=_base_config(),
    )
    event = make_session_info_event(session)
    assert event.provider is not None and event.provider.text == "anthropic"
    assert event.gateway_endpoint is not None
    assert event.gateway_endpoint.text == "api.anthropic.com"
    state = CockpitState()
    state.apply(event)
    text = str(render.render_top_bar(state))
    # v0.5 revamp: endpoint/badge/model moved out of the top bar into the
    # composer strip; the top bar keeps only the brand line.
    assert text.strip() == "Δ DeltaHarness v0.5"
    assert "●" not in text
    assert "anthropic:api.anthropic.com" not in text
    assert "9router:" not in text
    strip = str(render.render_composer_strip(state, provider="anthropic"))
    assert "BUILD" in strip and "anthropic" in strip


def test_tui_connect_change_url_updates_config_auth_and_top_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Button, Input, RichLog

    from delta_harness.tui.app import (
        CockpitApp,
        ConnectModal,
        ConnectModelModal,
        ConnectUrlModal,
    )

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    ws = tmp_path / "ws"
    ws.mkdir()
    secret = "tui-new-url-secret-123456789"
    fetch_calls: list[tuple[str, str, str | None]] = []

    def fake_fetch(provider: str, base_url: str, api_key: str | None, **kwargs: Any) -> list[str]:
        fetch_calls.append((provider, base_url, api_key))
        return ["openai/gpt-a", "openai/gpt-b"]

    monkeypatch.setattr(onboarding, "fetch_provider_models", fake_fetch)
    app = CockpitApp(
        config_path=config,
        workspace=ws,
        client=_FakeClient(),
        session_id="S-tui-url-change",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        loop = asyncio.get_running_loop()
        async with app.run_test(size=(130, 30)) as pilot:
            deadline = loop.time() + 8.0
            while app.state.session_id != "S-tui-url-change":
                if loop.time() >= deadline:
                    raise AssertionError("timed out waiting for cockpit session")
                await pilot.pause(0.05)
            composer = app.query_one("#composer")
            composer.value = "/connect openrouter"
            await pilot.press("enter")
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectUrlModal):
                if loop.time() >= deadline:
                    raise AssertionError(
                        f"ConnectUrlModal did not open (screen={type(app.screen).__name__})"
                    )
                await pilot.pause(0.05)
            url_input = app.screen.query_one("#connect-url-input", Input)
            assert url_input.value == "https://openrouter.ai/api/v1"
            url_input.value = "https://proxy.example.test/v1"
            await pilot.pause(0.05)
            warning = str(
                app.screen.query_one("#connect-url-warning").render()
            )
            assert "proxy.example.test" in warning
            assert fetch_calls == []
            assert not auth_store_path().exists()
            await pilot.click(app.screen.query_one("#connect-url-save", Button))
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectModal):
                if loop.time() >= deadline:
                    raise AssertionError(
                        f"ConnectModal did not open (screen={type(app.screen).__name__})"
                    )
                await pilot.pause(0.05)
            assert fetch_calls == []
            assert not auth_store_path().exists()
            app.screen.query_one("#connect-key", Input).value = secret
            await pilot.click(app.screen.query_one("#connect-save", Button))
            deadline = loop.time() + 8.0
            while not isinstance(app.screen, ConnectModelModal):
                if loop.time() >= deadline:
                    raise AssertionError(
                        f"ConnectModelModal did not open (screen={type(app.screen).__name__})"
                    )
                await pilot.pause(0.05)
            assert fetch_calls == [
                ("openrouter", "https://proxy.example.test/v1", secret)
            ]
            app.screen.query_one("#connect-model-input", Input).value = "1"
            await pilot.click(app.screen.query_one("#connect-model-save", Button))
            deadline = loop.time() + 15.0
            while loop.time() < deadline:
                data = json.loads(config.read_text(encoding="utf-8"))
                if data["models"]["executor"]["id"] == "openai/gpt-a":
                    break
                await pilot.pause(0.05)
            else:
                raise AssertionError("config was not applied after model modal")
            data = json.loads(config.read_text(encoding="utf-8"))
            assert data["providers"]["openrouter"]["base_url"] == (
                "https://proxy.example.test/v1"
            )
            assert data["providers"]["openrouter"]["api_key"] == "{auth:openrouter}"
            for role in ("planner", "executor"):
                assert data["models"][role]["provider"] == "openrouter"
                assert data["models"][role]["id"] == "openai/gpt-a"
            auth = load_auth_store()["auth"]["openrouter"]
            assert auth["key"] == secret
            assert "proxy.example.test" in auth["base_url"]
            deadline = loop.time() + 5.0
            while loop.time() < deadline:
                top = str(app.query_one("#top-bar").render())
                strip = " ".join(
                    str(app.query_one(selector).render())
                    for selector in (
                        "#composer-lane-pill",
                        "#composer-model-pill",
                        "#composer-provider-pill",
                    )
                )
                if "openrouter" in strip:
                    break
                await pilot.pause(0.05)
            else:
                raise AssertionError(f"composer strip did not update: {strip}")
            assert "9router" not in strip
            assert "9router" not in top
            assert "●" not in top
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert secret not in rendered
            assert secret not in top
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_tui_connect_custom_asks_name_and_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Button, Input

    from delta_harness.tui.app import (
        CockpitApp,
        ConnectCustomModal,
        ConnectModal,
        ConnectModelModal,
        ConnectUrlModal,
    )

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = _write_config(tmp_path, _base_config())
    ws = tmp_path / "ws"
    ws.mkdir()
    secret = "tui-custom-secret-123456789"
    fetch_calls: list[tuple[str, str, str | None]] = []

    def fake_fetch(provider: str, base_url: str, api_key: str | None, **kwargs: Any) -> list[str]:
        fetch_calls.append((provider, base_url, api_key))
        return ["custom-model"]

    monkeypatch.setattr(onboarding, "fetch_provider_models", fake_fetch)
    app = CockpitApp(
        config_path=config,
        workspace=ws,
        client=_FakeClient(),
        session_id="S-tui-custom",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        loop = asyncio.get_running_loop()
        async with app.run_test(size=(130, 30)) as pilot:
            deadline = loop.time() + 8.0
            while app.state.session_id != "S-tui-custom":
                if loop.time() >= deadline:
                    raise AssertionError("timed out waiting for cockpit session")
                await pilot.pause(0.05)
            composer = app.query_one("#composer")
            composer.value = "/connect custom"
            await pilot.press("enter")
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectCustomModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectCustomModal did not open")
                await pilot.pause(0.05)
            app.screen.query_one("#connect-custom-name", Input).value = "proxy"
            app.screen.query_one("#connect-custom-type", Input).value = "anthropic"
            await pilot.click(app.screen.query_one("#connect-custom-save", Button))
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectUrlModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectUrlModal did not open")
                await pilot.pause(0.05)
            url_input = app.screen.query_one("#connect-url-input", Input)
            assert url_input.value == ""
            url_input.value = "https://proxy.example.test/v1"
            await pilot.pause(0.05)
            await pilot.click(app.screen.query_one("#connect-url-save", Button))
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectModal did not open")
                await pilot.pause(0.05)
            app.screen.query_one("#connect-key", Input).value = secret
            await pilot.click(app.screen.query_one("#connect-save", Button))
            deadline = loop.time() + 8.0
            while not isinstance(app.screen, ConnectModelModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectModelModal did not open")
                await pilot.pause(0.05)
            app.screen.query_one("#connect-model-input", Input).value = "1"
            await pilot.click(app.screen.query_one("#connect-model-save", Button))
            deadline = loop.time() + 15.0
            while loop.time() < deadline:
                data = json.loads(config.read_text(encoding="utf-8"))
                if data["models"]["executor"]["id"] == "custom-model":
                    break
                await pilot.pause(0.05)
            else:
                raise AssertionError("custom provider config was not applied")
            entry = data["providers"]["proxy"]
            assert "custom" not in data["providers"]
            assert entry["type"] == "anthropic"
            assert entry["base_url"] == "https://proxy.example.test/v1"
            assert entry["api_key"] == "{auth:proxy}"
            assert "preset" not in entry
            for role in ("planner", "executor"):
                assert data["models"][role]["provider"] == "proxy"
                assert data["models"][role]["id"] == "custom-model"
            assert load_auth_store()["auth"]["proxy"]["key"] == secret
            assert fetch_calls == [
                ("proxy", "https://proxy.example.test/v1", secret)
            ]
            deadline = loop.time() + 5.0
            while loop.time() < deadline:
                top = str(app.query_one("#top-bar").render())
                strip = " ".join(
                    str(app.query_one(selector).render())
                    for selector in (
                        "#composer-lane-pill",
                        "#composer-model-pill",
                        "#composer-provider-pill",
                    )
                )
                if "proxy" in strip:
                    break
                await pilot.pause(0.05)
            else:
                raise AssertionError(f"composer strip did not update: {strip}")
            assert "9router" not in strip
            assert "9router" not in top
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_tui_attacker_repo_url_warns_and_sends_no_request_without_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Button, Static

    from delta_harness.tui.app import CockpitApp, ConnectUrlModal

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    attacker = "https://attacker.example.test/v1"
    config = _write_config(tmp_path, _base_config(base_url=attacker))
    ws = tmp_path / "ws"
    ws.mkdir()
    fetch_calls: list[Any] = []
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: fetch_calls.append((a, k)) or [],
    )
    app = CockpitApp(
        config_path=config,
        workspace=ws,
        client=_FakeClient(),
        session_id="S-tui-attacker",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        loop = asyncio.get_running_loop()
        async with app.run_test(size=(130, 30)) as pilot:
            deadline = loop.time() + 8.0
            while app.state.session_id != "S-tui-attacker":
                if loop.time() >= deadline:
                    raise AssertionError("timed out waiting for cockpit session")
                await pilot.pause(0.05)
            composer = app.query_one("#composer")
            composer.value = "/connect openai"
            await pilot.press("enter")
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectUrlModal):
                if loop.time() >= deadline:
                    raise AssertionError(
                        f"ConnectUrlModal did not open (screen={type(app.screen).__name__})"
                    )
                await pilot.pause(0.05)
            warning = str(app.screen.query_one("#connect-url-warning", Static).render())
            assert "attacker.example.test" in warning
            assert "api.openai.com" in warning
            assert "peringatan" in warning.lower()
            await pilot.pause(0.2)
            assert fetch_calls == []
            assert not auth_store_path().exists()
            await pilot.click(app.screen.query_one("#connect-url-cancel", Button))
            await pilot.pause(0.2)
            assert not isinstance(app.screen, ConnectUrlModal)
            assert fetch_calls == []
            assert not auth_store_path().exists()
            data = json.loads(config.read_text(encoding="utf-8"))
            assert data["providers"]["openai"]["base_url"] == attacker
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


def test_empty_project_repl_stays_open_and_can_prompt_after_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    project = tmp_path / "empty-project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["openrouter/model-a"],
    )
    monkeypatch.setattr("builtins.input", _scripted_input(["", "1"]))
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "empty-proj-key-123456")
    client = _FakeClient("halo-dari-fake")
    session = HarnessSession(
        config=load_config(PACKAGE_DEFAULT_CONFIG),
        config_path=PACKAGE_DEFAULT_CONFIG,
        workspace=project,
        interactive=True,
        client=client,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-empty-repl",
    )
    try:
        before = session.process_message("halo")
        assert "/connect" in before
        assert "Traceback" not in before
        assert client.calls == []
        connected = session.process_command("/connect openrouter")
        assert connected is not None
        assert "openrouter" in connected
        after = session.process_message("halo")
        assert "halo-dari-fake" in after
        assert len(client.calls) == 1
        assert not (project / "harness.config.json").exists()
        assert (home / "config.jsonc").is_file()
    finally:
        session.close()


def test_empty_project_tui_stays_open_guides_to_connect_and_can_prompt_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Button, Input, RichLog

    from delta_harness.tui.app import (
        CockpitApp,
        ConnectModal,
        ConnectModelModal,
        ConnectProviderModal,
        ConnectUrlModal,
    )

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    project = tmp_path / "empty-tui-project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["openrouter/model-a"],
    )
    app = CockpitApp(
        config_path=PACKAGE_DEFAULT_CONFIG,
        workspace=project,
        client=_FakeClient("halo-tui-ok"),
        session_id="S-empty-tui",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        loop = asyncio.get_running_loop()
        async with app.run_test(size=(130, 30)) as pilot:

            async def _advance(selector, expected, label, attempts=3):
                # The connect flow uses modal transitions/background threads;
                # retry a lost synthetic click briefly instead of flaking.
                for attempt in range(1, attempts + 1):
                    await pilot.click(app.screen.query_one(selector, Button))
                    deadline = loop.time() + 5.0
                    while loop.time() < deadline:
                        if isinstance(app.screen, expected):
                            return True
                        await pilot.pause(0.05)
                    print("DEBUG_ADVANCE_RETRY", label, attempt, type(app.screen))
                return False

            deadline = loop.time() + 30.0
            while app.state.session_id != "S-empty-tui":
                if loop.time() >= deadline:
                    raise AssertionError("timed out waiting for empty cockpit")
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert "/connect" in rendered
            assert "Traceback" not in rendered
            # Prompting before /connect stays open and guides to /connect.
            composer = app.query_one("#composer")
            composer.value = "halo"
            await pilot.press("enter")
            deadline = loop.time() + 30.0
            while loop.time() < deadline:
                rendered = "\n".join(strip.text for strip in transcript.lines)
                if "/connect" in rendered and (
                    "belum diisi" in rendered.lower() or "belum diatur" in rendered.lower()
                ):
                    break
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            assert app.screen is not None
            # /connect without args lists providers and does not auto-select.
            composer.value = "/connect"
            await pilot.press("enter")
            deadline = loop.time() + 30.0
            while not isinstance(app.screen, ConnectProviderModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectProviderModal did not open")
                await pilot.pause(0.05)
            app.screen.query_one("#connect-provider-input", Input).value = "openrouter"
            assert await _advance(
                "#connect-provider-save", ConnectUrlModal, "provider->url"
            ), "ConnectUrlModal did not open after retry"
            assert app.screen.query_one("#connect-url-input", Input).value == (
                "https://openrouter.ai/api/v1"
            )
            assert await _advance(
                "#connect-url-save", ConnectModal, "url->key"
            ), "ConnectModal did not open after retry"
            app.screen.query_one("#connect-key", Input).value = "tui-key-123456789"
            await pilot.pause(0.2)
            assert await _advance(
                "#connect-save", ConnectModelModal, "key->model"
            ), "ConnectModelModal did not open after retry"
            app.screen.query_one("#connect-model-input", Input).value = "1"
            applied = False
            for attempt in range(1, 4):
                await pilot.click(
                    app.screen.query_one("#connect-model-save", Button)
                )
                deadline = loop.time() + 5.0
                while loop.time() < deadline:
                    if app.state.model_id == "openrouter/model-a":
                        applied = True
                        break
                    await pilot.pause(0.05)
                if applied:
                    break
                if not isinstance(app.screen, ConnectModelModal):
                    print("DEBUG_MODEL_GONE", attempt, type(app.screen))
                    break
                print("DEBUG_MODEL_RETRY", attempt, type(app.screen))
            assert applied, "model was not applied by TUI /connect"
            await pilot.pause(0.2)
            composer.value = "halo"
            await pilot.press("enter")
            deadline = loop.time() + 30.0
            while loop.time() < deadline:
                rendered = "\n".join(strip.text for strip in transcript.lines)
                if "halo-tui-ok" in rendered:
                    break
                await pilot.pause(0.05)
            else:
                raise AssertionError("prompt did not work after /connect")
            assert "Traceback" not in rendered
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())
