"""Tests for v0.5 API key refs, /connect CLI+TUI, auth permissions and /model (A4)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from delta_harness.auth import (
    AuthStoreError,
    auth_file_mode_is_private,
    auth_store_path,
    load_auth_store,
    resolve_api_key_ref,
    resolve_auth_entry,
    save_auth_credential,
)
from delta_harness.cli import HarnessSession, app, run_session
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient, UsageMetrics, resolve_model_binding

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def _provider_config() -> dict[str, Any]:
    return {
        "providers": {
            "9router": {
                "preset": "9router",
                "type": "openai-compatible",
                "base_url": "http://localhost:20128/v1",
                "api_key": "{env:NINE_ROUTER_API_KEY}",
            },
            "anthropic": {
                "preset": "anthropic",
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "api_key": "{env:ANTHROPIC_API_KEY}",
            },
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "9router",
                "id": "planner-model",
                "context_limit": 100000,
                "output_limit": 8000,
            },
            "executor": {
                "provider": "anthropic",
                "id": "claude-main",
                "context_limit": 200000,
                "output_limit": 16000,
            },
            "worker_free": [],
        },
        "runtime": {"global_usage_db": None},
    }


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return type(
            "Result",
            (),
            {
                "content": "ok",
                "tool_calls": None,
                "usage": UsageMetrics(
                    input_tokens=10,
                    cached_tokens=0,
                    output_tokens=2,
                    usage_status="exact",
                    t_miss=10,
                ),
            },
        )()

    async def aclose(self) -> None:
        return None


def test_resolve_api_key_ref_literal_env_and_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    assert resolve_api_key_ref("literal-key", base_url="https://x.test") == "literal-key"
    assert (
        resolve_api_key_ref(
            "{env:MY_PROVIDER_KEY}",
            base_url="https://x.test",
            env={"MY_PROVIDER_KEY": "env-secret"},
        )
        == "env-secret"
    )
    assert resolve_api_key_ref("{env:MISSING}", base_url="https://x.test", env={}) is None

    save_auth_credential("myauth", "auth-secret-value", "https://api.example.test/v1")
    assert (
        resolve_api_key_ref(
            "{auth:myauth}", base_url="https://api.example.test/v1/"
        )
        == "auth-secret-value"
    )
    with pytest.raises(AuthStoreError):
        resolve_api_key_ref(
            "{auth:myauth}", base_url="https://attacker.example/v1"
        )


def test_auth_store_private_permissions_and_no_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    path = save_auth_credential(
        "openai", "sk-dummy-secret-1234567890", "https://api.openai.com/v1"
    )
    assert path == auth_store_path()
    assert path.is_file()
    store = load_auth_store()
    assert store["auth"]["openai"]["base_url"] == "https://api.openai.com/v1"
    assert store["auth"]["openai"]["key"] == "sk-dummy-secret-1234567890"
    assert auth_file_mode_is_private(path)
    if os.name != "nt":
        assert path.stat().st_mode & 0o077 == 0


def test_cli_connect_command_masked_input_saves_private_auth_without_printing_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config = tmp_path / "harness.config.json"
    config.write_text(json.dumps(_provider_config()), encoding="utf-8")
    secret = "my-cli-secret-value-9876543210"
    prompts: list[str] = []
    monkeypatch.setattr(
        "delta_harness.onboarding.fetch_provider_models", lambda *a, **k: []
    )

    def fake_getpass(prompt: str = "") -> str:
        prompts.append(prompt)
        return secret

    monkeypatch.setattr("getpass.getpass", fake_getpass)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["connect", "anthropic", "--config", str(config), "--name", "claude-key"],
    )
    assert result.exit_code == 0, result.output
    assert prompts and "tersamar" in prompts[0].lower()
    assert secret not in result.output
    assert auth_store_path().is_file()
    entry = load_auth_store()["auth"]["claude-key"]
    assert entry["key"] == secret
    assert entry["base_url"] == "https://api.anthropic.com"
    assert auth_file_mode_is_private(auth_store_path())


def test_session_slash_connect_masked_and_key_registered_in_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config = tmp_path / "harness.config.json"
    config.write_text(json.dumps(_provider_config()), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    secret = "plain-looking-secret-token-without-pattern"
    monkeypatch.setattr("getpass.getpass", lambda prompt="": secret)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    monkeypatch.setattr(
        "delta_harness.onboarding.fetch_provider_models", lambda *a, **k: []
    )
    session = HarnessSession(
        config=_provider_config(),
        config_path=config,
        workspace=ws,
        interactive=True,
        client=_FakeClient(),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-connect",
    )
    try:
        output = session.process_command("/connect anthropic claude-key")
        assert output is not None
        assert secret not in output
        assert "claude-key" in output
        entry = load_auth_store()["auth"]["claude-key"]
        assert entry["key"] == secret
        assert entry["base_url"] == "https://api.anthropic.com"
        assert secret not in session.vault.scrub(f"value={secret}").text
        assert "[SEC_" in session.vault.scrub(f"value={secret}").text
    finally:
        session.close()


def test_run_session_prompt_rejects_non_interactive_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config = tmp_path / "harness.config.json"
    config.write_text(json.dumps(_provider_config()), encoding="utf-8")
    session = HarnessSession(
        config=_provider_config(),
        config_path=config,
        workspace=tmp_path,
        interactive=False,
        client=_FakeClient(),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-connect-noninteractive",
    )
    try:
        output = session.process_command("/connect anthropic")
        assert "tidak dapat meminta" in output or "ditolak" in output.lower()
        assert not auth_store_path().exists()
    finally:
        session.close()


def test_slash_model_lists_and_switches_across_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(_provider_config()), encoding="utf-8")
    fake = _FakeClient()
    session = HarnessSession(
        config=_provider_config(),
        config_path=config_path,
        workspace=tmp_path,
        interactive=True,
        client=fake,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-model-picker",
    )
    try:
        listed = session.process_command("/model")
        assert "anthropic:claude-main" in listed
        assert "9router:planner-model" in listed
        switched = session.process_command("/model 2")
        assert "9router" in switched
        assert session.active_model_id == "planner-model"
        assert session.binding.provider_key == "9router"
        assert session.binding.protocol == "openai-compatible"
        # switching back to executor binding
        back = session.process_command("/model anthropic:claude-main")
        assert "anthropic" in back
        assert session.active_model_id == "claude-main"
        assert session.binding.provider_key == "anthropic"
        # CLI model command lists configured bindings
        runner = CliRunner()
        result = runner.invoke(app, ["model", "--config", str(config_path)])
        assert result.exit_code == 0, result.output
        assert "anthropic:claude-main" in result.output
    finally:
        session.close()


def test_openai_compatible_provider_uses_env_key_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-env-key-123456")
    cfg = _provider_config()
    seen: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "id": "m1",
                "model": "claude-main",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 1},
            },
        )

    client = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
    )
    from delta_harness.compiler.vault import LocalTokenVault

    client.vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    result = asyncio.run(
        client.chat([{"role": "user", "content": "hi"}], request_id="req-env-key")
    )
    assert result.content == "hi"
    assert seen[0].get("x-api-key") == "anthropic-env-key-123456"


def test_pilot_connect_modal_masked_saves_private_auth_without_leaking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from textual.widgets import Button, Input, RichLog

    from delta_harness.tui.app import CockpitApp, ConnectModal, ConnectUrlModal

    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config = tmp_path / "harness.config.json"
    config.write_text(json.dumps(_provider_config()), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    secret = "tui-connect-secret-abcdef1234567890"
    monkeypatch.setattr(
        "delta_harness.onboarding.fetch_provider_models", lambda *a, **k: []
    )
    app = CockpitApp(
        config_path=config,
        workspace=ws,
        client=_FakeClient(),
        session_id="S-tui-connect-pilot",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        loop = asyncio.get_running_loop()
        async with app.run_test(size=(130, 30)) as pilot:
            deadline = loop.time() + 8.0
            while app.state.session_id != "S-tui-connect-pilot":
                if loop.time() >= deadline:
                    raise AssertionError("timed out waiting for cockpit session")
                await pilot.pause(0.05)
            composer = app.query_one("#composer")
            composer.value = "/connect anthropic claude-tui"
            await pilot.press("enter")
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectUrlModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectUrlModal did not open")
                await pilot.pause(0.05)
            await pilot.click(app.screen.query_one("#connect-url-save", Button))
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectModal did not open")
                await pilot.pause(0.05)
            key_input = app.screen.query_one("#connect-key", Input)
            assert key_input.password is True
            key_input.value = secret
            await pilot.click(app.screen.query_one("#connect-save", Button))
            deadline = loop.time() + 8.0
            while not auth_store_path().is_file():
                if loop.time() >= deadline:
                    raise AssertionError("auth.json was not saved")
                await pilot.pause(0.05)
            await pilot.pause(0.2)
            entry = load_auth_store()["auth"]["claude-tui"]
            assert entry["key"] == secret
            assert entry["base_url"] == "https://api.anthropic.com"
            assert auth_file_mode_is_private(auth_store_path())
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert secret not in rendered
            assert secret not in str(app.query_one("#top-bar").render())
            assert secret not in str(app.query_one("#inspector-pane").render())
            assert all(secret not in entry.text for entry in app.state.transcript)
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())
