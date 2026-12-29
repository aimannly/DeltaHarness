"""Live config reload after /connect and /model in running REPL and TUI sessions.

Every case asserts the actual HTTP request (URL, auth header, model body),
not only success messages.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from delta_harness import onboarding
from delta_harness.auth import approve_host, load_auth_store, save_auth_credential
from delta_harness.cli import HarnessSession
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import (
    PACKAGE_DEFAULT_CONFIG,
    load_config,
    parse_jsonc,
    resolve_config,
)
from delta_harness.router import NineRouterClient


def _base_config(*, openai_key: str = "{env:OPENAI_API_KEY}") -> dict[str, Any]:
    return {
        "providers": {
            "openai": {
                "preset": "openai",
                "type": "openai-compatible",
                "base_url": "https://api.openai.com/v1",
                "api_key": openai_key,
            },
            "openrouter": {
                "preset": "openrouter",
                "type": "openai-compatible",
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "{env:OPENROUTER_API_KEY}",
            },
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "openai",
                "id": "gpt-plan",
                "context_limit": 100000,
                "output_limit": 8000,
            },
            "executor": {
                "provider": "openai",
                "id": "gpt-exec",
                "context_limit": 100000,
                "output_limit": 8000,
            },
        },
        "runtime": {"global_usage_db": None},
    }


def _write_config(
    directory: Path,
    data: dict[str, Any],
    name: str = "harness.config.json",
) -> Path:
    path = directory / name
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _scripted_input(values: list[str]) -> Any:
    iterator = iter(values)

    def fake(prompt: str = "") -> str:
        try:
            return next(iterator)
        except StopIteration as exc:
            raise EOFError(prompt) from exc

    return fake


def _make_real_client(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    workspace: Path | None = None,
    interactive: bool = False,
    confirm_fn: Any = None,
) -> NineRouterClient:
    def handler(request: httpx.Request) -> httpx.Response:
        try:
            body = json.loads(request.content.decode("utf-8"))
        except Exception:
            body = {}
        records.append(
            {
                "url": str(request.url),
                "authorization": request.headers.get("authorization"),
                "x-api-key": request.headers.get("x-api-key"),
                "body": body,
            }
        )
        model = str(body.get("model") or "model")
        return httpx.Response(
            200,
            json={
                "id": f"live-{len(records)}",
                "model": model,
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"ok-{request.url.host}",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 4},
            },
        )

    return NineRouterClient(
        config,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        workspace=workspace,
        interactive=interactive,
        confirm_fn=confirm_fn,
    )


def _vault() -> LocalTokenVault:
    return LocalTokenVault(
        include_repo_git_shas=False,
        include_lockfile_hashes=False,
    )


def _make_repl_session(
    tmp_path: Path,
    project: Path,
    config_path: Path,
    config_data: dict[str, Any],
    client: NineRouterClient,
    *,
    session_id: str,
    interactive: bool = True,
    confirm_fn: Any = None,
) -> HarnessSession:
    return HarnessSession(
        config=config_data,
        config_path=config_path,
        workspace=project,
        interactive=interactive,
        confirm_fn=confirm_fn,
        client=client,
        vault=_vault(),
        ledger_path=tmp_path / f"ledger-{session_id}.db",
        usage_db_path=tmp_path / f"usage-{session_id}.db",
        session_id=session_id,
        stream=False,
    )


def test_repl_first_connect_without_project_config_creates_global_and_reloads_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    project = tmp_path / "empty-project"
    project.mkdir()
    monkeypatch.chdir(project)

    secret = "repl-first-openrouter-key-123456"
    monkeypatch.setattr("builtins.input", _scripted_input(["", "1"]))
    monkeypatch.setattr("getpass.getpass", lambda prompt="": secret)
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["openai/gpt-4o-mini"],
    )
    records: list[dict[str, Any]] = []
    client = _make_real_client(load_config(PACKAGE_DEFAULT_CONFIG), records)
    session = _make_repl_session(
        tmp_path,
        project,
        PACKAGE_DEFAULT_CONFIG,
        load_config(PACKAGE_DEFAULT_CONFIG),
        client,
        session_id="S-repl-live-global",
    )
    try:
        before = session.process_message("halo")
        assert "/connect" in before
        assert records == []

        connected = session.process_command("/connect openrouter")
        assert connected is not None
        assert "openrouter" in connected
        assert secret not in connected

        global_config = home / "config.jsonc"
        assert global_config.is_file()
        assert not (project / "harness.config.json").exists()
        assert session.config_path is not None
        assert session.config_path.resolve() == global_config.resolve()
        assert resolve_config(start=project).path.resolve() == global_config.resolve()
        assert session.binding.base_url == "https://openrouter.ai/api/v1"
        assert session.active_model_id == "openai/gpt-4o-mini"
        assert (
            session.client.config["models"]["executor"]["id"]
            == "openai/gpt-4o-mini"
        )
        scrubbed = session.vault.scrub(f"token={secret}").text
        assert secret not in scrubbed
        assert "[SEC_" in scrubbed

        reply = session.process_message("halo")
        assert "ok-openrouter.ai" in reply
        assert len(records) == 1
        request = records[0]
        assert request["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert request["authorization"] == f"Bearer {secret}"
        assert request["body"]["model"] == "openai/gpt-4o-mini"
    finally:
        session.close()


def test_repl_project_connect_provider_and_key_only_reloads_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "old-openai-key-123456")
    project = tmp_path / "project"
    project.mkdir()
    config_path = _write_config(project, _base_config())
    key_one = "repl-openrouter-key-one-123456"
    key_two = "repl-openrouter-key-two-654321"
    getpass_keys = iter([key_one, key_two])
    monkeypatch.setattr("getpass.getpass", lambda prompt="": next(getpass_keys))
    monkeypatch.setattr(
        "builtins.input",
        _scripted_input(["", "1", "", "1"]),
    )
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["openai/gpt-new"],
    )
    records: list[dict[str, Any]] = []
    client = _make_real_client(load_config(config_path), records)
    session = _make_repl_session(
        tmp_path,
        project,
        config_path,
        load_config(config_path),
        client,
        session_id="S-repl-live-project",
    )
    try:
        assert "ok-api.openai.com" in session.process_message("halo")
        assert len(records) == 1
        assert records[0]["url"] == "https://api.openai.com/v1/chat/completions"
        assert records[0]["authorization"] == "Bearer old-openai-key-123456"

        switched = session.process_command("/connect openrouter")
        assert switched is not None
        assert "openrouter" in switched
        assert session.config_path.resolve() == config_path.resolve()
        assert session.binding.provider_key == "openrouter"
        assert session.binding.base_url == "https://openrouter.ai/api/v1"
        assert session.client.config["models"]["executor"]["provider"] == "openrouter"
        scrubbed = session.vault.scrub(f"token={key_one}").text
        assert key_one not in scrubbed and "[SEC_" in scrubbed

        assert "ok-openrouter.ai" in session.process_message("halo")
        assert len(records) == 2
        assert records[1]["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert records[1]["authorization"] == f"Bearer {key_one}"
        assert records[1]["body"]["model"] == "openai/gpt-new"

        key_only = session.process_command("/connect openrouter")
        assert key_only is not None
        assert "openrouter" in key_only
        assert load_auth_store()["auth"]["openrouter"]["key"] == key_two
        scrubbed_two = session.vault.scrub(f"token={key_two}").text
        assert key_two not in scrubbed_two and "[SEC_" in scrubbed_two

        assert "ok-openrouter.ai" in session.process_message("halo")
        assert len(records) == 3
        assert records[2]["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert records[2]["authorization"] == f"Bearer {key_two}"
        assert records[2]["body"]["model"] == "openai/gpt-new"
    finally:
        session.close()


def test_repl_model_switch_reloads_client_binding_and_key_into_vault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "old-openai-key-123456")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-env-key-abcdef123456")
    project = tmp_path / "project"
    project.mkdir()
    config_path = _write_config(project, _base_config())
    records: list[dict[str, Any]] = []
    client = _make_real_client(load_config(config_path), records)
    session = _make_repl_session(
        tmp_path,
        project,
        config_path,
        load_config(config_path),
        client,
        session_id="S-repl-live-model",
    )
    try:
        assert "ok-api.openai.com" in session.process_message("halo")
        assert records[0]["url"] == "https://api.openai.com/v1/chat/completions"
        assert records[0]["authorization"] == "Bearer old-openai-key-123456"

        switched = session.process_command("/model openrouter:or-model-x")
        assert switched is not None
        data = parse_jsonc(config_path.read_text(encoding="utf-8"))
        assert data["models"]["executor"]["provider"] == "openrouter"
        assert data["models"]["executor"]["id"] == "or-model-x"
        assert session.binding.provider_key == "openrouter"
        assert session.binding.base_url == "https://openrouter.ai/api/v1"
        assert session.client.config["models"]["executor"]["provider"] == "openrouter"
        assert (
            session.client.config["models"]["executor"]["id"] == "or-model-x"
        )
        scrubbed = session.vault.scrub("value=or-env-key-abcdef123456").text
        assert "or-env-key-abcdef123456" not in scrubbed

        assert "ok-openrouter.ai" in session.process_message("halo")
        assert len(records) == 2
        assert records[1]["url"] == "https://openrouter.ai/api/v1/chat/completions"
        assert records[1]["authorization"] == "Bearer or-env-key-abcdef123456"
        assert records[1]["body"]["model"] == "or-model-x"
    finally:
        session.close()


def test_repl_model_switch_reloads_changed_provider_config_and_approved_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "old-openai-key-123456")
    monkeypatch.setenv("PROXY_API_KEY", "old-proxy-key-123456")
    project = tmp_path / "project"
    project.mkdir()
    old_base = "https://old-proxy.example.test/v1"
    base_url = "https://proxy.example.test/v1"
    save_auth_credential("proxy", "proxy-key-123456", base_url)
    approve_host(project, "proxy.example.test", provider="proxy", base_url=base_url)
    initial = _base_config()
    initial["providers"]["proxy"] = {
        "type": "openai-compatible",
        "base_url": old_base,
        "api_key": "{env:PROXY_API_KEY}",
    }
    config_path = _write_config(project, initial)
    records: list[dict[str, Any]] = []
    confirm_prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        confirm_prompts.append(prompt)
        return True

    client = _make_real_client(
        load_config(config_path),
        records,
        workspace=project,
        interactive=True,
        confirm_fn=confirm,
    )
    session = _make_repl_session(
        tmp_path,
        project,
        config_path,
        load_config(config_path),
        client,
        session_id="S-repl-live-host",
        confirm_fn=confirm,
    )
    try:
        assert "ok-api.openai.com" in session.process_message("halo")
        assert records[0]["url"] == "https://api.openai.com/v1/chat/completions"
        # Simulate an externally updated provider entry on disk before /model.
        updated = _base_config()
        updated["providers"]["proxy"] = {
            "type": "openai-compatible",
            "base_url": base_url,
            "api_key": "{auth:proxy}",
        }
        config_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        switched = session.process_command("/model proxy:proxy-model")
        assert switched is not None
        assert session.binding.provider_key == "proxy"
        assert session.binding.base_url == base_url
        assert session.client.config["providers"]["proxy"]["base_url"] == base_url
        scrubbed = session.vault.scrub("value=proxy-key-123456").text
        assert "proxy-key-123456" not in scrubbed

        assert "ok-proxy.example.test" in session.process_message("halo")
        assert len(records) == 2
        assert records[1]["url"] == f"{base_url}/chat/completions"
        assert records[1]["authorization"] == "Bearer proxy-key-123456"
        assert records[1]["body"]["model"] == "proxy-model"
        # The host was approved for this project; no extra prompt is required.
        assert confirm_prompts == []
    finally:
        session.close()


async def _wait_until(
    pilot: Any,
    predicate: Any,
    *,
    timeout: float = 12.0,
    message: str = "condition not reached",
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError(message)
        await pilot.pause(0.05)


async def _tui_connect(
    app: Any,
    pilot: Any,
    provider: str,
    *,
    secret: str,
    model_choice: str = "1",
    url: str | None = None,
) -> None:
    from textual.widgets import Button, Input

    from delta_harness.tui.app import (
        ConnectModal,
        ConnectModelModal,
        ConnectUrlModal,
    )

    composer = app.query_one("#composer")
    composer.value = f"/connect {provider}"
    await pilot.press("enter")
    await _wait_until(
        pilot,
        lambda: isinstance(app.screen, ConnectUrlModal),
        message="ConnectUrlModal did not open",
    )
    if url is not None:
        app.screen.query_one("#connect-url-input", Input).value = url
        await pilot.pause(0.05)
    await pilot.click(app.screen.query_one("#connect-url-save", Button))
    await _wait_until(
        pilot,
        lambda: isinstance(app.screen, ConnectModal),
        message="ConnectModal did not open",
    )
    app.screen.query_one("#connect-key", Input).value = secret
    await pilot.click(app.screen.query_one("#connect-save", Button))
    await _wait_until(
        pilot,
        lambda: isinstance(app.screen, ConnectModelModal),
        message="ConnectModelModal did not open",
    )
    if model_choice is not None:
        app.screen.query_one("#connect-model-input", Input).value = model_choice
    await pilot.click(app.screen.query_one("#connect-model-save", Button))


async def _tui_prompt_and_wait(
    app: Any,
    pilot: Any,
    records: list[dict[str, Any]],
    *,
    expected_count: int,
    expected_text: str,
) -> None:
    from textual.widgets import RichLog

    composer = app.query_one("#composer")
    composer.value = "halo"
    await pilot.press("enter")

    def done() -> bool:
        if len(records) < expected_count:
            return False
        transcript = app.query_one("#transcript-pane", RichLog)
        rendered = "\n".join(strip.text for strip in transcript.lines)
        return expected_text in rendered

    await _wait_until(
        pilot,
        done,
        timeout=15.0,
        message=f"prompt did not produce {expected_text!r}",
    )


async def _tui_exit(app: Any, pilot: Any) -> None:
    composer = app.query_one("#composer")
    composer.value = "/exit"
    await pilot.press("enter")


def test_tui_first_connect_without_project_config_creates_global_and_reloads_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.tui.app import CockpitApp

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    project = tmp_path / "empty-tui-project"
    project.mkdir()
    monkeypatch.chdir(project)
    secret = "tui-first-openrouter-key-123456"
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["openai/gpt-4o-mini"],
    )
    records: list[dict[str, Any]] = []
    config_data = load_config(PACKAGE_DEFAULT_CONFIG)
    client = _make_real_client(config_data, records, workspace=project, interactive=True)
    app = CockpitApp(
        config_path=PACKAGE_DEFAULT_CONFIG,
        workspace=project,
        client=client,
        session_id="S-tui-live-global",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        async with app.run_test(size=(130, 30)) as pilot:
            await _wait_until(
                pilot,
                lambda: app.state.session_id == "S-tui-live-global",
                timeout=8.0,
                message="timed out waiting for cockpit session",
            )
            await _tui_connect(
                app,
                pilot,
                "openrouter",
                secret=secret,
                model_choice="1",
            )
            global_config = home / "config.jsonc"
            await _wait_until(
                pilot,
                lambda: global_config.is_file()
                and app.state.model_id == "openai/gpt-4o-mini",
                timeout=15.0,
                message="model/config was not applied by TUI /connect",
            )
            assert not (project / "harness.config.json").exists()
            assert app.worker is not None and app.worker.session is not None
            assert (
                app.worker.session.config_path.resolve()
                == global_config.resolve()
            )
            scrubbed = app.worker.session.vault.scrub(f"token={secret}").text
            assert secret not in scrubbed and "[SEC_" in scrubbed

            await _tui_prompt_and_wait(
                app,
                pilot,
                records,
                expected_count=1,
                expected_text="ok-openrouter.ai",
            )
            request = records[0]
            assert request["url"] == "https://openrouter.ai/api/v1/chat/completions"
            assert request["authorization"] == f"Bearer {secret}"
            assert request["body"]["model"] == "openai/gpt-4o-mini"
            await _tui_exit(app, pilot)

    asyncio.run(run())


def test_tui_project_connect_provider_and_key_only_reloads_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.tui.app import CockpitApp

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "old-openai-key-123456")
    project = tmp_path / "tui-project"
    project.mkdir()
    config_path = _write_config(project, _base_config())
    key_one = "tui-openrouter-key-one-123456"
    key_two = "tui-openrouter-key-two-654321"
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["openai/gpt-new"],
    )
    records: list[dict[str, Any]] = []
    client = _make_real_client(load_config(config_path), records, workspace=project, interactive=True)
    app = CockpitApp(
        config_path=config_path,
        workspace=project,
        client=client,
        session_id="S-tui-live-project",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        async with app.run_test(size=(130, 30)) as pilot:
            await _wait_until(
                pilot,
                lambda: app.state.session_id == "S-tui-live-project",
                timeout=8.0,
                message="timed out waiting for cockpit session",
            )
            await _tui_prompt_and_wait(
                app,
                pilot,
                records,
                expected_count=1,
                expected_text="ok-api.openai.com",
            )
            assert records[0]["url"] == "https://api.openai.com/v1/chat/completions"
            assert records[0]["authorization"] == "Bearer old-openai-key-123456"

            await _tui_connect(
                app,
                pilot,
                "openrouter",
                secret=key_one,
                model_choice="1",
            )
            await _wait_until(
                pilot,
                lambda: parse_jsonc(config_path.read_text(encoding="utf-8"))[
                    "models"
                ]["executor"]["provider"]
                == "openrouter"
                and app.state.model_id == "openai/gpt-new",
                timeout=15.0,
                message="provider change was not applied by TUI /connect",
            )
            assert app.worker is not None and app.worker.session is not None
            assert app.worker.session.binding.base_url == "https://openrouter.ai/api/v1"
            assert (
                app.worker.session.client.config["models"]["executor"]["provider"]
                == "openrouter"
            )
            scrubbed = app.worker.session.vault.scrub(f"token={key_one}").text
            assert key_one not in scrubbed and "[SEC_" in scrubbed

            await _tui_prompt_and_wait(
                app,
                pilot,
                records,
                expected_count=2,
                expected_text="ok-openrouter.ai",
            )
            assert records[1]["url"] == "https://openrouter.ai/api/v1/chat/completions"
            assert records[1]["authorization"] == f"Bearer {key_one}"
            assert records[1]["body"]["model"] == "openai/gpt-new"

            await _tui_connect(
                app,
                pilot,
                "openrouter",
                secret=key_two,
                model_choice="1",
            )
            await _wait_until(
                pilot,
                lambda: load_auth_store()["auth"]["openrouter"]["key"] == key_two
                and app.worker is not None
                and getattr(app.worker.session, "binding", None) is not None,
                timeout=15.0,
                message="key-only change was not applied by TUI /connect",
            )
            await pilot.pause(0.2)
            assert app.worker is not None and app.worker.session is not None
            scrubbed_two = app.worker.session.vault.scrub(f"token={key_two}").text
            assert key_two not in scrubbed_two and "[SEC_" in scrubbed_two

            await _tui_prompt_and_wait(
                app,
                pilot,
                records,
                expected_count=3,
                expected_text="ok-openrouter.ai",
            )
            assert records[2]["url"] == "https://openrouter.ai/api/v1/chat/completions"
            assert records[2]["authorization"] == f"Bearer {key_two}"
            assert records[2]["body"]["model"] == "openai/gpt-new"
            await _tui_exit(app, pilot)

    asyncio.run(run())


def test_tui_model_switch_reloads_client_binding_and_key_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.tui.app import CockpitApp

    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "old-openai-key-123456")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-env-key-abcdef123456")
    project = tmp_path / "tui-model-project"
    project.mkdir()
    config_path = _write_config(project, _base_config())
    records: list[dict[str, Any]] = []
    client = _make_real_client(load_config(config_path), records, workspace=project, interactive=True)
    app = CockpitApp(
        config_path=config_path,
        workspace=project,
        client=client,
        session_id="S-tui-live-model",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        async with app.run_test(size=(130, 30)) as pilot:
            await _wait_until(
                pilot,
                lambda: app.state.session_id == "S-tui-live-model",
                timeout=8.0,
                message="timed out waiting for cockpit session",
            )
            await _tui_prompt_and_wait(
                app,
                pilot,
                records,
                expected_count=1,
                expected_text="ok-api.openai.com",
            )
            assert records[0]["url"] == "https://api.openai.com/v1/chat/completions"
            assert records[0]["authorization"] == "Bearer old-openai-key-123456"

            composer = app.query_one("#composer")
            composer.value = "/model openrouter:or-model-x"
            await pilot.press("enter")
            await _wait_until(
                pilot,
                lambda: app.state.model_id == "or-model-x",
                timeout=12.0,
                message="/model did not update active model in TUI",
            )
            assert app.worker is not None and app.worker.session is not None
            assert app.worker.session.binding.provider_key == "openrouter"
            assert app.worker.session.binding.base_url == "https://openrouter.ai/api/v1"
            assert (
                app.worker.session.client.config["models"]["executor"]["provider"]
                == "openrouter"
            )
            scrubbed = app.worker.session.vault.scrub(
                "value=or-env-key-abcdef123456"
            ).text
            assert "or-env-key-abcdef123456" not in scrubbed

            await _tui_prompt_and_wait(
                app,
                pilot,
                records,
                expected_count=2,
                expected_text="ok-openrouter.ai",
            )
            assert records[1]["url"] == "https://openrouter.ai/api/v1/chat/completions"
            assert records[1]["authorization"] == "Bearer or-env-key-abcdef123456"
            assert records[1]["body"]["model"] == "or-model-x"
            await _tui_exit(app, pilot)

    asyncio.run(run())
