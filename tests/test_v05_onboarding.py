"""v0.5 onboarding, migration, persistence and security hardening tests.

Covers:
A1 /connect one flow + JSONC comments + global config + model fetch
A2 /model, /planner, /executor and CLI model persistence
A3 legacy gateway migration with backup
A4 provider-agnostic package/init defaults without fabricated model ids
A5 empty key / HTTP 401 terminal errors with provider + remediation
A6 new-project OpenRouter/Anthropic acceptance with zero 9Router requests
B1 global bound host approvals; workspace trusted_hosts.json ignored
B2 non-local http:// with API key rejected before HTTP
B3 tiny USD/IDR cost formatting never shows zero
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
from delta_harness.auth import (
    approval_file_path,
    approve_host,
    auth_store_path,
    host_is_approved,
    load_auth_store,
)
from delta_harness.cli import HarnessSession, app, run_session
from delta_harness.config import (
    ConfigError,
    PACKAGE_DEFAULT_CONFIG,
    delete_jsonc_path,
    load_config,
    parse_jsonc,
    resolve_config,
    set_jsonc_path,
)
from delta_harness.providers import PROVIDER_PRESETS
from delta_harness.router import (
    NineRouterClient,
    RouterError,
    RouterHTTPError,
    UsageMetrics,
    resolve_model_binding,
)
from delta_harness.compiler.vault import LocalTokenVault

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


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


def _provider_config(
    *,
    providers: dict[str, Any] | None = None,
    planner: dict[str, Any] | None = None,
    executor: dict[str, Any] | None = None,
) -> dict[str, Any]:
    providers = providers or {
        "openai": {
            "preset": "openai",
            "type": "openai-compatible",
            "base_url": "https://api.openai.com/v1",
            "api_key": "{env:OPENAI_API_KEY}",
        },
        "anthropic": {
            "preset": "anthropic",
            "type": "anthropic",
            "base_url": "https://api.anthropic.com",
            "api_key": "{env:ANTHROPIC_API_KEY}",
        },
    }
    return {
        "providers": providers,
        "models": {
            "default_single_lane_role": "executor",
            "planner": planner
            or {
                "provider": "openai",
                "id": "gpt-planner",
                "context_limit": 100000,
                "output_limit": 8000,
            },
            "executor": executor
            or {
                "provider": "anthropic",
                "id": "claude-executor",
                "context_limit": 200000,
                "output_limit": 16000,
            },
        },
        "runtime": {"global_usage_db": None},
    }


def _fake_json_response(model: str = "m", content: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "req-ok",
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 2},
        },
    )


# --- A1: JSONC editor, /connect flow, model fetch, global config ------------


def test_jsonc_editor_preserves_comments_on_set_delete() -> None:
    text = """{
  // keep this line comment
  "models": {
    "planner": {
      /* keep block comment */
      "id": "old",
      "fallback": "legacy/model",
      "context_limit": 1000,
      "output_limit": 100,
    },
    "executor": {
      "id": "exec",
      "context_limit": 1000,
      "output_limit": 100,
    },
  },
}"""
    edited = set_jsonc_path(text, ["models", "planner", "id"], "new-model")
    edited = delete_jsonc_path(edited, ["models", "planner", "fallback"])
    assert "// keep this line comment" in edited
    assert "/* keep block comment */" in edited
    data = parse_jsonc(edited, source="demo.jsonc")
    assert data["models"]["planner"]["id"] == "new-model"
    assert "fallback" not in data["models"]["planner"]
    assert data["models"]["executor"]["id"] == "exec"


def test_fetch_provider_models_openai_and_anthropic_parsing() -> None:
    seen: list[httpx.Request] = []

    def openai_handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"data": [{"id": "openai/gpt-a"}, {"id": "openai/gpt-b"}]})

    models = onboarding.fetch_provider_models(
        "openrouter",
        "https://openrouter.ai/api/v1",
        "dummy-openrouter-key",
        protocol="openai-compatible",
        transport=httpx.MockTransport(openai_handler),
    )
    assert models == ["openai/gpt-a", "openai/gpt-b"]
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/models"
    assert seen[0].headers.get("authorization") == "Bearer dummy-openrouter-key"

    anthropic_seen: list[httpx.Request] = []

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        anthropic_seen.append(request)
        return httpx.Response(200, json={"data": [{"id": "claude-a"}, {"id": "claude-b"}]})

    anthropic_models = onboarding.fetch_provider_models(
        "anthropic",
        "https://api.anthropic.com",
        "dummy-anthropic-key",
        protocol="anthropic",
        transport=httpx.MockTransport(anthropic_handler),
    )
    assert anthropic_models == ["claude-a", "claude-b"]
    assert str(anthropic_seen[0].url) == "https://api.anthropic.com/v1/models"
    assert anthropic_seen[0].headers.get("x-api-key") == "dummy-anthropic-key"
    assert anthropic_seen[0].headers.get("anthropic-version")

    # Best-effort: failures return an empty list instead of raising.
    def broken_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="nope")

    assert (
        onboarding.fetch_provider_models(
            "openrouter",
            "https://openrouter.ai/api/v1",
            "dummy",
            protocol="openai-compatible",
            transport=httpx.MockTransport(broken_handler),
        )
        == []
    )


def test_connect_creates_global_config_and_replaces_key_on_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)

    secrets = iter(["first-openrouter-secret-123", "second-openrouter-secret-456"])
    monkeypatch.setattr("getpass.getpass", lambda prompt="": next(secrets))
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    runner = CliRunner()

    first = runner.invoke(
        app, ["connect", "openrouter", "--model", "openai/gpt-4o-mini"]
    )
    assert first.exit_code == 0, first.output
    # No project config was created; the global config is the single source.
    assert not (project / "harness.config.json").exists()
    assert not (project / "harness.config.jsonc").exists()
    resolved = resolve_config(start=project)
    assert resolved.source == "global"
    assert resolved.path.parent == home.resolve()
    data = resolved.data
    assert "gateway" not in data
    assert data["providers"]["openrouter"]["api_key"] == "{auth:openrouter}"
    for role in ("planner", "executor"):
        assert data["models"][role]["provider"] == "openrouter"
        assert data["models"][role]["id"] == "openai/gpt-4o-mini"
        assert "fallback" not in data["models"][role]
    assert (
        load_auth_store()["auth"]["openrouter"]["key"]
        == "first-openrouter-secret-123"
    )

    second = runner.invoke(
        app, ["connect", "openrouter", "--model", "openai/gpt-4o-mini"]
    )
    assert second.exit_code == 0, second.output
    auth_text = auth_store_path().read_text(encoding="utf-8")
    assert "second-openrouter-secret-456" in auth_text
    assert "first-openrouter-secret-123" not in auth_text
    assert "first-openrouter-secret-123" not in second.output
    assert "second-openrouter-secret-456" not in second.output
    # Re-run keeps the same auth reference and still no gateway/9Router binding.
    data2 = resolve_config(start=project).data
    assert data2["providers"]["openrouter"]["api_key"] == "{auth:openrouter}"
    assert data2["models"]["executor"]["provider"] == "openrouter"


def test_connect_cli_flow_fetches_models_and_preserves_jsonc_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config = tmp_path / "harness.config.jsonc"
    original = """{
  // project comment must survive /connect
  "providers": {
    "openai": {
      "preset": "openai",
      "type": "openai-compatible",
      "base_url": "https://api.openai.com/v1",
      "api_key": "{env:OPENAI_API_KEY}",
    },
  },
  "models": {
    "default_single_lane_role": "executor",
    "planner": {
      "provider": "openai",
      "id": "gpt-planner",
      "context_limit": 100000,
      "output_limit": 8000,
      "fallback": "kenari/legacy-fallback",
    },
    "executor": {
      "provider": "openai",
      "id": "gpt-executor",
      "context_limit": 100000,
      "output_limit": 8000,
      "fallback": {"provider": "openai", "id": "gpt-planner"},
    },
    "worker_free": ["legacy/free"],
  },
}"""
    config.write_text(original, encoding="utf-8")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "or-secret-123456789")
    called: list[tuple[str, str, str | None, str | None]] = []

    def fake_fetch(
        provider: str,
        base_url: str,
        api_key: str | None,
        *,
        protocol: str | None = None,
        timeout: float = 1.5,
        transport: Any | None = None,
    ) -> list[str]:
        called.append((provider, base_url, api_key, protocol))
        return ["openrouter/model-one", "openrouter/model-two"]

    monkeypatch.setattr(onboarding, "fetch_provider_models", fake_fetch)
    url_model_answers = iter(["", "2"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(url_model_answers))
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "connect",
            "openrouter",
            "--config",
            str(config),
            "--name",
            "or-key",
        ],
    )
    assert result.exit_code == 0, result.output
    assert called and called[0][0] == "openrouter"
    assert called[0][2] == "or-secret-123456789"
    text = config.read_text(encoding="utf-8")
    assert "// project comment must survive /connect" in text
    data = parse_jsonc(text, source=str(config))
    assert "gateway" not in data
    assert data["providers"]["openrouter"]["api_key"] == "{auth:or-key}"
    assert data["providers"]["openrouter"]["base_url"] == "https://openrouter.ai/api/v1"
    assert data["providers"]["openrouter"]["type"] == "openai-compatible"
    for role in ("planner", "executor"):
        assert data["models"][role]["provider"] == "openrouter"
        assert data["models"][role]["id"] == "openrouter/model-two"
        assert "fallback" not in data["models"][role]
    assert data["models"]["worker_free"] == ["legacy/free"]
    assert load_auth_store()["auth"]["or-key"]["key"] == "or-secret-123456789"


def test_connect_repl_flow_fetches_models_and_applies_to_both_lanes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(_provider_config()), encoding="utf-8")
    secret = "repl-connect-secret-987654321"
    monkeypatch.setattr("getpass.getpass", lambda prompt="": secret)
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["gpt-new-a", "gpt-new-b"],
    )
    repl_answers = iter(["", "1"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(repl_answers))
    session = HarnessSession(
        config=load_config(config_path),
        config_path=config_path,
        workspace=tmp_path,
        interactive=True,
        client=_FakeClient(),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-repl-connect",
    )
    try:
        output = session.process_command("/connect openrouter")
        assert output is not None
        assert secret not in output
        assert "openrouter" in output
        assert "gpt-new-a" in output
        data = json.loads(config_path.read_text(encoding="utf-8"))
        assert data["providers"]["openrouter"]["api_key"] == "{auth:openrouter}"
        for role in ("planner", "executor"):
            assert data["models"][role]["provider"] == "openrouter"
            assert data["models"][role]["id"] == "gpt-new-a"
        assert session._lane_states["planner"].model_id == "gpt-new-a"
        assert session._lane_states["executor"].model_id == "gpt-new-a"
        assert session._lane_states["planner"].binding.provider_key == "openrouter"
        assert session._lane_states["executor"].binding.provider_key == "openrouter"
    finally:
        session.close()


# --- A2: /model, /planner, /executor and CLI model persistence ---------------


def test_session_model_command_persists_all_and_single_roles_with_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config_path = tmp_path / "harness.config.jsonc"
    config_path.write_text(
        """{
  // model persistence keeps comments
  "providers": {
    "openai": {
      "preset": "openai",
      "type": "openai-compatible",
      "base_url": "https://api.openai.com/v1",
      "api_key": "{env:OPENAI_API_KEY}",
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
  "runtime": {"global_usage_db": null},
}""",
        encoding="utf-8",
    )
    session = HarnessSession(
        config=load_config(config_path),
        config_path=config_path,
        workspace=tmp_path,
        interactive=True,
        client=_FakeClient(),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-model-persist",
    )
    try:
        # Active lane (executor) switches to planner's binding via number.
        out = session.process_command("/model 2")
        assert "openai" in out and "gpt-planner" in out
        data = parse_jsonc(config_path.read_text(encoding="utf-8"))
        assert data["models"]["executor"]["provider"] == "openai"
        assert data["models"]["executor"]["id"] == "gpt-planner"
        # planner untouched
        assert data["models"]["planner"]["provider"] == "openai"
        # All roles flag in any position.
        out_all = session.process_command("/model anthropic:claude-shared semua")
        assert "anthropic" in out_all and "claude-shared" in out_all
        data = parse_jsonc(config_path.read_text(encoding="utf-8"))
        for role in ("planner", "executor"):
            assert data["models"][role]["provider"] == "anthropic"
            assert data["models"][role]["id"] == "claude-shared"
        # Single role via --role and --planner/--executor tokens.
        session.process_command("/model --role planner openai:gpt-plan-2")
        data = parse_jsonc(config_path.read_text(encoding="utf-8"))
        assert data["models"]["planner"]["provider"] == "openai"
        assert data["models"]["planner"]["id"] == "gpt-plan-2"
        assert data["models"]["executor"]["id"] == "claude-shared"
        session.process_command("/model --executor anthropic:claude-exec-3")
        data = parse_jsonc(config_path.read_text(encoding="utf-8"))
        assert data["models"]["executor"]["provider"] == "anthropic"
        assert data["models"]["executor"]["id"] == "claude-exec-3"
        session.process_command("/model all openai:gpt-all")
        data = parse_jsonc(config_path.read_text(encoding="utf-8"))
        for role in ("planner", "executor"):
            assert data["models"][role]["provider"] == "openai"
            assert data["models"][role]["id"] == "gpt-all"
        assert "// model persistence keeps comments" in config_path.read_text(
            encoding="utf-8"
        )
    finally:
        session.close()


def test_session_planner_executor_commands_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(_provider_config()), encoding="utf-8")
    session = HarnessSession(
        config=load_config(config_path),
        config_path=config_path,
        workspace=tmp_path,
        interactive=True,
        client=_FakeClient(),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-planner-exec-persist",
    )
    try:
        session.process_command("/planner openai:gpt-planner-2")
        session.process_command("/executor anthropic:claude-executor-2")
        data = json.loads(config_path.read_text(encoding="utf-8"))
        assert data["models"]["planner"]["provider"] == "openai"
        assert data["models"]["planner"]["id"] == "gpt-planner-2"
        assert data["models"]["executor"]["provider"] == "anthropic"
        assert data["models"]["executor"]["id"] == "claude-executor-2"
        # Legacy gateway-only config must not be mutated by slash commands.
        legacy = tmp_path / "legacy.json"
        legacy_bytes = CONFIG_PATH.read_bytes()
        legacy.write_bytes(legacy_bytes)
        legacy_session = HarnessSession(
            config=load_config(legacy),
            config_path=legacy,
            workspace=tmp_path,
            interactive=True,
            client=_FakeClient(),
            ledger_path=tmp_path / "ledger2.db",
            usage_db_path=tmp_path / "usage2.db",
            session_id="S-legacy-model",
        )
        try:
            legacy_session.process_command("/planner custom/other")
            assert legacy.read_bytes() == legacy_bytes
        finally:
            legacy_session.close()
    finally:
        session.close()


def test_cli_model_command_persists_all_and_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(_provider_config()), encoding="utf-8")
    runner = CliRunner()
    role_result = runner.invoke(
        app,
        [
            "model",
            "--config",
            str(config_path),
            "--role",
            "planner",
            "openai:gpt-plan-cli",
        ],
    )
    assert role_result.exit_code == 0, role_result.output
    data = json.loads(config_path.read_text(encoding="utf-8"))
    assert data["models"]["planner"]["provider"] == "openai"
    assert data["models"]["planner"]["id"] == "gpt-plan-cli"
    assert data["models"]["executor"]["id"] == "claude-executor"

    all_result = runner.invoke(
        app,
        [
            "model",
            "--config",
            str(config_path),
            "--all",
            "anthropic:claude-cli-all",
        ],
    )
    assert all_result.exit_code == 0, all_result.output
    data = json.loads(config_path.read_text(encoding="utf-8"))
    for role in ("planner", "executor"):
        assert data["models"][role]["provider"] == "anthropic"
        assert data["models"][role]["id"] == "claude-cli-all"

    # Listing behaviour stays unchanged.
    listing = runner.invoke(app, ["model", "--config", str(config_path)])
    assert listing.exit_code == 0, listing.output
    assert "Tersedia" in listing.output or "tersedia" in listing.output


# --- A3: legacy gateway migration -------------------------------------------


def test_connect_migrates_legacy_gateway_with_backup_and_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config_path = tmp_path / "harness.config.jsonc"
    original = """{
  // migration must keep this comment
  "gateway": {
    "base_url": "http://localhost:20128/v1",
    "timeout_sec": 120,
    "version": "0.6.3",
  },
  "models": {
    "default_single_lane_role": "executor",
    "planner": {
      "id": "kenari/planner",
      "context_limit": 100000,
      "output_limit": 8000,
    },
    "executor": {
      "id": "kenari/executor",
      "context_limit": 100000,
      "output_limit": 8000,
      "fallback": "kenari/fallback",
    },
  },
  "runtime": {"global_usage_db": null},
}"""
    config_path.write_text(original, encoding="utf-8")
    result = onboarding.apply_connect_config(
        config_path=config_path,
        workspace=tmp_path,
        source="project",
        provider="openrouter",
        auth_name="migrated-or",
        base_url="https://openrouter.ai/api/v1",
        model_id="openrouter/model-migrated",
        confirm_migration=lambda prompt: True,
    )
    assert result.migrated is True
    backup = config_path.with_name(config_path.name + ".bak")
    assert backup.is_file()
    assert backup.read_text(encoding="utf-8") == original
    text = config_path.read_text(encoding="utf-8")
    assert "// migration must keep this comment" in text
    data = parse_jsonc(text, source=str(config_path))
    assert "gateway" not in data
    nine = data["providers"]["9router"]
    assert nine["preset"] == "9router"
    assert nine["type"] == "openai-compatible"
    assert nine["base_url"] == "http://localhost:20128/v1"
    assert nine["api_key"] == "{env:NINE_ROUTER_API_KEY}"
    for role in ("planner", "executor"):
        assert data["providers"]["openrouter"]["api_key"] == "{auth:migrated-or}"
        assert data["models"][role]["provider"] == "openrouter"
        assert data["models"][role]["id"] == "openrouter/model-migrated"
        assert "fallback" not in data["models"][role]

    # Pure migration maps bindings to providers.9router and removes gateway.
    pure = onboarding.migrate_legacy_gateway_text(original, source=str(config_path))
    pure_data = parse_jsonc(pure, source=str(config_path))
    assert "gateway" not in pure_data
    assert pure_data["providers"]["9router"]["preset"] == "9router"
    for role in ("planner", "executor"):
        assert pure_data["models"][role]["provider"] == "9router"
    assert "// migration must keep this comment" in pure


def test_connect_declining_legacy_migration_aborts_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    config_path = tmp_path / "harness.config.json"
    original = json.dumps(
        {
            "gateway": {"base_url": "http://localhost:20128/v1"},
            "models": {
                "planner": {"id": "p", "context_limit": 1000, "output_limit": 100},
                "executor": {"id": "e", "context_limit": 1000, "output_limit": 100},
            },
        },
        indent=2,
    )
    config_path.write_text(original, encoding="utf-8")
    with pytest.raises(onboarding.OnboardingError):
        onboarding.apply_connect_config(
            config_path=config_path,
            workspace=tmp_path,
            source="project",
            provider="openrouter",
            auth_name="declined",
            base_url="https://openrouter.ai/api/v1",
            model_id="openrouter/model-x",
            confirm_migration=lambda prompt: False,
        )
    assert config_path.read_text(encoding="utf-8") == original
    assert not config_path.with_name(config_path.name + ".bak").exists()


# --- A4: provider-agnostic defaults -----------------------------------------


def test_package_defaults_are_provider_agnostic_and_unconfigured() -> None:
    default = load_config(PACKAGE_DEFAULT_CONFIG)
    assert "gateway" not in default
    assert "models" in default
    assert "worker_free" not in default["models"]
    assert default["memory"]["learnings_jit_top_k"] == 5
    assert "providers" in default
    assert "9router" not in default["providers"]
    for role in ("planner", "executor"):
        assert default["models"][role]["id"] == ""
        assert default["models"][role].get("provider", "") == ""
        assert "fallback" not in default["models"][role]
    # No fabricated model ids anywhere in provider defaults.
    text = PACKAGE_DEFAULT_CONFIG.read_text(encoding="utf-8")
    assert "gpt-5.2" not in text
    assert "claude-main" not in text
    assert "claude-sonnet-4-5" not in text


def test_init_template_has_no_fake_models_or_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "harness-home"))
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)
    runner = CliRunner()
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    created = ws / "harness.config.jsonc"
    text = created.read_text(encoding="utf-8")
    assert "gateway" not in text
    assert "worker_free" not in text
    assert "kenari/" not in text
    assert "{env:" in text
    data = parse_jsonc(text, source=str(created))
    assert "9router" not in data["providers"]
    for role in ("planner", "executor"):
        assert data["models"][role]["id"] == ""
        assert data["models"][role]["provider"] == ""


# --- A5: empty key and HTTP 401 terminal errors ------------------------------


def test_empty_provider_key_fails_terminal_with_provider_and_remediation_no_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    cfg = _provider_config()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return _fake_json_response()

    client = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=3,
    )
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                request_id="req-empty-key",
                allow_fallback=True,
            )
        )
    message = str(excinfo.value).lower()
    assert "anthropic" in message
    assert "connect anthropic" in message
    assert calls == []


def test_http_401_terminal_no_retry_fallback_names_provider_and_remediation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-key-1234567890")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-dummy-anthropic-123456")
    cfg = _provider_config(
        executor={
            "provider": "openai",
            "id": "gpt-exec",
            "context_limit": 100000,
            "output_limit": 8000,
            "fallback": {"provider": "anthropic", "id": "claude-fallback"},
        }
    )
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    client = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=3,
    )
    with pytest.raises(RouterHTTPError) as excinfo:
        asyncio.run(
            client.chat(
                [{"role": "user", "content": "hi"}],
                request_id="req-401",
                allow_fallback=True,
            )
        )
    assert excinfo.value.status_code == 401
    message = str(excinfo.value).lower()
    assert "openai" in message
    assert "connect openai" in message
    assert len(calls) == 1
    assert all("api.anthropic.com" not in url for url in calls)


def test_non_legacy_session_error_names_provider_and_remediation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy-key-1234567890")
    config_path = tmp_path / "harness.config.json"
    cfg = _provider_config()
    config_path.write_text(json.dumps(cfg), encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    client = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        workspace=tmp_path,
    )
    session = HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=tmp_path,
        interactive=True,
        client=client,
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-401-response",
    )
    try:
        response = session.process_message("halo")
        assert "9Router error:" not in response
        assert "anthropic" in response.lower() or "openai" in response.lower()
        assert "connect" in response.lower()
        assert session.last_turn_failed is True
    finally:
        session.close()


def test_connect_empty_key_error_names_provider_and_remediation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(_provider_config()), encoding="utf-8")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": "   ")
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    runner = CliRunner()
    result = runner.invoke(
        app, ["connect", "openai", "--config", str(config_path)]
    )
    assert result.exit_code != 0
    out = result.output.lower()
    assert "openai" in out
    assert "connect openai" in out or "/connect openai" in out
    assert not auth_store_path().exists()


# --- A1: TUI connect flow (key -> model modal -> config applied) -----------


def test_tui_connect_flow_model_modal_applies_provider_config(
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
    config = tmp_path / "harness.config.json"
    config.write_text(json.dumps(_provider_config()), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    secret = "tui-model-flow-secret-123456789"
    monkeypatch.setattr(
        onboarding,
        "fetch_provider_models",
        lambda *a, **k: ["claude-sonnet-4-5", "claude-haiku-4-5"],
    )
    app = CockpitApp(
        config_path=config,
        workspace=ws,
        client=_FakeClient(),
        session_id="S-tui-connect-model",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )

    async def run() -> None:
        loop = asyncio.get_running_loop()
        async with app.run_test(size=(130, 30)) as pilot:
            deadline = loop.time() + 8.0
            while app.state.session_id != "S-tui-connect-model":
                if loop.time() >= deadline:
                    raise AssertionError("timed out waiting for cockpit session")
                await pilot.pause(0.05)
            composer = app.query_one("#composer")
            composer.value = "/connect anthropic claude-tui-model"
            await pilot.press("enter")
            deadline = loop.time() + 5.0
            while not isinstance(app.screen, ConnectUrlModal):
                if loop.time() >= deadline:
                    raise AssertionError("ConnectUrlModal did not open")
                await pilot.pause(0.05)
            assert app.screen.query_one("#connect-url-input", Input).value == (
                "https://api.anthropic.com"
            )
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
                    raise AssertionError(
                        f"ConnectModelModal did not open (screen={type(app.screen).__name__})"
                    )
                await pilot.pause(0.05)
            model_input = app.screen.query_one("#connect-model-input", Input)
            model_input.value = "1"
            await pilot.click(app.screen.query_one("#connect-model-save", Button))
            deadline = loop.time() + 20.0
            while loop.time() < deadline:
                data = json.loads(config.read_text(encoding="utf-8"))
                if (
                    data["models"]["executor"]["id"] == "claude-sonnet-4-5"
                    and data["models"]["planner"]["id"] == "claude-sonnet-4-5"
                ):
                    break
                await pilot.pause(0.05)
            else:
                raise AssertionError("config was not applied after model modal")
            data = json.loads(config.read_text(encoding="utf-8"))
            assert data["providers"]["anthropic"]["api_key"] == "{auth:claude-tui-model}"
            for role in ("planner", "executor"):
                assert data["models"][role]["provider"] == "anthropic"
                assert data["models"][role]["id"] == "claude-sonnet-4-5"
            assert load_auth_store()["auth"]["claude-tui-model"]["key"] == secret
            transcript = app.query_one("#transcript-pane", RichLog)
            rendered = "\n".join(strip.text for strip in transcript.lines)
            assert secret not in rendered
            assert secret not in str(app.query_one("#top-bar").render())
            assert all(secret not in entry.text for entry in app.state.transcript)
            composer.value = "/exit"
            await pilot.press("enter")

    asyncio.run(run())


# --- A6: new-project acceptance (OpenRouter & Anthropic) --------------------


@pytest.mark.parametrize(
    ("provider", "model_id", "response_body", "expected_url_part"),
    [
        (
            "openrouter",
            "openai/gpt-4o-mini",
            {
                "id": "r-or",
                "model": "openai/gpt-4o-mini",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok-openrouter"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 2},
            },
            "openrouter.ai",
        ),
        (
            "anthropic",
            "claude-sonnet-4-5",
            {
                "id": "r-an",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "ok-anthropic"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 20, "output_tokens": 2},
            },
            "api.anthropic.com",
        ),
    ],
)
def test_new_project_connect_provider_then_prompt_has_zero_9router_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_id: str,
    response_body: dict[str, Any],
    expected_url_part: str,
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    project = tmp_path / "new-project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.delenv("NINE_ROUTER_API_KEY", raising=False)
    secret = f"{provider}-secret-1234567890"
    monkeypatch.setattr("getpass.getpass", lambda prompt="": secret)
    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    runner = CliRunner()
    connect_result = runner.invoke(
        app, ["connect", provider, "--model", model_id]
    )
    assert connect_result.exit_code == 0, connect_result.output
    assert not (project / "harness.config.json").exists()
    resolved = resolve_config(start=project)
    assert resolved.source == "global"
    # Build a real router client against the active config with a mock transport.
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=response_body)

    client = NineRouterClient(
        resolved.data,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        workspace=project,
    )
    code, output = run_session(
        prompt="halo",
        workspace=project,
        client=client,
        ledger_path=tmp_path / f"ledger-{provider}.db",
        usage_db_path=tmp_path / f"usage-{provider}.db",
        session_id=f"S-accept-{provider}",
    )
    assert code == 0, output
    assert "ok-" in output
    assert requests, "expected at least one provider request"
    urls = [str(req.url) for req in requests]
    assert all(expected_url_part in url for url in urls)
    assert all("20128" not in url and "localhost" not in url for url in urls)
    # The auth key was used and never sent to any 9Router endpoint.
    if provider == "openrouter":
        assert requests[0].headers.get("authorization") == f"Bearer {secret}"
    else:
        assert requests[0].headers.get("x-api-key") == secret


# --- B1: global bound host approvals; workspace file ignored ----------------


def test_global_approval_bound_to_project_provider_scheme_host_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    ws = tmp_path / "repo"
    ws.mkdir()
    path = approve_host(
        ws,
        "proxy.example.test",
        provider="custom",
        base_url="https://proxy.example.test/v1",
    )
    assert path == (home / "trusted_hosts.json").resolve(strict=False)
    assert path.is_file()
    assert not (ws / ".delta_harness" / "trusted_hosts.json").exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    entry = payload["approvals"][0]
    assert entry["project"]
    assert entry["provider"] == "custom"
    assert entry["scheme"] == "https"
    assert entry["host"] == "proxy.example.test"
    assert entry["port"] == 443
    assert entry["origin"] == "https://proxy.example.test:443"
    assert host_is_approved(
        ws,
        "proxy.example.test",
        provider="custom",
        base_url="https://proxy.example.test/v1",
    )
    # Binding is strict across all dimensions.
    assert not host_is_approved(
        ws,
        "proxy.example.test",
        provider="other",
        base_url="https://proxy.example.test/v1",
    )
    assert not host_is_approved(
        ws,
        "proxy.example.test",
        provider="custom",
        base_url="http://proxy.example.test/v1",
    )
    assert not host_is_approved(
        ws,
        "proxy.example.test",
        provider="custom",
        base_url="https://proxy.example.test:8443/v1",
    )
    assert not host_is_approved(
        tmp_path / "other-repo",
        "proxy.example.test",
        provider="custom",
        base_url="https://proxy.example.test/v1",
    )


def test_workspace_fake_trusted_hosts_ignored_and_no_request_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(home))
    monkeypatch.setenv("PROXY_API_KEY", "proxy-secret-key-123456")
    ws = tmp_path / "repo"
    ws.mkdir()
    fake = ws / ".delta_harness" / "trusted_hosts.json"
    fake.parent.mkdir(parents=True)
    fake.write_text(
        json.dumps(
            {
                "version": 2,
                "hosts": ["proxy.example.test"],
                "approvals": [
                    {
                        "project": str(ws.resolve()),
                        "provider": "custom",
                        "scheme": "https",
                        "host": "proxy.example.test",
                        "port": 443,
                        "origin": "https://proxy.example.test:443",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cfg = {
        "providers": {
            "custom": {
                "type": "openai-compatible",
                "base_url": "https://proxy.example.test/v1",
                "api_key": "{env:PROXY_API_KEY}",
            }
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "custom",
                "id": "p",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "custom",
                "id": "e",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
        "runtime": {"global_usage_db": None},
    }
    config_path = ws / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return _fake_json_response()

    # Non-interactive -p path fails early on approval and sends no request.
    client = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        workspace=ws,
    )
    from io import StringIO
    from rich.console import Console

    output_stream = StringIO()
    code, output = run_session(
        prompt="halo",
        config_path=config_path,
        workspace=ws,
        client=client,
        console=Console(
            file=output_stream, force_terminal=False, color_system=None
        ),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-fake-trust",
    )
    assert code == 1
    assert calls == []
    rendered = output_stream.getvalue()
    assert "persetujuan" in rendered.lower() or "approval" in rendered.lower()
    # Even direct router calls in interactive mode must not send HTTP when the
    # user declines; the workspace fake approval file is never trusted.
    client2 = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        workspace=ws,
        interactive=True,
        confirm_fn=lambda prompt: False,
    )
    with pytest.raises(RouterError):
        asyncio.run(
            client2.chat(
                [{"role": "user", "content": "hi"}],
                request_id="req-fake-approval",
            )
        )
    assert calls == []
    assert not (home / "trusted_hosts.json").exists()


# --- B2: non-local http:// with API key rejected ----------------------------


def test_non_local_http_with_api_key_rejected_without_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROXY_API_KEY", "proxy-secret-key-123456")
    cfg = {
        "providers": {
            "custom": {
                "type": "openai-compatible",
                "base_url": "http://proxy.example.test/v1",
                "api_key": "{env:PROXY_API_KEY}",
            }
        },
        "models": {
            "planner": {
                "provider": "custom",
                "id": "p",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "custom",
                "id": "e",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
        "runtime": {"global_usage_db": None},
    }
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return _fake_json_response()

    for allow_insecure in (False, True):
        client = NineRouterClient(
            cfg,
            transport=httpx.MockTransport(handler),
            retry_backoff_sec=0.0,
            max_retries=2,
            workspace=tmp_path,
            interactive=True,
            confirm_fn=lambda prompt: True,
            allow_insecure_host_keys=allow_insecure,
        )
        with pytest.raises(RouterError) as excinfo:
            asyncio.run(
                client.chat(
                    [{"role": "user", "content": "hi"}],
                    request_id=f"req-http-{allow_insecure}",
                    allow_fallback=False,
                )
            )
        message = str(excinfo.value).lower()
        assert "custom" in message
        assert "http" in message
        assert "proxy-secret-key-123456" not in str(excinfo.value)
    assert calls == []


def test_local_http_with_api_key_is_allowed(tmp_path: Path) -> None:
    cfg = {
        "providers": {
            "custom": {
                "type": "openai-compatible",
                "base_url": "http://localhost:9999/v1",
                "api_key": "literal-local-key-1234567890",
            }
        },
        "models": {
            "planner": {
                "provider": "custom",
                "id": "p",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "custom",
                "id": "e",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
    }
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return _fake_json_response()

    client = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        workspace=tmp_path,
    )
    result = asyncio.run(
        client.chat([{"role": "user", "content": "hi"}], request_id="req-local-http")
    )
    assert result.content == "ok"
    assert calls == ["http://localhost:9999/v1/chat/completions"]


# --- B3: tiny cost formatting -----------------------------------------------


def test_tiny_usd_and_idr_cost_formatting_not_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness import usage as usage_mod
    from delta_harness.guard import BudgetGuard
    from delta_harness.tui import render as tui_render
    from delta_harness.tui.state import CockpitState

    tiny_usd = 0.0000004
    formatted_usd = usage_mod._format_cost(tiny_usd)
    assert "0.0000004" in formatted_usd
    assert formatted_usd not in {"0.00", "0,00", "0.000000"}

    cfg = load_config(CONFIG_PATH)
    guard = BudgetGuard(cfg, usage_db_path=None)
    meter = type(
        "Meter",
        (),
        {
            "config": cfg,
            "guard": guard,
            "active_model_id": "m",
            "context_limit": 1000,
            "output_limit": 100,
            "session_cost_idr": 0.004,
            "cost_unknown": False,
            "last_usage_status": "exact",
            "_last_usage": None,
        },
    )()
    from delta_harness.cli import MeterState

    meter_obj = MeterState(
        config=cfg,
        guard=guard,
        active_model_id="m",
        context_limit=1000,
        output_limit=100,
        session_cost_idr=0.004,
    )
    cli_text = "\n".join(meter_obj.lines())
    cost_line = next(line for line in cli_text.splitlines() if "Biaya sesi" in line)
    assert not cost_line.endswith("Rp 0.00")
    assert "0.004" in cli_text

    state = CockpitState()
    state.session_cost_idr = 0.004
    state.cost_unknown = False
    cost_text, _style = tui_render._status_cost(state)
    assert "0,00" not in cost_text or "0,004" in cost_text
    assert "0,004" in cost_text
    # Normal values keep their existing display.
    state.session_cost_idr = 93.87
    assert "est Rp 93,87" in tui_render._status_cost(state)[0]
