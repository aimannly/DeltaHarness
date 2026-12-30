"""BYOK Isolation tests: user-owned keys never leak or cross providers/sessions."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from delta_harness.auth import (
    register_config_secrets,
    save_auth_credential,
)
from delta_harness.cli import HarnessSession, app
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.ledger import db
from delta_harness.router import NineRouterClient, RouterError
from delta_harness.tools.path_guard import PathGuard

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def _two_provider_config(tmp_path: Path) -> tuple[dict[str, Any], str, str]:
    """Providers where alpha key is env-backed and beta key is a literal."""
    alpha_key = "sk-alpha-env-" + "A" * 24
    beta_key = "sk-beta-literal-" + "B" * 24
    cfg: dict[str, Any] = {
        "providers": {
            "alpha": {
                "type": "openai-compatible",
                "base_url": "https://alpha.example.test/v1",
                "api_key": "{env:ALPHA_API_KEY}",
            },
            "beta": {
                "type": "openai-compatible",
                "base_url": "https://beta.example.test/v1",
                "api_key": beta_key,
            },
            "gamma": {
                "type": "anthropic",
                "base_url": "https://gamma.example.test",
                "api_key": "{auth:gamma}",
            },
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "alpha",
                "id": "planner-model",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "beta",
                "id": "executor-model",
                "context_limit": 10000,
                "output_limit": 1000,
                "fallback": {"provider": "alpha", "id": "alpha-fallback"},
            },
        },
        "runtime": {"global_usage_db": str(tmp_path / "usage.db")},
    }
    return cfg, alpha_key, beta_key


def test_register_config_secrets_covers_env_literal_and_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ALPHA_API_KEY", "sk-alpha-env-" + "A" * 24)
    cfg, alpha_key, beta_key = _two_provider_config(tmp_path)
    gamma_key = "sk-gamma-auth-" + "G" * 24
    save_auth_credential("gamma", gamma_key, "https://gamma.example.test")
    vault = LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False)
    registered = register_config_secrets(cfg, vault)
    assert set(registered) >= {"alpha", "beta", "gamma"}
    scrubbed = vault.scrub(f"a={alpha_key} b={beta_key} c={gamma_key}").text
    assert alpha_key not in scrubbed
    assert beta_key not in scrubbed
    assert gamma_key not in scrubbed
    assert scrubbed.count("[SEC_") == 3


def test_provider_keys_isolated_across_fallback_and_never_leak_in_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    alpha_key = "sk-alpha-env-" + "A" * 24
    beta_key = "sk-beta-literal-" + "B" * 24
    monkeypatch.setenv("ALPHA_API_KEY", alpha_key)
    cfg, _, _ = _two_provider_config(tmp_path)
    cfg["providers"]["beta"]["base_url"] = "https://beta.example.test/v1"
    cfg["providers"]["alpha"]["base_url"] = "https://alpha.example.test/v1"
    # Use official-style keys but mark hosts approved for the test.
    seen_headers: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        host = request.url.host
        headers = {k.lower(): v for k, v in request.headers.items()}
        seen_headers.append((host, headers))
        if host == "beta.example.test":
            # Fail with a body that echoes BOTH keys to test scrubbing.
            return httpx.Response(
                503,
                json={"error": f"beta failed; leaked {beta_key} and maybe {alpha_key}"},
            )
        if host == "alpha.example.test":
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": "alpha-fallback",
                    "choices": [
                        {"message": {"role": "assistant", "content": "fallback ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )
        raise AssertionError(f"unexpected host {host}")

    client = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage.db",
        vault=LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        interactive=True,
        confirm_fn=lambda _prompt: True,
        workspace=tmp_path / "ws",
    )
    (tmp_path / "ws").mkdir(exist_ok=True)
    result = asyncio.run(
        client.chat(
            messages=[{"role": "user", "content": f"hello {beta_key}"}],
            role="executor",
            stream=False,
            session_id="S-byok-1",
        )
    )
    assert result.content == "fallback ok"
    assert len(seen_headers) == 2
    beta_host, beta_headers = seen_headers[0]
    alpha_host, alpha_headers = seen_headers[1]
    assert beta_host == "beta.example.test"
    assert alpha_host == "alpha.example.test"
    # beta request sends only beta key; alpha request sends only alpha key.
    assert beta_headers.get("authorization") == f"Bearer {beta_key}"
    assert alpha_key not in json.dumps(beta_headers)
    assert alpha_headers.get("authorization") == f"Bearer {alpha_key}"
    assert beta_key not in json.dumps(alpha_headers)
    # Telemetry DB never stores either raw key (even after failure body echo).
    conn = sqlite3.connect(tmp_path / "usage.db")
    try:
        rows = conn.execute("SELECT * FROM llm_usage_events").fetchall()
    finally:
        conn.close()
    dumped = repr(rows)
    assert beta_key not in dumped
    assert alpha_key not in dumped

    # Error path: both providers down -> RouterError message scrubbed.
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            text=f"downstream saw {alpha_key} / {beta_key}",
        )

    client2 = NineRouterClient(
        cfg,
        usage_db_path=tmp_path / "usage2.db",
        vault=LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False),
        transport=httpx.MockTransport(failing_handler),
        retry_backoff_sec=0.0,
        max_retries=0,
        interactive=True,
        confirm_fn=lambda _prompt: True,
        workspace=tmp_path / "ws",
    )
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(
            client2.chat(
                messages=[{"role": "user", "content": "fail"}],
                role="executor",
                stream=False,
                session_id="S-byok-2",
            )
        )
    message = str(excinfo.value)
    assert alpha_key not in message
    assert beta_key not in message
    assert "[REDACTED]" in message or "[SEC_" in message


def test_session_ledger_export_transcript_and_shell_env_scrub_all_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    alpha_key = "sk-alpha-env-" + "A" * 24
    monkeypatch.setenv("ALPHA_API_KEY", alpha_key)
    cfg, _, beta_key = _two_provider_config(tmp_path)
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()

    from delta_harness.router import UsageMetrics
    from types import SimpleNamespace

    class _LeakyClient:
        async def chat(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                content=f"reply echoes {beta_key} and {alpha_key}",
                tool_calls=None,
                usage=UsageMetrics(
                    input_tokens=10,
                    cached_tokens=0,
                    output_tokens=5,
                    usage_status="exact",
                    t_miss=10,
                ),
            )

        async def aclose(self) -> None:
            return None

    session = HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=ws,
        interactive=True,
        confirm_fn=lambda _p: True,
        client=_LeakyClient(),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id="S-byok-scrub",
    )
    try:
        session.process_message(f"prompt with {beta_key}")
        session.conn.commit()
        rows = db.export_audit(session.conn, session_id="S-byok-scrub")
        dumped = json.dumps(rows, default=str)
        assert beta_key not in dumped
        assert alpha_key not in dumped
        # Explicit redaction helper keeps content hashes intact.
        assert session.vault.redact_registered(f"raw {beta_key}").find(beta_key) == -1
    finally:
        session.close()

    # Export command output to stdout never leaks a configured literal key.
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "export",
            "--config",
            str(config_path),
            "--ledger",
            str(tmp_path / "ledger.db"),
            "--session",
            "S-byok-scrub",
        ],
    )
    assert result.exit_code == 0, result.output
    assert beta_key not in result.output
    assert alpha_key not in result.output

    # Status/info never prints raw literal keys.
    for command in ("status", "info"):
        res = runner.invoke(app, [command, "--config", str(config_path)])
        assert res.exit_code == 0, res.output
        assert beta_key not in res.output
        assert alpha_key not in res.output

    # Shell subprocess env drops provider key env names and registered values.
    import importlib
    import subprocess
    from types import SimpleNamespace

    shell_mod = importlib.import_module("delta_harness.tools.shell")

    captured: dict[str, Any] = {}

    def fake_run(*args: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return subprocess.CompletedProcess(args[0], 0, stdout="ok", stderr="")

    monkeypatch.setattr(shell_mod.subprocess, "run", fake_run)
    monkeypatch.setenv("BETA_EXTRA_KEY", beta_key)
    cfg_shell, _, _ = _two_provider_config(tmp_path)
    cfg_shell["providers"]["alpha"]["api_key"] = "{env:ALPHA_API_KEY}"
    cfg_shell["providers"]["beta"]["api_key"] = beta_key
    vault = LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False)
    register_config_secrets(cfg_shell, vault)
    result = shell_mod.shell(
        "echo hi",
        workspace=ws,
        config=cfg_shell,
        vault=vault,
        confirm_fn=lambda _p: True,
    )
    assert result
    child_env = captured.get("env") or {}
    assert "ALPHA_API_KEY" not in child_env
    assert all(beta_key not in str(value) for value in child_env.values())
    assert all(alpha_key not in str(value) for value in child_env.values())


def test_tui_events_scrub_all_configured_provider_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from delta_harness.tui import adapter as tui_adapter

    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    alpha_key = "sk-alpha-env-" + "A" * 24
    monkeypatch.setenv("ALPHA_API_KEY", alpha_key)
    cfg, _, beta_key = _two_provider_config(tmp_path)
    vault = LocalTokenVault(include_repo_git_shas=False, include_lockfile_hashes=False)
    register_config_secrets(cfg, vault)
    text = f"leak {alpha_key} and {beta_key}"
    event = tui_adapter.make_user_message_event(vault, text, lane="executor")
    assert alpha_key not in event.text.text
    assert beta_key not in event.text.text
    result_event = tui_adapter.make_tool_result_event(
        vault,
        call_id="call-1",
        tool_name="shell",
        result_text=text,
        ok=True,
        lane="executor",
    )
    assert alpha_key not in result_event.text.text
    assert beta_key not in result_event.text.text
    stream_event = tui_adapter.make_stream_delta_event(vault, text, "executor")
    assert alpha_key not in stream_event.text.text
    assert beta_key not in stream_event.text.text


def test_usage_report_and_csv_scrub_provider_names_and_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    alpha_key = "sk-alpha-env-" + "A" * 24
    beta_key = "sk-beta-literal-" + "B" * 24
    monkeypatch.setenv("ALPHA_API_KEY", alpha_key)
    cfg, _, _ = _two_provider_config(tmp_path)
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    usage_db = tmp_path / "usage.db"
    db.init_global_usage_db(usage_db)
    conn = db.connect(usage_db)
    try:
        db.insert_usage_event(
            conn,
            request_id="req-leak",
            project_hash="proj",
            session_id="S-usage",
            execution_mode="coding",
            agent_tier="executor",
            provider=f"beta-{beta_key}",
            model_id=f"model-{alpha_key}",
            input_tokens=100,
            cached_tokens=0,
            output_tokens=20,
            usage_status="exact",
            recorded_date="2026-01-02",
        )
        conn.commit()
    finally:
        conn.close()

    runner = CliRunner()
    out = runner.invoke(
        app,
        [
            "usage",
            "--config",
            str(config_path),
            "--usage-db",
            str(usage_db),
            "--days",
            "30",
            "--today",
            "2026-01-02",
        ],
    )
    assert out.exit_code == 0, out.output
    assert beta_key not in out.output
    assert alpha_key not in out.output

    csv_out = runner.invoke(
        app,
        [
            "usage",
            "--config",
            str(config_path),
            "--usage-db",
            str(usage_db),
            "--days",
            "30",
            "--today",
            "2026-01-02",
            "--csv",
        ],
    )
    assert csv_out.exit_code == 0, csv_out.output
    assert beta_key not in csv_out.output
    assert alpha_key not in csv_out.output
    assert "[SEC_" in csv_out.output
