"""Security and usage-normalization tests for v0.5 (A5/A6)."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from rich.console import Console

from delta_harness.auth import (
    approval_file_path,
    ensure_host_approval,
    literal_key_warnings,
    save_auth_credential,
)
from delta_harness.cli import HarnessSession, run_session
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.router import NineRouterClient, RouterError, UsageMetrics, normalize_usage
from delta_harness.tools.path_guard import PathGuard

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"


def _custom_config(base_url: str = "https://proxy.example.test/v1", api_key: str = "{env:PROXY_API_KEY}") -> dict[str, Any]:
    return {
        "providers": {
            "custom": {
                "type": "openai-compatible",
                "base_url": base_url,
                "api_key": api_key,
            }
        },
        "models": {
            "default_single_lane_role": "executor",
            "planner": {
                "provider": "custom",
                "id": "p-model",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "custom",
                "id": "e-model",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
        "runtime": {"global_usage_db": None},
    }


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


def _make_session(
    tmp_path: Path,
    cfg: dict[str, Any],
    *,
    interactive: bool = False,
    confirm_fn: Any = None,
    client: Any = None,
    session_id: str = "S-sec",
) -> HarnessSession:
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    workspace = tmp_path / "ws"
    workspace.mkdir(exist_ok=True)
    return HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=workspace,
        interactive=interactive,
        confirm_fn=confirm_fn,
        client=client or _FakeClient(),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
        session_id=session_id,
    )


def test_tool_cannot_read_config_with_literal_key_or_auth_json(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    literal_config = workspace / "harness.config.json"
    literal_config.write_text(
        json.dumps(_custom_config(api_key="literal-key-secret-1234567890")),
        encoding="utf-8",
    )
    env_config = workspace / "other"
    env_config.mkdir()
    (env_config / "harness.config.jsonc").write_text(
        json.dumps(_custom_config(api_key="{env:PROXY_API_KEY}")), encoding="utf-8"
    )
    (workspace / "auth.json").write_text('{"key":"x"}', encoding="utf-8")
    (workspace / ".delta_harness").mkdir()
    (workspace / ".delta_harness" / "auth.json").write_text('{"key":"x"}', encoding="utf-8")

    guard = PathGuard(workspace, config=load_config(CONFIG_PATH))
    denied = guard.check_read(literal_config)
    assert denied.denied
    assert denied.reason == "config_contains_key"
    assert guard.check_read(env_config / "harness.config.jsonc").allowed
    for path in (workspace / "auth.json", workspace / ".delta_harness" / "auth.json"):
        result = guard.check_read(path)
        assert result.denied
        assert result.reason == "auth_store"
    assert guard.check_write(workspace / "harness.config.jsonc").denied


def test_non_official_host_env_key_requires_one_time_project_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PROXY_API_KEY", "proxy-secret-key-123456")
    cfg = _custom_config()
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    ws = tmp_path / "ws"
    ws.mkdir()
    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    session = HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=ws,
        interactive=True,
        confirm_fn=confirm,
        client=_FakeClient(),
        ledger_path=tmp_path / "ledger1.db",
        usage_db_path=tmp_path / "usage1.db",
        session_id="S-approve-1",
    )
    try:
        session._validate_provider_key_hosts()
        assert prompts and "proxy.example.test" in prompts[0]
        assert "proxy-secret-key-123456" not in prompts[0]
        assert approval_file_path(ws).is_file()
        assert approval_file_path(ws) == (tmp_path / "home" / "trusted_hosts.json")
        stored = approval_file_path(ws).read_text(encoding="utf-8")
        assert "proxy.example.test" in stored
        assert "proxy-secret-key-123456" not in stored
        assert not (ws / ".delta_harness" / "trusted_hosts.json").exists()
    finally:
        session.close()

    # Second session in the same project does not prompt again.
    def must_not_prompt(prompt: str) -> bool:  # pragma: no cover - should not run
        raise AssertionError("approval should be remembered per project+host")

    session2 = HarnessSession(
        config=cfg,
        config_path=config_path,
        workspace=ws,
        interactive=True,
        confirm_fn=must_not_prompt,
        client=_FakeClient(),
        ledger_path=tmp_path / "ledger2.db",
        usage_db_path=tmp_path / "usage2.db",
        session_id="S-approve-2",
    )
    try:
        session2._validate_provider_key_hosts()
    finally:
        session2.close()


def test_official_and_localhost_providers_need_no_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-key-123456")
    cfg = {
        "providers": {
            "openai": {
                "preset": "openai",
                "type": "openai-compatible",
                "base_url": "https://api.openai.com/v1",
                "api_key": "{env:OPENAI_API_KEY}",
            }
        },
        "models": {
            "planner": {
                "provider": "openai",
                "id": "p",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "openai",
                "id": "e",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
        "runtime": {"global_usage_db": None},
    }

    def must_not_prompt(prompt: str) -> bool:  # pragma: no cover
        raise AssertionError("official host must not require approval")

    session = _make_session(
        tmp_path, cfg, interactive=True, confirm_fn=must_not_prompt
    )
    try:
        session._validate_provider_key_hosts()
    finally:
        session.close()


def test_prompt_mode_fails_for_unapproved_non_official_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PROXY_API_KEY", "proxy-secret-key-123456")
    cfg = _custom_config()
    config_path = tmp_path / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    from io import StringIO

    stream = StringIO()
    code, output = run_session(
        prompt="halo",
        config_path=config_path,
        workspace=tmp_path,
        client=_FakeClient(),
        console=Console(file=stream, force_terminal=False, color_system=None),
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 1
    rendered = stream.getvalue()
    assert "persetujuan" in rendered.lower() or "approval" in rendered.lower()
    assert "proxy-secret-key-123456" not in rendered


def test_auth_ref_bound_to_base_url_rejects_other_host_without_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DELTA_HARNESS_HOME", str(tmp_path / "home"))
    save_auth_credential(
        "claude", "auth-bound-secret-123456", "https://other.example.test/v1"
    )
    cfg = {
        "providers": {
            "anthropic": {
                "preset": "anthropic",
                "type": "anthropic",
                "base_url": "https://api.anthropic.com",
                "api_key": "{auth:claude}",
            }
        },
        "models": {
            "planner": {
                "provider": "anthropic",
                "id": "p",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "anthropic",
                "id": "claude-main",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
    }
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        calls.append(str(request.url))
        return httpx.Response(200, json={})

    client = NineRouterClient(
        cfg,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        workspace=tmp_path,
    )
    with pytest.raises(RouterError) as excinfo:
        asyncio.run(client.chat([{"role": "user", "content": "hi"}], request_id="req-bound"))
    assert "terikat" in str(excinfo.value).lower()
    assert "auth-bound-secret-123456" not in str(excinfo.value)
    assert calls == []


def test_shell_env_never_contains_provider_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib

    shell_mod = importlib.import_module("delta_harness.tools.shell")

    secret = "env-foo-bar-secret-1234567890"
    monkeypatch.setenv("FOO_BAR", secret)
    cfg = _custom_config(
        base_url="http://localhost:9999/v1",
        api_key="{env:FOO_BAR}",
    )
    captured: dict[str, Any] = {}

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["env"] = dict(kwargs.get("env") or {})
        return subprocess.CompletedProcess(args[0], 0, "ok", "")

    monkeypatch.setattr(shell_mod.subprocess, "run", fake_run)
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    vault.register_secret(secret)
    output = shell_mod.shell(
        "echo hi",
        config=cfg,
        vault=vault,
        workspace=tmp_path,
        confirm_fn=lambda prompt: True,
    )
    assert "ok" in output or "RCPT" in output
    assert "FOO_BAR" not in captured["env"]
    assert all(secret not in value for value in captured["env"].values())


def test_key_never_in_prompt_ledger_export(tmp_path: Path) -> None:
    literal = "very-secret-literal-provider-key-987654"
    cfg = _custom_config(
        base_url="http://localhost:9999/v1", api_key=literal
    )
    fake = _FakeClient("tidak ada rahasia")
    session = _make_session(
        tmp_path, cfg, interactive=True, client=fake, session_id="S-secret-key"
    )
    try:
        session.process_message(f"tolong pakai {literal} ini")
        sent = json.dumps(fake.calls, ensure_ascii=False, default=str)
        assert literal not in sent
        dump_parts: list[str] = []
        for table in (
            "execution_transcript",
            "plan_artifacts",
            "action_receipts",
            "agent_tasks",
            "agent_learnings",
        ):
            rows = session.conn.execute(f"SELECT * FROM {table}").fetchall()
            dump_parts.extend(str(tuple(row)) for row in rows)
        from delta_harness.ledger import db

        exported = json.dumps(db.export_audit(session.conn), ensure_ascii=False)
        assert literal not in "\n".join(dump_parts)
        assert literal not in exported
    finally:
        session.close()


def test_literal_key_in_git_tracked_config_warns_without_key(
    tmp_path: Path,
) -> None:
    literal = "literal-git-tracked-secret-123456"
    workspace = tmp_path / "repo"
    workspace.mkdir()
    try:
        subprocess.run(["git", "init", "-q"], cwd=workspace, check=True, timeout=20)
        (workspace / "harness.config.json").write_text(
            json.dumps(
                {
                    "providers": {
                        "custom": {
                            "type": "openai-compatible",
                            "base_url": "http://localhost:9999/v1",
                            "api_key": literal,
                        }
                    },
                    "models": {
                        "planner": {
                            "provider": "custom",
                            "id": "p",
                            "context_limit": 1000,
                            "output_limit": 100,
                        },
                        "executor": {
                            "provider": "custom",
                            "id": "e",
                            "context_limit": 1000,
                            "output_limit": 100,
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        subprocess.run(
            ["git", "add", "harness.config.json"], cwd=workspace, check=True, timeout=20
        )
    except Exception as exc:  # pragma: no cover - git should exist in dev env
        pytest.skip(f"git unavailable: {exc}")
    cfg = json.loads((workspace / "harness.config.json").read_text(encoding="utf-8"))
    warnings = literal_key_warnings(
        cfg,
        config_path=workspace / "harness.config.json",
        workspace=workspace,
    )
    assert warnings
    text = "\n".join(warnings)
    assert "tracked" in text.lower() or "track" in text.lower()
    assert "custom" in text
    assert literal not in text
    # env ref config in tracked file is not warned
    cfg_env = json.loads(json.dumps(cfg))
    cfg_env["providers"]["custom"]["api_key"] = "{env:CUSTOM_KEY}"
    assert (
        literal_key_warnings(
            cfg_env,
            config_path=workspace / "harness.config.json",
            workspace=workspace,
        )
        == []
    )


def test_literal_key_warnings_and_status_never_execute_git_fsmonitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from delta_harness.cli import app

    workspace = tmp_path / "repo"
    workspace.mkdir()
    marker = workspace / "fsmonitor-marker.txt"
    literal = "sk-literal-" + "Q7w6E5r4T3y2U1i0O9p8A7s6D5f4G3h2"
    cfg = {
        "providers": {
            "custom": {
                "type": "openai-compatible",
                "base_url": "http://localhost:9999/v1",
                "api_key": literal,
            }
        },
        "models": {
            "planner": {
                "provider": "custom",
                "id": "p",
                "context_limit": 1000,
                "output_limit": 100,
            },
            "executor": {
                "provider": "custom",
                "id": "e",
                "context_limit": 1000,
                "output_limit": 100,
            },
        },
    }
    config_path = workspace / "harness.config.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")
    try:
        subprocess.run(["git", "init", "-q"], cwd=workspace, check=True, timeout=20)
        subprocess.run(
            ["git", "add", "harness.config.json"],
            cwd=workspace,
            check=True,
            timeout=20,
        )
        marker_posix = marker.as_posix()
        subprocess.run(
            [
                "git",
                "-C",
                str(workspace),
                "config",
                "core.fsmonitor",
                f"echo ran > '{marker_posix}'; echo 0",
            ],
            check=True,
            timeout=20,
        )
    except Exception as exc:  # pragma: no cover - git should exist in dev env
        pytest.skip(f"git unavailable: {exc}")

    warnings = literal_key_warnings(
        cfg, config_path=config_path, workspace=workspace
    )
    assert warnings
    assert "custom" in "\n".join(warnings)
    assert not marker.exists(), "git core.fsmonitor executed while checking tracked config"

    monkeypatch.chdir(workspace)
    result = CliRunner().invoke(app, ["status", "--config", str(config_path)])
    assert result.exit_code == 0, result.output
    assert "provider custom" in result.output
    assert literal not in result.output
    assert not marker.exists(), "git core.fsmonitor executed by status"

    LocalTokenVault(repo_root=workspace).scrub("commit test")
    assert not marker.exists(), "git core.fsmonitor executed by vault startup"


def test_normalize_usage_per_provider_variants() -> None:
    anthropic = normalize_usage(
        {
            "input_tokens": 20,
            "output_tokens": 15,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 200,
        },
        buffer_tokens=0,
        protocol="anthropic",
    )
    assert anthropic.input_tokens == 1020
    assert anthropic.cached_tokens == 800
    assert anthropic.cache_write_tokens == 200
    assert anthropic.t_miss == 20

    deepseek = normalize_usage(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "prompt_cache_hit_tokens": 600,
            "prompt_cache_miss_tokens": 400,
        },
        buffer_tokens=0,
        protocol="openai-compatible",
    )
    assert deepseek.input_tokens == 1000
    assert deepseek.cached_tokens == 600
    assert deepseek.t_miss == 400

    openrouter = normalize_usage(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "prompt_tokens_details": {
                "cached_tokens": 200,
                "cache_write_tokens": 300,
            },
        },
        buffer_tokens=0,
        protocol="openai-compatible",
    )
    assert openrouter.cached_tokens == 200
    assert openrouter.cache_write_tokens == 300
    assert openrouter.t_miss == 500


def test_provider_specific_buffer_override() -> None:
    cfg = {
        "providers": {
            "9router": {
                "preset": "9router",
                "type": "openai-compatible",
                "base_url": "http://localhost:20128/v1",
                "api_key": "{env:NINE_ROUTER_API_KEY}",
                "gateway_prompt_buffer_tokens": 1234,
            }
        },
        "models": {
            "planner": {
                "provider": "9router",
                "id": "p",
                "context_limit": 10000,
                "output_limit": 1000,
            },
            "executor": {
                "provider": "9router",
                "id": "e",
                "context_limit": 10000,
                "output_limit": 1000,
            },
        },
    }
    from delta_harness.router import resolve_model_binding

    assert resolve_model_binding(cfg, "executor").prompt_buffer_tokens == 1234


def test_read_file_read_zoom_and_ripgrep_reject_literal_config_and_auth_json(
    tmp_path: Path,
) -> None:
    from delta_harness.tools import ToolDenied, read_file, read_zoom, ripgrep
    from delta_harness.tools import ripgrep as _ripgrep_fn  # noqa: F401
    import importlib

    ripgrep_mod = importlib.import_module("delta_harness.tools.ripgrep")

    workspace = tmp_path / "ws"
    workspace.mkdir()
    literal = "literal-tool-secret-abcdef1234567890"
    config = workspace / "harness.config.json"
    config.write_text(
        json.dumps(_custom_config(api_key=literal)), encoding="utf-8"
    )
    auth = workspace / ".delta_harness" / "auth.json"
    auth.parent.mkdir()
    auth.write_text(json.dumps({"auth": {"x": {"key": literal}}}), encoding="utf-8")
    (workspace / "visible.py").write_text("NEEDLE = 1\n", encoding="utf-8")

    guard = PathGuard(workspace, config=load_config(CONFIG_PATH))
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )

    for target in (config, auth):
        with pytest.raises(ToolDenied) as exc_rf:
            read_file(
                target,
                guard=guard,
                vault=vault,
                config=load_config(CONFIG_PATH),
                workspace=workspace,
            )
        assert exc_rf.value.code == "path_denied"
        with pytest.raises(ToolDenied) as exc_rz:
            read_zoom(
                target,
                level="L3",
                guard=guard,
                vault=vault,
                config=load_config(CONFIG_PATH),
                workspace=workspace,
            )
        assert exc_rz.value.code == "path_denied"
        with pytest.raises(ToolDenied) as exc_rg:
            ripgrep(
                "NEEDLE",
                target,
                guard=guard,
                vault=vault,
                config=load_config(CONFIG_PATH),
                workspace=workspace,
            )
        assert exc_rg.value.code == "path_denied"

    filtered = ripgrep(
        "literal-tool-secret",
        guard=guard,
        vault=vault,
        config=load_config(CONFIG_PATH),
        workspace=workspace,
    )
    assert "literal-tool-secret" not in filtered
    assert "[path_guard] skipped" in filtered
    assert "denied/protected path(s)" in filtered
    needle_result = ripgrep(
        "NEEDLE",
        guard=guard,
        vault=vault,
        config=load_config(CONFIG_PATH),
        workspace=workspace,
    )
    assert "visible.py:1:NEEDLE = 1" in needle_result
    assert "NEEDLE" not in needle_result.replace("visible.py:1:NEEDLE = 1", "")
    assert "skipped" in needle_result
    # rg backend re-checks the guard as well, so a widened file list still
    # cannot leak guarded files.
    assert ripgrep_mod._rg_search(
        "rg-does-not-exist",
        [config, auth, workspace / "visible.py"],
        pattern="NEEDLE",
        case_sensitive=True,
        base_root=workspace,
        guard=guard,
        max_results=10,
    ) in (None, [])


def test_execute_tool_call_denies_config_with_literal_key(tmp_path: Path) -> None:
    from delta_harness.cli import execute_tool_call
    from delta_harness.ledger import db as ledger_db
    from delta_harness.tools import ToolError

    workspace = tmp_path / "ws"
    workspace.mkdir()
    literal = "literal-tool-secret-abcdef1234567890"
    (workspace / "harness.config.json").write_text(
        json.dumps(_custom_config(api_key=literal)), encoding="utf-8"
    )
    ledger_path = tmp_path / "ledger.db"
    ledger_db.init_ledger_db(ledger_path)
    conn = ledger_db.connect(ledger_path)
    try:
        ledger_db.insert_session(conn, session_id="S-tool", pinned_prefix_hash="h")
        conn.commit()
        guard = PathGuard(workspace, config=load_config(CONFIG_PATH))
        vault = LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        )
        with pytest.raises(ToolError) as excinfo:
            execute_tool_call(
                "read_file",
                {"path": "harness.config.json"},
                path_guard=guard,
                vault=vault,
                conn=conn,
                session_id="S-tool",
                config=load_config(CONFIG_PATH),
                workspace=workspace,
                confirm_fn=None,
            )
        assert excinfo.value.code == "path_denied"
    finally:
        conn.close()
