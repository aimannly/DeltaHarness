"""Tests for the DeltaHarness CLI/TUI, session loop, meter and guards (FR-15)."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import sqlite3
import subprocess
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from rich.console import Console
from typer.testing import CliRunner

from delta_harness.cli import (
    HarnessSession,
    MeterState,
    app,
    execute_tool_call,
    non_interactive_confirm,
    run_session,
    tool_error_json,
)
from delta_harness.compiler.vault import LocalTokenVault
from delta_harness.config import load_config
from delta_harness.ledger import db
from delta_harness.router import API_KEY_ENV, NineRouterClient, RouterError, UsageMetrics
from delta_harness.tools import LOCKED_TOOL_NAMES, ToolError

CONFIG_PATH = Path(__file__).resolve().parent / "fixtures" / "harness.config.json"
GHP = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"

EXACT_USAGE = UsageMetrics(
    input_tokens=1000,
    cached_tokens=400,
    cache_write_tokens=0,
    output_tokens=100,
    usage_status="exact",
    t_miss=600,
)
UNKNOWN_USAGE = UsageMetrics(usage_status="unknown")


class FakeClient:
    """Minimal async client that replays a fixed sequence of responses."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.close_calls = 0

    async def chat(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("unexpected extra chat call")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    async def aclose(self) -> None:
        self.close_calls += 1


def make_result(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    usage: UsageMetrics = EXACT_USAGE,
) -> SimpleNamespace:
    return SimpleNamespace(
        content=content, tool_calls=tool_calls, usage=usage
    )


def make_tool_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, str):
        arguments_text = arguments
    else:
        arguments_text = json.dumps(arguments, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments_text},
    }


def _shell_echo(text: str) -> str:
    """Return a portable command that prints *text* to stdout."""
    if os.name == "nt":
        escaped = text.replace("'", "''")
        return f"Write-Output '{escaped}'"
    escaped = text.replace("'", "'\"'\"'")
    return f"printf '%s\\n' '{escaped}'"


def _shell_touch(name: str) -> str:
    if os.name == "nt":
        return f"New-Item -ItemType File -Path {name} -Force | Out-Null"
    return f"touch {name}"


def make_console() -> tuple[Console, StringIO]:
    stream = StringIO()
    console = Console(
        file=stream, width=220, force_terminal=False, color_system=None
    )
    return console, stream


def make_session(
    tmp_path: Path,
    client: Any,
    *,
    workspace: Path | None = None,
    config: dict[str, Any] | None = None,
    console: Console | None = None,
    **kwargs: Any,
) -> tuple[HarnessSession, Path, StringIO]:
    ws = workspace if workspace is not None else (tmp_path / "ws")
    ws.mkdir(parents=True, exist_ok=True)
    if console is None:
        console, stream = make_console()
    else:
        stream = console.file  # type: ignore[assignment]
    assert isinstance(stream, StringIO)
    session = HarnessSession(
        config=config if config is not None else load_config(CONFIG_PATH),
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        interactive=kwargs.pop("interactive", True),
        confirm_fn=kwargs.pop("confirm_fn", None),
        session_id=kwargs.pop("session_id", "S-test"),
        ledger_path=kwargs.pop("ledger_path", tmp_path / "ledger.db"),
        usage_db_path=kwargs.pop("usage_db_path", tmp_path / "global_usage.db"),
        project_hash=kwargs.pop("project_hash", "test-project"),
        **kwargs,
    )
    return session, ws, stream


def transcript_rows(ledger_path: Path, session_id: str) -> list[Any]:
    conn = db.connect(ledger_path)
    try:
        return conn.execute(
            "SELECT * FROM execution_transcript WHERE session_id = ? "
            "ORDER BY turn_id",
            (session_id,),
        ).fetchall()
    finally:
        conn.close()


def task_row(ledger_path: Path, task_id: str) -> Any:
    conn = db.connect(ledger_path)
    try:
        return conn.execute(
            "SELECT status, budget_used FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
    finally:
        conn.close()


def usage_rows(usage_db_path: Path) -> list[Any]:
    conn = db.connect(usage_db_path)
    try:
        return conn.execute(
            "SELECT * FROM llm_usage_events ORDER BY request_id"
        ).fetchall()
    finally:
        conn.close()


# --- CLI commands: help / status / info / wiring -----------------------------


def test_help_lists_options_and_commands() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    output = result.output
    for token in (
        "--model",
        "--config",
        "--prompt",
        "--non-interactive",
        "status",
        "info",
    ):
        assert token in output


def test_status_shows_config_models_and_key_presence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    runner = CliRunner()
    result = runner.invoke(app, ["status", "--config", str(CONFIG_PATH)])
    assert result.exit_code == 0
    output = result.output
    assert "DeltaHarness v0.4.0" in output
    assert "Config:" in output
    assert "Workspace:" in output
    assert "Model aktif (executor): kenari/test-executor" in output
    assert "Gateway:" in output
    assert "Ledger DB:" in output
    assert "Global usage DB:" in output
    assert f"{API_KEY_ENV}: unset" in output


def test_status_never_prints_api_key_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6"
    monkeypatch.setenv(API_KEY_ENV, secret)
    runner = CliRunner()
    result = runner.invoke(app, ["info", "--config", str(CONFIG_PATH)])
    assert result.exit_code == 0
    assert f"{API_KEY_ENV}: set" in result.output
    assert secret not in result.output


def test_status_warns_on_placeholder_api_key_without_printing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    placeholder = "<api-key-anda>"
    monkeypatch.setenv(API_KEY_ENV, placeholder)
    runner = CliRunner()
    for command in ("status", "info"):
        result = runner.invoke(app, [command, "--config", str(CONFIG_PATH)])
        assert result.exit_code == 0
        assert f"{API_KEY_ENV}: set" in result.output
        assert "Peringatan:" in result.output
        assert "tanda kurung" in result.output
        assert placeholder not in result.output


def test_status_and_info_support_model_override() -> None:
    runner = CliRunner()
    for command in ("status", "info"):
        result = runner.invoke(
            app,
            [command, "--config", str(CONFIG_PATH), "--model", "custom/model-x"],
        )
        assert result.exit_code == 0
        assert "Model aktif (executor): custom/model-x" in result.output


def test_root_command_forwards_options_to_run_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_session(**kwargs: Any) -> tuple[int, str]:
        captured.update(kwargs)
        return 0, "ok"

    monkeypatch.setattr("delta_harness.cli.run_session", fake_run_session)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "-p",
            "hello",
            "--non-interactive",
            "-m",
            "custom/model",
            "--config",
            str(CONFIG_PATH),
        ],
    )
    assert result.exit_code == 0
    assert captured["prompt"] == "hello"
    assert captured["non_interactive"] is True
    assert captured["model_override"] == "custom/model"
    assert Path(captured["config_path"]).resolve() == CONFIG_PATH.resolve()


def test_root_command_propagates_session_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "delta_harness.cli.run_session", lambda **kwargs: (2, "")
    )
    runner = CliRunner()
    result = runner.invoke(app, ["-p", "boom"])
    assert result.exit_code == 2


def test_export_command_outputs_turns_files_and_scrubbed_receipts(
    tmp_path: Path,
) -> None:
    import hashlib

    ws = tmp_path / "ws"
    ws.mkdir()
    small_content = f"hello {GHP}\nsecond line\n"
    (ws / "small.txt").write_bytes(small_content.encode("utf-8"))
    big_content = f"first token={GHP}\n" + "\n".join(
        ["warning: repeated line"] * 239
    ) + "\n"
    (ws / "big.txt").write_bytes(big_content.encode("utf-8"))

    fake = FakeClient(
        [
            make_result(
                tool_calls=[
                    make_tool_call("c1", "read_file", {"path": "small.txt"})
                ]
            ),
            make_result(
                tool_calls=[make_tool_call("c2", "read_file", {"path": "big.txt"})]
            ),
            make_result("all done"),
        ]
    )
    session, _, _ = make_session(
        tmp_path,
        fake,
        workspace=ws,
        session_id="S-export",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert session.process_message(f"audit {GHP}") == "all done"
    db.insert_execution_transcript(
        session.conn,
        session_id=session.session_id,
        epoch_number=1,
        turn_index=99,
        role="assistant",
        content_scrubbed=session.vault.scrub("planner lane output"),
        lane="planner",
        agent_role="planner",
    )
    session.conn.commit()
    session.close()

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "export",
            "--config",
            str(CONFIG_PATH),
            "--ledger",
            str(tmp_path / "ledger.db"),
            "--session",
            "S-export",
        ],
    )
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert data["session_id"] == "S-export"
    assert "executor" in data["turns_by_lane"]
    assert "planner" in data["turns_by_lane"]
    assert all(
        turn["lane"] == "executor"
        for turn in data["turns_by_lane"]["executor"]
    )
    assert any(
        turn["role"] == "tool" and "[SEC_" in (turn["content_scrubbed"] or "")
        for turn in data["turns_by_lane"]["executor"]
    )
    assert data["turns_by_lane"]["planner"][0]["content_scrubbed"] == (
        "planner lane output"
    )
    assert len(data["files"]) == 1
    assert data["files"][0]["file_id"] == "f01"
    assert data["files"][0]["lane"] == "executor"
    assert data["files"][0]["content_sha256"] == hashlib.sha256(
        small_content.encode("utf-8")
    ).hexdigest()
    assert any(
        receipt["tool_name"] == "read_file"
        and "warning: repeated line" in receipt["artifact_scrubbed"]
        and "[SEC_" in receipt["artifact_scrubbed"]
        for receipt in data["receipts"]
    )
    assert GHP not in result.output

    planner_only = runner.invoke(
        app,
        [
            "export",
            "--config",
            str(CONFIG_PATH),
            "--ledger",
            str(tmp_path / "ledger.db"),
            "--session",
            "S-export",
            "--lane",
            "planner",
        ],
    )
    assert planner_only.exit_code == 0, planner_only.output
    planner_data = json.loads(planner_only.output)
    assert list(planner_data["turns_by_lane"]) == ["planner"]
    assert all(turn["lane"] == "planner" for turn in planner_data["turns"])
    assert planner_data["files"] == []
    assert planner_data["receipts"] == []

    out_file = tmp_path / "audit.json"
    written = runner.invoke(
        app,
        [
            "export",
            "--config",
            str(CONFIG_PATH),
            "--ledger",
            str(tmp_path / "ledger.db"),
            "--session",
            "S-export",
            "--output",
            str(out_file),
        ],
    )
    assert written.exit_code == 0, written.output
    exported_text = out_file.read_text(encoding="utf-8")
    assert GHP not in exported_text
    assert json.loads(exported_text)["session_id"] == "S-export"

    missing = runner.invoke(
        app,
        [
            "export",
            "--config",
            str(CONFIG_PATH),
            "--ledger",
            str(tmp_path / "missing-ledger.db"),
        ],
    )
    assert missing.exit_code == 1


# --- run_session wiring ------------------------------------------------------


def test_run_session_with_prompt_and_fake_client(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient([make_result("hello answer")])
    console, stream = make_console()
    code, output = run_session(
        prompt="hi",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-run",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert output == "hello answer"
    assert fake.calls[0]["messages"][-1]["content"] == "hi"
    assert "hello answer" in stream.getvalue()
    conn = db.connect(tmp_path / "ledger.db")
    try:
        row = conn.execute(
            "SELECT status FROM sessions WHERE session_id = ?", ("S-run",)
        ).fetchone()
    finally:
        conn.close()
    assert row["status"] == "completed"


def test_run_session_streams_tokens_once_with_tool_loop_and_usage(
    tmp_path: Path,
) -> None:
    class StreamingFakeClient(FakeClient):
        async def chat(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            if not self._responses:
                raise AssertionError("unexpected extra chat call")
            item = self._responses.pop(0)
            callback = kwargs.get("on_delta")
            content = getattr(item, "content", "") or ""
            if callback is not None and content:
                midpoint = max(1, len(content) // 2)
                callback(content[:midpoint])
                callback(content[midpoint:])
            return item

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "small.txt").write_text("hello streamed file\n", encoding="utf-8")
    fake = StreamingFakeClient(
        [
            make_result(
                tool_calls=[
                    make_tool_call("s-1", "read_file", {"path": "small.txt"})
                ]
            ),
            make_result("stream final answer"),
        ]
    )
    console, stream = make_console()
    code, output = run_session(
        prompt="read it",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-stream",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert output == "stream final answer"
    assert len(fake.calls) == 2
    assert fake.calls[0]["stream"] is True
    assert callable(fake.calls[0]["on_delta"])
    assert fake.calls[1]["stream"] is True
    tool_messages = [
        message
        for message in fake.calls[1]["messages"]
        if message.get("role") == "tool"
    ]
    assert len(tool_messages) == 1
    assert "hello streamed file" in tool_messages[0]["content"]
    rendered = stream.getvalue()
    assert rendered.count("stream final answer") == 1
    assert "Meter Token" in rendered
    assert "Turn: 2 / 30" in rendered


def test_run_session_prompt_prints_router_error_once(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient([RouterError("gateway down")])
    console, stream = make_console()
    code, output = run_session(
        prompt="hi",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-run-err",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 1
    assert output.startswith("9Router error:")
    rendered = stream.getvalue()
    assert rendered.count("9Router error:") == 1
    assert rendered.count("gateway down") == 1


def test_run_session_interactive_prints_router_error_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient([RouterError("gateway down")])
    console, stream = make_console()
    inputs = iter(["hi", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    code, output = run_session(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-run-int",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 1
    assert output.startswith("9Router error:")
    rendered = stream.getvalue()
    assert rendered.count("9Router error:") == 1
    assert rendered.count("gateway down") == 1
    assert "Assistant> 9Router error:" in rendered


def test_run_session_prompt_returns_nonzero_on_request_exception(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient([RuntimeError("unexpected gateway crash")])
    console, _ = make_console()
    code, output = run_session(
        prompt="hi",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-run-exc",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 1
    assert output.startswith("session error:")
    assert "unexpected gateway crash" in output
    conn = db.connect(tmp_path / "ledger.db")
    try:
        row = conn.execute(
            "SELECT status FROM tasks WHERE session_id = ?", ("S-run-exc",)
        ).fetchone()
    finally:
        conn.close()
    assert row["status"] == "cancelled"


def test_run_session_prompt_returns_nonzero_on_guard_stop(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient([])
    console, _ = make_console()
    code, output = run_session(
        prompt="x" * 500_000,
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-run-guard",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 1
    assert output.startswith("Guard:")
    assert "context fence" in output
    assert fake.calls == []
    conn = db.connect(tmp_path / "ledger.db")
    try:
        row = conn.execute(
            "SELECT status FROM tasks WHERE session_id = ?", ("S-run-guard",)
        ).fetchone()
    finally:
        conn.close()
    assert row["status"] == "cancelled"


def test_run_session_prompt_returns_nonzero_on_loop_guard_stop(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    bad_call = [make_tool_call("bad-1", "read_file", "{not json")]
    fake = FakeClient([make_result(tool_calls=bad_call) for _ in range(3)])
    console, _ = make_console()
    code, output = run_session(
        prompt="break tools",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-run-loop",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 1
    assert output.startswith("Loop Guard:")
    assert len(fake.calls) == 3
    conn = db.connect(tmp_path / "ledger.db")
    try:
        row = conn.execute(
            "SELECT status FROM tasks WHERE session_id = ?", ("S-run-loop",)
        ).fetchone()
    finally:
        conn.close()
    assert row["status"] == "paused"


# --- HarnessSession core -----------------------------------------------------


def test_session_resumes_existing_transcript_and_tool_pairs(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("resume body\n", encoding="utf-8")
    tool_call = make_tool_call(
        "call-resume-1", "read_file", {"path": "note.txt"}
    )
    client1 = FakeClient(
        [
            make_result(tool_calls=[tool_call]),
            make_result("first answer"),
        ]
    )
    session1, _, _ = make_session(
        tmp_path, client1, workspace=ws, session_id="S-resume"
    )
    try:
        assert session1.process_message("first question") == "first answer"
    finally:
        session1.close()
    before_rows = transcript_rows(tmp_path / "ledger.db", "S-resume")
    before_count = len(before_rows)
    assert before_count >= 4

    client2 = FakeClient([make_result("second answer")])
    session2, _, _ = make_session(
        tmp_path, client2, workspace=ws, session_id="S-resume"
    )
    try:
        roles = [m.get("role") for m in session2.messages]
        assert roles[0] == "system"
        assert "user" in roles
        assert "assistant" in roles
        assert "tool" in roles
        assistant_calls = [
            m
            for m in session2.messages
            if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        assert assistant_calls
        assert assistant_calls[0]["tool_calls"][0]["id"] == "call-resume-1"
        assert any(
            m.get("role") == "tool" and m.get("tool_call_id") == "call-resume-1"
            for m in session2.messages
        )
        contents = "\n".join(
            str(m.get("content") or "") for m in session2.messages
        )
        assert "first question" in contents
        assert "first answer" in contents

        assert session2.process_message("second question") == "second answer"
        sent = client2.calls[0]["messages"]
        sent_assistant_calls = [
            m
            for m in sent
            if m.get("role") == "assistant" and m.get("tool_calls")
        ]
        assert any(
            call.get("id") == "call-resume-1"
            for message in sent_assistant_calls
            for call in message["tool_calls"]
        )
        assert any(
            m.get("role") == "tool" and m.get("tool_call_id") == "call-resume-1"
            for m in sent
        )
        assert any(m.get("content") == "first answer" for m in sent)
    finally:
        session2.close()

    rows_after = transcript_rows(tmp_path / "ledger.db", "S-resume")
    assert len(rows_after) > before_count
    conn = db.connect(tmp_path / "ledger.db")
    try:
        session_count = conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE session_id = ?", ("S-resume",)
        ).fetchone()[0]
    finally:
        conn.close()
    assert session_count == 1


def test_session_constructor_closes_connection_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_connect = db.connect
    opened: list[sqlite3.Connection] = []

    def tracking_connect(path: Any) -> sqlite3.Connection:
        conn = real_connect(path)
        opened.append(conn)
        return conn

    monkeypatch.setattr("delta_harness.cli.db.connect", tracking_connect)

    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("insert session failed")

    monkeypatch.setattr("delta_harness.cli.db.insert_session", boom)
    with pytest.raises(RuntimeError, match="insert session failed"):
        make_session(tmp_path, FakeClient([]), session_id="S-fail")
    assert opened
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")


def test_session_resume_rejects_pinned_prefix_mismatch(tmp_path: Path) -> None:
    session1, _, _ = make_session(tmp_path, FakeClient([]), session_id="S-pin")
    try:
        assert session1.pinned_prefix_hash
    finally:
        session1.close()

    with pytest.raises(RuntimeError, match="pinned prefix"):
        make_session(
            tmp_path,
            FakeClient([]),
            session_id="S-pin",
            model_override="custom/other-model",
        )


def test_session_close_acloses_owned_client_once_and_not_external(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owned = FakeClient([])
    factory_calls: list[int] = []

    def fake_factory(*args: Any, **kwargs: Any) -> FakeClient:
        factory_calls.append(1)
        return owned

    monkeypatch.setattr("delta_harness.cli.NineRouterClient", fake_factory)
    session, _, _ = make_session(
        tmp_path,
        None,
        session_id="S-owned",
        ledger_path=tmp_path / "owned.db",
    )
    assert factory_calls
    assert session.client is owned
    session.close()
    session.close()
    assert owned.close_calls == 1

    external = FakeClient([])
    session_ext, _, _ = make_session(
        tmp_path,
        external,
        session_id="S-external",
        ledger_path=tmp_path / "ext.db",
    )
    session_ext.close()
    assert external.close_calls == 0


def test_root_command_forwards_session_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_run_session(**kwargs: Any) -> tuple[int, str]:
        captured.update(kwargs)
        return 0, "ok"

    monkeypatch.setattr("delta_harness.cli.run_session", fake_run_session)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "-p",
            "hello",
            "--non-interactive",
            "--session",
            "S-existing",
        ],
    )
    assert result.exit_code == 0
    assert captured["session_id"] == "S-existing"


def test_run_session_resumes_session_and_reports_prefix_mismatch_cleanly(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    first_fake = FakeClient([make_result("first")])
    console, _ = make_console()
    code, output = run_session(
        prompt="hello",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=first_fake,
        console=console,
        session_id="S-run-resume",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert output == "first"

    second_fake = FakeClient([make_result("second")])
    console2, _ = make_console()
    code2, output2 = run_session(
        prompt="continue",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=second_fake,
        console=console2,
        session_id="S-run-resume",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code2 == 0
    assert output2 == "second"
    sent_messages = second_fake.calls[0]["messages"]
    assert any(m.get("content") == "first" for m in sent_messages)

    console3, stream3 = make_console()
    code3, output3 = run_session(
        prompt="mismatch",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=FakeClient([]),
        console=console3,
        model_override="custom/other-model",
        session_id="S-run-resume",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code3 == 1
    assert output3 == ""
    assert "pinned prefix" in stream3.getvalue()


def test_session_defaults_locked_tools_and_close(tmp_path: Path) -> None:
    fake = FakeClient([])
    session, _, _ = make_session(tmp_path, fake)
    assert session.active_model_id == "kenari/test-executor"
    assert session.active_role == "executor"
    assert session.locked_tool_names == LOCKED_TOOL_NAMES
    assert [
        schema["function"]["name"] for schema in session.tool_schemas
    ] == list(LOCKED_TOOL_NAMES)
    assert session.guard.context_fence == 100_000

    conn = db.connect(tmp_path / "ledger.db")
    try:
        row = conn.execute(
            "SELECT status FROM sessions WHERE session_id = ?", ("S-test",)
        ).fetchone()
    finally:
        conn.close()
    assert row["status"] == "active"

    session.close()
    session.close()  # idempotent
    conn = db.connect(tmp_path / "ledger.db")
    try:
        row = conn.execute(
            "SELECT status, total_turns FROM sessions WHERE session_id = ?",
            ("S-test",),
        ).fetchone()
    finally:
        conn.close()
    assert row["status"] == "completed"


def test_session_model_override_and_default_chat_kwargs(tmp_path: Path) -> None:
    fake = FakeClient([make_result("ok")])
    session, _, _ = make_session(
        tmp_path, fake, model_override="custom/model-x", session_id="S-ovr"
    )
    assert session.active_model_id == "custom/model-x"
    assert session.process_message("hi") == "ok"
    assert fake.calls[0]["model"] == "custom/model-x"
    session.close()

    fake_default = FakeClient([make_result("ok2")])
    session_default, _, _ = make_session(
        tmp_path, fake_default, session_id="S-def"
    )
    assert session_default.process_message("hi") == "ok2"
    call = fake_default.calls[0]
    assert "model" not in call
    assert call["role"] == "executor"
    assert call["lane"] == "executor"
    assert call["epoch_number"] == 1
    assert call["session_id"] == "S-def"
    assert call["project_hash"] == "test-project"
    assert [s["function"]["name"] for s in call["tools"]] == list(LOCKED_TOOL_NAMES)
    session_default.close()


def test_cli_session_seeds_vault_above_existing_sqlite_placeholders(
    tmp_path: Path,
) -> None:
    fake1 = FakeClient([make_result("ok")])
    session1, _, _ = make_session(tmp_path, fake1, session_id="S-one")
    assert session1.process_message(f"secret {GHP}") == "ok"
    session1.close()
    rows1 = transcript_rows(tmp_path / "ledger.db", "S-one")
    match1 = next(
        (
            re.search(r"\[SEC_\d+\]", row["content_scrubbed"])
            for row in rows1
            if re.search(r"\[SEC_\d+\]", row["content_scrubbed"])
        ),
        None,
    )
    assert match1 is not None
    first_placeholder = match1.group(0)

    fake2 = FakeClient([make_result("ok2")])
    session2, _, _ = make_session(tmp_path, fake2, session_id="S-two")
    try:
        assert session2.vault.next_id >= 2
        assert session2.process_message(f"secret {GHP}") == "ok2"
        call_json = json.dumps(fake2.calls[0]["messages"], ensure_ascii=False)
        assert GHP not in call_json
        second_match = re.search(r"\[SEC_\d+\]", call_json)
        assert second_match is not None
        second_placeholder = second_match.group(0)
        assert second_placeholder != first_placeholder
        assert first_placeholder not in call_json
    finally:
        session2.close()
    rows2 = transcript_rows(tmp_path / "ledger.db", "S-two")
    assert any(
        second_placeholder in row["content_scrubbed"] for row in rows2
    )


def test_cli_block1_preserves_real_sha256_toolset_digest_across_vaults(
    tmp_path: Path,
) -> None:
    fake1 = FakeClient([make_result("ok1")])
    session1, _, _ = make_session(tmp_path, fake1, session_id="S-digest-1")
    try:
        digest = session1.toolset_digest
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert session1.vault.is_allowlisted(digest)
        assert session1.process_message("hi") == "ok1"
        block1 = fake1.calls[0]["messages"][0]
        assert block1["role"] == "system"
        assert digest in block1["content"]
        assert "[SEC_" not in block1["content"]
        pin_hash = session1.pinned_prefix_hash
    finally:
        session1.close()

    fake2 = FakeClient([make_result("ok2")])
    session2, _, _ = make_session(tmp_path, fake2, session_id="S-digest-2")
    try:
        assert session2.toolset_digest == digest
        assert session2.pinned_prefix_hash == pin_hash
        assert session2.process_message("hi") == "ok2"
        assert fake2.calls[0]["messages"][0] == block1
    finally:
        session2.close()


def test_cli_rehydrate_ref_binds_harness_session_and_lane(tmp_path: Path) -> None:
    fake_victim = FakeClient([make_result("seeded")])
    victim, ws, _ = make_session(tmp_path, fake_victim, session_id="S-victim")
    try:
        assert victim.process_message("seed") == "seeded"
        digest = "c" * 64
        scrubbed = victim.vault.scrub("line one\nline two\n")
        db.insert_file_registry(
            victim.conn,
            session_id="S-victim",
            file_id="f01",
            canonical_path=victim.vault.scrub("src/app.py"),
        )
        db.insert_file_blob(
            victim.conn,
            session_id="S-victim",
            content_sha256=digest,
            content_scrubbed=scrubbed,
        )
        db.insert_file_ledger(
            victim.conn,
            session_id="S-victim",
            file_id="f01",
            content_sha256=digest,
            zoom_level="L3",
            visible_line_ranges="L1-2",
            lane="executor",
            in_active_context=1,
            rehydrate_count=0,
            last_seen_epoch=1,
        )
        victim.conn.commit()

        # Model-supplied session_id/lane arguments are ignored: dispatch uses
        # the harness-bound session/lane, so the victim row is reachable only
        # when the harness itself is S-victim.
        result = execute_tool_call(
            "rehydrate_ref",
            {
                "file_id": "f01",
                "line_range": "L1-2",
                "session_id": "S-victim",
                "lane": "executor",
            },
            path_guard=victim.path_guard,
            vault=victim.vault,
            conn=victim.conn,
            session_id="S-victim",
            config=victim.config,
            workspace=ws,
            confirm_fn=None,
        )
        assert result == "line one\nline two"

        with pytest.raises(ToolError) as session_exc:
            execute_tool_call(
                "rehydrate_ref",
                {
                    "file_id": "f01",
                    "line_range": "L1-2",
                    "session_id": "S-victim",
                },
                path_guard=victim.path_guard,
                vault=victim.vault,
                conn=victim.conn,
                session_id="S-other",
                config=victim.config,
                workspace=ws,
                confirm_fn=None,
            )
        assert session_exc.value.code == "file_ref_not_found"

        with pytest.raises(ToolError) as lane_exc:
            execute_tool_call(
                "rehydrate_ref",
                {
                    "file_id": "f01",
                    "line_range": "L1-2",
                    "session_id": "S-victim",
                },
                path_guard=victim.path_guard,
                vault=victim.vault,
                conn=victim.conn,
                session_id="S-victim",
                config=victim.config,
                workspace=ws,
                confirm_fn=None,
                lane="planner",
            )
        assert lane_exc.value.code == "file_ref_not_found"

        with pytest.raises(ToolError) as range_exc:
            execute_tool_call(
                "rehydrate_ref",
                {"file_id": "f01", "line_range": "L99-100"},
                path_guard=victim.path_guard,
                vault=victim.vault,
                conn=victim.conn,
                session_id="S-victim",
                config=victim.config,
                workspace=ws,
                confirm_fn=None,
            )
        assert range_exc.value.code == "invalid_range"
    finally:
        victim.close()

    fake_other = FakeClient(
        [
            make_result(
                tool_calls=[
                    make_tool_call(
                        "cross-1",
                        "rehydrate_ref",
                        {
                            "file_id": "f01",
                            "line_range": "L1-2",
                            "session_id": "S-victim",
                        },
                    )
                ]
            ),
            make_result("done"),
        ]
    )
    other, _, _ = make_session(tmp_path, fake_other, session_id="S-other")
    try:
        assert other.process_message("try cross-session rehydrate") == "done"
        tool_messages = [
            m for m in fake_other.calls[-1]["messages"] if m.get("role") == "tool"
        ]
        payload = json.loads(tool_messages[-1]["content"])
        assert payload["ok"] is False
        assert payload["error"] == "file_ref_not_found"
    finally:
        other.close()


def test_cli_epoch_flush_at_context_threshold(tmp_path: Path) -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["models"]["executor"]["context_limit"] = 2_000
    config["models"]["executor"]["output_limit"] = 500
    config["ledger"]["safety_margin_tokens"] = 100
    fake = FakeClient([make_result("ok-1"), make_result("ok-2")])
    session, _, _ = make_session(tmp_path, fake, config=config)
    first = "a" * 3_000
    second = "b" * 3_000
    try:
        assert session.process_message(first) == "ok-1"
        call0 = fake.calls[0]
        assert call0["epoch_number"] == 1
        assert call0["flush_reason"] is None
        assert call0["esgl_saved_tokens_est"] == 0
        assert session._current_epoch() == 1
        assert len(call0["messages"]) == 2

        assert session.process_message(second) == "ok-2"
        call1 = fake.calls[1]
        assert call1["epoch_number"] == 2
        assert call1["flush_reason"] == "context_limit"
        assert call1["esgl_saved_tokens_est"] > 0
        # Block 1 is byte-identical across the epoch flush.
        assert call1["messages"][0] == call0["messages"][0]
        joined = json.dumps(call1["messages"], ensure_ascii=False)
        assert second in joined
        assert first not in joined
        assert call1["messages"][-1]["content"] == second
        snapshot = session.conn.execute(
            "SELECT * FROM epoch_snapshots WHERE session_id = ? "
            "AND lane = 'executor' AND epoch_number = 2",
            (session.session_id,),
        ).fetchone()
        assert snapshot is not None
        assert snapshot["flush_reason"] == "context_limit"
        assert snapshot["capsule_token_estimate"] <= 1_400
        assert session._current_epoch() == 2
    finally:
        session.close()


def test_simple_chat_scrubs_io_and_persists_task_transcript(tmp_path: Path) -> None:
    fake = FakeClient([make_result(f"done {GHP}")])
    session, _, stream = make_session(tmp_path, fake)
    response = session.process_message(f"please check {GHP}")
    assert GHP not in response
    assert "[SEC_" in response

    call = fake.calls[0]
    assert call["task_id"] == session.task_id
    assert call["task_id"].startswith("T-")
    assert all(GHP not in message.get("content", "") for message in call["messages"] if isinstance(message.get("content"), str))
    assert GHP not in json.dumps(call["messages"], ensure_ascii=False)

    session.close()
    task = task_row(tmp_path / "ledger.db", session.task_id or "")
    assert task["status"] == "completed"
    assert task["budget_used"] == 800
    assert session.guard.task_budget_used == 800
    assert session.guard.session_budget_used == 800

    rows = transcript_rows(tmp_path / "ledger.db", "S-test")
    assert [row["role"] for row in rows] == ["user", "assistant"]
    assert rows[0]["task_id"] == session.task_id
    assert rows[1]["task_id"] == session.task_id
    for row in rows:
        assert GHP not in row["content_scrubbed"]
        assert "[SEC_" in row["content_scrubbed"]
    assert "[SEC_" in rows[0]["content_scrubbed"]
    assert "[SEC_" in rows[1]["content_scrubbed"]
    assert "Meter Token" in stream.getvalue()


def test_full_tool_loop_read_write_replace_receipt_and_shell(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text(
        f"token = '{GHP}'\nprint('hello')\n", encoding="utf-8"
    )
    (ws / "big.txt").write_text(
        "\n".join(f"big-line-{i:03d}: value {i}" for i in range(1, 261)) + "\n",
        encoding="utf-8",
    )

    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    shell_command = _shell_echo("shell-ok")
    responses = [
        make_result(
            tool_calls=[make_tool_call("call-1", "read_file", {"path": "src/app.py"})]
        ),
        make_result(
            tool_calls=[
                make_tool_call(
                    "call-2",
                    "write_file",
                    {"path": "notes/out.txt", "content": "alpha beta\n"},
                )
            ]
        ),
        make_result(
            tool_calls=[
                make_tool_call(
                    "call-3",
                    "replace_text",
                    {
                        "path": "notes/out.txt",
                        "old_text": "alpha",
                        "new_text": "gamma",
                    },
                )
            ]
        ),
        make_result(
            tool_calls=[make_tool_call("call-4", "read_file", {"path": "big.txt"})]
        ),
        make_result(
            tool_calls=[
                make_tool_call(
                    "call-5",
                    "inspect_receipt",
                    {"receipt_id": "RCPT-01", "grep": "big-line-010", "lines": 5},
                )
            ]
        ),
        make_result(
            tool_calls=[
                make_tool_call(
                    "call-6", "shell", {"command": shell_command}
                )
            ]
        ),
        make_result("all done"),
    ]
    fake = FakeClient(responses)
    session, ws, stream = make_session(tmp_path, fake, workspace=ws, confirm_fn=confirm)
    result = session.process_message("run the toolchain")
    assert result == "all done"
    assert len(fake.calls) == 7

    # Shell confirmation prompt contains the command and explicit no-sandbox note.
    assert len(prompts) == 1
    assert "Shell command requires manual confirmation (no OS sandbox in v0.1)" in prompts[0]
    assert shell_command in prompts[0]

    # Verify actual tool effects in the workspace.
    assert (ws / "src" / "app.py").read_text(encoding="utf-8").startswith("token = '")
    content = (ws / "notes" / "out.txt").read_text(encoding="utf-8")
    assert content.startswith("gamma ")
    assert "alpha" not in content

    # Inspect the tool messages visible to the model on the final call.
    final_messages = fake.calls[-1]["messages"]
    tool_messages = [m for m in final_messages if m.get("role") == "tool"]
    assert len(tool_messages) == 6
    assert [m["tool_call_id"] for m in tool_messages] == [
        f"call-{index}" for index in range(1, 7)
    ]
    assert "[SEC_" in tool_messages[0]["content"]
    assert GHP not in tool_messages[0]["content"]
    assert '<untrusted_tool_result tool="read_file"' in tool_messages[0]["content"]
    assert "wrote notes/out.txt" in tool_messages[1]["content"]
    assert "replaced 1 occurrence(s)" in tool_messages[2]["content"]
    assert (
        "[RCPT-01] read_file: big.txt" in tool_messages[3]["content"]
    )
    assert "big-line-010" in tool_messages[4]["content"]
    assert (
        f"[RCPT-02] shell: {shell_command} | exit: 0" in tool_messages[5]["content"]
    )
    assert GHP not in json.dumps(tool_messages, ensure_ascii=False)

    # Transcript has scrubbed rows, paired tool_call_id and scrubbed tool_call args.
    session.close()
    rows = transcript_rows(tmp_path / "ledger.db", "S-test")
    roles = [row["role"] for row in rows]
    assert set(roles) <= {"user", "assistant", "tool"}
    assert roles[0] == "user"
    assert roles[-1] == "assistant"
    tool_rows = [row for row in rows if row["role"] == "tool"]
    assistant_call_rows = [
        row
        for row in rows
        if row["role"] == "assistant" and row["tool_calls_json_scrubbed"]
    ]
    assert len(tool_rows) == 6
    assert len(assistant_call_rows) == 6
    call_ids: list[str] = []
    for row in assistant_call_rows:
        calls = json.loads(row["tool_calls_json_scrubbed"])
        call_ids.extend(call["id"] for call in calls)
    assert call_ids == [row["tool_call_id"] for row in tool_rows]
    assert call_ids == [f"call-{index}" for index in range(1, 7)]
    write_call_row = assistant_call_rows[1]
    assert "notes/out.txt" in write_call_row["tool_calls_json_scrubbed"]
    assert GHP not in write_call_row["tool_calls_json_scrubbed"]
    for row in rows:
        assert GHP not in row["content_scrubbed"]
        if row["tool_calls_json_scrubbed"]:
            assert GHP not in row["tool_calls_json_scrubbed"]
    task = task_row(tmp_path / "ledger.db", session.task_id or "")
    assert task["status"] == "completed"
    assert "Meter Token" in stream.getvalue()


def test_cli_preserves_tool_call_ids_and_scrubs_arguments_and_content(
    tmp_path: Path,
) -> None:
    call_id = "call_" + "9f86d081884c7d659a2feaa0c55ad015"
    responses = [
        make_result(
            tool_calls=[
                make_tool_call(
                    call_id,
                    "write_file",
                    {"path": "records/audit.log", "content": f"entry {GHP}\n"},
                )
            ]
        ),
        make_result("done"),
    ]
    fake = FakeClient(responses)
    session, _, _ = make_session(tmp_path, fake)
    assert session.process_message("write audit entry") == "done"

    final_messages = fake.calls[-1]["messages"]
    assistant_messages = [
        message
        for message in final_messages
        if message.get("role") == "assistant" and message.get("tool_calls")
    ]
    assert len(assistant_messages) == 1
    call = assistant_messages[0]["tool_calls"][0]
    assert call["id"] == call_id
    assert GHP not in call["function"]["arguments"]
    assert "[SEC_" in call["function"]["arguments"]
    tool_messages = [
        message for message in final_messages if message.get("role") == "tool"
    ]
    assert [message["tool_call_id"] for message in tool_messages] == [call_id]
    assert GHP not in json.dumps(tool_messages, ensure_ascii=False)

    rows = transcript_rows(tmp_path / "ledger.db", "S-test")
    assistant_rows = [
        row
        for row in rows
        if row["role"] == "assistant" and row["tool_calls_json_scrubbed"]
    ]
    assert len(assistant_rows) == 1
    stored_calls = json.loads(assistant_rows[0]["tool_calls_json_scrubbed"])
    assert stored_calls[0]["id"] == call_id
    assert GHP not in assistant_rows[0]["tool_calls_json_scrubbed"]
    assert "[SEC_" in assistant_rows[0]["tool_calls_json_scrubbed"]
    tool_rows = [row for row in rows if row["role"] == "tool"]
    assert [row["tool_call_id"] for row in tool_rows] == [call_id]
    assert tool_rows[0]["content_scrubbed"]
    assert GHP not in json.dumps([dict(row) for row in rows], ensure_ascii=False)
    session.close()


def test_shell_loop_guard_ignores_receipt_id_in_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = {"n": 0}

    def fake_execute(*args: Any, **kwargs: Any) -> str:
        receipt["n"] += 1
        return (
            f"[RCPT-{receipt['n']:02d}] shell: run-task | exit: 1\n"
            "summary: AssertionError: failed\n"
            "top_err: AssertionError: failed\n"
            "raw_bytes: 100 | compiled_bytes: 50"
        )

    monkeypatch.setattr("delta_harness.cli.execute_tool_call", fake_execute)
    call = make_tool_call("call-shell", "shell", {"command": "run-task"})
    fake = FakeClient([make_result(tool_calls=[call]) for _ in range(3)])
    session, _, _ = make_session(tmp_path, fake)
    response = session.process_message("repeat failing shell")
    assert response.startswith("Loop Guard:")
    assert len(fake.calls) == 3
    session.close()


def test_shell_loop_guard_keeps_different_top_errors_separate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = {"n": 0}
    errors = iter(["AssertionError: first", "ValueError: second"] * 2)

    def fake_execute(*args: Any, **kwargs: Any) -> str:
        receipt["n"] += 1
        top = next(errors)
        return (
            f"[RCPT-{receipt['n']:02d}] shell: run-task | exit: 1\n"
            f"summary: {top}\n"
            f"top_err: {top}\n"
            "raw_bytes: 100 | compiled_bytes: 50"
        )

    monkeypatch.setattr("delta_harness.cli.execute_tool_call", fake_execute)
    call = make_tool_call("call-shell", "shell", {"command": "run-task"})
    fake = FakeClient(
        [make_result(tool_calls=[call]) for _ in range(4)] + [make_result("done")]
    )
    session, _, _ = make_session(tmp_path, fake)
    response = session.process_message("alternate failing shell")
    assert response == "done"
    assert len(fake.calls) == 5
    session.close()


def test_cli_forwards_tier0_savings_and_rehydrations_once(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "small.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    big_content = "\n".join(["same warning line"] * 240) + "\n"
    (ws / "big.txt").write_text(big_content, encoding="utf-8")

    responses = [
        make_result(
            tool_calls=[make_tool_call("c1", "read_file", {"path": "big.txt"})]
        ),
        make_result(
            tool_calls=[
                make_tool_call("c2", "read_file", {"path": "src/small.txt"})
            ]
        ),
        make_result(
            tool_calls=[
                make_tool_call(
                    "c3",
                    "rehydrate_ref",
                    {"file_id": "f01", "line_range": "L1-1"},
                )
            ]
        ),
        make_result("done"),
    ]
    fake = FakeClient(responses)
    session, _, _ = make_session(tmp_path, fake, workspace=ws)
    assert session.process_message("metrics please") == "done"
    assert fake.calls[0]["tier0_saved_tokens_est"] == 0
    assert fake.calls[0]["rehydration_count"] == 0
    assert fake.calls[1]["tier0_saved_tokens_est"] > 0
    assert fake.calls[1]["rehydration_count"] == 0
    assert fake.calls[2]["tier0_saved_tokens_est"] == 0
    assert fake.calls[2]["rehydration_count"] == 0
    assert fake.calls[3]["tier0_saved_tokens_est"] == 0
    assert fake.calls[3]["rehydration_count"] == 1
    session.close()


def test_malformed_tool_json_is_structured_and_trips_loop_guard(tmp_path: Path) -> None:
    bad_call = [make_tool_call("bad-1", "read_file", "{not json")]
    fake = FakeClient(
        [
            make_result(tool_calls=bad_call),
            make_result(tool_calls=bad_call),
            make_result(tool_calls=bad_call),
            make_result("should not get here"),
        ]
    )
    session, _, stream = make_session(tmp_path, fake)
    response = session.process_message("break tools")
    assert response.startswith("Loop Guard:")
    assert "paused" in response or "menunggu pengguna" in response
    assert len(fake.calls) == 3

    conn = db.connect(tmp_path / "ledger.db")
    try:
        task = conn.execute(
            "SELECT status FROM tasks WHERE task_id = ?", (session.task_id,)
        ).fetchone()
    finally:
        conn.close()
    assert task["status"] == "paused"
    assert "Meter Token" in stream.getvalue()

    tool_messages = [
        m for m in fake.calls[-1]["messages"] if m.get("role") == "tool"
    ]
    assert len(tool_messages) == 2  # third tool result is appended after call returns
    # Inspect persisted transcript to cover all three invalid_json tool results.
    rows = transcript_rows(tmp_path / "ledger.db", "S-test")
    tool_rows = [row for row in rows if row["role"] == "tool"]
    assert len(tool_rows) == 3
    for row in tool_rows:
        payload = json.loads(row["content_scrubbed"])
        assert payload["ok"] is False
        assert payload["error"] == "invalid_json"
        assert payload["tool"] == "read_file"
    session.close()


def test_unknown_tool_invalid_args_and_missing_receipt_are_structured(
    tmp_path: Path,
) -> None:
    fake = FakeClient(
        [
            make_result(tool_calls=[make_tool_call("c1", "not_a_tool", {"path": "x"})]),
            make_result(tool_calls=[make_tool_call("c2", "read_file", {})]),
            make_result(
                tool_calls=[
                    make_tool_call(
                        "c3", "inspect_receipt", {"receipt_id": "RCPT-99"}
                    )
                ]
            ),
            make_result("recovered"),
        ]
    )
    session, _, _ = make_session(tmp_path, fake)
    assert session.process_message("try bad tools") == "recovered"
    tool_messages = [
        m for m in fake.calls[-1]["messages"] if m.get("role") == "tool"
    ]
    payloads = [json.loads(m["content"]) for m in tool_messages]
    assert [p["error"] for p in payloads] == [
        "unknown_tool",
        "invalid_arguments",
        "receipt_not_found",
    ]
    assert all(p["ok"] is False for p in payloads)
    assert [p["tool"] for p in payloads] == [
        "not_a_tool",
        "read_file",
        "inspect_receipt",
    ]
    task = task_row(tmp_path / "ledger.db", session.task_id or "")
    assert task["status"] == "completed"
    session.close()


def test_router_error_pauses_task(tmp_path: Path) -> None:
    fake = FakeClient([RouterError("gateway down")])
    session, _, stream = make_session(tmp_path, fake)
    response = session.process_message("hello")
    assert response.startswith("9Router error:")
    assert "gateway down" in response
    assert len(fake.calls) == 1
    task = task_row(tmp_path / "ledger.db", session.task_id or "")
    assert task["status"] == "paused"
    session.close()


# --- Non-interactive mode ----------------------------------------------------


def test_non_interactive_confirm_prints_prompt_and_denies(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert non_interactive_confirm("confirm this action") is False
    assert "confirm this action" in capsys.readouterr().out


def test_non_interactive_denies_shell_and_protected_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
    fake = FakeClient(
        [
            make_result(
                tool_calls=[
                    make_tool_call(
                        "ni-1",
                        "shell",
                        {"command": _shell_touch("should_not_exist.txt")},
                    )
                ]
            ),
            make_result(
                tool_calls=[
                    make_tool_call(
                        "ni-2",
                        "write_file",
                        {"path": "AGENTS.md", "content": "hacked\n"},
                    )
                ]
            ),
            make_result("done without side effects"),
        ]
    )
    console, stream = make_console()
    code, output = run_session(
        prompt="try dangerous things",
        config_path=CONFIG_PATH,
        non_interactive=True,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-ni",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert output == "done without side effects"
    assert not (ws / "should_not_exist.txt").exists()
    assert (ws / "AGENTS.md").read_text(encoding="utf-8") == "# rules\n"

    tool_messages = [
        m for m in fake.calls[-1]["messages"] if m.get("role") == "tool"
    ]
    assert len(tool_messages) == 2
    for message in tool_messages:
        payload = json.loads(message["content"])
        assert payload["ok"] is False
        assert payload["error"] == "confirmation_denied"
    printed = capsys.readouterr().out
    assert "Shell command requires manual confirmation" in printed
    assert "Protected path requires manual confirmation" in printed
    assert "done without side effects" in stream.getvalue()


def test_execute_prompt_mode_uses_non_interactive_confirm_for_shell(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Even without --non-interactive, a one-shot --prompt cannot ask a human.
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient(
        [
            make_result(
                tool_calls=[
                    make_tool_call(
                        "p-1",
                        "shell",
                        {"command": _shell_touch("blocked.txt")},
                    )
                ]
            ),
            make_result("blocked"),
        ]
    )
    console, _ = make_console()
    code, output = run_session(
        prompt="run shell",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-prompt",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert output == "blocked"
    assert not (ws / "blocked.txt").exists()
    tool_message = [m for m in fake.calls[-1]["messages"] if m.get("role") == "tool"][0]
    assert json.loads(tool_message["content"])["error"] == "confirmation_denied"
    assert "Shell command requires manual confirmation" in capsys.readouterr().out


# --- Meter Token -------------------------------------------------------------


def test_meter_lines_exact_usage_and_idr_estimate() -> None:
    config = load_config(CONFIG_PATH)
    guard = __import__("delta_harness.guard", fromlist=["BudgetGuard"]).BudgetGuard(
        config, usage_db_path=None
    )
    guard.start_turn()
    meter = MeterState(
        config=config,
        guard=guard,
        active_model_id="kenari/test-executor",
        context_limit=120_000,
        output_limit=16_000,
    )
    meter.update(SimpleNamespace(usage=EXACT_USAGE))
    lines = meter.lines()
    assert "Konteks: 1000 / 120000 token" in lines
    assert "Cache hit: 40.0%" in lines
    assert "Turn: 1 / 30" in lines
    assert "Budget tugas: 800 / 500000 token" in lines
    assert "Output: 100 token | status: exact" in lines
    assert "Biaya sesi (estimasi, IDR): Rp 1.47" in lines
    assert meter.session_cost_idr == pytest.approx(1.47)


def test_meter_renders_exact_usage_in_session(tmp_path: Path) -> None:
    fake = FakeClient([make_result("ok")])
    session, _, stream = make_session(tmp_path, fake)
    session.process_message("hi")
    output = stream.getvalue()
    assert "Meter Token" in output
    assert "Konteks: 1000 / 120000 token" in output
    assert "Cache hit: 40.0%" in output
    assert "Turn: 1 / 30" in output
    assert "Budget tugas: 800 / 500000 token" in output
    assert "Output: 100 token | status: exact" in output
    assert "Biaya sesi (estimasi, IDR): Rp 1.47" in output
    session.close()


def test_meter_unknown_usage_not_treated_as_zero(tmp_path: Path) -> None:
    fake = FakeClient([make_result("ok", usage=UNKNOWN_USAGE)])
    session, _, stream = make_session(tmp_path, fake)
    session.process_message("hello unknown usage")
    output = stream.getvalue()
    assert "Konteks: tidak diketahui / 120000 token" in output
    assert "Cache hit: tidak diketahui" in output
    assert "Output: tidak diketahui | status: unknown" in output
    assert "Biaya sesi (estimasi): tidak diketahui" in output
    assert session.guard.unknown_requests == 1
    assert session.guard.estimated_unknown_tokens > 0
    assert session.guard.task_budget_used > 0
    assert session.guard.session_budget_used > 0
    assert session.meter.session_cost_idr == 0.0
    session.close()


def test_router_client_usage_row_cost_null_while_meter_shows_idr(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    vault = LocalTokenVault(
        include_repo_git_shas=False, include_lockfile_hashes=False
    )
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": "kenari/test-executor",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "router ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 3000,
                    "completion_tokens": 100,
                    "prompt_tokens_details": {"cached_tokens": 400},
                },
            },
        )

    config = load_config(CONFIG_PATH)
    usage_db = tmp_path / "global_usage.db"
    client = NineRouterClient(
        config,
        usage_db_path=usage_db,
        vault=vault,
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        session_id="S-router",
        project_hash="p",
    )
    console, stream = make_console()
    session = HarnessSession(
        config=config,
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        vault=vault,
        console=console,
        interactive=False,
        session_id="S-router",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=usage_db,
        project_hash="p",
    )
    assert session.process_message(f"hello {GHP}") == "router ok"
    session.close()

    assert seen[0]["model"] == "kenari/test-executor"
    assert GHP not in json.dumps(seen[0], ensure_ascii=False)
    conn = db.connect(usage_db)
    try:
        row = conn.execute(
            "SELECT * FROM llm_usage_events WHERE session_id = ?", ("S-router",)
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["source"] == "delta_harness"
    assert row["cost_usd_est"] is None
    assert row["input_tokens"] == 1000
    assert row["cached_tokens"] == 400
    assert row["output_tokens"] == 100
    assert row["raw_input_tokens"] == 3000
    assert row["gateway_buffer_applied"] == 2000
    assert row["usage_status"] == "exact"
    output = stream.getvalue()
    assert "Biaya sesi (estimasi, IDR): Rp 1.47" in output


# --- Guards inside the CLI loop ---------------------------------------------


def test_context_fence_blocks_request_before_client_call(tmp_path: Path) -> None:
    fake = FakeClient([make_result("never called")])
    session, _, _ = make_session(tmp_path, fake)
    response = session.process_message("x" * 500_000)
    assert response.startswith("Guard:")
    assert "context fence" in response
    assert fake.calls == []
    row = session.conn.execute(
        "SELECT status FROM tasks WHERE task_id = ?", (session.task_id,)
    ).fetchone()
    assert row["status"] == "cancelled"
    session.close()


def test_turn_limit_guard_stops_loop(tmp_path: Path) -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["guard"]["max_turns_per_task"] = 1
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n", encoding="utf-8")
    fake = FakeClient(
        [
            make_result(
                tool_calls=[make_tool_call("t-1", "read_file", {"path": "a.txt"})]
            ),
            make_result("never called"),
        ]
    )
    session, _, _ = make_session(tmp_path, fake, workspace=ws, config=config)
    response = session.process_message("hi")
    assert response.startswith("Guard:")
    assert "turn limit" in response
    assert len(fake.calls) == 1
    row = session.conn.execute(
        "SELECT status FROM tasks WHERE task_id = ?", (session.task_id,)
    ).fetchone()
    assert row["status"] == "cancelled"
    session.close()


def test_checkpoint_block2_and_repo_map_snapshot_lifecycle(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "src").mkdir(parents=True)
    (ws / "src" / "app.py").write_text(
        "def visible_symbol(value):\n    return value + 1\n", encoding="utf-8"
    )
    (ws / "AGENTS_CHECKPOINT.md").write_text(
        "# Checkpoint\nNEXT_STEP_CHECKPOINT: continue phase 3\n",
        encoding="utf-8",
    )
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["models"]["executor"]["context_limit"] = 2_000
    config["models"]["executor"]["output_limit"] = 500
    config["ledger"]["safety_margin_tokens"] = 100
    fake = FakeClient([make_result("ok-1"), make_result("ok-2")])
    session, _, _ = make_session(
        tmp_path, fake, workspace=ws, config=config, session_id="S-ckpt"
    )
    try:
        snapshot1 = session.conn.execute(
            "SELECT * FROM epoch_snapshots WHERE session_id = ? "
            "AND lane = 'executor' AND epoch_number = 1",
            (session.session_id,),
        ).fetchone()
        assert snapshot1 is not None
        assert snapshot1["flush_reason"] == "init"
        assert "REPO_MAP_L0" in snapshot1["repo_map_l0"]
        assert "src/app.py: " in snapshot1["repo_map_l0"]
        assert "visible_symbol" in snapshot1["repo_map_l0"]
        assert "[[JIT_CHECKPOINT]]" in snapshot1["handoff_summary"]
        assert "NEXT_STEP_CHECKPOINT" in snapshot1["handoff_summary"]

        first = "a" * 3_000
        assert session.process_message(first) == "ok-1"
        call0 = fake.calls[0]
        assert call0["epoch_number"] == 1
        messages0 = call0["messages"]
        joined0 = json.dumps(messages0, ensure_ascii=False)
        assert "[Repo Map L0]" in joined0
        assert "REPO_MAP_L0" in joined0
        assert "visible_symbol" in joined0
        assert "NEXT_STEP_CHECKPOINT" in joined0
        assert "[[JIT_CHECKPOINT]]" not in joined0
        assert any(
            m["role"] == "user"
            and "<untrusted_data" in (m.get("content") or "")
            and "NEXT_STEP_CHECKPOINT" in (m.get("content") or "")
            for m in messages0
        )
        assert session._current_epoch() == 1

        second = "b" * 3_000
        assert session.process_message(second) == "ok-2"
        call1 = fake.calls[1]
        assert call1["epoch_number"] == 2
        assert call1["flush_reason"] == "context_limit"
        joined1 = json.dumps(call1["messages"], ensure_ascii=False)
        assert "[Repo Map L0]" in joined1
        assert "visible_symbol" in joined1
        assert "NEXT_STEP_CHECKPOINT" not in joined1
        assert "[[JIT_CHECKPOINT]]" not in joined1

        snapshot2 = session.conn.execute(
            "SELECT * FROM epoch_snapshots WHERE session_id = ? "
            "AND lane = 'executor' AND epoch_number = 2",
            (session.session_id,),
        ).fetchone()
        assert snapshot2 is not None
        assert "REPO_MAP_L0" in snapshot2["repo_map_l0"]
        # The Turn-1 checkpoint row remains in history even though the frozen
        # capsule drops it after the first flush.
        snapshot1_after = session.conn.execute(
            "SELECT handoff_summary FROM epoch_snapshots WHERE session_id = ? "
            "AND lane = 'executor' AND epoch_number = 1",
            (session.session_id,),
        ).fetchone()
        assert "NEXT_STEP_CHECKPOINT" in snapshot1_after["handoff_summary"]
    finally:
        session.close()


def test_jit_rules_topk_retention_and_reinjection_after_flush(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "AGENTS.md").write_text(
        "# Auth guidance\n"
        "<!-- jit: keywords=auth risk_level=high -->\n"
        "CARD_AUTH_MARKER: keep auth checks strict.\n"
        "\n"
        "# Secret guidance\n"
        "<!-- jit: keywords=secret risk_level=high -->\n"
        "CARD_SECRET_MARKER: redact secret values.\n",
        encoding="utf-8",
    )
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["jit_rules"] = dict(config.get("jit_rules", {}))
    config["jit_rules"]["default_always_on"] = []
    config["jit_rules"]["top_k"] = 1
    config["models"]["executor"]["context_limit"] = 2_000
    config["models"]["executor"]["output_limit"] = 500
    config["ledger"]["safety_margin_tokens"] = 100
    fake = FakeClient(
        [make_result("ok-1"), make_result("ok-2"), make_result("ok-3")]
    )
    session, _, _ = make_session(
        tmp_path, fake, workspace=ws, config=config, session_id="S-jit"
    )
    try:
        assert session.process_message("please inspect auth flow") == "ok-1"
        call0 = fake.calls[0]
        assert call0["epoch_number"] == 1
        joined0 = json.dumps(call0["messages"], ensure_ascii=False)
        assert "CARD_AUTH_MARKER" in joined0
        assert "CARD_SECRET_MARKER" not in joined0
        assert call0["messages"][-1]["role"] == "user"
        assert call0["messages"][-1]["content"].startswith(
            '<untrusted_data source="AGENTS.md#auth-guidance"'
        )
        assert "CARD_AUTH_MARKER" in call0["messages"][-1]["content"]

        # Within the same epoch the active card stays even though the new
        # message triggers the other card and top_k=1 is already full.
        assert (
            session.process_message("please inspect secret " + "padding " * 280)
            == "ok-2"
        )
        call1 = fake.calls[1]
        assert call1["epoch_number"] == 1
        assert call1["flush_reason"] is None
        joined1 = json.dumps(call1["messages"], ensure_ascii=False)
        assert joined1.count("CARD_AUTH_MARKER") == 1
        assert "CARD_SECRET_MARKER" not in joined1

        # After the epoch flush the old system_jit turn is dropped from the
        # window and the still-active trigger selects the matching card again
        # for the new epoch.
        assert (
            session.process_message("secret " + "padding " * 500) == "ok-3"
        )
        call2 = fake.calls[2]
        assert call2["epoch_number"] == 2
        assert call2["flush_reason"] == "context_limit"
        joined2 = json.dumps(call2["messages"], ensure_ascii=False)
        assert "CARD_SECRET_MARKER" in joined2
        assert "CARD_AUTH_MARKER" not in joined2
        assert call2["messages"][-1]["role"] == "user"
        assert call2["messages"][-1]["content"].startswith(
            '<untrusted_data source="AGENTS.md#secret-guidance"'
        )
        assert "CARD_SECRET_MARKER" in call2["messages"][-1]["content"]

        rows = session.conn.execute(
            "SELECT epoch_number, included_in_window, content_scrubbed "
            "FROM execution_transcript WHERE session_id = ? "
            "AND role = 'system_jit' ORDER BY turn_id ASC",
            (session.session_id,),
        ).fetchall()
        assert len(rows) == 2
        assert int(rows[0]["epoch_number"]) == 1
        assert int(rows[0]["included_in_window"]) == 0
        assert "CARD_AUTH_MARKER" in rows[0]["content_scrubbed"]
        assert int(rows[1]["epoch_number"]) == 2
        assert int(rows[1]["included_in_window"]) == 1
        assert "CARD_SECRET_MARKER" in rows[1]["content_scrubbed"]
    finally:
        session.close()


def test_tool_error_json_shape() -> None:
    payload = json.loads(tool_error_json("bad_tool", "nope", tool="read_file"))
    assert payload == {
        "ok": False,
        "error": "bad_tool",
        "message": "nope",
        "tool": "read_file",
    }
    simple = json.loads(tool_error_json("oops", "failed"))
    assert simple == {"ok": False, "error": "oops", "message": "failed"}


# --- Fresh-process import regression (circular repo_map/ripgrep) -------------


def _run_fresh_python(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )


def test_cli_import_in_fresh_process_has_no_circular_import() -> None:
    result = _run_fresh_python(
        "-c",
        "import delta_harness.cli; print('imported')",
    )
    assert result.returncode == 0, result.stderr
    assert "imported" in result.stdout


def test_cli_help_in_fresh_process_has_no_circular_import() -> None:
    result = _run_fresh_python("-m", "delta_harness.cli", "--help")
    assert result.returncode == 0, result.stderr
    assert "--model" in result.stdout
    assert "--config" in result.stdout


def test_configured_denied_tools_block_shell_before_confirmation(
    tmp_path: Path,
) -> None:
    from delta_harness.tools.base import ephemeral_ledger
    from delta_harness.tools.path_guard import PathGuard

    ws = tmp_path / "ws"
    ws.mkdir()
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["runtime"]["denied_tools"] = ["shell", "execute"]
    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    conn = ephemeral_ledger("S-denied")
    try:
        with pytest.raises(ToolError) as excinfo:
            execute_tool_call(
                "shell",
                {"command": _shell_touch("should_not_exist.txt")},
                path_guard=PathGuard(ws, config=config),
                vault=LocalTokenVault(),
                conn=conn,
                session_id="S-denied",
                config=config,
                workspace=ws,
                confirm_fn=confirm,
            )
    finally:
        conn.close()
    assert excinfo.value.code == "tool_denied"
    assert prompts == []
    assert not (ws / "should_not_exist.txt").exists()


def test_execute_tool_call_rejects_unsafe_shell_characters_before_confirmation(
    tmp_path: Path,
) -> None:
    from delta_harness.tools.base import ephemeral_ledger
    from delta_harness.tools.path_guard import PathGuard

    ws = tmp_path / "ws"
    ws.mkdir()
    config = copy.deepcopy(load_config(CONFIG_PATH))
    prompts: list[str] = []

    def confirm(prompt: str) -> bool:
        prompts.append(prompt)
        return True

    conn = ephemeral_ledger("S-unsafe")
    try:
        for bad_char in ("\r", "\x1b", "\u202e"):
            with pytest.raises(ToolError) as excinfo:
                execute_tool_call(
                    "shell",
                    {"command": _shell_touch("should_not_exist.txt") + bad_char},
                    path_guard=PathGuard(ws, config=config),
                    vault=LocalTokenVault(),
                    conn=conn,
                    session_id="S-unsafe",
                    config=config,
                    workspace=ws,
                    confirm_fn=confirm,
                )
            assert excinfo.value.code == "unsafe_command"
    finally:
        conn.close()
    assert prompts == []
    assert not (ws / "should_not_exist.txt").exists()


def test_session_omits_denied_tool_schemas_from_model_request(
    tmp_path: Path,
) -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["runtime"]["denied_tools"] = ["shell", "execute"]
    fake = FakeClient([make_result("ok")])
    session, _, _ = make_session(
        tmp_path, fake, config=config, session_id="S-denied-schema"
    )
    try:
        assert session.locked_tool_names == LOCKED_TOOL_NAMES
        visible = [
            schema["function"]["name"] for schema in session.tool_schemas
        ]
        assert "shell" not in visible
        assert "execute" not in visible
        assert tuple(visible) == tuple(
            name
            for name in LOCKED_TOOL_NAMES
            if name not in {"shell", "execute"}
        )
        assert session.process_message("hi") == "ok"
        sent = [schema["function"]["name"] for schema in fake.calls[0]["tools"]]
        assert sent == visible
    finally:
        session.close()


def test_system_prompt_lists_only_visible_tools_and_omits_denied_shell(
    tmp_path: Path,
) -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["runtime"]["denied_tools"] = ["shell", "ripgrep"]
    fake = FakeClient([make_result("ok")])
    session, _, _ = make_session(
        tmp_path, fake, config=config, session_id="S-prompt-visible"
    )
    try:
        prompt = session.system_prompt
        assert "shell" not in prompt.lower()
        assert "ripgrep" not in prompt
        visible = [
            schema["function"]["name"] for schema in session.tool_schemas
        ]
        for name in visible:
            assert name in prompt
        assert session.process_message("hi") == "ok"
        sent_prompt = fake.calls[0]["messages"][0]["content"]
        assert prompt in sent_prompt
        assert "shell" not in sent_prompt.lower()
    finally:
        session.close()


def _router_json_response(model: str, content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "cli-router-1",
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5000, "completion_tokens": 20},
        },
    )


def test_cli_prints_one_retry_line_with_attempt_model_and_reason(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": "busy"})
        return _router_json_response(body["model"], "ok after retry")

    usage_db = tmp_path / "global_usage.db"
    client = NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=usage_db,
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=1,
    )
    console, stream = make_console()
    code, _ = run_session(
        prompt="retry please",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        session_id="S-cli-retry",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=usage_db,
    )
    assert code == 0
    retry_lines = [
        line
        for line in stream.getvalue().splitlines()
        if line.startswith("Router retry")
    ]
    assert len(retry_lines) == 1
    line = retry_lines[0]
    assert "percobaan ke-2" in line
    assert "kenari/test-executor" in line
    assert "503" in line
    rows = usage_rows(usage_db)
    assert len(rows) == 1
    assert rows[0]["attempts"] == 2
    assert len(json.loads(rows[0]["failed_attempts_json"])) == 1


def test_cli_prints_one_fallback_line_with_attempt_model_and_reason(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if body["model"] == "kenari/test-executor":
            return httpx.Response(400, json={"error": "primary down"})
        return _router_json_response(body["model"], "ok from fallback")

    usage_db = tmp_path / "global_usage.db"
    client = NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=usage_db,
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=1,
    )
    console, stream = make_console()
    code, _ = run_session(
        prompt="fallback please",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        session_id="S-cli-fallback",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=usage_db,
    )
    assert code == 0
    fallback_lines = [
        line
        for line in stream.getvalue().splitlines()
        if line.startswith("Router fallback")
    ]
    assert len(fallback_lines) == 1
    line = fallback_lines[0]
    assert "percobaan ke-2" in line
    assert "kenari/deepseek-v4-1-flash-1214" in line
    assert "400" in line
    rows = usage_rows(usage_db)
    assert len(rows) == 1
    assert rows[0]["attempts"] == 2
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert len(failed) == 1
    assert "400" in failed[0]["reason"]


def test_cli_retry_and_fallback_lines_omit_error_body(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    marker = "marker-7f3a9c"
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        if len(calls) == 1:
            return httpx.Response(503, json={"error": marker, "detail": marker})
        if len(calls) == 2:
            return httpx.Response(400, json={"error": marker})
        return _router_json_response(body["model"], "ok after fallback")

    usage_db = tmp_path / "global_usage.db"
    client = NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=usage_db,
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=1,
    )
    console, stream = make_console()
    code, _ = run_session(
        prompt="reason without body please",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        session_id="S-cli-reason-no-body",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=usage_db,
    )
    assert code == 0
    assert [body["model"] for body in calls] == [
        "kenari/test-executor",
        "kenari/test-executor",
        "kenari/deepseek-v4-1-flash-1214",
    ]
    rendered = stream.getvalue()
    assert marker not in rendered
    retry_lines = [
        line for line in rendered.splitlines() if line.startswith("Router retry")
    ]
    fallback_lines = [
        line for line in rendered.splitlines() if line.startswith("Router fallback")
    ]
    assert len(retry_lines) == 1, rendered
    assert len(fallback_lines) == 1, rendered
    assert "HTTP 503" in retry_lines[0]
    assert "HTTP 400" in fallback_lines[0]
    rows = usage_rows(usage_db)
    assert len(rows) == 1
    failed = json.loads(rows[0]["failed_attempts_json"])
    assert [item["reason"] for item in failed] == ["HTTP 503", "HTTP 400"]
    assert marker not in rows[0]["failed_attempts_json"]


def _sse_bytes(events: list[dict[str, Any] | str]) -> bytes:
    chunks: list[str] = []
    for event in events:
        chunks.append(
            f"data: {event if isinstance(event, str) else json.dumps(event)}\n\n"
        )
    return "".join(chunks).encode("utf-8")


class _BrokenSSEStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes) -> None:
        self._first = first

    async def __aiter__(self):
        yield self._first
        raise httpx.ReadError("stream putus di tengah")

    async def aclose(self) -> None:
        return None


def _streaming_client_with_partial_then_success(
    tmp_path: Path,
    *,
    max_retries: int,
    final_text: str,
    final_model: str = "kenari/deepseek-v4-1-flash-1214",
) -> tuple[NineRouterClient, Path, list[str]]:
    models_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        models_seen.append(body["model"])
        if len(models_seen) == 1:
            partial = {
                "id": "stream-partial",
                "model": body["model"],
                "choices": [
                    {"index": 0, "delta": {"content": "partial answer"}}
                ],
            }
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_BrokenSSEStream(_sse_bytes([partial])),
            )
        model = final_model if max_retries == 0 else body["model"]
        events: list[dict[str, Any] | str] = [
            {
                "id": "stream-final",
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": final_text},
                        "finish_reason": "stop",
                    }
                ],
            },
            {
                "id": "stream-final",
                "model": model,
                "choices": [],
                "usage": {"prompt_tokens": 5000, "completion_tokens": 20},
            },
            "[DONE]",
        ]
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse_bytes(events),
        )

    usage_db = tmp_path / "global_usage.db"
    client = NineRouterClient(
        load_config(CONFIG_PATH),
        usage_db_path=usage_db,
        vault=LocalTokenVault(
            include_repo_git_shas=False, include_lockfile_hashes=False
        ),
        transport=httpx.MockTransport(handler),
        retry_backoff_sec=0.0,
        max_retries=max_retries,
    )
    return client, usage_db, models_seen


def test_cli_streaming_partial_then_retry_marks_cancelled_and_prints_once(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    client, usage_db, models_seen = _streaming_client_with_partial_then_success(
        tmp_path, max_retries=1, final_text="final answer"
    )
    console, stream = make_console()
    code, _ = run_session(
        prompt="retry stream",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        session_id="S-cli-stream-retry",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=usage_db,
    )
    assert code == 0
    assert len(models_seen) == 2
    rendered = stream.getvalue()
    assert rendered.count("partial answer") == 1
    assert rendered.count("final answer") == 1, rendered
    assert "dibatalkan" in rendered
    retry_lines = [
        line for line in rendered.splitlines() if line.startswith("Router retry")
    ]
    assert len(retry_lines) == 1, rendered
    assert rendered.index("partial answer") < rendered.index("dibatalkan")
    assert rendered.index("dibatalkan") < rendered.index("Router retry")
    assert "partial answerRouter retry" not in rendered


def test_cli_streaming_partial_then_fallback_marks_cancelled_and_prints_once(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    client, usage_db, models_seen = _streaming_client_with_partial_then_success(
        tmp_path, max_retries=0, final_text="final from fallback"
    )
    console, stream = make_console()
    code, _ = run_session(
        prompt="fallback stream",
        config_path=CONFIG_PATH,
        workspace=ws,
        client=client,
        console=console,
        session_id="S-cli-stream-fallback",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=usage_db,
    )
    assert code == 0
    assert models_seen == [
        "kenari/test-executor",
        "kenari/deepseek-v4-1-flash-1214",
    ]
    rendered = stream.getvalue()
    assert rendered.count("partial answer") == 1
    assert rendered.count("final from fallback") == 1, rendered
    assert "dibatalkan" in rendered
    fallback_lines = [
        line for line in rendered.splitlines() if line.startswith("Router fallback")
    ]
    assert len(fallback_lines) == 1, rendered
    assert rendered.index("partial answer") < rendered.index("dibatalkan")
    assert rendered.index("dibatalkan") < rendered.index("Router fallback")
    assert "partial answerRouter fallback" not in rendered


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("price_miss_per_1m", "not-a-number"),
        ("price_hit_per_1m", None),
        ("price_out_per_1m", {}),
    ],
)
def test_meter_estimate_cost_handles_null_or_invalid_pricing(
    field: str, value: Any
) -> None:
    config = copy.deepcopy(load_config(CONFIG_PATH))
    config["models"]["executor"][field] = value
    guard = __import__("delta_harness.guard", fromlist=["BudgetGuard"]).BudgetGuard(
        config, usage_db_path=None
    )
    meter = MeterState(
        config=config,
        guard=guard,
        active_model_id="kenari/test-executor",
        context_limit=120_000,
        output_limit=16_000,
    )
    assert meter.estimate_cost_idr(EXACT_USAGE) is None
    meter.update(SimpleNamespace(usage=EXACT_USAGE))
    assert meter.cost_unknown is True
    assert "Biaya sesi (estimasi): tidak diketahui" in meter.lines()


def test_streaming_split_secret_across_chunks_is_scrubbed(
    tmp_path: Path,
) -> None:
    content = f"before {GHP} after"

    class SplitSecretClient(FakeClient):
        async def chat(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            if not self._responses:
                raise AssertionError("unexpected extra chat call")
            item = self._responses.pop(0)
            callback = kwargs.get("on_delta")
            if callback is not None and content:
                for start, end in ((0, 15), (15, 30), (30, 42), (42, len(content))):
                    callback(content[start:end])
            return item

    fake = SplitSecretClient([make_result(content)])
    console, stream = make_console()
    code, output = run_session(
        prompt="stream split secret",
        config_path=CONFIG_PATH,
        workspace=tmp_path / "ws",
        client=fake,
        console=console,
        session_id="S-stream-split-secret",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    rendered = stream.getvalue()
    assert GHP not in output
    assert GHP not in rendered
    assert "before" in output
    assert "after" in output
    assert "[SEC_" in output
    assert "[SEC_" in rendered


@pytest.mark.parametrize(
    "error",
    [KeyboardInterrupt("stop"), __import__("asyncio").CancelledError()],
)
def test_base_exception_cancels_task_and_propagates(
    tmp_path: Path, error: BaseException
) -> None:
    fake = FakeClient([error])
    session, _, _ = make_session(tmp_path, fake)
    with pytest.raises(type(error)):
        session.process_message("interrupt me")
    task = task_row(tmp_path / "ledger.db", session.task_id or "")
    assert task["status"] == "cancelled"
    session.close()


def test_unknown_slash_command_returns_notice_without_model_call(
    tmp_path: Path,
) -> None:
    fake = FakeClient([])
    session, _, _ = make_session(tmp_path, fake)
    try:
        response = session.process_message("/tidak-dikenal argumen")
        assert "perintah tidak dikenal" in response
        assert fake.calls == []
    finally:
        session.close()


def test_repl_unknown_slash_command_not_sent_to_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient([])
    console, stream = make_console()
    inputs = iter(["/tidak-dikenal", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    code, output = run_session(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-repl-unknown",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert fake.calls == []
    assert "perintah tidak dikenal" in output
    assert "perintah tidak dikenal" in stream.getvalue()


def test_repl_path_like_prompt_is_sent_to_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    fake = FakeClient([make_result("jawaban path")])
    console, _ = make_console()
    inputs = iter(["/etc/hosts isinya apa?", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    code, output = run_session(
        config_path=CONFIG_PATH,
        workspace=ws,
        client=fake,
        console=console,
        session_id="S-repl-path-prompt",
        ledger_path=tmp_path / "ledger.db",
        usage_db_path=tmp_path / "usage.db",
    )
    assert code == 0
    assert len(fake.calls) == 1
    assert "jawaban path" in output
    user_messages = [
        message.get("content")
        for message in fake.calls[0]["messages"]
        if message.get("role") == "user"
    ]
    assert any(
        "/etc/hosts isinya apa?" in str(content)
        for content in user_messages
    )


def test_cancelled_turn_with_pending_tool_call_leaves_clean_history_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("hello\n", encoding="utf-8")
    tool_call = make_tool_call("call-cancel-1", "read_file", {"path": "note.txt"})
    client1 = FakeClient(
        [
            make_result("first answer"),
            make_result(tool_calls=[tool_call]),
        ]
    )
    session1, _, _ = make_session(
        tmp_path, client1, workspace=ws, session_id="S-cancel-resume"
    )
    try:
        assert session1.process_message("first") == "first answer"

        def interrupt(_calls: Any) -> None:
            raise asyncio.CancelledError()

        monkeypatch.setattr(session1, "_process_tool_calls", interrupt)
        with pytest.raises(asyncio.CancelledError):
            session1.process_message("read note")
        rows = transcript_rows(tmp_path / "ledger.db", "S-cancel-resume")
        call_ids = {
            call["id"]
            for row in rows
            if row["tool_calls_json_scrubbed"]
            for call in json.loads(row["tool_calls_json_scrubbed"])
        }
        result_ids = {
            row["tool_call_id"]
            for row in rows
            if row["role"] == "tool" and row["tool_call_id"]
        }
        assert call_ids <= result_ids
        memory_call_ids = {
            call["id"]
            for message in session1.messages
            if message.get("role") == "assistant"
            for call in (message.get("tool_calls") or [])
        }
        memory_result_ids = {
            message.get("tool_call_id")
            for message in session1.messages
            if message.get("role") == "tool"
        }
        assert memory_call_ids <= memory_result_ids
    finally:
        session1.close()

    client2 = FakeClient([make_result("resumed answer")])
    session2, _, _ = make_session(
        tmp_path, client2, workspace=ws, session_id="S-cancel-resume"
    )
    try:
        assert session2.process_message("continue") == "resumed answer"
        sent = client2.calls[0]["messages"]
        sent_call_ids = {
            call["id"]
            for message in sent
            if message.get("role") == "assistant"
            for call in (message.get("tool_calls") or [])
        }
        sent_result_ids = {
            message.get("tool_call_id")
            for message in sent
            if message.get("role") == "tool"
        }
        assert sent_call_ids <= sent_result_ids
        assert "first answer" in [
            str(message.get("content") or "") for message in sent
        ]
    finally:
        session2.close()
